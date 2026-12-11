from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class FFN(nn.Module):
    def __init__(self, d: int, hidden: int, output: int | None = None):
        super().__init__()
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d if output is None else output, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


# --------------------------------------------------------------------------
# группы операторов: вход [B,T,k,d] -> выход [B,T,k,d]


class AttnGroup(nn.Module):
    """k полос скользящего окна, один SDPA на все полосы."""

    def __init__(self, k, d, d_op, heads, window=0):
        super().__init__()
        self.k, self.h, self.dh, self.d_op = k, heads, d_op // heads, d_op
        self.window = window
        self.W = nn.Parameter(torch.empty(k, 3 * d_op, d))
        self.O = nn.Parameter(torch.empty(k, d, d_op))
        nn.init.normal_(self.W, std=0.02)
        nn.init.normal_(self.O, std=0.02)

    def forward(self, u, attention_mask=None):
        B, T, k, d = u.shape
        qkv = torch.einsum("btkd,kod->btko", u, self.W).view(B, T, k, 3, self.d_op)
        q = qkv[:, :, :, 0].reshape(B, T, k, self.h, self.dh)
        kk = qkv[:, :, :, 1].reshape(B, T, k, self.h, self.dh)
        v = qkv[:, :, :, 2].reshape(B, T, k, self.h, self.dh)
        # [B,k*h,T,dh]
        perm = (0, 2, 3, 1, 4)
        q = q.permute(*perm).reshape(B, k * self.h, T, self.dh)
        kk = kk.permute(*perm).reshape(B, k * self.h, T, self.dh)
        v = v.permute(*perm).reshape(B, k * self.h, T, self.dh)
        if attention_mask is not None or self.window > 0:
            i = torch.arange(T, device=u.device)[:, None]
            j = torch.arange(T, device=u.device)[None, :]
            mask = j <= i
            if self.window > 0:
                mask = mask & (j > i - self.window)
            if attention_mask is not None:
                if attention_mask.dtype == torch.bool:
                    mask = mask & attention_mask
                else:
                    mask = attention_mask.masked_fill(~mask, -torch.inf)
            o = F.scaled_dot_product_attention(q, kk, v, attn_mask=mask)
        else:
            o = F.scaled_dot_product_attention(q, kk, v, is_causal=True)
        o = o.reshape(B, k, self.h, T, self.dh).permute(0, 3, 1, 2, 4)
        o = o.reshape(B, T, k, self.d_op)
        return torch.einsum("btko,kdo->btkd", o, self.O)


def chunk_gated_delta(q, k, v, alpha, beta, chunk: int = 16):
    """Exact chunk delta rule with bounded causal decay ratios."""
    batch_heads, length, width = q.shape
    memory = q.new_zeros(batch_heads, width, width)
    outputs = []
    for start in range(0, length, chunk):
        stop = start + chunk
        qc, kc, vc = q[:, start:stop], k[:, start:stop], v[:, start:stop]
        bc = beta[:, start:stop]
        log_decay = alpha[:, start:stop].clamp_min(1e-30).log().cumsum(1)
        decay = (log_decay.unsqueeze(2) - log_decay.unsqueeze(1)).tril().exp().tril()
        prefix = log_decay.exp().unsqueeze(-1)
        key_gram = torch.bmm(kc, kc.transpose(1, 2))
        system = (key_gram * decay).tril(-1) * bc.unsqueeze(1)
        error = torch.linalg.solve_triangular(
            system, vc - prefix * torch.bmm(kc, memory.transpose(1, 2)),
            upper=False, unitriangular=True)
        updates = bc.unsqueeze(-1) * error
        scores = torch.bmm(qc, kc.transpose(1, 2)) * decay
        outputs.append(prefix * torch.bmm(qc, memory.transpose(1, 2))
                       + torch.bmm(scores, updates))
        memory = (prefix[:, -1:, :] * memory
                  + torch.bmm((decay[:, -1, :, None] * updates).transpose(1, 2), kc))
    return torch.cat(outputs, dim=1)


class ConvGroup(nn.Module):
    def __init__(self, k, d, d_op, kernel):
        super().__init__()
        self.k, self.d_op, self.kernel = k, d_op, kernel
        self.A = nn.Parameter(torch.empty(k, d_op, d))
        self.B = nn.Parameter(torch.empty(k, d_op, d))
        self.O = nn.Parameter(torch.empty(k, d, d_op))
        self.dw = nn.Conv1d(k * d_op, k * d_op, kernel, groups=k * d_op, bias=True)
        for p in (self.A, self.B, self.O):
            nn.init.normal_(p, std=0.02)

    def forward(self, u):
        B, T, k, d = u.shape
        a = torch.einsum("btkd,kod->btko", u, self.A)
        b = torch.einsum("btkd,kod->btko", u, self.B)
        b = b.reshape(B, T, k * self.d_op)
        b = self.dw(F.pad(b.transpose(1, 2), (self.kernel - 1, 0)))[:, :, :T]
        b = b.transpose(1, 2).view(B, T, k, self.d_op)
        o = F.silu(a) * b
        return torch.einsum("btko,kdo->btkd", o, self.O)


class DeltaGroup(nn.Module):
    """k полос gated delta rule, один цикл по T на все полосы."""

    def __init__(self, k, d, d_op, heads, alpha0):
        super().__init__()
        self.k, self.h, self.dh, self.d_op = k, heads, d_op // heads, d_op
        self.chunk = 16
        self.W = nn.Parameter(torch.empty(k, 3 * d_op, d))
        self.dw = nn.Conv1d(k * 3 * d_op, k * 3 * d_op, 4,
                            groups=k * 3 * d_op, bias=True)
        self.Wb = nn.Parameter(torch.empty(k, heads, d))
        self.bb = nn.Parameter(torch.zeros(k, heads))
        self.Wa = nn.Parameter(torch.zeros(k, heads, d))
        self.ba = nn.Parameter(torch.tensor(
            [[math.log(1.0 / a - 1.0)] * heads for a in alpha0], dtype=torch.float32))
        self.O = nn.Parameter(torch.empty(k, d, d_op))
        self.Wg = nn.Parameter(torch.empty(k, d_op, d))
        self.bg = nn.Parameter(torch.full((k, d_op), 2.0))
        nn.init.normal_(self.W, std=0.02)
        nn.init.normal_(self.Wb, std=0.02)
        nn.init.normal_(self.O, std=0.02)
        nn.init.normal_(self.Wg, std=0.02)

    def forward(self, u):
        B, T, k, d = u.shape
        x = torch.einsum("btkd,kod->btko", u, self.W).reshape(B, T, k * 3 * self.d_op)
        x = self.dw(F.pad(x.transpose(1, 2), (3, 0)))[:, :, :T].transpose(1, 2)
        x = F.silu(x.view(B, T, k, 3, self.d_op))
        q = F.normalize(x[:, :, :, 0].reshape(B, T, k, self.h, self.dh), dim=-1)
        kk = F.normalize(x[:, :, :, 1].reshape(B, T, k, self.h, self.dh), dim=-1)
        v = x[:, :, :, 2].reshape(B, T, k, self.h, self.dh)
        perm = (0, 2, 3, 1, 4)
        q = q.permute(*perm).reshape(B, k * self.h, T, self.dh)
        kk = kk.permute(*perm).reshape(B, k * self.h, T, self.dh)
        v = v.permute(*perm).reshape(B, k * self.h, T, self.dh)
        beta = torch.sigmoid(torch.einsum("btkd,khd->btkh", u, self.Wb)
                             + self.bb.view(1, 1, k, self.h))
        alpha = torch.exp(-F.softplus(torch.einsum("btkd,khd->btkh", u, self.Wa)
                                     + self.ba.view(1, 1, k, self.h)))
        beta = beta.permute(0, 2, 3, 1).reshape(B, k * self.h, T)
        alpha = alpha.permute(0, 2, 3, 1).reshape(B, k * self.h, T)
        BH = B * k * self.h
        o = chunk_gated_delta(q.reshape(BH, T, self.dh), kk.reshape(BH, T, self.dh),
                              v.reshape(BH, T, self.dh), alpha.reshape(BH, T),
                              beta.reshape(BH, T), self.chunk)
        o = o.view(B, k * self.h, T, self.dh).permute(0, 2, 1, 3).reshape(B, T, k, self.d_op)
        o = F.rms_norm(o, (self.d_op,))
        g = torch.sigmoid(torch.einsum("btkd,kod->btko", u, self.Wg)
                          + self.bg.view(1, 1, k, -1))
        o = o * g
        return torch.einsum("btko,kdo->btkd", o, self.O)


class MLPGroup(nn.Module):
    def __init__(self, count, width, hidden):
        super().__init__()
        self.gate = nn.Parameter(torch.empty(count, hidden, width))
        self.up = nn.Parameter(torch.empty(count, hidden, width))
        self.down = nn.Parameter(torch.empty(count, width, hidden))
        for weight in (self.gate, self.up, self.down):
            nn.init.normal_(weight, std=0.02)

    def forward(self, x):
        gate = F.silu(torch.einsum("btkd,khd->btkh", x, self.gate))
        up = torch.einsum("btkd,khd->btkh", x, self.up)
        return torch.einsum("btkh,kdh->btkd", gate * up, self.down)


HETERO = ("skip", "attn", ("delta", 0.999), ("delta", 0.9), ("conv", 8), "mlp")


@dataclass
class LaneConfig:
    vocab_size: int = 64
    max_len: int = 128
    d_model: int = 192
    n_heads: int = 6
    n_lanes: int = 6
    d_lane: int = 32
    d_op: int = 64
    op_heads: int = 2
    lane_types: tuple = HETERO
    n_layers: int = 4
    ffn_hidden: int = 256
    erase: str = "e1"            # e1 | none
    window: int = 0


def _mask(n, layer):
    m = torch.full((n, n), float("-inf"))
    for i in range(n):
        src = [0] if i == 0 else sorted({0, i, 1 + ((i + layer) % (n - 1))})
        for j in src:
            m[i, j] = 0.0
    return m


class LaneBlock(nn.Module):
    def __init__(self, cfg: LaneConfig, layer: int):
        super().__init__()
        self.cfg = cfg
        n, d = cfg.n_lanes, cfg.d_lane
        self.theta = nn.Parameter(torch.zeros(n - 1, n))
        self.register_buffer("mask", _mask(n, layer)[1:])
        self.rgain = nn.Parameter(torch.ones(n, d))
        self.Wr = nn.Parameter(torch.empty(n - 1, d, d))
        nn.init.normal_(self.Wr, std=0.02)
        self.we = nn.Parameter(torch.zeros(n - 1, d, d)) if cfg.erase == "e1" else None
        self.wg = nn.Parameter(torch.zeros(n - 1, d, d)) if cfg.erase == "e1" else None
        self.be = nn.Parameter(torch.full((n - 1, d), -4.0)) if cfg.erase == "e1" else None
        self.bg = nn.Parameter(torch.zeros(n - 1, d)) if cfg.erase == "e1" else None
        self.we2 = nn.Parameter(torch.zeros(n - 1, d, d)) if cfg.erase == "e1" else None
        self.wg2 = nn.Parameter(torch.zeros(n - 1, d, d)) if cfg.erase == "e1" else None
        self.be2 = nn.Parameter(torch.full((n - 1, d), -4.0)) if cfg.erase == "e1" else None
        self.bg2 = nn.Parameter(torch.zeros(n - 1, d)) if cfg.erase == "e1" else None
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = FFN(cfg.d_model, cfg.ffn_hidden, output=(n - 1) * d)
        self.groups = nn.ModuleDict()
        kinds = [t if isinstance(t, tuple) else (t,) for t in cfg.lane_types[1:]]
        for kind in ("attn", "delta", "conv", "mlp"):
            indices = [i for i, t in enumerate(kinds) if t[0] == kind]
            if not indices:
                continue
            count = len(indices)
            if kind == "conv":
                for kernel in sorted({kinds[i][1] for i in indices}):
                    selected = [i for i in indices if kinds[i][1] == kernel]
                    key = f"conv{kernel}"
                    self.groups[key] = ConvGroup(len(selected), d, cfg.d_op, kernel)
                    self.register_buffer(f"indices_{key}", torch.tensor(selected))
                continue
            if kind == "attn":
                group = AttnGroup(count, d, cfg.d_op, cfg.op_heads, cfg.window)
            elif kind == "delta":
                group = DeltaGroup(count, d, cfg.d_op, cfg.op_heads,
                                   [kinds[i][1] for i in indices])
            else:
                group = MLPGroup(count, d, cfg.d_op)
            self.groups[kind] = group
            self.register_buffer(f"indices_{kind}", torch.tensor(indices))

    def read(self, state):
        normalized = state * self.rgain * torch.rsqrt(state.square().mean(-1, keepdim=True) + 1e-6)
        weights = torch.softmax(self.theta + self.mask, dim=-1)
        value = torch.einsum("ij,btjd->btid", weights, normalized)
        gate = torch.sigmoid(torch.einsum("btid,ide->btie", normalized[:, :, 1:], self.Wr) + 2.0)
        return gate * value

    def forward(self, state):
        values = self.read(state)
        delta = torch.zeros_like(values)
        for kind, operator in self.groups.items():
            indices = getattr(self, f"indices_{kind}")
            delta.index_copy_(2, indices, operator(values.index_select(2, indices)))
        anchor, active = state[:, :, :1], self._write(state[:, :, 1:], delta, False)
        combined = torch.cat((anchor, active), dim=2)
        y = self.ffn(self.ffn_norm(combined.flatten(2))).unflatten(2, (self.cfg.n_lanes - 1, self.cfg.d_lane))
        return torch.cat((anchor, self._write(active, y, True)), dim=2)

    def _write(self, state, delta, second):
        if self.cfg.erase == "none":
            return state + delta
        we, wg = (self.we2, self.wg2) if second else (self.we, self.wg)
        be, bg = (self.be2, self.bg2) if second else (self.be, self.bg)
        z = delta * torch.rsqrt(delta.square().mean(-1, keepdim=True) + 1e-6)
        erase = torch.sigmoid(torch.einsum("btid,ide->btie", z, we) + be)
        gain = 2.0 * torch.sigmoid(torch.einsum("btid,ide->btie", z, wg) + bg)
        return (1.0 - erase) * state + gain * delta


class LaneStream(nn.Module):
    def __init__(self, cfg: LaneConfig):
        super().__init__()
        self.cfg = cfg
        d, n = cfg.d_model, cfg.n_lanes
        assert n * cfg.d_lane == d
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.pos_emb = nn.Embedding(cfg.max_len, d)
        self.blocks = nn.ModuleList(LaneBlock(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.apply(_init)

    def forward(self, tokens, diag=False):
        cfg = self.cfg
        B, T = tokens.shape
        x = self.tok_emb(tokens) + self.pos_emb.weight[None, :T]
        X = x.view(B, T, cfg.n_lanes, cfg.d_lane)
        for blk in self.blocks:
            X = blk(X)
        logits = self.head(self.norm(X.reshape(B, T, cfg.d_model)))
        return [logits], {}


def _init(m):
    if isinstance(m, (nn.Linear, nn.Conv1d)):
        nn.init.normal_(m.weight, std=0.02)
        if getattr(m, "bias", None) is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, std=0.02)


# --------------------------------------------------------------------------


class PlainStack(nn.Module):
    """B0: обычный каузальный трансформер, один поток D=192."""

    def __init__(self, cfg: LaneConfig, n_layers: int):
        super().__init__()
        d = cfg.d_model
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.pos_emb = nn.Embedding(cfg.max_len, d)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(nn.ModuleDict({
                "n1": RMSNorm(d), "n2": RMSNorm(d),
                "attn": _Attn(d, cfg.n_heads),
                "ffn": FFN(d, cfg.ffn_hidden)}))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.apply(_init)

    def forward(self, tokens, diag=False):
        B, T = tokens.shape
        x = self.tok_emb(tokens) + self.pos_emb.weight[None, :T]
        for blk in self.blocks:
            h = blk["attn"](blk["n1"](x))
            x = x + h
            x = x + blk["ffn"](blk["n2"](x))
        return [self.head(self.norm(x))], {}


class _Attn(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(o.transpose(1, 2).reshape(B, T, d))


class HybridStack(nn.Module):
    """H_alt: один поток, слои чередуют C, Δs, G, Δf."""

    def __init__(self, cfg: LaneConfig, pattern=("conv", "delta_s", "attn", "delta_f")):
        super().__init__()
        d = cfg.d_model
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.pos_emb = nn.Embedding(cfg.max_len, d)
        self.layers = nn.ModuleList()
        for i in range(cfg.n_layers):
            kind = pattern[i % len(pattern)]
            mod = nn.ModuleDict({"n1": RMSNorm(d), "n2": RMSNorm(d),
                                 "ffn": FFN(d, cfg.ffn_hidden)})
            if kind == "conv":
                mod["op"] = ConvGroup(1, d, cfg.d_op, 8)
            elif kind == "attn":
                mod["op"] = AttnGroup(1, d, cfg.d_op, cfg.op_heads, cfg.window)
            else:
                mod["op"] = DeltaGroup(1, d, cfg.d_op, cfg.op_heads,
                                       [0.999 if kind == "delta_s" else 0.9])
            self.layers.append(mod)
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.apply(_init)

    def forward(self, tokens, diag=False):
        B, T = tokens.shape
        x = self.tok_emb(tokens) + self.pos_emb.weight[None, :T]
        for mod in self.layers:
            u = mod["n1"](x).unsqueeze(2)                   # [B,T,1,d]
            delta = mod["op"](u)[:, :, 0]
            x = x + delta
            x = x + mod["ffn"](mod["n2"](x))
        return [self.head(self.norm(x))], {}


VARIANTS = ("B0", "H_alt", "Hom-G", "Hom-C", "Hom-D", "Hom-M",
            "L1", "L1-erase", "L1-no-delta")


def build(variant, vocab_size, max_len, ffn_hidden, window=0):
    cfg = LaneConfig(vocab_size=vocab_size, max_len=max_len, d_model=96,
                     d_lane=16, n_lanes=6, d_op=16, op_heads=2, n_layers=2,
                     ffn_hidden=ffn_hidden, window=window)
    if variant == "B0":
        return PlainStack(cfg, n_layers=cfg.n_layers)
    if variant == "H_alt":
        cfg.n_layers = 4
        return HybridStack(cfg)
    homogeneous = {"Hom-G": "attn", "Hom-C": ("conv", 8),
                   "Hom-D": ("delta", 0.999), "Hom-M": "mlp"}
    if variant in homogeneous:
        cfg.lane_types = ("skip",) + (homogeneous[variant],) * (cfg.n_lanes - 1)
    elif variant == "L1-no-delta":
        cfg.lane_types = ("skip", "attn", "attn", "attn", ("conv", 8), "mlp")
    elif variant not in ("L1", "L1-erase"):
        raise ValueError(f"unknown variant {variant}")
    cfg.erase = "e1" if variant == "L1-erase" else "none"
    return LaneStream(cfg)
