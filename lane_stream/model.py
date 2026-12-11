"""LaneStream: векторизованные типизированные полосы (спецификация Gate 0).

Один тензор X:[B,T,n,d]. Python-циклов по полосам нет: чтение, запись, FFN и
операторы одного типа считаются батчем по полосам. Параметры свои на каждый
слой. Цикл по T есть только внутри Δ-оператора (эталонная рекуррентность).

Модели:
  B0      обычный трансформер, один поток D=192
  H_alt   один поток, слои чередуют операторы C, Δs, G, Δf
  B3      полосы [S,G,G,G,G,G], без стирания
  L1      полосы [S,G,Δs,Δf,C,G], стирающая запись E1
  L1_noE  L1 с e ≡ 0
"""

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
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


# --------------------------------------------------------------------------
# группы операторов: вход [B,T,k,d] -> выход [B,T,k,d]


class SkipGroup(nn.Module):
    def forward(self, u):
        return u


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

    def forward(self, u):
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
        if self.window and self.window > 0:
            i = torch.arange(T, device=u.device)[:, None]
            j = torch.arange(T, device=u.device)[None, :]
            mask = (j <= i) & (j > i - self.window)
            o = F.scaled_dot_product_attention(q, kk, v, attn_mask=mask)
        else:
            o = F.scaled_dot_product_attention(q, kk, v, is_causal=True)
        o = o.reshape(B, k, self.h, T, self.dh).permute(0, 3, 1, 2, 4)
        o = o.reshape(B, T, k, self.d_op)
        return torch.einsum("btko,kdo->btkd", o, self.O)


def chunk_gated_delta(q, k, v, alpha, beta, chunk: int = 16):
    """Чанковая форма той же рекуррентности (точная алгебра).

    q,k,v: [BH,T,dh]; alpha,beta: [BH,T].
      gamma_t = prod_{s<=t} alpha_s, R[t,s] = gamma_t/gamma_s
      (I + L) E = v - gamma_t (M k_t),  L[t,s] = beta_s R[t,s] (k_t . k_s), s<t
      c_s = beta_s E_s,  p_s = c_s / gamma_s
      o_t = gamma_t (M q_t + sum_{s<=t} p_s (k_s . q_t))
      M <- gamma_C (M + sum_s p_s k_s^T)
    """
    BH, T, dh = q.shape
    M = q.new_zeros(BH, dh, dh)
    out = q.new_zeros(BH, T, dh)
    eye = torch.eye(chunk, device=q.device, dtype=q.dtype).expand(BH, chunk, chunk)
    for s0 in range(0, T, chunk):
        s1 = min(s0 + chunk, T)
        C = s1 - s0
        qc, kc, vc = q[:, s0:s1], k[:, s0:s1], v[:, s0:s1]
        ac, bc = alpha[:, s0:s1], beta[:, s0:s1]
        logg = torch.cumsum(torch.log(ac.clamp_min(1e-8)), 1)
        gamma = torch.exp(logg)
        KK = torch.bmm(kc, kc.transpose(1, 2))
        R = torch.exp(logg.unsqueeze(2) - logg.unsqueeze(1))      # [BH,C,C] R[t,s]
        L = (KK * R * bc.unsqueeze(1)).tril(-1)
        A = L + eye[:, :C, :C]
        D = vc - gamma.unsqueeze(-1) * torch.bmm(kc, M.transpose(1, 2))
        E = torch.linalg.solve_triangular(A, D, upper=False)
        p = (bc.unsqueeze(-1) * E) / gamma.unsqueeze(-1)
        KQ = torch.bmm(kc, qc.transpose(1, 2)).triu(0)           # [s,t], s<=t
        o = torch.bmm(p.transpose(1, 2), KQ).transpose(1, 2)
        o = o + torch.bmm(qc, M.transpose(1, 2))
        out[:, s0:s1] = gamma.unsqueeze(-1) * o
        M = gamma[:, -1].unsqueeze(-1).unsqueeze(-1) * (M + torch.bmm(p.transpose(1, 2), kc))
    return out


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


class Conv2DGroup(nn.Module):
    def __init__(self, d, k_t, k_d):
        super().__init__()
        self.k_t, self.k_d = k_t, k_d
        self.w_omega = nn.Linear(d, 1)
        self.w = nn.Parameter(torch.zeros(k_t, k_d, d))
        self.rho = nn.Parameter(torch.full((k_d,), 2.197))
        self.wo = nn.Linear(d, d, bias=False)

    def forward(self, u, hist):
        T = u.shape[1]
        acc = u.new_zeros(u.shape)
        for c in range(self.k_d):
            if c >= len(hist) + 1:
                break
            src = u if c == 0 else hist[-c]
            omega = 2.0 * torch.sigmoid(self.w_omega(src))
            lam = torch.sigmoid(self.rho[c])
            for a in range(self.k_t):
                if a >= T:
                    break
                if a == 0:
                    hs, ws = src, omega
                else:
                    hs = F.pad(src, (0, 0, a, 0))[:, :T]
                    ws = F.pad(omega, (0, 0, a, 0))[:, :T]
                acc = acc + (lam ** a) * self.w[a, c] * ws * hs
        return self.wo(acc)


# --------------------------------------------------------------------------
# полосной слой


HETERO = ("skip", "attn", ("delta", 0.999), ("delta", 0.9), ("conv", 8), "attn")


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
    skip_op: str = "zero"
    k_t: int = 4
    k_d: int = 2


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
        self.theta = nn.Parameter(torch.zeros(n, n))
        self.register_buffer("mask", _mask(n, layer))
        em = torch.ones(1, 1, n, 1)
        em[0, 0, 0, 0] = 0.0
        self.register_buffer("emask", em)
        self.register_buffer("gmask", em.clone())
        self.rgain = nn.Parameter(torch.ones(n, d))
        self.Wr = nn.Parameter(torch.empty(n, d, d))
        nn.init.normal_(self.Wr, std=0.02)
        self.we = nn.Parameter(torch.zeros(n, d, d)) if cfg.erase == "e1" else None
        self.wg = nn.Parameter(torch.zeros(n, d, d)) if cfg.erase == "e1" else None
        self.be = nn.Parameter(torch.full((n, d), -4.0)) if cfg.erase == "e1" else None
        self.bg = nn.Parameter(torch.zeros(n, d)) if cfg.erase == "e1" else None
        self.we2 = nn.Parameter(torch.zeros(n, d, d)) if cfg.erase == "e1" else None
        self.wg2 = nn.Parameter(torch.zeros(n, d, d)) if cfg.erase == "e1" else None
        self.be2 = nn.Parameter(torch.full((n, d), -4.0)) if cfg.erase == "e1" else None
        self.bg2 = nn.Parameter(torch.zeros(n, d)) if cfg.erase == "e1" else None
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = FFN(cfg.d_model, cfg.ffn_hidden)
        self.groups, self.owner = self._build(cfg)

    def _build(self, cfg):
        groups, owner = {}, {}
        kinds = [t if isinstance(t, tuple) else (t,) for t in cfg.lane_types]
        for kind in ("skip", "attn", "delta", "conv", "conv2d"):
            idx = [i for i, t in enumerate(kinds) if t[0] == kind]
            if not idx:
                continue
            if kind == "conv2d":
                mod = Conv2DGroup(cfg.d_lane, cfg.k_t, cfg.k_d)
                groups["conv2d"] = mod
                for i in idx:
                    owner[i] = ("conv2d", 0)
                continue
            if kind == "conv":
                for ker in sorted({kinds[i][1] for i in idx}):
                    sub = [i for i in idx if kinds[i][1] == ker]
                    groups[f"conv{ker}"] = ConvGroup(len(sub), cfg.d_lane, cfg.d_op, ker)
                    for pos, i in enumerate(sub):
                        owner[i] = (f"conv{ker}", pos)
                continue
            if kind == "skip":
                mod = SkipGroup()
            elif kind == "attn":
                mod = AttnGroup(len(idx), cfg.d_lane, cfg.d_op, cfg.op_heads, cfg.window)
            else:
                mod = DeltaGroup(len(idx), cfg.d_lane, cfg.d_op, cfg.op_heads,
                                 [kinds[i][1] for i in idx])
            groups[kind] = mod
            for pos, i in enumerate(idx):
                owner[i] = (kind, pos)
        return nn.ModuleDict(groups), owner

    def forward(self, X, hist):
        cfg = self.cfg
        n, d = cfg.n_lanes, cfg.d_lane
        xn = X * self.rgain * torch.rsqrt(X.pow(2).mean(-1, keepdim=True) + 1e-6)
        a = torch.softmax(self.theta + self.mask, -1)
        u = torch.einsum("ij,btjd->btid", a, xn)
        gate = torch.sigmoid(torch.einsum("btid,ide->btie", xn, self.Wr) + 2.0)
        u = gate * u
        delta = u.new_zeros(u.shape)
        for key, mod in self.groups.items():
            idx = [i for i, o in self.owner.items() if o[0] == key]
            if not idx:
                continue
            if key == "skip":
                delta[:, :, idx] = u[:, :, idx]
            elif key == "conv2d":
                i = idx[0]
                delta[:, :, i] = mod(u[:, :, i], hist[i])
                hist[i] = (hist[i] + [u[:, :, i]])[-cfg.k_d:]
            else:
                sub = mod(u[:, :, idx])
                delta[:, :, idx] = sub
        X = self._write(X, delta, False)
        y = self.ffn(self.ffn_norm(X.reshape(-1, cfg.d_model))).view(-1, X.shape[1], n, d)
        return self._write(X, y, True)

    def _write(self, X, delta, second):
        cfg = self.cfg
        if cfg.erase == "none":
            e = 0.0
            g = 1.0
        else:
            we, wg = (self.we2, self.wg2) if second else (self.we, self.wg)
            be, bg = (self.be2, self.bg2) if second else (self.be, self.bg)
            z = delta * torch.rsqrt(delta.pow(2).mean(-1, keepdim=True) + 1e-6)
            e = torch.sigmoid(torch.einsum("btid,ide->btie", z, we) - 4.0)
            g = 2.0 * torch.sigmoid(torch.einsum("btid,ide->btie", z, wg))
            e = e * self.emask
            g = g * self.gmask + (1.0 - self.gmask)
        return (1.0 - e) * X + g * delta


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
        hist = [[] for _ in range(cfg.n_lanes)]
        for blk in self.blocks:
            X = blk(X, hist)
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
        self.kinds = []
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
            self.kinds.append(kind)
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


def build(variant: str, vocab_size: int, max_len: int, ffn_hidden: int,
          d_model: int = 192, d_lane: int = 32, n_lanes: int = 6,
          n_layers: int = 4, window: int = 0):
    common = dict(vocab_size=vocab_size, max_len=max_len, d_model=d_model,
                  n_lanes=n_lanes, d_lane=d_lane, ffn_hidden=ffn_hidden,
                  n_layers=n_layers, window=window)
    if variant == "B0":
        return PlainStack(LaneConfig(**common), n_layers=n_layers)
    if variant == "H_alt":
        return HybridStack(LaneConfig(**common))
    presets = {
        "B3": dict(lane_types=("skip",) + ("attn",) * (n_lanes - 1), erase="none"),
        "L1": dict(lane_types=HETERO[:n_lanes], erase="e1"),
        "L1_noE": dict(lane_types=HETERO[:n_lanes], erase="none"),
    }
    return LaneStream(LaneConfig(**{**common, **presets[variant]}))
