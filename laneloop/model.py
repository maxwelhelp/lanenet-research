"""LaneLoop: fixed typed lanes, erasing writes and a looped body.

Реализация плана от 2026-12-11 (см. README.md). Один файл содержит и LaneLoop,
и все базы, чтобы сравнение шло при одинаковом FFN, нормировании и бюджете
параметров.

Варианты (см. build()):
  B0  обычный стек трансформеров (prologue + 8 блоков)
  B1  DeltaLoop из model (1).py (gates=on, R=2)
  B2  классический цикл: L блоков, применённых R раз с общими весами
  B3  гомогенные полосы (все G), sparse-read, без стирания, R=1
  L1  гетерогенные полосы, без стирания, R=1
  L2  L1 + стирание E1, R=1
  L3  L2 + цикл R=2
  L4  L3 + 2D-полоса P
  L5  L3 со стиранием E2 (адресное)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# базовые модули


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class CausalSelfAttention(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        assert d % n_heads == 0, (d, n_heads)
        self.h, self.dh = n_heads, d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(out.transpose(1, 2).reshape(B, T, d))


class FFN(nn.Module):
    """GELU-FFN с явной шириной: позволяет точно выравнивать параметры."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    def __init__(self, d: int, n_heads: int, ffn_hidden: int):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn = CausalSelfAttention(d, n_heads)
        self.ffn = FFN(d, ffn_hidden)

    def forward(self, h):
        h = h + self.attn(self.n1(h))
        h = h + self.ffn(self.n2(h))
        return h


class DWConv(nn.Module):
    """Каузальная depthwise-свёртка по времени."""

    def __init__(self, channels: int, kernel: int):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(channels, channels, kernel, groups=channels, bias=True)

    def forward(self, x):  # [B,T,C]
        y = self.conv(F.pad(x.transpose(1, 2), (self.kernel - 1, 0)))
        return y[:, :, : x.shape[1]].transpose(1, 2)


# --------------------------------------------------------------------------
# операторы полос: [B,T,d_lane] -> [B,T,d_lane]


class SkipOp(nn.Module):
    kind = "skip"
    needs_hist = False

    def forward(self, u, hist=None):
        return u


class AttnOp(nn.Module):
    kind = "attn"
    needs_hist = False

    def __init__(self, d: int, d_op: int, heads: int):
        super().__init__()
        self.h, self.dh, self.d_op = heads, d_op // heads, d_op
        self.qkv = nn.Linear(d, 3 * d_op, bias=False)
        self.proj = nn.Linear(d_op, d, bias=False)

    def forward(self, u, hist=None):
        B, T, _ = u.shape
        q, k, v = self.qkv(u).split(self.d_op, dim=2)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(o.transpose(1, 2).reshape(B, T, self.d_op))


class DeltaOp(nn.Module):
    """Gated delta rule: S_t = a_t S_{t-1}(I - b_t k k^T) + b_t v k^T, o = S q.

    a, b — скаляры на голову и токен. k, q нормируются (L2).
    """

    kind = "delta"
    needs_hist = False

    def __init__(self, d: int, d_op: int, heads: int, alpha0: float):
        super().__init__()
        self.h, self.dh, self.d_op = heads, d_op // heads, d_op
        self.w_in = nn.Linear(d, 3 * d_op, bias=False)
        self.dw = DWConv(3 * d_op, 4)
        self.w_beta = nn.Linear(d, heads)
        self.w_alpha = nn.Linear(d, heads)
        self.w_out = nn.Linear(d_op, d, bias=False)
        self.w_gate = nn.Linear(d, d_op)
        nn.init.constant_(self.w_gate.bias, 2.0)
        nn.init.zeros_(self.w_alpha.weight)
        nn.init.constant_(self.w_alpha.bias, math.log(1.0 / alpha0 - 1.0))

    def forward(self, u, hist=None):
        B, T, _ = u.shape
        qkv = F.silu(self.dw(self.w_in(u)))
        q, k, v = qkv.split(self.d_op, dim=2)
        q = F.normalize(q.view(B, T, self.h, self.dh), dim=-1).transpose(1, 2)
        k = F.normalize(k.view(B, T, self.h, self.dh), dim=-1).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        beta = torch.sigmoid(self.w_beta(u)).transpose(1, 2)             # [B,h,T]
        alpha = torch.exp(-F.softplus(self.w_alpha(u))).transpose(1, 2)
        S = u.new_zeros(B, self.h, self.dh, self.dh)
        outs = []
        for t in range(T):
            kt = k[:, :, t]
            vt = v[:, :, t]
            at = alpha[:, :, t].unsqueeze(-1).unsqueeze(-1)
            bt = beta[:, :, t].unsqueeze(-1).unsqueeze(-1)
            read = torch.einsum("bhvk,bhk->bhv", S, kt).unsqueeze(-1)
            S = at * (S - bt * read * kt.unsqueeze(-2)) \
                + bt * vt.unsqueeze(-1) * kt.unsqueeze(-2)
            outs.append(torch.einsum("bhvk,bhk->bhv", S, q[:, :, t]))
        o = torch.stack(outs, dim=2).transpose(1, 2).reshape(B, T, self.d_op)
        o = F.rms_norm(o, (self.d_op,)) * torch.sigmoid(self.w_gate(u))
        return self.w_out(o)


class ConvOp(nn.Module):
    kind = "conv"
    needs_hist = False

    def __init__(self, d: int, d_op: int, kernel: int):
        super().__init__()
        self.wa = nn.Linear(d, d_op, bias=False)
        self.wb = nn.Linear(d, d_op, bias=False)
        self.dw = DWConv(d_op, kernel)
        self.wo = nn.Linear(d_op, d, bias=False)

    def forward(self, u, hist=None):
        return self.wo(F.silu(self.wa(u)) * self.dw(self.wb(u)))


class Conv2DOp(nn.Module):
    """2D-полоса: свёртка по (позиция x глобальный шаг) с важностью клетки.

    delta_t = W_o sum_{c<Kd} sum_{a<Kt} omega[s-c, t-a] * lambda_c^a * w[a,c] * H[s-c, t-a]
    Источник только a >= 0 (позиции <= t), иначе утечка из будущего.
    """

    kind = "conv2d"
    needs_hist = True

    def __init__(self, d: int, d_op: int, k_t: int, k_d: int):
        super().__init__()
        self.k_t, self.k_d = k_t, k_d
        self.w_omega = nn.Linear(d, 1)
        self.w = nn.Parameter(torch.zeros(k_t, k_d, d))
        self.rho = nn.Parameter(torch.full((k_d,), 2.197))   # sigmoid(2.197)=0.9
        self.wo = nn.Linear(d, d, bias=False)

    def forward(self, u, hist):
        T = u.shape[1]
        acc = u.new_zeros(u.shape)
        for c in range(self.k_d):
            if c >= len(hist) + 1:
                break
            src = u if c == 0 else hist[-c]
            omega = 2.0 * torch.sigmoid(self.w_omega(src))    # [B,T,1]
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
# LaneLoop


HETERO = ("skip", "attn", ("delta", 0.999), ("delta", 0.9), ("conv", 8), ("conv", 4))
HETERO_P = ("skip", "attn", ("delta", 0.999), ("delta", 0.9), ("conv", 8), ("conv2d",))


@dataclass
class LaneConfig:
    vocab_size: int = 41
    max_len: int = 32
    d_model: int = 192
    n_heads: int = 6
    n_lanes: int = 6
    d_lane: int = 32
    d_op: int = 64
    op_heads: int = 2
    lane_types: tuple = HETERO
    n_layers: int = 4
    n_cycles: int = 1
    n_prologue: int = 1
    ffn_hidden: int = 512
    erase: str = "e1"            # none | e1 | e2
    read: str = "static"         # static | dynamic
    skip_op: str = "copy"        # copy (delta = u) | zero
    lambda_aux: float = 0.3
    k_t: int = 4
    k_d: int = 2


def lane_source_mask(n_lanes: int, layer: int) -> list[list[int]]:
    mask = []
    for i in range(n_lanes):
        if i == 0:
            mask.append([0])                     # чистый путь читает себя
        else:
            partner = 1 + ((i + layer) % (n_lanes - 1))
            mask.append(sorted({0, i, partner}))
    return mask


class LaneLoop(nn.Module):
    def __init__(self, cfg: LaneConfig):
        super().__init__()
        self.cfg = cfg
        d, n = cfg.d_model, cfg.n_lanes
        assert n * cfg.d_lane == d, (n, cfg.d_lane, d)
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.pos_emb = nn.Embedding(cfg.max_len, d)
        self.prologue = nn.ModuleList(
            Block(d, cfg.n_heads, cfg.ffn_hidden) for _ in range(cfg.n_prologue))
        self.ops = nn.ModuleList(self._make_op(t) for t in cfg.lane_types)
        self.lane_norm = RMSNorm(cfg.d_lane)
        self.read_gate = nn.ModuleList(nn.Linear(cfg.d_lane, cfg.d_lane) for _ in range(n))
        self.theta = nn.Parameter(torch.zeros(cfg.n_layers, cfg.n_cycles, n, n))
        self.masks = [lane_source_mask(n, l) for l in range(cfg.n_layers)]
        self.write_norm = RMSNorm(cfg.d_lane)
        self.gates1 = self._make_gates()
        self.gates2 = self._make_gates()
        self.ffn_norm = RMSNorm(d)
        self.ffn = FFN(d, cfg.ffn_hidden)
        self.exit_w = nn.Parameter(torch.zeros(cfg.n_cycles, n))
        self.ablate_lane = None
        self.final_norm = RMSNorm(cfg.d_lane)
        self.head = nn.Linear(cfg.d_lane, cfg.vocab_size, bias=False)
        self.apply(LaneLoop._init)
        for m in self.read_gate:
            nn.init.zeros_(m.weight)
            nn.init.constant_(m.bias, 2.0)
        if cfg.read == "dynamic":
            self.q_dyn = nn.ModuleList(
                nn.Linear(cfg.d_lane, cfg.d_lane, bias=False) for _ in range(n))

    def _make_op(self, t):
        cfg = self.cfg
        kind = t[0] if isinstance(t, tuple) else t
        if kind == "skip":
            return SkipOp()
        if kind == "attn":
            return AttnOp(cfg.d_lane, cfg.d_op, cfg.op_heads)
        if kind == "delta":
            return DeltaOp(cfg.d_lane, cfg.d_op, cfg.op_heads, alpha0=t[1])
        if kind == "conv":
            return ConvOp(cfg.d_lane, cfg.d_op, kernel=t[1])
        if kind == "conv2d":
            return Conv2DOp(cfg.d_lane, cfg.d_op, cfg.k_t, cfg.k_d)
        raise ValueError(kind)

    def _make_gates(self):
        n, d = self.cfg.n_lanes, self.cfg.d_lane
        if self.cfg.erase == "none":
            return nn.ModuleList()
        if self.cfg.erase == "e1":
            we = nn.ModuleList(nn.Linear(d, d) for _ in range(n))
            wg = nn.ModuleList(nn.Linear(d, d) for _ in range(n))
            for m in we:
                nn.init.zeros_(m.weight)
                nn.init.constant_(m.bias, -4.0)
            for m in wg:
                nn.init.zeros_(m.weight)
                nn.init.constant_(m.bias, 0.0)
            return nn.ModuleList([we, wg])
        if self.cfg.erase == "e2":
            wk = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(n))
            wb = nn.ModuleList(nn.Linear(d, 1) for _ in range(n))
            wg = nn.ModuleList(nn.Linear(d, d) for _ in range(n))
            for m in wb:
                nn.init.zeros_(m.weight)
                nn.init.constant_(m.bias, -4.0)
            for m in wg:
                nn.init.zeros_(m.weight)
                nn.init.constant_(m.bias, 0.0)
            return nn.ModuleList([wk, wb, wg])
        raise ValueError(self.cfg.erase)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    # ---- чтение / запись

    def read(self, x, layer, cycle):
        cfg = self.cfg
        z = self.lane_norm(x)
        out = []
        for i in range(cfg.n_lanes):
            src = self.masks[layer][i]
            w = torch.softmax(self.theta[layer, cycle, i, src], 0)
            mix = (z[src] * w.view(-1, 1, 1, 1)).sum(0)
            if cfg.read == "dynamic":
                mix = mix + (self.q_dyn[i](z[i]) * mix).tanh()
            out.append(torch.sigmoid(self.read_gate[i](z[i])) * mix)
        return torch.stack(out)

    def write(self, x, delta, gates):
        cfg = self.cfg
        z = self.write_norm(delta)
        out = []
        for i in range(cfg.n_lanes):
            if i == self.ablate_lane:
                out.append(torch.zeros_like(x[i]))
            elif i == 0:                                # полоса 0: e=0, g=1
                out.append(x[i] + delta[i])
            elif cfg.erase == "none":
                out.append(x[i] + delta[i])
            elif cfg.erase == "e1":
                we, wg = gates
                e = torch.sigmoid(we[i](z[i]) - 4.0)
                g = 2.0 * torch.sigmoid(wg[i](z[i]))
                out.append((1.0 - e) * x[i] + g * delta[i])
            else:
                wk, wb, wg = gates
                k = F.normalize(wk[i](z[i]), dim=-1)
                beta = 2.0 * torch.sigmoid(wb[i](z[i]) - 4.0)
                g = 2.0 * torch.sigmoid(wg[i](z[i]))
                proj = (k * x[i]).sum(-1, keepdim=True)
                out.append(x[i] - beta * k * proj + g * delta[i])
        return torch.stack(out)

    def lane_layer(self, x, layer, cycle, hist):
        cfg = self.cfg
        u = self.read(x, layer, cycle)
        deltas = []
        for i, op in enumerate(self.ops):
            if op.needs_hist:
                deltas.append(op(u[i], hist[i]))
                hist[i] = (hist[i] + [u[i]])[-cfg.k_d:]
            else:
                deltas.append(op(u[i]))
        delta = torch.stack(deltas)
        if cfg.skip_op == "zero":
            delta = torch.cat([torch.zeros_like(delta[:1]), delta[1:]], 0)
        x = self.write(x, delta, self.gates1)
        B, T = x.shape[1], x.shape[2]
        h = x.permute(1, 2, 0, 3).reshape(B, T, cfg.d_model)
        y = self.ffn(self.ffn_norm(h))
        y = y.reshape(B, T, cfg.n_lanes, cfg.d_lane).permute(2, 0, 1, 3)
        return self.write(x, y, self.gates2)

    def forward(self, tokens, diag=False):
        cfg = self.cfg
        B, T = tokens.shape
        x = self.tok_emb(tokens) + self.pos_emb.weight[None, :T]
        for blk in self.prologue:
            x = blk(x)
        lanes = x.reshape(B, T, cfg.n_lanes, cfg.d_lane).permute(2, 0, 1, 3).contiguous()
        need_hist = any(o.needs_hist for o in self.ops)
        info = {"lane_norm": [], "erase": []}
        logits = []
        for r in range(cfg.n_cycles):
            hist = [[] for _ in range(cfg.n_lanes)] if need_hist else None
            for l in range(cfg.n_layers):
                lanes = self.lane_layer(lanes, l, r, hist)
                if diag:
                    info["lane_norm"].append(lanes.detach().norm(dim=-1).mean((1, 2)))
            w = torch.softmax(self.exit_w[r], 0).view(-1, 1, 1, 1)
            z = (lanes * w).sum(0)
            logits.append(self.head(self.final_norm(z)))
        if diag:
            info["exit_w"] = torch.softmax(self.exit_w, -1).detach()
        return logits, info


# --------------------------------------------------------------------------
# базы


class PlainStack(nn.Module):
    """B0 (cycles=1) и B2 (cycles=R, общие веса тела)."""

    def __init__(self, cfg: LaneConfig, n_blocks: int, cycles: int):
        super().__init__()
        self.cycles = cycles
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        self.prologue = nn.ModuleList(
            Block(cfg.d_model, cfg.n_heads, cfg.ffn_hidden) for _ in range(cfg.n_prologue))
        self.body = nn.ModuleList(
            Block(cfg.d_model, cfg.n_heads, cfg.ffn_hidden) for _ in range(n_blocks))
        self.final_norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(LaneLoop._init)

    def forward(self, tokens, diag=False):
        B, T = tokens.shape
        x = self.tok_emb(tokens) + self.pos_emb.weight[None, :T]
        for blk in self.prologue:
            x = blk(x)
        logits = []
        for r in range(self.cycles):
            for blk in self.body:
                x = blk(x)
            logits.append(self.head(self.final_norm(x)))
        return logits, {}


@dataclass
class DeltaLoopConfig:
    vocab_size: int = 41
    max_len: int = 32
    d_model: int = 192
    n_heads: int = 6
    n_prologue: int = 1
    n_blocks: int = 2
    layers_per_block: int = 2
    n_epilogue: int = 1
    cycles: int = 2
    ffn_hidden: int = 512
    write_mode: str = "scatter"
    chan_write_gate: bool = True
    read_gate: bool = True
    gamma_w_init: float = 0.1


class DeltaLoopBank(nn.Module):
    def __init__(self, cfg: DeltaLoopConfig):
        super().__init__()
        self.cfg = cfg
        self.d = cfg.d_model
        self.norm_k = RMSNorm(cfg.d_model)
        self.norm_v = RMSNorm(cfg.d_model)
        self.q_recv = nn.Parameter(torch.zeros(cfg.n_blocks + 1, cfg.d_model))
        self.q_send = nn.Parameter(torch.zeros(cfg.n_blocks, cfg.d_model))
        if cfg.write_mode == "scatter":
            self.w_write = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.gamma_w = nn.Parameter(torch.full((cfg.d_model,), cfg.gamma_w_init))
            self.chan_gate = nn.Linear(cfg.d_model, cfg.d_model)
            nn.init.constant_(self.chan_gate.bias, 2.0)
        self.rgate = nn.Linear(cfg.d_model, cfg.d_model)
        nn.init.constant_(self.rgate.bias, 2.0)
        self._slots: list[torch.Tensor] = []

    def reset(self, anchor):
        self._slots = [anchor]

    def read(self, role_idx, cur):
        S = torch.stack(self._slots, dim=0)
        K = self.norm_k(S)
        q = self.q_recv[role_idx]
        logits = torch.einsum("d,nbtd->nbt", q, K) / math.sqrt(self.d)
        w = logits.softmax(0)
        V = self.norm_v(S)
        out = torch.einsum("nbt,nbtd->btd", w, V)
        return out * torch.sigmoid(self.rgate(cur))

    def write(self, delta, sender_blk):
        if self.cfg.write_mode == "scatter":
            S = torch.stack(self._slots, dim=0)
            K = self.norm_k(S)
            logits = torch.einsum("d,nbtd->nbt",
                                  self.q_send[sender_blk], K) / math.sqrt(self.d)
            beta = logits.softmax(0)
            wd = self.w_write(delta) * torch.sigmoid(self.chan_gate(delta))
            self._slots = [s + self.gamma_w * b.unsqueeze(-1) * wd
                           for s, b in zip(self._slots, beta)]
        self._slots.append(delta)


class DeltaLoopModel(nn.Module):
    def __init__(self, cfg: DeltaLoopConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.pos_emb = nn.Embedding(cfg.max_len, d)
        self.prologue = nn.ModuleList(
            Block(d, cfg.n_heads, cfg.ffn_hidden) for _ in range(cfg.n_prologue))
        self.core = nn.ModuleList(
            [nn.ModuleList(Block(d, cfg.n_heads, cfg.ffn_hidden)
                           for _ in range(cfg.layers_per_block))
             for _ in range(cfg.n_blocks)])
        self.epilogue = nn.ModuleList(
            Block(d, cfg.n_heads, cfg.ffn_hidden) for _ in range(cfg.n_epilogue))
        self.final_norm = RMSNorm(d)
        self.head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.bank = DeltaLoopBank(cfg)
        self.apply(LaneLoop._init)
        nn.init.zeros_(self.bank.q_recv)
        nn.init.zeros_(self.bank.q_send)

    def forward(self, tokens, diag=False):
        cfg = self.cfg
        B, T = tokens.shape
        x = self.tok_emb(tokens) + self.pos_emb.weight[None, :T]
        for lyr in self.prologue:
            x = lyr(x)
        self.bank.reset(x)
        logits = []
        for r in range(cfg.cycles):
            h = x
            for bi, blk in enumerate(self.core):
                h = self.bank.read(bi, h)
                partial = None
                for lyr in blk:
                    d1 = lyr.attn(lyr.n1(h))
                    h = h + d1
                    d2 = lyr.ffn(lyr.n2(h))
                    h = h + d2
                    dlt = d1 + d2
                    partial = dlt if partial is None else partial + dlt
                self.bank.write(partial, bi)
            z = self.bank.read(cfg.n_blocks, h)
            for lyr in self.epilogue:
                z = lyr(z)
            logits.append(self.head(self.final_norm(z)))
        return logits, {}


# --------------------------------------------------------------------------
# фабрика


def build(variant: str, vocab_size: int, max_len: int, ffn_hidden: int,
          d_model: int = 192, d_lane: int = 32, n_lanes: int = 6,
          n_layers: int = 4, cycles: int | None = None, skip_op: str = "copy",
          erase_override: str | None = None, types_override=None):
    common = dict(vocab_size=vocab_size, max_len=max_len, d_model=d_model,
                  n_lanes=n_lanes, d_lane=d_lane, ffn_hidden=ffn_hidden,
                  skip_op=skip_op)
    lane = lambda **kw: LaneLoop(LaneConfig(**{**common, **kw}))
    if variant == "B0":
        return PlainStack(LaneConfig(**common), n_blocks=8, cycles=1)
    if variant == "B2":
        return PlainStack(LaneConfig(**common), n_blocks=n_layers,
                          cycles=cycles or 2)
    if variant == "B1":
        return DeltaLoopModel(DeltaLoopConfig(
            vocab_size=vocab_size, max_len=max_len, d_model=d_model,
            ffn_hidden=ffn_hidden, cycles=cycles or 2))
    presets = {
        "B3": dict(lane_types=("attn",) * n_lanes, erase="none", n_cycles=cycles or 1),
        "L1": dict(lane_types=HETERO[:n_lanes], erase="none", n_cycles=cycles or 1),
        "L2": dict(lane_types=HETERO[:n_lanes], erase="e1", n_cycles=cycles or 1),
        "L3": dict(lane_types=HETERO[:n_lanes], erase="e1", n_cycles=cycles or 2),
        "L4": dict(lane_types=HETERO_P, erase="e1", n_cycles=cycles or 2),
        "L5": dict(lane_types=HETERO[:n_lanes], erase="e2", n_cycles=cycles or 2),
    }
    kw = dict(presets[variant])
    if types_override is not None:
        kw["lane_types"] = types_override
    if erase_override is not None:
        kw["erase"] = erase_override
    return LaneLoop(LaneConfig(**{**common, **kw}))
