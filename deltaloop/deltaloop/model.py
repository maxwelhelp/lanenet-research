"""
DeltaLoop Attention — recurrent attention residuals with read-write delta memory.

Reading:  Kimi-style AttnRes. Before each block, the model attends over a bank
          of stored deltas; the mixture REPLACES the block input:
              a_i = softmax( q_role . RMSNorm(slot_i) / sqrt(d) )
              h   = sum_i a_i * RMSNorm(slot_i)
Writing:  after each block, its delta is scattered back into the OLD slots it
          selects with its own query (additive correction, not overwrite),
          and appended as a fresh slot:
              b_i = softmax( q_send . RMSNorm(slot_i) / sqrt(d) )
              slot_i += gamma * b_i * W(delta)
Loop:     the same core blocks are applied `cycles` times over this mutable
          bank. There is no separate carry mechanism: the only channel between
          cycles is the rewritten memory.
Gates:    optional thin input-dependent gates (GR-style, cf. Qwen GR):
          read  — g(cur)  decides, per channel, how much of the bank mixture
                  flows into the block;
          write — g(delta) decides, per channel, how much of the delta is
                  scattered into old slots. Both start near-transparent
                  (sigmoid bias +2 ≈ 0.88), so the model can switch them off.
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


class CausalSelfAttention(nn.Module):
    def __init__(self, d: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d % n_heads == 0
        self.h, self.dh = n_heads, d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.drop(self.proj(out.transpose(1, 2).reshape(B, T, d)))


class FFN(nn.Module):
    def __init__(self, d: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.up = nn.Linear(d, mult * d, bias=False)
        self.down = nn.Linear(mult * d, d, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.down(F.gelu(self.up(x))))


class Block(nn.Module):
    """Pre-norm transformer block that also returns the sum of its deltas."""

    def __init__(self, d: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn = CausalSelfAttention(d, n_heads, dropout)
        self.ffn = FFN(d, dropout=dropout)

    def forward(self, h):
        d1 = self.attn(self.n1(h))
        h = h + d1
        d2 = self.ffn(self.n2(h))
        h = h + d2
        return h, d1 + d2


@dataclass
class DeltaLoopConfig:
    vocab_size: int = 256
    max_len: int = 256
    d_model: int = 192
    n_heads: int = 6
    dropout: float = 0.0
    n_prologue: int = 1            # plain layers before the bank starts
    n_blocks: int = 2              # blocks inside one cycle
    layers_per_block: int = 2
    n_epilogue: int = 1            # plain layers after the last cycle
    cycles: int = 2                # R: how many times the core is applied
    write_mode: str = "scatter"    # "scatter" (write-back) | "none" (read-only)
    read_value_norm: bool = True   # RMSNorm slot values before mixing
    dynamic_query: bool = False    # per-token query: q += Wq(RMSNorm(cur))
    gamma_w_init: float = 0.1      # LayerScale on written corrections
    chan_write_gate: bool = False  # v6: per-channel write gate g(delta)
    read_gate: bool = False        # v6: per-channel read gate g(cur)


class DeltaLoopBank(nn.Module):
    def __init__(self, cfg: DeltaLoopConfig):
        super().__init__()
        self.cfg = cfg
        self.d = cfg.d_model
        self.norm_k = RMSNorm(cfg.d_model)
        self.norm_v = RMSNorm(cfg.d_model)
        self.q_recv = nn.Parameter(torch.zeros(cfg.n_blocks + 1, cfg.d_model))
        self.q_send = nn.Parameter(torch.zeros(cfg.n_blocks, cfg.d_model))
        if cfg.dynamic_query:
            self.norm_q = RMSNorm(cfg.d_model)
            self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        if cfg.write_mode == "scatter":
            self.w_write = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.gamma_w = nn.Parameter(torch.full((cfg.d_model,), cfg.gamma_w_init))
            if cfg.chan_write_gate:
                self.chan_gate = nn.Linear(cfg.d_model, cfg.d_model)
                nn.init.constant_(self.chan_gate.bias, 2.0)   # start ≈0.88
        if cfg.read_gate:
            self.rgate = nn.Linear(cfg.d_model, cfg.d_model)
            nn.init.constant_(self.rgate.bias, 2.0)           # start ≈0.88
        self._slots: list[torch.Tensor] = []

    def reset(self, anchor: torch.Tensor):
        self._slots = [anchor]                        # slot 0 = prologue output

    def read(self, role_idx: int, cur: torch.Tensor | None = None):
        S = torch.stack(self._slots, dim=0)           # [n,B,T,d]
        K = self.norm_k(S)
        q = self.q_recv[role_idx]
        if self.cfg.dynamic_query and cur is not None:
            q = q.view(1, 1, -1) + self.wq(self.norm_q(cur))   # [B,T,d]
            logits = torch.einsum("btd,nbtd->nbt", q, K) / math.sqrt(self.d)
        else:
            logits = torch.einsum("d,nbtd->nbt", q, K) / math.sqrt(self.d)
        w = logits.softmax(0)
        V = self.norm_v(S) if self.cfg.read_value_norm else S
        out = torch.einsum("nbt,nbtd->btd", w, V)
        if self.cfg.read_gate and cur is not None:
            out = out * torch.sigmoid(self.rgate(cur))
        return out

    def write(self, delta: torch.Tensor, sender_blk: int):
        if self.cfg.write_mode == "scatter":
            S = torch.stack(self._slots, dim=0)
            K = self.norm_k(S)
            logits = torch.einsum("d,nbtd->nbt",
                                  self.q_send[sender_blk], K) / math.sqrt(self.d)
            beta = logits.softmax(0)                  # [n,B,T]
            wd = self.w_write(delta)                  # [B,T,d]
            if self.cfg.chan_write_gate:
                wd = wd * torch.sigmoid(self.chan_gate(delta))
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
        self.drop = nn.Dropout(cfg.dropout)
        self.prologue = nn.ModuleList(
            Block(d, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_prologue))
        self.core = nn.ModuleList(
            [nn.ModuleList(Block(d, cfg.n_heads, cfg.dropout)
                           for _ in range(cfg.layers_per_block))
             for _ in range(cfg.n_blocks)])
        self.epilogue = nn.ModuleList(
            Block(d, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_epilogue))
        self.final_norm = RMSNorm(d)
        self.head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.bank = DeltaLoopBank(cfg)
        self.apply(self._init)
        nn.init.zeros_(self.bank.q_recv)   # start: uniform mixtures (Kimi)
        nn.init.zeros_(self.bank.q_send)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def _head_out(self, h):
        for lyr in self.epilogue:
            h, _ = lyr(h)
        return self.head(self.final_norm(h))

    def forward(self, tokens: torch.Tensor):
        """Returns (logits from the LAST cycle, per-cycle hidden states z_r)."""
        cfg = self.cfg
        B, T = tokens.shape
        x = self.drop(self.tok_emb(tokens) + self.pos_emb.weight[None, :T])
        for lyr in self.prologue:
            x, _ = lyr(x)
        self.bank.reset(x)                            # slot 0 = anchor

        zs = []
        for r in range(cfg.cycles):
            h = x
            for bi, blk in enumerate(self.core):
                h = self.bank.read(bi, cur=h)         # READ: mixture replaces input
                partial = None
                for lyr in blk:
                    h, dlt = lyr(h)
                    partial = dlt if partial is None else partial + dlt
                self.bank.write(partial, bi)          # WRITE: scatter + append
            zs.append(self.bank.read(cfg.n_blocks, cur=h))   # exit read

        Z = torch.stack(zs, 0)                        # [R,B,T,d]
        return self._head_out(Z[-1]), Z
