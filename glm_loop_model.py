"""Small causal loop with learned shortlist and interchangeable second-pass KV."""

from dataclasses import dataclass
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from glm_loop_task import ENTITIES, KINDS


POLICIES = ("dense", "shared", "local", "refresh-fresh", "reuse-fresh",
            "reuse-old", "refresh-hybrid", "reuse-hybrid", "guard-hybrid")


def causal_index(scores, k):
    t = scores.size(-1)
    mask = torch.ones(t, t, device=scores.device, dtype=torch.bool).tril()
    return scores.masked_fill(~mask, -torch.inf).topk(min(k, t), dim=-1).indices


def gather_bank(bank, indices):
    rows = torch.arange(bank.size(0), device=bank.device)[:, None, None]
    return bank[rows, indices]


def local_index(length, window, device):
    return torch.arange(length, device=device)[:, None] + torch.arange(1 - window, 1, device=device)[None, :]


def indexed_attention(q, banks):
    """banks consists of (gathered K, gathered V, valid mask) tuples."""
    combined = []
    values = []
    for key, value, valid in banks:
        dot = torch.einsum("bthd,btkhd->bthk", q, key) / math.sqrt(q.shape[-1])
        combined.append(dot.masked_fill(~valid[:, :, None, :], -torch.inf))
        values.append(value)
    weights = torch.cat(combined, dim=-1).softmax(dim=-1)
    return torch.einsum("bthk,btkhd->bthd", weights, torch.cat(values, dim=2))


class Block(nn.Module):
    def __init__(self, width, heads, index_width):
        super().__init__()
        self.heads = heads
        self.group = width // heads
        self.norm = nn.LayerNorm(width)
        self.q = nn.Linear(width, width, bias=False)
        self.kv = nn.Linear(width, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.norm_ffn = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.iq = nn.Linear(width, index_width, bias=False)
        self.ik = nn.Linear(width, index_width, bias=False)

    def make_q(self, norm):
        return self.q(norm).unflatten(-1, (self.heads, self.group))

    def make_kv(self, norm):
        return self.kv(norm).unflatten(-1, (2, self.heads, self.group)).unbind(2)

    def rank_scores(self, query_state, key_state):
        query = F.normalize(self.iq(query_state), dim=-1)
        key = F.normalize(self.ik(key_state), dim=-1)
        return 8 * torch.bmm(query, key.transpose(1, 2))

    def dense(self, q, k, v):
        return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                              v.transpose(1, 2), is_causal=True).transpose(1, 2)

    def transform(self, state, attended):
        h = state + self.out(attended.flatten(-2))
        return h + self.ffn(self.norm_ffn(h))

    def first(self, state):
        norm = self.norm(state)
        q = self.make_q(norm)
        k, v = self.make_kv(norm)
        return self.transform(state, self.dense(q, k, v)), (norm, k, v)

    def shortlist(self, norm, old_norm, policy, k_count):
        if policy != "guard-hybrid":
            query_state = old_norm if policy.startswith("reuse") else norm
            key_state = norm if policy == "refresh-fresh" else old_norm
            return causal_index(self.rank_scores(query_state, key_state), k_count)
        kept = causal_index(self.rank_scores(old_norm, old_norm), k_count)
        initial = F.normalize(self.iq(old_norm), dim=-1)
        refined = F.normalize(self.iq(norm), dim=-1)
        rows, positions = ((1 - (initial * refined).sum(-1)) > 0.12).nonzero(as_tuple=True)
        query = refined[rows, positions]
        old_key = F.normalize(self.ik(old_norm), dim=-1)[rows]
        scores = torch.einsum("bd,btd->bt", query, old_key)
        causal = torch.arange(norm.size(1), device=norm.device) <= positions[:, None]
        chosen = scores.masked_fill(~causal, -torch.inf).topk(kept.size(-1), dim=-1).indices
        kept[rows, positions] = chosen
        return kept

    def second(self, state, cache, policy, k_count, window):
        norm = self.norm(state)
        q = self.make_q(norm)
        old_norm, old_k, old_v = cache
        if policy == "dense":
            k, v = self.make_kv(norm)
            return self.transform(state, self.dense(q, k, v))
        if policy == "shared":
            return self.transform(state, self.dense(q, old_k, old_v))
        if policy in ("refresh-fresh", "reuse-fresh", "local", "refresh-hybrid", "reuse-hybrid", "guard-hybrid"):
            fresh_k, fresh_v = self.make_kv(norm)
        t = state.size(1)
        position = torch.arange(t, device=state.device)
        banks = []
        if policy != "local":
            shortlist = self.shortlist(norm, old_norm, policy, k_count)
            k, v = (fresh_k, fresh_v) if policy.endswith("fresh") else (old_k, old_v)
            banks.append((gather_bank(k, shortlist), gather_bank(v, shortlist),
                          shortlist <= position[None, :, None]))
        if policy == "local" or policy.endswith("hybrid"):
            relative = local_index(t, window, state.device)
            indices = relative.clamp_min(0)
            banks.append((fresh_k[:, indices], fresh_v[:, indices],
                          (relative >= 0)[None]))
        return self.transform(state, indexed_attention(q, banks))


@dataclass(frozen=True)
class Shape:
    repeats: int = 1
    untied: bool = False
    gate: str = "none"
    open_gate: bool = False
    cache: str = "dense"
    k_count: int = 8
    window: int = 5


class LoopLookup(nn.Module):
    def __init__(self, shape, width=48):
        super().__init__()
        self.shape = shape
        self.key = nn.Embedding(ENTITIES, width)
        self.value = nn.Embedding(ENTITIES + 1, width, padding_idx=ENTITIES)
        self.kind = nn.Embedding(KINDS, width)
        self.head_norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, ENTITIES)
        self.block = Block(width, 4, 12)
        if shape.untied:
            self.other = deepcopy(self.block)
        if shape.gate in ("shared", "separate"):
            count = 2 if shape.gate == "separate" else 1
            self.gate_norm = nn.LayerNorm(width)
            self.gate_weight = nn.Parameter(torch.zeros(count, width))
            starting_bias = 2.94 if shape.open_gate else -2.2
            self.gate_bias = nn.Parameter(torch.tensor([4.6, starting_bias]))

    def encode(self, records):
        key, value, kind = records.unbind(-1)
        return self.key(key) + self.value(value) + self.kind(kind)

    def damp(self, state, candidate, phase):
        if self.shape.gate == "none":
            return candidate, 1.
        if self.shape.gate == "fixed":
            strength = 1. if phase == 0 else (0.95 if self.shape.open_gate else 0.25)
        else:
            index = phase if self.shape.gate == "separate" else 0
            strength = torch.einsum("btd,d->bt", self.gate_norm(state),
                                    self.gate_weight[index]) + self.gate_bias[phase]
            strength = strength.sigmoid().unsqueeze(-1)
        return state + strength * (candidate - state), strength

    def score(self, state):
        return self.head(self.head_norm(state[:, -1]))

    def forward(self, records, detailed=False, cache_policy=None):
        x = self.encode(records)
        candidate, cache = self.block.first(x)
        first, gate_1 = self.damp(x, candidate, 0)
        if self.shape.repeats == 1:
            logits = self.score(first)
            return (logits, None) if detailed else logits
        second = self.other if self.shape.untied else self.block
        policy = cache_policy or self.shape.cache
        h = second.second(first, cache, policy, self.shape.k_count, self.shape.window)
        final, gate_2 = self.damp(first, h, 1)
        logits = self.score(final)
        if not detailed:
            return logits
        return logits, {"first": self.score(first), "gate_1": gate_1, "gate_2": gate_2,
                        "norm_1": first[:, -1].norm(dim=-1).mean(),
                        "norm_2": final[:, -1].norm(dim=-1).mean()}


def rank_distillation(block, normalized, key_state=None):
    # Supervise a separate low-dimensional index with the full teacher's distribution.
    if key_state is None:
        key_state = normalized
    with torch.no_grad():
        q = block.make_q(normalized)
        k, _ = block.make_kv(key_state)
        scores = torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(block.group)
        length = normalized.size(1)
        valid = torch.ones(length, length, dtype=torch.bool, device=normalized.device).tril()
        teacher = scores.masked_fill(~valid, -torch.inf).softmax(-1).mean(1)
    scores = block.rank_scores(normalized, key_state).masked_fill(~valid, -torch.inf)
    log_weight = F.log_softmax(scores, -1).masked_fill(~valid, 0.)
    return -(teacher * log_weight).sum(-1).mean()
