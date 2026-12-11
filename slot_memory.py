"""Fixed-capacity memory with exact streaming and vectorized affine updates."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from depth_task import ENTITIES, TAGS
from slot_task import SLOTS


MODES = (
    "fifo", "replace", "add", "correct", "correct-twice", "context-add",
    "learned-replace", "learned-add", "learned-correct", "learned-context-add",
)


class Memory(NamedTuple):
    tags: torch.Tensor
    states: torch.Tensor


class Address(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.embedding = nn.Embedding(TAGS, width)
        self.read_query = nn.Linear(width, width, bias=False)
        self.write_query = nn.Linear(width, width, bias=False)
        self.log_temperature = nn.Parameter(torch.zeros(2))
        nn.init.eye_(self.read_query.weight)
        nn.init.eye_(self.write_query.weight)

    def forward(self, stored, query, writing):
        projection = self.write_query if writing else self.read_query
        keys = F.normalize(self.embedding(stored), dim=-1)
        queries = F.normalize(projection(self.embedding(query)), dim=-1)
        scores = torch.einsum("bud,bkd->buk", queries, keys)
        scale = self.log_temperature[int(writing)].clamp(max=4.5).exp()
        return (scale * scores).softmax(-1)


def tag_match(stored, query):
    return stored[:, None, :] == query[:, :, None]


def fold_affine(initial, keep, write):
    """Evaluate x[t] = a[t] * x[t-1] + b[t] with no Python loop over events."""
    if keep.size(1) == 0:
        return initial
    reversed_product = keep.flip(1).cumprod(1).flip(1)
    suffix = torch.cat((reversed_product[:, 1:], torch.ones_like(keep[:, :1])), dim=1)
    return reversed_product[:, 0] * initial + (suffix * write).sum(1)


class SlotMemory(nn.Module):
    def __init__(self, mode, width):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode.removeprefix("learned-")
        self.value = nn.Embedding(ENTITIES, width)
        self.decoder = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, ENTITIES))
        self.address = Address() if mode.startswith("learned-") else None
        if self.mode not in ("fifo", "replace"):
            self.gate = nn.Linear(width, width)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        if self.mode == "context-add":
            self.old_scale = nn.Parameter(torch.zeros(width))

    def initialize(self, tags, values):
        return Memory(tags, self.value(values))

    def weights(self, stored, query, writing, force_exact=False, hard=False):
        if self.address is not None and not force_exact:
            weight = self.address(stored, query, writing)
            if hard:
                return F.one_hot(weight.argmax(-1), stored.size(1)).to(weight.dtype)
            return weight
        matches = tag_match(stored, query)
        if self.mode == "fifo":
            # For duplicate tags in the queue, choose their latest entry.
            positions = torch.arange(stored.size(1), device=stored.device)
            latest = torch.where(matches, positions, -1).amax(-1, keepdim=True)
            matches = positions == latest
        return matches.to(self.value.weight.dtype)

    def coefficients(self, keys, tags, candidate, force_exact=False, hard=False):
        address = self.weights(keys, tags, writing=True, force_exact=force_exact, hard=hard).unsqueeze(-1)
        strength = address
        if self.mode != "replace":
            strength = strength * self.gate(candidate).sigmoid().unsqueeze(2)
        if self.mode == "correct-twice":
            # Two writes to the same slots with the same target and fixed gain.
            strength = strength * (2 - strength)
        if self.mode == "add":
            keep = torch.ones_like(strength)
        elif self.mode == "context-add":
            keep = 1 + self.old_scale * strength
        else:
            keep = 1 - strength
        return keep, strength * candidate.unsqueeze(2)

    def step(self, memory, tag, value, force_exact=False, hard=False):
        if self.mode == "fifo":
            tags = torch.cat((memory.tags[:, 1:], tag[:, None]), dim=1)
            states = torch.cat((memory.states[:, 1:], self.value(value)[:, None]), dim=1)
            return Memory(tags, states)
        keep, write = self.coefficients(memory.tags, tag[:, None], self.value(value)[:, None], force_exact, hard)
        return Memory(memory.tags, keep[:, 0] * memory.states + write[:, 0])

    def store(self, tags, values, force_exact=False, streaming=False, hard=False):
        if streaming:
            memory = self.initialize(tags[:, :SLOTS], values[:, :SLOTS])
            for step in range(SLOTS, tags.size(1)):
                memory = self.step(memory, tags[:, step], values[:, step], force_exact, hard)
            return memory
        if self.mode == "fifo":
            return self.initialize(tags[:, -SLOTS:], values[:, -SLOTS:])
        memory = self.initialize(tags[:, :SLOTS], values[:, :SLOTS])
        keep, write = self.coefficients(memory.tags, tags[:, SLOTS:], self.value(values[:, SLOTS:]), force_exact, hard)
        return Memory(memory.tags, fold_affine(memory.states, keep, write))

    def read(self, memory, query_tag, force_exact=False, hard=False):
        weights = self.weights(memory.tags, query_tag[:, None], writing=False, force_exact=force_exact, hard=hard)
        return self.decoder(torch.einsum("bk,bkd->bd", weights[:, 0], memory.states))

    def forward(self, tags, values, query_tag, force_write=False, force_read=False, streaming=False,
                hard_read=False, hard_write=False):
        memory = self.store(tags, values, force_exact=force_write, streaming=streaming, hard=hard_write)
        return self.read(memory, query_tag, force_exact=force_read, hard=hard_read)
