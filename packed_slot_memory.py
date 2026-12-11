"""Eight logical records in four physical slots with two fields each."""

import torch
from torch import nn
from torch.nn import functional as F

from depth_task import ENTITIES
from slot_memory import fold_affine
from slot_task import PACKED_KEYS, SLOTS


PACKED_MODES = ("replace-whole", "correct-whole", "replace-field", "add-field", "correct-field", "context-add-field")


class PackedSlotMemory(nn.Module):
    def __init__(self, mode, width):
        super().__init__()
        if mode not in PACKED_MODES or width < 2 or width % 2:
            raise ValueError("packed memory expects two equal fields")
        self.mode = mode
        self.width = width
        self.address = None
        half = width // 2
        self.value = nn.Embedding(ENTITIES, half)
        self.decoder = nn.Sequential(nn.LayerNorm(half), nn.Linear(half, ENTITIES))
        if not mode.startswith("replace"):
            self.gate = nn.Linear(half, half)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        if mode == "context-add-field":
            self.old_scale = nn.Parameter(torch.zeros(half))

    def fields(self, tags):
        return F.one_hot(tags % 2, num_classes=2).unsqueeze(-1)

    def initialize(self, tags, values):
        physical = F.one_hot(tags // 2, num_classes=SLOTS).to(self.value.weight.dtype)
        fields = (self.fields(tags) * self.value(values).unsqueeze(-2)).flatten(-2)
        return torch.einsum("bks,bkd->bsd", physical, fields)

    def coefficients(self, tags, values):
        candidate = self.value(values)
        field = self.fields(tags)
        physical = F.one_hot(tags // 2, num_classes=SLOTS).to(candidate.dtype).unsqueeze(-1)
        if self.mode.startswith("replace"):
            gain = torch.ones_like(candidate)
        else:
            gain = self.gate(candidate).sigmoid()
        targeted = (field * gain.unsqueeze(-2)).flatten(-2).unsqueeze(2)
        write = physical * targeted * (field * candidate.unsqueeze(-2)).flatten(-2).unsqueeze(2)
        if self.mode == "add-field":
            keep = torch.ones_like(write)
        elif self.mode == "context-add-field":
            keep = 1 + physical * targeted * self.old_scale.repeat(2)
        elif self.mode.endswith("-whole"):
            shared_gain = gain.repeat(1, 1, 2).unsqueeze(2)
            keep = 1 - physical * shared_gain
        else:
            keep = 1 - physical * targeted
        return keep, write

    def step(self, state, tags, values):
        keep, write = self.coefficients(tags[:, None], values[:, None])
        return state * keep[:, 0] + write[:, 0]

    def store(self, tags, values, streaming=False):
        if streaming:
            state = self.value.weight.new_zeros(len(tags), SLOTS, self.width)
            for index in range(PACKED_KEYS):
                key = tags[:, index:index + 1]
                mask = F.one_hot(key[:, 0] // 2, num_classes=SLOTS)[:, :, None] * (
                    self.fields(key).expand(-1, -1, -1, self.width // 2).flatten(-2))
                state = state * (1 - mask) + self.initialize(key, values[:, index:index + 1])
            for index in range(PACKED_KEYS, tags.size(1)):
                state = self.step(state, tags[:, index], values[:, index])
            return state
        initial = self.initialize(tags[:, :PACKED_KEYS], values[:, :PACKED_KEYS])
        keep, write = self.coefficients(tags[:, PACKED_KEYS:], values[:, PACKED_KEYS:])
        return fold_affine(initial, keep, write)

    def forward(self, tags, values, query_tag, force_read=False, force_write=False, streaming=False):
        state = self.store(tags, values, streaming=streaming)
        row = torch.arange(len(tags), device=tags.device)
        target = state[row, query_tag // 2].unflatten(-1, (2, -1))
        return self.decoder(target[row, query_tag % 2])
