"""Open-gated shared loop with vectorized parallel lane operators."""

from dataclasses import dataclass, field, replace
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from glm_loop_model import Block, LoopLookup, Shape
from series_model import Config, make_operator, rms


WIDTH = 192
ATTENTION_WIDTH = 64
TARGET_PARAMS = 115_000


@dataclass(frozen=True)
class FlowSpec:
    lanes: int = 1
    operators: tuple = ()
    mix: bool = False
    shape: Shape = field(default_factory=Shape)


class FlowBlock(Block):
    def __init__(self, spec, ff_width):
        super().__init__(WIDTH, 4, 12)
        self.q = nn.Linear(WIDTH, ATTENTION_WIDTH, bias=False)
        self.kv = nn.Linear(WIDTH, 2 * ATTENTION_WIDTH, bias=False)
        self.out = nn.Linear(ATTENTION_WIDTH, WIDTH, bias=False)
        self.group = ATTENTION_WIDTH // self.heads
        self.lanes = spec.lanes
        self.ffn = nn.Sequential(nn.Linear(WIDTH, ff_width), nn.GELU(), nn.Linear(ff_width, WIDTH))
        self.operators = nn.ModuleDict()
        if spec.operators:
            lane_width = WIDTH // spec.lanes
            cfg = Config(types=tuple((op,) for op in spec.operators), width=lane_width, op_width=12)
            for kind in sorted(set(spec.operators)):
                slots = torch.tensor([i for i, op in enumerate(spec.operators) if op == kind])
                self.register_buffer("slots_" + kind, slots)
                alpha = [0.95] * len(slots) if kind == "delta" else None
                self.operators[kind] = make_operator(kind, len(slots), cfg, alpha)
            self.read_gain = nn.Parameter(torch.zeros(spec.lanes, lane_width))
        if spec.mix:
            self.mix_logits = nn.Parameter(4.0 * torch.eye(spec.lanes))
        if spec.lanes > 1 and not spec.operators:
            # Pure lanes, with a grouped MLP and the same full-width attention interface.
            raise ValueError("specify an operator for every lane")

    def transform(self, state, attended):
        h = state + self.out(attended.flatten(-2))
        if self.operators:
            outer = h.unflatten(-1, (self.lanes, -1))
            lane_input = rms(outer)
            if hasattr(self, "mix_logits"):
                lane_input = torch.einsum("ij,btjd->btid", self.mix_logits.softmax(-1), lane_input)
            updates = torch.zeros_like(outer)
            for kind, operator in self.operators.items():
                indices = getattr(self, "slots_" + kind)
                updates.index_copy_(2, indices, operator(lane_input.index_select(2, indices)))
            h = h + (self.read_gain.sigmoid() * updates).flatten(2)
        return h + self.ffn(self.norm_ffn(h))


class FlowLookup(LoopLookup):
    def __init__(self, spec):
        super().__init__(spec.shape, width=WIDTH)
        tiny = FlowBlock(spec, 1)
        start = sum(p.numel() for p in self.parameters()) - sum(p.numel() for p in self.block.parameters())
        start += sum(p.numel() for p in tiny.parameters())
        hidden = max(8, 1 + round((TARGET_PARAMS - start) / (2 * WIDTH + 1)))
        self.block = FlowBlock(spec, hidden)
        self.flow = spec


def upgrade(base, shape):
    """Keep the pretrained stem, operators and head exactly as learned."""
    model = copy.deepcopy(base)
    model.shape = shape
    if shape.untied:
        model.other = copy.deepcopy(model.block)
    if shape.gate in ("separate", "shared"):
        device = model.head.weight.device
        model.gate_norm = nn.LayerNorm(WIDTH, device=device)
        model.gate_weight = nn.Parameter(torch.zeros(2 if shape.gate == "separate" else 1, WIDTH, device=device))
        model.gate_bias = nn.Parameter(torch.tensor([4.6, 2.94 if shape.open_gate else -2.2], device=device))
    return model


PALETTES = {
    "full": FlowSpec(),
    "6-mlp": FlowSpec(6, ("mlp",)*6),
    "6-mixed": FlowSpec(6, ("attn", "delta", "delta", "conv4", "mlp", "mlp")),
    "4-mlp": FlowSpec(4, ("mlp",)*4),
    "4-mixed": FlowSpec(4, ("attn", "delta", "conv4", "mlp")),
    "4-mix": FlowSpec(4, ("attn", "delta", "conv4", "mlp"), mix=True),
    "4-no-delta": FlowSpec(4, ("attn", "attn", "conv4", "mlp")),
}

# All upgrades start from the same one-pass checkpoint within their palette.
VARIANTS = {
    "full-1": ("full", Shape()),
    "full-2": ("full", Shape(2)),
    "full-untied": ("full", Shape(2, untied=True)),
    "full-hybrid": ("full", Shape(2, gate="separate", open_gate=True, cache="refresh-hybrid", k_count=16, window=8)),
    "6-mlp": ("6-mlp", Shape(2)),
    "6-mixed": ("6-mixed", Shape(2)),
    "4-mlp": ("4-mlp", Shape(2)),
    "4-mixed": ("4-mixed", Shape(2)),
    "4-one": ("4-mixed", Shape()),
    "4-gate": ("4-mixed", Shape(2, gate="separate", open_gate=True)),
    "4-hybrid": ("4-mixed", Shape(2, gate="separate", open_gate=True, cache="refresh-hybrid", k_count=16, window=8)),
    "4-reuse": ("4-mixed", Shape(2, gate="separate", open_gate=True, cache="reuse-hybrid", k_count=16, window=8)),
    "4-guard": ("4-mixed", Shape(2, gate="separate", open_gate=True, cache="guard-hybrid", k_count=16, window=8)),
    "4-shared": ("4-mixed", Shape(2, cache="shared")),
    "4-mix": ("4-mix", Shape(2)),
    "4-no-delta": ("4-no-delta", Shape(2)),
}
