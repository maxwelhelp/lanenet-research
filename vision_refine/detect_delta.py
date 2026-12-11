"""Dense stride-8 Delta refinement on top of stock YOLO26 Detect features.

The module consumes the P2 map captured at backbone layer 2, the stock P3 and
P4 neck outputs, and returns a full-resolution P3 map.  The module is always
used from random initialization; no checkpoint or ImageNet weights are read
here.  ``attach`` installs only two top-level, pickleable hooks: one captures
P2 and one consumes it in the final Detect pre-hook.  The captured P2 tensor is
removed from the holder immediately after the head consumes it.
"""
from math import sqrt

import torch
from torch import nn
import torch.nn.functional as F
from ultralytics.nn.modules.head import Detect

from .refiner import GatedMLP, LatentExperts, RefineConfig


VARIANTS = ("single", "fixed2", "stale2", "hybrid2", "read2", "scatter2", "untied2", "moe2", "p4scatter2")
_SCATTER = {"scatter2", "moe2"}
_BANK = {"read2"} | _SCATTER
_DENSE_HIDDEN = 36
_MOE_LATENT = 8
_MOE_HIDDEN = 24
_MOE_SHARED = 16


class _DeltaOperator(nn.Module):
    """One projected SwiGLU or sparse Kimi-style expert mixture."""

    def __init__(self, width, moe):
        super().__init__()
        self.moe = moe
        self.project = nn.Linear(4 * width, width, bias=False)
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.gate = nn.Linear(width, width)
        nn.init.normal_(self.gate.weight, std=0.02)
        nn.init.zeros_(self.gate.bias)
        self.scale = nn.Parameter(torch.ones(2, width))
        self.bias = nn.Parameter(torch.zeros(2, width))
        if moe:
            cfg = RefineConfig(
                kind="moe", latent=_MOE_LATENT, hidden=_MOE_HIDDEN, experts=8, topk=2,
                shared_hidden=_MOE_SHARED, dispatch="sparse", activation="swiglu",
                aggregate_norm=True, use_shared=True, balancing=True,
            )
            self.core = LatentExperts(width, cfg)
        else:
            self.core = GatedMLP(width, _DENSE_HIDDEN, "swiglu")

    def _moe(self, h, disabled, shuffle):
        core = self.core
        latent = core.down(h)
        logits = core.router(h)
        scores = logits.float().sigmoid()
        choice = scores + core.choice_bias
        ids = choice.topk(core.cfg.topk, dim=-1).indices
        weights = scores.gather(-1, ids)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        if shuffle:
            ids = ids.roll(7, dims=1)
            weights = weights.roll(7, dims=1)
        if disabled is not None:
            weights = weights.masked_fill(ids == disabled, 0)
        flat = latent.flatten(0, 1)
        mixed = core.aggregate(
            flat, ids.flatten(0, 1), weights.flatten(0, 1).to(flat.dtype)
        )
        if self.training and core.cfg.balancing:
            with torch.no_grad():
                choices = ids.flatten()
                counts = torch.zeros_like(core.choice_bias)
                counts.scatter_add_(0, choices, torch.ones_like(choices, dtype=counts.dtype))
                core.choice_bias.add_(0.02 * (1 / core.cfg.experts - counts / choices.numel())).clamp_(-0.25, 0.25)
        return core.up(core.norm(mixed)).view_as(h) + core.shared(h), ids, scores, weights

    def forward(self, h, step, intervention):
        h = self.norm(h)
        disabled = None
        if intervention.startswith("off") and intervention[3:].isdigit():
            disabled = int(intervention[3:])
        elif intervention == "expert-off":
            disabled = 0
        shuffle = intervention == "shuffle"
        ids = scores = None
        mixed_weights = None
        if self.moe:
            out, ids, scores, mixed_weights = self._moe(h, disabled, shuffle)
        else:
            out = self.core(h)
        delta = (2 * self.gate(h).sigmoid()) * (out * self.scale[step] + self.bias[step])
        return delta, ids, scores, mixed_weights


def _paired_conv(channels, width):
    return nn.Conv2d(channels, width, 1, bias=False)


class DetectDelta(nn.Module):
    """Full-grid P3 delta refinement with P2 evidence and a small depth state.

    Shared mechanics: ``a = W3(P3)``, ``c = upsample(W4(P4))`` and
    ``E = W2(P2)`` are computed once.  Every pass reads a depth slot set with a
    static learned role query, samples high-resolution evidence from E, and
    updates ``a`` with a gated delta.  The exit projections start at exactly
    zero, so every variant returns P3 bitwise unchanged at construction.

    Variant factors:
    - single: one pass.
    - fixed2: two passes with offsets forced to zero.
    - stale2: learned offsets, but pass two reuses the first high-res lookup.
    - hybrid2: fresh shifted lookup with cached context and a running state.
    - read2: hybrid2 with an append-only depth bank read by role.
    - scatter2: read2 plus a thin additive write into old slots before append;
      corrected slots participate in the second read and in the final exit read.
    - untied2: hybrid2 with two independent operator instances.
    - moe2: scatter2 with sparse 8-expert top-2 Kimi-style mixtures in place of
      the dense SwiGLU operator.
    """

    def __init__(self, p2_channels, p3_channels, p4_channels, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant: {variant}")
        self.feature_index = int(variant == "p4scatter2")
        self.variant = "scatter2" if self.feature_index else variant
        variant = self.variant
        self.width = 32
        self.steps = 1 if variant == "single" else 2
        self.p2_channels = p2_channels
        self.p3_channels = p3_channels
        self.p4_channels = p4_channels
        self.w2 = _paired_conv(p2_channels, self.width)
        self.w3 = _paired_conv(p3_channels, self.width)
        self.w4 = _paired_conv(p4_channels, self.width)
        self.local = nn.Conv2d(self.width, self.width, 3, padding=1, groups=self.width, bias=False)
        self.slot_norm = nn.RMSNorm(self.width, eps=1e-6)
        self.role_slots = nn.Parameter(torch.empty(2, self.width))
        nn.init.normal_(self.role_slots, std=0.02)
        self.final_query = nn.Parameter(torch.empty(self.width))
        nn.init.normal_(self.final_query, std=0.02)
        self.offset = nn.Conv2d(self.width, 2, 1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.exit = nn.Linear(self.width, p3_channels, bias=False)
        self.slot_exit = nn.Linear(self.width, p3_channels, bias=False)
        nn.init.zeros_(self.exit.weight)
        nn.init.zeros_(self.slot_exit.weight)
        moe = variant == "moe2"
        if variant == "untied2":
            self.operators = nn.ModuleList(_DeltaOperator(self.width, moe) for _ in range(2))
        else:
            self.operators = nn.ModuleList((_DeltaOperator(self.width, moe),))
        if variant in _SCATTER:
            self.send = nn.Parameter(torch.empty(2, self.width))
            nn.init.normal_(self.send, std=0.02)
            self.write_gate = nn.Linear(self.width, self.width)
            nn.init.zeros_(self.write_gate.weight)
            nn.init.constant_(self.write_gate.bias, 2.0)
            self.write_project = nn.Linear(self.width, self.width, bias=False)
            nn.init.eye_(self.write_project.weight)
            self.gamma = nn.Parameter(torch.full((self.width,), 0.1))
        self.scale = 1 / sqrt(self.width)
        self.capture = False
        self.intervention = "none"
        self.last_expert_ids = None
        self.last_expert_scores = None
        self.last_expert_weights = None
        self.trace = None
        self.parameter_count = sum(p.numel() for p in self.parameters())
        self._set_mac_report()

    def _set_mac_report(self):
        d = self.width
        projection = 4 * d * d
        local = 9 * d
        dense = 3 * d * _DENSE_HIDDEN
        moe_expert = _MOE_LATENT * 2 * _MOE_HIDDEN + _MOE_HIDDEN * _MOE_LATENT
        moe_active = (d * _MOE_LATENT + d * 8 + 2 * moe_expert + _MOE_LATENT * d
                      + 3 * d * _MOE_SHARED)
        moe_all = (d * _MOE_LATENT + d * 8 + 8 * moe_expert + _MOE_LATENT * d
                   + 3 * d * _MOE_SHARED)
        active = moe_active if self.variant == "moe2" else dense
        self.active_operator_macs = active
        self.all_operator_macs = moe_all if self.variant == "moe2" else dense
        self.actual_dispatch = "sparse_top2" if self.variant == "moe2" else "dense_swiglu"
        self.mac_report = {
            "active_operator_macs": active,
            "all_operator_macs": self.all_operator_macs,
            "actual_gemm_macs": active,
            "projection_macs": projection,
            "local_macs": local,
            "passes": self.steps,
            "actual_dispatch": self.actual_dispatch,
        }

    def _grid(self, p3):
        batch, _, height, width = p3.shape
        ys = (torch.arange(height, device=p3.device, dtype=p3.dtype) + 0.5) * (2.0 / height) - 1.0
        xs = (torch.arange(width, device=p3.device, dtype=p3.dtype) + 0.5) * (2.0 / width) - 1.0
        grid = torch.cat((xs.view(1, width, 1).expand(height, width, 1),
                          ys.view(height, 1, 1).expand(height, width, 1)), dim=-1)
        return grid.unsqueeze(0).expand(batch, -1, -1, -1)

    @staticmethod
    def _lookup(evidence, grid):
        return F.grid_sample(
            evidence, grid, mode="bilinear",
            padding_mode="border", align_corners=False,
        )

    def _read(self, slots, query):
        keys = self.slot_norm(slots.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)
        scores = (keys * query[None, None, :, None, None]).sum(2) * self.scale
        weights = scores.softmax(1)
        return (weights.unsqueeze(2) * slots).sum(1), weights

    def _write_scatter(self, slots, delta, step):
        keys = self.slot_norm(slots.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)
        weights = ((keys * self.send[step][None, None, :, None, None]).sum(2) * self.scale).softmax(1)
        gate = self.write_gate(delta.flatten(2).transpose(1, 2)).sigmoid().transpose(1, 2).reshape_as(delta)
        correction = self.gamma[None, :, None, None] * gate * self.write_project(delta.flatten(2).transpose(1, 2)).transpose(1, 2).reshape_as(delta)
        return slots + weights.unsqueeze(2) * correction.unsqueeze(1)

    def forward(self, p2, p3, p4, intervention=None):
        intervention = self.intervention if intervention is None else intervention
        if intervention == "bypass":
            return p3
        if p2 is None:
            raise ValueError("DetectDelta requires the captured P2 map")
        anchor = self.w3(p3)
        context = F.interpolate(self.w4(p4), size=p3.shape[-2:], mode="nearest")
        evidence = self.w2(p2)
        accum = torch.zeros_like(anchor)
        slots = anchor.unsqueeze(1)
        deltas = []
        ids, scores, weights = [], [], []
        base_grid = self._grid(p3)
        address_scale = p3.new_tensor((2 / p3.shape[-1], 2 / p3.shape[-2]))
        first_high_res = self._lookup(evidence, base_grid)
        grids, sampled_p2 = [], []
        steps = 1 if intervention == "one-pass" else self.steps
        for step in range(steps):
            state = anchor if intervention == "no-state" else anchor + accum
            local = self.local(state)
            high_res = first_high_res
            grid = base_grid
            if step and self.variant != "fixed2" and intervention not in {"fixed-address", "no-state"}:
                shift_cells = self.offset(accum).tanh().permute(0, 2, 3, 1)
                grid = base_grid + shift_cells * address_scale
                local = self._lookup(local, grid)
                if self.variant != "stale2":
                    high_res = self._lookup(evidence, grid)
            if self.capture:
                grids.append(grid.detach())
                sampled_p2.append(high_res.detach())
            read = self._read(slots, self.role_slots[step])[0] if self.variant in _BANK else state
            operator = self.operators[step if self.variant == "untied2" else 0]
            h = operator.project(torch.cat((read, context, high_res, local), dim=1).flatten(2).transpose(1, 2))
            delta_tokens, expert_ids, expert_scores, expert_weights = operator(h, step, intervention)
            delta = delta_tokens.transpose(1, 2).reshape_as(anchor)
            deltas.append(delta)
            if intervention != "no-state":
                accum = accum + delta
            if self.variant in _BANK and intervention != "no-state":
                if self.variant in _SCATTER and intervention != "no-write":
                    slots = self._write_scatter(slots, delta, step)
                slots = torch.cat((slots, delta.unsqueeze(1)), dim=1)
            if expert_ids is not None:
                ids.append(expert_ids)
                scores.append(expert_scores)
                weights.append(expert_weights)
        coarse = torch.stack(deltas, dim=0).sum(0)
        final_read = self._read(slots, self.final_query)[0] if self.variant in _BANK else anchor + coarse
        out = p3 + self.exit(coarse.flatten(2).transpose(1, 2)).transpose(1, 2).reshape_as(p3)
        out = out + self.slot_exit(final_read.flatten(2).transpose(1, 2)).transpose(1, 2).reshape_as(p3)
        if self.capture:
            self.trace = {
                "deltas": [value.detach() for value in deltas],
                "slots": slots.detach(),
                "final_read": final_read.detach(),
                "grids": grids,
                "sampled_p2": sampled_p2,
            }
        if ids:
            self.last_expert_ids = torch.stack(ids, dim=2).detach()
            self.last_expert_scores = torch.stack(scores, dim=2).detach()
            self.last_expert_weights = torch.stack(weights, dim=2).detach()
        return out


def _capture_p2(module, inputs, output):
    holder = getattr(module, "_detect_delta_holder", None)
    if holder is not None:
        holder["p2"] = output


def _apply_delta(head, args):
    holder = getattr(head, "_detect_delta_holder", None)
    if holder is None:
        return args
    p2 = holder.pop("p2", None)
    if p2 is None:
        raise RuntimeError("DetectDelta pre-hook ran without a captured P2 map")
    features = list(args[0])
    try:
        delta = head.detect_delta
        index = delta.feature_index
        features[index] = delta(p2, features[index], features[index + 1])
    finally:
        holder.pop("p2", None)
    return (features, *args[1:])


def _module_out_channels(module):
    for name in ("cv2", "conv"):
        child = getattr(module, name, None)
        if isinstance(child, nn.Conv2d):
            return child.out_channels
        conv = getattr(child, "conv", None)
        if isinstance(conv, nn.Conv2d):
            return conv.out_channels
    raise ValueError("could not infer P2 channel count from backbone layer 2")


def _head_in_channels(head, index):
    layer = head.cv2[index][0]
    conv = getattr(layer, "conv", layer)
    return conv.in_channels


def attach(model, variant):
    """Attach a DetectDelta to a stock YOLO26 Detect model without changing its outputs."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}")
    head = model.model[-1]
    if not isinstance(head, Detect):
        raise ValueError("attach expects a stock YOLO26 Detect head")
    if getattr(head, "detect_delta", None) is not None:
        raise ValueError("model already has a DetectDelta")
    if len(head.cv2) != 3 or tuple(head.stride.int().tolist()) != (8, 16, 32):
        raise ValueError("expected stock YOLO26 P3/P4/P5 Detect head")
    p2_channels = _module_out_channels(model.model[2])
    index = int(variant == "p4scatter2")
    head.detect_delta = DetectDelta(
        p2_channels, _head_in_channels(head, index), _head_in_channels(head, index + 1), variant
    )
    holder = {}
    model.model[2]._detect_delta_holder = holder
    head._detect_delta_holder = holder
    model.model[2].register_forward_hook(_capture_p2)
    head.register_forward_pre_hook(_apply_delta)
    return model
