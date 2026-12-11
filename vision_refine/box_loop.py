"""Vectorized frozen-detector box refiner with local neighbor exchange."""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


HIDDEN = 64
EMBED = 16
EXPERTS = 8
TOP_K = 2
LATENT = 16
ROI_SIDE = 3
ROI_ORDER = ROI_SIDE * ROI_SIDE
NEIGHBORS = 2


def _gated(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.silu(a) * b


def _dense_macs(hidden: int) -> int:
    return HIDDEN * 2 * hidden + hidden * HIDDEN


def _expert_macs() -> tuple[int, int]:
    per_expert = LATENT * 2 * HIDDEN + HIDDEN * LATENT
    shared = HIDDEN * 2 * 32 + 32 * HIDDEN
    fixed = HIDDEN * EXPERTS + HIDDEN * LATENT + LATENT * HIDDEN + shared
    active = fixed + TOP_K * per_expert
    every = fixed + EXPERTS * per_expert
    return active, every


class _GatedMLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.input = nn.Linear(width, 2 * hidden, bias=False)
        self.output = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left, right = self.input(x).chunk(2, dim=-1)
        return self.output(_gated(left, right))


class _DenseTokenMLP(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.norm = nn.RMSNorm(HIDDEN, eps=1e-6)
        self.input = nn.Linear(HIDDEN, 2 * hidden, bias=False)
        self.output = nn.Linear(hidden, HIDDEN, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left, right = self.input(self.norm(x)).chunk(2, dim=-1)
        return self.output(_gated(left, right))


def _shuffle_routing(ids: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    order = torch.rand(ids.shape[:2], device=ids.device).argsort(dim=1)
    gathered = order.unsqueeze(-1).expand_as(ids)
    return ids.gather(1, gathered), weights.gather(1, gathered)


class _ExpertTokenMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_norm = nn.RMSNorm(HIDDEN, eps=1e-6)
        self.router = nn.Linear(HIDDEN, EXPERTS, bias=False)
        self.down = nn.Linear(HIDDEN, LATENT, bias=False)
        self.agg_norm = nn.RMSNorm(LATENT, eps=1e-6)
        self.up = nn.Linear(LATENT, HIDDEN, bias=False)
        self.shared = _GatedMLP(HIDDEN, 32)
        self.expert_in = nn.Parameter(torch.empty(EXPERTS, LATENT, 2 * HIDDEN))
        self.expert_out = nn.Parameter(torch.empty(EXPERTS, HIDDEN, LATENT))
        for expert in self.expert_in.unbind():
            nn.init.xavier_uniform_(expert)
        for expert in self.expert_out.unbind():
            nn.init.xavier_uniform_(expert)
        self.aux_scale = nn.Parameter(torch.zeros(()))

    def _route(
        self, x: torch.Tensor, oracle_ids: Optional[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        scores = self.router(x).sigmoid()
        learned = scores.topk(TOP_K, dim=-1).indices
        ids = learned
        used = torch.zeros(learned.shape[:-1], dtype=torch.bool, device=x.device)
        if oracle_ids is not None:
            valid = oracle_ids >= 0
            first = torch.where(valid, oracle_ids, learned[..., 0])
            second = torch.where(first == learned[..., 0], learned[..., 1], learned[..., 0])
            ids = torch.stack((first, second), dim=-1)
            used = valid
        weights = scores.gather(-1, ids)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        return ids, weights, scores, used

    def forward(
        self,
        x: torch.Tensor,
        oracle_ids: Optional[torch.Tensor],
        intervention: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        normalized = self.input_norm(x)
        ids, weights, scores, oracle_used = self._route(normalized, oracle_ids)
        if intervention == "shuffle":
            ids, weights = _shuffle_routing(ids, weights)
        if intervention.startswith("off"):
            disabled = int(intervention[3:])
            weights = weights * (ids != disabled).to(weights.dtype)

        latent = self.down(normalized)
        batch, slots, width = latent.shape
        flat_ids = ids.reshape(-1, TOP_K)
        flat_weights = weights.reshape(-1, TOP_K)
        flat_latent = latent.reshape(-1, width)
        aggregate = torch.zeros_like(flat_latent)
        for expert in range(EXPERTS):
            token, rank = torch.where(flat_ids == expert)
            if token.numel() == 0:
                continue
            left, right = (flat_latent[token] @ self.expert_in[expert]).chunk(2, dim=-1)
            output = _gated(left, right) @ self.expert_out[expert]
            aggregate = aggregate.index_add(0, token, output * flat_weights[token, rank].unsqueeze(-1))

        mixed = self.up(self.agg_norm(aggregate.reshape(batch, slots, width))) + self.shared(normalized)
        counts = torch.zeros(EXPERTS, dtype=scores.dtype, device=scores.device)
        counts = counts.scatter_add(
            0, ids.reshape(-1), torch.ones_like(ids.reshape(-1), dtype=scores.dtype)
        )
        usage = counts / counts.sum().clamp_min(1)
        balance = (scores.mean(dim=(0, 1)) * usage * EXPERTS / TOP_K).sum()
        aux = self.aux_scale * balance
        return mixed, ids, scores, aux, usage, oracle_used


def _pairwise_iou(boxes: torch.Tensor) -> torch.Tensor:
    area = (boxes[..., 2:] - boxes[..., :2]).clamp_min(0).prod(dim=-1)
    upper = torch.minimum(boxes[:, :, None, 2:], boxes[:, None, :, 2:])
    lower = torch.maximum(boxes[:, :, None, :2], boxes[:, None, :, :2])
    overlap = (upper - lower).clamp_min(0).prod(dim=-1)
    union = area[:, :, None] + area[:, None, :] - overlap
    return overlap / union.clamp_min(1e-6)


class _NeighborExchange(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(HIDDEN + 7, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self, previous_h: torch.Tensor, boxes: torch.Tensor, logits: torch.Tensor
    ) -> torch.Tensor:
        batch, slots, _ = boxes.shape
        if slots <= 1:
            return torch.zeros_like(previous_h)
        centers = (boxes[..., :2] + boxes[..., 2:]) * 0.5
        sizes = (boxes[..., 2:] - boxes[..., :2]).clamp_min(1e-6)
        distance = (centers[:, :, None] - centers[:, None, :]).square().sum(dim=-1)
        diagonal = torch.eye(slots, dtype=torch.bool, device=boxes.device)[None]
        distance = distance.masked_fill(diagonal, float("inf"))
        index = distance.topk(min(NEIGHBORS, slots - 1), dim=-1, largest=False).indices
        expanded = index.unsqueeze(-1)
        neighbor_boxes = boxes[:, :, None, :].expand(batch, slots, slots, 4).gather(
            1, expanded.expand(batch, slots, index.shape[-1], 4)
        )
        neighbor_h = previous_h[:, :, None, :].expand(batch, slots, slots, HIDDEN).gather(
            1, expanded.expand(batch, slots, index.shape[-1], HIDDEN)
        )
        neighbor_logits = logits[:, :, None].expand(batch, slots, slots).gather(1, index)
        neighbor_centers = (neighbor_boxes[..., :2] + neighbor_boxes[..., 2:]) * 0.5
        neighbor_sizes = (neighbor_boxes[..., 2:] - neighbor_boxes[..., :2]).clamp_min(1e-6)
        relative_center = neighbor_centers - centers.unsqueeze(2)
        relative_size = torch.log(neighbor_sizes / sizes.unsqueeze(2))
        neighbor_iou = _pairwise_iou(boxes).gather(2, index)
        relative_score = neighbor_logits - logits.unsqueeze(-1)
        features = torch.cat(
            (
                neighbor_h,
                relative_center,
                relative_size,
                neighbor_iou.unsqueeze(-1),
                neighbor_logits.unsqueeze(-1),
                relative_score.unsqueeze(-1),
            ),
            dim=-1,
        )
        return self.net(features).mean(dim=2)


def _roi_grid(boxes: torch.Tensor) -> torch.Tensor:
    batch, slots, _ = boxes.shape
    fractions = torch.tensor((0.25, 0.5, 0.75), dtype=boxes.dtype, device=boxes.device)
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    xs = x1.unsqueeze(-1) * (1 - fractions) + x2.unsqueeze(-1) * fractions
    ys = y1.unsqueeze(-1) * (1 - fractions) + y2.unsqueeze(-1) * fractions
    grid_x = (xs * 2 - 1).clamp(-1, 1).unsqueeze(-1).expand(batch, slots, ROI_SIDE, ROI_SIDE)
    grid_y = (ys * 2 - 1).clamp(-1, 1).unsqueeze(-2).expand(batch, slots, ROI_SIDE, ROI_SIDE)
    return torch.stack((grid_x, grid_y), dim=-1).reshape(batch, slots, ROI_ORDER, 2)


def _refine_boxes(boxes: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    width = (x2 - x1).clamp_min(1e-6)
    height = (y2 - y1).clamp_min(1e-6)
    center = torch.tanh(raw[..., :2])
    center_x = center[..., 0] * 0.5 * width
    center_y = center[..., 1] * 0.5 * height
    scale = torch.tanh(raw[..., 2:]) * 0.5
    grow_x = (torch.exp(scale[..., 0]) - 1) * 0.5 * width
    grow_y = (torch.exp(scale[..., 1]) - 1) * 0.5 * height
    return torch.stack(
        (
            (x1 + center_x - grow_x).clamp(0, 1),
            (y1 + center_y - grow_y).clamp(0, 1),
            (x2 + center_x + grow_x).clamp(0, 1),
            (y2 + center_y + grow_y).clamp(0, 1),
        ),
        dim=-1,
    )


class BoxLoop(nn.Module):
    """Frozen-detector candidate refiner with vectorized RoI reads."""

    VARIANTS = (
        "score1",
        "neighbor1",
        "box1",
        "fixed2",
        "address2",
        "dense2",
        "moe2",
        "oracle2",
    )
    TWO_PASS = ("fixed2", "address2", "dense2", "moe2", "oracle2")
    SCORE_ONLY = ("score1", "neighbor1")
    EXPERT_MODES = ("moe2", "oracle2")

    def __init__(self, channels: tuple[int, int], variant: str):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"unknown variant: {variant}")
        if len(channels) != 2:
            raise ValueError("channels must describe exactly two feature levels")
        self.channels = tuple(int(channel) for channel in channels)
        self.variant = variant
        self.hidden = HIDDEN
        self.expert_mode = variant in self.EXPERT_MODES
        self.score_only = variant in self.SCORE_ONLY
        self.use_exchange = variant != "score1"
        self.deployable = variant != "oracle2"

        input_width = 4 + 1 + EMBED + EMBED + HIDDEN + HIDDEN
        self.level_embed = nn.Embedding(3, EMBED)
        self.cycle_embed = nn.Embedding(2, EMBED)
        self.level_mix = nn.Embedding(3, 2)
        nn.init.zeros_(self.level_mix.weight)
        self.roi_proj = nn.ModuleList(nn.Conv2d(channel, HIDDEN, 1) for channel in self.channels)
        self.roi_linear = nn.ModuleList(nn.Linear(ROI_ORDER * HIDDEN, HIDDEN) for _ in self.channels)
        self.pre = nn.Linear(input_width, HIDDEN)
        self.pre_norm = nn.RMSNorm(HIDDEN, eps=1e-6)
        if self.expert_mode:
            self.token_mlp = _ExpertTokenMLP()
            self.active_mlp_macs, self.all_expert_macs = _expert_macs()
            self.ideal_dispatch_macs = self.active_mlp_macs
            self.actual_gemm_macs = self.active_mlp_macs
        elif variant == "dense2":
            expert_active, _ = _expert_macs()
            dense_hidden = int(round(expert_active / (3 * HIDDEN)))
            self.token_mlp = _DenseTokenMLP(dense_hidden)
            self.active_mlp_macs = _dense_macs(dense_hidden)
            self.all_expert_macs = self.active_mlp_macs
            self.ideal_dispatch_macs = self.active_mlp_macs
            self.actual_gemm_macs = self.active_mlp_macs
        else:
            self.token_mlp = _DenseTokenMLP(HIDDEN)
            self.active_mlp_macs = _dense_macs(HIDDEN)
            self.all_expert_macs = self.active_mlp_macs
            self.ideal_dispatch_macs = self.active_mlp_macs
            self.actual_gemm_macs = self.active_mlp_macs
        self.mac_report = {
            "active_mlp_macs": self.active_mlp_macs,
            "all_expert_macs": self.all_expert_macs,
            "ideal_dispatch_macs": self.ideal_dispatch_macs,
            "actual_gemm_macs": self.actual_gemm_macs,
        }
        self.exchange = _NeighborExchange() if self.use_exchange else None
        self.box_head = nn.Linear(HIDDEN, 4)
        self.score_head = nn.Linear(HIDDEN, 1)
        self.h_head = nn.Linear(HIDDEN, 2 * HIDDEN)
        for head in (self.box_head, self.score_head, self.h_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def _check_intervention(self, intervention: str) -> None:
        allowed = {
            "none",
            "shuffle",
            "fixed-address",
            "one-pass",
            "disable-score",
        }
        allowed.update(f"off{expert}" for expert in range(EXPERTS))
        if intervention not in allowed:
            raise ValueError(f"unknown intervention: {intervention}")
        if intervention == "shuffle" or intervention.startswith("off"):
            if not self.expert_mode:
                raise ValueError("shuffle and off interventions require an expert variant")

    def _validate(
        self,
        features: tuple[torch.Tensor, torch.Tensor],
        boxes: torch.Tensor,
        logits: torch.Tensor,
        levels: torch.Tensor,
        oracle_ids: Optional[torch.Tensor],
        intervention: str,
    ) -> torch.Tensor:
        self._check_intervention(intervention)
        if len(features) != 2:
            raise ValueError("features must contain P2 and P3 maps")
        if boxes.ndim != 3 or boxes.shape[-1] != 4:
            raise ValueError("boxes must have shape [B, M, 4]")
        if logits.shape != boxes.shape[:2] or levels.shape != boxes.shape[:2]:
            raise ValueError("boxes, logits and levels must share [B, M]")
        for feature, channel in zip(features, self.channels):
            if feature.ndim != 4 or feature.shape[1] != channel:
                raise ValueError("feature channels do not match the configured levels")
            if feature.shape[0] != boxes.shape[0]:
                raise ValueError("features and boxes must share a batch size")
        if levels.numel() and ((levels < 0) | (levels > 2)).any():
            raise ValueError("levels must be in 0..2")
        if oracle_ids is not None:
            if self.variant != "oracle2":
                raise ValueError("oracle_ids are only valid for oracle2")
            if oracle_ids.shape != boxes.shape[:2]:
                raise ValueError("oracle_ids must have shape [B, M]")
            if oracle_ids.dtype == torch.bool or oracle_ids.is_floating_point():
                raise ValueError("oracle_ids must be integer level IDs")
            if oracle_ids.numel() and ((oracle_ids < -1) | (oracle_ids >= EXPERTS)).any():
                raise ValueError("oracle_ids must be -1 or an expert in 0..7")
        return features[0].dtype

    def _roi_evidence(
        self, features: tuple[torch.Tensor, torch.Tensor], boxes: torch.Tensor, levels: torch.Tensor
    ) -> torch.Tensor:
        grid = _roi_grid(boxes)
        batch, slots, _ = boxes.shape
        evidence = []
        for index, feature in enumerate(features):
            projected = self.roi_proj[index](feature)
            sampled = F.grid_sample(
                projected,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            flat = sampled.permute(0, 2, 3, 1).reshape(batch, slots, ROI_ORDER * HIDDEN)
            evidence.append(self.roi_linear[index](flat))
        mix = self.level_mix(levels).softmax(dim=-1)
        return evidence[0] * mix[..., 0:1] + evidence[1] * mix[..., 1:2]

    def forward(
        self,
        features: tuple[torch.Tensor, torch.Tensor],
        boxes: torch.Tensor,
        logits: torch.Tensor,
        levels: torch.Tensor,
        *,
        intervention: str = "none",
        oracle_ids: Optional[torch.Tensor] = None,
    ) -> list[dict]:
        dtype = self._validate(features, boxes, logits, levels, oracle_ids, intervention)
        boxes = boxes.to(dtype)
        logits = logits.to(dtype)
        levels = levels.long()
        oracle_ids = oracle_ids.long() if oracle_ids is not None else None
        batch, slots = logits.shape
        initial_boxes = boxes
        hidden = boxes.new_zeros(batch, slots, HIDDEN)
        steps = 2 if self.variant in self.TWO_PASS else 1
        if intervention == "one-pass":
            steps = 1
        outputs = []

        for step in range(steps):
            fixed_read = self.variant == "fixed2" or intervention == "fixed-address"
            read_boxes = initial_boxes if fixed_read else boxes
            if self.exchange is not None:
                hidden = hidden + self.exchange(hidden, boxes, logits)
            evidence = self._roi_evidence(features, read_boxes, levels)
            level = self.level_embed(levels)
            cycle = self.cycle_embed(torch.full((batch, slots), step, dtype=torch.long, device=boxes.device))
            token = torch.cat((boxes, logits.unsqueeze(-1), level, cycle, evidence, hidden), dim=-1)
            token = self.pre_norm(self.pre(token))
            expert_ids = None
            router_scores = None
            utilization = None
            oracle_used = None
            aux = logits.new_zeros(())
            if self.expert_mode:
                token, expert_ids, router_scores, aux, utilization, oracle_used = self.token_mlp(
                    token, oracle_ids, intervention
                )
            else:
                token = self.token_mlp(token)
            delta, gate = self.h_head(token).chunk(2, dim=-1)
            hidden = hidden + torch.sigmoid(gate) * delta
            if intervention != "disable-score":
                logits = logits + self.score_head(token).squeeze(-1)
            if not self.score_only:
                boxes = _refine_boxes(boxes, self.box_head(token))

            record = {
                "boxes": boxes,
                "logits": logits,
                "read_boxes": read_boxes,
                "aux": aux,
                "deploy": self.deployable,
            }
            if expert_ids is not None:
                record["expert_ids"] = expert_ids
                record["router_scores"] = router_scores
                record["utilization"] = utilization
                record["oracle_used"] = oracle_used
            outputs.append(record)
        return outputs
