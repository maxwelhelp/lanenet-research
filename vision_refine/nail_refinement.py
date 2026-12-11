"""Addressed mask refinement for YOLO26. All object and spatial axes are batched."""
from copy import deepcopy
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import nn
from ultralytics.nn.modules.head import Segment26

from .depth_bank import SpatialDepthBank
from .refiner import GatedMLP, LaneMLP, LatentExperts, RefineConfig, gated


@dataclass(frozen=True)
class NailConfig:
    steps: int = 1
    address: str = "fresh"
    write: str = "add"
    history: str = "none"
    context: str = "local"
    dynamic_gate: bool = False
    untied: bool = False
    operator: str = "dense"
    situ: bool = False
    balance: bool = False
    norm: bool = True
    router: str = "full"
    shared: bool = True
    dispatch: str = "dense"


def variants():
    one = NailConfig()
    two = replace(one, steps=2)
    fixed = replace(two, address="fixed")
    bank = replace(two, history="delta")
    scatter = replace(bank, history="scatter")
    moe = replace(two, operator="moe")
    return {
        "base": None, "add1": one, "fixed2": fixed, "address2": two,
        "untied2": replace(two, untied=True), "replace2": replace(two, write="replace"),
        "history2": bank, "state2": replace(bank, history="state"),
        "scatter1": replace(scatter, steps=1), "scatter2": scatter,
        "gate2": replace(two, dynamic_gate=True),
        "global2": replace(two, context="dense"),
        "sparse2": replace(two, context="sparse"),
        "reuse2": replace(two, context="reuse"),
        "dense-budget2": replace(two, operator="dense-budget"), "moe2": moe, "moe-latent-router": replace(moe, router="latent"),
        "moe-no-norm": replace(moe, norm=False), "moe-no-shared": replace(moe, shared=False),
        "moe-situ": replace(moe, situ=True), "moe-balance": replace(moe, balance=True),
        "lanes2": replace(two, operator="lanes"), "mixed2": replace(two, operator="mixed"),
    }


def gather_rows(values, ids):
    return values.gather(1, ids[..., None].expand(-1, -1, values.shape[-1]))


def store_rows(values, ids, updates):
    return values.scatter(1, ids[..., None].expand_as(updates), updates)


def boxes_to_regions(box, image_hw):
    height, width = image_hw
    xy = box.new_tensor((width, height))
    a, b = (box / xy.repeat(2)).chunk(2, -1)
    center = ((a + b) * .5).clamp(0, 1)
    radius = ((b - a).abs() * .6).maximum(12 / xy).clamp_max(.45)
    return center, radius


def neighbor_slot(boxes):
    """Closest candidate whose predicted box is distinct from the first."""
    first = boxes[:, :1]
    lo, hi = boxes.chunk(2, -1)
    src_lo, src_hi = first.chunk(2, -1)
    intersection = (torch.minimum(hi, src_hi) - torch.maximum(lo, src_lo)).clamp_min(0).prod(-1)
    union = (hi - lo).clamp_min(0).prod(-1) + (src_hi - src_lo).clamp_min(0).prod(-1) - intersection
    good = (intersection / union.clamp_min(1) < .30) & (union > 4)
    good[:, 0] = False
    center = (lo + hi) / 2
    distance = (center - center[:, :1]).square().sum(-1)
    index = distance.masked_fill(~good, float("inf")).argmin(1, keepdim=True)
    return index, good.any(1, keepdim=True)



def coordinates(side):
    points = torch.linspace(-1, 1, side)
    return torch.cartesian_prod(points, points).flip(-1)


class GlobalReader(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.q = nn.Linear(width, 16, bias=False)
        self.kv = nn.Linear(channels, 32, bias=False)
        self.exit = nn.Linear(16, width, bias=False)
        self.register_buffer("cell_centers", (coordinates(4) + 1) * .375 + .125)

    def prepare(self, p4):
        return self.kv(F.adaptive_avg_pool2d(p4, (4, 4)).flatten(2).transpose(1, 2)).chunk(2, -1)

    def forward(self, x, center, prepared, mode, old_ids):
        q = self.q(x)
        key, value = prepared
        if old_ids is None:
            scores = (q @ key.transpose(-1, -2)) * .25
            distance = (center.unsqueeze(-2) - self.cell_centers).abs().amax(-1)
            scores = scores.masked_fill(distance < .18, torch.finfo(scores.dtype).min)
            if mode == "dense":
                return self.exit(scores.softmax(-1) @ value), None
            scores, ids = scores.topk(4, dim=-1)
        else:
            ids = old_ids
            rows = torch.arange(x.shape[0], device=x.device)[:, None, None]
            scores = (q.unsqueeze(-2) * key[rows, ids]).sum(-1) * .25
        rows = torch.arange(x.shape[0], device=x.device)[:, None, None]
        return self.exit((scores.softmax(-1).unsqueeze(-1) * value[rows, ids]).sum(-2)), ids


class CandidateExperts(LatentExperts):
    def aggregate(self, z, ids, weights):
        if self.cfg.dispatch != "gathered":
            return super().aggregate(z, ids, weights)
        a, b = torch.einsum("nd,nkdh->nkh", z, self.input[ids]).chunk(2, -1)
        value = torch.einsum("nkh,nkhd->nkd", gated(a, b, self.cfg.activation), self.output[ids])
        return (value * weights.unsqueeze(-1)).sum(1)


class Operator(nn.Module):
    def __init__(self, config, width, nm):
        super().__init__()
        self.config = config
        self.constant_gate = False
        self.norm = nn.RMSNorm(width, eps=1e-6)
        if config.operator == "moe":
            self.body = CandidateExperts(width, RefineConfig(
                latent=width // 2, hidden=width, shared_hidden=width // 2,
                activation="situ" if config.situ else "swiglu", balancing=config.balance,
                aggregate_norm=config.norm, router_input=config.router, use_shared=config.shared,
                dispatch=config.dispatch,
            ))
        elif config.operator in ("lanes", "mixed"):
            self.body = LaneMLP(width, width, "swiglu")
        else:
            self.body = GatedMLP(width, 60 if config.operator == "dense-budget" else width, "swiglu")
        self.out = nn.Linear(width, nm)
        self.gate = nn.Linear(width, nm) if config.dynamic_gate else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, x, expert_ids=None, lane=None):
        x = self.norm(x)
        ids = None
        if isinstance(self.body, LatentExperts):
            y, ids = self.body(x, fixed_ids=expert_ids)
        else:
            y = self.body(x)
        if lane is not None:
            channel = torch.arange(y.shape[-1], device=y.device)
            y = y * (channel // (y.shape[-1] // 4) != lane)
        output = self.out(y)
        if self.config.write != "replace":
            output = output * (.1 if self.gate is None or self.constant_gate else .2 * self.gate(x).sigmoid())
        return output, ids


class NailRefinement(nn.Module):
    """Keep anchor IDs stable while mask-dependent reads move within each ROI."""

    def __init__(self, p3_width, p4_width, nm, config, candidates=96):
        super().__init__()
        self.config = config
        self.candidates = candidates
        self.share = not config.untied
        width = 32
        self.local = nn.Conv2d(p3_width, width, 1)
        self.coarse = nn.Conv2d(p4_width, width, 1)
        self.mask = nn.Linear(nm, width)
        self.mix = nn.Linear(4 * width, width) if config.operator != "mixed" else None
        first = Operator(config, width, nm)
        self.blocks = nn.ModuleList([first] if self.share else [first, deepcopy(first)])
        self.register_buffer("grid", coordinates(5))
        self.bank = (SpatialDepthBank(nm, config.history == "scatter")
                     if config.history != "none" else None)
        self.global_reader = GlobalReader(p4_width, width) if config.context != "local" else None
        self.intervention = "none"
        self.trace = None
        self.capture = False

    def sample(self, feature, geometry):
        # grid_sample receives B inputs; K regions are packed into its output height.
        batch, k, n, _ = geometry.shape
        out = F.grid_sample(feature, geometry.mul(2).sub(1).reshape(batch, k * n, 1, 2),
                            align_corners=False, padding_mode="border")
        return out[..., 0].transpose(1, 2).reshape(batch, k, n, -1)

    def input_at(self, maps, anchor_region, radius, displacement, mask, fixed):
        p3, p4, proto = maps
        center = anchor_region if fixed else anchor_region + displacement * radius
        geometry = center.unsqueeze(-2) + radius.unsqueeze(-2) * self.grid
        local = self.sample(p3, geometry)
        prototypes = self.sample(proto, geometry)
        probabilities = (prototypes * mask.unsqueeze(-2)).sum(-1).sigmoid()
        # Evidence-weighted centroid computed from this candidate's own mask.
        weights = probabilities / probabilities.sum(-1, keepdim=True).clamp_min(1e-6)
        local_mean = local.mean(-2)
        contour = (local * (4 * probabilities * (1 - probabilities)).unsqueeze(-1)).mean(-2)
        global_cell = self.sample(p4, center.unsqueeze(-2)).squeeze(-2)
        region = (weights.unsqueeze(-1) * local).sum(-2)
        if self.config.operator == "mixed":
            streams = (local_mean, contour, global_cell, self.mask(mask) + region)
            x = torch.cat([part[..., i * 8:(i + 1) * 8] for i, part in enumerate(streams)], dim=-1)
        else:
            x = self.mix(torch.cat((local_mean, contour, global_cell, self.mask(mask) + region), -1))
        return x, center, prototypes

    def read(self, anchor, slots, step):
        if self.config.history == "state":
            # Snapshots are complete states. Convert them to offsets only for the common reader.
            values = torch.cat((slots[:, :1], slots[:, 1:] - anchor[:, None]), dim=1)
            weights = self.bank.weights(slots, self.bank.receive[step]).unsqueeze(-1)
            update = (weights * torch.cat((values[:, :1] - anchor[:, None], values[:, 1:]), 1)).sum(1)
            update = update * slots.shape[1]
            return anchor + self.bank.read_gate(update).sigmoid() / .8807970779778823 * update
        return self.bank.read(anchor, slots, step)

    def forward(self, p3, p4, proto, coefficients, boxes, scores, regions):
        cfg = self.config
        ids = scores.topk(min(self.candidates, scores.shape[1]), dim=1).indices
        existing = gather_rows(coefficients, ids)
        anchor = existing
        slots = anchor[:, None]
        candidate_boxes = gather_rows(boxes, ids)
        center, radius = boxes_to_regions(candidate_boxes, regions)
        compare_neighbor = self.capture or self.intervention in ("swap-read", "target-neighbor")
        if compare_neighbor:
            neighbor, has_neighbor = neighbor_slot(candidate_boxes)
        maps = (self.local(p3), self.coarse(p4), proto)
        displacement = torch.zeros_like(center)
        prepared = self.global_reader.prepare(p4) if self.global_reader is not None else None
        spatial_ids = expert_ids = None
        trace = []
        for step in range(1 if self.intervention == "one-pass" else cfg.steps):
            if self.bank is not None:
                existing = self.read(anchor, slots, step)
            if step and self.intervention == "swap-read":
                donor_center = gather_rows(center, neighbor)
                donor_offset = gather_rows(displacement, neighbor)
                read_center = torch.cat((torch.where(has_neighbor[..., None], donor_center, center[:, :1]),
                                         center[:, 1:]), dim=1)
                displacement = torch.cat((torch.where(has_neighbor[..., None], donor_offset, displacement[:, :1]),
                                          displacement[:, 1:]), dim=1)
            else:
                read_center = center
            fixed = cfg.address == "fixed" or self.intervention == "fixed-address"
            x, location, prototypes = self.input_at(maps, read_center, radius, displacement, existing, fixed)
            if self.global_reader is not None:
                reuse = cfg.context == "reuse" or self.intervention == "reuse-list"
                incoming, spatial_ids = self.global_reader(x, location, prepared, cfg.context,
                                                           spatial_ids if reuse else None)
                x = x + incoming
            operator = self.blocks[0 if self.share else step]
            if operator.config.operator == "moe":
                if self.intervention == "swap-experts":
                    forced, _ = operator.body.routing(operator.norm(x))
                    forced = forced.roll(1, dims=1)
                else:
                    forced = expert_ids if self.intervention == "fixed-experts" else None
            else:
                forced = None
            lane = int(self.intervention[-1]) if self.intervention.startswith("lane-") else None
            update, expert_ids = operator(x, forced, lane)
            previous = existing
            existing = update if cfg.write == "replace" else existing + update
            if self.bank is not None:
                value = existing if cfg.history == "state" else update
                slots = self.bank.write(slots, value, step)
                existing = self.read(anchor, slots, 2)
            logits = (prototypes * existing.unsqueeze(-2)).sum(-1)
            support = logits.sigmoid()
            support = support / support.sum(-1, keepdim=True).clamp_min(1e-6)
            displacement = (displacement + (support.unsqueeze(-1) * self.grid).sum(-2)).clamp(-.75, .75)
            if self.capture:
                trace.append({
                    "location": location.detach(), "update": (existing - previous).detach(),
                    "spatial_ids": None if spatial_ids is None else spatial_ids.detach(),
                    "expert_ids": None if expert_ids is None else expert_ids.detach(),
                })
        destination = ids
        if self.intervention == "swap-slot":
            destination = ids.roll(1, dims=1)
            existing = gather_rows(coefficients, destination) + (existing - anchor)
        if self.intervention in ("target-first", "target-neighbor"):
            adjustment = (existing - anchor)[:, :1]
            destination = ids[:, :1]
            if self.intervention == "target-neighbor":
                destination = ids.gather(1, neighbor)
                adjustment = adjustment * has_neighbor[..., None]
            existing = gather_rows(coefficients, destination) + adjustment
        if self.capture:
            self.trace = {"source_ids": ids.detach(), "destination_ids": destination.detach(),
                          "boxes": candidate_boxes.detach(), "steps": trace,
                          "neighbor": neighbor.detach(), "has_neighbor": has_neighbor.detach()}
        return store_rows(coefficients, destination, existing)


class AddressedSegment(Segment26):
    def refine_predictions(self, features, branch, prototype):
        if "mask_coefficient" not in branch or self.nail_refinement.intervention == "bypass":
            return
        decoded = self._get_decode_boxes(branch).detach().transpose(1, 2)
        if not self.end2end and not self.xyxy:
            center, size = decoded.chunk(2, -1)
            decoded = torch.cat((center - size / 2, center + size / 2), -1)
        branch["mask_coefficient"] = self.nail_refinement(
            features[0], features[1], prototype, branch["mask_coefficient"].transpose(1, 2),
            decoded, branch["scores"].detach().amax(1),
            (features[0].shape[-2] * 8, features[0].shape[-1] * 8),
        ).transpose(1, 2)

    def forward(self, x):
        pred = self.forward_head(x, **self.one2many)
        proto = self.proto(x)
        base = proto[0] if isinstance(proto, tuple) else proto
        self.refine_predictions(x, pred, base)
        if self.end2end:
            detached = [v.detach() for v in x] if self.training else x
            one = self.forward_head(detached, **self.one2one)
            self.refine_predictions(detached, one, base.detach() if self.training else base)
            pred["proto"] = proto
            one["proto"] = tuple(v.detach() for v in proto) if isinstance(proto, tuple) else proto.detach()
            pred = {"one2many": pred, "one2one": one}
        else:
            pred["proto"] = proto
        if self.training:
            return pred
        y = self._inference(pred["one2one"] if self.end2end else pred)
        if self.end2end:
            y = self.postprocess(y.permute(0, 2, 1))
        return (y, proto) if self.export else ((y, proto), pred)


def attach(model, config, candidates=96):
    if config is not None:
        head = model.model[-1]
        if type(head) is not Segment26 or tuple(head.stride.int().tolist()) != (8, 16, 32):
            raise ValueError("this experiment expects YOLO26 P3/P4/P5 Segment26")
        p3, p4 = [branch[0].conv.in_channels for branch in head.cv2[:2]]
        head.nail_refinement = NailRefinement(p3, p4, head.nm, config, candidates)
        head.__class__ = AddressedSegment
    return model
