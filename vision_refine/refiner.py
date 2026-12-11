"""Trainable post-neck refinement with channel, expert and spatial controls."""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class RefineConfig:
    kind: str = "moe"
    steps: int = 1
    latent: int = 32
    hidden: int = 64
    experts: int = 4
    topk: int = 2
    shared_hidden: int = 32
    dispatch: str = "dense"
    route: str = "fresh"
    activation: str = "swiglu"
    untied: bool = False
    balancing: bool = False
    history: str = "none"
    bank: str = "none"
    spatial: str = "none"
    aggregate_norm: bool = True
    router_input: str = "full"
    use_shared: bool = True


def gated(a, b, activation):
    if activation == "situ":
        return 4 * torch.tanh(a / 4) * a.sigmoid() * (25 * torch.tanh(b / 25))
    return F.silu(a) * b


class GatedMLP(nn.Module):
    def __init__(self, width, hidden, activation):
        super().__init__()
        self.input = nn.Linear(width, 2 * hidden, bias=False)
        self.output = nn.Linear(hidden, width, bias=False)
        self.activation = activation

    def forward(self, x):
        left, right = self.input(x).chunk(2, dim=-1)
        return self.output(gated(left, right, self.activation))


class LatentExperts(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.cfg = cfg
        router_width = width if cfg.router_input == "full" else cfg.latent
        self.router = nn.Linear(router_width, cfg.experts, bias=False)
        self.feedback = (nn.Linear(width, cfg.experts, bias=False) if cfg.route == "feedback" else None)
        if self.feedback is not None:
            nn.init.zeros_(self.feedback.weight)
        self.down = nn.Linear(width, cfg.latent, bias=False)
        self.up = nn.Linear(cfg.latent, width, bias=False)
        self.norm = nn.RMSNorm(cfg.latent, eps=1e-6) if cfg.aggregate_norm else nn.Identity()
        self.shared = GatedMLP(width, cfg.shared_hidden, cfg.activation) if cfg.use_shared else None
        self.input = nn.Parameter(torch.empty(cfg.experts, cfg.latent, 2 * cfg.hidden))
        self.output = nn.Parameter(torch.empty(cfg.experts, cfg.hidden, cfg.latent))
        for expert in self.input.unbind():
            nn.init.xavier_uniform_(expert)
        for expert in self.output.unbind():
            nn.init.xavier_uniform_(expert)
        self.register_buffer("choice_bias", torch.zeros(cfg.experts))
        self.intervention = "none"

    def routing(self, x, previous=None, fixed_ids=None, latent=None):
        if self.cfg.router_input == "latent":
            x = self.down(x) if latent is None else latent
        logits = self.router(x)
        if self.feedback is not None and previous is not None:
            if self.intervention == "zero":
                previous = torch.zeros_like(previous)
            elif self.intervention == "roll":
                previous = previous.roll(17, dims=-2)
            logits = logits + self.feedback(previous)
        scores = logits.float().sigmoid()
        choice = scores + self.choice_bias
        ids = choice.topk(self.cfg.topk, dim=-1).indices if fixed_ids is None else fixed_ids
        weights = scores.gather(-1, ids)
        return ids, (weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)).to(x.dtype)

    def aggregate(self, z, ids, weights):
        if self.cfg.dispatch == "dense":
            left, right = torch.einsum("nd,edh->neh", z, self.input).chunk(2, -1)
            all_outputs = torch.einsum(
                "neh,ehd->ned", gated(left, right, self.cfg.activation), self.output
            )
            chosen = all_outputs.gather(1, ids.unsqueeze(-1).expand(-1, -1, z.shape[-1]))
            return (chosen * weights.unsqueeze(-1)).sum(1)
        result = torch.zeros_like(z)
        for index in range(self.cfg.experts):
            token, rank = torch.where(ids == index)
            left, right = (z[token] @ self.input[index]).chunk(2, -1)
            output = gated(left, right, self.cfg.activation) @ self.output[index]
            result.index_add_(0, token, output * weights[token, rank, None])
        return result

    def forward(self, x, previous=None, fixed_ids=None):
        shape = x.shape
        latent = self.down(x)
        ids, weights = self.routing(x, previous, fixed_ids, latent)
        ids = ids.flatten(0, 1)
        weights = weights.flatten(0, 1)
        result = self.aggregate(latent.flatten(0, 1), ids, weights)
        if self.training and self.cfg.balancing:
            # Small load feedback for this benchmark. Bias affects selection only.
            with torch.no_grad():
                choices = ids.flatten()
                counts = torch.zeros_like(self.choice_bias)
                counts.scatter_add_(0, choices, torch.ones_like(choices, dtype=counts.dtype))
                load = counts / ids.numel()
                self.choice_bias.add_(0.02 * (1 / self.cfg.experts - load)).clamp_(-0.25, 0.25)
        result = self.up(self.norm(result)).view(shape)
        if self.shared is not None:
            result = result + self.shared(x)
        return result, ids.view(*shape[:2], -1)


class LaneMLP(nn.Module):
    def __init__(self, width, hidden, activation):
        super().__init__()
        if width % 4:
            raise ValueError("the channel count must be divisible by four")
        lane_width = width // 4
        self.width = lane_width
        self.activation = activation
        self.input = nn.Parameter(torch.empty(4, lane_width, 2 * hidden))
        self.output = nn.Parameter(torch.empty(4, hidden, lane_width))
        for lane in self.input.unbind():
            nn.init.xavier_uniform_(lane)
        for lane in self.output.unbind():
            nn.init.xavier_uniform_(lane)

    def forward(self, x):
        lanes = x.unflatten(-1, (4, self.width))
        left, right = torch.einsum("btld,ldh->btlh", lanes, self.input).chunk(2, -1)
        return torch.einsum("btlh,lhd->btld", gated(left, right, self.activation), self.output).flatten(-2)


class SpatialRead(nn.Module):
    """Small learned index over pooled spatial cells, plus the block's local convolution."""

    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, 16, bias=False)
        self.key = nn.Linear(width, 16, bias=False)
        self.value = nn.Linear(width, 16, bias=False)
        self.exit = nn.Linear(16, width, bias=False)

    def forward(self, x, height, width, fixed_ids=None):
        batch, tokens, channels = x.shape
        grid = x.transpose(1, 2).reshape(batch, channels, height, width)
        cells = F.adaptive_avg_pool2d(grid, (4, 4)).flatten(2).transpose(1, 2)
        query, keys = self.query(x), self.key(cells)
        row = torch.arange(batch, device=x.device)[:, None, None]
        if fixed_ids is None:
            scores = query @ keys.transpose(1, 2) / 4
            scores, ids = scores.topk(4, dim=-1)
        else:
            ids = fixed_ids
            scores = (query.unsqueeze(-2) * keys[row, ids]).sum(-1) / 4
        weights = scores.softmax(-1)
        values = self.value(cells)[row, ids]
        return self.exit((weights.unsqueeze(-1) * values).sum(-2)), ids


class DeltaBlock(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.cfg = cfg
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.scale = nn.Parameter(torch.full((width,), 0.05))
        self.local = nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False)
        if cfg.kind == "moe":
            self.channels = LatentExperts(width, cfg)
        elif cfg.kind in ("lanes", "lanes-mixed"):
            self.channels = LaneMLP(width, 88, cfg.activation)
        elif cfg.kind == "dense":
            self.channels = GatedMLP(width, 88, cfg.activation)
        else:
            raise ValueError(f"unknown variant: {cfg.kind}")
        if cfg.kind == "lanes-mixed":
            sizes = torch.tensor((0, 1, 1, 2)).repeat_interleave(width // 4)
            radius = torch.arange(-2, 3).abs()
            square = torch.maximum(radius[:, None], radius[None, :])
            self.register_buffer("kernel_mask", (square <= sizes[:, None, None]).unsqueeze(1))
            self.local = nn.Conv2d(width, width, 5, padding=2, groups=width, bias=False)
        self.spatial = SpatialRead(width) if cfg.spatial != "none" else None

    def forward(self, state, read, previous=None, fixed_ids=None, spatial_ids=None):
        batch, channels, height, width = state.shape
        if hasattr(self, "kernel_mask"):
            local = F.conv2d(read, self.local.weight * self.kernel_mask, padding=2, groups=channels)
        else:
            local = self.local(read)
        x = self.norm((read + local).flatten(2).transpose(1, 2))
        if self.spatial is not None:
            context, spatial_ids = self.spatial(x, height, width, spatial_ids)
            x = x + context
        ids = None
        if isinstance(self.channels, LatentExperts):
            feedback = None if previous is None else previous.flatten(2).transpose(1, 2)
            delta, ids = self.channels(x, feedback, fixed_ids)
        else:
            delta = self.channels(x)
        return (delta * self.scale).transpose(1, 2).reshape_as(state), ids, spatial_ids


class Refiner(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        if not 0 <= cfg.steps <= 2 or not 0 < cfg.topk <= cfg.experts:
            raise ValueError("expected zero to two passes and a valid top-k selection")
        self.cfg = cfg
        self.steps = cfg.steps
        self.blocks = nn.ModuleList(DeltaBlock(width, cfg) for _ in range(2 if cfg.untied else 1))
        self.history_gate = nn.Parameter(torch.zeros(width)) if cfg.history != "none" else None
        self.write_gate = nn.Parameter(torch.full((width,), 0.1)) if cfg.history == "write" else None

    def forward(self, initial):
        state, previous, ids, spatial_ids = initial, None, None, None
        for step in range(self.steps):
            read = state
            if previous is not None and self.history_gate is not None:
                anchor = initial if self.write_gate is None else initial + previous * self.write_gate[None, :, None, None]
                g = self.history_gate.sigmoid()[None, :, None, None]
                read = g * anchor + previous
            delta, ids, spatial_ids = self.blocks[step if self.cfg.untied else 0](
                state, read, previous, ids if self.cfg.route == "fixed" else None,
                spatial_ids if self.cfg.spatial == "fixed" else None,
            )
            state = state + delta
            previous = delta
        return state
