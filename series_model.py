"""Experimental lane blocks. Only layers, cycles and operator families are looped over in forward."""

from copy import deepcopy
from dataclasses import dataclass, replace
import math

import torch
from torch import nn
from torch.nn import functional as F

from model import AttnGroup, ConvGroup, DeltaGroup, FFN, HETERO, MLPGroup, RMSNorm, _init


ATTN = "attn"
SLOW = ("delta", 0.999)
FAST = ("delta", 0.9)
CONV = ("conv", 8)
MLP = "mlp"
DIAGONAL = "diag"
CORE = HETERO[1:]


@dataclass(frozen=True)
class Config:
    types: tuple = tuple((op,) for op in CORE)
    width: int = 16
    op_width: int = 16
    layers: int = 2
    cycles: int = 1
    untie_repeated: bool = False
    read: str = "static"
    routed: bool = False
    write_k: int = 2
    mix: str = "none"
    soma: str = "sum"
    branch_reads: bool = False
    ffn: str = "dense"
    erase: str = "none"
    zoo: bool = False
    sparsity: float = 0.06
    exit: str = "concat"
    deep_loss: float = 0.0
    window: int = 0

    @property
    def lanes(self):
        return len(self.types) + 1

    @property
    def width_total(self):
        return self.width * self.lanes


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def sparse_weights(logits, k):
    values, selected = logits.topk(k, dim=-1)
    weights = torch.zeros_like(logits).scatter(-1, selected, values.softmax(-1))
    return weights, selected


def lane_mix(logits):
    """Sinkhorn in log space, on the active lanes only."""
    for _ in range(10):
        logits = logits - logits.logsumexp(-1, keepdim=True)
        logits = logits - logits.logsumexp(-2, keepdim=True)
    return logits.exp()


class DiagonalGroup(nn.Module):
    """Time-invariant diagonal recurrence as a batched causal depthwise convolution."""

    def __init__(self, count, width, hidden):
        super().__init__()
        self.k, self.hidden = count, hidden
        self.up = nn.Parameter(torch.empty(count, hidden, width))
        self.down = nn.Parameter(torch.empty(count, width, hidden))
        self.logit_decay = nn.Parameter(torch.full((count, hidden), 2.2))
        nn.init.normal_(self.up, std=0.02)
        nn.init.normal_(self.down, std=0.02)

    def forward(self, value):
        batch, length, units, _ = value.shape
        drive = torch.einsum("btud,uhd->btuh", value, self.up).tanh()
        drive = drive.flatten(2).transpose(1, 2)
        exponent = torch.arange(length - 1, -1, -1, device=value.device, dtype=value.dtype)
        decay = self.logit_decay.flatten().sigmoid().unsqueeze(-1)
        kernel = ((1 - decay) * decay.pow(exponent)).unsqueeze(1)
        state = F.conv1d(F.pad(drive, (length - 1, 0)), kernel, groups=units * self.hidden)
        state = state.transpose(1, 2).reshape(batch, length, units, self.hidden)
        return torch.einsum("btuh,udh->btud", state, self.down)


class GroupedFFN(nn.Module):
    def __init__(self, lanes, width, hidden):
        super().__init__()
        self.up = nn.Parameter(torch.empty(lanes, hidden, width))
        self.down = nn.Parameter(torch.empty(lanes, width, hidden))
        nn.init.normal_(self.up, std=0.02)
        nn.init.normal_(self.down, std=0.02)

    def forward(self, active):
        h = F.gelu(torch.einsum("btld,lhd->btlh", active, self.up))
        return torch.einsum("btlh,ldh->btld", h, self.down)


class Write(nn.Module):
    def __init__(self, cfg, mode):
        super().__init__()
        self.mode = mode
        lanes, width = cfg.lanes - 1, cfg.width
        if mode != "none":
            self.gain = nn.Parameter(torch.zeros(lanes, width, width))
        if mode == "e1":
            self.erase = nn.Parameter(torch.zeros(lanes, width, width))
            self.bias = nn.Parameter(torch.full((lanes, width), -4.0))
        if mode == "rank1":
            self.direction = nn.Parameter(torch.empty(lanes, width, width))
            nn.init.normal_(self.direction, std=0.02)
            self.strength = nn.Parameter(torch.zeros(lanes, width))
            self.bias = nn.Parameter(torch.full((lanes,), -4.0))

    def forward(self, state, delta, erase_mask=1.0, write_scale=1.0):
        if self.mode == "none":
            return state + write_scale * delta
        z = rms(delta)
        gain = 2 * torch.sigmoid(torch.einsum("btid,ide->btie", z, self.gain))
        if self.mode == "e1":
            erase = torch.sigmoid(torch.einsum("btid,ide->btie", z, self.erase) + self.bias)
            state = (1 - erase_mask * erase) * state
        if self.mode == "rank1":
            direction = F.normalize(torch.einsum("btid,ide->btie", z, self.direction), dim=-1)
            beta = 2 * torch.sigmoid(torch.einsum("btid,id->bti", z, self.strength) + self.bias)
            projection = (state * direction).sum(-1, keepdim=True)
            state = state - erase_mask * beta.unsqueeze(-1) * projection * direction
        return state + write_scale * gain * delta


def make_operator(kind, count, cfg, alpha=None):
    width, hidden = cfg.width, cfg.op_width
    if kind == "attn":
        return AttnGroup(count, width, hidden, 2, cfg.window)
    if kind.startswith("conv"):
        return ConvGroup(count, width, hidden, int(kind[4:]))
    if kind == "delta":
        return DeltaGroup(count, width, hidden, 2, alpha)
    if kind == "diag":
        return DiagonalGroup(count, width, hidden)
    if kind == "mlp":
        return MLPGroup(count, width, hidden)
    raise ValueError(kind)


class ResearchBlock(nn.Module):
    def __init__(self, cfg, layer, hidden):
        super().__init__()
        self.cfg = cfg
        n, d = cfg.lanes, cfg.width
        owners, indices_by_kind, alphas, sources = [], {}, [], []
        for lane, ops in enumerate(cfg.types, start=1):
            for branch, op in enumerate(ops):
                unit = len(owners)
                owners.append(lane - 1)
                if not cfg.branch_reads:
                    sources.append(sorted({0, lane, 1 + ((lane + layer) % (n - 1))}))
                else:
                    rng = torch.Generator().manual_seed(907 + 1000 * layer + 17 * lane + branch)
                    sources.append([0, *(1 + torch.randperm(n - 1, generator=rng)[:3]).tolist()])
                kind = f"conv{op[1]}" if isinstance(op, tuple) and op[0] == "conv" else op
                if isinstance(op, tuple) and op[0] == "delta":
                    kind = "delta"
                    alphas.append(op[1])
                indices_by_kind.setdefault(kind, []).append(unit)
        fan_in = max(map(len, sources))
        self.register_buffer("owners", torch.tensor(owners))
        self.register_buffer("sources", torch.tensor([src + [0] * (fan_in - len(src)) for src in sources]))
        self.register_buffer("source_mask", torch.tensor(
            [[0.] * len(src) + [float("-inf")] * (fan_in - len(src)) for src in sources]))
        units = len(owners)
        self.theta = nn.Parameter(torch.zeros(cfg.cycles, units, fan_in))
        self.rgain = nn.Parameter(torch.ones(n, d))
        self.read_gate = nn.Parameter(torch.empty(units, d, d))
        nn.init.normal_(self.read_gate, std=0.02)
        if cfg.read != "static":
            self.key_query = nn.Parameter(torch.empty(units, d))
            nn.init.normal_(self.key_query, std=0.02)
        if cfg.read == "dynq":
            self.dynamic_query = nn.Parameter(torch.empty(units, d, d))
            nn.init.normal_(self.dynamic_query, std=0.02)
        if cfg.mix != "none":
            rows, cols = (n - 1, n - 1) if cfg.mix == "sinkhorn" else (n - 1, n)
            self.mix_logits = nn.Parameter(torch.zeros(cfg.cycles, rows, cols))
            self.register_buffer("mix_diagonal", 4 * torch.eye(cols)[-rows:])
        if cfg.mix == "keyed":
            self.mix_query = nn.Parameter(torch.empty(n - 1, d))
            nn.init.normal_(self.mix_query, std=0.02)
        if cfg.routed:
            self.router = nn.Parameter(torch.empty(n - 1, d))
            nn.init.normal_(self.router, std=0.02)
        self.groups = nn.ModuleDict()
        for kind, indices in indices_by_kind.items():
            self.register_buffer(f"units_{kind}", torch.tensor(indices))
            self.groups[kind] = make_operator(kind, len(indices), cfg, alphas)
        if any(len(ops) != 1 for ops in cfg.types):
            self.branch_weights = nn.Parameter(torch.tensor(
                [len(cfg.types[lane]) ** -0.5 for lane in owners]))
        if cfg.soma == "gated":
            self.soma_gate = nn.Parameter(torch.empty(n - 1, d, d))
            nn.init.normal_(self.soma_gate, std=0.02)
        self.write = Write(cfg, cfg.erase)
        if cfg.ffn != "none":
            self.ffn_norm = RMSNorm(cfg.width_total if cfg.ffn != "grouped" else d)
            self.write_ffn = Write(cfg, cfg.erase)
            if cfg.ffn == "grouped":
                self.ffn = GroupedFFN(n - 1, d, hidden)
            elif cfg.ffn == "lowrank":
                self.ffn = nn.Sequential(nn.Linear(cfg.width_total, 64, bias=False),
                                         FFN(64, hidden, (n - 1) * d))
            else:
                self.ffn = FFN(cfg.width_total, hidden, (n - 1) * d)

    def mix(self, state, cycle):
        mode = self.cfg.mix
        if mode == "none":
            return state
        logits = self.mix_logits[cycle] + self.mix_diagonal
        if mode == "sinkhorn":
            active = torch.einsum("ij,btjd->btid", lane_mix(logits), state[:, :, 1:])
        elif mode == "keyed":
            score = torch.einsum("id,btjd->btij", self.mix_query, rms(state)) / math.sqrt(self.cfg.width)
            active = torch.einsum("btij,btjd->btid", (logits + score).softmax(-1), state)
        else:
            active = torch.einsum("ij,btjd->btid", logits.softmax(-1), state)
        return torch.cat((state[:, :, :1], active), dim=2)

    def read(self, state, cycle):
        normalized = rms(state) * self.rgain
        own = normalized.index_select(2, self.owners + 1)
        logits = self.theta[cycle] + self.source_mask
        if self.cfg.read == "static":
            dense = logits.new_zeros(len(self.owners), self.cfg.lanes)
            dense = dense.scatter_add(-1, self.sources, logits.softmax(-1))
            value = torch.einsum("ij,btjd->btid", dense, normalized)
        else:
            keys = normalized[:, :, self.sources]
            query = self.key_query
            if self.cfg.read == "dynq":
                query = query + torch.einsum("btud,ude->btue", own, self.dynamic_query)
            scores = logits + (query.unsqueeze(-2) * keys).sum(-1) / math.sqrt(self.cfg.width)
            weights = sparse_weights(scores, min(2, scores.shape[-1]))[0] if self.cfg.read == "topk" else scores.softmax(-1)
            value = (weights.unsqueeze(-1) * keys).sum(-2)
        gate = torch.sigmoid(torch.einsum("btud,ude->btue", own, self.read_gate) + 2.0)
        return gate * value

    def route(self, state):
        logits = torch.einsum("id,btd->bti", self.router, rms(state[:, :, 0]))
        k = min(self.cfg.write_k, self.cfg.lanes - 1)
        probabilities, selected = sparse_weights(logits, k)
        mask = torch.zeros_like(logits).scatter(-1, selected, 1.0)
        load = mask.mean((0, 1)) / k
        balance = logits.shape[-1] * (logits.softmax(-1).mean((0, 1)) * load).sum()
        return mask.unsqueeze(-1), (k * probabilities).unsqueeze(-1), balance

    def aggregate(self, unit_delta, active):
        if hasattr(self, "branch_weights"):
            unit_delta = unit_delta * self.branch_weights[:, None]
        delta = torch.zeros_like(active).index_add_(2, self.owners, unit_delta)
        if self.cfg.soma == "act":
            delta = F.gelu(delta)
        if self.cfg.soma == "gated":
            delta = delta * torch.sigmoid(torch.einsum("btid,ide->btie", rms(active), self.soma_gate))
        return delta

    def forward(self, state, cycle, lane_gate, attention_mask=None):
        mixed = self.mix(state, cycle)
        anchor, active = mixed[:, :, :1], mixed[:, :, 1:]
        if lane_gate is not None:
            active = torch.lerp(state[:, :, 1:], active, lane_gate)
            mixed = torch.cat((anchor, active), dim=2)
        values = self.read(mixed, cycle)
        unit_delta = torch.zeros_like(values)
        for kind, operator in self.groups.items():
            indices = getattr(self, f"units_{kind}")
            inputs = values.index_select(2, indices)
            if attention_mask is not None and kind == "attn":
                result = operator(inputs, attention_mask=attention_mask)
            else:
                result = operator(inputs)
            unit_delta.index_copy_(2, indices, result)
        delta = self.aggregate(unit_delta, active)
        mask, scale, aux = (1., 1., state.new_zeros(()))
        if self.cfg.routed:
            mask, scale, aux = self.route(mixed)
        if lane_gate is not None:
            mask, scale = mask * lane_gate, scale * lane_gate
        active = self.write(active, delta, mask, scale)
        if self.cfg.ffn != "none":
            if self.cfg.ffn == "grouped":
                y = self.ffn(self.ffn_norm(active))
            else:
                whole = torch.cat((anchor, active), dim=2).flatten(2)
                y = self.ffn(self.ffn_norm(whole)).unflatten(2, (self.cfg.lanes - 1, self.cfg.width))
            active = self.write_ffn(active, y, mask, scale)
        return torch.cat((anchor, active), dim=2), aux


class ResearchNet(nn.Module):
    def __init__(self, cfg, vocab, length, hidden):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(vocab, cfg.width_total)
        self.pos_emb = nn.Embedding(length, cfg.width_total)
        self.blocks = nn.ModuleList(ResearchBlock(cfg, i, hidden) for i in range(cfg.layers))
        width = cfg.width_total
        if cfg.exit == "weighted":
            self.exit_weights = nn.Parameter(torch.zeros(cfg.cycles, cfg.lanes))
            width = cfg.width
        self.norm = RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)
        if cfg.zoo:
            self.log_alpha = nn.Parameter(torch.full((cfg.lanes - 1,), 0.12))
        self.register_buffer("lane_override", None, persistent=False)
        self.apply(_init)
        if cfg.untie_repeated:
            self.blocks.extend(deepcopy(list(self.blocks)))

    def hard_gate(self):
        log_alpha = self.log_alpha
        if self.training:
            u = torch.rand_like(log_alpha).clamp(1e-6, 1 - 1e-6)
            score = (log_alpha + torch.logit(u)) / (2 / 3)
        else:
            score = log_alpha
        gate = (1.2 * score.sigmoid() - 0.1).clamp(0.0, 1.0)
        if not self.training:
            gate = (gate > 0.5).to(gate.dtype)
        return gate

    def forward(self, tokens, diag=False):
        cfg = self.cfg
        state = (self.tok_emb(tokens) + self.pos_emb.weight[:tokens.size(1)]).unflatten(
            -1, (cfg.lanes, cfg.width))
        logits, extra = [], {}
        penalty = state.new_zeros(())
        gate = self.lane_override
        if cfg.zoo:
            gate = self.hard_gate() if gate is None else gate
            expected = torch.sigmoid(self.log_alpha - (2 / 3) * math.log(0.1 / 1.1))
            penalty = cfg.sparsity * expected.mean() if self.training else penalty
        if gate is not None:
            gate = gate.view(1, 1, -1, 1)
        for cycle in range(cfg.cycles):
            for block in self.blocks:
                state, aux = block(state, cycle, gate)
                penalty = penalty + 0.01 * aux / (cfg.cycles * len(self.blocks))
            if cfg.exit == "weighted":
                readout = torch.einsum("i,btid->btd", self.exit_weights[cycle].softmax(0), state)
            else:
                readout = state.flatten(2)
            logits.append(self.head(self.norm(readout)))
        extra["penalty"] = penalty
        if diag:
            normalized = F.normalize(state[:, :, 1:], dim=-1)
            total = normalized.sum(dim=2).square().sum(-1)
            self_similarity = normalized.square().sum((-1, -2))
            n = cfg.lanes - 1
            extra["lane_similarity"] = ((total - self_similarity) / (n * (n - 1))).mean()
            extra["active_lanes"] = n if gate is None else gate.sum()
        return logits, extra


@torch.no_grad()
def specialize_for_mask(model, mask):
    """Keep the state layout and FFN, but remove disabled operator units from each batch."""
    if mask.ndim != 1 or mask.numel() != model.cfg.lanes - 1 or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("expected one binary gate per active lane")
    specialized = deepcopy(model).eval()
    specialized.lane_override = mask.detach().clone()
    for block in specialized.blocks:
        for kind in tuple(block.groups.keys()):
            indices = getattr(block, f"units_{kind}")
            positions = mask[block.owners[indices]].nonzero().flatten()
            if len(positions) == len(indices):
                continue
            if not len(positions):
                del block.groups[kind]
                continue
            old = block.groups[kind]
            kept = make_operator(kind, len(positions), model.cfg, [0.9] * len(positions))
            kept = kept.to(device=indices.device, dtype=model.tok_emb.weight.dtype).eval()
            weights = {}
            for key, tensor in old.state_dict().items():
                # Depthwise conv packs the per-unit channels into its leading dimension.
                unit_first = tensor.unflatten(0, (len(indices), -1)) if key.startswith("dw.") else tensor
                selected = unit_first.index_select(0, positions)
                weights[key] = selected.flatten(0, 1) if key.startswith("dw.") else selected
            kept.load_state_dict(weights)
            block.groups[kind] = kept
            setattr(block, f"units_{kind}", indices.index_select(0, positions))
    return specialized


BASE = Config()
CONFIGS = {
    "base": BASE,
    "loop": replace(BASE, cycles=2),
    "stack4": replace(BASE, layers=4),
    "stack4-untied": replace(BASE, untie_repeated=True),
    "loop-exit": replace(BASE, cycles=2, exit="weighted"),
    "loop-aux01": replace(BASE, cycles=2, exit="weighted", deep_loss=0.1),
    "loop-aux03": replace(BASE, cycles=2, exit="weighted", deep_loss=0.3),
}


# The same type counts at the branch level. Only assignment within each lane changes.
BRANCH_CONTROL = replace(BASE, branch_reads=True)
BRANCH_SAME = replace(BRANCH_CONTROL, types=tuple((op, op) for op in CORE), op_width=8)
BRANCH_MIX = replace(BRANCH_SAME, types=tuple((op, CORE[(i + 1) % len(CORE)])
                                             for i, op in enumerate(CORE)))
ZOO = (*CORE, DIAGONAL, ("conv", 4))
MANY12 = replace(BASE, width=8, op_width=8, types=tuple((ZOO[i % len(ZOO)],) for i in range(11)))
MANY24 = replace(MANY12, types=tuple((ZOO[i % len(ZOO)],) for i in range(23)))

CONFIGS.update({
    "read-keyed": replace(BASE, read="keyed"),
    "read-dynq": replace(BASE, read="dynq"),
    "read-topk": replace(BASE, read="topk"),
    "write-topk": replace(BASE, routed=True),
    "write-topk-erase": replace(BASE, routed=True, erase="e1"),
    "mix-static": replace(BASE, mix="static"),
    "mix-keyed": replace(BASE, mix="keyed"),
    "mix-sinkhorn": replace(BASE, mix="sinkhorn"),
    "ffn-grouped": replace(BASE, ffn="grouped"),
    "ffn-grouped-mix": replace(BASE, ffn="grouped", mix="static"),
    "ffn-lowrank": replace(BASE, ffn="lowrank"),
    "ffn-none": replace(BASE, ffn="none"),
    "branch-one": BRANCH_CONTROL,
    "branch-same": BRANCH_SAME,
    "branch-mixed": BRANCH_MIX,
    "branch-act": replace(BRANCH_MIX, soma="act"),
    "branch-gated": replace(BRANCH_MIX, soma="gated"),
    "wide6": replace(BASE, width=32),
    "wide6-op8": replace(BASE, width=32, op_width=8),
    "many12": MANY12,
    "many24": MANY24,
    "many24-core": replace(MANY24, types=tuple((CORE[i % len(CORE)],) for i in range(23))),
    "many24-topk": replace(MANY24, routed=True),
    "many24-topk8": replace(MANY24, routed=True, write_k=8),
    "many24-read-topk": replace(MANY24, read="topk"),
    "hom-diag": replace(BASE, types=((DIAGONAL,),) * len(CORE)),
    "many24-zoo": replace(MANY24, zoo=True),
    "many24-zoo-strong": replace(MANY24, zoo=True, sparsity=0.4),
    "erase-gain": replace(BASE, erase="gain"),
    "erase-e1": replace(BASE, erase="e1"),
    "erase-rank1": replace(BASE, erase="rank1"),
})
