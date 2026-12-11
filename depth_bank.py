"""Residual lanes with a separate, packed memory over depth."""

from dataclasses import dataclass
import importlib.util
import math
from pathlib import Path
import sys

import torch
from torch import nn

from depth_task import ENTITIES, LENGTH, PAD, TAGS, VOCAB
from model import RMSNorm, _init
from series_model import ATTN, CONV, SLOW, Config, ResearchBlock, rms


def _load_old_model():
    name = "_laneloop_historical_model"
    if name not in sys.modules:
        location = Path(__file__).resolve().parent / "laneloop" / "model.py"
        spec = importlib.util.spec_from_file_location(name, location)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


legacy = _load_old_model()


class VectorB1Bank(legacy.DeltaLoopBank):
    """The historical B1 equations on one slot tensor."""

    def reset(self, anchor):
        self.slots = anchor.unsqueeze(0)

    def read(self, role_idx, cur):
        keys = self.norm_k(self.slots)
        scores = torch.einsum("d,nbtd->nbt", self.q_recv[role_idx], keys) / math.sqrt(self.d)
        readout = torch.einsum("nbt,nbtd->btd", scores.softmax(0), self.norm_v(self.slots))
        return readout * self.rgate(cur).sigmoid()

    def write(self, delta, sender_blk, slot_value=None):
        policy = getattr(self, "feedback", "add")
        if self.cfg.write_mode == "scatter" and policy != "none":
            keys = self.norm_k(self.slots)
            scores = torch.einsum("d,nbtd->nbt", self.q_send[sender_blk], keys) / math.sqrt(self.d)
            weights = scores.softmax(0).unsqueeze(-1)
            update = self.w_write(delta) * self.chan_gate(delta).sigmoid()
            change = update - self.slots if policy == "correct" else update
            self.slots = self.slots + weights * (self.gamma_w * change)
        fresh = delta if slot_value is None else slot_value
        self.slots = torch.cat((self.slots, fresh.unsqueeze(0)), dim=0)


def vectorize_b1(model):
    old = model.bank
    bank = VectorB1Bank(old.cfg).to(old.q_recv.device)
    bank.load_state_dict(old.state_dict())
    model.bank = bank
    return model


class FieldEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.tag = nn.Embedding(TAGS + 1, width, padding_idx=TAGS)
        self.value = nn.Embedding(ENTITIES + 1, width)

    def forward(self, tokens):
        combined = self.tag(tokens // (ENTITIES + 1)) + self.value(tokens % (ENTITIES + 1))
        return combined * (tokens != PAD).unsqueeze(-1)


class DepthTape(nn.Module):
    def __init__(self, active, width, steps, feedback, cached=True):
        super().__init__()
        self.role_count = steps + 1
        roles = self.role_count + (steps if feedback != "none" else 0)
        self.query = nn.Parameter(torch.empty(roles, active, width))
        self.read_gain = nn.Parameter(torch.full((active, width), 0.2))
        self.feedback = feedback
        self.cached = cached
        nn.init.normal_(self.query, std=0.02)
        if feedback != "none":
            self.target = nn.Linear(width, width, bias=False)
            self.strength = nn.Parameter(torch.full((active, width), -1.1))

    def keys(self, state):
        normalized = rms(state) / math.sqrt(state.size(-1))
        if self.cached:
            return torch.einsum("btnd,rnd->btnr", normalized, self.query)
        return normalized

    def weights(self, slots, role):
        if self.cached:
            return slots[..., role].softmax(2)
        return torch.einsum("btknd,nd->btkn", slots, self.query[role]).softmax(2)

    def read(self, state, history, role):
        if history is None:
            return state
        keys, values = history
        weights = self.weights(keys, role)
        current = state[:, :, 1:] + self.read_gain * torch.einsum("btkn,btknd->btnd", weights, values)
        return torch.cat((state[:, :, :1], current), dim=2)

    def write(self, state, fresh, history, step):
        new_keys = self.keys(state[:, :, 1:]).unsqueeze(2)
        fresh = fresh[:, :, 1:]
        if history is None:
            return new_keys, fresh.unsqueeze(2)
        keys, values = history
        if self.feedback != "none":
            weights = self.weights(keys, self.role_count + step)
            target = self.target(fresh).unsqueeze(2)
            change = target if self.feedback == "add" else target - values
            values = values + (weights.unsqueeze(-1) * self.strength.sigmoid() * change)
        return torch.cat((keys, new_keys), dim=2), torch.cat((values, fresh.unsqueeze(2)), dim=2)


@dataclass(frozen=True)
class Spec:
    lanes: int
    source: str = "current"
    feedback: str = "none"
    repeats: int = 1
    untied: bool = False
    op_width: int = 24


class DepthLanes(nn.Module):
    def __init__(self, spec, hidden, cached=True, tag_access=False, relative_age=0.0):
        super().__init__()
        self.spec = spec
        self.tag_access = tag_access
        self.relative_age = relative_age
        width = 192 // spec.lanes
        ops = (ATTN, SLOW, CONV)
        if spec.untied:
            ops = ops * 2
        self.blocks = nn.ModuleList()
        for index, op in enumerate(ops):
            cfg = Config(types=((op,),) * (spec.lanes - 1), width=width,
                         op_width=spec.op_width, ffn="lowrank")
            self.blocks.append(ResearchBlock(cfg, index % 3, hidden))
        self.embedding = FieldEmbedding(192)
        self.position = nn.Parameter(torch.empty(LENGTH, 192))
        self.norm = RMSNorm(192)
        self.head = nn.Linear(192, ENTITIES, bias=False)
        self.steps = len(self.blocks) * spec.repeats
        if spec.source != "current":
            self.tape = DepthTape(spec.lanes - 1, width, self.steps, spec.feedback, cached)
        self.apply(_init)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, tokens):
        x = (self.embedding(tokens) + self.position[:tokens.size(1)]).unflatten(-1, (self.spec.lanes, -1))
        attention_mask = None
        if self.tag_access:
            tags = tokens // (ENTITIES + 1)
            attention_mask = (tags[:, None, :, None] == tags[:, None, None, :])
            if self.relative_age:
                positions = torch.arange(tokens.size(1), device=tokens.device, dtype=x.dtype)
                bias = self.relative_age * (positions[None, :] - positions[:, None])
                attention_mask = torch.where(attention_mask, bias, -torch.inf)
        history = None
        step = 0
        for _ in range(self.spec.repeats):
            for block in self.blocks:
                source = x if self.spec.source == "current" else self.tape.read(x, history, step)
                x, _ = block(source, 0, None, attention_mask=attention_mask)
                if self.spec.source != "current":
                    value = x if self.spec.source == "state" else x - source
                    history = self.tape.write(x, value, history, step)
                step += 1
        x = x if self.spec.source == "current" else self.tape.read(x, history, step)
        return self.head(self.norm(x[:, -1].flatten(1)))


class CompactB1(nn.Module):
    def __init__(self, hidden, vectorized=True, variant="B1-compact"):
        super().__init__()
        self.variant = variant
        cycles = 1 if variant.endswith("-R1") else 2
        cfg = legacy.DeltaLoopConfig(vocab_size=VOCAB, max_len=LENGTH,
                                     n_prologue=0, layers_per_block=1, n_epilogue=0,
                                     cycles=cycles, ffn_hidden=hidden)
        self.inner = legacy.DeltaLoopModel(cfg)
        self.inner.tok_emb = FieldEmbedding(cfg.d_model)
        self.inner.head = nn.Linear(cfg.d_model, ENTITIES, bias=False)
        self.inner.tok_emb.apply(_init)
        self.inner.head.apply(_init)
        if vectorized:
            vectorize_b1(self.inner)
            if variant.startswith("B1-read-only"):
                self.inner.bank.feedback = "none"
            elif variant == "B1-correct-R1":
                self.inner.bank.feedback = "correct"

    def forward(self, tokens):
        if self.variant != "B1-state" and not self.variant.startswith("B1-plain"):
            return self.inner(tokens)[0][-1][:, -1]
        stack = self.inner
        x = stack.tok_emb(tokens) + stack.pos_emb.weight[:tokens.size(1)]
        state = x
        if self.variant.startswith("B1-plain"):
            for _ in range(stack.cfg.cycles):
                for block in stack.core:
                    for layer in block:
                        state = layer(state)
        else:
            stack.bank.reset(x)
            for _ in range(stack.cfg.cycles):
                state = x
                for role, block in enumerate(stack.core):
                    state = stack.bank.read(role, state)
                    update = 0
                    for layer in block:
                        attention = layer.attn(layer.n1(state))
                        state = state + attention
                        ff = layer.ffn(layer.n2(state))
                        state = state + ff
                        update = update + (attention + ff)
                    stack.bank.write(update, role, slot_value=state)
                result = stack.bank.read(stack.cfg.n_blocks, state)
            state = result
        return stack.head(stack.final_norm(state[:, -1]))


SPECS = {
    "six-current": Spec(6),
    "six-state": Spec(6, "state"),
    "six-delta": Spec(6, "delta"),
    "four-current": Spec(4),
    "four-state": Spec(4, "state"),
    "four-delta": Spec(4, "delta"),
    "four-add": Spec(4, "delta", "add"),
    "four-correct": Spec(4, "delta", "correct"),
    "four-add-loop": Spec(4, "delta", "add", repeats=2),
    "four-add-depth": Spec(4, "delta", "add", untied=True),
}
B1_VARIANTS = ("B1-compact", "B1-state", "B1-read-only", "B1-plain",
               "B1-R1", "B1-correct-R1", "B1-plain-R1", "B1-read-only-R1")
MAIN_VARIANTS = (*SPECS, "B1-compact")
VARIANTS = (*SPECS, *B1_VARIANTS)


def build(variant, hidden, tag_access=False, relative_age=0.0):
    if variant in B1_VARIANTS:
        return CompactB1(hidden, variant=variant)
    return DepthLanes(SPECS[variant], hidden, tag_access=tag_access, relative_age=relative_age)
