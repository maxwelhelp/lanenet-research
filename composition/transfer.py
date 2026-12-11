"""Controlled composition experiments with prompted and parametric facts."""
import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Variant:
    activation: str = "gelu"
    interface: str = "free"
    noise: float = 0.0
    sparse: bool = False
    untied: bool = False
    schedule: str = "short"
    alignment: float = 0.0
    denoise: bool = False
    cleanup_activation: str = "swi"


VARIANTS = {
    "free": Variant(),
    "untied": Variant(untied=True),
    "soft": Variant(interface="soft"),
    "sharp": Variant(interface="sharp"),
    "swi": Variant(activation="swi"),
    "swi_noise": Variant(activation="swi", noise=0.20),
    "swi_noise40": Variant(activation="swi", noise=0.40),
    "swi_noise60": Variant(activation="swi", noise=0.60),
    "swi_align": Variant(activation="swi", alignment=1.0),
    "swi_noise_align": Variant(activation="swi", noise=0.20, alignment=1.0),
    "swi_strong_align": Variant(activation="swi", alignment=8.0),
    "swi_noise_strong_align": Variant(activation="swi", noise=0.40, alignment=8.0),
    "swi_denoise": Variant(activation="swi", denoise=True),
    "swi_noise_denoise": Variant(activation="swi", noise=0.40, denoise=True),
    "swi_cleanup_gelu": Variant(activation="swi", denoise=True, cleanup_activation="gelu"),
    "swi_topk": Variant(activation="swi", sparse=True),
    "swi_both": Variant(activation="swi", noise=0.20, sparse=True),
    "gated_roles": Variant(activation="roles"),
    "roles_split": Variant(activation="roles_split"),
    "max3_fixed": Variant(activation="swi", schedule="fixed3"),
    "max3_varied": Variant(activation="swi", schedule="varied3"),
}


class World:
    def __init__(self, args, seed):
        self.e, self.r = args.entities, args.relations
        self.device = torch.device(args.device)
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        self.permanent = args.regime != "prompt"
        self.table = self.random_table(1) if self.permanent else None

    def random_table(self, batch):
        return torch.rand(batch, self.r, self.e, device=self.device, generator=self.rng).argsort(-1)

    def randint(self, upper, shape):
        return torch.randint(upper, shape, device=self.device, generator=self.rng)

    def sample(self, batch, length, split):
        if self.permanent:
            table = self.table.expand(batch, -1, -1)
            facts = None
        else:
            table = self.random_table(batch)
            order = torch.rand(batch, self.r * self.e, device=self.device, generator=self.rng).argsort(-1)
            facts = (order // self.e, order % self.e, table.flatten(1).gather(1, order))
        start = self.randint(self.e, (batch,))
        first = self.randint(self.r, (batch,))
        relations = [first]
        for step in range(1, length):
            allowed = self.randint(self.r - 1, (batch,))
            held_offset = self.r // 2
            allowed += (allowed >= held_offset).long()
            if split == "any":
                offset = self.randint(self.r, (batch,))
            elif split == "held" and step == 1:
                offset = held_offset
            else:
                offset = allowed
            relations.append((relations[-1] + offset) % self.r)
        batch_ids = torch.arange(batch, device=self.device)
        target = start
        truth = []
        for relation in relations:
            target = table[batch_ids, relation, target]
            truth.append(target)
        return facts, start, torch.stack(relations, 1), torch.stack(truth, 1)


class FactReader(nn.Module):
    def __init__(self, width, routing):
        super().__init__()
        self.routing = routing
        self.record = nn.Linear((3 if routing == "joint" else 2) * width, width, bias=False)
        self.source_query = nn.Linear(2 * width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)

    def forward(self, facts, state, operation):
        relation, source, value = facts.chunk(3, -1)
        key_input = facts if self.routing == "joint" else torch.cat((relation, source), -1)
        record = self.record(key_input)
        keys = self.key(record)
        values = self.value(record if self.routing == "joint" else value)
        query = self.source_query(torch.cat((state, operation), -1))
        logits = (keys @ query.unsqueeze(-1)).squeeze(-1) * query.size(-1)**-0.5
        if self.routing == "anchored":
            source_sim = (F.normalize(source, dim=-1) * F.normalize(state, dim=-1).unsqueeze(1)).sum(-1)
            relation_sim = (F.normalize(relation, dim=-1) * F.normalize(operation, dim=-1).unsqueeze(1)).sum(-1)
            logits = logits + 6 * (source_sim + relation_sim)
        weights = logits.softmax(-1)
        return (weights.unsqueeze(1) @ values).squeeze(1)


class Step(nn.Module):
    def __init__(self, args, variant):
        super().__init__()
        width = args.width
        self.variant = variant
        self.reader = FactReader(width, getattr(args, "fact_routing", "joint")) if args.regime == "prompt" else None
        streams = 3 if self.reader is not None else 2
        separate = variant.activation in ("roles_split", "roles_product")
        self.contents = nn.Linear((streams - separate) * width, width)
        hidden = 4 * width if variant.activation == "gelu" else round(8 * width / 3)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        self.gate = nn.Linear(width, hidden, bias=False) if variant.activation != "gelu" else None

    def forward(self, state, operation, facts):
        if self.reader is None:
            inputs = (state, operation)
        else:
            read = self.reader(facts, state, operation)
            inputs = (state, operation, read)
        if self.variant.activation in ("roles_split", "roles_product"):
            inputs = (inputs[0], *inputs[2:])
        combined = self.contents(torch.cat(inputs, -1))
        coefficients = self.up(combined)
        if self.gate is None:
            coefficients = F.gelu(coefficients)
        else:
            separate = self.variant.activation in ("roles", "roles_split", "roles_product")
            gate = self.gate(operation if separate else combined)
            coefficients = coefficients * (gate if self.variant.activation == "roles_product" else F.silu(gate))
        if self.variant.sparse:
            keep = max(1, coefficients.size(-1) // 4)
            indices = coefficients.abs().topk(keep, dim=-1).indices
            active = torch.zeros_like(coefficients).scatter(-1, indices, 1.0)
            coefficients = coefficients * active
        return F.rms_norm(combined + self.down(coefficients), (state.size(-1),))


class Model(nn.Module):
    def __init__(self, args, variant):
        super().__init__()
        self.entities = nn.Embedding(args.entities, args.width)
        self.relations = nn.Embedding(args.relations, args.width)
        self.first = Step(args, variant)
        self.second = Step(args, variant) if variant.untied else None
        self.variant = variant
        self.atomic_noise = args.regime == "atomic"
        if variant.denoise:
            self.cleanup = StateCleanup(args.width, variant.cleanup_activation)

    def logits(self, state):
        scale = state.size(-1)**0.5
        outputs = F.rms_norm(self.entities.weight, (state.size(-1),))
        return state @ outputs.T / scale

    def encode_facts(self, facts):
        if facts is None:
            return None
        relation, subject, value = facts
        return torch.cat((self.relations(relation), self.entities(subject), self.entities(value)), -1)

    def transfer(self, state):
        if self.variant.denoise:
            return self.cleanup(state)
        if self.variant.interface == "free":
            return state
        factor = 1 if self.variant.interface == "soft" else 4
        weights = (self.logits(state) * factor).softmax(-1)
        return F.rms_norm(weights @ self.entities.weight, (state.size(-1),))

    def forward(self, facts, start, relations, injection=None, noise=None, score_all=True):
        state = self.entities(start)
        facts = self.encode_facts(facts)
        scores, states = [], []
        for index, relation in enumerate(relations.unbind(1)):
            if index:
                state = self.transfer(state)
                if injection is not None:
                    state = self.entities(injection[:, index - 1])
                if noise is not None:
                    state = state + noise
            # Atomic-only training has no internal transition. Perturb the
            # entity input to train the same reader on imprecise states.
            if self.training and self.variant.noise and (index or self.atomic_noise):
                state = state + torch.randn_like(state) * self.variant.noise
            step = self.first if self.second is None or index == 0 else self.second
            state = step(state, self.relations(relation), facts)
            if score_all or index + 1 == relations.size(1):
                scores.append(self.logits(state))
            states.append(state)
        return torch.stack(scores, 1), torch.stack(states, 1)


class StateCleanup(nn.Module):
    def __init__(self, width, activation):
        super().__init__()
        hidden = (3 if activation == "gelu" else 2) * width
        self.gate = nn.Linear(width, hidden, bias=False) if activation == "swi" else None
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, state):
        values = self.up(state)
        activations = F.gelu(values) if self.gate is None else F.silu(self.gate(state)) * values
        correction = self.down(activations)
        return F.rms_norm(state + correction, (state.size(-1),))


def training_length(variant, regime, step):
    if regime == "atomic":
        return 1
    if variant.schedule == "varied3":
        return (1, 2, 3, 3)[step % 4]
    if variant.schedule == "fixed3":
        return (1, 3, 1, 3)[step % 4]
    return (1, 2, 2, 2)[step % 4]


@torch.inference_mode()
def evaluate(model, world, args, step_seed):
    model.eval()
    rng = world.rng
    world.rng = torch.Generator(device=world.device).manual_seed(step_seed)
    cases = [("atomic", 1, "seen"), ("seen2", 2, "seen"), ("held2", 2, "held")]
    cases.extend((f"depth{length}", length, "any") for length in args.eval_depths)
    rows = {}
    noise_rng = torch.Generator(device=world.device).manual_seed(step_seed + 1)
    for case, length, split in cases:
        totals = torch.zeros(8, device=world.device)
        for _ in range(args.eval_batches):
            facts, start, rel, truth = world.sample(args.batch, length, split)
            logits, states = model(facts, start, rel)
            predictions = logits.argmax(-1)
            hits = predictions[:, -1] == truth[:, -1]
            totals[0] += hits.sum()
            totals[1] += (predictions[:, 0] == truth[:, 0]).sum()
            if length == 2:
                forced, _ = model(facts, start, rel, injection=truth)
                forced_hits = forced[:, -1].argmax(-1) == truth[:, -1]
                totals[2] += forced_hits.sum()
                totals[3] += (forced_hits & ~hits).sum()
                noise = torch.randn(states[:, 0].shape, device=world.device, generator=noise_rng) * 0.35
                perturbed, noisy_states = model(facts, start, rel, noise=noise)
                totals[4] += (perturbed[:, -1].argmax(-1) == truth[:, -1]).sum()
                totals[5] += (noisy_states[:, -1] - states[:, -1]).norm(dim=-1).div(noise.norm(dim=-1)).sum()
                totals[6] += (predictions[:, 0] == truth[:, 0]).logical_and(~hits).sum()
                probs = logits[:, 0].softmax(-1)
                totals[7] += -(probs * probs.clamp_min(1e-8).log()).sum()
        count = args.batch * args.eval_batches
        answer, first, forced, recoveries, noisy, drift, good_first_error, entropy = totals.tolist()
        rows[case] = {"accuracy": answer / count, "first_accuracy": first / count, "examples": count}
        if length == 2:
            rows[case].update(oracle_intermediate=forced / count,
                              recovered=recoveries / (count - answer) if answer < count else None,
                              noisy_accuracy=noisy / count, noise_gain=drift / count,
                              correct_first_wrong_final=good_first_error / count,
                              intermediate_entropy=entropy / count)
    world.rng = rng
    model.train()
    return rows


def run(args):
    variant_rows = []
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for name in args.modes:
            variant = VARIANTS[name]
            torch.manual_seed(seed)
            world = World(args, seed + 11)
            model = Model(args, variant).to(world.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
            start = time.perf_counter()
            for step in range(1, args.steps + 1):
                length = 1 if step <= args.warmup_atomic else training_length(variant, args.regime, step)
                facts, source, rel, truth = world.sample(args.batch, length, "seen")
                scores, states = model(facts, source, rel, score_all=False)
                loss = F.cross_entropy(scores[:, -1], truth[:, -1])
                if variant.alignment:
                    # Use only the answer already provided for the final step.
                    expected = model.entities(truth[:, -1]).detach()
                    disagreement = 1 - F.cosine_similarity(states[:, -1], expected, dim=-1)
                    loss = loss + variant.alignment * disagreement.mean()
                if variant.denoise:
                    expected = model.entities(truth[:, -1]).detach()
                    emitted = states[:, -1].detach()
                    cleaned = model.cleanup(emitted + 0.25 * torch.randn_like(emitted))
                    loss = loss + (1 - F.cosine_similarity(cleaned, expected, dim=-1)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if step % args.report_every == 0 or step == args.steps:
                    scores = evaluate(model, world, args, seed + 100_000)
                    row = dict(seed=seed, mode=name, step=step, parameters=sum(p.numel() for p in model.parameters()),
                               seconds=time.perf_counter() - start, training_loss=loss.item(), scores=scores)
                    variant_rows.append(row)
                    temporary = output.with_suffix(".tmp")
                    temporary.write_text(json.dumps({"config": vars(args), "rows": variant_rows}, indent=2) + "\n")
                    temporary.replace(output)
                    print(name, seed, step, {case: round(m["accuracy"], 3) for case, m in scores.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--modes", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    cli.add_argument("--seeds", nargs="+", type=int, default=[0])
    cli.add_argument("--regime", choices=["prompt", "atomic", "parametric"], default="prompt")
    cli.add_argument("--fact-routing", choices=["joint", "roles", "anchored"], default="joint")
    cli.add_argument("--entities", type=int, default=12)
    cli.add_argument("--relations", type=int, default=4)
    cli.add_argument("--width", type=int, default=48)
    cli.add_argument("--batch", type=int, default=48)
    cli.add_argument("--steps", type=int, default=1000)
    cli.add_argument("--warmup-atomic", type=int, default=0)
    cli.add_argument("--report-every", type=int, default=500)
    cli.add_argument("--eval-batches", type=int, default=6)
    cli.add_argument("--eval-depths", nargs="+", type=int, default=[3, 4, 8])
    cli.add_argument("--lr", type=float, default=0.002)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--output", default="composition_experiments/results/transfer.json")
    args = cli.parse_args()
    if min(args.entities, args.relations) < 2 or min(args.width, args.batch, args.steps,
                                                       args.report_every, args.eval_batches) < 1:
        cli.error("invalid size or training budget")
    if not 0 <= args.warmup_atomic < args.steps:
        cli.error("invalid warmup length")
    if any(length < 3 for length in args.eval_depths):
        cli.error("--eval-depths must contain lengths of at least 3")
    run(args)
