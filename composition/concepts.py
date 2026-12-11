"""Compose attributes, reuse the result, and compare two serial branches."""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from transfer import Step, VARIANTS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deltaloop"))
from deltaloop.model import DeltaLoopBank, DeltaLoopConfig


class Scenes:
    def __init__(self, args, seed):
        self.device = torch.device(args.device)
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        self.colors, self.shapes = args.colors, args.shapes
        self.entities = self.colors * self.shapes
        self.delayed_cue = getattr(args, "delayed_cue", False)

    def rand(self, *shape):
        return torch.rand(shape, device=self.device, generator=self.rng)

    def sample(self, count, split, distractors=0):
        e = self.entities
        rows = torch.arange(count, device=self.device)
        ids = torch.arange(e, device=self.device).expand(count, e)
        grid = self.rand(count, e).argsort(-1)
        colors, shapes = grid // self.shapes, grid % self.shapes
        held = (colors + shapes).remainder(4) == 0
        candidates_a = held if split == "held" else ~held
        source_a = self.rand(count, e).masked_fill(~candidates_a, -1).argmax(1)

        order = self.rand(count, e).argsort(-1)
        left = torch.empty_like(order).scatter(1, order, order.roll(1, dims=1))
        right = torch.empty_like(order).scatter(1, order, order.roll(-1, dims=1))
        moves = torch.stack((left, right), dim=1)
        operator_a = (self.rand(count) > 0.5).long()
        answer_a = moves[rows, operator_a, source_a]
        comparison = self.rand(count) > 0.5
        end_matches_a = moves == answer_a[:, None, None]
        valid_b = (end_matches_a == comparison[:, None, None]) & ~held[:, None, :]
        valid_comparison = valid_b.flatten(1).any(1)
        chosen_b = self.rand(count, 2, e).masked_fill(~valid_b, -1).flatten(1).argmax(1)
        operator_b, source_b = chosen_b // e, chosen_b % e
        answer_b = moves[rows, operator_b, source_b]

        def query(source, operator):
            return colors[rows, source], shapes[rows, source], operator

        intervening = []
        for _ in range(distractors):
            source = self.rand(count, e).masked_fill(held, -1).argmax(1)
            direction = (self.rand(count) > 0.5).long()
            intervening.append(query(source, direction))
        data = {
            "attributes": (colors, shapes, ids),
            "moves": (ids, left, right),
            "queries": (query(source_a, operator_a), query(source_b, operator_b)),
            "sources": (source_a, source_b),
            "targets": (answer_a, answer_b),
            "reverse_a": moves[rows, 1 - operator_a, source_a],
            "comparison": comparison.long(),
            "valid": valid_comparison,
            "intervening": intervening,
        }
        if self.delayed_cue:
            # Tags are independent of the scene, branch identity and position.
            data["tags"] = self.rand(count, 32).topk(distractors + 1).indices
            data["prior_order"] = self.rand(count, distractors + 1).argsort(-1)
        return data


class HistoryAttention(nn.Module):
    """Read-only attention over the same history available to the bank."""

    def __init__(self, width, full):
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False) if full else nn.Identity()
        self.recency = nn.Linear(2, 1, bias=False)

    def forward(self, history, query):
        states = torch.stack(history, 1)
        width = states.size(-1)
        states = F.rms_norm(states, (width,))
        q = self.query(F.rms_norm(query, (width,)))
        logits = (self.key(states) * q[:, None]).sum(-1) * width**-0.5
        position = torch.arange(len(history), dtype=states.dtype, device=states.device)
        coordinates = torch.stack((position / max(len(history) - 1, 1), 1 / (position + 1)), -1)
        scores = (logits + self.recency(coordinates).flatten()).softmax(1)
        return (self.value(states) * scores.unsqueeze(-1)).sum(1)


class ConceptModel(nn.Module):
    def __init__(self, args, activation, memory):
        super().__init__()
        h = args.width
        self.memory = memory
        self.fact_routing = args.fact_routing
        self.delayed_cue = getattr(args, "delayed_cue", False)
        self.entities = nn.Embedding(args.colors * args.shapes, h)
        self.colors = nn.Embedding(args.colors, h)
        self.shapes = nn.Embedding(args.shapes, h)
        self.directions = nn.Embedding(2, h)
        self.anchor = nn.Parameter(torch.zeros(h))
        self.selector = nn.Linear(2 * h, h, bias=False)
        variant = VARIANTS[activation]
        self.step = Step(args, variant)
        self.compare = nn.Linear(4 * h, 2)
        if self.delayed_cue:
            self.tags = nn.Embedding(32, h)
        if memory in ("attention", "attention_full"):
            self.history_attention = HistoryAttention(h, full=memory == "attention_full")
        if memory in ("append", "scatter"):
            self.bank = DeltaLoopBank(DeltaLoopConfig(d_model=h, n_blocks=2, cycles=1,
                                                     dynamic_query=self.delayed_cue,
                                                     write_mode="scatter" if memory == "scatter" else "none"))

    def score(self, state):
        return state @ F.rms_norm(self.entities.weight, (state.size(-1),)).T / state.size(-1)**0.5

    def run_branch(self, query, motion, objects, initial, reverse=False, force=None):
        color, shape, direction = query
        if self.fact_routing == "anchored":
            selection = self.step(initial + self.colors(color), self.shapes(shape), objects)
        else:
            instruction = self.selector(torch.cat((self.colors(color), self.shapes(shape)), dim=-1))
            selection = self.step(initial, instruction, objects)
        if force is not None:
            selection = self.entities(force)
        direction = 1 - direction if reverse else direction
        moved = self.step(selection, self.directions(direction), motion)
        return selection, moved

    def encode_scene(self, data):
        color_ids, shape_ids, ids = data["attributes"]
        subjects, left, right = data["moves"]
        objects = torch.cat((self.shapes(shape_ids), self.colors(color_ids), self.entities(ids)), -1)
        rs = self.directions(torch.arange(2, device=ids.device))
        directions = rs.view(1, 2, 1, -1).expand(*ids.shape[:1], 2, ids.size(1), -1).flatten(1, 2)
        motion = torch.cat((directions, self.entities(subjects).repeat(1, 2, 1),
                            self.entities(torch.cat((left, right), dim=1))), dim=-1)
        return motion, objects, self.anchor.expand(len(ids), -1)

    def forward(self, data, task, reverse=False, force=None):
        motion, objects, anchor = self.encode_scene(data)
        query_a, query_b = data["queries"]
        selected, a = self.run_branch(query_a, motion, objects, anchor, reverse, force)
        if task != "compare":
            return self.score(selected), self.score(a), None

        # Only one branch is computed at a time. The carry baseline keeps A in
        # the working vector itself. Other variants reset it and save A outside.
        bank = getattr(self, "bank", None)
        attention = getattr(self, "history_attention", None)
        if bank is not None:
            bank.reset(anchor.unsqueeze(1))
        history = [anchor]
        if self.delayed_cue:
            # Select the requested tag only after the prior branches are stored.
            earlier = torch.stack([torch.stack(values, 1) for values in zip(query_a, *data["intervening"])], -1)
            tags = self.tags(data["tags"])
            row = torch.arange(len(anchor), device=anchor.device)
            for indices in data["prior_order"].unbind(1):
                query = earlier[row, indices].unbind(1)
                _, state = self.run_branch(query, motion, objects, anchor)
                tagged = state + tags[row, indices]
                if bank is not None:
                    bank.write(tagged.unsqueeze(1), 0)
                if attention is not None:
                    history.append(tagged)
            _, b = self.run_branch(query_b, motion, objects, anchor)
            cue = tags[:, 0] + b
        else:
            if bank is not None:
                bank.write(a.unsqueeze(1), 0)
            if attention is not None:
                history.append(a)
            current = a
            for distractor in data["intervening"]:
                initial = current if self.memory == "carry" else anchor
                _, current = self.run_branch(distractor, motion, objects, initial)
                if bank is not None:
                    bank.write(current.unsqueeze(1), 1)
                if attention is not None:
                    history.append(current)
            b_initial = current if self.memory == "carry" else anchor
            _, b = self.run_branch(query_b, motion, objects, b_initial)
            cue = b
        if attention is not None:
            saved = attention([*history, b], cue)
        elif self.memory == "carry":
            saved = b
        elif self.memory == "snapshot":
            saved = a
        else:
            bank.write(b.unsqueeze(1), 1)
            saved = bank.read(2, cur=cue.unsqueeze(1)).squeeze(1)
            bank._slots = []
        equality = self.compare(torch.cat((saved, b, saved - b, saved * b), dim=-1))
        return self.score(selected), self.score(a), equality


def train_case(model, data, task):
    selected, moved, comparison = model(data, task)
    if task == "select":
        return F.cross_entropy(selected, data["sources"][0])
    if task == "move":
        return F.cross_entropy(moved, data["targets"][0])
    mask = data["valid"]
    loss = F.cross_entropy(comparison, data["comparison"], reduction="none")
    return (loss * mask).sum() / mask.sum().clamp_min(1)


@torch.inference_mode()
def evaluate(model, args, seed):
    model.eval()
    gen = Scenes(args, seed + 100_000)
    results = {}
    for split in ("seen", "held"):
        totals = torch.zeros(7, device=gen.device)
        for _ in range(args.eval_batches):
            data = gen.sample(args.batch, split)
            selected, moved, compared = model(data, "compare")
            _, reverse, _ = model(data, "move", reverse=True)
            _, forced, _ = model(data, "move", force=data["sources"][0])
            totals[0] += (selected.argmax(-1) == data["sources"][0]).sum()
            totals[1] += (moved.argmax(-1) == data["targets"][0]).sum()
            totals[2] += (reverse.argmax(-1) == data["reverse_a"]).sum()
            totals[3] += (forced.argmax(-1) == data["targets"][0]).sum()
            valid, truth = data["valid"], data["comparison"]
            totals[4] += ((compared.argmax(-1) == truth) & valid).sum()
            totals[5] += valid.sum()
            totals[6] += (truth * valid).sum()
        selected, moved, reverse, forced, compare, valid, pos = totals.tolist()
        n = args.eval_batches * args.batch
        results[split] = dict(select=selected / n, reuse=moved / n, reverse=reverse / n,
                              reuse_with_oracle=forced / n, compare=compare / valid,
                              examples=n, compare_examples=int(valid), compare_positive=pos / valid)
    for distractors in args.stress:
        totals = torch.zeros(2, device=gen.device)
        for _ in range(args.eval_batches):
            data = gen.sample(args.batch, "held", distractors)
            _, _, compared = model(data, "compare")
            totals[0] += ((compared.argmax(-1) == data["comparison"]) & data["valid"]).sum()
            totals[1] += data["valid"].sum()
        correct, valid = totals.tolist()
        results[f"held_interference_{distractors}"] = {"compare": correct / valid, "examples": int(valid)}
    model.train()
    return results


def run(args):
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        for case in args.cases:
            activation, memory = case.split(":")
            torch.manual_seed(seed)
            gen = Scenes(args, seed + 11)
            model = ConceptModel(args, activation, memory).to(gen.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
            for step in range(1, args.steps + 1):
                task = ("select", "move")[step % 2] if step <= args.warmup else ("select", "move", "compare", "compare")[step % 4]
                distractors = args.distractors if task == "compare" else 0
                loss = train_case(model, gen.sample(args.batch, "seen", distractors), task)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if step % args.report_every == 0 or step == args.steps:
                    scores = evaluate(model, args, seed)
                    rows.append(dict(case=case, seed=seed, step=step, metrics=scores,
                                     parameters=sum(p.numel() for p in model.parameters())))
                    temporary = output.with_suffix(".tmp")
                    temporary.write_text(json.dumps({"config": vars(args), "rows": rows}, indent=2) + "\n")
                    temporary.replace(output)
                    print(case, seed, step, scores, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cases", nargs="+", default=["free:snapshot", "swi:snapshot", "roles_split:snapshot",
                                                    "swi:carry", "swi:append", "swi:scatter"])
    cli.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    cli.add_argument("--colors", type=int, default=4)
    cli.add_argument("--shapes", type=int, default=4)
    cli.add_argument("--width", type=int, default=48)
    cli.add_argument("--batch", type=int, default=48)
    cli.add_argument("--steps", type=int, default=1500)
    cli.add_argument("--warmup", type=int, default=500)
    cli.add_argument("--report-every", type=int, default=750)
    cli.add_argument("--eval-batches", type=int, default=6)
    cli.add_argument("--distractors", type=int, default=0)
    cli.add_argument("--stress", nargs="+", type=int, default=[])
    cli.add_argument("--delayed-cue", action="store_true")
    cli.add_argument("--lr", type=float, default=0.002)
    cli.add_argument("--fact-routing", choices=["joint", "roles", "anchored"], default="joint")
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--output", default="composition_experiments/results/concepts.json")
    args = cli.parse_args()
    args.regime = "prompt"
    if min(args.colors, args.shapes) < 4 or min(args.width, args.batch, args.steps,
                                               args.eval_batches, args.report_every) < 1:
        cli.error("invalid dimensions")
    if not 0 <= args.warmup < args.steps:
        cli.error("invalid warmup")
    if min([args.distractors, *args.stress]) < 0:
        cli.error("distractor counts must be nonnegative")
    for case in args.cases:
        activation, separator, memory = case.partition(":")
        memories = ("carry", "snapshot", "append", "scatter", "attention", "attention_full")
        if not separator or activation not in VARIANTS or memory not in memories:
            cli.error(f"invalid case {case}")
        if args.delayed_cue and memory == "carry":
            cli.error("late cue cannot use the single carry baseline")
    if args.delayed_cue and max([args.distractors, *args.stress]) >= 32:
        cli.error("need unique tags for all prior branches")
    run(args)
