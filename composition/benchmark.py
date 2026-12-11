"""Train small models on compositions of relations from fresh random graphs."""
import argparse
import json
import time
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deltaloop"))
from deltaloop.model import Block, DeltaLoopBank, DeltaLoopConfig, RMSNorm


MODES = ("stack_small", "stack_deep", "loop", "bank_append", "bank_scatter", "routed", "routed_untied")


class Tasks:
    def __init__(self, entities, relations, device, seed):
        self.entities, self.relations, self.device = entities, relations, device
        self.rng = torch.Generator(device=device).manual_seed(seed)
        first, second = torch.meshgrid(
            torch.arange(relations, device=device), torch.arange(relations, device=device), indexing="ij"
        )
        self.pairs = torch.stack((first, second), dim=-1).reshape(-1, 2)
        held = (second - first).remainder(relations).flatten() == relations // 2
        self.train, self.held = self.pairs[~held], self.pairs[held]

    def randint(self, high, shape):
        return torch.randint(high, shape, generator=self.rng, device=self.device)

    def graph(self, count):
        e, r = self.entities, self.relations
        table = torch.rand(count, r, e, generator=self.rng, device=self.device).argsort(-1)
        order = torch.rand(count, r * e, generator=self.rng, device=self.device).argsort(-1)
        facts = torch.stack((order // e, order % e, table.flatten(1).gather(1, order)), dim=-1)
        return table, facts

    def sample(self, count, split="id", task="mixed"):
        e, r = self.entities, self.relations
        pos = torch.arange(count, device=self.device)
        table, facts = self.graph(count)
        if task == "mixed":
            kind = self.randint(5, (count,))
            one_hop, branching = kind == 0, kind >= 3
        else:
            one_hop = torch.full((count,), task == "one", device=self.device)
            branching = torch.full((count,), task == "branch", device=self.device)
        pairs = self.train[self.randint(len(self.train), (count, 2))]
        if split == "held":
            pairs[:, 0] = self.held[self.randint(len(self.held), (count,))]
        pairs[one_hop, 0, 1] = r
        # Identity relation for one-hop questions, excluded from source facts.
        maps = torch.cat((table, torch.arange(e, device=self.device).expand(count, 1, e)), dim=1)
        composed = maps[pos[:, None], pairs[:, :, 1]].gather(-1, maps[pos[:, None], pairs[:, :, 0]])
        start_a = self.randint(e, (count,))
        answer_a = composed[pos, 0, start_a]
        matched = self.randint(2, (count,)).bool()
        answer_b = torch.where(matched, answer_a, (answer_a + self.randint(e - 1, (count,)) + 1) % e)
        start_b = composed[:, 1].argsort(-1)[pos, answer_b]
        queries = torch.cat((torch.stack((start_a, start_b), dim=-1).unsqueeze(-1), pairs), dim=-1)
        queries[~branching, 1] = 0
        donor_answer = torch.where(
            branching & ~matched, answer_b,
            (answer_a + self.randint(e - 1, (count,)) + 1) % e,
        )
        donors = queries.clone()
        donors[:, 0, 0] = composed[:, 0].argsort(-1)[pos, donor_answer]
        return facts, queries, branching, answer_a, matched.long(), donors, donor_answer


class CompositionModel(nn.Module):
    def __init__(self, mode, args):
        super().__init__()
        h = args.width
        self.mode, self.cycles = mode, args.cycles
        self.entity = nn.Embedding(args.entities, h)
        self.target_role = nn.Linear(h, h, bias=False)
        self.relation = nn.Embedding(args.relations + 1, h)
        self.second_role = nn.Linear(h, h, bias=False)
        self.token_role = nn.Parameter(torch.empty(3, h))
        nn.init.normal_(self.token_role, std=h**-0.5)
        self.blocks = nn.ModuleList(
            Block(h, args.heads) for _ in range(args.cycles if mode == "stack_deep" else 1)
        )
        if mode.startswith("bank"):
            self.bank = DeltaLoopBank(DeltaLoopConfig(
                d_model=h, n_blocks=1, cycles=args.cycles,
                write_mode="scatter" if mode == "bank_scatter" else "none",
            ))
        self.norm = RMSNorm(h)
        self.answer = nn.Linear(h, args.entities)
        self.compare = nn.Linear(4 * h, 2)

    def encode(self, facts, queries):
        relation, source, target = facts.unbind(-1)
        start, first, second = queries.unbind(-1)
        memory = self.relation(relation) + self.entity(source) + self.target_role(self.entity(target))
        question = self.entity(start) + self.relation(first) + self.second_role(self.relation(second))
        return torch.cat((memory + self.token_role[0], question + self.token_role[1:]), dim=1)

    def forward(self, facts, queries, patch=None):
        h = self.encode(facts, queries)
        bank = getattr(self, "bank", None)
        if bank is not None:
            bank.reset(h)
        first_slot = None
        calls = 1 if self.mode == "stack_small" else self.cycles
        for cycle in range(calls):
            if bank is not None:
                h = bank.read(0)
            block = self.blocks[cycle if self.mode == "stack_deep" else 0]
            h, delta = block(h)
            if cycle == 0 and calls > 1:
                source = delta if bank is not None else h
                first_slot = source[:, -2].clone()
                if patch is not None:
                    source = torch.cat((source[:, :-2], patch[:, None], source[:, -1:]), dim=1)
                    if bank is None:
                        h = source
                    else:
                        delta = source
            if bank is not None:
                bank.write(delta, 0)
        if bank is not None:
            h = bank.read(1)
            bank._slots = []
        a, b = self.norm(h[:, -2:]).unbind(1)
        return self.answer(a), self.compare(torch.cat((a, b, a - b, a * b), -1)), first_slot


class LearnedLookup(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.identity = args.relations
        self.entity_query = nn.Embedding(args.entities, args.width)
        self.entity_key = nn.Embedding(args.entities, args.width)
        self.relation_query = nn.Embedding(args.relations + 1, args.width)
        self.relation_key = nn.Embedding(args.relations, args.width)

    def forward(self, relation, source, values, state, instruction):
        entity_keys = F.normalize(self.entity_key(source), dim=-1)
        relation_keys = F.normalize(self.relation_key(relation), dim=-1)
        entity_basis = F.normalize(self.entity_query.weight, dim=-1)
        entity = F.normalize(state @ entity_basis, dim=-1)
        operator = F.normalize(self.relation_query(instruction), dim=-1)
        logits = entity @ entity_keys.mT + operator @ relation_keys.mT
        result = (12 * logits).softmax(-1) @ values
        return torch.where((instruction == self.identity).unsqueeze(-1), state, result)


class RoutedComposition(nn.Module):
    """Write an entity distribution, in the format the next learned lookup reads."""

    def __init__(self, mode, args):
        super().__init__()
        self.entities = args.entities
        self.first_lookup = LearnedLookup(args)
        self.second_lookup = LearnedLookup(args) if mode == "routed_untied" else None

    def forward(self, facts, queries, patch=None):
        relation, source, target = facts.unbind(-1)
        start, first, second = queries.unbind(-1)
        values = F.one_hot(target, self.entities).float()
        middle = self.first_lookup(relation, source, values, F.one_hot(start, self.entities).float(), first)
        first_slot = middle[:, 0]
        if patch is not None:
            middle = torch.stack((patch, middle[:, 1]), dim=1)
        lookup = self.first_lookup if self.second_lookup is None else self.second_lookup
        a, b = lookup(relation, source, values, middle, second).unbind(1)
        same = (a * b).sum(-1)
        return a.clamp_min(1e-8).log(), torch.stack((1 - same, same), -1).clamp_min(1e-8).log(), first_slot

    def follow_path(self, facts, start, instructions):
        relation, source, target = facts.unbind(-1)
        values = F.one_hot(target, self.entities).float()
        state = F.one_hot(start, self.entities).float()
        for instruction in instructions.unbind(-1):
            state = self.first_lookup(relation, source, values, state.unsqueeze(1), instruction.unsqueeze(1))
            state = state.squeeze(1)
        return state.argmax(-1)


def loss_for(model, data):
    facts, queries, branching, labels, same, _, _ = data
    entity, comparison, _ = model(facts, queries)
    entity_loss = F.cross_entropy(entity, labels, reduction="none")
    comparison_loss = F.cross_entropy(comparison, same, reduction="none")
    return torch.where(branching, comparison_loss, entity_loss).mean()


@torch.inference_mode()
def evaluate(model, device, args, seed):
    rng = Tasks(args.entities, args.relations, device, seed + 100_000)
    rows = {}
    for split, task in (("id", "one"), ("id", "chain"), ("held", "chain"), ("id", "branch"), ("held", "branch")):
        totals = torch.zeros(7, device=device)
        count = 0
        for _ in range(args.eval_batches):
            data = rng.sample(args.batch, split, task)
            facts, queries, _, labels, same, donor, donor_labels = data
            logits, compare, state = model(facts, queries)
            original = compare.argmax(-1) if task == "branch" else logits.argmax(-1)
            expected = same if task == "branch" else labels
            totals[0] += (original == expected).sum()
            if state is not None and task != "one":
                donor_logits, donor_compare, donor_state = model(facts, donor)
                patch_logits, patch_compare, _ = model(facts, queries, patch=donor_state)
                donor_pred = donor_compare.argmax(-1) if task == "branch" else donor_logits.argmax(-1)
                patched = patch_compare.argmax(-1) if task == "branch" else patch_logits.argmax(-1)
                target = 1 - same if task == "branch" else donor_labels
                eligible = (original == expected) & (donor_pred == target)
                totals[1] += (donor_pred == target).sum()
                totals[2] += (patched == target).sum()
                totals[3] += eligible.sum()
                totals[4] += ((patched == target) & eligible).sum()
            if isinstance(model, RoutedComposition):
                relation, source, value = facts.unbind(-1)

                def exact_hop(entity, operator):
                    hit = (entity[:, None] == source) & (operator[:, None] == relation)
                    return torch.where(operator == args.relations, entity, (value * hit).sum(-1))

                initial, first, second = queries[:, 0].unbind(-1)
                true_middle = exact_hop(initial, first)
                totals[5] += (state.argmax(-1) == true_middle).sum()
                forced_middle = (true_middle + 1) % args.entities
                forced_state = F.one_hot(forced_middle, args.entities).float()
                forced_entity, forced_comparison, _ = model(facts, queries, patch=forced_state)
                forced_answer = exact_hop(forced_middle, second)
                if task == "branch":
                    initial_b, first_b, second_b = queries[:, 1].unbind(-1)
                    answer_b = exact_hop(exact_hop(initial_b, first_b), second_b)
                    totals[6] += (forced_comparison.argmax(-1) == (forced_answer == answer_b)).sum()
                else:
                    totals[6] += (forced_entity.argmax(-1) == forced_answer).sum()
            count += len(facts)
        acc, donor, patch, eligible, patch_eligible, middle, forced = totals.tolist()
        metrics = {"accuracy": acc / count, "examples": count}
        if state is not None and task != "one":
            metrics.update(donor_accuracy=donor / count, patch_accuracy=patch / count,
                           patch_eligible_count=int(eligible),
                           patch_agreement_if_both_inputs_correct=patch_eligible / eligible if eligible else None)
        if isinstance(model, RoutedComposition):
            metrics.update(intermediate_accuracy=middle / count, forced_intermediate_accuracy=forced / count)
        rows[f"{split}_{task}"] = metrics
    return rows


@torch.inference_mode()
def evaluate_depth(model, device, args, seed):
    gen = Tasks(args.entities, args.relations, device, seed + 200_000)
    scores = {}
    position = torch.arange(args.batch, device=device)
    for length in args.depth_eval:
        hits = torch.zeros((), device=device)
        for _ in range(args.eval_batches):
            table, facts = gen.graph(args.batch)
            start = gen.randint(args.entities, (args.batch,))
            instructions = gen.randint(args.relations, (args.batch, length))
            target = start
            for instruction in instructions.unbind(-1):
                target = table[position, instruction, target]
            hits += (model.follow_path(facts, start, instructions) == target).sum()
        count = args.batch * args.eval_batches
        scores[str(length)] = {"accuracy": hits.item() / count, "examples": count}
    return scores


def run(args):
    device = torch.device(args.device)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        for mode in args.modes:
            torch.manual_seed(seed)
            model = (RoutedComposition(mode, args) if mode.startswith("routed") else CompositionModel(mode, args))
            model = model.to(device)
            train = Tasks(args.entities, args.relations, device, seed)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
            start = time.perf_counter()
            for step in range(1, args.steps + 1):
                task = "one" if step <= args.warmup_one else "mixed"
                loss = loss_for(model, train.sample(args.batch, task=task))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if step % args.report_every == 0 or step == args.steps:
                    scores = evaluate(model, device, args, seed)
                    row = dict(mode=mode, seed=seed, step=step, loss=loss.item(),
                               seconds=time.perf_counter() - start,
                               parameters=sum(x.numel() for x in model.parameters()), scores=scores)
                    if args.depth_eval and mode == "routed" and step == args.steps:
                        row["depth_scores"] = evaluate_depth(model, device, args, seed)
                    rows.append(row)
                    temporary = output.with_suffix(".tmp")
                    temporary.write_text(json.dumps({"config": vars(args), "rows": rows}, indent=2) + "\n")
                    temporary.replace(output)
                    print(mode, seed, step, f"loss={loss.item():.3f}",
                          {key: round(val["accuracy"], 3) for key, val in scores.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--entities", type=int, default=8)
    parser.add_argument("--relations", type=int, default=4)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--warmup-one", type=int, default=0)
    parser.add_argument("--report-every", type=int, default=400)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--depth-eval", nargs="+", type=int, default=[])
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="composition_experiments/results/benchmark.json")
    args = parser.parse_args()
    if min(args.entities, args.relations, args.cycles) < 2:
        parser.error("need at least two entities, relations and cycles")
    if min(args.batch, args.steps, args.report_every, args.eval_batches, args.width, args.heads) < 1:
        parser.error("batch, steps, reporting settings, width and heads must be positive")
    if args.width % args.heads:
        parser.error("--width must be divisible by --heads")
    if not 0 <= args.warmup_one < args.steps:
        parser.error("--warmup-one must be nonnegative and shorter than training")
    if any(length < 1 for length in args.depth_eval):
        parser.error("--depth-eval requires positive path lengths")
    run(args)
