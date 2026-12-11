"""Compare memory heads over identical, cached outputs of a frozen concept model."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from concepts import ConceptModel, DeltaLoopBank, DeltaLoopConfig, HistoryAttention, Scenes, train_case


MODES = ("snapshot", "append", "scatter", "attention", "attention_full")


class MemoryHead(nn.Module):
    def __init__(self, width, mode, delayed):
        super().__init__()
        self.mode, self.delayed = mode, delayed
        self.compare = nn.Linear(4 * width, 2)
        if delayed and mode != "snapshot":
            self.tags = nn.Embedding(32, width)
        if mode.startswith("attention"):
            self.attention = HistoryAttention(width, full=mode == "attention_full")
        if mode in ("append", "scatter"):
            self.bank = DeltaLoopBank(DeltaLoopConfig(
                d_model=width, n_blocks=2, cycles=1, dynamic_query=delayed,
                write_mode="scatter" if mode == "scatter" else "none",
            ))

    def forward(self, anchors, past, current, tags, order):
        if self.mode == "snapshot":
            saved = past[:, 0]
        else:
            if self.delayed:
                codes = self.tags(tags)
                past = (past + codes).gather(1, order.unsqueeze(-1).expand_as(past))
                cue = current + codes[:, 0]
            else:
                cue = current
            if self.mode.startswith("attention"):
                saved = self.attention([anchors, *past.unbind(1), current], cue)
            else:
                self.bank.reset(anchors.unsqueeze(1))
                for index, previous in enumerate(past.unbind(1)):
                    self.bank.write(previous.unsqueeze(1), 0 if self.delayed or index == 0 else 1)
                self.bank.write(current.unsqueeze(1), 1)
                saved = self.bank.read(2, cur=cue.unsqueeze(1)).squeeze(1)
                self.bank._slots = []
        return self.compare(torch.cat((saved, current, saved - current, saved * current), -1))


def pretrain(args, seed):
    torch.manual_seed(seed)
    latent = ConceptModel(args, "swi", "snapshot").to(args.device)
    gen = Scenes(args, seed + 11)
    opt = torch.optim.AdamW(latent.parameters(), lr=args.lr)
    for step in range(args.fact_steps):
        task = "select" if step % 2 == 0 else "move"
        loss = train_case(latent, gen.sample(args.batch, "seen"), task)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return latent.eval()


@torch.no_grad()
def traces(args, base, seed, delayed, count, split, distractors):
    gen = Scenes(args, seed)
    gen.delayed_cue = delayed
    pieces = []
    for start in range(0, count, args.batch):
        batch = min(count - start, args.batch)
        scene = gen.sample(batch, split, distractors)
        motion, objects, anchor = base.encode_scene(scene)
        query_a, query_b = scene["queries"]
        queries = (query_a, *scene["intervening"], query_b)
        fields = [torch.stack(inputs, 1).flatten() for inputs in zip(*queries)]
        repeated = [item.repeat_interleave(len(queries), 0) for item in (motion, objects, anchor)]
        _, moved = base.run_branch(fields, *repeated)
        states = moved.reshape(batch, len(queries), -1)
        valid = scene["valid"]
        tags = scene["tags"] if delayed else torch.zeros(batch, len(queries)-1, device=args.device, dtype=torch.long)
        order = scene["prior_order"] if delayed else tags
        labels = scene["comparison"]
        both = (base.score(states[:, 0]).argmax(-1) == scene["targets"][0])
        both &= (base.score(states[:, -1]).argmax(-1) == scene["targets"][1])
        pieces.append(tuple(x[valid] for x in (anchor, states[:, :-1], states[:, -1], tags, order, labels, both)))
    return tuple(torch.cat(items) for items in zip(*pieces))


@torch.inference_mode()
def score(head, data):
    *inputs, expected, both = data
    prediction = head(*inputs).argmax(-1)
    return dict(accuracy=(prediction == expected).float().mean().item(),
                base_both_facts_correct=both.float().mean().item(), examples=len(expected))


def run(args):
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        base = pretrain(args, seed)
        for delayed in (False, True):
            train = traces(args, base, seed + 100, delayed, args.train_examples, "seen", 2 if delayed else 1)
            tests = {n: traces(args, base, seed + 1000 + n, delayed, args.eval_examples, "held", n)
                     for n in args.stress}
            for mode in args.modes:
                torch.manual_seed(seed)
                head = MemoryHead(args.width, mode, delayed).to(args.device)
                opt = torch.optim.AdamW(head.parameters(), lr=args.lr)
                rng = torch.Generator(device=args.device).manual_seed(seed + 300)
                for _ in range(args.steps):
                    ids = torch.randint(len(train[-2]), (args.batch,), generator=rng, device=args.device)
                    *inputs, labels, _ = (item[ids] for item in train)
                    loss = F.cross_entropy(head(*inputs), labels)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                result = {str(n): score(head, arrays) for n, arrays in tests.items()}
                rows.append(dict(seed=seed, delayed=delayed, mode=mode, scores=result,
                                 parameters=sum(p.numel() for p in head.parameters())))
                temp = output.with_suffix(".tmp")
                temp.write_text(json.dumps({"config": vars(args), "rows": rows}, indent=2) + "\n")
                temp.replace(output)
                print(seed, "delayed" if delayed else "ordered", mode,
                      {n: round(r["accuracy"], 4) for n, r in result.items()},
                      "base", round(next(iter(result.values()))["base_both_facts_correct"], 4), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    cli.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    cli.add_argument("--width", type=int, default=48)
    cli.add_argument("--colors", type=int, default=4)
    cli.add_argument("--shapes", type=int, default=4)
    cli.add_argument("--batch", type=int, default=128)
    cli.add_argument("--fact-steps", type=int, default=400)
    cli.add_argument("--steps", type=int, default=650)
    cli.add_argument("--train-examples", type=int, default=4096)
    cli.add_argument("--eval-examples", type=int, default=768)
    cli.add_argument("--stress", nargs="+", type=int, default=[1, 3, 6])
    cli.add_argument("--lr", type=float, default=.002)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--output", default="composition_experiments/results/history_controls.json")
    args = cli.parse_args()
    args.regime = "prompt"
    args.fact_routing = "anchored"
    if min(args.colors, args.shapes) < 4 or min(args.steps, args.batch, args.width, args.fact_steps,
                                               args.train_examples, args.eval_examples) < 1:
        cli.error("invalid dimensions")
    if min(args.stress) < 0 or max(args.stress) >= 32:
        cli.error("distractors must be between 0 and 31")
    run(args)
