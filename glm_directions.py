"""Packed memory with overlapping fixed or learned write directions."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from depth_task import ENTITIES, complete, freeze_facts
from packed_slot_memory import PackedSlotMemory
from slot_run import evaluate
from slot_task import PACKED_KEYS, SLOTS, SlotTask


CHOICES = ("replace-field", "correct-field", "mixed-fixed-replace", "mixed-fixed-correct",
           "mixed-learned-replace", "mixed-learned-correct", "mixed-learned-add", "mixed-dual")


class DirectionMemory(nn.Module):
    def __init__(self, mode, width=32, overlap=0.65):
        super().__init__()
        half = width // 2
        first, second = torch.eye(width).unflatten(0, (2, half)).unbind(0)
        mixed = torch.stack((first, overlap * first + (1 - overlap**2)**0.5 * second))
        self.mode = mode
        self.width = width
        self.address = None
        if "learned" in mode:
            self.basis = nn.Parameter(mixed)
        else:
            self.register_buffer("basis", mixed)
        self.value = nn.Embedding(ENTITIES, half)
        self.decoder = nn.Sequential(nn.LayerNorm(half), nn.Linear(half, ENTITIES))
        if mode.endswith(("correct", "add")):
            self.gate = nn.Linear(half, half)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def bases(self):
        write = F.normalize(self.basis, dim=-1)
        if self.mode == "mixed-dual":
            inv = torch.linalg.inv(write.flatten(0, 1)).transpose(0, 1)
            return write, inv.unflatten(0, write.shape[:2])
        return write, write

    def initialize(self, fields, physical, values, write):
        encoded = torch.einsum("buh,buhd->bud", values, write[fields])
        occupied = F.one_hot(physical, SLOTS).to(values.dtype)
        return torch.einsum("bus,bud->bsd", occupied, encoded)

    def forward(self, tags, values, query_tag, force_read=False, force_write=False, streaming=False):
        write, read = self.bases()
        fields = tags % 2
        physical = tags // 2
        values = self.value(values)
        batch = torch.arange(len(tags), device=tags.device)
        state = self.initialize(fields[:, :PACKED_KEYS], physical[:, :PACKED_KEYS],
                                values[:, :PACKED_KEYS], write)
        updates = values[:, PACKED_KEYS:]
        gain = self.gate(updates).sigmoid() if hasattr(self, "gate") else torch.ones_like(updates)
        for j in range(updates.shape[1]):
            p = physical[:, PACKED_KEYS + j]
            f = fields[:, PACKED_KEYS + j]
            content = state[batch, p]
            target = updates[:, j]
            if not self.mode.endswith("-add"):
                target = target - torch.einsum("bd,bhd->bh", content, read[f])
            change = torch.einsum("bh,bhd->bd", gain[:, j] * target, write[f])
            state = state + F.one_hot(p, SLOTS).unsqueeze(-1) * change.unsqueeze(1)
        x = state[batch, query_tag // 2]
        return self.decoder(torch.einsum("bd,bhd->bh", x, read[query_tag % 2]))

    @torch.inference_mode()
    def overlap(self):
        a, b = self.bases()[0]
        return float(torch.linalg.matrix_norm(a @ b.T) / math.sqrt(a.size(0)))


def run(variant, task, world, train_sets, test, args):
    torch.manual_seed(args.seed)
    model = (PackedSlotMemory(variant, 32) if variant in ("replace-field", "correct-field")
             else DirectionMemory(variant)).to(task.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, fused=task.device.type == "cuda")
    start = perf_counter()
    curve = []
    inverse = world.argsort(-1)
    for step in range(1, args.steps + 1):
        model.train()
        group, length = divmod(step - 1, len(train_sets))
        item = train_sets[length]
        row = slice(group * args.batch, (group + 1) * args.batch)
        prediction = complete(model(item.tags[row], item.values[row], item.query_tag[row]),
                              item.final_op[row], inverse)
        loss = F.cross_entropy(prediction, item.target[row])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % 60 == 0 or step == args.steps:
            results = {str(name): evaluate(model, data, inverse, world, diagnostics=step == args.steps)
                       for name, data in test.items()}
            overlap = model.overlap() if isinstance(model, DirectionMemory) else 0.
            curve.append(dict(step=step, overlap=overlap, **results))
            print(variant, step, " ".join(f"{n}={r['all']:.3f}" for n,r in results.items()),
                  f"overlap={overlap:.3f}", flush=True)
    return dict(variant=variant, params=sum(p.numel() for p in model.parameters()),
                seconds=perf_counter() - start, curve=curve)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", nargs="+", choices=CHOICES, default=CHOICES)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    world, _ = freeze_facts(args.seed)
    task = SlotTask(world, args.seed, device=torch.device(args.device), packed=True, interleave=True)
    train = [task.sample(math.ceil(args.steps / 3) * args.batch, writes) for writes in [2, 3, 4]]
    test = {n: task.heldout(1024, n) for n in (3, 12, 64)}
    world = world.to(task.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = {"config": {**vars(args), "out": str(args.out)}, "rows": []}
    for variant in args.mode:
        results["rows"].append(run(variant, task, world, train, test, args))
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(results, indent=2) + "\n")
        tmp.replace(args.out)


if __name__ == "__main__":
    main()
