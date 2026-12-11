"""A composed two-hop inference result feeds a four-slot writer."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch

from depth_task import complete, freeze_facts
from glm_loop_model import LoopLookup, Shape
from glm_loop_task import LookupTask, changed_bridge
from slot_index import train_writers
from slot_task import PACKED_KEYS, SlotTask


def bank_inputs(program, initial, updated, other):
    """Provide one computed branch and its revision, plus a separate protected branch."""
    rows = torch.arange(len(program.tags), device=program.tags.device)
    tag = program.tags[rows, program.patch_pos]
    sibling = tag ^ 1
    starters = program.tags[:, :PACKED_KEYS]
    first = (starters == tag[:, None]).long().argmax(1)
    second = (starters == sibling[:, None]).long().argmax(1)
    base = program.values.clone()
    base[rows, first] = initial
    base[rows, second] = other
    base[rows, program.patch_pos] = initial
    latest = base.clone()
    latest[rows, program.patch_pos] = updated
    return base, latest


@torch.inference_mode()
def handoff(model, writers, program, world, a, modified, updated, b):
    model.eval()
    inverse = world.argsort(-1)

    def solve(x):
        return torch.cat([model(batch).argmax(-1) for batch in x.split(128)])

    first, new, other = solve(a.records), solve(modified), solve(b.records)
    inputs_before, inputs_after = bank_inputs(program, first, new, other)
    before_target = world[program.final_op, torch.where(program.edited, a.target, b.target)]
    after_target = world[program.final_op, torch.where(program.edited, updated, b.target)]
    result = {"first": float((first == a.target).float().mean()),
              "edited": float((new == updated).float().mean()),
              "other": float((other == b.target).float().mean()), "outputs": {}}
    for kind, writer in writers.items():
        before = complete(writer(program.tags, inputs_before, program.query_tag), program.final_op, inverse)
        after = complete(writer(program.tags, inputs_after, program.query_tag), program.final_op, inverse)
        paired = (before.argmax(-1) == before_target) & (after.argmax(-1) == after_target)
        result["outputs"][kind] = {
            "paired": float(paired.float().mean()),
            "changed_branch": float(paired[program.edited].float().mean()),
            "protected_branch": float(paired[~program.edited].float().mean()),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--eval-n", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    world, _ = freeze_facts(args.seed)
    writers = train_writers(world, args.seed, device)
    control = deepcopy(writers["replace-field"])
    control.mode = "replace-whole"
    writers["replace-whole"] = control
    program = SlotTask(world, args.seed, device=device, packed=True).heldout(args.eval_n, 12)
    task = LookupTask(660, device)
    a = task.sample(args.eval_n, 12, 1)
    modified, updated = changed_bridge(a.records, a.bridge)
    b = task.sample(args.eval_n, 12, 1)
    world = world.to(device)
    results = {}
    for path in args.checkpoint:
        payload = torch.load(path, weights_only=True, map_location=device)
        model = LoopLookup(Shape(**payload["shape"])).to(device)
        model.load_state_dict(payload["weights"])
        results[path.stem] = handoff(model, writers, program, world, a, modified, updated, b)
        print(path.stem, results[path.stem], flush=True)
    args.out.write_text(json.dumps({"seed": args.seed, "count": args.eval_n, "rows": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
