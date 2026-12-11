"""Continue composition training from one warm checkpoint with lane updates removed."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from glm_loop_run import calibrate, train
from glm_loop_task import LookupTask
from integrated_ablate import remove
from integrated_flow import FlowLookup, PALETTES, VARIANTS, upgrade


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training = SimpleNamespace(batch=32, lr=0.0018)
    task = LookupTask(0, device)
    validation = {name: task.heldout(640, size) for name, size in (("short", 8), ("longer", 12))}
    first = task.sample(260 * training.batch, 8, .45)
    second = LookupTask(51, device).sample(480 * training.batch, 8, .78)
    torch.manual_seed(0)
    palette, shape = VARIANTS["4-mixed"]
    base = FlowLookup(PALETTES[palette]).to(device)
    first_curve = train(base, task, [], first, validation, training, 260, "warm", first=True)
    calibrate(base, LookupTask(183, device), False)
    rows = {}
    for name, kinds in (("without-delta", ("delta",)), ("without-all", tuple(base.block.operators))):
        model = upgrade(base, shape)
        with remove(model, kinds):
            rows[name] = train(model, task, [], second, validation, training, 480, name, cap=238)
    args.out.write_text(json.dumps({"seed": 0, "first": first_curve, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
