"""Score all final checkpoints with the exact same validation and no best-epoch selection."""
import argparse
import json
from pathlib import Path

import torch
from ultralytics.nn.tasks import load_checkpoint

from .bank_probe import evaluate_metrics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, required=True)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--anchor", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--no-cudnn", action="store_true")
    args = cli.parse_args()
    if args.no_cudnn:
        torch.backends.cudnn.enabled = False
    torch.set_num_threads(2)
    runs = json.loads(args.runs.read_text())
    paths = {"anchor": args.anchor, **{name: v["last_checkpoint"] for name, v in runs.items()}}
    rows = {}
    for name, path in paths.items():
        model, _ = load_checkpoint(path, device=torch.device("cpu"), fuse=False)
        rows[name] = evaluate_metrics(model, args.dataset, 256, args.out.parent / "scores" / name)
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, indent=2) + "\n")
        tmp.replace(args.out)


if __name__ == "__main__":
    main()
