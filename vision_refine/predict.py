"""Run a trained Detect or Segment26 checkpoint with zero, one or two refinements."""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--refine-steps", type=int, choices=(0, 1, 2))
    cli.add_argument("--imgsz", type=int, default=640)
    cli.add_argument("--device", default="0")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--no-cudnn", action="store_true")
    args = cli.parse_args()
    if not args.checkpoint.is_file() or not args.source.exists():
        cli.error("checkpoint and source must be local paths")
    torch.backends.cudnn.enabled = not args.no_cudnn
    model = YOLO(str(args.checkpoint))
    if args.refine_steps is not None:
        refiner = getattr(model.model.model[-1], "p4_refiner", None)
        if refiner is not None:
            refiner.steps = args.refine_steps
        elif args.refine_steps:
            cli.error("use a checkpoint trained with an attached refiner")
    out = args.out.resolve()
    model.predict(source=str(args.source), device=args.device, imgsz=args.imgsz,
                  project=str(out.parent), name=out.name, exist_ok=True, save=True)


if __name__ == "__main__":
    main()
