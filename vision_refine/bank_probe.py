"""Measure paired interventions on the same trained spatial DeltaLoop checkpoint."""
import argparse
import json
from pathlib import Path

import cv2
import torch
from ultralytics.data.augment import LetterBox
import yaml
from ultralytics.nn.tasks import load_checkpoint

from .cached import SubsetSegmentationValidator


def sample_images(dataset, imgsz, device):
    cfg = yaml.safe_load(dataset.read_text())
    root = Path(cfg["path"])
    names = (root / cfg["val"]).read_text().splitlines()[:8]
    resize = LetterBox((imgsz, imgsz))
    images = []
    for name in names:
        image = cv2.imread(str(root / name))
        rgb = resize(image=image)[:, :, ::-1].copy()
        images.append(torch.from_numpy(rgb).permute(2, 0, 1))
    return torch.stack(images).to(device).float() / 255


def activation(model, refiner, images):
    outputs = []
    hook = refiner.register_forward_hook(lambda _, __, output: outputs.append(output.detach()))
    try:
        with torch.inference_mode():
            model(images)
    finally:
        hook.remove()
    return outputs[0]


def evaluate_metrics(model, dataset, imgsz, target):
    target.mkdir(parents=True, exist_ok=True)
    validator = SubsetSegmentationValidator(
        save_dir=target,
        args=dict(data=str(dataset.resolve()), imgsz=imgsz, batch=16, device="0",
                  workers=2, task="segment", plots=False, verbose=False),
    )
    metrics = validator(model=model)
    return {**{k: float(v) for k, v in metrics.items()},
            "box_AP75": float(validator.metrics.box.map75),
            "mask_AP75": float(validator.metrics.seg.map75)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--imgsz", type=int, default=256)
    cli.add_argument("--no-cudnn", action="store_true")
    args = cli.parse_args()
    if args.no_cudnn:
        torch.backends.cudnn.enabled = False
    torch.set_num_threads(2)
    device = torch.device("cuda")
    model, _ = load_checkpoint(args.checkpoint, device=device, fuse=True)
    refiner = getattr(model.model[-1], "p4_refiner", None)
    bank = getattr(refiner, "bank", None)
    if bank is None or not bank.write_back or refiner.steps != 2:
        raise ValueError("expected a trained two-pass write-back checkpoint")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = {}
    images = sample_images(args.dataset, args.imgsz, device)
    reference = activation(model, refiner, images)
    for name, steps, disable_write, uniform_read, constant_gates in (
        ("trained", 2, False, False, False),
        ("no-write", 2, True, False, False),
        ("uniform-read", 2, False, True, False),
        ("constant-gates", 2, False, False, True),
        ("one-step", 1, False, False, False),
        ("bypass", 0, False, False, False),
    ):
        refiner.steps = steps
        bank.disable_write = disable_write
        bank.uniform_read = uniform_read
        bank.constant_gates = constant_gates
        difference = (activation(model, refiner, images) - reference).abs()
        scores = evaluate_metrics(model, args.dataset, args.imgsz, args.out.parent / name)
        rows[name] = {**scores, "sample_P4_mean_abs_change": float(difference.mean()),
                      "sample_P4_max_abs_change": float(difference.max())}
        temp = args.out.with_suffix(".tmp")
        temp.write_text(json.dumps(rows, indent=2) + "\n")
        temp.replace(args.out)


if __name__ == "__main__":
    main()
