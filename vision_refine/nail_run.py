"""Run the registered Manikur comparisons from random initialization."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from ultralytics.cfg import get_cfg
from ultralytics.data.augment import Albumentations
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.tasks import SegmentationModel

from .cached import SubsetSegmentationValidator
from .nail_data import prepare
from .nail_refinement import attach, variants


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def seed(seed_value):
    torch.manual_seed(seed_value)
    import random
    import numpy as np
    random.seed(seed_value)
    np.random.seed(seed_value)


def select_backend(device):
    if device.type == "cuda":
        try:
            conv = torch.nn.Conv2d(3, 8, 3).to(device)
            conv(torch.ones(2, 3, 32, 32, device=device)).sum().backward()
            torch.cuda.synchronize(device)
        except RuntimeError as e:
            if not any(x in str(e).lower() for x in ("cudnn", "find an engine", "find an algorithm")):
                raise
            torch.backends.cudnn.enabled = False
            print("cuDNN convolution unavailable; using PyTorch CUDA convolution", flush=True)
            conv(torch.ones(2, 3, 32, 32, device=device)).sum().backward()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def summarize_validation(validator, model):
    stats = validator(model=model)
    return {**{key: float(value) for key, value in stats.items()},
            "mask_AP75": float(validator.metrics.seg.map75)}


def validator_for(cls, data, args, output):
    output.mkdir(parents=True, exist_ok=True)
    return cls(save_dir=output, args=dict(
        data=str(data), imgsz=args.imgsz, batch=args.batch, workers=args.workers,
        device=args.device, task="segment", save_json=False, plots=False, verbose=False,
        max_det=100, conf=.01, overlap_mask=False,
    ))


def fingerprint(model):
    digest = hashlib.sha256()
    for name, array in model.state_dict().items():
        digest.update(name.encode())
        digest.update(array.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def train_variant(name, config, args, initial, data, marks, device):
    variant_dir = args.out / name
    variant_dir.mkdir()
    seed(args.seed)
    model = attach(deepcopy(initial), config, args.candidates)
    # Parameter initialization of a variant cannot alter the image sequence or transforms.
    seed(args.seed)
    model = model.to(device)
    info = check_det_dataset(str(data), autodownload=False)
    cfg = get_cfg(overrides=dict(task="segment", imgsz=args.imgsz, rect=False,
                                mosaic=0., mixup=0., copy_paste=0., scale=.15, translate=.05,
                                overlap_mask=False, epochs=max(1, math.ceil(args.steps * args.batch / args.train_count))))
    model.args = cfg
    model.names = {0: "nail"}
    dataset = build_yolo_dataset(cfg, info["train"], args.batch, info, mode="train")
    # Dataset caching and the optional third-party augmenter must not change the random stream.
    for transform in dataset.transforms.transforms:
        if isinstance(transform, Albumentations):
            transform.transform = None
    seed(args.seed)
    loader = build_dataloader(dataset, args.batch, args.workers, drop_last=True,
                              device=device, shuffle=True)
    if len(loader) == 0:
        raise ValueError("train_count must be at least batch")
    cfg.epochs = math.ceil(args.steps / len(loader))
    snapshots = []
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=device.type == "cuda")
    refiner = getattr(model.model[-1], "nail_refinement", None)
    refinement_gradient = 0.
    backbone_before = next(model.model[0].parameters()).detach().clone()
    refinement_before = refiner.blocks[0].out.weight.detach().clone() if refiner is not None else None
    seconds = 0.
    steps = 0
    losses = []
    first_batch_order = None
    image_order = hashlib.sha256()
    augmentation = hashlib.sha256()
    try:
        for _ in range(cfg.epochs):
            model.train()
            synchronize(device)
            start = perf_counter()
            for batch in loader:
                paths = [Path(p).name for p in batch["im_file"]]
                image_order.update(("\n".join(paths) + "\n").encode())
                augmentation.update(batch["img"].numpy().tobytes())
                if first_batch_order is None:
                    first_batch_order = paths
                steps += 1
                for group in optimizer.param_groups:
                    group["lr"] = args.lr * min(steps / 12, 1) * (
                        .1 + .9 * (1 + math.cos(math.pi * steps / args.steps)) / 2)
                batch = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                         for k, v in batch.items()}
                batch["img"] = batch["img"].float().div_(255)
                optimizer.zero_grad(set_to_none=True)
                loss, parts = model(batch)
                objective = loss.sum() / batch["img"].shape[0]
                objective.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
                if not torch.isfinite(grad):
                    raise FloatingPointError(f"{name}: non-finite gradient at step {steps}")
                if refiner is not None:
                    gradient = refiner.blocks[0].out.weight.grad
                    if gradient is not None:
                        refinement_gradient = max(refinement_gradient, float(gradient.detach().norm()))
                optimizer.step()
                losses.append(float(objective.detach()))
                if steps in marks:
                    synchronize(device)
                    seconds += perf_counter() - start
                    metrics = {}
                    if not args.smoke or steps == args.steps:
                        validator = validator_for(SubsetSegmentationValidator, data, args,
                                                  variant_dir / f"validation_{steps}")
                        snapshot = deepcopy_model(model).eval()
                        metrics = summarize_validation(validator, snapshot)
                    record = dict(step=steps, seconds=seconds, loss=sum(losses) / len(losses), **metrics)
                    print(name, record, flush=True)
                    snapshots.append(record)
                    write_json(variant_dir / "curve.json", snapshots)
                    losses.clear()
                    model.train()
                    synchronize(device)
                    start = perf_counter()
                if steps >= args.steps:
                    break
            model.criterion.update()
            if steps >= args.steps:
                break
    finally:
        loader.close()
    if steps != args.steps:
        raise RuntimeError(f"{name}: only {steps} steps ran")
    assert not torch.equal(backbone_before, next(model.model[0].parameters()))
    refinement_update = 0.
    if refiner is not None:
        refinement_update = float((refiner.blocks[0].out.weight.detach() - refinement_before).abs().max())
        if not refinement_gradient or not refinement_update:
            raise RuntimeError(f"{name}: no mask-loss gradient reached the new output projection")
    checkpoint = variant_dir / "last.pt"
    saved = deepcopy_model(model).cpu().eval()
    saved.args = vars(cfg)
    torch.save({"model": saved, "train_args": vars(cfg)}, checkpoint)
    return dict(config=asdict(config) if config else None, steps=steps, parameters=sum(p.numel() for p in model.parameters()),
                curve=snapshots, first_batch=first_batch_order, checkpoint=str(checkpoint),
                image_order_sha256=image_order.hexdigest(), augmentation_sha256=augmentation.hexdigest(),
                max_refiner_grad=refinement_gradient, max_refiner_weight_change=refinement_update)


def deepcopy_model(model):
    # The native loss objects own device tensors. The checkpoint only needs network weights.
    loss = getattr(model, "criterion", None)
    model.criterion = None
    try:
        return deepcopy(model)
    finally:
        model.criterion = loss


def time_matched(runs):
    limit = min(x["curve"][-1]["seconds"] for x in runs.values())
    rows = {}
    for name, value in runs.items():
        available = [x for x in value["curve"] if x["seconds"] <= limit]
        rows[name] = available[-1] if available else None
    return {"limit_seconds": limit, "last_observed_at_or_below_limit": rows}


def summary(args, runs, probes=None, uninformative=False):
    lines = ["# Manikur с нуля", "",
             "Проверка исполнения. Точность после такого числа шагов не оценивается." if args.smoke else
             "База ниже порога AP50. Сравнение архитектур неинформативно."
             if uninformative else "Короткое сравнение на одном сиде.",
             "",
             "| Вариант | Шаги | AP масок | AP75 масок | F1 границ | Обучение, с | P50, мс |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, value in runs.items():
        row = value["curve"][-1]
        detail = (probes or {}).get(name, {})
        normal = detail.get("interventions", {}).get("none", {})
        scored = normal.get("metrics", row)
        edge = normal.get("boundary_f1")
        elapsed = detail.get("latency", {}).get("normal", {}).get("p50_ms")
        fields = [name, str(row["step"]), percent(scored.get("metrics/mAP50-95(M)")),
                  percent(scored.get("mask_AP75")), percent(edge), f"{row['seconds']:.2f}",
                  f"{elapsed:.2f}" if elapsed is not None else "—"]
        lines.append("| " + " | ".join(fields) + " |")
    lines += ["", "Кривые, подмены и сравнение времени в runs.json, probes.json и time_matched.json.", ""]
    (args.out / "SUMMARY.md").write_text("\n".join(lines))


def percent(value):
    return f"{100 * value:.2f}" if value is not None else "—"


def main():
    menu = variants()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("/home/maxwelhelp/manikur/data/final_dataset_clean"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=600)
    cli.add_argument("--train-count", type=int, default=640)
    cli.add_argument("--val-count", type=int, default=0)
    cli.add_argument("--batch", type=int, default=8)
    cli.add_argument("--imgsz", type=int, default=320)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--device", default="0")
    cli.add_argument("--candidates", type=int, default=96)
    cli.add_argument("--lr", type=float, default=.0015)
    cli.add_argument("--variants", nargs="+", choices=menu, default=list(menu))
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--ignore-gate", action="store_true")
    cli.add_argument("--skip-probes", action="store_true")
    args = cli.parse_args()
    args.out = args.out.resolve()
    args.source = args.source.resolve()
    if min(args.steps, args.batch) <= 0 or args.train_count < args.batch:
        cli.error("expected positive settings and enough train images for one batch")
    if args.imgsz < 128 or args.imgsz % 32 or args.candidates < 2 or args.val_count < 0:
        cli.error("imgsz must be a multiple of 32 and at least 128; candidates must be at least 2")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    device = torch.device("cpu" if args.device == "cpu" else f"cuda:{args.device}")
    select_backend(device)
    data = prepare(args.source, args.out / "data", args.train_count, args.val_count, args.seed)
    args.train_count = len(json.loads((data.parent / "split.json").read_text())["train"])
    seed(args.seed)
    initial = SegmentationModel("yolo26n-seg.yaml", nc=1, verbose=False)
    marks = {n for n in [100, 300, args.steps] if n <= args.steps}
    rows = {}
    write_json(args.out / "experiment.json",
               {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "initial_sha256": fingerprint(initial), "pretrained": False,
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "cudnn": torch.backends.cudnn.enabled})
    weak_baseline = False
    for name in args.variants:
        rows[name] = train_variant(name, menu[name], args, initial, data, marks, device)
        write_json(args.out / "runs.json", rows)
        if not args.smoke and name == "base":
            weak_baseline = rows[name]["curve"][-1]["metrics/mAP50(M)"] < .05
            if weak_baseline and not args.ignore_gate:
                summary(args, rows, uninformative=True)
                print("STOP: base has mask AP50 below 0.05. Treat as uninformative; inspect its curve.", flush=True)
                return
        if len({(v["image_order_sha256"], v["augmentation_sha256"])
                for v in rows.values()}) != 1:
            raise RuntimeError("variants saw a different image sequence or augmented tensors")
        summary(args, rows, uninformative=weak_baseline)
    write_json(args.out / "time_matched.json", time_matched(rows))
    if not args.skip_probes:
        from .nail_probe import evaluate_suite
        probes = evaluate_suite(rows, data, args, device)
        summary(args, rows, probes, uninformative=weak_baseline)


if __name__ == "__main__":
    main()
