"""Paired Manikur detection runs from random YOLO26n weights with Delta attachments."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
from time import perf_counter

import torch
from ultralytics.cfg import get_cfg
from ultralytics.data.augment import Albumentations
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.nn.tasks import DetectionModel
import yaml


VARIANTS = (
    "base",
    "single",
    "fixed2",
    "stale2",
    "hybrid2",
    "read2",
    "scatter2",
    "untied2",
    "moe2",
    "p4scatter2",
)

INTERVENTIONS = {
    "base": (),
    "single": (),
    "fixed2": ("one-pass",),
    "stale2": ("fixed-address",),
    "hybrid2": ("fixed-address", "no-state", "one-pass"),
    "read2": ("no-state",),
    "scatter2": ("no-write", "fixed-address", "one-pass", "bypass"),
    "untied2": ("fixed-address",),
    "moe2": ("shuffle", *(f"off{i}" for i in range(8))),
    "p4scatter2": ("no-write",),
}

PROBE_NAMES = ("gate", "last_gate", "gate_values", "load", "last_load", "expert_load", "last_expert_ids")


class SubsetDetectionValidator(DetectionValidator):
    """Use the stock detector metric computation without a COCO-only evaluation path."""

    def init_metrics(self, model):
        val = self.args.val
        self.args.val = False
        try:
            return super().init_metrics(model)
        finally:
            self.args.val = val


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def seed(seed_value: int) -> None:
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    try:
        import numpy as np

        np.random.seed(seed_value)
    except ImportError:
        pass


def select_backend(device: torch.device) -> None:
    """Keep FP32 on P40 and fall back from cuDNN only when its convolution engine fails."""
    if device.type != "cuda":
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        conv = torch.nn.Conv2d(3, 8, 3).to(device)
        conv(torch.ones(2, 3, 32, 32, device=device)).sum().backward()
        torch.cuda.synchronize(device)
    except RuntimeError as error:
        text = str(error).lower()
        if not any(part in text for part in ("cudnn", "find an engine", "find an algorithm")):
            raise
        torch.backends.cudnn.enabled = False
        print("cuDNN convolution unavailable; using PyTorch CUDA convolution", flush=True)
        conv(torch.ones(2, 3, 32, 32, device=device)).sum().backward()
        torch.cuda.synchronize(device)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def parse_device(value: str) -> torch.device:
    if value == "cpu":
        return torch.device("cpu")
    if value == "cuda":
        return torch.device("cuda:0")
    if value.startswith("cuda:"):
        try:
            int(value.split(":", 1)[1])
        except ValueError as error:
            raise argparse.ArgumentTypeError("device must be cpu, cuda, cuda:N, or N") from error
        return torch.device(value)
    if value.isdigit():
        return torch.device(f"cuda:{value}")
    raise argparse.ArgumentTypeError("device must be cpu, cuda, cuda:N, or N")


def fingerprint(model: torch.nn.Module, names: set[str] | None = None) -> str:
    digest = hashlib.sha256()
    for name, array in model.state_dict().items():
        if names is not None and name not in names:
            continue
        digest.update(name.encode())
        digest.update(array.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def parameter_names(model: torch.nn.Module) -> set[str]:
    return {name for name, _ in model.named_parameters()}


def resolve_attach():
    from .detect_delta import attach

    return attach


def adapter_parameter_names(model: torch.nn.Module, common_names: set[str]) -> list[str]:
    return sorted(name for name in parameter_names(model) if name not in common_names)


def intervention_modules(model: torch.nn.Module) -> list[torch.nn.Module]:
    return [
        module
        for module in model.modules()
        if hasattr(module, "intervention") or hasattr(module, "set_intervention")
    ]


def set_intervention(model: torch.nn.Module, mode: str) -> bool:
    modules = intervention_modules(model)
    for module in modules:
        setter = getattr(module, "set_intervention", None)
        if callable(setter):
            setter(mode)
        elif hasattr(module, "intervention"):
            module.intervention = mode
        for name, value in (("disable_write", mode == "no-write"), ("no_write", mode == "no-write"),
                            ("disable_state", mode == "no-state"), ("no_state", mode == "no-state")):
            if hasattr(module, name) and isinstance(getattr(module, name), bool):
                setattr(module, name, value)
    return bool(modules)


def compact_state(value, depth: int = 0):
    """Keep probe diagnostics JSON-sized without depending on a sister trace schema."""
    if depth > 2:
        return None
    if isinstance(value, torch.Tensor):
        tensor = value.detach().float().cpu()
        flat = tensor.reshape(-1)
        if flat.numel() == 0:
            return {"shape": list(tensor.shape), "empty": True}
        return {
            "shape": list(tensor.shape),
            "mean": float(flat.mean()),
            "min": float(flat.min()),
            "max": float(flat.max()),
        }
    if isinstance(value, dict):
        return {str(key): compact_state(item, depth + 1) for key, item in list(value.items())[:12]}
    if isinstance(value, (list, tuple)):
        return [compact_state(item, depth + 1) for item in value[:12]]
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)[:160]


def probe_state(model: torch.nn.Module) -> dict:
    result = {}
    for index, module in enumerate(intervention_modules(model)):
        row = {}
        for name in PROBE_NAMES:
            if hasattr(module, name):
                row[name] = compact_state(getattr(module, name))
        ids = getattr(module, "last_expert_ids", None)
        if ids is not None:
            row["last_batch_expert_load"] = torch.bincount(ids.flatten(), minlength=8).tolist()
        if row:
            result[f"{module.__class__.__name__}[{index}]"] = row
    return result


def interventions_for(name: str) -> tuple[str, ...]:
    return INTERVENTIONS[name]


def _split_layout(root: Path, split: str) -> tuple[Path, Path]:
    names = (split,) if split != "valid" else ("valid", "val")
    candidates = []
    for name in names:
        candidates += [(root / "images" / name, root / "labels" / name),
                       (root / name / "images", root / name / "labels")]
    for images, labels in candidates:
        if images.is_dir():
            return images, labels
    raise FileNotFoundError(f"missing image directory for {split} under {root}")


def _image_paths(root: Path, split: str) -> list[Path]:
    directory, _ = _split_layout(root, split)
    return sorted(path.resolve() for path in directory.iterdir()
                  if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"})


def audit_label(path: Path) -> tuple[int, int, int]:
    """Validate normalized class-0 polygons or boxes and return objects, polygons, boxes."""
    if not path.is_file():
        raise FileNotFoundError(f"missing label {path}")
    objects = polygons = boxes = 0
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        values = [float(value) for value in parts]
        if values[0] != 0:
            raise ValueError(f"{path}:{number}: expected class 0")
        coordinates = values[1:]
        if (len(parts) - 1) % 2 or len(coordinates) < 4 or any(not 0 <= value <= 1 for value in coordinates):
            raise ValueError(f"{path}:{number}: expected normalized class-0 points")
        objects += 1
        if len(parts) == 5:
            boxes += 1
        elif len(parts) >= 7:
            polygons += 1
        else:
            raise ValueError(f"{path}:{number}: box or polygon needs at least two points")
    return objects, polygons, boxes


def _selection_rng(seed_value: int, split: str) -> random.Random:
    digest = hashlib.sha256(f"{seed_value}:{split}".encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def _select(paths: list[Path], count: int, seed_value: int, split: str) -> list[Path]:
    if count == 0:
        return paths
    if count < 0 or count > len(paths):
        raise ValueError(f"requested {count} {split} images from {len(paths)}")
    order = list(paths)
    _selection_rng(seed_value, split).shuffle(order)
    return sorted(order[:count])


def prepare_selected(data_root: Path, out: Path, train_count: int, val_count: int, seed_value: int) -> dict:
    """Create a read-only YOLO view with deterministic path lists and copied polygon labels."""
    data_root = data_root.resolve()
    train = _select(_image_paths(data_root, "train"), train_count, seed_value, "train")
    val = _select(_image_paths(data_root, "valid"), val_count, seed_value, "val")
    view = out / "data"
    manifest = {"source": str(data_root), "seed": seed_value, "train": [], "valid": []}
    for split, selected in (("train", train), ("valid", val)):
        _, source_labels = _split_layout(data_root, split)
        image_dir = view / "images" / split
        label_dir = view / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        list_path = view / f"selected_{split}.txt"
        list_path.parent.mkdir(parents=True, exist_ok=True)
        image_lines = []
        for image in selected:
            label = source_labels / f"{image.stem}.txt"
            objects, polygons, boxes = audit_label(label)
            destination_image = image_dir / image.name
            destination_label = label_dir / label.name
            if destination_image.exists():
                destination_image.unlink()
            destination_image.symlink_to(image)
            shutil.copyfile(label, destination_label)
            image_lines.append(str(destination_image))
            manifest[split].append({
                "source_image": str(image),
                "source_label": str(label),
                "objects": objects,
                "polygons": polygons,
                "boxes": boxes,
            })
        list_path.write_text("\n".join(image_lines) + "\n")
    yaml_path = view / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump({
        "path": str(view),
        "train": "selected_train.txt",
        "val": "selected_valid.txt",
        "names": ["nail"],
        "task": "detect",
    }))
    (view / "split.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"yaml": yaml_path, "view": view, "manifest": manifest, "train": train, "valid": val}


def _data_info(data_yaml: Path) -> dict:
    return check_det_dataset(str(data_yaml), autodownload=False)


def _build_loader(data_yaml: Path, model: DetectionModel, args, device: torch.device):
    info = _data_info(data_yaml)
    cfg = get_cfg(overrides=dict(
        task="detect", imgsz=args.imgsz, rect=False,
        mosaic=0., mixup=0., copy_paste=0., scale=.15, translate=.05,
        epochs=max(1, math.ceil(args.steps * args.batch / args.train_count)),
    ))
    model.args = cfg
    model.names = {0: "nail"}
    dataset = build_yolo_dataset(cfg, info["train"], args.batch, info, mode="train")
    for transform in dataset.transforms.transforms:
        if isinstance(transform, Albumentations):
            transform.transform = None
    seed(args.seed)
    loader = build_dataloader(dataset, args.batch, args.workers, drop_last=True,
                              device=device, shuffle=True)
    if len(loader) == 0:
        raise ValueError("train_count must be at least batch")
    cfg.epochs = math.ceil(args.steps / len(loader))
    return info, cfg, dataset, loader


def validator_for(data_yaml: Path, args, output: Path) -> SubsetDetectionValidator:
    output.mkdir(parents=True, exist_ok=True)
    return SubsetDetectionValidator(save_dir=output, args=dict(
        data=str(data_yaml), imgsz=args.imgsz, batch=args.batch, workers=args.workers,
        device=str(args.device), task="detect", save_json=False, plots=False, verbose=False,
        max_det=100, conf=.01, rect=False, augment=False, end2end=True,
    ))


def validation_metrics(validator: SubsetDetectionValidator, model: torch.nn.Module) -> dict:
    stats = validator(model=model)
    metrics = {key: float(value) for key, value in stats.items()}
    metrics["metrics/mAP75(B)"] = float(validator.metrics.box.map75)
    return metrics


def deepcopy_model(model: torch.nn.Module) -> torch.nn.Module:
    criterion = getattr(model, "criterion", None)
    model.criterion = None
    try:
        return deepcopy(model)
    finally:
        model.criterion = criterion


def _gradient_norm(model: torch.nn.Module, names: list[str]) -> float:
    values = []
    for name, parameter in model.named_parameters():
        if name in names and parameter.grad is not None:
            values.append(float(parameter.grad.detach().norm()))
    return max(values, default=0.)


def _update_max(model: torch.nn.Module, before: dict[str, torch.Tensor]) -> dict[str, float]:
    result = {}
    for name, old in before.items():
        current = dict(model.named_parameters())[name]
        result[name] = float((current.detach() - old).abs().max())
    return result


def train_arm(name: str, initial: DetectionModel, common_names: set[str], common_sha: str,
              data_yaml: Path, args, marks: list[int], device: torch.device) -> dict:
    variant_dir = args.out / name
    variant_dir.mkdir()
    seed(args.seed)
    model = deepcopy(initial)
    if name != "base":
        model = resolve_attach()(model, name)
    model = model.float()
    missing = common_names - set(model.state_dict())
    if missing:
        raise RuntimeError(f"{name}: attachment removed common weights: {sorted(missing)[:3]}")
    common_sha_after = fingerprint(model, common_names)
    if common_sha_after != common_sha:
        raise RuntimeError(f"{name}: attachment changed the common initialization")
    adapter_names = adapter_parameter_names(model, common_names)
    if name != "base" and not adapter_names:
        raise RuntimeError(f"{name}: attachment exposed no trainable parameters")
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError(f"{name}: expected no frozen parameters")
    model = model.to(device)
    info, cfg, dataset, loader = _build_loader(data_yaml, model, args, device)
    model.criterion = criterion = model.init_criterion()
    if type(criterion).__name__ != "E2ELoss":
        raise RuntimeError(f"{name}: expected stock E2ELoss, got {type(criterion).__name__}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=device.type == "cuda")
    before = {parameter_name: parameter.detach().clone()
              for parameter_name, parameter in model.named_parameters()
              if parameter_name in adapter_names}
    backbone = next(model.model[0].parameters())
    backbone_before = backbone.detach().clone()
    snapshots = []
    losses = []
    first_batch = None
    image_order = hashlib.sha256()
    augmentation = hashlib.sha256()
    max_adapter_grad = 0.
    steps = 0
    train_seconds = 0.
    validation_seconds = 0.
    checkpoints = {}
    start = perf_counter()
    try:
        for _ in range(cfg.epochs):
            model.train()
            batches = iter(loader)
            for _ in range(len(loader)):
                if args.workers == 0:
                    # Validation and module setup may consume the main process RNG.
                    seed(args.seed + steps + 1)
                batch = next(batches)
                paths = [Path(path).name for path in batch["im_file"]]
                image_order.update(("\n".join(paths) + "\n").encode())
                augmentation.update(batch["img"].contiguous().numpy().tobytes())
                if first_batch is None:
                    first_batch = paths
                steps += 1
                for group in optimizer.param_groups:
                    group["lr"] = args.lr * min(steps / 12, 1) * (
                        .1 + .9 * (1 + math.cos(math.pi * steps / args.steps)) / 2)
                batch = {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
                         for key, value in batch.items()}
                batch["img"] = batch["img"].float().div_(255)
                optimizer.zero_grad(set_to_none=True)
                loss, _ = model(batch)
                objective = loss.sum() / batch["img"].shape[0]
                objective.backward()
                max_adapter_grad = max(max_adapter_grad, _gradient_norm(model, adapter_names))
                gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
                if not torch.isfinite(gradient):
                    raise FloatingPointError(f"{name}: non-finite gradient at step {steps}")
                optimizer.step()
                losses.append(float(objective.detach()))
                if steps in marks:
                    synchronize(device)
                    train_seconds += perf_counter() - start
                    validation_start = perf_counter()
                    snapshot = deepcopy_model(model).eval()
                    validator = validator_for(data_yaml, args, variant_dir / f"validation_{steps}")
                    metrics = validation_metrics(validator, snapshot)
                    validation_seconds += perf_counter() - validation_start
                    record = dict(step=steps, seconds=train_seconds, validation_seconds=validation_seconds,
                                  loss=sum(losses) / len(losses), **metrics)
                    snapshots.append(record)
                    saved = snapshot.cpu().eval()
                    saved.args = vars(cfg)
                    checkpoint = variant_dir / ("last.pt" if steps == args.steps else "middle.pt")
                    torch.save({"model": saved, "train_args": vars(cfg)}, checkpoint)
                    checkpoints[steps] = str(checkpoint)
                    write_json(variant_dir / "curve.json", snapshots)
                    del snapshot, saved
                    losses.clear()
                    model.train()
                    synchronize(device)
                    start = perf_counter()
                if steps >= args.steps:
                    break
            criterion.update()
            if steps >= args.steps:
                break
    finally:
        loader.close()
    if steps != args.steps:
        raise RuntimeError(f"{name}: only {steps} steps ran")
    backbone_change = float((next(model.model[0].parameters()).detach() - backbone_before).abs().max())
    if not backbone_change:
        raise RuntimeError(f"{name}: backbone did not update")
    adapter_change = _update_max(model, before)
    max_adapter_change = max(adapter_change.values(), default=0.)
    if name != "base" and (not max_adapter_change or not max_adapter_grad):
        raise RuntimeError(f"{name}: adapter received no nonzero gradient/update")
    adapter_parameters = sum(parameter.numel() for parameter_name, parameter in model.named_parameters()
                             if parameter_name in adapter_names)
    return {
        "config": None if name == "base" else name,
        "steps": steps,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "adapter_macs": getattr(getattr(model.model[-1], "detect_delta", None), "mac_report", {}),
        "adapter_parameters": adapter_parameters,
        "criterion": type(criterion).__name__,
        "end2end": bool(model.end2end),
        "common_sha256": common_sha_after,
        "image_order_sha256": image_order.hexdigest(),
        "augmentation_sha256": augmentation.hexdigest(),
        "first_batch": first_batch,
        "curve": snapshots,
        "checkpoints": checkpoints,
        "train_seconds": train_seconds,
        "validation_seconds": validation_seconds,
        "max_adapter_grad": max_adapter_grad,
        "max_adapter_update": max_adapter_change,
        "max_backbone_update": backbone_change,
        "train_images": len(dataset),
        "batches_per_epoch": len(loader),
        "cfg_epochs": cfg.epochs,
        "data": str(data_yaml),
    }


def load_own_checkpoint(path: Path, device: torch.device) -> torch.nn.Module:
    payload = torch.load(path, map_location=device, weights_only=False)
    return payload["model"].float().to(device).eval()


def _best_variant(runs: dict) -> str | None:
    candidates = [name for name in runs if name != "base"]
    if not candidates:
        return None
    return max(candidates, key=lambda name: runs[name]["curve"][-1].get("metrics/mAP50-95(B)", 0.))


def evaluate_interventions(runs: dict, args, data_yaml: Path, device: torch.device, variant=None) -> dict:
    best = variant or _best_variant(runs)
    if best is None:
        return {}
    modes = interventions_for(best)
    checkpoint = runs[best]["checkpoints"].get(runs[best]["steps"])
    result = {"variant": best, "checkpoint": checkpoint, "modes": list(modes), "rows": {}}
    if not modes:
        result["status"] = "no applicable causal mode"
        return result
    model = load_own_checkpoint(Path(checkpoint), device)
    if not set_intervention(model, "none"):
        result["status"] = "no head intervention attribute or set_intervention API"
        return result
    for mode in ("none", *modes):
        set_intervention(model, mode)
        validator = validator_for(data_yaml, args, args.out / "probes" / best / mode.replace("/", "_"))
        start = perf_counter()
        metrics = validation_metrics(validator, model)
        latency = perf_counter() - start
        result["rows"][mode] = {
            "metrics": metrics,
            "validation_seconds": latency,
            "gate_load": probe_state(model),
        }
        baseline = result["rows"].get("none", {}).get("metrics", {})
        if mode != "none" and baseline:
            result["rows"][mode]["delta_mAP50-95"] = (
                metrics.get("metrics/mAP50-95(B)", 0.) - baseline.get("metrics/mAP50-95(B)", 0.))
    set_intervention(model, "none")
    result["status"] = "ok"
    return result


def percent(value) -> str:
    return f"{100 * value:.2f}" if value is not None else "—"


def summary(args, runs: dict, probes: dict | None = None) -> None:
    lines = [
        "# Manikur detection Delta",
        "",
        "Вывод: это короткий парный прогон. Точность после такого бюджета не является выводом о качестве.",
        "",
        f"Общие веса: `{next(iter(runs.values()))['common_sha256']}`. "
        "Все строки используют штатный YOLO26 E2ELoss, один и тот же порядок батчей и аугментаций.",
        "",
        "| Вариант | Шаги | Box AP50 | AP75 | AP50-95 | Recall | Обучение, с | Валидация, с | Параметры | Δ адаптера | Δ backbone |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, run in runs.items():
        row = run["curve"][-1]
        fields = [
            name,
            str(row["step"]),
            percent(row.get("metrics/mAP50(B)")),
            percent(row.get("metrics/mAP75(B)")),
            percent(row.get("metrics/mAP50-95(B)")),
            percent(row.get("metrics/recall(B)")),
            f"{run['train_seconds']:.2f}",
            f"{run['validation_seconds']:.2f}",
            str(run["parameters"]),
            f"{run['max_adapter_update']:.3g}",
            f"{run['max_backbone_update']:.3g}",
        ]
        lines.append("| " + " | ".join(fields) + " |")
    lines += ["", "Снимки середины и конца: `curve.json`, веса `middle.pt` и `last.pt`."]
    if probes:
        lines += [
            "",
            f"## Причинные проверки: {probes.get('variant', '—')}",
            "",
            f"Статус: {probes.get('status', '—')}. Режимы: {', '.join(probes.get('modes', [])) or '—'}.",
            "",
            "| Режим | AP50 | AP75 | AP50-95 | Recall | Δ AP50-95 | Валидация, с | Gate/load |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for mode, row in probes.get("rows", {}).items():
            metrics = row["metrics"]
            gate = "да" if row.get("gate_load") else "—"
            lines.append("| " + " | ".join([
                mode,
                percent(metrics.get("metrics/mAP50(B)")),
                percent(metrics.get("metrics/mAP75(B)")),
                percent(metrics.get("metrics/mAP50-95(B)")),
                percent(metrics.get("metrics/recall(B)")),
                percent(row.get("delta_mAP50-95")),
                f"{row['validation_seconds']:.2f}",
                gate,
            ]) + " |")
    lines += ["", "Маски не оценивались. Плотный пул с NMS в этот прогон не входит.", ""]
    (args.out / "SUMMARY.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--device", type=parse_device, default=torch.device("cuda:0"))
    cli.add_argument("--train-count", type=int, default=640)
    cli.add_argument("--val-count", type=int, default=0)
    cli.add_argument("--imgsz", type=int, default=320)
    cli.add_argument("--steps", type=int, default=600)
    cli.add_argument("--batch", type=int, default=8)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--lr", type=float, default=.0015)
    cli.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    cli.add_argument("--data", type=Path,
                     default=Path(__file__).resolve().parent / "results" / "manikur_trend" / "data")
    cli.add_argument("--out", type=Path, required=True)
    return cli


def main(argv: list[str] | None = None) -> int:
    cli = build_parser()
    args = cli.parse_args(argv)
    args.out = args.out.resolve()
    args.data = args.data.resolve()
    if min(args.steps, args.batch) <= 0 or args.train_count < args.batch:
        cli.error("expected positive settings and enough train images for one batch")
    if args.imgsz < 128 or args.imgsz % 32 or args.workers < 0 or args.val_count < 0 or args.lr <= 0:
        cli.error("imgsz must be a multiple of 32 and at least 128; counts, workers and lr must be valid")
    if not args.data.is_dir():
        cli.error(f"prepared data directory not found: {args.data}")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    device = args.device
    select_backend(device)
    prepared = prepare_selected(args.data, args.out, args.train_count, args.val_count, args.seed)
    args.train_count = len(prepared["train"])
    seed(args.seed)
    initial = DetectionModel("yolo26n.yaml", nc=1, verbose=False).float()
    common_names = set(initial.state_dict())
    common_sha = fingerprint(initial, common_names)
    experiment = {
        "hypothesis": "Dense Delta refinement before the head improves generation and localization of boxes.",
        "mechanism": "Paired random-initialized detectors differ only by the sister Delta attachment; the stock E2E loss trains all weights.",
        "comparison": "Same selected images, batch order, augmentations, steps, optimizer schedule, and stock E2ELoss for every variant.",
        "strong_support": "A non-base row improves box AP50-95 with nonzero adapter and backbone updates and the applicable causal mode removes the gain.",
        "falsifier": "No paired improvement, zero adapter update, or an intervention with no effect on the relevant checkpoint.",
        "source": str(args.data),
        "dataset": str(prepared["yaml"]),
        "split": str(prepared["view"] / "split.json"),
        "selected": {split: len(prepared[split]) for split in ("train", "valid")},
        "initial_sha256": common_sha,
        "pretrained": False,
        "task": "detect",
        "fp32": True,
        "end2end": True,
        "criterion": "E2ELoss",
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cudnn": torch.backends.cudnn.enabled,
        "args": {key: str(value) if isinstance(value, (Path, torch.device)) else value
                 for key, value in vars(args).items()},
    }
    write_json(args.out / "experiment.json", experiment)
    marks = sorted({max(1, args.steps // 2), args.steps})
    runs = {}
    common_hashes = set()
    batch_hashes = set()
    for name in args.variants:
        runs[name] = train_arm(name, initial, common_names, common_sha, prepared["yaml"], args, marks, device)
        common_hashes.add(runs[name]["common_sha256"])
        batch_hashes.add((runs[name]["image_order_sha256"], runs[name]["augmentation_sha256"]))
        write_json(args.out / "runs.json", runs)
        summary(args, runs)
        if len(common_hashes) != 1:
            raise RuntimeError("variants did not share the same common initialization")
        if len(batch_hashes) != 1:
            raise RuntimeError("variants saw a different image sequence or augmented tensors")
    best = _best_variant(runs)
    probe_variants = dict.fromkeys(name for name in (best, "hybrid2", "scatter2", "moe2") if name in runs)
    all_probes = {
        name: evaluate_interventions(runs, args, prepared["yaml"], device, name)
        for name in probe_variants
    }
    probes = all_probes.get(best)
    if probes:
        write_json(args.out / "probes.json", all_probes)
    summary(args, runs, probes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
