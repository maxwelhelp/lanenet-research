"""Compare many refiners with one common frozen YOLO feature extractor."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import torch
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.nn.tasks import load_checkpoint

from .yolo import attach, configurations


class SubsetMetrics:
    def init_metrics(self, model):
        # A val2017 filename alone does not make this a full COCO evaluation.
        val = self.args.val
        self.args.val = False
        try:
            return super().init_metrics(model)
        finally:
            self.args.val = val


class SubsetSegmentationValidator(SubsetMetrics, SegmentationValidator):
    pass


class SubsetDetectionValidator(SubsetMetrics, DetectionValidator):
    pass


@torch.no_grad()
def capture(anchor, loader, device):
    current = []
    hook = anchor.model[-1].register_forward_pre_hook(lambda _head, args: current.extend(args[0]))
    batches = []
    try:
        for batch in loader:
            current.clear()
            anchor(batch["img"].to(device).float().div_(255))
            features = tuple(x.cpu() for x in current)
            batch["img"] = batch["img"].float()  # The native criterion uses the shape.
            batches.append((features, batch))
    finally:
        hook.remove()
    return batches


def run(model, batches, epochs, device, seed, task):
    model.args = get_cfg(overrides=dict(task=task, epochs=epochs))
    criterion = model.init_criterion()
    head = model.model[-1].train()
    head.requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.0005)
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for epoch in range(epochs):
        losses = []
        for index in torch.randperm(len(batches), generator=generator).tolist():
            feature, batch = batches[index]
            inputs = [x.to(device) for x in feature]
            targets = {key: val.to(device) if isinstance(val, torch.Tensor) and key != "img" else val
                       for key, val in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss, _ = criterion(head(inputs), targets)
            loss = loss.sum() / len(inputs[0])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=10)
            optimizer.step()
            losses.append(loss.detach())
        criterion.update()
        rows.append(float(torch.stack(losses).mean()))
    return rows


def main():
    variants = configurations()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--anchor", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--variants", nargs="+", choices=variants, default=list(variants))
    cli.add_argument("--batch", type=int, default=16)
    cli.add_argument("--task", choices=("segment", "detect"), default="segment")
    cli.add_argument("--epochs", type=int, default=4)
    cli.add_argument("--imgsz", type=int, default=192)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--no-cudnn", action="store_true")
    cli.add_argument("--device", default="0")
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--train-fraction", type=float, default=1.0)
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.enabled = not args.no_cudnn
    device = torch.device("cpu" if args.device == "cpu" else f"cuda:{args.device}")
    base, _ = load_checkpoint(args.anchor, device=device, fuse=False)
    cfg = get_cfg(overrides=dict(task=args.task, imgsz=args.imgsz, rect=False))
    data = check_det_dataset(str(args.dataset))
    train = build_yolo_dataset(cfg, data["train"], args.batch, data, mode="val", fraction=args.train_fraction)
    loader = build_dataloader(train, args.batch, workers=args.workers, shuffle=False)
    batches = capture(base, loader, device)
    loader.close()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "runs.json"
    rows = {}
    if path.exists():
        raise ValueError(f"{path} already exists; choose another output directory")
    for name in args.variants:
        torch.manual_seed(args.seed)
        model = attach(deepcopy(base), variants[name]).to(device)
        start = perf_counter()
        losses = run(model, batches, args.epochs, device, args.seed, args.task)
        train_seconds = perf_counter() - start
        dest = args.out / name / "weights"
        dest.mkdir(parents=True, exist_ok=True)
        snapshot = deepcopy(model).eval().cpu()
        snapshot.args = vars(snapshot.args)
        torch.save({"model": snapshot, "train_args": snapshot.args}, dest / "last.pt")
        validator_cls = SubsetSegmentationValidator if args.task == "segment" else SubsetDetectionValidator
        validation = validator_cls(save_dir=dest.parent, args=dict(
            data=str(args.dataset.resolve()), imgsz=args.imgsz, batch=args.batch, device=args.device,
            workers=args.workers, task=args.task, plots=False, verbose=False,
        ))
        metrics = validation(model=model.eval())
        rows[name] = dict(shape=args.imgsz, epochs=args.epochs, seed=args.seed, task=args.task,
                          frozen_backbone=True, batches_per_epoch=len(batches), train_images=len(train),
                          train_seconds=train_seconds, loss=losses,
                          metrics={k: float(v) for k, v in metrics.items()},
                          checkpoint=str(dest / "last.pt"))
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(rows, indent=2) + "\n")
        pending.replace(path)
        print(name, rows[name], flush=True)


if __name__ == "__main__":
    main()
