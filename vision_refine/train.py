"""Train comparable YOLO26 experiments from local YAML with FP32 and no pretrained weights."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch
import ultralytics
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.models.yolo.segment import SegmentationTrainer

from .training_audit import TrainingAudit
from .yolo import attach, configurations


class RefineTrainer:
    keep_bn_statistics = False

    def _model_train(self):
        super()._model_train()
        if self.keep_bn_statistics:
            for module in self.model.modules():
                if isinstance(module, torch.nn.BatchNorm2d):
                    module.eval()

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        if self.warm_checkpoint is not None:
            anchor, _ = load_checkpoint(self.warm_checkpoint, device=torch.device("cpu"), fuse=False)
            model.load(anchor, verbose=False)
        return attach(model, self.refine_config)


class SegmentTrainer(RefineTrainer, SegmentationTrainer):
    pass


class DetectTrainer(RefineTrainer, DetectionTrainer):
    pass


def main():
    variants = configurations()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=variants, default=["base", "dense1", "dense2", "moe1", "moe2"])
    parser.add_argument("--task", choices=("segment", "detect"), default="segment")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--no-cudnn", action="store_true")
    parser.add_argument("--warm", type=Path)
    parser.add_argument("--audit-weights", action="store_true")
    parser.add_argument("--nominal-batch", type=int, default=64)
    parser.add_argument("--gentle-transfer", action="store_true")
    parser.add_argument("--lr", type=float, default=0.003)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.no_cudnn:
        torch.backends.cudnn.enabled = False
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "runs.json"
    runs = json.loads(result_path.read_text()) if result_path.exists() else {}
    cfg = "yolo26n-seg.yaml" if args.task == "segment" else "yolo26n.yaml"
    trainer_cls = SegmentTrainer if args.task == "segment" else DetectTrainer
    for name in args.variants:
        if name in runs:
            raise ValueError(f"{out} already contains {name}; choose a different output or remaining variants")
        start = time.perf_counter()
        augmentation = (dict(scale=0.1, translate=0.05, hsv_s=0.3, hsv_v=0.15)
                        if args.gentle_transfer else {})
        trainer = trainer_cls(overrides=dict(
            model=cfg, data=str(args.data.resolve()), project=str(out), name=name, exist_ok=True,
            pretrained=False, amp=False, plots=False, optimizer="AdamW", lr0=args.lr, warmup_bias_lr=args.lr if args.warm else 0.01,
            warmup_epochs=0.0 if args.warm else 3.0,
            epochs=args.epochs, batch=args.batch, imgsz=args.imgsz, seed=args.seed,
            workers=args.workers, device=args.device, mosaic=0.0, deterministic=False,
            val=True, patience=0, verbose=False, freeze=0, nbs=args.nominal_batch,
            **augmentation,
        ))
        trainer.refine_config = variants[name]
        trainer.warm_checkpoint = args.warm
        trainer.keep_bn_statistics = args.gentle_transfer
        if args.audit_weights:
            TrainingAudit().register(trainer)
        trainer.train()
        runs[name] = dict(
            options=dict(epochs=args.epochs, seed=args.seed, batch=args.batch, imgsz=args.imgsz,
                         task=args.task, data=str(args.data.resolve()), cudnn=torch.backends.cudnn.enabled, cudnn_version=torch.backends.cudnn.version(), lr=args.lr,
                         warm=str(args.warm.resolve()) if args.warm else None, nominal_batch=args.nominal_batch, gentle_transfer=args.gentle_transfer),
            ultralytics=ultralytics.__version__,
            refinement=asdict(variants[name]) if variants[name] is not None else None,
            metrics={key: float(value) for key, value in trainer.metrics.items()},
            seconds=time.perf_counter() - start,
            params=sum(p.numel() for p in trainer.model.parameters()),
            checkpoint=str(trainer.best), last_checkpoint=str(trainer.last),
        )
        temp = result_path.with_suffix(".tmp")
        temp.write_text(json.dumps(runs, indent=2) + "\n")
        temp.replace(result_path)
        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
