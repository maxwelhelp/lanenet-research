"""Evaluate matched final checkpoints and causal controls on the same COCO images."""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from pycocotools import mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import ops
import yaml

from .refiner import LatentExperts


class COCOSubsetValidator(SegmentationValidator):
    def init_metrics(self, model):
        val, save_json = self.args.val, self.args.save_json
        self.args.val = self.args.save_json = False
        try:
            super().init_metrics(model)
        finally:
            self.args.val, self.args.save_json = val, save_json
        self.process = ops.process_mask_native

    def eval_json(self, stats):
        return stats

    def pred_to_json(self, predn, pbatch):
        # Map the masks back to the source raster and use the official RLE encoder.
        masks = predn["masks"].cpu().numpy().astype(np.uint8, copy=False)
        boxes = ops.xyxy2xywh(predn["bboxes"])
        boxes[:, :2] -= boxes[:, 2:] / 2
        image_id = int(Path(pbatch["im_file"]).stem)
        for box, score, cls, bitmap in zip(boxes.tolist(), predn["conf"].tolist(), predn["cls"].tolist(), masks):
            encoded = mask.encode(np.asfortranarray(bitmap))
            encoded["counts"] = encoded["counts"].decode("ascii")
            self.jdict.append(dict(image_id=image_id, category_id=self.category_ids[int(cls)],
                                   bbox=box, score=score, segmentation=encoded))


def extract_truth(dataset, archive):
    cfg = yaml.safe_load(dataset.read_text())
    root = Path(cfg["path"])
    ids = {int(Path(name).stem) for name in (root / cfg["val"]).read_text().splitlines()}
    with ZipFile(archive) as z, z.open("annotations/instances_val2017.json") as stream:
        entries = json.load(stream)
    categories = sorted(entries["categories"], key=lambda item: item["id"])
    selected = [categories[i]["id"] for i in cfg.get("original_class_ids", range(len(categories)))]
    truth = COCO()
    truth.dataset = {
        "images": [x for x in entries["images"] if x["id"] in ids],
        "annotations": [x for x in entries["annotations"] if x["image_id"] in ids and x["category_id"] in selected],
        "categories": [x for x in categories if x["id"] in selected],
    }
    truth.createIndex()
    return truth, selected


def border(bitmap):
    # Standard inward boundary band of about 2% of the image diagonal.
    width = max(1, round(0.02 * np.hypot(*bitmap.shape)))
    padded = cv2.copyMakeBorder(bitmap, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    inner = cv2.erode(padded, np.ones((3, 3), np.uint8), iterations=width)[1:-1, 1:-1]
    return bitmap.astype(bool) & ~inner.astype(bool)


def score(truth, predictions, measure):
    if not predictions:
        return dict(stats=[0.0] * 12, boundary_iou=None), set()
    if measure == "segm":
        # Omitting bbox makes loadRes use mask area for size bins.
        predictions = [{k: v for k, v in row.items() if k != "bbox"} for row in predictions]
    found = truth.loadRes(predictions)
    coco = COCOeval(truth, found, measure)
    coco.evaluate()
    coco.accumulate()
    coco.summarize()
    matches = {}
    for match in coco.evalImgs:
        if match and match["aRng"] == coco.params.areaRng[0]:
            for gt, pred, ignore in zip(match["gtIds"], match["gtMatches"][0], match["gtIgnore"]):
                if pred and not ignore:
                    matches[int(gt)] = int(pred)
    boundary = None
    if measure == "segm" and matches:
        ious = []
        for gt_id, dt_id in matches.items():
            gt = border(truth.annToMask(truth.anns[gt_id]))
            dt = border(found.annToMask(found.anns[dt_id]))
            ious.append(int((gt & dt).sum()) / max(1, int((gt | dt).sum())))
        boundary = float(np.mean(ious))
    return dict(stats=coco.stats.tolist(), boundary_iou=boundary), set(matches)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--imgsz", type=int, default=192)
    cli.add_argument("--no-cudnn", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.enabled = not args.no_cudnn
    truth, categories = extract_truth(args.dataset, args.archive)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = defaultdict(dict)
    for checkpoint in args.checkpoints:
        name = checkpoint.parent.parent.name
        model, _ = load_checkpoint(checkpoint, device=torch.device("cpu"), fuse=False)
        refiner = getattr(model.model[-1], "p4_refiner", None)
        modes = {"trained": (None, "none", {})}
        original_config = refiner.cfg if refiner is not None else None
        depth_bank = getattr(refiner, "bank", None)
        if refiner is not None and refiner.steps == 2:
            modes["one-step"] = (1, "none", {})
            if refiner.cfg.kind == "moe" and refiner.cfg.route == "fresh":
                modes["fixed-route"] = (2, "none", {"route": "fixed"})
            if refiner.cfg.spatial == "fresh":
                modes["fixed-spatial"] = (2, "none", {"spatial": "fixed"})
            if refiner.cfg.route == "feedback":
                modes["zero-feedback"] = (2, "zero", {})
                modes["shuffle-feedback"] = (2, "roll", {})
        if depth_bank is not None:
            modes["uniform-read"] = (refiner.steps, "none", {})
            if depth_bank.write_back:
                modes["disable-write"] = (refiner.steps, "none", {})
        baseline = None
        for mode, (steps, intervention, changes) in modes.items():
            if steps is not None:
                refiner.steps = steps
                refiner.cfg = replace(original_config, **changes)
                for block in getattr(refiner, "blocks", ()):
                    if hasattr(block.channels, "intervention"):
                        block.channels.intervention = intervention
            if depth_bank is not None:
                depth_bank.disable_write = mode == "disable-write"
                depth_bank.uniform_read = mode == "uniform-read"
            target = args.out.parent / "exports" / f"{name}-{mode}"
            target.mkdir(parents=True, exist_ok=True)
            validator = COCOSubsetValidator(save_dir=target, args=dict(
                data=str(args.dataset.resolve()), imgsz=args.imgsz, batch=8, device="0",
                workers=2, task="segment", mode="val", plots=False, save_json=True,
                conf=0.005, max_det=100, verbose=False,
            ))
            validator.category_ids = categories
            result = {}
            route_batches = []
            experts = [] if refiner is None else [
                b.channels for b in getattr(refiner, "blocks", ()) if isinstance(b.channels, LatentExperts)
            ]
            handles = [block.register_forward_hook(
                lambda _module, _inputs, output: route_batches.append(output[1].detach().cpu())
            ) for block in experts]
            try:
                validator(model=model)
            finally:
                for handle in handles:
                    handle.remove()
            if route_batches:
                passes = refiner.steps
                # The validator performs a one-image warmup before evaluation.
                if len(route_batches) > passes * len(validator.dataloader):
                    route_batches = route_batches[-passes * len(validator.dataloader):]
                shares = []
                for i in range(passes):
                    chosen = torch.cat([item.flatten() for item in route_batches[i::passes]])
                    shares.append((torch.bincount(chosen, minlength=refiner.cfg.experts) / chosen.numel()).tolist())
                result["expert_shares"] = shares
                if passes == 2:
                    common = [(a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).float().mean(-1).flatten()
                              for a, b in zip(route_batches[::2], route_batches[1::2])]
                    result["expert_reuse"] = float(torch.cat(common).mean())
            matched = {}
            for metric in ("bbox", "segm"):
                result[metric], matched[metric] = score(truth, validator.jdict, metric)
                result[metric]["matched_at_50"] = len(matched[metric])
            if baseline is None:
                baseline = matched
            else:
                result["vs_trained"] = {
                    key: dict(gained=len(matched[key] - baseline[key]), lost=len(baseline[key] - matched[key]))
                    for key in matched
                }
            rows[name][mode] = result
            pending = args.out.with_suffix(".tmp")
            pending.write_text(json.dumps(rows, indent=2) + "\n")
            pending.replace(args.out)


if __name__ == "__main__":
    main()
