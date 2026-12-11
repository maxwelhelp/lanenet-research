"""Paired checks on fixed checkpoints. Annotation is used only by the scorer."""
from dataclasses import replace

import torch
import torch.nn.functional as F
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou

from .benchmark import measure
from .cached import SubsetSegmentationValidator
from .nail_run import summarize_validation, validator_for, write_json
from .refiner import LatentExperts


class NailValidator(SubsetSegmentationValidator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.objects = {}
        self.refiner = None

    def init_metrics(self, model):
        super().init_metrics(model)
        self.process = ops.process_mask_native

    def _prepare_batch(self, si, batch):
        prepared = super()._prepare_batch(si, batch)
        prepared["position"] = si
        return prepared

    def _process_batch(self, preds, batch):
        native = super()._process_batch(preds, batch)
        truth = batch["masks"].float()
        pred = preds["masks"].float()
        n = len(truth)
        if n == 0:
            return native
        quality = truth.new_zeros(n)
        boundary = truth.new_zeros(n)
        if len(pred):
            # Each target uses the prediction most strongly matched by the unchanged box head.
            boxes = box_iou(batch["bboxes"], preds["bboxes"])
            affinity, chosen = boxes.max(1)
            match = pred[chosen]
            intersection = (truth * match).sum((1, 2))
            quality = intersection / (truth.sum((1, 2)) + match.sum((1, 2)) - intersection).clamp_min(1)
            quality = quality * (affinity >= .35)
            a, b = borders(truth), borders(match)
            precision = (b * expand(a, 5)).sum((1, 2)) / b.sum((1, 2)).clamp_min(1)
            recall = (a * expand(b, 5)).sum((1, 2)) / a.sum((1, 2)).clamp_min(1)
            boundary = 2 * precision * recall / (precision + recall).clamp_min(1e-6) * (affinity >= .35)
        target = moved = destination = -1
        coverage = [None] * n
        if self.refiner is not None and self.refiner.trace is not None:
            trace = self.refiner.trace
            idx = batch["position"]
            all_pairs = box_iou(batch["bboxes"], trace["boxes"][idx])
            coverage = (all_pairs.amax(1) >= .35).tolist()
            peer = int(trace["neighbor"][idx, 0])
            pair = all_pairs[:, [0, peer]]
            best, positions = pair.max(0)
            target = int(positions[0]) if float(best[0]) >= .35 else -1
            distinct = bool(trace["has_neighbor"][idx, 0]) and positions[1] != positions[0]
            destination = int(positions[1]) if distinct and float(best[1]) >= .35 else -1
            if len(trace["steps"]) > 1:
                one, two = [step["location"][idx, 0] for step in trace["steps"][:2]]
                height, width = batch["imgsz"]
                moved = float(((two - one) * one.new_tensor((width, height))).norm())
        for i, (value, edge) in enumerate(zip(quality.tolist(), boundary.tolist())):
            key = f"{batch['im_file']}:{i}"
            self.objects[key] = {"iou": value, "boundary_f1": edge, "target": i == target,
                                 "destination": i == destination, "address_shift_px": moved,
                                 "candidate_covered": coverage[i]}
        return native


def expand(mask, kernel):
    return F.max_pool2d(mask.unsqueeze(1), kernel, stride=1, padding=kernel // 2)[:, 0]


def borders(mask):
    return (mask - (1 - expand(1 - mask, 3))).clamp_min(0)


def paired(reference, current, epsilon=.01):
    if reference.keys() != current.keys():
        raise RuntimeError("paired modes evaluated different ground-truth instances")
    groups = {"all": [], "target": [], "destination": [], "other": [], "address_moved": [],
              "target_moved": [], "target_stable": []}
    for key, a in reference.items():
        b = current[key]
        delta = b["iou"] - a["iou"]
        groups["all"].append(delta)
        for name, flag in (("target", a["target"]), ("destination", a["destination"]),
                           ("other", not a["target"] and not a["destination"]),
                           ("address_moved", a["address_shift_px"] >= 2),
                           ("target_moved", a["target"] and a["address_shift_px"] >= 2),
                           ("target_stable", a["target"] and 0 <= a["address_shift_px"] < 2)):
            if flag:
                groups[name].append(delta)
    return {k: {"count": len(v), "mean_iou_delta": sum(v) / len(v) if v else None,
                "improved": sum(x > epsilon for x in v), "worsened": sum(x < -epsilon for x in v)}
            for k, v in groups.items()}


def set_mode(refiner, mode):
    refiner.intervention = mode
    for block in refiner.blocks:
        block.constant_gate = mode == "constant-gate"
    if refiner.bank is not None:
        refiner.bank.disable_write = mode == "no-write"
        refiner.bank.uniform_read = mode == "uniform"


def interventions(name):
    return {
        "address2": ("one-pass", "fixed-address", "swap-read", "target-first", "target-neighbor"),
        "history2": ("uniform",),
        "scatter1": ("no-write",),
        "scatter2": ("one-pass", "no-write", "uniform", "bypass", "target-first", "target-neighbor", "swap-slot"),
        "gate2": ("constant-gate",),
        "sparse2": ("reuse-list",),
        "moe2": ("fixed-experts", "swap-experts"),
        "lanes2": ("lane-0", "lane-1", "lane-2", "lane-3"),
        "mixed2": ("lane-0", "lane-1", "lane-2", "lane-3"),
    }.get(name, ())


def profile(model, device, args, refiner):
    images = torch.rand(1, 3, args.imgsz, args.imgsz, device=device)
    refiner.capture = False
    out = {"normal": measure(lambda: model(images), device, samples=5 if args.smoke else 30)}
    if refiner.global_reader is not None and refiner.config.context == "sparse":
        set_mode(refiner, "reuse-list")
        out["reuse-list"] = measure(lambda: model(images), device, samples=5 if args.smoke else 30)
        set_mode(refiner, "none")
    experts = [b.body for b in refiner.blocks if isinstance(b.body, LatentExperts)]
    if experts:
        original = [b.cfg for b in experts]
        with torch.inference_mode():
            a = model(images)[0][0]
        for dispatch in ("gathered", "sparse"):
            for b in experts:
                b.cfg = replace(b.cfg, dispatch=dispatch)
            with torch.inference_mode():
                result = model(images)[0][0]
                torch.testing.assert_close(a, result, atol=1e-5, rtol=1e-4)
            out[f"selected-only-{dispatch}"] = measure(lambda: model(images), device, samples=5 if args.smoke else 30)
        for b, cfg in zip(experts, original):
            b.cfg = cfg
    return out


def evaluate_suite(runs, data, args, device):
    result = {}
    for name, run in runs.items():
        modes = interventions(name)
        model, _ = load_checkpoint(run["checkpoint"], device=device, fuse=True)
        refiner = getattr(model.model[-1], "nail_refinement", None)
        if refiner is None:
            image = torch.rand(1, 3, args.imgsz, args.imgsz, device=device)
            validator = validator_for(NailValidator, data, args, args.out / name / "probes" / "none")
            metrics = summarize_validation(validator, model)
            records = validator.objects
            result[name] = {"latency": {"normal": measure(lambda: model(image), device, samples=5 if args.smoke else 30)},
                            "interventions": {"none": {"metrics": metrics,
                            "boundary_f1": sum(r["boundary_f1"] for r in records.values()) / len(records)}}}
            write_json(args.out / "probes.json", result)
            continue
        measurements = profile(model, device, args, refiner)
        rows = {}
        annotated = {}
        refiner.capture = bool(modes)
        for mode in ("none", *modes):
            set_mode(refiner, mode)
            refiner.trace = None
            validator = validator_for(NailValidator, data, args, args.out / name / "probes" / mode)
            validator.refiner = refiner
            metrics = summarize_validation(validator, model)
            records = validator.objects
            if not records:
                raise RuntimeError("validator returned no annotated instances")
            annotated[mode] = records
            coverage = [r["candidate_covered"] for r in records.values() if r["candidate_covered"] is not None]
            rows[mode] = {"metrics": metrics, "boundary_f1": sum(r["boundary_f1"] for r in records.values()) / len(records),
                          "candidate_box_coverage": sum(coverage) / len(coverage) if coverage else None}
            if mode != "none":
                reference = annotated["none"]
                # A wrong destination should be judged relative to the one-object intervention.
                if mode == "target-neighbor" and "target-first" in annotated:
                    reference = annotated["target-first"]
                rows[mode]["paired"] = paired(reference, records)
        write_json(args.out / name / "objects.json", annotated)
        result[name] = {"latency": measurements, "interventions": rows}
        write_json(args.out / "probes.json", result)
        del model
    return result
