"""Measure exact dense/sparse equivalence and synchronized P40 forward latency."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import torch
from ultralytics.nn.tasks import load_checkpoint

from .refiner import LatentExperts


@torch.inference_mode()
def measure(fn, device, samples=30):
    for _ in range(8):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        resident = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(samples):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append((perf_counter() - start) * 1000)
    values = torch.tensor(times)
    latency = {"p50_ms": float(values.quantile(.50)), "p95_ms": float(values.quantile(.95))}
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device)
        latency["peak_extra_mib"] = (peak - resident) / 2**20
    return latency


@torch.inference_mode()
def benchmark(path, device, sizes):
    model, _ = load_checkpoint(path, device=device, fuse=True)
    model.eval()
    refiner = getattr(model.model[-1], "p4_refiner", None)
    experts = [] if refiner is None else [b.channels for b in getattr(refiner, "blocks", ()) if isinstance(b.channels, LatentExperts)]
    results = {}
    for size in sizes:
        img = torch.rand(1, 3, size, size, device=device)
        rows = {"trained": measure(lambda: model(img), device)}
        if refiner is not None:
            steps = refiner.steps
            feature = torch.rand(1, 128, size // 16, size // 16, device=device)
            reference = refiner(feature)
            for block in experts:
                block.cfg = replace(block.cfg, dispatch="sparse")
            if experts:
                other = refiner(feature)
                torch.testing.assert_close(reference, other, atol=2e-5, rtol=5e-5)
                rows["sparse"] = measure(lambda: model(img), device)
                rows["dispatch_difference"] = float((reference - other).abs().max())
            for block in experts:
                block.cfg = replace(block.cfg, dispatch="dense")
            for passes in range(steps):
                refiner.steps = passes
                rows[f"passes_{passes}"] = measure(lambda: model(img), device)
            refiner.steps = steps
        results[str(size)] = rows
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--sizes", type=int, nargs="+", default=[256, 640])
    cli.add_argument("--no-cudnn", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.backends.cudnn.enabled = not args.no_cudnn
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = {str(path): benchmark(path, device, args.sizes) for path in args.checkpoints}
    args.out.write_text(json.dumps({"device": str(device), "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
