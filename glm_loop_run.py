"""One-seed warm-start, scratch, gate and KV ablations."""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from glm_loop_model import POLICIES, LoopLookup, Shape, rank_distillation
from glm_loop_task import ENTITIES, LookupBatch, LookupTask, changed_bridge
from train import macs_per_token, parameter_count


SHAPES = {
    "plain": Shape(),
    "tied": Shape(2),
    "fixed": Shape(2, gate="fixed"),
    "shared-gate": Shape(2, gate="shared"),
    "separate-gates": Shape(2, gate="separate"),
    "untied": Shape(2, untied=True, gate="separate"),
    "adapt-old-kv": Shape(2, gate="separate", cache="reuse-old"),
    "adapt-local": Shape(2, gate="separate", cache="local"),
    "adapt-hybrid": Shape(2, gate="separate", cache="reuse-hybrid"),
    "adapt-refresh-hybrid": Shape(2, gate="separate", cache="refresh-hybrid"),
    "fixed-open": Shape(2, gate="fixed", open_gate=True),
    "shared-open": Shape(2, gate="shared", open_gate=True),
    "separate-open": Shape(2, gate="separate", open_gate=True),
    "untied-ungated": Shape(2, untied=True),
    "adapt-shared-ungated": Shape(2, cache="shared"),
    "adapt-old-ungated": Shape(2, cache="reuse-old"),
    "adapt-local-ungated": Shape(2, cache="local"),
    "adapt-hybrid-ungated": Shape(2, cache="reuse-hybrid"),
    "adapt-refresh-ungated": Shape(2, cache="refresh-hybrid"),
    "adapt-fresh-ungated": Shape(2, cache="reuse-fresh"),
    "adapt-wide-reuse": Shape(2, cache="reuse-hybrid", k_count=16, window=8),
    "adapt-wide-refresh": Shape(2, cache="refresh-hybrid", k_count=16, window=8),
    "fusion-reuse": Shape(2, gate="separate", open_gate=True, cache="reuse-hybrid", k_count=16, window=8),
    "fusion-refresh": Shape(2, gate="separate", open_gate=True, cache="refresh-hybrid", k_count=16, window=8),
    "fusion-guard": Shape(2, gate="separate", open_gate=True, cache="guard-hybrid", k_count=16, window=8),
}
INITIAL_WARM = tuple(SHAPES)[:10]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def create(shape, seed, base=None):
    torch.manual_seed(seed)
    model = LoopLookup(shape)
    if base is not None:
        model.load_state_dict(base.state_dict(), strict=False)
        if shape.untied:
            model.other.load_state_dict(base.block.state_dict())
    return model


def batches(data, size):
    return (LookupBatch(*(field[i:i + size] for field in (
        data.records, data.target, data.compose, data.bridge)))
        for i in range(0, len(data.records), size))


@torch.inference_mode()
def evaluate(model, data, *, cache=None, diagnostic=False, train_first=False):
    model.eval()
    stats = torch.zeros(7, device=data.records.device)
    gates = []
    for sample in batches(data, 128):
        logits, info = model(sample.records, detailed=True, cache_policy=cache)
        target = torch.where(sample.compose, sample.bridge, sample.target) if train_first else sample.target
        hit = logits.argmax(-1) == target
        stats[0] += hit.sum()
        stats[1] += (hit & ~sample.compose).sum()
        stats[2] += (hit & sample.compose).sum()
        if info is not None:
            first = info["first"].argmax(-1)
            stats[3] += ((first == sample.bridge) & sample.compose).sum()
            stats[4] += ((first == target) & ~hit).sum()
            a, b = info["gate_1"], info["gate_2"]
            gates.append([float(a.mean()) if isinstance(a, torch.Tensor) else a,
                          float(b.mean()) if isinstance(b, torch.Tensor) else b,
                          float(info["norm_1"]), float(info["norm_2"])])
        if diagnostic:
            alternative, expected = changed_bridge(sample.records, sample.bridge)
            changed = model(alternative, cache_policy=cache).argmax(-1)
            stats[5] += (hit & (changed == expected) & sample.compose).sum()
            stats[6] += (hit & (changed == expected) & ~sample.compose).sum()
    n = len(data.records)
    c = max(1, int(data.compose.sum()))
    d = max(1, n - c)
    all_score, direct, composed, bridge, overshot, paired, direct_pair = stats.tolist()
    result = dict(all=all_score / n, direct=direct / d, composed=composed / c)
    if gates:
        result.update(first_bridge=bridge / c, overshot=overshot / n,
                      pass_info=[sum(values) / len(values) for values in zip(*gates)])
    if diagnostic:
        result.update(paired=paired / c, direct_pair=direct_pair / d)
    return result


def train(model, task, stages, training, evaluation, args, steps, name, first=False, cap=None):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            fused=task.device.type == "cuda")
    times = 0.
    curve = []
    sync(task.device)
    tic = perf_counter()
    for step, batch in enumerate(batches(training, args.batch), start=1):
        model.train()
        opt.param_groups[0]["lr"] = args.lr * min(step / 15, 1.) * (
            0.15 + 0.85 * (1 + math.cos(math.pi * step / steps)) / 2)
        opt.zero_grad(set_to_none=True)
        logits = model(batch.records)
        target = torch.where(batch.compose, batch.bridge, batch.target) if first else batch.target
        F.cross_entropy(logits, target).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step in (steps, cap) or step % 60 == 0:
            sync(task.device)
            times += perf_counter() - tic
            result = {key: evaluate(model, data, train_first=first,
                                    diagnostic=step == steps and not first)
                      for key, data in evaluation.items()}
            curve.append({"step": step, "train_seconds": times, **result})
            print(name, step, " ".join(f"{k}={v['direct']:.2f}/{v['composed']:.2f}"
                                       for k, v in result.items()), f"{times:.2f}s", flush=True)
            sync(task.device)
            tic = perf_counter()
        if step == steps:
            break
    stages.append((name, times))
    return curve


def calibrate(model, task, with_second):
    model.eval()
    opt = torch.optim.AdamW([*model.block.iq.parameters(), *model.block.ik.parameters()], lr=0.005)
    for _ in range(90):
        sample = task.sample(48, 8, 0.5).records
        with torch.no_grad():
            x = model.encode(sample)
            h, cache = model.block.first(x)
            first, _ = model.damp(x, h, 0)
            original = cache[0].detach()
            second = model.block.norm(first).detach() if with_second else None
        loss = rank_distillation(model.block, original)
        if second is not None:
            loss = (loss + rank_distillation(model.block, second) + rank_distillation(model.block, second, original)) / 3
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()



@torch.inference_mode()
def early_exit(model, val, test):
    """Calibrate confidence on validation. Count required passes without a wall-time claim."""
    def collect(data):
        logits, first, confidence = [], [], []
        for sample in batches(data, 128):
            final, detail = model(sample.records, detailed=True)
            logits.append(final.argmax(-1))
            score, prediction = detail["first"].softmax(-1).max(-1)
            first.append(prediction)
            confidence.append(score)
        return torch.cat(logits), torch.cat(first), torch.cat(confidence)

    model.eval()
    full, first, confidence = collect(val)
    candidates = torch.linspace(0.5, 1.0, 101, device=val.target.device)
    early = confidence[:, None] > candidates
    val_accuracy = (torch.where(early, first[:, None], full[:, None]) == val.target[:, None]).float().mean(0)
    acceptable = val_accuracy >= ((full == val.target).float().mean() - 0.01)
    threshold = candidates[acceptable][0]
    full, first, confidence = collect(test)
    known = ~test.compose

    def measure(keep):
        hit = torch.where(keep, first, full) == test.target
        return dict(accuracy=float(hit.float().mean()), saved_passes=float(keep.float().mean()),
                    composed=float(hit[test.compose].float().mean()))

    return {"threshold": float(threshold), "all_passes": measure(torch.zeros_like(known)),
            "confidence": measure(confidence > threshold), "one_hop_tag": measure(known)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pre-steps", type=int, default=240)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--eval-n", type=int, default=640)
    parser.add_argument("--lr", type=float, default=0.0025)
    parser.add_argument("--warm", nargs="*", choices=SHAPES, default=INITIAL_WARM)
    parser.add_argument("--cold", nargs="*", choices=SHAPES, default=["plain", "tied", "untied"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--save-variants", nargs="*", choices=SHAPES, default=())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    task = LookupTask(args.seed, torch.device(args.device))
    eval_sets = {"short": task.heldout(args.eval_n, 8), "longer": task.heldout(args.eval_n, 12)}
    example = eval_sets["short"].records[:2].cpu()
    pre = task.sample(args.pre_steps * args.batch, 8, 0.45)
    training = LookupTask(args.seed + 51, task.device).sample(args.steps * args.batch, 8, 0.78)
    stages = []
    base, initial = None, []
    if args.warm:
        base = create(Shape(), args.seed).to(task.device)
        initial = train(base, task, stages, pre, eval_sets, args, args.pre_steps, "pre", first=True)
        calibrate(base, LookupTask(183, task.device), False)
    all_names = dict.fromkeys((*args.warm, *args.cold))
    costs = {name: macs_per_token(create(SHAPES[name], args.seed), example) for name in all_names}
    config = {key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()}
    data = {"config": config, "base": initial,
            "runs": [], "cache_ablation": {}, "cache_grid": [], "halting": {}}

    def save():
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(args.out)

    for group, names in (("warm", args.warm), ("cold", args.cold)):
        if not names:
            continue
        limit = min(costs[name] for name in names) * args.steps
        for name in names:
            model = create(SHAPES[name], args.seed, base if group == "warm" else None).to(task.device)
            cap = int(limit / costs[name] + 1e-9)
            details = train(model, task, stages, training, eval_sets, args, args.steps,
                            f"{group}/{name}", cap=cap)
            data["runs"].append(dict(group=group, variant=name, budget_step=cap,
                                     params=parameter_count(model), macs_per_token=costs[name],
                                     curve=details))
            if group == "warm" and name in ("tied", "separate-gates", "separate-open"):
                calibrate(model, LookupTask(183, task.device), True)
                data["cache_ablation"][name] = {
                    policy: {key: evaluate(model, dataset, cache=policy, diagnostic=True)
                             for key, dataset in eval_sets.items()}
                    for policy in POLICIES}
                if name == "tied":
                    data["halting"] = {key: early_exit(model, task.heldout(args.eval_n, size, seed=1011), eval_sets[key])
                                       for key, size in (("short", 8), ("longer", 12))}
                    original = model.shape
                    for k, window in ((4, 5), (8, 5), (12, 5), (16, 5), (8, 2), (8, 9)):
                        model.shape = replace(original, k_count=k, window=window)
                        for policy in ("reuse-hybrid", "refresh-hybrid", "guard-hybrid"):
                            data["cache_grid"].append(dict(k=k, window=window, policy=policy,
                                short=evaluate(model, eval_sets["short"], cache=policy, diagnostic=True),
                                longer=evaluate(model, eval_sets["longer"], cache=policy, diagnostic=True)))
                    model.shape = original
            if args.checkpoint_dir is not None and group == "warm" and name in args.save_variants:
                args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                destination = args.checkpoint_dir / f"{name}.pt"
                torch.save({"shape": asdict(model.shape), "weights": model.state_dict()}, destination)
            save()


if __name__ == "__main__":
    main()
