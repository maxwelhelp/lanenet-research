"""Short Gate 0 runs with reproducible data, explicit cost, and random-label controls."""

import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from model import DeltaGroup, VARIANTS, build
from tasks import NAMES, SHORT, Gate0, change_pair_value, loss_at_queries, readouts


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def matched(variant, task, target=130_000):
    args = (variant, task.vocab_size, task.max_len)
    base = parameter_count(build(*args, 16))
    per_channel = parameter_count(build(*args, 17)) - base
    hidden = max(16, 16 + round((target - base) / per_channel))
    return build(*args, hidden), hidden


@torch.inference_mode()
def macs_per_token(model, sample):
    # FlopCounterMode does not register the unit-triangular forward solve.
    # A width-d solve over c rows contributes d*c*(c-1)/2 MACs per head and example.
    # A math-backend probe makes attention accounting backend-independent.
    batch, length = sample.shape[:2]
    solves = 0

    def account_solve(op, _args, _output):
        nonlocal solves
        full, rest = divmod(length, op.chunk)
        pairs = full * op.chunk * (op.chunk - 1) + rest * (rest - 1)
        solves += batch * op.k * op.h * op.dh * pairs // 2

    handlers = [op.register_forward_hook(account_solve) for op in model.modules()
                if isinstance(op, DeltaGroup)]
    try:
        with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
            model(sample)
    finally:
        for handler in handlers:
            handler.remove()
    return (counter.get_total_flops() / 2 + solves) / (batch * length)


@torch.inference_mode()
def evaluate(model, heldout, labels, batch_size, layout=SHORT):
    model.eval()
    correct = torch.zeros(len(NAMES), device=heldout.device, dtype=torch.long)
    for tokens, target in zip(heldout.split(batch_size), labels.split(batch_size)):
        predicted = readouts(model(tokens)[0][-1], layout).argmax(dim=-1)
        correct += (predicted == target).sum(0)
    return dict(zip(NAMES, (correct / len(labels)).tolist()))


@torch.inference_mode()
def interventions(model, heldout, batch_size, layout=SHORT):
    model.eval()
    total = torch.zeros(4, dtype=torch.long, device=heldout.tokens.device)
    for tokens, labels in zip(heldout.tokens.split(batch_size), heldout.labels.split(batch_size)):
        mirror = tokens.clone()
        mirror[:, layout.rc] = 3 - mirror[:, layout.rc].flip(1)
        original, changed, irrelevant, rc = readouts(model(torch.cat((
            tokens, change_pair_value(tokens, selected=True, layout=layout),
            change_pair_value(tokens, selected=False, layout=layout), mirror
        )))[0][-1], layout).argmax(dim=-1).chunk(4)
        total[0] += ((original[:, 1] == labels[:, 1]) & (changed[:, 1] != labels[:, 1])).sum()
        total[1] += (original[:, 1] == irrelevant[:, 1]).sum()
        total[2] += (original[:, 2] == rc[:, 2]).sum()
        total[3] += ((original[:, 2] == labels[:, 2]) & (rc[:, 2] == labels[:, 2])).sum()
    keys = ("pair_both_correct", "pair_ignores_unselected",
            "rc_consistent", "rc_both_correct")
    return dict(zip(keys, (total / len(heldout.labels)).tolist()))


def run(args, variant, costs, budget_step, builder=matched, layout=SHORT, diagnostics=None):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    task = Gate0(args.seed, device, layout)
    heldout = task.heldout(args.eval_n)
    label_rng = torch.Generator().manual_seed(args.seed + 8912)
    test_rng = torch.Generator().manual_seed(args.seed + 9013)
    targets = heldout.labels
    if args.shuffle:
        targets = torch.randint(2, targets.shape, generator=test_rng).to(device)
    model, hidden = builder(variant, task, args.params)
    model.to(device)
    print(f"{variant}: {parameter_count(model)} params, {costs:,.0f} forward MAC/token", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), fused=device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    train_seconds = 0.0
    curve = []
    interval_start = started
    for step in range(args.steps + 1):
        if step:
            model.train()
            batch = task.sample(args.batch)
            labels = batch.labels
            if args.shuffle:
                labels = torch.randint(2, labels.shape, generator=label_rng).to(device)
            lr_scale = min(step / 10, 1.0)
            if step > 10:
                decay = (step - 10) / max(1, args.steps - 10)
                lr_scale = 0.2 + 0.8 * (1 + math.cos(math.pi * decay)) / 2
            optimizer.param_groups[0]["lr"] = args.lr * lr_scale
            optimizer.zero_grad(set_to_none=True)
            exits, extra = model(batch.tokens)
            loss = loss_at_queries(exits[-1], labels, layout) + extra.get("penalty", 0)
            deep_loss = getattr(getattr(model, "cfg", None), "deep_loss", 0)
            if deep_loss and len(exits) > 1:
                earlier = sum(loss_at_queries(exit_logits, labels, layout) for exit_logits in exits[:-1])
                loss = loss + deep_loss * earlier / (len(exits) - 1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if step in (0, args.steps, budget_step) or step % args.eval_every == 0:
            if device.type == "cuda":
                torch.cuda.synchronize()
            train_seconds += time.perf_counter() - interval_start
            accuracy = evaluate(model, heldout.tokens, targets, args.batch, layout)
            point = dict(step=step, train_seconds=round(train_seconds, 3),
                         forward_macs=round(step * args.batch * task.max_len * costs), **accuracy)
            curve.append(point)
            detail = " ".join(f"{name}={score:.3f}" for name, score in accuracy.items())
            print(f"{variant} {step:3d} {detail} ({train_seconds:.1f}s train)", flush=True)
            interval_start = time.perf_counter()
    control_pass = None
    if args.shuffle:
        final = [curve[-1][name] for name in NAMES]
        control_pass = (all(abs(score - 0.5) <= 1.5 / math.sqrt(args.eval_n) for score in final)
                        and abs(sum(final) / len(final) - 0.5)
                        <= 1.5 / math.sqrt(len(final) * args.eval_n))
    peak_mib = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    return dict(variant=variant, seed=args.seed, params=parameter_count(model), hidden=hidden,
                peak_mib=peak_mib,
                batch=args.batch, length=task.max_len, steps=args.steps, eval_n=args.eval_n,
                lr=args.lr, shuffle=args.shuffle, device=str(device), macs_per_token=costs,
                budget_step=budget_step,
                interventions=None if args.shuffle else interventions(model, heldout, args.batch, layout),
                diagnostics=None if diagnostics is None or args.shuffle else diagnostics(model, heldout, args.batch, layout),
                wall_seconds=round(time.perf_counter() - started, 3), control_pass=control_pass, curve=curve)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, nargs="+", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--params", type=int, default=130_000)
    parser.add_argument("--eval-n", type=int, default=1024)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--eval-at-macs", type=int, help="Common cumulative forward MAC budget")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.eval_n, args.eval_every) < 1:
        parser.error("steps, batch, eval-n, and eval-every must be positive")
    torch.set_num_threads(2)
    results = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    task = Gate0()
    sample = task.heldout(2).tokens
    costs = {variant: macs_per_token(matched(variant, task, args.params)[0], sample)
             for variant in args.variant}
    common_budget = min(costs.values()) * args.steps
    if args.eval_at_macs is not None:
        common_budget = args.eval_at_macs / (sample.shape[1] * args.batch)
        if not 0 < common_budget <= min(costs.values()) * args.steps:
            parser.error("requested MAC budget must be within the run budget of every variant")
    for variant in args.variant:
        budget_step = int(common_budget / costs[variant])
        results.append(run(args, variant, costs[variant], budget_step))
        temporary = args.out.with_suffix(".tmp")
        temporary.write_text(json.dumps(results, indent=2) + "\n")
        temporary.replace(args.out)
    if args.shuffle and not all(result["control_pass"] for result in results):
        raise SystemExit("random-label control failed")


if __name__ == "__main__":
    main()
