"""Run a short controlled series and store results after each variant."""

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from series_model import CONFIGS, ResearchNet, specialize_for_mask
from tasks import Gate0, LONG, OVERWRITE, SHORT, NAMES, overwrite_control, readouts
from train import evaluate, macs_per_token, parameter_count, run


def build(variant, task, target, fixed_hidden=None):
    spec = CONFIGS[variant]
    def model(width):
        return ResearchNet(spec, task.vocab_size, task.max_len, width)

    if fixed_hidden is not None:
        return model(fixed_hidden), fixed_hidden
    size = parameter_count(model(16))
    slope = parameter_count(model(17)) - size
    hidden = max(16, 16 + round((target - size) / slope)) if slope else 16
    return model(hidden), hidden


@torch.inference_mode()
def diagnostics(model, heldout, batch_size, layout):
    model.eval()
    sums = torch.zeros(model.cfg.cycles, len(NAMES), device=heldout.tokens.device)
    lost = torch.zeros_like(sums)
    similarity = 0.
    for tokens, labels in zip(heldout.tokens.split(batch_size), heldout.labels.split(batch_size)):
        exits, detail = model(tokens, diag=True)
        correct = torch.stack([readouts(logits, layout).argmax(-1) == labels for logits in exits])
        sums += correct.sum(1)
        lost[1:] += (correct[:-1] & ~correct[1:]).sum(1)
        similarity += detail["lane_similarity"].item() * len(tokens)
    total = len(heldout.labels)
    result = {"accuracy_by_exit": (sums / total).tolist(),
            "overshoot_fraction_all": (lost / total).tolist(),
            "lane_similarity": similarity / total,
            "active_lanes": int(detail["active_lanes"])}
    if layout.stale:
        result["overwrite"] = overwrite_diagnostics(model, heldout, batch_size, layout)
    if model.cfg.routed:
        anchor_width = model.cfg.width
        route_tokens = heldout.tokens[:batch_size]
        anchor = (model.tok_emb(route_tokens) + model.pos_emb.weight[:route_tokens.size(1)])
        anchor = anchor.unflatten(-1, (model.cfg.lanes, anchor_width))
        result["routing_frequency_first_batch"] = [
            block.route(anchor)[0].mean((0, 1)).flatten().tolist() for block in model.blocks]
    if model.cfg.lanes == 24 and not model.cfg.routed:
        result["knockouts"] = knockouts(model, heldout, batch_size, layout)
    return result



def overwrite_diagnostics(model, heldout, batch_size, layout):
    counts = torch.zeros(5, dtype=torch.long, device=heldout.tokens.device)
    for tokens, target in zip(heldout.tokens.split(batch_size), heldout.labels.split(batch_size)):
        edited, revised = overwrite_control(tokens, layout)
        original, changed = readouts(model(torch.cat((tokens, edited)))[0][-1], layout).argmax(-1).chunk(2)
        correct = original[:, 1] == target[:, 1]
        counts[0] += revised.sum()
        counts[1] += (correct & revised).sum()
        counts[2] += (correct & ~revised).sum()
        counts[3] += ((original[:, 1] == changed[:, 1]) & revised).sum()
        counts[4] += (correct & (changed[:, 1] == target[:, 1]) & revised).sum()
    revised, correct_revised, correct_unchanged, stable, both = counts.tolist()
    return {"revised": revised, "accuracy_revised": correct_revised / max(1, revised),
            "accuracy_no_revision": correct_unchanged / max(1, len(heldout.labels) - revised),
            "ignores_stale": stable / max(1, revised),
            "both_correct_after_stale_change": both / max(1, revised)}

def timed_forward(model, tokens):
    cuda = tokens.device.type == "cuda"
    times = []
    for iteration in range(15):
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        model(tokens)
        if cuda:
            torch.cuda.synchronize()
        if iteration >= 5:
            times.append(time.perf_counter() - start)
    return 1000 * statistics.median(times)


def knockouts(model, heldout, batch_size, layout):
    lanes = model.cfg.lanes - 1
    full = heldout.tokens.new_ones(lanes, dtype=model.tok_emb.weight.dtype)
    masks = {"all_updates": full}
    for kind in ("attn", "delta", "conv", "diag", "mlp"):
        def has_kind(ops):
            return any((op[0] if isinstance(op, tuple) else op) == kind for op in ops)
        selected = torch.tensor([has_kind(ops) for ops in model.cfg.types], device=full.device)
        if selected.any():
            masks[f"without_{kind}"] = full.masked_fill(selected, 0)
    if model.cfg.zoo:
        automatic = model.hard_gate()
        masks["automatic"] = automatic
        ranked = model.log_alpha.argsort(descending=True)
        masks["top_half"] = torch.zeros_like(full).scatter_(0, ranked[:lanes // 2], 1.)
        rng = torch.Generator().manual_seed(932)
        for name, count in (("equal", int(automatic.sum())), ("half", lanes // 2)):
            if 0 < count < lanes:
                for trial in range(3):
                    chosen = torch.randperm(lanes, generator=rng)[:count].to(full.device)
                    masks[f"random_{name}_{trial}"] = torch.zeros_like(full).scatter_(0, chosen, 1.)
    result = {}
    try:
        for name, mask in masks.items():
            model.lane_override = mask
            result[name] = dict(active=int(mask.sum()), **evaluate(
                model, heldout.tokens, heldout.labels, batch_size, layout))
        benchmark_masks = {"pruning": "automatic" if model.cfg.zoo else "without_delta"}
        if model.cfg.zoo:
            benchmark_masks["pruning_top_half"] = "top_half"
        sample = heldout.tokens[:batch_size]
        for name, candidate in benchmark_masks.items():
            selected = masks[candidate]
            model.lane_override = selected
            slim = specialize_for_mask(model, selected)
            error = (slim(sample)[0][-1] - model(sample)[0][-1]).abs().max().item()
            if error >= 1e-5:
                raise RuntimeError(f"operator pruning changed logits by {error} for {candidate}")
            result[name] = dict(active=int(selected.sum()), max_logit_error=error,
                                dense_ms=timed_forward(model, sample),
                                pruned_ms=timed_forward(slim, sample))
    finally:
        model.lane_override = None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", choices=tuple(CONFIGS), nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--eval-n", type=int, default=512)
    parser.add_argument("--eval-every", type=int, default=55)
    parser.add_argument("--params", type=int, default=132_000)
    parser.add_argument("--hidden", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--shuffle", action="store_true")
    layout_arg = parser.add_mutually_exclusive_group()
    layout_arg.add_argument("--long", action="store_true", help="Use the length-72 stress task")
    layout_arg.add_argument("--overwrite", action="store_true", help="Sometimes replace old values for the same address")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.eval_n, args.eval_every) < 1:
        parser.error("steps, batch, eval-n, and eval-every must be positive")
    torch.set_num_threads(2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    layout = LONG if args.long else OVERWRITE if args.overwrite else SHORT
    task = Gate0(layout=layout)
    sample = task.heldout(2).tokens

    def builder(variant, task, target):
        return build(variant, task, target, args.hidden)

    costs = {name: macs_per_token(builder(name, task, args.params)[0], sample) for name in args.variants}
    min_budget = args.steps * min(costs.values())
    for name in args.variants:
        budget_step = int(min_budget / costs[name])
        results.append(run(args, name, costs[name], budget_step, builder, layout, diagnostics))
        pending = args.out.with_suffix(".tmp")
        pending.write_text(json.dumps(results, indent=2) + "\n")
        pending.replace(args.out)
    if args.shuffle and not all(row["control_pass"] for row in results):
        raise SystemExit("random-label control failed")


if __name__ == "__main__":
    main()
