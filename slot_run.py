"""Short one-seed fixed-memory comparisons on CPU or CUDA."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from depth_task import ENTITIES, complete, freeze_facts
from slot_memory import MODES, SlotMemory
from packed_slot_memory import PACKED_MODES, PackedSlotMemory
from slot_task import SLOTS, SlotTask, counterfactual, latest_position
from train import parameter_count


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def predict(model, program, inverse, values=None, **routing):
    if values is None:
        values = program.values
    output = []
    for tags, values, query, op in zip(program.tags.split(192), values.split(192),
                                       program.query_tag.split(192), program.final_op.split(192)):
        logits = model(tags, values, query, **routing)
        output.append(complete(logits, op, inverse).argmax(-1))
    return torch.cat(output)


@torch.inference_mode()
def evaluate(model, program, inverse, world, labels=None, diagnostics=False):
    model.eval()
    answer = predict(model, program, inverse)
    target = program.target if labels is None else labels
    correct = answer == target

    def measure(mask):
        return dict(all=float(mask.float().mean()), edited=float(mask[program.edited].float().mean()),
                    protected=float(mask[~program.edited].float().mean()))

    result = measure(correct)
    if diagnostics:
        values, expected = counterfactual(program, world)
        paired = correct & (predict(model, program, inverse, values=values) == expected)
        result["paired"] = measure(paired)
        if model.address is not None:
            result["exact_read"] = measure(predict(model, program, inverse, force_read=True) == target)
            result["exact_read_write"] = measure(
                predict(model, program, inverse, force_read=True, force_write=True) == target)
            hard = predict(model, program, inverse, hard_write=True) == target
            hard_after = predict(model, program, inverse, values=values, hard_write=True) == expected
            result["hard_write"] = measure(hard)
            result["hard_write_paired"] = measure(hard & hard_after)
            result["hard_read"] = measure(predict(model, program, inverse, hard_read=True) == target)
    return result


@torch.inference_mode()
def oracle_bounds(program):
    rows = torch.arange(len(program.tags), device=program.tags.device)
    answer_position = latest_position(program.tags, program.query_tag)
    assert torch.equal(program.values[rows, answer_position], program.intermediate)
    present = latest_position(program.tags[:, -SLOTS:], program.query_tag) >= 0
    preserved = {"all": float(present.float().mean()),
                 "edited": float(present[program.edited].float().mean()),
                 "protected": float(present[~program.edited].float().mean())}
    return {"retained": preserved, "fifo_expected": {k: v + (1 - v) / ENTITIES for k, v in preserved.items()},
            "keyed_replace": 1.0}


def train(args, mode, width, train_sets, eval_sets, world, inverse, random_targets):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = (PackedSlotMemory if args.packed else SlotMemory)(mode, width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), fused=device.type == "cuda")
    generator = torch.Generator(device=device).manual_seed(3051)
    curves = []
    start = perf_counter()
    period = start
    seconds = 0.0
    for step in range(args.steps + 1):
        if step:
            model.train()
            chunk_index, shape_index = divmod(step - 1, len(train_sets))
            train_set = train_sets[shape_index]
            batch = slice(chunk_index * args.batch, (chunk_index + 1) * args.batch)
            tags, values, query, op = (field[batch] for field in train_set[:4])
            labels = train_set[4][batch]
            if args.shuffle:
                labels = torch.randint(ENTITIES, labels.shape, device=device, generator=generator)
            opt.param_groups[0]["lr"] = args.lr * min(step / 12, 1.0) * (
                0.25 + 0.75 * (1 + math.cos(math.pi * step / args.steps)) / 2)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(complete(model(tags, values, query), op, inverse), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if step in (0, args.steps) or step % args.eval_every == 0:
            sync(device)
            seconds += perf_counter() - period
            curve = {str(writes): evaluate(model, sample, inverse, world, random_targets.get(writes),
                                          diagnostics=step == args.steps and not args.shuffle)
                     for writes, sample in eval_sets.items()}
            curves.append(dict(step=step, train_seconds=seconds, scores=curve))
            print(mode, width, step, " ".join(f"{k}={v['all']:.3f}" for k, v in curve.items()),
                  f"{seconds:.2f}s", flush=True)
            sync(device)
            period = perf_counter()
    calibration = {}
    if not args.shuffle and not args.packed:
        with torch.inference_mode():
            if hasattr(model, "gate"):
                values = torch.arange(ENTITIES, device=device)
                calibration["update_gain_mean"] = model.gate(model.value(values)).sigmoid().mean().item()
            if hasattr(model, "old_scale"):
                calibration["old_coefficient_mean"] = model.old_scale.mean().item()
                calibration["old_coefficient_abs_error_from_minus_one"] = (model.old_scale + 1).abs().mean().item()
            if model.address is not None:
                sample = eval_sets[max(eval_sets)]
                keys = sample.tags[:, :SLOTS]
                writes = sample.tags[:, SLOTS:]
                weight = model.weights(keys, writes, writing=True)
                match = (keys[:, None] == writes[:, :, None]).to(weight.dtype)
                calibration["matching_write_mass"] = (weight * match).sum(-1).mean().item()
                calibration["top1_write_hit"] = (weight.argmax(-1) == match.argmax(-1)).float().mean().item()
    return model, dict(mode=mode, width=width, params=parameter_count(model), seed=args.seed,
                       wall_seconds=perf_counter()-start, curve=curves, calibration=calibration)


@torch.inference_mode()
def benchmark(mode, model, sample, batch, device):
    model.eval()
    tensors = sample.tags[:batch], sample.values[:batch], sample.query_tag[:batch]
    reference = model(*tensors, streaming=True)
    actual = model(*tensors)
    torch.testing.assert_close(reference, actual, atol=3e-5, rtol=3e-5)
    errors = float((reference - actual).abs().max())
    paths = {True: [], False: []}
    for trial in range(17):
        for streaming in (bool(trial % 2), not bool(trial % 2)):
            sync(device)
            start = perf_counter()
            for _ in range(5):
                model(*tensors, streaming=streaming)
            sync(device)
            elapsed = (perf_counter() - start) / 5
            if trial >= 4:
                paths[streaming].append(1000 * elapsed)
    return dict(mode=mode, streaming_ms=median(paths[True]), vectorized_ms=median(paths[False]),
                max_logit_difference=errors, batch=batch, records=sample.tags.size(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", nargs="+", choices=(*MODES, *PACKED_MODES))
    parser.add_argument("--width", type=int, nargs="+", default=[32])
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--eval-every", type=int, default=60)
    parser.add_argument("--eval-n", type=int, default=1024)
    parser.add_argument("--eval-writes", type=int, nargs="+", default=[3, 7, 12])
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--packed", action="store_true", help="Two tagged fields per physical slot")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    choices = PACKED_MODES if args.packed else MODES
    args.mode = choices if args.mode is None else args.mode
    if any(mode not in choices for mode in args.mode):
        parser.error("write policy does not match the selected memory layout")
    if args.packed and any(width % 2 or width < 2 for width in args.width):
        parser.error("packed slot widths must be positive multiples of two")
    if min(args.steps, args.batch, args.eval_n, args.eval_every, *args.width) <= 0:
        parser.error("steps, batch, eval sizes, and slot widths must be positive")
    if min(args.eval_writes) < 2 or len(set(args.eval_writes)) != len(args.eval_writes):
        parser.error("evaluation write counts must be unique and at least two")
    torch.set_num_threads(2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    world, fact_steps = freeze_facts(args.seed)
    task = SlotTask(world, args.seed, device, packed=args.packed)
    train_sets = []
    for n in (2, 3, 4):
        data = task.sample(math.ceil(args.steps / 3) * args.batch, n)
        train_sets.append((data.tags, data.values, data.query_tag, data.final_op, data.target))
    eval_sets = {writes: task.heldout(args.eval_n, writes) for writes in args.eval_writes}
    generator = torch.Generator(device=device).manual_seed(6820)
    random_targets = {n: torch.randint(ENTITIES, p.target.shape, device=device, generator=generator)
                      for n, p in eval_sets.items()} if args.shuffle else {}
    world = world.to(device)
    inverse = world.argsort(-1)
    results = dict(config={**vars(args), "out": str(args.out)}, fact_steps=fact_steps,
                   facts_correct=int(world.numel()), oracle={n: oracle_bounds(p) for n, p in eval_sets.items()},
                   rows=[], speed=[])
    for width in args.width:
        for mode in args.mode:
            model, output = train(args, mode, width, train_sets, eval_sets, world, inverse, random_targets)
            results["rows"].append(output)
            if args.benchmark and mode in ("fifo", "replace", "correct", "learned-correct", "replace-field", "correct-field"):
                results["speed"].append(benchmark(mode, model, eval_sets[max(eval_sets)], args.batch, device) | {"width": width})
            staged = args.out.with_suffix(".tmp")
            staged.write_text(json.dumps(results, indent=2) + "\n")
            staged.replace(args.out)
    if args.shuffle:
        chance = 1 / ENTITIES
        band = 3 * math.sqrt(chance * (1 - chance) / args.eval_n)
        assert all(abs(scores["all"] - chance) <= band for row in results["rows"]
                   for scores in row["curve"][-1]["scores"].values()), "random-label control failed"


if __name__ == "__main__":
    main()
