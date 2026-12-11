"""Train and time a short one-seed comparison on the branch-revision task."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from depth_bank import B1_VARIANTS, MAIN_VARIANTS, CompactB1, DepthLanes, SPECS, VARIANTS, build, vectorize_b1
from depth_task import ENTITIES, LENGTH, PAD, VOCAB, RevisionTask, complete, counterfactual, freeze_facts
from train import macs_per_token, parameter_count


def construct(variant, target, tag_access=False, relative_age=0.0):
    base = parameter_count(build(variant, 16, tag_access, relative_age))
    slope = parameter_count(build(variant, 17, tag_access, relative_age)) - base
    hidden = max(16, 16 + round((target - base) / slope))
    return build(variant, hidden, tag_access, relative_age), hidden


def predict(model, tokens, ops, inverse, batch=192):
    return torch.cat([complete(model(x), op, inverse).argmax(-1)
                      for x, op in zip(tokens.split(batch), ops.split(batch))])


@torch.inference_mode()
def evaluate(model, program, world, inverse, labels=None, interventions=False):
    model.eval()
    labels = program.target if labels is None else labels
    answer = predict(model, program.tokens, program.final_op, inverse)
    correct = answer == labels
    edited = program.chooses_edit

    def rate(mask, group):
        return float(mask[group].float().mean())

    result = {"all": float(correct.float().mean()), "edited": rate(correct, edited),
              "protected": rate(correct, ~edited)}
    if interventions:
        changed, expected = counterfactual(program, world)
        answer_changed = predict(model, changed, program.final_op, inverse)
        both_correct = correct & (answer_changed == expected)
        result["edited_pair"] = rate(both_correct, edited)
        result["protected_pair"] = rate(both_correct, ~edited)
    return result


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def speed_probe(device, batch):
    torch.manual_seed(3)
    tokens = torch.randint(VOCAB, (batch, LENGTH), device=device)
    old = CompactB1(64, vectorized=False).to(device).eval()
    packed = deepcopy(old)
    vectorize_b1(packed.inner)
    cached = DepthLanes(SPECS["four-add-loop"], 210, cached=True).to(device).eval()
    uncached = DepthLanes(SPECS["four-add-loop"], 210, cached=False).to(device).eval()
    uncached.load_state_dict(cached.state_dict())

    def compare(reference, replacement):
        a, b = reference(tokens), replacement(tokens)
        error = float((a - b).abs().max())
        torch.testing.assert_close(a, b, atol=3e-6, rtol=1e-5)
        before, after = [], []
        for i in range(35):
            for index, net in enumerate((reference, replacement) if i % 2 == 0 else (replacement, reference)):
                synchronize(device)
                start = perf_counter()
                net(tokens)
                synchronize(device)
                if i >= 5:
                    (before if (index + i) % 2 == 0 else after).append(1000 * (perf_counter() - start))
        return {"reference_ms": median(before), "packed_ms": median(after), "max_diff": error}

    return {"b1": compare(old, packed), "depth_bank": compare(uncached, cached), "batch": batch}



@torch.inference_mode()
def b1_address_probe(model, program, inverse):
    """Remove query-to-record attention edges with all trained weights fixed."""
    sample = program.tokens[:192]
    tags = sample // (ENTITIES + 1)
    same = tags == tags[:, -1:]
    same[:, -1] = False
    wrong = (tags != tags[:, -1:]) & (sample != PAD)
    wrong[:, -1] = False
    # For each row, remove the same number of wrong-tag edges as a control.
    positions = torch.arange(sample.size(1), device=sample.device)
    order = torch.where(wrong, positions, -1).argsort(dim=1, descending=True)
    remove_wrong = torch.zeros_like(wrong).scatter(
        1, order, positions[None, :] < same.sum(dim=1, keepdim=True))
    inverse_for_sample = inverse[program.final_op[:len(sample)]]

    def accuracy(output):
        predicted = output.gather(1, inverse_for_sample).argmax(1)
        return float((predicted == program.target[:len(sample)]).float().mean())

    model.eval()
    results = {"reference": accuracy(model(sample))}
    for name, mask in (("drop_matching_edges", same), ("drop_wrong_edges", remove_wrong)):
        def edit_query(attn, inputs, output):
            x = inputs[0]
            q, k, v = attn.qkv(x).unflatten(-1, (3, attn.h, attn.dh)).unbind(2)
            scores = torch.einsum("bhd,bthd->bht", q[:, -1], k) / math.sqrt(attn.dh)
            weights = scores.masked_fill(mask[:, None], -torch.inf).softmax(-1)
            query_value = torch.einsum("bht,bthd->bhd", weights, v).flatten(1)
            return torch.cat((output[:, :-1], attn.proj(query_value)[:, None]), dim=1)

        handlers = [layer.attn.register_forward_hook(edit_query)
                    for block in model.inner.core for layer in block]
        try:
            results[name] = accuracy(model(sample))
        finally:
            for handler in handlers:
                handler.remove()
    return results

def run(args, variant, costs, cap, arrays, test_sets, world, inverse, shuffle_targets):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model, hidden = construct(variant, args.params, args.tag_access, args.relative_age)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), fused=device.type == "cuda")
    print(f"{variant} {parameter_count(model)} params hidden={hidden} MAC/token={costs:,.0f}", flush=True)
    data_tokens, ops, targets = arrays
    if args.shuffle:
        labels_rng = torch.Generator(device=device).manual_seed(514)
        targets = torch.randint(ENTITIES, targets.shape, device=device, generator=labels_rng)
    points = {}
    train_seconds = 0.0
    synchronize(device)
    since = perf_counter()
    start = since
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(args.steps + 1):
        if step:
            model.train()
            batch = slice((step - 1) * args.batch, step * args.batch)
            opt.param_groups[0]["lr"] = args.lr * min(step / 12, 1.0) * (
                0.2 + 0.8 * (1 + math.cos(math.pi * step / args.steps)) / 2)
            opt.zero_grad(set_to_none=True)
            output = complete(model(data_tokens[batch]), ops[batch], inverse)
            F.cross_entropy(output, targets[batch]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if step in (0, cap, args.steps) or step % args.eval_every == 0:
            synchronize(device)
            train_seconds += perf_counter() - since
            results = {key: evaluate(model, sample, world, inverse,
                                     None if not args.shuffle else shuffle_targets[key],
                                     step == args.steps and not args.shuffle)
                       for key, sample in test_sets.items()}
            points[step] = dict(train_seconds=train_seconds, **results)
            print(variant, step, " ".join(f"{k}={v['all']:.3f}" for k, v in results.items()),
                  f"{train_seconds:.2f}s", flush=True)
            synchronize(device)
            since = perf_counter()
    rollback = None
    if not args.shuffle and hasattr(model, "tape") and model.tape.feedback != "none":
        # A causal ablation after training, with the same model and the same fresh records.
        feedback = model.tape.feedback
        model.tape.feedback = "none"
        try:
            rollback = {key: evaluate(model, test_sets[key], world, inverse, interventions=True)
                        for key in ("held", "stress")}
        finally:
            model.tape.feedback = feedback
    address_probe = b1_address_probe(model, test_sets["held"], inverse) if (
        not args.shuffle and variant in ("B1-compact", "B1-plain", "B1-R1", "B1-plain-R1")) else None
    return dict(variant=variant, steps=args.steps, seed=args.seed, batch=args.batch,
                params=parameter_count(model), hidden=hidden, macs_per_token=costs, budget_step=cap,
                peak_mib=(torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None),
                wall_seconds=perf_counter() - start, shuffle=args.shuffle, rollback=rollback, address_probe=address_probe, curve=points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", nargs="+", choices=VARIANTS, default=MAIN_VARIANTS)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--eval-every", type=int, default=60)
    parser.add_argument("--eval-n", type=int, default=768)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--params", type=int, default=440_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--time-bank", action="store_true")
    parser.add_argument("--tag-access", action="store_true", help="Allow attention only to equal tags")
    parser.add_argument("--relative-age", type=float, default=0.0, help="Linear recency bias among equal tags")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.steps, args.eval_n, args.eval_every, args.batch) <= 0:
        parser.error("steps, evaluation size, interval and batch must be positive")
    if args.relative_age < 0 or (args.relative_age and not args.tag_access):
        parser.error("a nonnegative recency bias requires --tag-access")
    if args.tag_access and any(v in B1_VARIANTS for v in args.variant):
        parser.error("tag access is a diagnostic for the lanes")
    torch.set_num_threads(2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    world, fact_steps = freeze_facts(args.seed)
    task = RevisionTask(world, args.seed, device)
    training = task.sample(args.steps * args.batch)
    arrays = (training.tokens, training.final_op, training.target)
    test = {
        "seen": task.heldout(args.eval_n, 3, held=False),
        "held": task.heldout(args.eval_n, 3),
        "stress": task.heldout(args.eval_n, 7),
    }
    world = world.to(device)
    inverse = world.argsort(-1)
    generator = torch.Generator(device=device).manual_seed(91748)
    shuffle = {k: torch.randint(ENTITIES, sample.target.shape, device=device, generator=generator)
               for k, sample in test.items()} if args.shuffle else {}
    costs = {v: macs_per_token(construct(v, args.params, args.tag_access, args.relative_age)[0], test["held"].tokens[:2].cpu())
             for v in args.variant}
    min_cost = min(costs.values())
    result = {"config": {**vars(args), "out": str(args.out)}, "fact_steps": fact_steps,
              "facts_correct": int(world.numel()), "common_macs": min_cost * LENGTH * args.steps * args.batch,
              "results": []}
    if args.time_bank:
        result["speed"] = speed_probe(device, args.batch)
        print("speed", result["speed"], flush=True)
    for name in args.variant:
        cap = min(args.steps, math.floor(args.steps * min_cost / costs[name] + 1e-9))
        result["results"].append(run(args, name, costs[name], cap, arrays, test, world, inverse, shuffle))
        stage = args.out.with_suffix(".tmp")
        stage.write_text(json.dumps(result, indent=2) + "\n")
        stage.replace(args.out)
    if args.shuffle:
        chance = 1 / ENTITIES
        band = 3 * math.sqrt(chance * (1 - chance) / args.eval_n)
        assert all(abs(row["curve"][args.steps][key]["all"] - chance) <= band
                   for row in result["results"] for key in test), "random-label control failed"


if __name__ == "__main__":
    main()
