"""A small GLM-inspired two-pass address test on top of bounded slot memory."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from depth_task import ENTITIES, complete, freeze_facts
from packed_slot_memory import PackedSlotMemory
from slot_task import PACKED_KEYS, SLOTS, SlotTask, counterfactual


CLUES = 8
ALIASES = 3


@dataclass(frozen=True)
class Clues:
    coarse_keys: torch.Tensor
    fine_keys: torch.Tensor
    early: torch.Tensor
    late: torch.Tensor
    fine: torch.Tensor
    shifted: torch.Tensor
    target: torch.Tensor


class AddressWorld:
    def __init__(self, seed, device):
        generator = torch.Generator().manual_seed(735)
        self.coarse_cipher = torch.randperm(CLUES * ALIASES, generator=generator).view(CLUES, ALIASES)
        self.fine_cipher = torch.randperm(CLUES * ALIASES, generator=generator).view(CLUES, ALIASES)
        self.rng = torch.Generator().manual_seed(seed)
        self.device = device

    def sample(self, shape, shift_rate, held=False, targets=None):
        rng = self.rng
        shape = tuple(shape)

        def draw(upper, *dims):
            return torch.randint(upper, dims, generator=rng)

        bank_shape = (*shape[:-1], 1) if len(shape) > 1 else shape
        parity = draw(2, *bank_shape)
        # A 2×2 set of keys, with a held-out pairing of coarse and fine attributes.
        c = 2 * torch.rand(*bank_shape, CLUES // 2, generator=rng).argsort(-1)[..., :2] + parity[..., None]
        f = 2 * torch.rand(*bank_shape, CLUES // 2, generator=rng).argsort(-1)[..., :2] + (parity ^ int(held))[..., None]
        coarse = c.repeat_interleave(2, dim=-1)
        fine = f.repeat(*([1] * len(shape)), 2)
        order = torch.rand(*bank_shape, SLOTS, generator=rng).argsort(-1)
        coarse = coarse.gather(-1, order).expand(*shape, SLOTS)
        fine = fine.gather(-1, order).expand(*shape, SLOTS)
        target = draw(SLOTS, *shape) if targets is None else targets.cpu()
        true_coarse = coarse.gather(-1, target[..., None]).squeeze(-1)
        true_fine = fine.gather(-1, target[..., None]).squeeze(-1)
        other_coarse = torch.where(c[..., 0] == true_coarse, c[..., 1], c[..., 0])
        shifted = torch.rand(shape, generator=rng) < shift_rate
        initial = torch.where(shifted, other_coarse, true_coarse)
        early = self.coarse_cipher[initial, draw(ALIASES, *shape)]
        late = self.coarse_cipher[true_coarse, draw(ALIASES, *shape)]
        fine_alias = self.fine_cipher[true_fine, draw(ALIASES, *shape)]
        return Clues(*(x.to(self.device) for x in (coarse, fine, early, late, fine_alias, shifted, target)))


class Indexer(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.coarse_key = nn.Embedding(CLUES, width)
        self.fine_key = nn.Embedding(CLUES, width)
        self.coarse_alias = nn.Embedding(CLUES * ALIASES, width)
        self.fine_alias = nn.Embedding(CLUES * ALIASES, width)

    def coarse_query(self, alias):
        return F.normalize(self.coarse_alias(alias), dim=-1)

    def coarse(self, query, keys):
        return 6 * torch.einsum("...d,...sd->...s", query, F.normalize(self.coarse_key(keys), dim=-1))

    def fine(self, alias, keys):
        return 6 * torch.einsum("...d,...sd->...s", F.normalize(self.fine_alias(alias), dim=-1),
                                F.normalize(self.fine_key(keys), dim=-1))

    def disagreement(self, clues):
        early, late = self.coarse_query(clues.early), self.coarse_query(clues.late)
        return 1 - (early * late).sum(-1)

    def shortlist(self, clues, mode, threshold=0.2, k=2):
        early = self.coarse_query(clues.early)
        kept = self.coarse(early, clues.coarse_keys).topk(k, dim=-1).indices
        if mode == "reuse":
            return kept, torch.zeros_like(clues.shifted)
        late = self.coarse_query(clues.late)
        if mode == "refresh":
            shortlist = self.coarse(late, clues.coarse_keys).topk(k, dim=-1).indices
            return shortlist, torch.ones_like(clues.shifted)
        if mode not in ("guard", "guard-conservative"):
            raise ValueError(mode)
        moved = (1 - (early * late).sum(-1)) > threshold
        flat_late = late.flatten(0, -2)
        flat_keys = clues.coarse_keys.reshape(-1, SLOTS)
        refresh_rows = moved.flatten().nonzero().flatten()
        reranked = self.coarse(flat_late[refresh_rows], flat_keys[refresh_rows]).topk(k, dim=-1).indices
        ids = kept.reshape(-1, k).index_copy(0, refresh_rows, reranked).reshape_as(kept)
        return ids, moved

    def select(self, clues, mode, threshold=0.2, k=2):
        ids, refreshed = self.shortlist(clues, mode, threshold, k)
        fine_keys = clues.fine_keys.gather(-1, ids)
        best = self.fine(clues.fine, fine_keys).argmax(-1, keepdim=True)
        selected = ids.gather(-1, best).squeeze(-1)
        covered = (ids == clues.target[..., None]).any(-1)
        return selected, refreshed, covered


def train_indexer(device, seed):
    torch.manual_seed(seed)
    model = Indexer().to(device)
    world = AddressWorld(seed, device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.025)
    for _ in range(170):
        clues = world.sample((192,), 0.35)
        early, late = model.coarse_query(clues.early), model.coarse_query(clues.late)
        scores = model.coarse(late, clues.coarse_keys)
        group = clues.coarse_keys.gather(1, clues.target[:, None])
        true_group = clues.coarse_keys == group
        current = scores.logsumexp(-1) - scores.masked_fill(~true_group, -torch.inf).logsumexp(-1)
        # Early alias identities are also known in this controlled synthetic experiment.
        other = ~true_group
        first_group = torch.where(clues.shifted[:, None], other, true_group)
        first = model.coarse(early, clues.coarse_keys)
        early_loss = first.logsumexp(-1) - first.masked_fill(~first_group, -torch.inf).logsumexp(-1)
        full = scores + model.fine(clues.fine, clues.fine_keys)
        loss = F.cross_entropy(full, clues.target) + 0.25 * (current + early_loss).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.inference_mode():
        data = AddressWorld(314, device).sample((2048,), 0.5)
        thresholds = torch.linspace(0.04, 1.50, 50, device=device)
        disagree = model.disagreement(data)
        errors = ((disagree[:, None] > thresholds) != data.shifted[:, None]).sum(0)
        # Take the largest margin inside the set of equally good validation thresholds.
        best = thresholds[errors == errors.min()]
        balanced = best.mean().item()
        # Missing an address change can corrupt the bank. Leave a margin below
        # the smallest observed change on validation, even if it costs a rescan.
        conservative = max(0.0, 0.95 * disagree[data.shifted].amin().item())
    return model.eval(), {"guard": balanced, "guard-conservative": conservative}


def train_writers(world, seed, device):
    models = {}
    inverse = world.to(device).argsort(-1)
    program = SlotTask(world, seed, device=device, packed=True).sample(128 * 90, 3)
    for kind in ("replace-field", "correct-field"):
        torch.manual_seed(seed)
        model = PackedSlotMemory(kind, 32).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.012)
        for batch in range(90):
            row = slice(128 * batch, 128 * (batch + 1))
            prediction = complete(model(program.tags[row], program.values[row], program.query_tag[row]),
                                  program.final_op[row], inverse)
            loss = F.cross_entropy(prediction, program.target[row])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        models[kind] = model.eval()
    return models


@torch.inference_mode()
def evaluate(indexer, writers, program, world, device, shift_rate, threshold, mode, k):
    size = len(program.tags)
    # Initial placement is supplied. Subsequent write and read addresses must be inferred.
    update_target = program.tags[:, PACKED_KEYS:] // 2
    targets = torch.cat((update_target, (program.query_tag // 2).unsqueeze(1)), dim=1)
    data = AddressWorld(621, device).sample(targets.shape, shift_rate, held=True, targets=targets)
    index, refreshed, covered = indexer.select(data, mode, threshold, k)
    selected_tags = 2 * index[:, :-1] + program.tags[:, PACKED_KEYS:] % 2
    routed_tags = torch.cat((program.tags[:, :PACKED_KEYS], selected_tags), dim=1)
    routed_query = 2 * index[:, -1] + program.query_tag % 2
    inverse = world.argsort(-1)
    changed, altered_target = counterfactual(program, world)
    result = {"policy": mode, "k": k, "shift_rate": shift_rate, "keys": size * targets.size(-1),
              "coverage": float(covered.float().mean()),
              "write_address_accuracy": float((index[:, :-1] == targets[:, :-1]).float().mean()),
              "read_address_accuracy": float((index[:, -1] == targets[:, -1]).float().mean()),
              "second_scans": float(refreshed.float().mean()), "writers": {}}

    for kind, model in writers.items():
        correct = complete(model(routed_tags, program.values, routed_query), program.final_op,
                           inverse).argmax(-1) == program.target
        altered = complete(model(routed_tags, changed, routed_query), program.final_op,
                           inverse).argmax(-1) == altered_target
        result["writers"][kind] = {
            "all": float(correct.float().mean()),
            "edited": float(correct[program.edited].float().mean()),
            "protected": float(correct[~program.edited].float().mean()),
            "paired": float((correct & altered).float().mean()),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-n", type=int, default=2048)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    start = perf_counter()
    world, steps = freeze_facts(args.seed)
    indexer, thresholds = train_indexer(device, args.seed)
    writers = train_writers(world, args.seed, device)
    program = SlotTask(world, args.seed, device=device, packed=True).heldout(args.eval_n, 12)
    world = world.to(device)
    rows = []
    for shift_rate in (0.0, 0.25, 1.0):
        for mode in ("reuse", "refresh", "guard", "guard-conservative"):
            rows.append(evaluate(indexer, writers, program, world, device, shift_rate,
                                 thresholds.get(mode, 0.0), mode, k=2))
    rows.append(evaluate(indexer, writers, program, world, device, 0.0, 0.0, "reuse", k=1))
    for row in rows:
        print(row["shift_rate"], row["policy"], row["k"],
              f"coverage={row['coverage']:.3f} scans={row['second_scans']:.3f}",
              f"paired={row['writers']['replace-field']['paired']:.3f}", flush=True)
    data = {"seed": args.seed, "eval_n": args.eval_n, "device": str(device),
            "facts_correct": world.numel(), "fact_steps": steps, "thresholds": thresholds,
            "seconds": perf_counter() - start, "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
