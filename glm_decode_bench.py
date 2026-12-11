"""Measure second-pass decode on an artificial history with known addresses and versions."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F


NAMES = ("dense-fresh", "dense-shared", "local", "reuse-old", "refresh-old",
         "reuse-hybrid", "refresh-hybrid", "guard-hybrid", "preplanned-hybrid")


def shortlist(query, keys, count):
    return torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1).topk(count, dim=-1).indices


def chosen(keys, ids):
    return keys.gather(1, ids[..., None].expand(-1, -1, keys.size(-1)))


def sdpa(query, keys, values):
    return F.scaled_dot_product_attention(query[:, None, None], keys[:, None], values[:, None])[:, 0, 0]


def setup(length, batch, k, window, shift_fraction, seed, device):
    rng = torch.Generator(device=device).manual_seed(seed + length)
    rank, width = 16, 64
    bank = F.normalize(torch.randn(batch, length, rank, device=device, generator=rng), dim=-1)
    rows = torch.arange(batch, device=device)
    first = torch.randint(length, (batch,), device=device, generator=rng)
    # Include enough targets in the local window to score rewritten values.
    is_local = rows % 4 == 0
    first = torch.where(is_local, length - window + first % window, first)
    shifts = rows < round(shift_fraction * batch)
    far_alternative = (first + length // 2) % (length - window)
    near_alternative = length - window + (first - length + window + 1) % window
    alternate = torch.where(is_local, near_alternative, far_alternative)
    second = torch.where(shifts, alternate, first)
    query1, query2 = bank[rows, first], bank[rows, second]
    old_ids = shortlist(query1, bank, k)
    old_keys = F.pad(24 * bank, (0, width - rank))
    cur_query = F.pad(24 * query2, (0, width - rank))
    # A recent record can change its value. The fresh version is distinguishable in the key.
    raw_target = torch.randint(4, (batch, length), device=device, generator=rng)
    raw_fresh = raw_target.clone()
    raw_fresh[:, -window:] = (raw_fresh[:, -window:] + 1) % 4
    old_values = F.pad(F.one_hot(raw_target, 4).float(), (0, width - 4))
    new_values = F.pad(F.one_hot(raw_fresh, 4).float(), (0, width - 4))
    local_k = 1.22 * old_keys[:, -window:]
    local_v = new_values[:, -window:]
    new_keys = torch.cat((old_keys[:, :-window], local_k), dim=1)
    truth = raw_fresh[rows, second]

    def plan_refresh():
        return ((1 - (query1 * query2).sum(-1)) > 0.1).nonzero().flatten()

    preplanned = plan_refresh()

    def run(name, metrics=True):
        scans = 0
        if name == "dense-fresh":
            prediction = sdpa(cur_query, new_keys, new_values)
            hits = torch.ones_like(shifts) if metrics else None
            count_second = length
        elif name == "dense-shared":
            prediction = sdpa(cur_query, old_keys, old_values)
            hits = torch.ones_like(shifts) if metrics else None
            count_second = 0
        elif name == "local":
            prediction = sdpa(cur_query, local_k, local_v)
            hits = (second >= length - window) if metrics else None
            count_second = window
        else:
            if name.startswith("refresh"):
                ids = shortlist(query2, bank, k)
                scans = batch
            elif name.startswith(("guard", "preplanned")):
                rerank_rows = preplanned if name.startswith("preplanned") else plan_refresh()
                moved = shortlist(query2[rerank_rows], bank[rerank_rows], k)
                ids = old_ids.index_copy(0, rerank_rows, moved)
                scans = len(rerank_rows)
            else:
                ids = old_ids
            keys, values = chosen(old_keys, ids), chosen(old_values, ids)
            hits = (ids == second[:, None]).any(1) if metrics else None
            count_second = 0
            if name.endswith("hybrid"):
                keys = torch.cat((keys, local_k), dim=1)
                values = torch.cat((values, local_v), dim=1)
                if metrics:
                    hits |= second >= length - window
                count_second = window
            prediction = sdpa(cur_query, keys, values)
        if not metrics:
            return prediction
        return prediction[:, :4].argmax(-1), hits, scans, count_second * 2 * width * 4

    return run, truth


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, nargs="+", default=[256, 2048, 8192])
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--window", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repetitions", type=int, default=18)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    results = dict(config={**vars(args), "out": str(args.out)}, rows=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for length in args.length:
            if max(args.k, args.window * 2) >= length:
                parser.error("history must exceed the selection size and two local windows")
            for fraction in (0., 0.25, 1.):
                run, truth = setup(length, args.batch, args.k, args.window, fraction, args.seed, device)
                for name in NAMES:
                    prediction, recall, scans, extra_bytes = run(name)
                    stats = dict(length=length, shift_fraction=fraction, method=name,
                                 accuracy=float((prediction == truth).float().mean()),
                                 address_coverage=float(recall.float().mean()),
                                 scan_fraction=scans / args.batch, extra_kv_bytes_per_example=extra_bytes)
                    values = []
                    if fraction == 0.25:
                        for _ in range(4):
                            run(name)
                        for _ in range(5):
                            sync(device)
                            start = perf_counter()
                            for _ in range(args.repetitions):
                                run(name, metrics=False)
                            sync(device)
                            values.append(1000 * (perf_counter() - start) / args.repetitions)
                    if values:
                        stats["ms"] = median(values)
                        print(length, name, f"{stats['ms']:.3f}ms",
                              f"acc={stats['accuracy']:.3f}", flush=True)
                    results["rows"].append(stats)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
