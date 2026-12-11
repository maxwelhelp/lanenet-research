"""Diagnose the long-range second-hop address using a frozen loop checkpoint."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from glm_loop_model import LoopLookup, Shape, local_index
from glm_loop_task import LookupTask


@torch.inference_mode()
def probe(model, records, target, bridge):
    block = model.block
    encoded = model.encode(records)
    candidate, cache = block.first(encoded)
    old_norm = cache[0]
    first, _ = model.damp(encoded, candidate, 0)
    norm = block.norm(first)
    is_destination = (records[:, :, 0] == bridge[:, None]) & (records[:, :, 2] == 1)
    destination = is_destination.long().argmax(dim=-1)
    length = records.size(1)
    local = local_index(length, model.shape.window, records.device)[-1]
    far = destination < local[0]
    result = {}
    for policy in ("reuse-hybrid", "refresh-hybrid", "guard-hybrid"):
        indices = block.shortlist(norm, old_norm, policy, model.shape.k_count)
        covered = (indices[:, -1] == destination[:, None]).any(1)
        # Both interventions change one slot, and only for examples where the
        # requested record is missing from both the selected list and the window.
        missing = far & ~covered
        forced = indices.clone()
        sham = indices.clone()
        occupied = torch.zeros_like(is_destination).scatter_(1, indices[:, -1], True)
        unrelated = ~occupied & ~is_destination & (records[:, :, 2] < 2)
        other = unrelated.long().argmax(1)
        forced[missing, -1, -1] = destination[missing]
        sham[missing, -1, -1] = other[missing]

        def predict(replacement):
            with patch.object(block, "shortlist", return_value=replacement):
                return model(records, cache_policy=policy).argmax(-1) == target

        def accuracy(found, mask):
            return float(found[mask].float().mean()) if mask.any() else None

        actual, restored, placebo = map(predict, (indices, forced, sham))
        result[policy] = {
            "coverage": float((covered | ~far).float().mean()),
            "missing": int(missing.sum()),
            "all": accuracy(actual, torch.ones_like(missing)),
            "missing_original": accuracy(actual, missing),
            "missing_forced": accuracy(restored, missing),
            "missing_sham": accuracy(placebo, missing),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = LoopLookup(Shape(**payload["shape"])).to(device).eval()
    model.load_state_dict(payload["weights"])
    batch = LookupTask(0, device).heldout(1024, 12, seed=1053)
    selected = batch.compose
    result = probe(model, batch.records[selected], batch.target[selected], batch.bridge[selected])
    args.out.write_text(json.dumps({"seed": 0, "count": int(selected.sum()), "rows": result},
                                   indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
