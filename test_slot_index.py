import pytest
import torch

from depth_task import freeze_facts
from slot_index import AddressWorld, evaluate, train_indexer, train_writers
from slot_task import SlotTask


torch.set_num_threads(2)


@pytest.fixture(scope="module")
def selector():
    return train_indexer(torch.device("cpu"), 0)


def test_catalog_is_fixed_and_held_out_combinations_are_disjoint():
    data = AddressWorld(1, "cpu").sample((11, 13), 0.25, held=True)
    assert torch.equal(data.coarse_keys[:, :1].expand_as(data.coarse_keys), data.coarse_keys)
    assert torch.equal(data.fine_keys[:, :1].expand_as(data.fine_keys), data.fine_keys)
    assert ((data.coarse_keys + data.fine_keys) % 2 == 1).all()


@pytest.mark.parametrize("rate", [0., 0.25, 1.])
def test_guard_matches_refresh_and_skips_unneeded_scans(selector, rate):
    model, thresholds = selector
    data = AddressWorld(832, "cpu").sample((128, 13), rate, held=True)
    refresh, scanned, _ = model.select(data, "refresh")
    guard, selective, covered = model.select(data, "guard", thresholds["guard"])
    safe, rescanned, _ = model.select(data, "guard-conservative", thresholds["guard-conservative"])
    reuse, skipped, kept = model.select(data, "reuse")
    assert torch.equal(refresh, data.target)
    assert torch.equal(guard, torch.where(selective, refresh, reuse))
    assert torch.equal(safe, torch.where(rescanned, refresh, reuse))
    assert (safe == refresh).float().mean() >= (guard == refresh).float().mean()
    assert (guard == refresh).float().mean() > 0.95
    assert torch.equal(covered, selective | kept)
    assert torch.equal(kept, ~data.shifted)
    assert (reuse[~data.shifted] == data.target[~data.shifted]).all()
    assert scanned.all() and not skipped.any()
    if rate < 1.0:
        assert not rescanned.all()


def test_routing_reuses_protected_and_edited_values(selector):
    indexer, thresholds = selector
    device = torch.device("cpu")
    world, _ = freeze_facts(0)
    models = train_writers(world, 0, device)
    program = SlotTask(world, packed=True).heldout(256, 12)
    reference = evaluate(indexer, models, program, world, device, 0.25, 0.0, "refresh", 2)
    guarded = evaluate(indexer, models, program, world, device, 0.25,
                       thresholds["guard-conservative"], "guard-conservative", 2)
    assert all(row["paired"] == 1.0 for row in reference["writers"].values())
    assert all(row["paired"] > 0.98 for row in guarded["writers"].values())
    assert guarded["second_scans"] < 0.5
