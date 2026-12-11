import pytest
import torch

from glm_decode_bench import setup
from glm_loop_model import Block, LoopLookup, POLICIES, Shape, causal_index, rank_distillation
from glm_loop_task import LookupTask, changed_bridge, oracle


torch.set_num_threads(2)


def test_oracle_and_new_records():
    task = LookupTask(0)
    for size in (8, 12):
        samples = task.heldout(256, size)
        assert torch.equal(oracle(samples.records), samples.target)
        _, followup = changed_bridge(samples.records, samples.bridge)
        assert torch.equal(followup != samples.target, samples.compose)
    samples = task.sample(128, 8, 0.5)
    # Training exposes every symbol, across different random rosters.
    assert len(samples.records[..., 0].unique()) == 12


@pytest.mark.parametrize("policy", POLICIES)
def test_second_read_is_causal(policy):
    torch.manual_seed(2)
    block = Block(24, 4, 6)
    original = torch.randn(2, 11, 24)
    altered = original.clone()
    altered[:, 7:] += 3
    out, old = block.first(original)
    changed, new = block.first(altered)
    left = block.second(out, old, policy, 4, 3)
    right = block.second(changed, new, policy, 4, 3)
    torch.testing.assert_close(left[:, :7], right[:, :7], rtol=0, atol=2e-6)
    assert torch.isfinite(left).all()


def test_all_selected_means_dense_when_using_fresh_keys():
    torch.manual_seed(2)
    blk = Block(24, 4, 8)
    x = torch.randn(3, 9, 24)
    first, old = blk.first(x)
    dense = blk.second(first, old, "dense", 9, 9)
    for policy in ("refresh-fresh", "reuse-fresh", "local"):
        torch.testing.assert_close(dense, blk.second(first, old, policy, 9, 9), atol=2e-6, rtol=1e-5)
    shared = blk.second(first, old, "shared", 9, 9)
    torch.testing.assert_close(shared, blk.second(first, old, "reuse-old", 9, 9), atol=2e-6, rtol=1e-5)


def test_damp_patch_has_a_one_pass_fallback():
    torch.manual_seed(12)
    r1 = LoopLookup(Shape())
    r2 = LoopLookup(Shape(2, gate="separate"))
    r2.load_state_dict(r1.state_dict(), strict=False)
    with torch.no_grad():
        r2.gate_bias.copy_(torch.tensor([36., -36.]))
        records = LookupTask(0).heldout(4, 6).records
        torch.testing.assert_close(r1(records), r2(records), rtol=0, atol=2e-6)


def test_distillation_masks_future_and_partial_index():
    block = Block(24, 4, 6)
    x = torch.randn(2, 9, 24)
    loss = rank_distillation(block, x)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(block.iq.weight.grad).all()
    assert block.q.weight.grad is None
    indices = causal_index(block.rank_scores(x, x), 1)
    assert (indices <= torch.arange(9)[None, :, None]).all()


def test_decode_guard_matches_full_refresh_in_control():
    run, truth = setup(256, 16, 16, 12, 0.25, 0, torch.device("cpu"))
    refresh, full, scans, storage = run("refresh-hybrid")
    guard, found, check, storage2 = run("guard-hybrid")
    assert torch.equal(guard, refresh)
    assert torch.equal(guard, truth)
    assert torch.equal(full, found)
    assert scans == 16 and check == 4 and storage == storage2


def test_handoff_changes_one_field_and_keeps_its_neighbor():
    from depth_task import freeze_facts
    from glm_handoff import bank_inputs
    from slot_task import SlotTask, latest_position

    world, _ = freeze_facts(0)
    data = SlotTask(world, packed=True).heldout(64, 12)
    old = torch.zeros(len(data.tags), dtype=torch.long)
    new = torch.ones_like(old)
    other = torch.full_like(old, 2)
    before, after = bank_inputs(data, old, new, other)
    rows = torch.arange(len(data.tags))
    idx = latest_position(data.tags, data.query_tag)
    assert torch.equal(before[rows, idx], torch.where(data.edited, old, other))
    assert torch.equal(after[rows, idx], torch.where(data.edited, new, other))
    assert torch.equal((before != after).sum(-1), torch.ones_like(old))
