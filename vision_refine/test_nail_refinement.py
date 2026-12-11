"""Synthetic controls isolate the mechanics even before a smoke model learns masks."""
from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from ultralytics.nn.tasks import SegmentationModel

from vision_refine.nail_probe import paired, set_mode
from vision_refine.nail_refinement import (
    CandidateExperts, GlobalReader, NailRefinement, attach, gather_rows, neighbor_slot, store_rows, variants,
)
from vision_refine.refiner import RefineConfig


@pytest.fixture(autouse=True)
def seed():
    torch.set_num_threads(2)
    torch.manual_seed(17)


def inputs():
    return (
        torch.randn(2, 8, 16, 16), torch.randn(2, 12, 8, 8), torch.randn(2, 8, 32, 32),
        torch.randn(2, 5, 8),
        torch.tensor([[4., 4., 28., 28.], [32., 10., 47., 31.], [12., 38., 55., 52.],
                      [55., 6., 79., 20.], [30., 56., 61., 77.]]).expand(2, -1, -1),
        torch.tensor([[.8, .9, .3, .1, .05], [.1, .05, .9, .3, .8]]),
        (128, 128),
    )


def test_addressed_patch_leaves_every_unwritten_slot_bitwise_identical():
    data = inputs()
    refiner = NailRefinement(8, 12, 8, variants()["scatter2"], candidates=3).eval()
    base = data[3]
    ids = data[-2].topk(3).indices
    full = refiner(*data)
    diff = gather_rows(full - base, ids)
    peer, has_peer = neighbor_slot(gather_rows(data[4], ids))
    assert has_peer.all()
    for mode, destination in [("target-first", ids[:, :1]), ("target-neighbor", ids.gather(1, peer))]:
        set_mode(refiner, mode)
        result = refiner(*data)
        expected = store_rows(base, destination, gather_rows(base, destination) + diff[:, :1])
        torch.testing.assert_close(result, expected)
        outside = torch.ones_like(data[-2], dtype=torch.bool).scatter(1, destination, False)
        assert torch.equal(result[outside], base[outside])
    set_mode(refiner, "swap-slot")
    torch.testing.assert_close(refiner(*data), store_rows(base, ids.roll(1, 1),
                               gather_rows(base, ids.roll(1, 1)) + diff))


def test_addresses_can_move_without_changing_write_destination():
    data = inputs()
    model = NailRefinement(8, 12, 8, variants()["address2"], candidates=3).eval()
    model.capture = True
    model(*data)
    fresh = model.trace
    assert (fresh["steps"][1]["location"] - fresh["steps"][0]["location"]).abs().max() > 1e-4
    set_mode(model, "fixed-address")
    model(*data)
    fixed = model.trace
    assert torch.equal(fixed["steps"][1]["location"], fixed["steps"][0]["location"])
    assert torch.equal(fresh["destination_ids"], fixed["destination_ids"])
    set_mode(model, "swap-read")
    model(*data)
    assert not torch.allclose(model.trace["steps"][1]["location"], fresh["steps"][1]["location"])
    assert torch.equal(model.trace["destination_ids"], fresh["destination_ids"])


@pytest.mark.parametrize("name,mode", [("scatter2", "no-write"), ("scatter2", "one-pass"),
                                       ("history2", "uniform"), ("sparse2", "reuse-list"),
                                       ("moe2", "swap-experts"), ("mixed2", "lane-0")])
def test_causal_switch_keeps_unselected_coefficients(name, mode):
    data = inputs()
    m = NailRefinement(8, 12, 8, variants()[name], candidates=3).eval()
    raw = m(*data)
    set_mode(m, mode)
    result = m(*data)
    outside = torch.ones_like(data[-2], dtype=torch.bool).scatter(1, data[-2].topk(3).indices, False)
    assert torch.equal(raw[outside], result[outside])
    if mode != "reuse-list":  # A query can select the same list in both steps.
        assert not torch.equal(raw, result)


def test_fresh_and_selected_read_are_equivalent_for_same_indices():
    reader = GlobalReader(12, 32)
    prepared = reader.prepare(torch.rand(2, 12, 8, 8))
    q, center = torch.rand(2, 3, 32), torch.rand(2, 3, 2)
    a, ids = reader(q, center, prepared, "sparse", None)
    b, _ = reader(q, center, prepared, "reuse", ids)
    torch.testing.assert_close(a, b)
    _, fresh = reader(-q, center, prepared, "sparse", None)
    assert not torch.equal(ids, fresh)


def test_all_expert_dispatch_paths_match_outputs_and_gradients():
    cfg = RefineConfig(latent=8, hidden=16)
    initial = CandidateExperts(16, cfg)
    source = torch.randn(2, 3, 16)
    reference = None
    for mode in ("dense", "gathered", "sparse"):
        module = deepcopy(initial)
        module.cfg = replace(cfg, dispatch=mode)
        x = source.clone().requires_grad_()
        value, _ = module(x)
        value.sum().backward()
        result = (value, x.grad, module.input.grad, module.router.weight.grad)
        if reference is None:
            reference = result
        else:
            for a, b in zip(reference, result):
                torch.testing.assert_close(a, b, atol=5e-6, rtol=5e-6)


def test_yolo_bypass_is_identical_and_boxes_unchanged_by_mask_branch():
    base = SegmentationModel("yolo26n-seg.yaml", nc=1, verbose=False).eval()
    other = attach(deepcopy(base), variants()["scatter2"], candidates=16).eval()
    refiner = other.model[-1].nail_refinement
    im = torch.rand(1, 3, 160, 160)
    with torch.inference_mode():
        old = base(im)
        new = other(im)
        torch.testing.assert_close(old[0][0][..., :6], new[0][0][..., :6])
        set_mode(refiner, "bypass")
        torch.testing.assert_close(old[0][0], other(im)[0][0])


def test_paired_metrics_attribute_target_destination_and_untouched_peers():
    records = {"a": {"iou": .4, "target": True, "destination": False, "address_shift_px": 3},
               "b": {"iou": .8, "target": False, "destination": True, "address_shift_px": 3},
               "c": {"iou": .5, "target": False, "destination": False, "address_shift_px": 0}}
    changed = {k: {**v, "iou": score} for (k, v), score in zip(records.items(), [.7, .3, .5])}
    metrics = paired(records, changed)
    assert metrics["target_moved"]["improved"] == metrics["destination"]["worsened"] == 1
    assert metrics["other"]["mean_iou_delta"] == 0


def test_neighbor_excludes_duplicates_of_same_proposal():
    boxes = torch.tensor([[[0., 0., 10., 10.], [1., 1., 10., 10.], [12., 0., 22., 10.]]])
    ids, valid = neighbor_slot(boxes)
    assert ids.item() == 2 and valid.item()
    _, valid = neighbor_slot(boxes[:, :2])
    assert not valid.item()


def test_untied_starts_like_tied_with_independent_second_parameters():
    data = inputs()
    torch.manual_seed(3)
    tied = NailRefinement(8, 12, 8, variants()["address2"], candidates=3).eval()
    torch.manual_seed(3)
    untied = NailRefinement(8, 12, 8, variants()["untied2"], candidates=3).eval()
    torch.testing.assert_close(tied(*data), untied(*data))
    assert untied.blocks[0].out.weight.data_ptr() != untied.blocks[1].out.weight.data_ptr()


def test_learned_gate_intervention_has_the_same_initial_scale():
    data = inputs()
    model = NailRefinement(8, 12, 8, variants()["gate2"], candidates=3).eval()
    a = model(*data)
    set_mode(model, "constant-gate")
    torch.testing.assert_close(a, model(*data))
    with torch.no_grad():
        model.blocks[0].gate.bias.fill_(2)
    set_mode(model, "none")
    assert not torch.allclose(a, model(*data))
