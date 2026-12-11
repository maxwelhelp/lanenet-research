import io
from copy import deepcopy

import pytest
import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel

from vision_refine.detect_delta import VARIANTS, DetectDelta, attach


torch.set_num_threads(2)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(11)


def inputs(batch=2):
    return (
        torch.randn(batch, 8, 16, 16),
        torch.randn(batch, 12, 8, 8),
        torch.randn(batch, 10, 4, 4),
    )


def perturb_exits(model):
    with torch.no_grad():
        model.exit.weight.normal_(std=0.15)
        model.slot_exit.weight.normal_(std=0.15)
    return model


@pytest.mark.parametrize("variant", VARIANTS)
def test_exact_starting_identity_all_arms(variant):
    p2, p3, p4 = inputs()
    model = DetectDelta(8, 12, 10, variant).eval()
    output = model(p2, p3, p4)
    assert output.shape == p3.shape
    assert torch.equal(output, p3)


def polygon_boxes():
    polygons = (
        torch.tensor(((0.10, 0.12), (0.30, 0.15), (0.20, 0.38))),
        torch.tensor(((0.55, 0.18), (0.82, 0.20), (0.74, 0.48), (0.50, 0.42))),
        torch.tensor(((0.18, 0.58), (0.44, 0.60), (0.40, 0.88), (0.15, 0.82))),
    )
    boxes = torch.stack([torch.cat((p.amin(0), p.amax(0))) for p in polygons])
    return boxes, len(polygons)


def prepared_batch():
    boxes, count = polygon_boxes()
    image = torch.zeros(1, 3, 160, 160)
    for index, box in enumerate(boxes):
        left, top, right, bottom = (box * 160).long()
        image[0, index % 3, top:bottom, left:right] = 1
    return image, {
        "img": image,
        "cls": torch.zeros(count, 1, dtype=torch.long),
        "bboxes": torch.cat(((boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]), dim=1),
        "batch_idx": torch.zeros(count, dtype=torch.long),
    }


def test_real_detect_loss_reaches_residual_then_other_layers_after_step():
    model = attach(DetectionModel("yolo26n.yaml", nc=1, verbose=False), "scatter2")
    model.args = get_cfg(overrides=dict(task="detect"))
    criterion = model.init_criterion()
    delta = model.model[-1].detect_delta
    image, batch = prepared_batch()
    model.train()

    loss, _ = criterion(model(image), batch)
    loss.sum().backward()
    assert delta.exit.weight.grad is not None and delta.exit.weight.grad.abs().sum() > 0
    assert delta.slot_exit.weight.grad is not None and delta.slot_exit.weight.grad.abs().sum() > 0
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
    assert next(model.model[0].parameters()).grad.abs().sum() > 0
    before = delta.exit.weight.detach().clone()
    torch.optim.SGD(delta.parameters(), lr=1e-3).step()
    assert not torch.equal(before, delta.exit.weight)

    model.zero_grad(set_to_none=True)
    loss, _ = criterion(model(image), batch)
    loss.sum().backward()
    for name in ("w2", "w3", "w4", "local"):
        parameter = getattr(delta, name).weight
        assert parameter.grad is not None, name
        assert parameter.grad.isfinite().all(), name
        assert parameter.grad.abs().sum() > 0, name
    assert next(model.model[0].parameters()).grad.abs().sum() > 0


def test_scatter_write_causally_changes_output_while_read2_has_no_write():
    p2, p3, p4 = inputs()
    scatter = perturb_exits(DetectDelta(8, 12, 10, "scatter2").eval())
    with torch.no_grad():
        scatter.gamma.fill_(0.3)
    written = scatter(p2, p3, p4)
    unwritten = scatter(p2, p3, p4, intervention="no-write")
    assert not torch.allclose(written, unwritten)

    read = perturb_exits(DetectDelta(8, 12, 10, "read2").eval())
    base = read(p2, p3, p4)
    assert torch.allclose(base, read(p2, p3, p4, intervention="no-write"))


def test_offset_affects_only_the_second_read_and_stale_control_stays_fixed():
    p2, p3, p4 = inputs()
    hybrid = perturb_exits(DetectDelta(8, 12, 10, "hybrid2").eval())
    hybrid.capture = True
    hybrid(p2, p3, p4)
    first, second = hybrid.trace["deltas"]
    with torch.no_grad():
        hybrid.offset.weight[0].fill_(0.4)
        hybrid.offset.bias[0] = 0.8
    hybrid(p2, p3, p4)
    assert torch.equal(first, hybrid.trace["deltas"][0])
    assert not torch.equal(second, hybrid.trace["deltas"][1])
    assert hybrid.trace["grids"][1][..., 0].sub(hybrid.trace["grids"][0][..., 0]).std() > 1e-5

    stale = perturb_exits(DetectDelta(8, 12, 10, "stale2").eval())
    stale.capture = True
    stale(p2, p3, p4)
    first, second = stale.trace["sampled_p2"]
    with torch.no_grad():
        stale.offset.bias[0] = 0.8
    stale(p2, p3, p4)
    assert torch.equal(first, stale.trace["sampled_p2"][0])
    assert torch.equal(second, stale.trace["sampled_p2"][1])
    assert not torch.equal(stale.trace["grids"][0], stale.trace["grids"][1])


def test_moe_routing_controls_and_matched_dense_budget():
    p2, p3, p4 = inputs()
    moe = perturb_exits(DetectDelta(8, 12, 10, "moe2").eval())
    base = moe(p2, p3, p4)
    ids = moe.last_expert_ids.clone()
    assert ids.shape == (2, 64, 2, 2)
    assert moe.last_expert_scores.shape == (2, 64, 2, 8)
    assert ((moe.last_expert_scores >= 0) & (moe.last_expert_scores <= 1)).all()
    torch.testing.assert_close(moe.last_expert_weights.sum(-1), torch.ones(2, 64, 2))
    assert moe.actual_dispatch == "sparse_top2"
    assert moe.mac_report["actual_dispatch"] == "sparse_top2"
    assert 0.9 <= moe.active_operator_macs / DetectDelta(8, 12, 10, "read2").active_operator_macs <= 1.1

    first_counts = torch.bincount(ids[:, :, 0].flatten(), minlength=8)
    shuffled = moe(p2, p3, p4, intervention="shuffle")
    assert not torch.allclose(base, shuffled)
    shuffled_counts = torch.bincount(moe.last_expert_ids[:, :, 0].flatten(), minlength=8)
    assert torch.equal(first_counts, shuffled_counts)

    disabled = int(first_counts.argmax())
    ablated = moe(p2, p3, p4, intervention=f"off{disabled}")
    assert not torch.allclose(base, ablated)
    disabled_weights = moe.last_expert_weights[moe.last_expert_ids == disabled]
    assert disabled_weights.numel() and not disabled_weights.any()


def test_attach_bypass_identity_deepcopy_pickle_and_p2_is_cleared():
    model = DetectionModel("yolo26n.yaml", nc=1, verbose=False).eval()
    images = torch.rand(1, 3, 160, 192)
    with torch.inference_mode():
        baseline = model(images)[0]
        attach(model, "hybrid2")
        updated = model(images)[0]
    torch.testing.assert_close(baseline, updated)
    assert model.model[2]._detect_delta_holder == {}
    delta = model.model[-1].detect_delta
    assert delta.w2.in_channels == 64
    assert delta.w3.in_channels == 64
    assert delta.w4.in_channels == 128

    with torch.inference_mode():
        copied = deepcopy(model).eval()
        cloned = copied(images)[0]
        buffer = io.BytesIO()
        torch.save(model, buffer)
        buffer.seek(0)
        loaded = torch.load(buffer, weights_only=False).eval()
        restored = loaded(images)[0]
    torch.testing.assert_close(cloned, updated)
    torch.testing.assert_close(restored, updated)
    assert loaded.model[2]._detect_delta_holder == {}


def test_interventions_on_one_checkpoint_change_evaluation_without_gt():
    p2, p3, p4 = inputs()
    model = perturb_exits(DetectDelta(8, 12, 10, "hybrid2").eval())
    clean = model(p2, p3, p4)
    with torch.no_grad():
        model.offset.bias[0] = 0.8
    shifted = model(p2, p3, p4)
    assert not torch.allclose(clean, shifted)
    assert torch.allclose(clean, model(p2, p3, p4, intervention="fixed-address"))
    assert torch.equal(shifted, model(p2, p3, p4, intervention="no-write"))
    assert not torch.allclose(shifted, model(p2, p3, p4, intervention="no-state"))
    assert torch.equal(model(p2, p3, p4, intervention="bypass"), p3)
