from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from ultralytics.nn.tasks import DetectionModel, SegmentationModel

from vision_refine.refiner import LatentExperts, RefineConfig, Refiner, gated
from vision_refine.yolo import attach, configurations


torch.set_num_threads(2)


def test_router_bias_only_affects_selection():
    block = LatentExperts(8, RefineConfig(latent=4, hidden=4))
    x = torch.randn(2, 7, 8)
    ids, weights = block.routing(x)
    block.choice_bias[0] = 3
    ids_changed, _ = block.routing(x)
    assert (ids_changed == 0).any(dim=-1).all()
    _, forced_weights = block.routing(x, fixed_ids=ids)
    torch.testing.assert_close(weights, forced_weights)
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))


@pytest.mark.parametrize("activation", ["swiglu", "situ"])
def test_vectorized_matches_naive_and_sparse_with_gradients(activation):
    cfg = RefineConfig(latent=4, hidden=6, activation=activation)
    dense = LatentExperts(8, cfg)
    sparse = LatentExperts(8, replace(cfg, dispatch="sparse"))
    sparse.load_state_dict(dense.state_dict())
    x = torch.randn(2, 7, 8, requires_grad=True)
    xs = x.detach().clone().requires_grad_()
    ids, weights = dense.routing(x)
    flat = dense.down(x).reshape(-1, cfg.latent)
    rows = []
    for token, experts, coefficients in zip(flat, ids.view(-1, cfg.topk), weights.view(-1, cfg.topk)):
        outputs = []
        for expert, weight in zip(experts, coefficients):
            a, b = (token @ dense.input[expert]).chunk(2, -1)
            outputs.append(weight * (gated(a, b, activation) @ dense.output[expert]))
        rows.append(sum(outputs))
    expected = dense.up(dense.norm(torch.stack(rows))).view_as(x) + dense.shared(x)
    observed, _ = dense(x)
    alternative, _ = sparse(xs)
    torch.testing.assert_close(observed, expected)
    torch.testing.assert_close(observed, alternative)
    multiplier = torch.randn_like(x)
    (observed * multiplier).sum().backward()
    (alternative * multiplier).sum().backward()
    torch.testing.assert_close(x.grad, xs.grad, atol=1e-5, rtol=1e-5)
    for (name, left), (_, right) in zip(dense.named_parameters(), sparse.named_parameters()):
        assert left.grad is not None and right.grad is not None, name
        torch.testing.assert_close(left.grad, right.grad, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("name", [key for key in configurations() if key != "base"])
def test_options_backward_and_zero_step(name):
    cfg = configurations()[name]
    if cfg.bank != "none":
        from vision_refine.depth_bank import DepthRefiner
        refiner = DepthRefiner(16, cfg)
    else:
        refiner = Refiner(16, cfg)
    initial = torch.randn(2, 16, 7, 5, requires_grad=True)
    output = refiner(initial)
    assert output.shape == initial.shape
    output.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in refiner.parameters())
    refiner.steps = 0
    assert refiner(initial) is initial


def test_feedback_intervention():
    refiner = Refiner(16, configurations()["feedback2"])
    expert = refiner.blocks[0].channels
    torch.nn.init.normal_(expert.feedback.weight, std=2.0)
    x = torch.randn(2, 16, 7, 5)
    actual = refiner(x)
    expert.intervention = "zero"
    assert not torch.equal(actual, refiner(x))
    refiner.steps = 1
    expected = refiner(x)
    expert.intervention = "none"
    torch.testing.assert_close(refiner(x), expected)


@pytest.mark.parametrize("model_cls,cfg", [(DetectionModel, "yolo26n.yaml"),
                                          (SegmentationModel, "yolo26n-seg.yaml")])
def test_attach_yolo_identity_and_native_output(model_cls, cfg):
    baseline = model_cls(cfg, verbose=False).eval()
    refined = attach(deepcopy(baseline), configurations()["moe2"]).eval()
    images = torch.rand(1, 3, 160, 192)
    with torch.inference_mode():
        refined.model[-1].p4_refiner.steps = 0
        old, bypassed = baseline(images), refined(images)
        refined.model[-1].p4_refiner.steps = 2
        updated = refined(images)
    torch.testing.assert_close(old, bypassed)
    prediction = updated[0][0] if model_cls is SegmentationModel else updated[0]
    assert prediction.isfinite().all()


def test_spatial_fixed_indices_match_preselected_scores():
    from vision_refine.refiner import SpatialRead

    reader = SpatialRead(16)
    x = torch.randn(2, 35, 16)
    expected, ids = reader(x, 7, 5)
    actual, fixed = reader(x, 7, 5, ids)
    assert fixed is ids
    torch.testing.assert_close(expected, actual)
