import torch

from vision_refine.box_loop import BoxLoop


torch.set_num_threads(2)

CHANNELS = (8, 12)
VARIANTS = (
    "score1",
    "neighbor1",
    "box1",
    "fixed2",
    "address2",
    "dense2",
    "moe2",
    "oracle2",
)
TWO_PASS = {"fixed2", "address2", "dense2", "moe2", "oracle2"}
EXPERTS = {"moe2", "oracle2"}


def make_inputs(batch=2, slots=6, seed=3):
    generator = torch.Generator().manual_seed(seed)
    features = (
        torch.randn(batch, CHANNELS[0], 8, 8, generator=generator),
        torch.randn(batch, CHANNELS[1], 4, 4, generator=generator),
    )
    center = 0.2 + 0.6 * torch.rand(batch, slots, 2, generator=generator)
    size = 0.08 + 0.16 * torch.rand(batch, slots, 2, generator=generator)
    boxes = torch.cat((center - size / 2, center + size / 2), dim=-1).clamp(0, 1)
    logits = torch.randn(batch, slots, generator=generator)
    levels = torch.randint(0, 3, (batch, slots), generator=generator)
    return features, boxes, logits, levels


def seed_model(variant, seed=0):
    torch.manual_seed(seed)
    return BoxLoop(CHANNELS, variant)


def nonzero_heads(model):
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        model.box_head.weight.normal_(std=0.3, generator=generator)
        model.score_head.weight.normal_(std=0.7, generator=generator)
        model.h_head.weight.normal_(std=0.3, generator=generator)
        if model.exchange is not None:
            model.exchange.net[-1].weight.normal_(std=0.3, generator=generator)


def test_shapes_and_exact_zero_initialization_across_variants():
    features, boxes, logits, levels = make_inputs()
    for variant in VARIANTS:
        model = BoxLoop(CHANNELS, variant).eval()
        outputs = model(features, boxes, logits, levels)
        assert len(outputs) == (2 if variant in TWO_PASS else 1)
        for record in outputs:
            assert torch.equal(record["boxes"], boxes)
            assert torch.equal(record["logits"], logits)
            assert record["read_boxes"].shape == boxes.shape
            assert record["aux"].ndim == 0
            assert torch.equal(record["aux"], logits.new_zeros(()))
            if variant in EXPERTS:
                assert record["expert_ids"].shape == boxes.shape[:2] + (2,)
                assert record["router_scores"].shape == boxes.shape[:2] + (8,)
                assert record["utilization"].shape == (8,)
            else:
                assert "expert_ids" not in record
        if variant == "fixed2":
            assert all(torch.equal(record["read_boxes"], boxes) for record in outputs)


def test_base_variants_have_identical_shapes_and_initial_weights():
    models = [seed_model(variant) for variant in ("box1", "fixed2", "address2")]
    reference = models[0].state_dict()
    for model in models[1:]:
        candidate = model.state_dict()
        assert tuple(candidate) == tuple(reference)
        for name, value in reference.items():
            assert candidate[name].shape == value.shape
            assert torch.equal(candidate[name], value)


def test_gradient_and_one_optimizer_step():
    features, boxes, logits, levels = make_inputs()
    model = seed_model("moe2").train()
    outputs = model(features, boxes, logits, levels)
    loss = outputs[-1]["boxes"].square().mean() + outputs[-1]["logits"].square().mean()
    loss = loss + sum(record["aux"] for record in outputs)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.isfinite().all(), name
    before = model.score_head.weight.detach().clone()
    torch.optim.SGD(model.parameters(), lr=1e-3).step()
    assert not torch.equal(before, model.score_head.weight)
    assert all(parameter.isfinite().all() for parameter in model.parameters())


def test_fixed_and_dynamic_reads_with_nonzero_box_delta():
    features, boxes, logits, levels = make_inputs()
    fixed = seed_model("fixed2")
    dynamic = seed_model("address2")
    dynamic.load_state_dict(fixed.state_dict())
    nonzero_heads(fixed)
    dynamic.load_state_dict(fixed.state_dict())
    fixed_outputs = fixed(features, boxes, logits, levels)
    dynamic_outputs = dynamic(features, boxes, logits, levels)
    assert not torch.equal(fixed_outputs[0]["boxes"], boxes)
    assert torch.equal(fixed_outputs[1]["read_boxes"], boxes)
    assert torch.equal(dynamic_outputs[0]["read_boxes"], boxes)
    torch.testing.assert_close(dynamic_outputs[1]["read_boxes"], dynamic_outputs[0]["boxes"])
    assert not torch.allclose(fixed_outputs[1]["boxes"], dynamic_outputs[1]["boxes"])


def test_score_only_variants_never_move_boxes():
    features, boxes, logits, levels = make_inputs()
    score = seed_model("score1")
    neighbor = seed_model("neighbor1")
    neighbor.load_state_dict(score.state_dict(), strict=False)
    with torch.no_grad():
        score.box_head.weight.fill_(1)
        neighbor.box_head.weight.fill_(1)
        score.score_head.weight.normal_(std=0.5)
        neighbor.score_head.weight.copy_(score.score_head.weight)
        neighbor.exchange.net[-1].weight.fill_(0.2)
    score_output = score(features, boxes, logits, levels)
    neighbor_output = neighbor(features, boxes, logits, levels)
    assert torch.equal(score_output[0]["boxes"], boxes)
    assert torch.equal(neighbor_output[0]["boxes"], boxes)
    assert not torch.allclose(score_output[0]["logits"], neighbor_output[0]["logits"])


def test_neighbor_exchange_is_per_image_and_permutation_equivariant():
    features, boxes, logits, levels = make_inputs()
    model = seed_model("address2")
    nonzero_heads(model)
    hidden = torch.randn(boxes.shape[0], boxes.shape[1], model.hidden)
    message = model.exchange(hidden, boxes, logits)
    changed_boxes = boxes.clone()
    changed_boxes[0, 0] = torch.tensor((0.01, 0.01, 0.2, 0.2))
    changed = model.exchange(hidden, changed_boxes, logits)
    torch.testing.assert_close(changed[1], message[1])
    assert not torch.allclose(changed[0], message[0])

    permutation = torch.tensor((4, 1, 5, 0, 3, 2))
    permuted = model.exchange(hidden[:, permutation], boxes[:, permutation], logits[:, permutation])
    torch.testing.assert_close(permuted, message[:, permutation])

    original = model(features, boxes, logits, levels)
    reordered = model(features, boxes[:, permutation], logits[:, permutation], levels[:, permutation])
    for left, right in zip(original, reordered):
        torch.testing.assert_close(right["boxes"], left["boxes"][:, permutation])
        torch.testing.assert_close(right["logits"], left["logits"][:, permutation])


def test_shuffle_preserves_utilization_and_ablation_changes_outputs():
    features, boxes, logits, levels = make_inputs(batch=3, slots=8)
    model = seed_model("moe2").eval()
    nonzero_heads(model)
    torch.manual_seed(7)
    base = model(features, boxes, logits, levels)
    shuffled = model(features, boxes, logits, levels, intervention="shuffle")
    base_counts = torch.bincount(base[0]["expert_ids"].reshape(-1), minlength=8)
    shuffled_counts = torch.bincount(shuffled[0]["expert_ids"].reshape(-1), minlength=8)
    assert torch.equal(base_counts, shuffled_counts)
    assert not torch.allclose(base[0]["logits"], shuffled[0]["logits"])

    disabled = int(base_counts.nonzero(as_tuple=False)[0])
    ablated = model(features, boxes, logits, levels, intervention=f"off{disabled}")
    assert not torch.allclose(base[0]["logits"], ablated[0]["logits"])


def test_remaining_interventions_and_oracle_fallback():
    features, boxes, logits, levels = make_inputs()
    model = seed_model("address2").eval()
    nonzero_heads(model)
    single = model(features, boxes, logits, levels, intervention="one-pass")
    assert len(single) == 1
    fixed = model(features, boxes, logits, levels, intervention="fixed-address")
    assert all(torch.equal(record["read_boxes"], boxes) for record in fixed)
    no_score = model(features, boxes, logits, levels, intervention="disable-score")
    assert all(torch.equal(record["logits"], logits) for record in no_score)

    oracle = seed_model("oracle2").eval()
    oracle_ids = torch.tensor(((0, -1, 3, 7, 2, -1), (-1, 5, 4, 1, 0, 6)))
    outputs = oracle(features, boxes, logits, levels, oracle_ids=oracle_ids)
    valid = oracle_ids >= 0
    for record in outputs:
        assert record["deploy"] is False
        assert torch.equal(record["oracle_used"], valid)
        assert torch.equal(record["expert_ids"][..., 0][valid], oracle_ids[valid])
    assert oracle(features, boxes, logits, levels)[0]["deploy"] is False


def test_dense2_active_budget_matches_moe2():
    dense = BoxLoop(CHANNELS, "dense2")
    moe = BoxLoop(CHANNELS, "moe2")
    base = BoxLoop(CHANNELS, "address2")
    ratio = dense.active_mlp_macs / moe.active_mlp_macs
    assert 0.9 <= ratio <= 1.1
    assert dense.active_mlp_macs > base.active_mlp_macs
    assert moe.all_expert_macs > moe.active_mlp_macs
    assert dense.active_mlp_macs == dense.all_expert_macs
    assert moe.actual_gemm_macs == moe.ideal_dispatch_macs == moe.active_mlp_macs
    assert moe.mac_report["actual_gemm_macs"] == moe.actual_gemm_macs
