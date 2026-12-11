from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest
import torch

from depth_bank import CompactB1, DepthLanes, DepthTape, SPECS, vectorize_b1
from depth_task import ENTITIES, RevisionTask, complete, counterfactual, freeze_facts, oracle


torch.set_num_threads(2)


def test_legacy_fk_holds_out_actual_pairs():
    path = Path(__file__).resolve().parent / "laneloop" / "tasks.py"
    spec = importlib.util.spec_from_file_location("legacy_fk_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    task = module.FuncCompose(device="cpu")
    rows = task.eval_sets(n=2048)
    seen = rows["k2"][0][:, -4:-2] - task.E
    held = rows["k2held"][0][:, -4:-2] - task.E
    assert torch.equal(seen.unique(dim=0), task.train_pairs.unique(dim=0))
    assert torch.equal(held.unique(dim=0), task.held_pairs.unique(dim=0))
    for k in ("k2", "k2held"):
        tokens, labels, pos = rows[k]
        assert torch.all(tokens[torch.arange(len(pos)), pos] == task.bos)
        first, second = (tokens[:, -4:-2] - task.E).unbind(1)
        assert torch.equal(labels, task.perm[second, task.perm[first, tokens[:, -2]]])
    tokens, _, _ = task.sample(4096)
    nonpadding = tokens[:, :-2] != task.bos
    sampled_pairs = tokens[nonpadding.sum(1) == 2, -4:-2] - task.E
    assert torch.equal(sampled_pairs.unique(dim=0), task.train_pairs.unique(dim=0))


@pytest.mark.parametrize("distractors", [3, 7])
def test_revision_oracle(distractors):
    world, steps = freeze_facts(0)
    assert steps <= 180
    data = RevisionTask(world).heldout(2048, distractors)
    assert torch.equal(oracle(data.tokens), data.intermediate)
    assert ((data.final_op + data.first_op) % 2 == 1).all()
    assert torch.equal(world[data.final_op, data.intermediate], data.target)
    changed, predicted = counterfactual(data, world)
    assert torch.equal(world[data.final_op, oracle(changed)], predicted)
    assert torch.equal(predicted != data.target, data.chooses_edit)
    output = torch.nn.functional.one_hot(data.intermediate, ENTITIES).float()
    assert torch.equal(complete(output, data.final_op, world.argsort(-1)).argmax(-1), data.target)


@pytest.mark.parametrize("variant", ["four-state", "four-add", "four-correct", "four-add-loop"])
def test_cache_matches_unoptimized_forward_and_backward(variant):
    torch.manual_seed(5)
    a = DepthLanes(SPECS[variant], 30, cached=False)
    b = DepthLanes(SPECS[variant], 30, cached=True)
    b.load_state_dict(a.state_dict())
    tokens = torch.randint(171, (3, 9))
    out_a, out_b = a(tokens), b(tokens)
    torch.testing.assert_close(out_a, out_b, atol=2e-6, rtol=1e-5)
    out_a.square().mean().backward()
    out_b.square().mean().backward()
    for pa, pb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(pa.grad, pb.grad, atol=2e-6, rtol=1e-4)


@pytest.mark.parametrize("feedback", ["none", "add", "correct"])
def test_batched_write_against_slot_reference(feedback):
    torch.manual_seed(51)
    tape = DepthTape(3, 4, 3, feedback, cached=False)
    state = torch.randn(2, 3, 4, 4)
    value = torch.randn_like(state)
    history = tape.write(state, value, None, 0)
    history = tape.write(state, value, history, 1)
    keys, values = history
    new_keys, output = tape.write(state * 2, value / 2, history, 2)
    assert torch.equal(new_keys[:, :, :2], keys)
    assert torch.equal(output[:, :, -1], value[:, :, 1:] / 2)
    fresh = value[:, :, 1:] / 2
    if feedback == "none":
        reference = values
    else:
        weight = tape.weights(keys, tape.role_count + 2)
        target = tape.target(fresh)
        reference = torch.stack([
            slot + weight[:, :, i, :, None] * tape.strength.sigmoid() *
            (target - slot if feedback == "correct" else target)
            for i, slot in enumerate(values.unbind(2))], dim=2)
    torch.testing.assert_close(reference, output[:, :, :-1], atol=1e-6, rtol=0)


def test_vector_b1_matches_original():
    torch.manual_seed(3)
    a = CompactB1(32, vectorized=False)
    b = deepcopy(a)
    vectorize_b1(b.inner)
    tokens = torch.randint(171, (2, 8))
    out_a, out_b = a(tokens), b(tokens)
    torch.testing.assert_close(out_a, out_b, atol=2e-6, rtol=1e-5)
    out_a.square().mean().backward()
    out_b.square().mean().backward()
    for pa, pb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(pa.grad, pb.grad, atol=2e-6, rtol=1e-4)


@pytest.mark.parametrize("name", list(SPECS))
@torch.inference_mode()
def test_memory_does_not_look_forward(name):
    model = DepthLanes(SPECS[name], 32).eval()
    recorded = []
    handles = [block.register_forward_hook(lambda b, args, out: recorded.append(out[0]))
               for block in model.blocks]
    original = torch.randint(171, (3, 8))
    edited = original.clone()
    edited[:, 5:] = (edited[:, 5:] + 1) % 171
    model(original)
    reference = recorded[:]
    recorded.clear()
    model(edited)
    for handler in handles:
        handler.remove()
    for before, after in zip(reference, recorded):
        torch.testing.assert_close(before[:, :5], after[:, :5], atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("age", [0.0, 0.45])
@torch.inference_mode()
def test_tag_access_does_not_leak_the_future(age):
    model = DepthLanes(SPECS["four-add"], 32, tag_access=True, relative_age=age).eval()
    recorded = []
    hook = model.blocks[0].register_forward_hook(lambda b, args, out: recorded.append(out[0]))
    original = torch.randint(171, (3, 8))
    modified = original.clone()
    modified[:, 5:] = (modified[:, 5:] + 1) % 171
    model(original)
    model(modified)
    hook.remove()
    torch.testing.assert_close(recorded[0][:, :5], recorded[1][:, :5], atol=2e-6, rtol=1e-5)


def test_compact_b1_ablation_keeps_capacity_and_shapes():
    from depth_bank import B1_VARIANTS, build

    variants = [build(name, 23) for name in B1_VARIANTS]
    tokens = torch.randint(171, (3, 12))
    for net in variants:
        assert net(tokens).shape == (3, ENTITIES)
    assert len({sum(p.numel() for p in net.parameters()) for net in variants}) == 1
