from copy import deepcopy

import pytest
import torch

from depth_task import ENTITIES, complete, freeze_facts
from slot_memory import MODES, SlotMemory, fold_affine
from slot_task import SLOTS, SlotTask, counterfactual, latest_position


torch.set_num_threads(2)


@pytest.fixture(scope="module")
def world():
    return freeze_facts(0)[0]


@pytest.mark.parametrize("updates", [2, 3, 7, 12])
def test_history_has_valid_edits_and_exact_oracle(world, updates):
    task = SlotTask(world)
    data = task.heldout(2048, updates)
    rows = torch.arange(len(data.tags))
    pos = latest_position(data.tags, data.query_tag)
    assert torch.equal(pos, data.query_pos)
    assert torch.equal(data.values[rows, pos], data.intermediate)
    assert torch.equal(pos >= SLOTS, data.edited)
    assert torch.equal(world[data.final_op, data.intermediate], data.target)
    assert ((data.first_op + data.final_op) % 2 == 1).all()
    changed, expected = counterfactual(data, world)
    assert torch.equal(world[data.final_op, changed[rows, pos]], expected)
    assert torch.equal(expected != data.target, data.edited)
    matches = data.tags[:, :, None] == data.tags[:, None, :]
    previous = torch.where(matches.tril(-1), torch.arange(data.tags.size(1)), -1).amax(-1)
    previous_values = data.values.gather(1, previous.clamp_min(0))
    assert (previous[:, SLOTS:] >= 0).all()
    assert (previous_values[:, SLOTS:] != data.values[:, SLOTS:]).all()


@pytest.mark.parametrize("mode", MODES)
def test_batched_and_streaming_values_and_gradients(mode, world):
    torch.manual_seed(12)
    data = SlotTask(world).heldout(7, 7)
    a = SlotMemory(mode, 8)
    b = deepcopy(a)
    packed = a.store(data.tags, data.values)
    streamed = b.store(data.tags, data.values, streaming=True)
    assert packed.states.shape == (len(data.tags), SLOTS, 8)
    assert packed.tags.shape == (len(data.tags), SLOTS)
    assert torch.equal(packed.tags, streamed.tags)
    torch.testing.assert_close(packed.states, streamed.states, atol=2e-6, rtol=1e-5)
    answer_a = complete(a.read(packed, data.query_tag), data.final_op, world.argsort(-1))
    answer_b = complete(b.read(streamed, data.query_tag), data.final_op, world.argsort(-1))
    torch.testing.assert_close(answer_a, answer_b, atol=2e-6, rtol=1e-5)
    answer_a.square().mean().backward()
    answer_b.square().mean().backward()
    for pa, pb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(pa.grad, pb.grad, atol=3e-6, rtol=1e-4)


def test_fifo_evicts_and_has_no_other_state(world):
    program = SlotTask(world).heldout(16, 12)
    model = SlotMemory("fifo", 8)
    changed = (program.values + 1) % ENTITIES
    changed[:, -SLOTS:] = program.values[:, -SLOTS:]
    a = model.store(program.tags, program.values, streaming=True)
    b = model.store(program.tags, changed, streaming=True)
    assert torch.equal(a.tags, program.tags[:, -SLOTS:])
    assert torch.equal(a.states, b.states)
    assert not (program.tags[:, -SLOTS:] == program.query_tag[:, None])[~program.edited].any()


def test_replacement_and_exact_key_isolation(world):
    program = SlotTask(world).heldout(64, 12)
    model = SlotMemory("replace", 8)
    initial = model.initialize(program.tags[:, :SLOTS], program.values[:, :SLOTS])
    final = model.store(program.tags, program.values, streaming=True)
    weights = model.weights(final.tags, program.query_tag[:, None], writing=False)
    read = torch.einsum("bk,bkd->bd", weights[:, 0], final.states)
    assert torch.equal(read, model.value(program.intermediate))
    known_tag = program.tags[:, SLOTS]
    active = initial.tags == known_tag[:, None]
    updated = model.step(initial, known_tag, program.values[:, SLOTS])
    assert torch.equal(initial.states[~active], updated.states[~active])
    old = SlotMemory("correct", 8)
    first = old.initialize(program.tags[:, :SLOTS], program.values[:, :SLOTS])
    same = old.step(first, program.tags[:, 0], program.values[:, 0])
    torch.testing.assert_close(first.states, same.states, atol=1e-7, rtol=0)


def test_two_writes_equal_effective_gain(world):
    program = SlotTask(world).heldout(8, 3)
    once = SlotMemory("correct", 8)
    twice = SlotMemory("correct-twice", 8)
    twice.load_state_dict(once.state_dict())
    m = once.initialize(program.tags[:, :SLOTS], program.values[:, :SLOTS])
    tags, values = program.tags[:, SLOTS], program.values[:, SLOTS]
    repeated = once.step(once.step(m, tags, values), tags, values)
    composed = twice.step(m, tags, values)
    torch.testing.assert_close(repeated.states, composed.states, atol=2e-6, rtol=0)


def test_vectorized_affine_handles_zeros_and_empty_sequence():
    initial = torch.randn(2, 4, 8)
    keep = torch.rand(2, 9, 4, 8)
    keep[:, 3] = 0
    write = torch.randn_like(keep)
    state = initial
    for a, b in zip(keep.unbind(1), write.unbind(1)):
        state = a * state + b
    torch.testing.assert_close(state, fold_affine(initial, keep, write), atol=2e-6, rtol=0)
    assert torch.equal(initial, fold_affine(initial, keep[:, :0], write[:, :0]))


def test_packed_task_updates_one_field_and_protects_its_neighbor(world):
    from slot_task import PACKED_KEYS

    program = SlotTask(world, packed=True).heldout(1024, 12)
    rows = torch.arange(len(program.tags))
    query = latest_position(program.tags, program.query_tag)
    assert torch.equal(query, program.query_pos)
    assert torch.equal(query >= PACKED_KEYS, program.edited)
    edited_tags = program.tags[rows, program.patch_pos]
    assert torch.equal(edited_tags // 2, program.query_tag // 2)
    assert torch.equal(edited_tags == program.query_tag, program.edited)
    changed, expected = counterfactual(program, world)
    assert torch.equal(world[program.final_op, changed[rows, query]], expected)


@pytest.mark.parametrize("mode", ["replace-whole", "correct-whole", "replace-field", "add-field",
                                 "correct-field", "context-add-field"])
def test_packed_streaming_and_vectorized_gradients(mode, world):
    from packed_slot_memory import PackedSlotMemory

    program = SlotTask(world, packed=True).heldout(9, 12)
    a = PackedSlotMemory(mode, 8)
    b = deepcopy(a)
    before = a.store(program.tags, program.values)
    after = b.store(program.tags, program.values, streaming=True)
    assert before.shape == (len(program.tags), SLOTS, 8)
    torch.testing.assert_close(before, after, atol=2e-6, rtol=1e-5)
    (before.square().mean()).backward()
    (after.square().mean()).backward()
    for pa, pb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(pa.grad, pb.grad, atol=4e-6, rtol=1e-4)


def test_field_edits_leave_the_other_half_exactly_intact(world):
    from packed_slot_memory import PackedSlotMemory
    from slot_task import PACKED_KEYS

    sample = SlotTask(world, packed=True).heldout(64, 12)
    rows = torch.arange(len(sample.tags))
    old = sample.query_pos < PACKED_KEYS
    same_cell = sample.query_tag // 2
    same_field = sample.query_tag % 2
    for mode in ("replace-field", "correct-field", "add-field", "replace-whole"):
        model = PackedSlotMemory(mode, 8)
        ended = model.store(sample.tags, sample.values)
        stored = ended.unflatten(-1, (2, 4))[rows, same_cell, same_field]
        if mode == "replace-whole":
            assert torch.count_nonzero(stored[old]) == 0
        else:
            torch.testing.assert_close(stored[old], model.value(sample.intermediate)[old], atol=0, rtol=0)


def test_hardened_learned_address_changes_only_one_slot(world):
    program = SlotTask(world).heldout(12, 7)
    model = SlotMemory("learned-correct", 16)
    m = model.initialize(program.tags[:, :SLOTS], program.values[:, :SLOTS])
    key, value = program.tags[:, SLOTS], program.values[:, SLOTS]
    updated = model.step(m, key, value, hard=True)
    weights = model.weights(m.tags, key[:, None], writing=True, hard=True)
    assert torch.equal(weights.sum(-1), torch.ones_like(weights[..., 0]))
    inactive = weights[:, 0] == 0
    assert torch.equal(updated.states[inactive], m.states[inactive])
