import pytest
import torch

from depth_task import freeze_facts
from glm_directions import DirectionMemory
from slot_task import SlotTask, counterfactual, latest_position


torch.set_num_threads(2)


def test_two_fields_have_interleaved_writes_and_late_patch():
    world, _ = freeze_facts(0)
    program = SlotTask(world, packed=True, interleave=True).heldout(128, 12)
    assert (program.tags[:, 8:] // 2 == program.tags[:, -1:] // 2).all()
    assert ((program.tags[:, 8:] % 2).max(1).values == 1).all()
    assert ((program.tags[:, 8:] % 2).min(1).values == 0).all()
    assert (program.patch_pos == program.tags.size(1) - 1).all()
    changed, expected = counterfactual(program, world)
    position = latest_position(program.tags, program.query_tag)
    rows = torch.arange(len(program.tags))
    assert torch.equal(world[program.final_op, changed[rows, position]], expected)


def test_fixed_dual_reads_back_written_values():
    world, _ = freeze_facts(0)
    p = SlotTask(world, packed=True, interleave=True).heldout(64, 16)
    model = DirectionMemory("mixed-dual", width=16)
    values_seen = []
    hook = model.decoder.register_forward_pre_hook(lambda m, x: values_seen.append(x[0]))
    try:
        model(p.tags, p.values, p.query_tag)
    finally:
        hook.remove()
    torch.testing.assert_close(values_seen[0], model.value(p.intermediate), rtol=1e-5, atol=3e-6)


@pytest.mark.parametrize("variant", ["mixed-fixed-correct", "mixed-learned-replace", "mixed-learned-correct"])
def test_direction_gradient_can_fit_normalized_bases(variant):
    world, _ = freeze_facts(0)
    p = SlotTask(world, packed=True, interleave=True).heldout(16, 5)
    model = DirectionMemory(variant, width=16)
    model(p.tags, p.values, p.query_tag).square().mean().backward()
    assert all(torch.isfinite(variable.grad).all() for variable in model.parameters())
    assert (model.basis.grad is not None) == ("learned" in variant)
