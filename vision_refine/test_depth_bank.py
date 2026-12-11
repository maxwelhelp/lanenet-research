import torch

from vision_refine.depth_bank import DepthRefiner, SpatialDepthBank
from vision_refine.yolo import configurations


def test_scatter_edits_old_slots_proportionally_and_appends_delta():
    bank = SpatialDepthBank(8, write_back=True)
    torch.manual_seed(7)
    torch.nn.init.normal_(bank.send)
    slots = torch.randn(2, 3, 5, 8)
    delta = torch.randn(2, 5, 8)
    weights = bank.weights(slots, bank.send[0])
    writes = bank.write(slots, delta, 0)
    correction = bank.gamma * bank.write_gate(delta).sigmoid() * bank.project(delta)
    for i, slot in enumerate(slots.unbind(1)):
        torch.testing.assert_close(writes[:, i], slot + correction * weights[:, i, :, None])
    torch.testing.assert_close(writes[:, -1], delta)
    bank.disable_write = True
    torch.testing.assert_close(bank.write(slots, delta, 0)[:, :-1], slots)


def test_anchored_read_has_exact_zero_delta_invariant_and_role_queries():
    bank = SpatialDepthBank(8, write_back=False)
    torch.nn.init.normal_(bank.receive)
    anchor = torch.randn(2, 5, 8)
    zeros = torch.zeros_like(anchor)
    slots = torch.stack([anchor, zeros], dim=1)
    assert torch.equal(bank.read(anchor, slots, 1), anchor)
    slots = torch.stack([anchor, torch.randn_like(anchor)], dim=1)
    assert not torch.allclose(bank.read(anchor, slots, 1), bank.read(anchor, slots, 2))


def test_write_and_pass_intervene_on_same_model():
    refiner = DepthRefiner(16, configurations()["scatter2"])
    x = torch.randn(2, 16, 8, 8, requires_grad=True)
    full = refiner(x)
    full.square().mean().backward()
    assert torch.count_nonzero(refiner.bank.send.grad[1]) > 0
    assert torch.count_nonzero(refiner.bank.receive.grad[1:]) > 0
    assert torch.count_nonzero(refiner.bank.project.weight.grad) > 0
    refiner.bank.disable_write = True
    assert (full - refiner(x)).abs().max() > 0
    refiner.bank.disable_write = False
    refiner.steps = 1
    assert (full - refiner(x)).abs().max() > 0
