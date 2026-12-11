import pytest
import torch

from glm_loop_model import Shape
from glm_loop_task import LookupTask, changed_bridge, oracle
from integrated_flow import FlowLookup, PALETTES, TARGET_PARAMS, VARIANTS, upgrade
from integrated_handoff import Catalog, address, train_router


torch.set_num_threads(2)


@pytest.mark.parametrize("palette", list(PALETTES))
def test_flow_block_budget_shape_and_causality(palette):
    model = FlowLookup(PALETTES[palette]).eval()
    count = sum(p.numel() for p in model.parameters())
    assert abs(count-TARGET_PARAMS) <= 200
    records = LookupTask(11).heldout(2, 8).records
    changed = records.clone()
    changed[:, 9:, 0] = (changed[:, 9:, 0] + 1) % 12
    first, cache = model.block.first(model.encode(records))
    first2, cache2 = model.block.first(model.encode(changed))
    for policy in ("dense","shared","reuse-hybrid","refresh-hybrid","guard-hybrid"):
        a = model.block.second(first,cache,policy,6,4)
        b = model.block.second(first2,cache2,policy,6,4)
        torch.testing.assert_close(a[:,:9],b[:,:9],atol=1e-5,rtol=1e-5)
        assert torch.isfinite(a).all()


def test_upgrade_limits_to_same_model_when_second_pass_closed():
    base = FlowLookup(PALETTES["4-mixed"])
    gate = upgrade(base,VARIANTS["4-gate"][1])
    with torch.no_grad():
        gate.gate_bias.copy_(torch.tensor([36.,-36.]))
    records = LookupTask(1).heldout(2,8).records
    torch.testing.assert_close(gate(records),base(records),atol=2e-6,rtol=0)


def test_content_routes_held_combinations_and_detects_shuffled_cue():
    index = train_router(0,"cpu")
    targets = torch.arange(8).expand(48,-1)
    pack = Catalog(3,"cpu").packet(targets,True)
    a,b=pack[:2]
    assert ((a+b)%2==1).all()
    assert torch.equal(address(index,pack).argmax(-1),targets)
    assert float((address(index,(*pack[:3],pack[3].roll(1,0))).argmax(-1)==targets).float().mean()) < .6


def test_joint_lookup_targets_change_only_on_two_hop_examples():
    held = LookupTask(5).heldout(48, 8)
    revised, labels = changed_bridge(held.records, held.bridge)
    assert torch.equal(labels,oracle(revised))
    assert torch.equal(labels!=held.target,held.compose)


@pytest.mark.parametrize("palette", ["full","4-mlp"])
def test_last_query_only_matches_full_second_pass(palette):
    from integrated_fast import final_only

    base=FlowLookup(PALETTES[palette])
    model=upgrade(base,Shape(2,gate="separate",open_gate=True,k_count=8,window=5)).eval()
    records=LookupTask(0).heldout(4,12).records
    for mode in ("dense","shared","refresh-hybrid","reuse-hybrid","guard-hybrid"):
        torch.testing.assert_close(model(records,cache_policy=mode),final_only(model,records,mode),
                                   atol=5e-6,rtol=1e-5)


def test_answer_supervision_forward_has_no_access_to_target_addresses():
    from dataclasses import replace
    from depth_task import freeze_facts
    from integrated_answer_routes import AnswerBank, questions
    from slot_task import PACKED_KEYS, SlotTask

    world,_=freeze_facts(0)
    program=SlotTask(world,packed=True).heldout(16,7)
    descriptions=Catalog(99,"cpu").packet(questions(program),True)
    other=program.tags.clone()
    other[:,PACKED_KEYS:]=(other[:,PACKED_KEYS:]+1)%8
    altered=replace(program,tags=other,query_tag=(program.query_tag+2)%8)
    model=AnswerBank()
    assert torch.equal(model(altered,descriptions)[0],model(program,descriptions)[0])
