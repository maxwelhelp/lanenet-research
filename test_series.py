import pytest
import torch

from series import build
from series_model import CONFIGS
from tasks import ANSWER, LONG, Gate0, change_pair_value, oracle
from train import macs_per_token


torch.set_num_threads(2)


def test_long_oracle():
    task = Gate0(layout=LONG)
    batch = task.heldout(4096)
    assert (batch.tokens[:, [p + 1 for p in LONG.queries]] == ANSWER).all()
    assert torch.equal(oracle(batch.tokens, LONG), batch.labels)
    expected = batch.labels.clone()
    expected[:, 1] ^= 1
    assert torch.equal(oracle(change_pair_value(batch.tokens, True, LONG), LONG), expected)
    assert torch.equal(oracle(change_pair_value(batch.tokens, False, LONG), LONG), batch.labels)


@pytest.mark.parametrize("variant", tuple(CONFIGS))
@torch.no_grad()
def test_series_causal(variant):
    task = Gate0(layout=LONG)
    model, _ = build(variant, task, 132_000)
    model.eval()
    batch = task.heldout(2)
    original = model(batch.tokens)[0]
    for changed_at in (12, *(q + 1 for q in LONG.queries)):
        edited = batch.tokens.clone()
        edited[:, changed_at] = (edited[:, changed_at] + 1) % task.vocab_size
        for before, after in zip(original, model(edited)[0]):
            torch.testing.assert_close(before[:, :changed_at], after[:, :changed_at], atol=1e-5, rtol=0)


def test_loop_cost_and_exits():
    task = Gate0(layout=LONG)
    tokens = task.heldout(2).tokens
    base, _ = build("base", task, 132_000, fixed_hidden=300)
    loop, _ = build("loop", task, 132_000, fixed_hidden=300)
    stack, _ = build("stack4", task, 132_000, fixed_hidden=300)
    assert len(loop.blocks) == 2 and len(loop(tokens)[0]) == 2
    assert len(stack.blocks) == 4 and len(stack(tokens)[0]) == 1
    assert macs_per_token(stack, tokens) == pytest.approx(macs_per_token(loop, tokens) - 96 * task.vocab_size)
    assert macs_per_token(loop, tokens) == pytest.approx(2 * macs_per_token(base, tokens))


@pytest.mark.parametrize("mode", ["base", "read-keyed", "read-dynq", "read-topk", "branch-same"])
def test_read_reference(mode):
    from series_model import rms

    model, _ = build(mode, Gate0(layout=LONG), 132_000)
    block = model.blocks[0]
    state = torch.randn(2, 9, model.cfg.lanes, model.cfg.width)
    normalized = rms(state) * block.rgain
    outputs = []
    for unit, lane in enumerate(block.owners.tolist()):
        own = normalized[:, :, lane + 1]
        keys = normalized[:, :, block.sources[unit]]
        logits = block.theta[0, unit] + block.source_mask[unit]
        if hasattr(block, "key_query"):
            query = block.key_query[unit]
            if hasattr(block, "dynamic_query"):
                query = query + own @ block.dynamic_query[unit]
            logits = logits + (keys * query.unsqueeze(-2)).sum(-1) / model.cfg.width**0.5
        if model.cfg.read == "topk":
            score, top = logits.topk(2, dim=-1)
            logits = torch.full_like(logits, -torch.inf).scatter(-1, top, score)
        gate = (own @ block.read_gate[unit] + 2).sigmoid()
        outputs.append((keys * logits.softmax(-1).unsqueeze(-1)).sum(-2) * gate)
    torch.testing.assert_close(block.read(state, 0), torch.stack(outputs, dim=2), atol=1e-5, rtol=0)


@pytest.mark.parametrize("name", ["base", "mix-static", "mix-keyed", "mix-sinkhorn"])
def test_mix_reference_and_anchor(name):
    from series_model import lane_mix, rms

    model, _ = build(name, Gate0(layout=LONG), 132_000)
    block, cfg = model.blocks[0], model.cfg
    state = torch.randn(2, 9, cfg.lanes, cfg.width)
    mixed = block.mix(state, 0)
    assert torch.equal(mixed[:, :, 0], state[:, :, 0])
    if cfg.mix == "none":
        assert torch.equal(state, mixed)
        return
    logits = block.mix_logits[0] + block.mix_diagonal
    normalized = rms(state)
    refs = []
    for i, row in enumerate(logits):
        if cfg.mix == "keyed":
            weights = (row + normalized @ block.mix_query[i] / cfg.width**0.5).softmax(-1)
            refs.append((weights.unsqueeze(-1) * state).sum(2))
        elif cfg.mix == "sinkhorn":
            weights = lane_mix(logits)
            torch.testing.assert_close(weights.sum(dim=0), torch.ones_like(row), atol=1e-5, rtol=0)
            torch.testing.assert_close(weights.sum(dim=1), torch.ones_like(row), atol=1e-5, rtol=0)
            refs.append(sum(w * x for w, x in zip(weights[i], state[:, :, 1:].unbind(2))))
        else:
            refs.append(sum(w * x for w, x in zip(row.softmax(-1), state.unbind(2))))
    torch.testing.assert_close(mixed[:, :, 1:], torch.stack(refs, dim=2), atol=1e-5, rtol=0)


@pytest.mark.parametrize("name", ["branch-same", "branch-mixed", "branch-act", "branch-gated"])
def test_branch_aggregation(name):
    from series_model import rms

    model, _ = build(name, Gate0(layout=LONG), 132_000)
    block, cfg = model.blocks[0], model.cfg
    state = torch.randn(2, 9, cfg.lanes - 1, cfg.width)
    delta = torch.randn(2, 9, len(block.owners), cfg.width)
    refs = []
    for lane in range(cfg.lanes - 1):
        selected = block.owners == lane
        output = (delta[:, :, selected] * block.branch_weights[selected, None]).sum(2)
        if cfg.soma == "act":
            output = torch.nn.functional.gelu(output)
        if cfg.soma == "gated":
            output = output * (rms(state[:, :, lane]) @ block.soma_gate[lane]).sigmoid()
        refs.append(output)
    torch.testing.assert_close(block.aggregate(delta, state), torch.stack(refs, dim=2), atol=1e-5, rtol=0)


@pytest.mark.parametrize("variant", ["write-topk", "write-topk-erase"])
def test_write_router_keeps_unselected_state(variant):
    model, _ = build(variant, Gate0(layout=LONG), 132_000)
    block = model.blocks[0]
    state = torch.randn(2, 8, model.cfg.lanes, model.cfg.width)
    mask, scale, penalty = block.route(state)
    for batch in range(len(state)):
        for token in range(state.shape[1]):
            from series_model import rms
            score = block.router @ rms(state[batch, token, 0])
            value, selected = score.topk(2)
            expected = torch.zeros_like(score).scatter_(0, selected, 2 * value.softmax(-1))
            torch.testing.assert_close(scale[batch, token, :, 0], expected, atol=1e-5, rtol=0)
    updated, _ = block(state, 0, None)
    assert torch.equal(state[:, :, 0], updated[:, :, 0])
    keep = ~mask.squeeze(-1).bool()
    assert torch.equal(updated[:, :, 1:][keep], state[:, :, 1:][keep])
    assert penalty.isfinite()


@pytest.mark.parametrize("name", ["base", "erase-gain", "erase-e1", "erase-rank1"])
def test_write_reference(name):
    from series_model import rms

    model, _ = build(name, Gate0(layout=LONG), 132_000)
    write = model.blocks[0].write
    state = torch.randn(3, 4, model.cfg.lanes - 1, model.cfg.width)
    delta = torch.randn_like(state)
    scale = torch.randn_like(delta[..., :1]).sigmoid()
    mask = (scale > 0.5).to(delta.dtype)
    refs = []
    for lane in range(model.cfg.lanes - 1):
        x, update = state[:, :, lane], delta[:, :, lane]
        z = rms(update)
        gain = 1.0 if write.mode == "none" else 2.0 * (z @ write.gain[lane]).sigmoid()
        if write.mode == "e1":
            x = x * (1 - mask[:, :, lane] * (z @ write.erase[lane] + write.bias[lane]).sigmoid())
        if write.mode == "rank1":
            direction = torch.nn.functional.normalize(z @ write.direction[lane], dim=-1)
            beta = 2 * (z @ write.strength[lane] + write.bias[lane]).sigmoid()
            x = x - mask[:, :, lane] * beta.unsqueeze(-1) * (x * direction).sum(-1, keepdim=True) * direction
        refs.append(x + scale[:, :, lane] * gain * update)
    torch.testing.assert_close(write(state, delta, mask, scale), torch.stack(refs, dim=2), atol=1e-5, rtol=0)


def test_diagonal_matches_recurrence():
    from series_model import DiagonalGroup

    value = torch.randn(2, 14, 3, 8)
    model = DiagonalGroup(3, 8, 4)
    all_lanes = []
    for unit in range(3):
        decay = model.logit_decay[unit].sigmoid()
        drive = (value[:, :, unit] @ model.up[unit].T).tanh()
        state = torch.zeros_like(drive[:, 0])
        lane = []
        for t in range(drive.shape[1]):
            state = decay * state + (1 - decay) * drive[:, t]
            lane.append(state @ model.down[unit].T)
        all_lanes.append(torch.stack(lane, dim=1))
    torch.testing.assert_close(model(value), torch.stack(all_lanes, dim=2), atol=1e-5, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_zoo_pruning(device):
    from series_model import specialize_for_mask

    task = Gate0(device=device, layout=LONG)
    model, _ = build("many24-zoo", task, 132_000)
    model.to(device).eval()
    mask = (torch.arange(23, device=device) % 3 == 0).float()
    model.lane_override = mask
    sample = task.heldout(3).tokens
    slim = specialize_for_mask(model, mask)
    torch.testing.assert_close(slim(sample)[0][-1], model(sample)[0][-1], atol=1e-5, rtol=0)
    assert sum(len(getattr(block, f"units_{kind}")) for block in slim.blocks for kind in block.groups) == int(mask.sum()) * 2


def test_untied_control_has_identical_initial_output_without_parameter_sharing():
    task = Gate0()
    tokens = task.heldout(2).tokens
    torch.manual_seed(5)
    tied, _ = build("loop", task, 132_000, fixed_hidden=300)
    torch.manual_seed(5)
    untied, _ = build("stack4-untied", task, 132_000, fixed_hidden=300)
    assert len(untied.blocks) == 4
    assert untied.blocks[0].read_gate.data_ptr() != untied.blocks[2].read_gate.data_ptr()
    for i in range(2):
        assert torch.equal(untied.blocks[i].sources, untied.blocks[i + 2].sources)
    torch.testing.assert_close(tied(tokens)[0][-1], untied(tokens)[0][-1], rtol=0, atol=0)


def test_zoo_seed_and_penalty():
    task = Gate0()
    model, _ = build("many24-zoo", task, 132_000)
    tokens = task.heldout(2).tokens
    torch.manual_seed(47)
    output, detail = model(tokens)
    torch.manual_seed(47)
    repeat, _ = model(tokens)
    assert torch.equal(output[-1], repeat[-1])
    detail["penalty"].backward()
    assert (model.log_alpha.grad > 0).all()


def test_overwrite_oracle_uses_latest_value():
    from tasks import OVERWRITE, overwrite_control

    task = Gate0(layout=OVERWRITE)
    batch = task.heldout(4096)
    assert torch.equal(oracle(batch.tokens, OVERWRITE), batch.labels)
    stale_changed, revised = overwrite_control(batch.tokens, OVERWRITE)
    assert 0.47 < revised.float().mean().item() < 0.53
    assert torch.equal(oracle(stale_changed, OVERWRITE), batch.labels)
    latest_changed = change_pair_value(batch.tokens, True, OVERWRITE)
    expected = batch.labels.clone()
    expected[:, 1] ^= 1
    assert torch.equal(oracle(latest_changed, OVERWRITE), expected)
