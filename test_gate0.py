import math

import pytest
import torch
from torch.nn import functional as F

from model import AttnGroup, ConvGroup, DeltaGroup, MLPGroup, VARIANTS, chunk_gated_delta
from tasks import ANSWER, COUNT, QUERIES, Gate0, change_pair_value, oracle, readouts
from train import macs_per_token, matched, parameter_count


torch.set_num_threads(2)


def _ref_attn(mod, u):
    B, T, k, d = u.shape
    outs = []
    for p in range(k):
        qkv = u[:, :, p] @ mod.W[p].T
        q, kk, v = qkv.split(mod.d_op, dim=-1)
        q = q.view(B, T, mod.h, mod.dh).transpose(1, 2)
        kk = kk.view(B, T, mod.h, mod.dh).transpose(1, 2)
        v = v.view(B, T, mod.h, mod.dh).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, kk, v, is_causal=True)
        outs.append(o.transpose(1, 2).reshape(B, T, mod.d_op) @ mod.O[p].T)
    return torch.stack(outs, 2)


def _ref_conv(mod, u):
    B, T, k, d = u.shape
    outs = []
    for p in range(k):
        a = u[:, :, p] @ mod.A[p].T
        b = u[:, :, p] @ mod.B[p].T
        w = mod.dw.weight[p * mod.d_op:(p + 1) * mod.d_op]
        bias = mod.dw.bias[p * mod.d_op:(p + 1) * mod.d_op]
        bb = F.conv1d(F.pad(b.transpose(1, 2), (mod.kernel - 1, 0)),
                      w, bias, groups=mod.d_op)[:, :, :T].transpose(1, 2)
        outs.append((F.silu(a) * bb) @ mod.O[p].T)
    return torch.stack(outs, 2)


def _ref_delta(mod, u):
    B, T, k, d = u.shape
    outs = []
    for p in range(k):
        x = u[:, :, p] @ mod.W[p].T                      # [B,T,3*d_op]
        w = mod.dw.weight[p * 3 * mod.d_op:(p + 1) * 3 * mod.d_op]
        bias = mod.dw.bias[p * 3 * mod.d_op:(p + 1) * 3 * mod.d_op]
        x = F.conv1d(F.pad(x.transpose(1, 2), (3, 0)), w, bias,
                     groups=3 * mod.d_op)[:, :, :T].transpose(1, 2)
        x = F.silu(x.view(B, T, 3, mod.d_op))
        q = F.normalize(x[:, :, 0].view(B, T, mod.h, mod.dh), dim=-1).transpose(1, 2)
        kk = F.normalize(x[:, :, 1].view(B, T, mod.h, mod.dh), dim=-1).transpose(1, 2)
        v = x[:, :, 2].view(B, T, mod.h, mod.dh).transpose(1, 2)
        beta = torch.sigmoid(u[:, :, p] @ mod.Wb[p].T + mod.bb[p])
        alpha = torch.exp(-F.softplus(u[:, :, p] @ mod.Wa[p].T + mod.ba[p]))
        S = u.new_zeros(B, mod.h, mod.dh, mod.dh)
        o = []
        for t in range(T):
            kt = kk[:, :, t]
            vt = v[:, :, t]
            at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
            bt = beta[:, t].unsqueeze(-1).unsqueeze(-1)
            read = torch.einsum("bhvk,bhk->bhv", S, kt).unsqueeze(-1)
            S = at * (S - bt * read * kt.unsqueeze(-2)) + bt * vt.unsqueeze(-1) * kt.unsqueeze(-2)
            o.append(torch.einsum("bhvk,bhk->bhv", S, q[:, :, t]))
        o = torch.stack(o, 2).transpose(1, 2).reshape(B, T, mod.d_op)
        o = F.rms_norm(o, (mod.d_op,)) * torch.sigmoid(u[:, :, p] @ mod.Wg[p].T + mod.bg[p])
        outs.append(o @ mod.O[p].T)
    return torch.stack(outs, 2)


def test_oracle_and_counterfactuals():
    batch = Gate0().heldout(4096)
    assert batch.labels.shape == (4096, len(QUERIES))
    assert torch.equal(batch.tokens[:, [q + 1 for q in QUERIES]],
                       torch.full_like(batch.labels, ANSWER))
    assert torch.equal(oracle(batch.tokens), batch.labels)
    expected = batch.labels.clone()
    expected[:, 1] ^= 1
    assert torch.equal(oracle(change_pair_value(batch.tokens, selected=True)), expected)
    assert torch.equal(oracle(change_pair_value(batch.tokens, selected=False)), batch.labels)
    mirrored = batch.tokens.clone()
    mirrored[:, 33:37] = 3 - mirrored[:, 33:37].flip(1)
    assert torch.equal(oracle(mirrored), batch.labels)
    random = torch.randint(2, batch.labels.shape, generator=torch.Generator().manual_seed(72))
    assert ((random == batch.labels).float().mean(dim=0) - 0.5).abs().max() < 1.5 / math.sqrt(len(random))
    assert (batch.labels.float().mean(dim=0) - 0.5).abs().max() < 0.03
    bit_count = (batch.tokens[:, COUNT] >= 2).sum(dim=1)
    assert bit_count.unique().tolist() == list(range(6))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@torch.no_grad()
def test_causal_and_target_independence(variant, device):
    torch.manual_seed(0)
    task = Gate0(device=device)
    model, _ = matched(variant, task)
    model.to(device).eval()
    tokens = task.heldout(3).tokens
    original = model(tokens)[0][-1]
    # Change each one separately so earlier replacements cannot affect a later readout.
    for position in (3, 27, *(query + 1 for query in QUERIES)):
        edited = tokens.clone()
        edited[:, position] = (edited[:, position] + 1) % task.vocab_size
        changed = model(edited)[0][-1]
        torch.testing.assert_close(changed[:, :position], original[:, :position], rtol=0, atol=1e-5)
    assert readouts(original).shape == (len(tokens), len(QUERIES), 2)


def _ref_mlp(mod, x):
    return torch.stack([
        (F.silu(x[:, :, i] @ mod.gate[i].T) * (x[:, :, i] @ mod.up[i].T)) @ mod.down[i].T
        for i in range(x.shape[2])
    ], dim=2)


@pytest.mark.parametrize("operator,reference", [
    (AttnGroup(3, 16, 16, 2), _ref_attn),
    (ConvGroup(3, 16, 16, 4), _ref_conv),
    (DeltaGroup(3, 16, 16, 2, [0.999, 0.9, 1e-10]), _ref_delta),
    (MLPGroup(3, 16, 16), _ref_mlp),
])
def test_grouped_operator(operator, reference):
    x = torch.randn(2, 37, 3, 16, generator=torch.Generator().manual_seed(3))
    torch.testing.assert_close(operator(x), reference(operator, x), rtol=0, atol=1e-5)


@pytest.mark.parametrize("chunk", [1, 4, 16, 32])
def test_chunk_delta(chunk):
    generator = torch.Generator().manual_seed(2)
    q, k, v = (torch.randn(3, 37, 8, generator=generator) for _ in range(3))
    k = F.normalize(k, dim=-1)
    alpha = torch.full((3, 37), 0.999)
    alpha[1, ::2] = 0.1
    alpha[2, 1::2] = 1e-20
    beta = torch.rand(3, 37, generator=generator)
    state = q.new_zeros(3, 8, 8)
    outputs = []
    for t in range(q.size(1)):
        key = k[:, t, :, None]
        state = alpha[:, t, None, None] * state
        update = beta[:, t, None, None] * (v[:, t, :, None] - state @ key)
        state = state + update @ key.transpose(1, 2)
        outputs.append((state @ q[:, t, :, None]).squeeze(-1))
    torch.testing.assert_close(chunk_gated_delta(q, k, v, alpha, beta, chunk),
                               torch.stack(outputs, dim=1), rtol=0, atol=1e-4)


@pytest.mark.parametrize("variant", ["L1", "L1-erase"])
def test_read_write_anchor(variant):
    model, _ = matched(variant, Gate0())
    block = model.blocks[0]
    state = torch.randn(2, 9, 6, 16)
    normalized = state * block.rgain * torch.rsqrt(state.square().mean(-1, keepdim=True) + 1e-6)
    ref = []
    for index, row in enumerate(block.theta + block.mask):
        weighted = sum(weight * normalized[:, :, j] for j, weight in enumerate(row.softmax(0)))
        ref.append(weighted * (normalized[:, :, index + 1] @ block.Wr[index] + 2).sigmoid())
    torch.testing.assert_close(block.read(state), torch.stack(ref, dim=2), rtol=0, atol=1e-5)
    assert torch.equal(block(state)[:, :, 0], state[:, :, 0])
    expected = state[:, :, 1:]
    zero = torch.zeros_like(expected)
    for second in (False, True):
        if variant == "L1-erase":
            factor = 1 - torch.tensor(-4.0).sigmoid()
            assert abs((1 - factor).item() - 0.018) < 0.001
        else:
            factor = 1
        assert torch.equal(block._write(expected, zero, second), factor * expected)
        delta = torch.randn_like(expected)
        assert torch.equal(block._write(expected, delta, second), factor * expected + delta)
        if variant == "L1-erase":
            with torch.no_grad():
                (block.be2 if second else block.be).add_(0.25)
            changed = 1 - torch.tensor(-3.75).sigmoid()
            assert torch.equal(block._write(expected, delta, second), changed * expected + delta)


def test_seed():
    first = Gate0(seed=12).sample(24)
    second = Gate0(seed=12).sample(24)
    assert torch.equal(first.tokens, second.tokens)
    assert torch.equal(first.labels, second.labels)
    torch.manual_seed(12)
    a, _ = matched("L1", Gate0())
    torch.manual_seed(12)
    b, _ = matched("L1", Gate0())
    assert torch.equal(a(first.tokens)[0][-1], b(second.tokens)[0][-1])


@pytest.mark.parametrize("variant", VARIANTS)
def test_parameter_and_mac_budget(variant):
    task = Gate0()
    model, hidden = matched(variant, task)
    assert abs(parameter_count(model) / 130_000 - 1) < 0.03
    actual = macs_per_token(model, task.heldout(2).tokens)
    assert 100_000 < actual < 160_000
    if variant == "B0":
        width = model.tok_emb.embedding_dim
        expected = (width * task.vocab_size + len(model.blocks) *
                    (4 * width**2 + 2 * width * hidden + 2 * width * task.max_len))
        assert actual == expected
