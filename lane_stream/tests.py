"""Проверки Gate 0.

1. Таблица параметров (цель 900k, ±1%).
2. Каузальность всех 5 моделей.
3. Векторизация = эталон по полосам (atol 1e-5).
4. Генератор: оракул 100%, случайный предиктор на уровне шанса, число целей.
5. Гейты при старте: mean(e)=0.018, mean(g)=1.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import (AttnGroup, ConvGroup, DeltaGroup, build, chunk_gated_delta)  # noqa: E402
from tasks import Gate0, loss_and_acc, N_LOCAL, N_ASK, N_REG, REG_OPS  # noqa: E402

VARIANTS = ("B0", "H_alt", "B3", "L1", "L1_noE")


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def param_table(target=900_000):
    task = Gate0(device="cpu")
    print(f"{'variant':8s} {'hidden':>7s} {'params':>9s} {'+/- %':>7s}")
    for v in VARIANTS:
        lo = n_params(build(v, task.vocab_size, task.max_len, 64))
        hi = n_params(build(v, task.vocab_size, task.max_len, 256))
        slope = (hi - lo) / 192
        h = max(32, int(round(64 + (target - lo) / slope)))
        m = build(v, task.vocab_size, task.max_len, h)
        print(f"{v:8s} {h:7d} {n_params(m):9d} {100*(n_params(m)-target)/target:+7.2f}")


def test_causality():
    torch.manual_seed(0)
    task = Gate0(device="cpu")
    toks, _ = task.eval_set(2)
    toks2 = toks.clone()
    toks2[:, 30] = (toks2[:, 30] + 7) % 40
    ok = True
    for v in VARIANTS:
        m = build(v, task.vocab_size, task.max_len, 128).eval()
        with torch.no_grad():
            a = m(toks)[0][-1]
            b = m(toks2)[0][-1]
        d = (a[:, :30] - b[:, :30]).abs().max().item()
        print(f"causality {v:7s}: max|dlogit| t<30 = {d:.2e}")
        ok &= d < 1e-5
    return ok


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
        outs.append(mod.O[p] @ o.transpose(1, 2).reshape(B, T, mod.d_op).transpose(0, 1)
                    if False else (o.transpose(1, 2).reshape(B, T, mod.d_op) @ mod.O[p].T))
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


def test_vectorized():
    torch.manual_seed(3)
    B, T, d = 3, 17, 32
    ok = True
    groups = [("attn", AttnGroup(2, d, 64, 2), lambda m, u: _ref_attn(m, u)),
              ("conv", ConvGroup(2, d, 64, 4), lambda m, u: _ref_conv(m, u)),
              ("delta", DeltaGroup(2, d, 64, 2, [0.999, 0.9]),
               lambda m, u: _ref_delta(m, u))]
    for name, mod, ref in groups:
        u = torch.randn(B, T, 2, d)
        with torch.no_grad():
            a = mod(u)
            b = ref(mod, u)
        err = (a - b).abs().max().item()
        print(f"vectorized {name:6s}: max|diff| = {err:.2e}")
        ok &= err < 1e-5
    return ok


def test_chunk_vs_naive():
    torch.manual_seed(4)
    BH, T, dh = 6, 37, 16
    q = torch.nn.functional.normalize(torch.randn(BH, T, dh), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(BH, T, dh), dim=-1)
    v = torch.randn(BH, T, dh)
    ok = True
    for name, alpha in (("0.999", torch.exp(-F.softplus(torch.randn(BH, T) - 6.9))),
                        ("0.9", torch.full((BH, T), 0.9))):
        beta = torch.sigmoid(torch.randn(BH, T))
        S = torch.zeros(BH, dh, dh)
        outs = []
        for t in range(T):
            kt = k[:, t]
            at = alpha[:, t].view(-1, 1, 1)
            bt = beta[:, t].view(-1, 1, 1)
            read = torch.bmm(S, kt.unsqueeze(-1))
            S = at * (S - bt * read * kt.unsqueeze(-2)) + bt * v[:, t].unsqueeze(-1) * kt.unsqueeze(-2)
            outs.append(torch.bmm(S, q[:, t].unsqueeze(-1)).squeeze(-1))
        ref = torch.stack(outs, 1)
        for c in (4, 16, 32):
            err = (ref - chunk_gated_delta(q, k, v, alpha, beta, c)).abs().max().item()
            print(f"chunk {name} C={c}: max|diff| = {err:.2e}")
            ok &= err < 1e-4
    return ok


def test_generator():
    task = Gate0(device="cpu")
    toks, tgt = task.eval_set(64)
    ok = True
    # local: восстановить правило из токенов
    x = toks[:, 17:57] - 33
    ok &= torch.equal(x[:, 3:], tgt["local"][1] - 33)
    ok &= torch.equal(x[:, 3:], (x[:, 2:-1] + 2 * x[:, :-3]) % 8)
    # recall: пары из facts, ответ в ask
    facts = {k.item(): v.item() for k, v in zip(toks[0, 0:16:2], toks[0, 1:16:2])}
    order_ok = True
    for j in range(N_ASK):
        k = toks[0, 95 + 3 * j + 1].item()
        v = toks[0, 95 + 3 * j + 2].item()
        order_ok &= facts.get(k) == v
    print(f"generator: local-rule {bool(ok)} recall-pairs {order_ok}")
    ok &= order_ok
    # register: переиграть операции
    regs = {}
    reg_ok = True
    for j in range(REG_OPS):
        p = 58 + 3 * j
        op, r, v = toks[0, p].item(), toks[0, p + 1].item() - 41, toks[0, p + 2].item()
        if op == 45:
            regs[r] = v
        elif op == 46:
            reg_ok &= regs.get(r) == v
    print(f"generator: register-replay {reg_ok}")
    ok &= reg_ok
    # шанс случайного предиктора
    n = 1024
    toks, tgt = task.eval_set(n)
    rand = {b: torch.randint(lo, hi, (n * tgt[b][0].shape[1],))
            for b, (lo, hi) in (("local", (33, 41)), ("register", (17, 33)),
                                ("recall", (17, 33)))}
    acc = {}
    for b in ("local", "register", "recall"):
        pos, y = tgt[b]
        valid = pos >= 0
        acc[b] = ((rand[b].view(y.shape) == y) & valid).sum().item() / valid.sum().item()
    print(f"generator: random acc {acc}")
    ok &= abs(acc["local"] - 1 / 8) < 0.05
    ok &= abs(acc["register"] - 1 / 16) < 0.05
    # число целей
    counts = {b: int((tgt[b][0] >= 0).sum()) for b in tgt}
    print(f"generator: targets {counts} (local={N_LOCAL-3} на пример, "
          f"recall={N_ASK}, register<= {N_REG})")
    ok &= counts["local"] == n * (N_LOCAL - 3)
    return ok


def test_gates():
    task = Gate0(device="cpu")
    m = build("L1", task.vocab_size, task.max_len, 128)
    b = m.blocks[0]
    z = torch.randn(4, 9, m.cfg.n_lanes, m.cfg.d_lane)
    e = torch.sigmoid(torch.einsum("btid,ide->btie", z, b.we) - 4.0)
    g = 2.0 * torch.sigmoid(torch.einsum("btid,ide->btie", z, b.wg))
    e = e * b.emask
    g = g * b.gmask + (1 - b.gmask)
    print(f"gates: mean e(lanes1..)={e[:, :, 1:].mean().item():.4f} "
          f"mean g={g.mean().item():.4f} lane0 e={e[:, :, 0].abs().max().item():.1e}")
    return abs(e[:, :, 1:].mean().item() - 0.018) < 1e-3 and \
        abs(g.mean().item() - 1.0) < 1e-3 and e[:, :, 0].abs().max() == 0


if __name__ == "__main__":
    print("== параметры (цель 900k) ==")
    param_table()
    print("\n== каузальность ==")
    r1 = test_causality()
    print("\n== векторизация ==")
    r2 = test_vectorized()
    print("\n== чанки ==")
    r2b = test_chunk_vs_naive()
    print("\n== генератор ==")
    r3 = test_generator()
    print("\n== гейты ==")
    r4 = test_gates()
    print(f"\nИТОГ: causality={r1} vectorized={r2} chunk={r2b} generator={r3} gates={r4}")
    sys.exit(0 if all((r1, r2, r2b, r3, r4)) else 1)
