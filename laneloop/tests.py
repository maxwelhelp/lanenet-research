"""Проверки перед запуском сетки.

1. Таблица параметров по вариантам и задачам.
2. Каузальность: возмущение токена t+1 не меняет логиты на позициях <= t.
3. Тождество при старте: если все операторы и FFN занулены, модель обязана
   быть обычным остаточным проходом (логиты = head(norm(prologue))).
4. Инициализация гейтов: e ~ 0.018, g ~ 1, theta = 0, exit_w = 0.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import HETERO, LaneConfig, LaneLoop, build  # noqa: E402
from tasks import FuncCompose, MQAR  # noqa: E402

VARIANTS = ("B0", "B1", "B2", "B3", "L1", "L2", "L3", "L4", "L5")


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def param_table(target: int = 1_500_000):
    print(f"{'task':6s} {'variant':8s} {'hidden':>7s} {'params':>10s} {'+/- %':>7s}")
    rows = []
    for task_name, task in (("fk", FuncCompose(device="cpu")),
                            ("mqar", MQAR(device="cpu")),
                            ("text8", None)):
        if task is None:
            vocab, max_len = 27, 128
        else:
            vocab, max_len = task.vocab_size, task.max_len
        for v in VARIANTS:
            lo = n_params(build(v, vocab, max_len, 64))
            hi = n_params(build(v, vocab, max_len, 256))
            slope = (hi - lo) / 192
            h = max(32, int(round(64 + (target - lo) / slope)))
            m = build(v, vocab, max_len, h)
            p = n_params(m)
            rows.append((task_name, v, h, p))
            print(f"{task_name:6s} {v:8s} {h:7d} {p:10d} {100*(p-target)/target:+7.2f}")
    return rows


def test_causality():
    torch.manual_seed(0)
    vocab, max_len = 41, 10
    toks = torch.randint(0, 32, (2, max_len))
    toks2 = toks.clone()
    toks2[:, 5] = (toks2[:, 5] + 7) % 32
    ok = True
    for v in VARIANTS:
        m = build(v, vocab, max_len, 128).eval()
        with torch.no_grad():
            a = m(toks)[0][-1]
            b = m(toks2)[0][-1]
        diff = (a[:, :5] - b[:, :5]).abs().max().item()
        print(f"causality {v:3s}: max|dlogit| at t<5 = {diff:.2e}")
        ok &= diff < 1e-5
    return ok


def _zero_ops(model):
    """Обнуляет все линейные слои внутри операторов полос и выход FFN."""
    for op in model.ops:
        for mod in op.modules():
            if isinstance(mod, torch.nn.Linear):
                torch.nn.init.zeros_(mod.weight)
        for name in ("w", "rho"):
            if hasattr(op, name):
                getattr(op, name).data.zero_()
    torch.nn.init.zeros_(model.ffn.down.weight)


def test_identity():
    torch.manual_seed(1)
    cfg = LaneConfig(vocab_size=41, max_len=10, ffn_hidden=128, n_cycles=2,
                     erase="none", skip_op="zero")
    m = LaneLoop(cfg).eval()
    _zero_ops(m)
    toks = torch.randint(0, 32, (2, 10))
    with torch.no_grad():
        x = m.tok_emb(toks) + m.pos_emb.weight[None, :10]
        for blk in m.prologue:
            x = blk(x)
        B, T = toks.shape
        lanes = x.reshape(B, T, cfg.n_lanes, cfg.d_lane).permute(2, 0, 1, 3)
        w = torch.softmax(m.exit_w[0], 0).view(-1, 1, 1, 1)
        ref = m.head(m.final_norm((lanes * w).sum(0)))
        got = m(toks)[0][-1]
    err = (ref - got).abs().max().item()
    print(f"identity: max|logit - head(norm(prologue))| = {err:.2e}")
    return err < 1e-5


def test_gate_init():
    cfg = LaneConfig(vocab_size=41, max_len=10, ffn_hidden=128, n_cycles=2)
    m = LaneLoop(cfg)
    torch.nn.init.zeros_(m.write_norm.weight)  # не влияет на гейты
    z = torch.full((1, 4, cfg.d_lane), 0.0)
    we, wg = m.gates1
    e = torch.sigmoid(we[2](z) - 4.0).mean().item()
    g = (2.0 * torch.sigmoid(wg[2](z))).mean().item()
    print(f"init geras: e={e:.4f} (ожидается ~0.018), g={g:.4f} (ожидается 1.0), "
          f"theta={m.theta.abs().max().item():.1e}, "
          f"exit={torch.softmax(m.exit_w[0], 0).tolist()}")
    return abs(e - 0.018) < 1e-3 and abs(g - 1.0) < 1e-3 and m.theta.abs().max() == 0


def test_finite():
    torch.manual_seed(2)
    ok = True
    for v in VARIANTS:
        for vocab, max_len, T in ((41, 10, 10), (65, 33, 33), (27, 32, 32)):
            m = build(v, vocab, max_len, 128).eval()
            toks = torch.randint(0, min(vocab, 32), (4, T))
            with torch.no_grad():
                out = m(toks)[0][-1]
            fin = torch.isfinite(out).all().item()
            ok &= fin
            print(f"finite {v:3s} vocab={vocab:3d} T={T:3d}: {fin} "
                  f"logit_std={out.std().item():.3f}")
    return ok


if __name__ == "__main__":
    print("== таблица параметров ==")
    param_table()
    print("\n== каузальность ==")
    r1 = test_causality()
    print("\n== тождество при старте ==")
    r2 = test_identity()
    print("\n== инициализация гейтов ==")
    r3 = test_gate_init()
    print("\n== конечность ==")
    r4 = test_finite()
    print(f"\nИТОГ: causality={r1} identity={r2} gates={r3} finite={r4}")
    sys.exit(0 if all((r1, r2, r3, r4)) else 1)
