"""Gate 0: обучение одной модели на смешанном потоке.

  python train.py --variant L1 --seed 0 --steps 6000
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import build                 # noqa: E402
from tasks import Gate0, loss_and_acc   # noqa: E402

VARIANTS = ("B0", "H_alt", "B3", "L1", "L1_noE")
BLOCKS = ("local", "register", "recall")


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def build_matched(variant, task, target, **kw):
    lo = n_params(build(variant, task.vocab_size, task.max_len, 64, **kw))
    hi = n_params(build(variant, task.vocab_size, task.max_len, 256, **kw))
    slope = (hi - lo) / 192
    hidden = max(32, int(round(64 + (target - lo) / max(slope, 1e-9))))
    m = build(variant, task.vocab_size, task.max_len, hidden, **kw)
    return m, hidden, n_params(m)


@torch.no_grad()
def evaluate(model, task, n=2048):
    model.eval()
    toks, tgt = task.eval_set(n)
    logits = model(toks)[0][-1]
    _, acc = loss_and_acc(logits, tgt)
    return acc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--window", type=int, default=0)
    p.add_argument("--hidden", type=int, default=None)
    p.add_argument("--target-params", type=int, default=900_000)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-n", type=int, default=1024)
    p.add_argument("--tag", default="gate0")
    p.add_argument("--preset", default="easy", choices=("easy", "hard", "long", "brutal"))
    p.add_argument("--out", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task = Gate0(seed=args.seed, device=device, preset=args.preset)
    if args.hidden:
        model = build(args.variant, task.vocab_size, task.max_len, args.hidden,
                      n_layers=args.layers, window=args.window)
        hidden, params = args.hidden, n_params(model)
    else:
        model, hidden, params = build_matched(
            args.variant, task, args.target_params,
            n_layers=args.layers, window=args.window)
    model.to(device)
    print(f"{args.variant} seed={args.seed} params={params} hidden={hidden}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=args.wd)
    warm = min(200, args.steps // 10)
    ema = None
    first90 = {b: None for b in BLOCKS}
    eq_step = None
    eq_acc = None
    curve = []
    acc_at = {}
    t0 = time.time()
    batch = args.batch
    for step in range(1, args.steps + 1):
        lr = (args.lr * (step + 1) / warm if step < warm else
              args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(
                  math.pi * (step - warm) / max(1, args.steps - warm)))))
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        toks, tgt = task.sample(batch)
        logits = model(toks)[0]
        loss, _ = loss_and_acc(logits[0], tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if step % 200 == 0:                                   # авто-падение батча
            sp = (time.time() - t0) / step
            if sp > 0.6 and batch == 64:
                batch = 32
                print(f"slow {sp:.2f}s/step -> batch 32", flush=True)
        if step % args.eval_every == 0 or step == 1:
            acc = evaluate(model, task, n=args.eval_n)
            acc["mean"] = sum(acc[b] for b in BLOCKS) / 3
            curve.append({"step": step, "ema": ema, **acc})
            for b in BLOCKS:
                if first90[b] is None and acc[b] >= 0.9:
                    first90[b] = step
            if eq_step is None and ema is not None and ema <= 0.1:
                eq_step, eq_acc = step, acc
            if step in (1000, 2000, 4000, 6000):
                acc_at[step] = acc
            print(f"[{args.variant} s{args.seed}] {step} ema {ema:.4f} "
                  f"mean {acc['mean']:.3f} l {acc['local']:.3f} r {acc['register']:.3f} "
                  f"q {acc['recall']:.3f}", flush=True)

    final = evaluate(model, task)
    res = dict(task="gate0", variant=args.variant, seed=args.seed, params=params,
               hidden=hidden, steps=args.steps, batch=batch, lr=args.lr,
               seconds=round(time.time() - t0, 1),
               acc_at=acc_at, first90=first90, eq_step=eq_step, eq_acc=eq_acc,
               final=final, curve=curve)
    out = Path(args.out) if args.out else (
        HERE / "results" / f"gate0_{args.variant}_{args.tag}_{args.preset}_s{args.seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"saved {out} final={ {k: round(v, 4) for k, v in final.items()} }", flush=True)


if __name__ == "__main__":
    main()
