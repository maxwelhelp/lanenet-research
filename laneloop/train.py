"""Обучение одной модели одного варианта на одной задаче.

Пример:
  python train.py --task fk --variant L3 --seed 0 --steps 3000
  python train.py --task text8 --variant B0 --seed 1 --steps 2000 --batch 32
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
from model import build          # noqa: E402
from tasks import make_task      # noqa: E402

VARIANTS = ("B0", "B1", "B2", "B3", "L1", "L2", "L3", "L4", "L5")


def n_params(m) -> int:
    return sum(p.numel() for p in m.parameters())


def build_matched(variant: str, task, target: int, **kw):
    """Подбирает ffn_hidden так, чтобы число параметров попало в ±3% от target."""
    lo = n_params(build(variant, task.vocab_size, task.max_len, 64, **kw))
    hi = n_params(build(variant, task.vocab_size, task.max_len, 256, **kw))
    slope = (hi - lo) / (256 - 64)
    hidden = int(round(64 + (target - lo) / max(slope, 1e-9)))
    hidden = max(hidden, 32)
    model = build(variant, task.vocab_size, task.max_len, hidden, **kw)
    return model, hidden, n_params(model)


def loss_from_logits(logits, y, pos, lam: float):
    total = None
    R = len(logits)
    for r, lg in enumerate(logits):
        if pos is None:
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        else:
            ce = F.cross_entropy(lg[torch.arange(lg.shape[0], device=lg.device), pos], y)
        w = 1.0 if r == R - 1 else lam
        total = ce * w if total is None else total + w * ce
    return total


@torch.no_grad()
def evaluate(model, task, lam: float = 0.3):
    model.eval()
    if task.name == "text8":
        tot, n = 0.0, 0
        for toks, y in task.eval_batches():
            lg = model(toks)[0][-1]
            tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1),
                                   reduction="sum").item()
            n += y.numel()
        return {"bpc": tot / n / math.log(2)}
    out = {}
    for name, (toks, y, pos) in task.eval_sets().items():
        lg = model(toks)[0][-1]
        pred = lg[torch.arange(len(pos), device=lg.device), pos].argmax(-1)
        out[name] = (pred == y).float().mean().item()
    return out


@torch.no_grad()
def lane_diagnostics(model, task, lam: float = 0.3):
    """ΔCE при обнулении полосы + статистика гейтов/норм."""
    out = {"lane_drop": {}, "lane_norm": None, "exit_w": None}
    if task.name == "text8":
        toks, y = next(iter(task.eval_batches(batch=16, n_batches=1)))
        pos = None
    else:
        toks, y, pos = task.eval_sets(n=512)["k2" if task.name == "fk" else "n16"]
    model.eval()

    def ce():
        lg = model(toks)[0][-1]
        if pos is None:
            return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)).item()
        return F.cross_entropy(
            lg[torch.arange(lg.shape[0], device=lg.device), pos], y).item()

    base = ce()
    n_lanes = model.cfg.n_lanes
    for i in range(n_lanes):
        model.ablate_lane = i
        out["lane_drop"][f"lane{i}"] = ce() - base
        model.ablate_lane = None
    _, info = model(toks, diag=True)
    if info.get("lane_norm"):
        out["lane_norm"] = info["lane_norm"][-1].tolist()
    if info.get("exit_w") is not None:
        out["exit_w"] = info["exit_w"].tolist()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=("fk", "mqar", "text8"))
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--lam", type=float, default=0.3)
    p.add_argument("--cycles", type=int, default=None)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--d-lane", type=int, default=32)
    p.add_argument("--lanes", type=int, default=6)
    p.add_argument("--hidden", type=int, default=None,
                   help="если задано, ffn_hidden фиксировано, выравнивание не делается")
    p.add_argument("--target-params", type=int, default=1_500_000)
    p.add_argument("--skip-op", default="copy", choices=("copy", "zero"))
    p.add_argument("--report-every", type=int, default=500)
    p.add_argument("--diag", action="store_true")
    p.add_argument("--tag", default="main")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task = make_task(args.task, device=device, data_dir=str(HERE / "data"))
    kw = dict(d_model=args.d_model, d_lane=args.d_lane, n_lanes=args.lanes,
              n_layers=args.layers, cycles=args.cycles, skip_op=args.skip_op)
    if args.hidden is not None:
        model = build(args.variant, task.vocab_size, task.max_len, args.hidden, **kw)
        hidden, params = args.hidden, n_params(model)
    else:
        model, hidden, params = build_matched(args.variant, task, args.target_params, **kw)
    model.to(device)
    model.ablate_lane = None

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=args.wd)
    warm = min(100, max(1, args.steps // 20))

    def lr_at(step):
        if step < warm:
            return args.lr * (step + 1) / warm
        t = (step - warm) / max(1, args.steps - warm)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t)))

    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = lr_at(step)
        for grp in opt.param_groups:
            grp["lr"] = lr
        model.train()
        toks, y, pos = task.sample(args.batch)
        logits = model(toks)[0]
        loss = loss_from_logits(logits, y, pos, args.lam)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.report_every == 0 or step == 1:
            print(f"[{args.variant} {args.task} s{args.seed}] step {step}/{args.steps} "
                  f"loss {loss.item():.4f} lr {lr:.2e} "
                  f"{(time.time() - t0) / step:.3f}s/step", flush=True)

    eval_out = evaluate(model, task, args.lam)
    result = dict(task=args.task, variant=args.variant, seed=args.seed,
                  params=params, hidden=hidden, steps=args.steps, batch=args.batch,
                  lr=args.lr, lam=args.lam, cycles=args.cycles, layers=args.layers,
                  d_model=args.d_model, d_lane=args.d_lane, lanes=args.lanes,
                  skip_op=args.skip_op, seconds=round(time.time() - t0, 1),
                  eval=eval_out)
    if args.diag and (args.variant.startswith("L") or args.variant == "B3"):
        try:
            result["diag"] = lane_diagnostics(model, task, args.lam)
        except Exception as exc:                       # диагностика не должна ронять прогон
            result["diag_error"] = repr(exc)
    out = Path(args.out) if args.out else (
        HERE / "results" / f"{args.task}_{args.variant}_{args.tag}_s{args.seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"saved {out}: params={params} hidden={hidden} "
          f"eval={ {k: round(v, 4) for k, v in eval_out.items()} }", flush=True)


if __name__ == "__main__":
    main()
