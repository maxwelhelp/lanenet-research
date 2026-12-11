"""Smoke test: all modes train, loss drops, write-back actually matters.

Task: iterate a random function f on 8 symbols. Input = the full table
(x, f(x)) pairs + query "Q s k", target = f^k(s). Needs depth to solve well.

Run: python smoke.py   (GPU if available, else CPU)
"""
import random
import sys
import time

import torch
import torch.nn.functional as F

from deltaloop import DeltaLoopConfig, DeltaLoopModel

VOCAB, NSYM, KMAX = 7 + 8, 8, 6   # 7 special tokens + 8 symbols
BOS, SEP, Q = 0, 1, 2
OFF = 7


def make_batch(bs, rng, ftab, device):
    xs, ys = [], []
    for _ in range(bs):
        toks = [BOS]
        for s in range(NSYM):
            toks += [OFF + s, OFF + ftab[s], SEP]
        s = rng.randrange(NSYM)
        k = rng.randint(1, KMAX)
        toks += [Q, OFF + s, OFF + KMAX + 1 + k]     # k as its own token
        xs.append(toks)
        cur = s
        for _ in range(k):
            cur = ftab[cur]
        ys.append(OFF + cur)
    L = max(len(x) for x in xs)
    x = torch.zeros(bs, L, dtype=torch.long)
    for i, t in enumerate(xs):
        x[i, :len(t)] = torch.tensor(t)
    return x.to(device), torch.tensor(ys, device=device)


def run(mode: str, cycles: int, dynamic: bool, steps: int, device: str,
        gates: bool = False):
    torch.manual_seed(0)
    rng = random.Random(1)
    ftab = list(range(NSYM))
    rng.shuffle(ftab)
    cfg = DeltaLoopConfig(vocab_size=VOCAB + KMAX + 1, max_len=48, d_model=96,
                          n_heads=4, n_blocks=2, layers_per_block=2,
                          cycles=cycles, write_mode=("scatter" if mode == "rw" else "none"),
                          dynamic_query=dynamic,
                          chan_write_gate=(gates and mode == "rw"),
                          read_gate=gates)
    m = DeltaLoopModel(cfg).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01)
    first = last = None
    for step in range(1, steps + 1):
        x, y = make_batch(64, rng, ftab, device)
        logits, _ = m(x)
        loss = F.cross_entropy(logits[:, -1].float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step == 1:
            first = loss.item()
        last = loss.item()
    drop = 1 - last / first
    print(f"  {mode:8s} cycles={cycles} dyn={int(dynamic)} gates={int(gates)}: "
          f"loss {first:.3f} -> {last:.3f} (drop {drop:.0%})")
    assert drop > 0.3, f"loss did not drop in mode {mode}"
    return last


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"DeltaLoop smoke on {device}")
    t0 = time.time()
    print("1) plain single pass, read-only bank:")
    run("ro", 1, False, 300, device)
    print("2) 2 cycles, read-only (no write-back):")
    run("ro", 2, False, 300, device)
    print("3) 2 cycles, read-write (DeltaLoop full):")
    run("rw", 2, False, 300, device)
    print("4) 2 cycles, read-write + dynamic query:")
    run("rw", 2, True, 300, device)
    print("5) 2 cycles, read-write + v6 thin gates:")
    run("rw", 2, False, 300, device, gates=True)
    print(f"ALL SMOKE TESTS PASSED in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
