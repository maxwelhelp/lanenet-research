# DeltaLoop Attention

**Recurrent attention residuals with read-write delta memory.**

DeltaLoop takes the *Attention Residuals* idea (Kimi K2/K3: layers read earlier
sublayer outputs through attention) and completes it with the missing half:
**layers also write small corrections back into what earlier layers produced —
through the same attention.** The same core blocks are then applied several
times, so the model gets loop-style depth *without a separate carry mechanism*:
the only channel between cycles is the rewritten memory.

## The idea in 20 lines

```python
class DeltaLoopBank:
    def read(self, role, cur=None):
        # Kimi-style AttnRes: mixture of stored deltas REPLACES the input
        S = stack(self._slots)                        # [n,B,T,d]
        w = softmax(q_recv[role] . RMSNorm(S))        # static query per role
        return sum(w * RMSNorm(S))

    def write(self, delta, sender):
        # the NEW half: scatter additive corrections into OLD slots,
        # using the same attention, then append delta as a fresh slot
        b = softmax(q_send[sender] . RMSNorm(S))      # [n,B,T]
        self._slots = [s + gamma_w * b_i * W(delta)
                       for s, b_i in zip(self._slots, b)]
        self._slots.append(delta)

# one cycle over the core blocks:
for blk in core_blocks:
    h = bank.read(blk)                # input is REPLACED by the mixture
    h, delta = blk(h)                 # ordinary attention+MLP
    bank.write(delta, blk)            # write-back + append
z_r = bank.read(EXIT)                 # cycle output reads the whole bank
```

Why bounded: keys are always RMSNorm'd, written corrections are scaled by a
learned `gamma_w` (LayerScale, init 0.1) and add only 0.5–1.8% of a slot's
magnitude per write — thin corrections, not overwrites.

## Results

Two testbeds, models ~1.2M (depth task) and ~7.5M (char-LM), equal budgets,
same stacks everywhere. Full experiment logs live in a separate research repo;
this repository contains the clean architecture.

### Depth task — iterate a random function: f^k(s) (classification)

| model | val acc | OOD (k > train) |
|---|---|---|
| plain transformer, 1 pass | 79.2% | 58.9% |
| read-only bank (AttnRes), R=1 | 83.7% | ~59% |
| read-only bank, R=3 | 83.1% | 60.9% |
| **DeltaLoop (read+write), R=1** | **86.9%** | **65.9%** |
| **DeltaLoop, R=3** | **94.6%** | 61.7% |
| **DeltaLoop, R<=6, depth curriculum** | **95.7%** | 65.4% |
| classic loop transformer, R=3 | 77.2% | 62.0% |

Write-back alone: **+3.2 pts** within one pass, **+11.5 pts** at R=3 against
identical read-only networks. The mid-depth accuracy hole of read-only
recurrence (k=7–8: 63–71%) disappears (86–96%).

### Char-LM on text8, 25M-char corpus, 7.5M params, val bpc (lower is better)

Matched training steps:

| model | 2k | 4k | 6k steps |
|---|---|---|---|
| plain | 1.948 | 1.764 | 1.680 |
| read-only bank (R=2) | 1.956 | 1.762 | 1.676 |
| classic loop (R=2) | 1.913 | 1.730 | 1.647 |
| **DeltaLoop (R=2)** | **1.935** | **1.739** | **1.654** |

DeltaLoop beats plain and read-only AttnRes at every checkpoint; against the
classic loop it closes the gap 0.022 → 0.010 → 0.007 over 6k steps and wins on
the depth task by +17.4 pts — the bank mechanism trades a slightly slower
start for a much higher ceiling.

### 300-step smoke on the bundled `smoke.py` (same synthetic task)

| config | loss drop |
|---|---|
| 1 cycle, read-only | 92% |
| 2 cycles, read-only | 32% |
| **2 cycles, read-write** | **55%** |
| 2 cycles, read-write + dynamic query | 93% |

## How it differs from prior work

| work | difference |
|---|---|
| Kimi Attention Residuals | they only READ; sources immutable; single pass. DeltaLoop adds write-back + recurrent cycles (2D bank: depth x cycles) |
| Universal Transformer / loop | loop carries & overwrites the whole state; DeltaLoop passes only attention-selected normalized deltas, and old slots get small corrections instead of overwrites |
| MoR / Feedback | routing/recurrence hooks bolted on; here the rewritten memory IS the recurrence |

## Usage

```python
import torch
from deltaloop import DeltaLoopConfig, DeltaLoopModel

model = DeltaLoopModel(DeltaLoopConfig(vocab_size=256, max_len=256,
                                       d_model=192, n_heads=6, cycles=2))
logits, per_cycle_states = model(tokens)   # [B,T,V], [R,B,T,d]
```

Train it with any standard LM or classification loop; per-cycle states allow
anytime supervision (`loss += aux * CE(z_r)`) which we found essential for
training deep cycles.

Requires: `torch >= 2.0`. Everything else is the standard library.

```bash
python smoke.py     # trains 4 small configs on a synthetic depth task
```

## Honest limitations

- Verified at 1–8M parameters and one small corpus; large-scale claims are
  untested.
- Learned per-example "when to stop" halting did **not** emerge from joint
  training in any of 7 attempts (always collapses to 1 cycle); early exit
  works only with a separately trained confidence head on a frozen backbone.
- Reads use static queries by default (as in Kimi); the dynamic-query variant
  is supported but was *worse* on both the depth task (77.5% vs 83.7%) and
  char-LM (higher bpc, slower) — thin per-channel gates are the variant that
  actually helps.
- No erase/forget gate on writes; at R<=6 and gamma~0.1 noise accumulation is
  negligible (measured), larger R untested.

## Origins

Developed inside a larger research project (graph/function-iteration reasoning
+ text8 pilot, 2026) as the result of a design iteration: v1 prototype ->
external review -> clean Kimi-semantics rewrite (v2) -> unified read-write
bank (v2.1, this repository). Russian-language design notes are in the parent
project; this repo is the clean extraction.

## Optional extension: Thinking slots (v3)

Each cycle can additionally *commit* a discrete thought — an argmax through a
separate `thought_head`, embedded and appended to the bank as a typed slot
(type 2 vs 0/1), with straight-through gradients and annealed Gumbel-softmax
(soft exploration early, hard commitment late). The next cycle reads the bank
including the thought: latent CoT with commitment. Measured tradeoff on the
depth task (R=3, 6k steps):

| config | val | OOD (k > train) |
|---|---|---|
| DeltaLoop, no thoughts | **94.6%** | 61.7% |
| thoughts as scaffolding (exit skips them) | 91.2% | 68.2% |
| thoughts in all reads | 87.4% | **71.2%** |

Discrete commitment is a strong inductive bias: it generalizes far better to
unseen depth (71.2% OOD vs 61.7%) but costs in-distribution accuracy — a
no-free-lunch tradeoff, not a win. Recommended: keep thoughts as an optional
mode for robustness-critical settings; the plain DeltaLoop remains the
accuracy-maximizing default. Implementation: `thought_mode="vocab"`,
`exit_include_thoughts` in the config; annealing knobs
`thought_tau_init/min/anneal`.

## v6: thin dynamic gates + per-token early exit

### Thin input-dependent gates (GR-style)

Static queries stay (they work; see limitations). What helps is the *other*
gating idea from Qwen's Gated Residual / Hyper-Connections line: per-channel
scalars computed from the flowing content —

```
read:  out  = g(cur)   * mixture,   g = sigmoid(Linear(cur))    # how much of the
                                                                # bank to let in
write: W(delta) *= g(delta)                                     # how much of the
                                                                # delta to scatter
```

Both start near-transparent (bias +2 → g≈0.88), so the model can switch them
off. Measured wins (char-LM, d=320, R=2, batch 8; and the depth task, d=128,
R=3, 2.5k steps; 3 seeds each):

| testbed | metric | base | + gates | verdict |
|---|---|---|---|---|
| text8 | val bpc @1k, 3 seeds | 2.942 / 2.960 / 2.923 | **2.892 / 2.920 / 2.904** | 3/3 wins, mean −0.036 bpc |
| f^k | val acc @2.5k, 3 seeds | 62.2 / 72.9 / 75.1 | **70.4 / 77.4 / 80.9** | 3/3 wins, mean +6.2 pts |
| f^k | OOD acc | 63.9 / 63.9 / 59.5 | 63.7 / 62.1 / 65.5 | neutral (mean +1.3) |

A *dynamic query* (recomputing WHERE to look from the current state) was
tested on both testbeds and was worse **and** slower — recomputing the
attention targets is not what helps; thin per-channel flow control is.
Gates-on at 6k steps on text8 (batch-8 protocol): DeltaLoop 1.9875 bpc vs
classic loop 1.9862 — parity; the bank's value is not bpc but what the bank
enables (below).

### Per-token adaptive depth (early exit on frozen backbone)

Because every cycle produces a full per-token state `z_r` read through the
same exit query, a tiny halt head (`Linear(d→1)`, later MLP) can be trained
on a frozen backbone to predict, per token and cycle, "this prediction is
final". Policy: exit at the first cycle with `p > tau`. On text8 (R=3,
10k-step backbone, 61.17% full-depth accuracy):

| policy | acc | cycles used | compute |
|---|---|---|---|
| full R=3 | 61.17% | 3.00 | 100% |
| MLP+stays head, tau=0.9 | 61.16% | 2.55 | **85%** |
| oracle (any cycle correct) | **64.79%** | — | — |

The oracle row exposes **overshoot**: for a substantial set of tokens a later
cycle *replaces a correct prediction with a wrong one* (+3.6 pts are already
there, wasted). Halting recovers compute; recovering the overshoot accuracy
itself requires overshoot-aware backbone training (token freezing), which is
future work. Both phases (freeze → halt head) are in the research repo.
