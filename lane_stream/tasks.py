"""Gate 0: смешанный поток из трёх блоков (facts / local / reg / ask).

Словарь V=64:
  0 SEP | 1..16 ключи | 17..32 значения | 33..40 цифры | 41..44 регистры
  45 WRITE | 46 QUERY | 47 ASK | 48 PAD

Раскладка (T=128, 119 токенов + PAD):
  0..15   facts: 8 пар K(k) V(v)
  16      SEP
  17..56  local: x0..x2 случайны 0..7, x_t=(x_{t-1}+2*x_{t-3}) mod 8
          цели: x_t для t>=3
  57      SEP
  58..93  reg: 12 операций по 3 токена; первые 4 — WRITE r v для r=0..3
          в случайном порядке; остальные 8: p=0.5 WRITE r v иначе QUERY r ans.
          Цель — третий токен QUERY.
  94      SEP
  95..118 ask: 8 запросов [ASK, K(k), V(v_k)] по всем 8 ключам;
          цель — третий токен.
  119..127 PAD

Loss — next-token CE только на целевых позициях (логиты p-1 предсказывают
токен p). Точность по блокам: local (1/8), register (1/16), recall (1/16),
argmax в пределах диапазона ответа блока.
"""

from __future__ import annotations

import torch

V = 64
T = 128
SEP, WRITE, QUERY, ASK, PAD = 0, 45, 46, 47, 48
N_KEYS = 16
N_FACT = 8
N_LOCAL = 40
N_REG = 4
REG_OPS = 12
N_ASK = 8
FACTS0 = 0
SEP1 = 16
LOCAL0 = 17
SEP2 = 57
REG0 = 58
SEP3 = 94
ASK0 = 95


class Gate0:
    name = "gate0"

    def __init__(self, seed: int = 0, device="cuda", preset: str = "easy"):
        self.device = device
        self.vocab_size = V
        self.preset = preset
        if preset == "easy":
            self.n_fact, self.local_len, self.n_ask, self.taps, self.max_len = \
                8, 40, 8, (1, 3), 128
        elif preset == "hard":
            self.n_fact, self.local_len, self.n_ask, self.taps, self.max_len = \
                14, 48, 14, (1, 3, 5), 160
        elif preset == "long":
            self.n_fact, self.local_len, self.n_ask, self.taps, self.max_len = \
                16, 64, 16, (1, 3, 5), 512
            self.reg_ops = 120
        elif preset == "brutal":
            # 8 регистров, 120 операций, только приращения mod 16 (state tracking),
            # 16 пар recall на расстоянии ~450, локальное правило по 5 лагам
            self.n_fact, self.local_len, self.n_ask, self.taps, self.max_len = \
                16, 64, 16, (1, 3, 5), 512
            self.reg_ops = 120
            self.n_reg = 8
            self.increments = True
        else:
            raise ValueError(preset)
        self.reg_ops = getattr(self, "reg_ops", 12)
        self.n_reg = getattr(self, "n_reg", N_REG)
        self.increments = getattr(self, "increments", False)
        self.facts0 = 0
        self.sep1 = 2 * self.n_fact
        self.local0 = self.sep1 + 1
        self.sep2 = self.local0 + self.local_len
        self.reg0 = self.sep2 + 1
        self.sep3 = self.reg0 + 3 * self.reg_ops
        self.ask0 = self.sep3 + 1
        assert self.ask0 + 3 * self.n_ask <= self.max_len, \
            (self.ask0 + 3 * self.n_ask, self.max_len)
        self._rng = torch.Generator().manual_seed(seed)
        self.ans_range = {"local": (33, 41), "register": (17, 33), "recall": (17, 33)}

    def _make(self, batch: int, g: torch.Generator):
        dev = self.device
        T_ = self.max_len
        nf, L = self.n_fact, self.local_len
        tok = torch.full((batch, T_), PAD, dtype=torch.long, device=dev)
        # ---- facts
        perm = torch.stack([torch.randperm(N_KEYS, generator=g)[:nf]
                            for _ in range(batch)]).to(dev)
        vals = torch.randint(16, (batch, nf), generator=g).to(dev)
        tok[:, 0:2 * nf:2] = 1 + perm
        tok[:, 1:2 * nf:2] = 17 + vals
        tok[:, self.sep1] = SEP

        # ---- local: x_t = sum_l coef*x_{t-l} mod 8
        taps = self.taps
        loc_start = max(taps)
        x = torch.empty(batch, L, dtype=torch.long, device=dev)
        x[:, :loc_start] = torch.randint(8, (batch, loc_start), generator=g).to(dev)
        coef = {1: 1, 3: 2, 5: 1}
        for t in range(loc_start, L):
            acc = 0
            for tap in taps:
                acc = acc + coef[tap] * x[:, t - tap]
            x[:, t] = acc % 8
        tok[:, self.local0:self.local0 + L] = 33 + x

        # ---- reg
        nreg = self.n_reg
        if self.increments:
            regs = torch.zeros(batch, nreg, dtype=torch.long, device=dev)
        else:
            regs = torch.randint(16, (batch, nreg), generator=g).to(dev)
        reg_pos = torch.full((batch, self.reg_ops), -1, dtype=torch.long, device=dev)
        reg_y = torch.zeros(batch, self.reg_ops, dtype=torch.long, device=dev)
        ar = torch.arange(batch, device=dev)
        if not self.increments:
            order = torch.stack([torch.randperm(nreg, generator=g)
                                 for _ in range(batch)]).to(dev)
            for j in range(nreg):
                r = order[:, j]
                v = torch.randint(16, (batch,), generator=g).to(dev)
                p = self.reg0 + 3 * j
                tok[:, p] = WRITE
                tok[:, p + 1] = 41 + r
                tok[:, p + 2] = 17 + v
                regs[ar, r] = v
            reg_start = nreg
        else:
            reg_start = 0
        for j in range(reg_start, self.reg_ops):
            p = self.reg0 + 3 * j
            r = torch.randint(nreg, (batch,), generator=g).to(dev)
            is_query = (torch.rand(batch, generator=g).to(dev) < 0.5)
            if self.increments:
                d = torch.randint(1, 4, (batch,), generator=g).to(dev)
                cur = regs.gather(1, r[:, None]).squeeze(1)
                tok[:, p] = torch.where(is_query,
                                        torch.full_like(r, QUERY), torch.full_like(r, WRITE))
                tok[:, p + 1] = 41 + r
                tok[:, p + 2] = torch.where(is_query, 17 + cur, 17 + d)
                regs[ar, r] = torch.where(is_query, cur, (cur + d) % 16)
            else:
                v = torch.randint(16, (batch,), generator=g).to(dev)
                cur = regs.gather(1, r[:, None]).squeeze(1)
                tok[:, p] = torch.where(is_query,
                                        torch.full_like(r, QUERY), torch.full_like(r, WRITE))
                tok[:, p + 1] = 41 + r
                tok[:, p + 2] = torch.where(is_query, 17 + cur, 17 + v)
                regs[ar, r] = torch.where(is_query, cur, v)
            reg_pos[:, j] = torch.where(is_query, torch.full_like(r, p + 2),
                                        torch.full_like(r, -1))
            reg_y[:, j] = 17 + cur
        tok[:, self.sep2] = SEP
        tok[:, self.sep3] = SEP

        # ---- ask: все ключи в случайном порядке
        order8 = torch.stack([torch.randperm(nf, generator=g)
                              for _ in range(batch)]).to(dev)
        for j in range(self.n_ask):
            k = perm.gather(1, order8[:, j][:, None]).squeeze(1)
            v = vals.gather(1, order8[:, j][:, None]).squeeze(1)
            p = self.ask0 + 3 * j
            tok[:, p] = ASK
            tok[:, p + 1] = 1 + k
            tok[:, p + 2] = 17 + v

        local_pos = torch.arange(self.local0 + loc_start, self.local0 + L,
                                 device=dev).expand(batch, -1)
        local_y = 33 + x[:, loc_start:]
        rec_pos = (self.ask0 + 2 + 3 * torch.arange(self.n_ask,
                                                    device=dev)).expand(batch, -1)
        rec_y = tok[:, self.ask0 + 2:self.ask0 + 2 + 3 * self.n_ask:3]
        targets = {"local": (local_pos, local_y),
                   "register": (reg_pos, reg_y),
                   "recall": (rec_pos, rec_y)}
        return tok, targets

    def sample(self, batch: int, generator=None):
        g = generator if generator is not None else self._rng
        return self._make(batch, g)

    def eval_set(self, n: int = 2048, seed: int = 4242):
        g = torch.Generator().manual_seed(seed)
        return self._make(n, g)


def loss_and_acc(logits, targets):
    """logits [B,T,V]; targets: dict block -> ([B,K], [B,K]), -1 = нет цели."""
    loss, n = 0.0, 0
    acc = {}
    B = logits.shape[0]
    b = torch.arange(B, device=logits.device)[:, None]
    for blk, (pos, y) in targets.items():
        # логиты позиции p-1 предсказывают токен p (иначе ответ уже во входе = копирование)
        valid = pos >= 1
        p = (pos - 1).clamp(min=0)
        lg = logits[b, p]                                   # [B,K,V]
        lo, hi = (33, 41) if blk == "local" else (17, 33)
        pred = lg[..., lo:hi].argmax(-1) + lo
        hit = (pred == y) & valid
        acc[blk] = (hit.sum() / valid.sum().clamp(min=1)).item()
        ce = torch.nn.functional.cross_entropy(
            lg.reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="none").reshape(y.shape)
        loss = loss + (ce * valid).sum()
        n = n + valid.sum()
    return loss / n.clamp(min=1), acc
