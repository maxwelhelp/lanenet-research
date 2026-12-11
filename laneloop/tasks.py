"""Задачи для исследований LaneLoop.

fk    — композиция выученных в весах функций (перестановок) над сущностями.
        Обучение: k=1 и k=2 на половине упорядоченных пар функций.
        Тест: k=1, k=2 на обучающих парах, k=2 на отложенных парах (OOD),
        k=3..8 (OOD по глубине).  Случайный уровень 1/32.
        Последовательность выровнена вправо и дополнена до T = max_k + 2:
        [BOS ... f1..fk x BOS], ответ всегда на последней позиции.
mqar  — associative recall: N пар ключ-значение, затем запрос ключа; ответ на
        последней позиции; выравнивание вправо до T = 2*N + 1.
text8 — символьная языковая модель, bpc.
"""

from __future__ import annotations

import numpy as np
import torch


def _randperm_batch(n: int, rows: int, generator) -> torch.Tensor:
    return torch.stack([torch.randperm(n, generator=generator) for _ in range(rows)])


class FuncCompose:
    """y = f_k(...f_2(f_1(x))); функции выучены в весах, не в контексте."""

    name = "fk"

    def __init__(self, n_ents: int = 32, n_funcs: int = 8, max_k: int = 8,
                 train_ks=(1, 2), seed: int = 0, device="cuda"):
        self.E, self.F, self.max_k = n_ents, n_funcs, max_k
        self.device = device
        g = torch.Generator().manual_seed(seed + 12345)
        self.perm = torch.stack(
            [torch.randperm(n_ents, generator=g) for _ in range(n_funcs)]).to(device)
        self.bos = n_ents + n_funcs
        self.vocab_size = n_ents + n_funcs + 1
        self.max_len = max_k + 2
        pairs = torch.tensor([(i, j) for i in range(n_funcs) for j in range(n_funcs)])
        order = torch.randperm(len(pairs), generator=g)
        self.train_pairs = pairs[order[: len(pairs) // 2]].to(device)
        self.held_pairs = pairs[order[len(pairs) // 2:]].to(device)
        self.train_ks = tuple(train_ks)
        self._train_rng = torch.Generator().manual_seed(seed)

    def _apply(self, funcs, x, ks):
        y = x.clone()
        for j in range(funcs.shape[1]):
            f = funcs[:, j].clamp(0, self.F - 1)
            y = torch.where(j < ks, self.perm[f, y.clamp(0, self.E - 1)], y)
        return y

    def sample(self, batch: int, generator=None):
        g = generator if generator is not None else self._train_rng
        dev = self.device
        k = torch.randint(1, 3, (batch,), generator=g).to(dev)
        funcs = torch.zeros(batch, self.max_k, dtype=torch.long, device=dev)
        pair_sel = torch.randint(len(self.train_pairs), (batch,), generator=g).to(dev)
        funcs[:, :2] = self.train_pairs[pair_sel]
        singles = torch.randint(self.F, (batch,), generator=g).to(dev)
        funcs[:, 0] = torch.where(k == 1, singles, funcs[:, 0])
        x = torch.randint(self.E, (batch,), generator=g).to(dev)
        return self._pack(funcs, x, k)

    def _pack(self, funcs, x, ks):
        B, K = funcs.shape
        T = K + 2
        toks = torch.full((B, T), self.bos, dtype=torch.long, device=self.device)
        # Execution uses a left-aligned program. The token input places the
        # same program immediately before the source entity.
        steps = torch.arange(K, device=self.device) - (K - ks[:, None])
        active = steps >= 0
        indices = steps.clamp_min(0)
        toks[:, :K] = torch.where(active, funcs.gather(1, indices) + self.E, self.bos)
        toks[:, T - 2] = x
        pos = torch.full((B,), T - 1, dtype=torch.long, device=self.device)
        return toks, self._apply(funcs, x, ks), pos

    def _funcs_for(self, k, n, g):
        dev = self.device
        if k == 1:
            return torch.randint(self.F, (n, 1), generator=g).to(dev)
        if k == 2:
            sel = torch.randint(len(self.train_pairs), (n,), generator=g).to(dev)
            return self.train_pairs[sel]
        return torch.randint(self.F, (n, k), generator=g).to(dev)

    def eval_sets(self, n: int = 512) -> dict:
        dev = self.device
        g = torch.Generator().manual_seed(999)
        out = {}

        def full(funcs, k):
            B = funcs.shape[0]
            pad = torch.zeros(B, self.max_k - k, dtype=torch.long, device=dev)
            x = torch.randint(self.E, (B,), generator=g).to(dev)
            ks = torch.full((B,), k, device=dev)
            return self._pack(torch.cat([funcs, pad], 1), x, ks)

        for k in range(1, self.max_k + 1):
            out[f"k{k}"] = full(self._funcs_for(k, n, g), k)
        sel = torch.randint(len(self.held_pairs), (n,), generator=g).to(dev)
        out["k2held"] = full(self.held_pairs[sel], 2)
        return out


class MQAR:
    """N пар ключ-значение, запрос ключа в конце. Ключи 0..31, значения 32..63."""

    name = "mqar"

    def __init__(self, n_pairs: int = 16, seed: int = 0, device="cuda"):
        self.n = n_pairs
        self.device = device
        self.vocab_size = 65
        self.max_len = 2 * n_pairs + 1
        self._rng = torch.Generator().manual_seed(seed)

    def _make(self, batch, n_pairs, generator):
        dev = self.device
        T = self.max_len
        order = _randperm_batch(n_pairs, batch, generator).to(dev)
        vals = (32 + _randperm_batch(n_pairs, batch, generator)).to(dev)
        vals = vals.gather(1, order)
        qidx = torch.randint(n_pairs, (batch,), generator=generator).to(dev)
        q = order.gather(1, qidx[:, None]).squeeze(1)
        target = vals.gather(1, qidx[:, None]).squeeze(1)
        toks = torch.full((batch, T), 64, dtype=torch.long, device=dev)
        off = T - (2 * n_pairs + 1)
        toks[:, off:off + 2 * n_pairs:2] = order
        toks[:, off + 1:off + 2 * n_pairs:2] = vals
        toks[:, -1] = q
        pos = torch.full((batch,), T - 1, dtype=torch.long, device=dev)
        return toks, target, pos

    def sample(self, batch: int, generator=None, n_pairs=None):
        g = generator if generator is not None else self._rng
        return self._make(batch, n_pairs or self.n, g)

    def eval_sets(self, n: int = 512) -> dict:
        g = torch.Generator().manual_seed(777)
        out = {}
        for np_ in sorted({self.n // 2, self.n, self.n * 3 // 2, min(self.n * 2, 31)}):
            out[f"n{np_}"] = self._make(n, np_, g)
        return out


class Text8:
    name = "text8"

    def __init__(self, path: str, max_len: int = 128, device="cuda",
                 val_chars: int = 2_000_000):
        raw = np.frombuffer(open(path, "rb").read(), dtype=np.uint8)
        assert raw.min() >= 32, raw.min()
        ids = (raw.astype(np.int16) - 96).clip(0, 26).astype(np.uint8)
        self.tokens = torch.from_numpy(ids)
        self.split = len(self.tokens) - val_chars
        self.vocab_size = 27
        self.max_len = max_len
        self.device = device
        self._rng = torch.Generator().manual_seed(0)

    def _batch(self, lo, hi, batch, generator):
        T = self.max_len
        offs = torch.randint(lo, hi - T - 1, (batch,), generator=generator)
        idx = offs[:, None] + torch.arange(T + 1)[None, :]
        chunk = self.tokens[idx].long().to(self.device)
        return chunk[:, :T], chunk[:, 1:]

    def sample(self, batch: int, generator=None):
        g = generator if generator is not None else self._rng
        return self._batch(0, self.split, batch, g)

    def eval_batches(self, batch: int = 32, n_batches: int = 8):
        g = torch.Generator().manual_seed(4242)
        for _ in range(n_batches):
            yield self._batch(self.split, len(self.tokens), batch, g)


def make_task(name: str, device="cuda", data_dir: str = "data", **kw):
    if name == "fk":
        return FuncCompose(device=device, **kw)
    if name == "mqar":
        return MQAR(device=device, **kw)
    if name == "text8":
        return Text8(f"{data_dir}/text8", device=device, **kw)
    raise ValueError(name)
