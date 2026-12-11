"""Artificial four-symbol sequences with causal, binary readouts."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


NAMES = ("local", "pair", "rc", "count")
QUERIES = (5, 31, 37, 46)
ANSWER = 10
DISTAL = (8, 14)
COUNT = (39, 40, 41, 43, 45)


@dataclass(frozen=True)
class Layout:
    length: int
    queries: tuple
    distal: tuple
    jitter: int
    count: tuple
    stale: tuple = ()

    @property
    def selector(self):
        return self.queries[1] - 1

    @property
    def rc(self):
        end = self.queries[2]
        return slice(end - 4, end)


SHORT = Layout(48, QUERIES, DISTAL, 3, COUNT)
LONG = Layout(72, (5, 55, 61, 70), (8, 20), 7, (63, 64, 65, 67, 69))
OVERWRITE = Layout(48, QUERIES, (14, 20), 3, COUNT, stale=(7, 10))


@dataclass(frozen=True)
class Batch:
    tokens: torch.Tensor
    labels: torch.Tensor


class Gate0:
    vocab_size = 11
    max_len = 48

    def __init__(self, seed=0, device="cpu", layout=SHORT):
        self.layout = layout
        self.max_len = layout.length
        self.device = torch.device(device)
        self.data_rng = torch.Generator(device="cpu").manual_seed(seed)

    def sample(self, size, rng=None):
        rng = self.data_rng if rng is None else rng

        def draw(high, *shape):
            return torch.randint(high, shape, generator=rng)

        tokens = draw(4, size, self.max_len)
        labels = draw(2, size, len(NAMES))
        rows = torch.arange(size)

        left = tokens[:, 3]
        offset = draw(3, size) + 1
        tokens[:, 4] = (left + (1 - labels[:, 0]) * offset) % 4

        early_bits = draw(2, size, 2)
        select = draw(2, size)
        early_bits[rows, select] = labels[:, 1]
        if self.layout.stale:
            revised = draw(2, size, 2).bool()
            stale_bits = torch.where(revised, draw(2, size, 2), early_bits)
            for address, start in enumerate(self.layout.stale):
                position = start + draw(2, size)
                tokens[rows, position] = 4 + address
                tokens[rows, position + 1] = 2 * stale_bits[:, address] + draw(2, size)
        else:
            revised = torch.ones(size, 2, dtype=torch.bool)
        for address, start in enumerate(self.layout.distal):
            position = start + draw(self.layout.jitter, size)
            value = 2 * early_bits[:, address] + draw(2, size)
            use = revised[:, address]
            tokens[rows[use], position[use]] = 4 + address
            tokens[rows[use], position[use] + 1] = value[use]
        tokens[:, self.layout.selector] = 2 * select + draw(2, size)

        prefix = draw(4, size, 2)
        word = torch.cat((prefix, 3 - prefix.flip(1)), dim=1)
        mutate = 2 + draw(2, size)
        word[rows, mutate] = (word[rows, mutate] + (1 - labels[:, 2]) * (1 + draw(3, size))) % 4
        tokens[:, self.layout.rc] = torch.where(draw(2, size, 1).bool(), word, 3 - word.flip(1))

        positives = 3 + draw(3, size)
        total = torch.where(labels[:, 3].bool(), positives, 5 - positives)
        priorities = torch.rand(size, len(self.layout.count), generator=rng).argsort(dim=1)
        bits = priorities < total[:, None]
        tokens[:, self.layout.count] = 2 * bits.long() + draw(2, size, len(self.layout.count))

        tokens[:, self.layout.queries] = torch.arange(6, 10)
        tokens[:, [query + 1 for query in self.layout.queries]] = ANSWER
        return Batch(tokens.to(self.device), labels.to(self.device))

    def heldout(self, size, seed=4242):
        return self.sample(size, torch.Generator().manual_seed(seed))


def pair_positions(tokens, layout):
    prefix = tokens[:, :layout.selector]
    positions = torch.arange(prefix.size(-1), device=prefix.device)
    markers = torch.arange(4, 6, device=prefix.device)
    return torch.where(prefix[:, :, None] == markers, positions[:, None], -1).amax(dim=1) + 1


def overwrite_control(tokens, layout):
    chosen = tokens[:, layout.selector] // 2
    early_left = tokens[:, layout.stale[0]:layout.stale[0] + 2]
    early_right = tokens[:, layout.stale[1]:layout.stale[1] + 2]
    old = torch.stack((layout.stale[0] + (early_left == 4).long().argmax(-1) + 1,
                       layout.stale[1] + (early_right == 5).long().argmax(-1) + 1), dim=1)
    rows = torch.arange(len(tokens), device=tokens.device)
    address = old[rows, chosen]
    revised = pair_positions(tokens, layout)[rows, chosen] != address
    edited = tokens.clone()
    edited[rows, address] ^= 2 * revised
    return edited, revised


def change_pair_value(tokens, selected, layout=SHORT):
    edited = tokens.clone()
    rows = torch.arange(len(tokens), device=tokens.device)
    selector = tokens[:, layout.selector] // 2
    address = selector if selected else 1 - selector
    edited[rows, pair_positions(tokens, layout)[rows, address]] ^= 2
    return edited


def oracle(tokens, layout=SHORT):
    rows = torch.arange(tokens.size(0), device=tokens.device)
    address = tokens[:, layout.selector] // 2
    pair = tokens[rows, pair_positions(tokens, layout)[rows, address]] // 2
    word = tokens[:, layout.rc]
    return torch.stack((tokens[:, 3] == tokens[:, 4], pair,
                        (word == 3 - word.flip(1)).all(dim=1),
                        (tokens[:, layout.count] >= 2).sum(dim=1) >= 3), dim=1).long()


def readouts(logits, layout=SHORT):
    # A supervised answer at p is predicted at p−1. The input at p is a placeholder.
    return logits[:, layout.queries, :2]


def loss_at_queries(logits, labels, layout=SHORT):
    return F.cross_entropy(readouts(logits, layout).flatten(0, 1), labels.flatten())
