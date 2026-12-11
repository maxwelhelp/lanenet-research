"""Causal retrieval and composition over independent, in-context permutations."""

from dataclasses import dataclass

import torch


ENTITIES = 12
RELATIONS = 2
DIRECT_0 = 2
DIRECT_1 = 3
COMPOSE = 4
BLANK = ENTITIES
KINDS = 5


@dataclass(frozen=True)
class LookupBatch:
    records: torch.Tensor
    target: torch.Tensor
    compose: torch.Tensor
    bridge: torch.Tensor


class LookupTask:
    def __init__(self, seed=0, device="cpu"):
        self.rng = torch.Generator().manual_seed(seed)
        self.device = device

    def sample(self, count, entities, compose_fraction, rng=None):
        rng = self.rng if rng is None else rng
        roster = torch.rand(count, ENTITIES, generator=rng).argsort(-1)[:, :entities]
        permutations = torch.rand(count, RELATIONS, entities, generator=rng).argsort(-1)
        keys = roster[:, None].expand(-1, RELATIONS, -1)
        values = keys.gather(-1, permutations)
        role = torch.arange(RELATIONS)[None, :, None].expand_as(keys)
        bank = torch.stack((keys, values, role), dim=-1).flatten(1, 2)
        permutation = torch.rand(count, entities * RELATIONS, generator=rng).argsort(-1)
        bank = bank.gather(1, permutation[..., None].expand(-1, -1, 3))
        source_index = torch.randint(entities, (count,), generator=rng)
        rows = torch.arange(count)
        source = roster[rows, source_index]
        direct_role = torch.randint(RELATIONS, (count,), generator=rng)
        compose = torch.rand(count, generator=rng) < compose_fraction
        bridge = values[rows, 0, source_index]
        bridge_index = permutations[rows, 0, source_index]
        target = torch.where(compose, values[rows, 1, bridge_index], values[rows, direct_role, source_index])
        query_role = torch.where(compose, COMPOSE, DIRECT_0 + direct_role)
        query = torch.stack((source, torch.full_like(source, BLANK), query_role), dim=-1)
        records = torch.cat((bank, query[:, None]), dim=1)
        return LookupBatch(*(tensor.to(self.device) for tensor in (records, target, compose, bridge)))

    def heldout(self, count, entities, seed=319):
        return self.sample(count, entities, 0.5, torch.Generator().manual_seed(seed + entities))


def oracle(records):
    bank = records[:, :-1]
    query = records[:, -1]
    convert = bank[:, :, 2] * ENTITIES + bank[:, :, 0]
    table = torch.zeros((len(bank), RELATIONS * ENTITIES), dtype=torch.long, device=bank.device)
    table.scatter_(1, convert, bank[:, :, 1])
    row = torch.arange(len(bank), device=bank.device)
    source, role = query[:, 0], query[:, 2]
    bridge = table[row, source]
    direct = (role - DIRECT_0).clamp(0, 1) * ENTITIES + source
    return torch.where(role == COMPOSE, table[row, ENTITIES + bridge], table[row, direct])


def changed_bridge(records, bridge):
    """Change the selected first lookup and leave the second table intact."""
    modified = records.clone()
    query = records[:, -1]
    bank = records[:, :-1]
    first = (bank[:, :, 2] == 0) & (bank[:, :, 0] == query[:, :1])
    valid = (bank[:, :, 2] == 0) & (bank[:, :, 0] != bridge[:, None])
    revised = bank[:, :, 0].gather(1, valid.long().argmax(1, keepdim=True)).squeeze(1)
    edit = first & (query[:, 2:] == COMPOSE)
    modified[:, :-1, 1] = torch.where(edit, revised[:, None], bank[:, :, 1])
    return modified, oracle(modified)
