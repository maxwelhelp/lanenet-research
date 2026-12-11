"""Four persistent keys, an update stream, and a late query."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from depth_task import ENTITIES, RELATIONS, TAGS


SLOTS = 4
PACKED_KEYS = 2 * SLOTS


@dataclass(frozen=True)
class SlotProgram:
    tags: torch.Tensor
    values: torch.Tensor
    query_tag: torch.Tensor
    edited: torch.Tensor
    intermediate: torch.Tensor
    final_op: torch.Tensor
    target: torch.Tensor
    patch_pos: torch.Tensor
    query_pos: torch.Tensor
    first_op: torch.Tensor


class SlotTask:
    def __init__(self, world, seed=0, device="cpu", packed=False, interleave=False):
        self.world = world.cpu()
        self.inverse = self.world.argsort(-1)
        self.rng = torch.Generator().manual_seed(seed)
        self.device = device
        self.packed = packed
        self.interleave = interleave

    def sample(self, batch, writes, held=False, rng=None):
        if writes < 2:
            raise ValueError("both edited branches must appear at least once")
        rng = self.rng if rng is None else rng

        def draw(high, *shape):
            return torch.randint(high, shape, generator=rng)

        rows = torch.arange(batch)
        branches = PACKED_KEYS if self.packed else SLOTS
        if self.packed:
            tags = torch.arange(PACKED_KEYS).expand(batch, -1)
            physical = torch.rand(batch, SLOTS, generator=rng).argsort(-1)[:, :2]
            edited_field = draw(2, batch, 2)
            if self.interleave:
                physical = physical[:, :1].expand(-1, 2)
                edited_field = torch.stack((edited_field[:, 0], 1 - edited_field[:, 0]), dim=1)
            changed_keys = 2 * physical + edited_field
        else:
            tags = torch.rand(batch, TAGS, generator=rng).argsort(-1)[:, :SLOTS]
        initial_value = draw(ENTITIES, batch, branches)
        histories = draw(2, batch, writes)
        histories[:, :2] = torch.arange(2)
        order = torch.rand(batch, writes, generator=rng).argsort(-1)
        histories = histories.gather(1, order)
        if self.packed:
            histories = changed_keys.gather(1, histories)
        increments = F.one_hot(histories, branches) * (1 + draw(ENTITIES - 1, batch, writes)).unsqueeze(-1)
        current_by_key = (initial_value[:, None] + increments.cumsum(1)) % ENTITIES
        new_values = current_by_key.gather(2, histories.unsqueeze(-1)).squeeze(-1)
        initial_order = torch.rand(batch, branches, generator=rng).argsort(-1)
        stream_tags = torch.cat((tags.gather(1, initial_order), tags.gather(1, histories)), dim=1)
        configured_values = torch.cat((initial_value.gather(1, initial_order), new_values), dim=1)

        # Each incoming value is evaluated by the same frozen collection of facts.
        # Sample the source that gives the desired distinct version under this operation.
        ops = draw(RELATIONS, *stream_tags.shape)
        source = self.inverse[ops, configured_values]
        values = self.world[ops, source]

        if self.packed:
            pair = draw(2, batch)
            edited = draw(2, batch).bool()
            field = torch.where(edited, edited_field[rows, pair], 1 - edited_field[rows, pair])
            choice = 2 * physical[rows, pair] + field
            if self.interleave:
                choice = histories[:, -1] ^ (~edited).long()
        else:
            choice = draw(SLOTS, batch)
            edited = choice < 2
        query_tag = tags[rows, choice]
        query_pos = latest_position(stream_tags, query_tag)
        intermediate = values[rows, query_pos]
        first_op = ops[rows, query_pos]
        final_op = 2 * draw(RELATIONS // 2, batch) + ((first_op + int(held)) % 2)
        target = self.world[final_op, intermediate]
        other_edit = (latest_position(stream_tags, query_tag ^ 1) if self.packed
                      else writes + branches - 1)
        patch_pos = torch.where(edited, query_pos, other_edit)
        return SlotProgram(*(x.to(self.device) for x in (
            stream_tags, values, query_tag, edited, intermediate, final_op, target,
            patch_pos, query_pos, first_op)))

    def heldout(self, batch, writes, seed=7722):
        return self.sample(batch, writes, True, torch.Generator().manual_seed(seed + writes))


def latest_position(tags, query):
    positions = torch.arange(tags.size(1), device=tags.device)
    return torch.where(tags == query[:, None], positions, -1).amax(1)


def counterfactual(program, world):
    values = program.values.clone()
    rows = torch.arange(len(values), device=values.device)
    updated = (values[rows, program.patch_pos] + 1) % ENTITIES
    values[rows, program.patch_pos] = updated
    expected = world[program.final_op, torch.where(program.edited, updated, program.intermediate)]
    return values, expected
