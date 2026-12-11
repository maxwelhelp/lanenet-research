"""Programs with two named branches, an edit and a held-out final composition."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


ENTITIES = 16
RELATIONS = 8
TAGS = 10
QUERY = ENTITIES
PAD = TAGS * (ENTITIES + 1)
LENGTH = 12
VOCAB = PAD + 1


class FactAtom(nn.Module):
    def __init__(self):
        super().__init__()
        self.entity = nn.Embedding(ENTITIES, 64)
        self.relation = nn.Embedding(RELATIONS, 64)
        self.out = nn.Linear(64, ENTITIES)

    def forward(self, relation, entity):
        return self.out(F.silu(self.relation(relation)) * self.entity(entity))


def freeze_facts(seed):
    world_rng = torch.Generator().manual_seed(850)
    world = torch.stack([torch.randperm(ENTITIES, generator=world_rng) for _ in range(RELATIONS)])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        atom = FactAtom()
        opt = torch.optim.AdamW(atom.parameters(), lr=0.045)
        relations, entities = torch.meshgrid(torch.arange(RELATIONS), torch.arange(ENTITIES), indexing="ij")
        steps = 0
        for steps in range(1, 181):
            logits = atom(relations, entities)
            loss = F.cross_entropy(logits.flatten(0, 1), world.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if steps % 10 == 0 and torch.equal(logits.argmax(-1), world):
                break
    with torch.no_grad():
        acquired = atom(relations, entities).argmax(-1)
    if not torch.equal(acquired, world):
        raise RuntimeError("shared operator failed its atomic facts test")
    return acquired, steps


@dataclass(frozen=True)
class Program:
    tokens: torch.Tensor
    intermediate: torch.Tensor
    final_op: torch.Tensor
    target: torch.Tensor
    chooses_edit: torch.Tensor
    edit_position: torch.Tensor
    edited_value: torch.Tensor
    first_op: torch.Tensor


class RevisionTask:
    def __init__(self, world, seed=0, device="cpu"):
        self.world = world.cpu()
        self.device = device
        self.rng = torch.Generator().manual_seed(seed)

    def sample(self, batch, distractors=3, held=False, rng=None):
        rng = self.rng if rng is None else rng

        def draw(high, *shape):
            return torch.randint(high, shape, generator=rng)

        tag_order = torch.rand(batch, TAGS, generator=rng).argsort(-1)
        rows = torch.arange(batch)
        tag_a, tag_b = tag_order[:, 0], tag_order[:, 1]
        r0, rb, r1 = draw(RELATIONS, batch, 3).unbind(1)
        a0, b = self.world[torch.stack((r0, rb), 1), draw(ENTITIES, batch, 2)].unbind(1)
        # Use a different source from the unique source that would reproduce the old value.
        old_source_for_r1 = self.world[r1].argsort(1)[rows, a0]
        a1 = self.world[r1, (old_source_for_r1 + 1 + draw(ENTITIES - 1, batch)) % ENTITIES]
        nuisance_tag = tag_order.gather(1, 2 + draw(TAGS - 2, batch, distractors))
        nuisance_value = self.world[draw(RELATIONS, batch, distractors), draw(ENTITIES, batch, distractors)]
        swap = draw(2, batch).bool()
        prefix = torch.stack((
            torch.where(swap, tag_b, tag_a) * (ENTITIES + 1) + torch.where(swap, b, a0),
            torch.where(swap, tag_a, tag_b) * (ENTITIES + 1) + torch.where(swap, a0, b)), 1)
        start = LENGTH - distractors - 4
        tokens = torch.full((batch, LENGTH), PAD)
        tokens[:, start:start + 2] = prefix
        edit_rel = draw(distractors + 1, batch)
        noise_rel = torch.arange(distractors)
        noise_pos = start + 2 + noise_rel + (noise_rel >= edit_rel[:, None]).long()
        tokens.scatter_(1, noise_pos, nuisance_tag * (ENTITIES + 1) + nuisance_value)
        edit_pos = start + 2 + edit_rel
        tokens[rows, edit_pos] = tag_a * (ENTITIES + 1) + a1
        pick_a = draw(2, batch).bool()
        tokens[:, -1] = torch.where(pick_a, tag_a, tag_b) * (ENTITIES + 1) + QUERY
        intermediate = torch.where(pick_a, a1, b)
        first_op = torch.where(pick_a, r1, rb)
        next_op = 2 * draw(RELATIONS // 2, batch) + ((first_op + int(held)) % 2)
        target = self.world[next_op, intermediate]
        return Program(*(x.to(self.device) for x in (tokens, intermediate, next_op, target,
                                                      pick_a, edit_pos, a1, first_op)))

    def heldout(self, batch, distractors, held=True):
        return self.sample(batch, distractors, held, torch.Generator().manual_seed(4127 + distractors))


def oracle(tokens):
    tags = tokens // (ENTITIES + 1)
    latest = torch.where(tags[:, :-1] == tags[:, -1:], torch.arange(
        tokens.size(1) - 1, device=tokens.device), -1).amax(1)
    return tokens[torch.arange(len(tokens), device=tokens.device), latest] % (ENTITIES + 1)


def counterfactual(program, world):
    changed = program.tokens.clone()
    rows = torch.arange(len(changed), device=changed.device)
    new_value = (program.edited_value + 1) % ENTITIES
    changed[rows, program.edit_position] += new_value - program.edited_value
    answer = world[program.final_op, torch.where(program.chooses_edit, new_value, program.intermediate)]
    return changed, answer


def complete(logits, operation, inverse_world):
    # The final, frozen operation transforms the model's whole distribution.
    return logits.gather(1, inverse_world[operation])
