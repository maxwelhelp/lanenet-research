"""Send real loop predictions to fields located via learned content aliases."""
import argparse
from copy import deepcopy
from pathlib import Path
import json

import torch
from torch.nn import functional as F

from depth_task import complete, freeze_facts
from glm_directions import DirectionMemory
from glm_handoff import bank_inputs
from glm_loop_model import Shape
from glm_loop_task import LookupTask, changed_bridge
from integrated_flow import FlowLookup, PALETTES, VARIANTS, upgrade
from packed_slot_memory import PackedSlotMemory
from slot_index import Indexer
from slot_task import PACKED_KEYS, SlotTask


class Catalog:
    """Eight logical fields per episode. Their names have two independent parts."""
    def __init__(self, seed, device):
        self.rng = torch.Generator().manual_seed(seed)
        alias = torch.Generator().manual_seed(155)
        self.cipher_a = torch.randperm(24, generator=alias).view(8, 3)
        self.cipher_b = torch.randperm(24, generator=alias).view(8, 3)
        self.device = device

    def packet(self, targets, held):
        targets = targets.cpu()
        n = len(targets)
        rnd = self.rng
        parity = torch.randint(2, (n, 1), generator=rnd)
        a = 2 * torch.rand(n, 4, generator=rnd).argsort(1)[:, :2] + parity
        b = 2 * torch.rand(n, 4, generator=rnd).argsort(1) + (parity ^ int(held))
        perm = torch.rand(n, 8, generator=rnd).argsort(1)
        key_a = a.repeat_interleave(4, 1).gather(1, perm)
        key_b = b.repeat(1, 2).gather(1, perm)
        word_a = self.cipher_a[key_a.gather(1, targets), torch.randint(3, targets.shape, generator=rnd)]
        word_b = self.cipher_b[key_b.gather(1, targets), torch.randint(3, targets.shape, generator=rnd)]
        return tuple(t.to(self.device) for t in (key_a, key_b, word_a, word_b))


def address(index, packet):
    a, b, cue_a, cue_b = packet
    return (index.coarse(index.coarse_query(cue_a), a[:, None]) + index.fine(cue_b, b[:, None]))


def train_router(seed, device):
    torch.manual_seed(seed)
    index = Indexer().to(device)
    data = Catalog(seed, device)
    opt = torch.optim.AdamW(index.parameters(), lr=.025)
    for i in range(180):
        targets = torch.randint(8, (96, 3))
        loss = F.cross_entropy(address(index, data.packet(targets, False)).flatten(0,1),
                               targets.to(device).flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return index.eval()


def train_writers(world, seed, device):
    models = {}
    data = SlotTask(world, seed, device=device, packed=True, interleave=True).sample(128*150, 4)
    inv = world.to(device).argsort(-1)
    for name in ("replace-field", "correct-field", "mixed-learned-correct", "mixed-dual"):
        torch.manual_seed(seed)
        model = (PackedSlotMemory(name, 32) if name.endswith("-field") else DirectionMemory(name)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.012)
        for i in range(150):
            s = slice(i*128, (i+1)*128)
            score = model(data.tags[s],data.values[s],data.query_tag[s])
            loss = F.cross_entropy(complete(score,data.final_op[s], inv),data.target[s])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        models[name] = model.eval()
    control = deepcopy(models["replace-field"])
    control.mode = "replace-whole"
    models["replace-whole"] = control
    return models


@torch.inference_mode()
def check(model, program, world, writers, a, revised_a, updated, b, routes):
    def solve(records):
        return torch.cat([model(item).argmax(-1) for item in records.split(96)])
    y0, y1, independent = solve(a.records), solve(revised_a), solve(b.records)
    v0, v1 = bank_inputs(program,y0,y1,independent)
    target0 = world[program.final_op,torch.where(program.edited,a.target,b.target)]
    target1 = world[program.final_op,torch.where(program.edited,updated,b.target)]
    inv = world.argsort(-1)
    r = {}
    for routing,(tags,query) in routes.items():
        r[routing] = {}
        for key,writer in writers.items():
            p0 = complete(writer(tags,v0,query),program.final_op,inv).argmax(-1)
            p1 = complete(writer(tags,v1,query),program.final_op,inv).argmax(-1)
            pair = (p0==target0)&(p1==target1)
            r[routing][key] = {k:float(pair[mask].float().mean()) for k,mask in
                               (("all",torch.ones_like(pair)),("edited",program.edited),("protected",~program.edited))}
    return {"executor":[float((actual==gold).float().mean()) for actual,gold in
                        ((y0,a.target),(y1,updated),(independent,b.target))], "pair":r}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", nargs="+", type=Path, required=True)
    cli.add_argument("--eval-n", type=int, default=512)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    world,_=freeze_facts(args.seed)
    index = train_router(args.seed, device)
    writers=train_writers(world,args.seed,device)
    program=SlotTask(world,args.seed,device=device,packed=True).heldout(args.eval_n,12)
    task=LookupTask(660,device)
    a = task.sample(args.eval_n,12,1.0)
    revised,updated=changed_bridge(a.records,a.bridge)
    b = task.sample(args.eval_n,12,1.0)
    targets = torch.cat((program.tags[:,PACKED_KEYS:],program.query_tag[:,None]),1)
    packet = Catalog(613,device).packet(targets,True)
    with torch.inference_mode():
        inferred=address(index,packet).argmax(-1)
        unrelated=(*packet[:3], packet[3].roll(1,dims=0))
        corrupted=address(index,unrelated).argmax(-1)
    def route(indices):
        return torch.cat((program.tags[:,:PACKED_KEYS], indices[:,:-1]),1),indices[:,-1]
    routes={"oracle":route(targets),"learned":route(inferred),"shuffled-description":route(corrupted)}
    rows={}
    for path in args.checkpoint:
        saved=torch.load(path,map_location=device,weights_only=True)
        flow, _ = VARIANTS[saved["variant"]]
        model=upgrade(FlowLookup(PALETTES[flow]).to(device),Shape(**saved["shape"])).eval()
        model.load_state_dict(saved["weights"])
        rows[path.stem]=check(model,program,world.to(device),writers,a,revised,updated,b,routes)
        print(path.stem,rows[path.stem]["executor"],rows[path.stem]["pair"]["learned"],flush=True)
    hit = inferred==targets
    meta={"write":float(hit[:,:-1].float().mean()),"read":float(hit[:,-1].float().mean()),
          "shuffled":float((corrupted==targets).float().mean())}
    args.out.write_text(json.dumps({"seed":args.seed,"count":args.eval_n,"routing":meta,"rows":rows},indent=2)+"\n")


if __name__ == "__main__":
    main()
