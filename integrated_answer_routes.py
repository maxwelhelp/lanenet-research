"""Check whether final-answer supervision can teach the hidden field address."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from depth_task import ENTITIES, complete, freeze_facts
from integrated_handoff import Catalog, address
from slot_index import Indexer
from slot_memory import fold_affine
from slot_task import PACKED_KEYS, SlotTask, counterfactual


def questions(program):
    return torch.cat((program.tags[:, PACKED_KEYS:], program.query_tag[:,None]),1)


class AnswerBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.index = Indexer()
        self.value = nn.Embedding(ENTITIES,16)
        self.output = nn.Linear(16,ENTITIES)

    def forward(self,program,packet,hard=False,values=None):
        ids = program.values if values is None else values
        field_logits = address(self.index,packet)
        alpha = field_logits.softmax(-1)
        if hard:
            alpha = F.one_hot(alpha.argmax(-1),PACKED_KEYS).to(alpha.dtype)
        tags = program.tags[:,:PACKED_KEYS]
        # Only the initial placement is explicit to the writer during execution.
        initial = self.value(ids[:,:PACKED_KEYS]).gather(
            1,tags.argsort(1).unsqueeze(-1).expand(-1,-1,self.value.embedding_dim))
        strength = alpha[:,:-1].unsqueeze(-1)
        state = fold_affine(initial,1-strength,strength*self.value(ids[:,PACKED_KEYS:]).unsqueeze(2))
        read = (alpha[:,-1,:,None]*state).sum(1)
        return self.output(read),field_logits


@torch.inference_mode()
def check(net,batch,packet,world):
    changed,gold=counterfactual(batch,world)
    inv=world.argsort(-1)
    result={}
    for hard in (False,True):
        output,where=net(batch,packet,hard)
        after,_=net(batch,packet,hard,changed)
        paired = (complete(output,batch.final_op,inv).argmax(-1)==batch.target)&(
            complete(after,batch.final_op,inv).argmax(-1)==gold)
        route = where.argmax(-1)==questions(batch)
        result["hard" if hard else "soft"]={
            "pair":float(paired.float().mean()),
            "protected":float(paired[~batch.edited].float().mean()),
            "write":float(route[:,:-1].float().mean()),
            "read":float(route[:,-1].float().mean())}
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--steps",type=int,default=360)
    cli.add_argument("--writes",type=int,nargs="+",default=[12,64])
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    torch.set_num_threads(2)
    world,_=freeze_facts(0)
    inv=world.argsort(-1)
    old=SlotTask(world,packed=True)
    tests={}
    for writes in args.writes:
        test=old.heldout(768,writes)
        tests[writes]=(test,Catalog(676,"cpu").packet(questions(test),True))
    rows={}
    for variant,aux in (("answer-only",0.),("address-labels",1.)):
        source=SlotTask(world,packed=True)
        catalog=Catalog(481,"cpu")
        torch.manual_seed(0)
        model=AnswerBank()
        opt=torch.optim.AdamW(model.parameters(),lr=.009)
        series=[]
        for i in range(1,args.steps+1):
            batch=source.sample(96,2+i%3)
            gold=questions(batch)
            packet=catalog.packet(gold,False)
            output,where = model(batch,packet)
            loss=F.cross_entropy(complete(output,batch.final_op,inv),batch.target)
            if aux:
                loss=loss+aux*F.cross_entropy(where.flatten(0,1),gold.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if i%60==0 or i==args.steps:
                row = {"step":i, "writes":{str(w):check(model,t,h,world) for w,(t,h) in tests.items()}}
                series.append(row)
                print(variant,row,flush=True)
        rows[variant]=series
    args.out.write_text(json.dumps({"seed":0,"steps":args.steps,"writes":args.writes,"rows":rows},indent=2)+"\n")


if __name__=="__main__":
    main()
