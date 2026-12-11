"""Single-query second pass when post-attention operators are pointwise."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from glm_loop_model import Shape
from glm_loop_run import sync
from glm_loop_task import LookupTask
from integrated_flow import FlowLookup, PALETTES, VARIANTS, upgrade


def final_only(model, records, policy=None):
    block=model.block
    if any(op != "mlp" for op in block.operators):
        raise ValueError("temporal operators need the second-pass prefix")
    x=model.encode(records)
    proposed,(old,old_k,old_v)=block.first(x)
    first,_=model.damp(x,proposed,0)
    if model.shape.repeats==1:
        return model.score(first)
    second=model.other if model.shape.untied else block
    policy=model.shape.cache if policy is None else policy
    norm=second.norm(first)
    q=second.make_q(norm[:,-1:])
    if policy=="dense":
        k,v=second.make_kv(norm)
    elif policy=="shared":
        k,v=old_k,old_v
    elif policy in ("reuse-hybrid","refresh-hybrid","guard-hybrid"):
        fresh_q=norm[:,-1:]
        old_q=old[:,-1:]
        if policy=="guard-hybrid":
            a=F.normalize(second.iq(old_q),dim=-1)
            b=F.normalize(second.iq(fresh_q),dim=-1)
            refresh=(1-(a*b).sum(-1,keepdim=True))>.12
            query=torch.where(refresh,fresh_q,old_q)
        else:
            query=old_q if policy=="reuse-hybrid" else fresh_q
        ix=second.rank_scores(query,old).topk(min(model.shape.k_count,old.size(1)),dim=-1).indices[:,0]
        rows=torch.arange(len(x),device=x.device)[:,None]
        local_k,local_v=second.make_kv(norm[:,-model.shape.window:])
        k=torch.cat((old_k[rows,ix],local_k),dim=1)
        v=torch.cat((old_v[rows,ix],local_v),dim=1)
    else:
        raise ValueError(policy)
    # The final query can read every key in its already-causal selected set.
    update=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)).transpose(1,2)
    proposed=second.transform(first[:,-1:],update)
    final,_=model.damp(first[:,-1:],proposed,1)
    return model.score(final)


def time_call(function, device):
    for _ in range(5):
        function()
    times=[]
    for _ in range(8):
        sync(device)
        t=perf_counter()
        for _ in range(20):
            function()
        sync(device)
        times.append((perf_counter()-t)*50)
    return median(times)


@torch.inference_mode()
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    torch.set_num_threads(2)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state=torch.load(args.checkpoint,weights_only=True,map_location=device)
    palette,_=VARIANTS[state["variant"]]
    model=upgrade(FlowLookup(PALETTES[palette]).to(device),Shape(**state["shape"])).eval()
    model.load_state_dict(state["weights"])
    records=LookupTask(635,device).heldout(64,12).records
    rows={}
    for policy in ("dense","shared","reuse-hybrid","refresh-hybrid","guard-hybrid"):
        before=lambda: model(records,cache_policy=policy)
        after=lambda: final_only(model,records,policy)
        a,b=before(),after()
        torch.testing.assert_close(a,b,atol=4e-5,rtol=2e-5)
        rows[policy]={"full_ms":time_call(before,device),"final_ms":time_call(after,device),
                      "max_diff":float((a-b).abs().max())}
    args.out.write_text(json.dumps({"device":str(device),"batch":64,"length":25,"rows":rows},indent=2)+"\n")
    print(rows,flush=True)


if __name__=="__main__":
    main()
