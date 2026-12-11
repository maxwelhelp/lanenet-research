"""Remove operator families from frozen integrated checkpoints and time what remains."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch import nn

from glm_loop_model import Shape
from glm_loop_run import evaluate, sync
from glm_loop_task import LookupTask
from integrated_flow import FlowLookup, PALETTES, VARIANTS, upgrade


class SkipOperator(nn.Module):
    def forward(self,value):
        return torch.zeros_like(value)


@contextmanager
def remove(model, kinds):
    old = {key:model.block.operators[key] for key in kinds}
    try:
        for key in old:
            model.block.operators[key] = SkipOperator()
        yield
    finally:
        for key,module in old.items():
            model.block.operators[key] = module


@torch.inference_mode()
def benchmark(model, records):
    device = records.device
    for _ in range(4):
        model(records)
    timing=[]
    for _ in range(7):
        sync(device)
        start = perf_counter()
        for _ in range(12):
            model(records)
        sync(device)
        timing.append((perf_counter()-start)*1000/12)
    return median(timing)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint",type=Path,nargs="+",required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    torch.set_num_threads(2)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data=LookupTask(205,device).heldout(768,12,seed=733)
    results={}
    for path in args.checkpoint:
        state=torch.load(path,weights_only=True,map_location=device)
        palette,_=VARIANTS[state["variant"]]
        model=upgrade(FlowLookup(PALETTES[palette]).to(device),Shape(**state["shape"])).eval()
        model.load_state_dict(state["weights"])
        modes={"full":()}
        for name in model.block.operators:
            modes["without-"+name]=(name,)
        if model.block.operators:
            modes["without-all"]=tuple(model.block.operators)
        rows={}
        for name,kinds in modes.items():
            with remove(model,kinds):
                measured=evaluate(model,data,diagnostic=True)
                measured["ms"]=benchmark(model,data.records[:32])
                rows[name]=measured
        delta = model.block.operators["delta"] if "delta" in model.block.operators else None
        if delta is not None:
            original = delta.chunk
            subset = data.records[:32]
            with torch.inference_mode():
                reference = model(subset)
            try:
                for chunk in (8, 32, 64):
                    delta.chunk = chunk
                    with torch.inference_mode():
                        alternative = model(subset)
                    torch.testing.assert_close(reference, alternative, atol=6e-5, rtol=2e-5)
                    rows[f"delta-chunk-{chunk}"] = {
                        **rows["full"], "ms": benchmark(model, subset),
                        "max_logit_difference": float((reference-alternative).abs().max())}
            finally:
                delta.chunk = original
        results[path.stem]=rows
        print(path.stem,[(name,round(v["composed"],3),round(v["ms"],2)) for name,v in rows.items()],flush=True)
    args.out.write_text(json.dumps({"device":str(device),"batch":32,"length":25,"rows":results},indent=2)+"\n")


if __name__=="__main__":
    main()
