"""Train and compare integrated lane configurations from one-lookup warm starts."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from glm_loop_run import calibrate, train
from glm_loop_task import LookupTask
from integrated_flow import FlowLookup, PALETTES, VARIANTS, upgrade
from train import macs_per_token, parameter_count


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    cli.add_argument("--steps", type=int, default=480)
    cli.add_argument("--pre-steps", type=int, default=260)
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--eval-n", type=int, default=640)
    cli.add_argument("--lr", type=float, default=0.0018)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    task = LookupTask(args.seed, device)
    validation = {key:task.heldout(args.eval_n, size) for key,size in (("short",8),("longer",12))}
    pre = task.sample(args.pre_steps * args.batch, 8, .45)
    data = LookupTask(args.seed+51, device).sample(args.steps * args.batch,8,.78)
    example = validation["short"].records[:2].cpu()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out.parent / "integrated_checkpoints"
    checkpoint.mkdir(exist_ok=True)
    results = {"config":vars(args) | {"out":str(args.out)}, "bases":{}, "runs":[]}
    local = {}
    def save():
        temp = args.out.with_suffix(".tmp")
        temp.write_text(json.dumps(results, indent=2)+"\n")
        temp.replace(args.out)
    costs = {}
    for name in args.variants:
        palette,shape = VARIANTS[name]
        torch.manual_seed(args.seed)
        probe = upgrade(FlowLookup(PALETTES[palette]),shape)
        costs[name] = macs_per_token(probe,example)
    limit = min(costs.values()) * args.steps
    for name in args.variants:
        palette,shape = VARIANTS[name]
        if palette not in local:
            torch.manual_seed(args.seed)
            base = FlowLookup(PALETTES[palette]).to(device)
            results["bases"][palette] = train(base, task, [], pre, validation, args,args.pre_steps,
                                               palette+"/first",first=True)
            calibrate(base, LookupTask(183, device), False)
            local[palette] = base
            save()
        model = upgrade(local[palette],shape)
        cap = int(limit/costs[name]+1e-9)
        series = train(model, task, [], data, validation, args,args.steps,name,cap=cap)
        results["runs"].append({"variant":name,"params":parameter_count(model),
                                  "macs_per_token":costs[name],"budget_step":cap,"curve":series})
        if name in ("full-2","4-mixed","6-mixed","4-hybrid","4-guard","4-mix"):
            torch.save({"variant":name,"shape":asdict(shape),"weights":model.state_dict()},
                       checkpoint/(name+".pt"))
        save()


if __name__ == "__main__":
    main()
