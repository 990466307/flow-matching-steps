"""Compare uniform, time-calibrated and stage-calibrated two-stage RK solvers."""
import argparse
import csv
import json
from time import perf_counter

import torch
from evaluate import rollout
from pixel_train import folder, load
from images import SOURCES

NFE = 4
CAL_N = 64
TEST_N = 1024
REF_STEPS = 32
UPDATES = 40


def noise(seed, n):
    return torch.randn(n,784,generator=torch.Generator().manual_seed(seed))


def two_stage(net, x, widths, stages):
    """Explicit RK2 with internal fraction c, preserving b1+b2=1 and b2*c=1/2."""
    t = 0.
    for h,c in zip(widths,stages,strict=True):
        first = net(x,t)
        second = net(x+c*h*first,t+c*h)
        x = x + h*(first+(second-first)/(2*c))
        t = t+h
    return x


def calibrate(net,x,target,mode,steps=NFE//2,lr=.085):
    # Constrain c to [0.25, 1] and initialize at the explicit midpoint rule.
    logits = torch.zeros(steps,requires_grad=mode!="stage")
    c_logits = torch.full((steps,),-0.69314718056,requires_grad=mode!="time")
    opt = torch.optim.Adam([v for v in (logits,c_logits) if v.requires_grad],lr=lr)
    best = float("inf")
    for _ in range(UPDATES):
        widths = logits.softmax(0)
        stages = .25+.75*c_logits.sigmoid()
        pred = two_stage(net,x,widths,stages)
        loss = (pred-target).square().mean()
        if loss.item()<best:
            best = loss.item()
            result = widths.detach().clone(), stages.detach().clone()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return result


def reference(net,x):
    return rollout(net,x,torch.full((REF_STEPS,),1/REF_STEPS),midpoint=True)


def generate(ds, seed=0):
    net = load(ds, seed)
    dest = folder(seed)
    cal = noise(9012,CAL_N)
    start = perf_counter()
    target = reference(net,cal)
    teacher_time = perf_counter()-start
    widths = torch.full((NFE//2,),2/NFE)
    settings = {"euler":(torch.ones(NFE)/NFE,None),
                "midpoint":(widths,torch.full_like(widths,.5)),
                "heun":(widths,torch.ones_like(widths)),
                "ralston":(widths,torch.full_like(widths,2/3))}
    times = {name:0. for name in settings}
    for name in ("time","stage","both"):
        start = perf_counter()
        settings[name] = calibrate(net,cal,target,name)
        times[name] = teacher_time + perf_counter()-start
        print(ds,name,settings[name],flush=True)
    x = noise(9013,TEST_N)
    outputs = {}
    records = []
    for name,(widths,stages) in settings.items():
        def solve(batch):
            if stages is None:
                return rollout(net,batch,widths)
            return two_stage(net,batch,widths,stages)
        outputs[name] = torch.cat([solve(batch) for batch in x.split(64)])
        assert torch.isfinite(outputs[name]).all()
        records.append([name,NFE,json.dumps(widths.tolist()),
                        json.dumps(stages.tolist() if stages is not None else []),times[name]])
    outputs["reference"] = torch.cat([reference(net,b) for b in x.split(64)])
    torch.save(outputs,dest/f"{ds}_samples.pt")
    with (dest/f"{ds}_schedules.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["solver","nfe","widths","stages","calibration_seconds"])
        writer.writerows(records)
    print(ds,"done",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",choices=list(SOURCES)+["all"],default="all")
    parser.add_argument("--seed",type=int,default=0)
    args=parser.parse_args()
    torch.set_num_threads(2)
    for ds in (SOURCES if args.dataset=="all" else [args.dataset]):
        generate(ds,args.seed)
