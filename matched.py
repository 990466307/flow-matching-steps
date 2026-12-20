"""Follow-up at NFE=4: equal endpoint objective, teacher, starts, optimizer and LR search.
This is an adapted full solver, not Shaul's weighted local objective.
"""
import csv
import json
import torch
from budget import evaluation, score, OUT
from bespoke import fit
from pixel_train import load, folder
from pixel_solver import noise, reference, calibrate, two_stage

RATES = (.002, .015, .085)


def run(ds,seed):
    net = load(ds,seed)
    cal = noise(9012,64)
    target = reference(net,cal)
    decisions = {}
    selected = {}
    for mode in ('bespoke_end','both'):
        trials = []
        for lr in RATES:
            if mode=='bespoke_end':
                fitted, _ = fit(net,2,cal.unsqueeze(0),target,(40,),lr=lr)
                model = fitted[40]
                params = [t.tolist() for t in model.grid()]
                def solve(b, model=model):
                    return model(net,b)
            else:
                h,c = calibrate(net,cal,target,'both',lr=lr)
                params = [h.tolist(),c.tolist()]
                def solve(b, h=h, c=c):
                    return two_stage(net,b,h,c)
            mse = (solve(cal)-target).square().mean().item()
            trials.append((mse,lr,params,solve))
        mse,lr,params,solve = min(trials,key=lambda x:x[0])
        decisions[mode] = dict(calibration_mse=[t[0] for t in trials],rates=RATES,selected_lr=lr,params=params)
        selected[mode] = solve
    (OUT/f'match_{ds}_{seed}.json').write_text(json.dumps(decisions,indent=1)+'\n')
    ref = torch.load(folder(seed)/f'{ds}_samples.pt',weights_only=True)['reference']
    for split in (0,1):
        ctx = evaluation(ds,split)
        x = noise([9013,32001][split],len(ctx[0]))
        for mode,solve in selected.items():
            pred = torch.cat([solve(b) for b in x.split(64)])
            row = dict(dataset=ds,seed=seed,nfe=4,solver=mode,split=['main','disjoint'][split],
                       lr=decisions[mode]['selected_lr'],**score(pred,ctx,None if split else ref))
            print(ds,seed,mode,split,row['lr'],row['pixel_sw2_sq'],flush=True)
            yield row


if __name__=='__main__':
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True,parents=True)
    rows = [row for seed in range(3) for ds in ('mnist','fashion') for row in run(ds,seed)]
    with (OUT/'matched.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
