"""Run all frozen pixel-model comparisons. Reuses the original 4-call trials."""
import argparse
import csv
import json
import time

import torch
from bespoke import dopri_path, fit
from evaluate import rollout
from image_eval import rng, sliced_error
from images import pixels
from pixel_train import DIR, load, folder
from pixel_metrics import test_partition, load_probe, feature_distance
from pixel_solver import noise, two_stage, calibrate, reference, CAL_N, TEST_N
from pixel_transfer import read_grid

OUT = DIR/'budgets'


def score(raw, ctx, ref):
    real, feat, f, scale, dirs = ctx
    image = ((raw+1)*.5).clamp(0,1)
    return dict(pixel_sw2_sq=sliced_error(image,real,dirs),
                feature_distance=feature_distance(feat(image)/scale,f/scale),
                endpoint_per_pixel=(raw-ref).square().mean().item() if ref is not None else '')


def evaluation(ds, split):
    real = pixels(ds,False)[test_partition()[split]]
    feat = load_probe(ds)[:-1]
    f = feat(real)
    dirs = torch.nn.functional.normalize(torch.randn(784,512,generator=rng([9015,32002][split])),dim=0)
    return real, feat, f, f.std(0).clamp_min(.01), dirs


def trial(ds, seed, resume=False):
    net = load(ds,seed)
    cal = noise(9012,CAL_N)
    path = dopri_path(net,cal)
    target = reference(net,cal)
    print(ds,seed,'teacher mse',float((target-path[-1]).square().mean()),flush=True)
    orig = torch.load(folder(seed)/f'{ds}_samples.pt',weights_only=True)
    x = noise(9013,TEST_N)
    ctx, extra = evaluation(ds,0), evaluation(ds,1)
    fresh = noise(32001,len(extra[0]))
    for k in (4,2,8):
        dest = OUT/f'{ds}_{seed}_{k}'
        if resume and dest.with_suffix('.csv').exists():
            continue
        start = time.monotonic()
        n = k//2
        bes, trace = fit(net,n,path)
        ctrl, loss = fit(net,n,path,target,checkpoints=(40,))
        models = {'bespoke':bes[40],'bespoke120':bes[120],'bespoke_end':ctrl[40]}
        params = {'local_loss':trace,'end_loss':loss,'teacher_mse':float((target-path[-1]).square().mean())}
        for name,model in models.items():
            params[name] = [v.detach().tolist() for v in model.grid()]
        widths = torch.full((n,),1/n)
        rk = {s:(widths,torch.full_like(widths,c)) for s,c in
              [('midpoint',.5),('heun',1.),('ralston',2/3)]}
        for name in ['time','stage','both']:
            if n==1 and name!='stage':
                # A single step has fixed width. The joint and stage-only fits coincide.
                rk[name] = rk['midpoint' if name=='time' else 'stage']
            else:
                rk[name] = read_grid(ds,name,seed) if k==4 else calibrate(net,cal,target,name,n)
        params.update({s:[a.tolist(),b.tolist()] for s,(a,b) in rk.items()})
        rows = []
        examples = {}
        for name in ['euler',*rk,*models]:
            def solve(b):
                if name=='euler':
                    return rollout(net,b,torch.full((k,),1/k))
                if name in models:
                    return models[name](net,b)
                return two_stage(net,b,*rk[name])
            def generate(z):
                return torch.cat([solve(batch) for batch in z.split(64)])
            if k==4 and name in orig:
                torch.testing.assert_close(solve(x[:64]),orig[name][:64],atol=1e-5,rtol=1e-5)
                raw = orig[name]
            else:
                raw = generate(x)
            assert torch.isfinite(raw).all()
            examples[name] = raw[:20].clone()
            base = dict(dataset=ds,seed=seed,nfe=k,solver=name)
            rows.append(dict(**base,split='main',n=len(x),**score(raw,ctx,orig['reference'])))
            if k==4 and name in ['midpoint','time','stage','both',*models]:
                rows.append(dict(**base,split='disjoint',n=len(fresh),**score(generate(fresh),extra,None)))
        examples['reference'] = orig['reference'][:20].clone()
        torch.save(examples,dest.with_suffix('.pt'))
        dest.with_suffix('.json').write_text(json.dumps(params,indent=1)+'\n')
        with dest.with_suffix('.csv').open('w',newline='') as f:
            wr = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            wr.writeheader()
            wr.writerows(rows)
        print(ds,seed,k,'seconds',round(time.monotonic()-start),[(r['solver'],round(1000*r['pixel_sw2_sq'],3)) for r in rows if r['split']=='main'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',choices=['mnist','fashion','all'],default='all')
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    parser.add_argument('--resume', action='store_true', help='skip completed dataset/seed/budget CSVs')
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True,parents=True)
    for seed in args.seeds:
        for ds in (['mnist','fashion'] if args.dataset=='all' else [args.dataset]):
            trial(ds,seed,args.resume)
