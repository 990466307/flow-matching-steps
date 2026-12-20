"""Check the experiment matrix and rebuild summary.csv using the standard library."""
from pathlib import Path
import csv
import itertools
import json
import math
from statistics import mean,stdev

OUT = Path(__file__).parent/'results'/'pixels'/'budgets'
NAMES = {'midpoint','time','stage','both','bespoke','bespoke120','bespoke_end'}
ALL = NAMES | {'euler','heun','ralston'}
METRICS = ['pixel_sw2_sq','feature_distance','endpoint_per_pixel']


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def main():
    data = {}
    def add(tag,row):
        key = (tag,row['split'],row['dataset'],int(row['seed']),int(row['nfe']),row['solver'])
        assert key not in data
        values = [float(row[k]) for k in METRICS[:3 if row['split']=='main' else 2]]
        assert all(math.isfinite(x) and x>=0 for x in values)
        data[key] = values
    for ds,seed,k in itertools.product(('mnist','fashion'),range(3),(2,4,8)):
        dest = OUT/f'{ds}_{seed}_{k}'
        params = json.loads(dest.with_suffix('.json').read_text())
        assert len(params['local_loss'])==120 and len(params['end_loss'])==40
        for name in ('bespoke','bespoke120','bespoke_end'):
            t,dt,s,dsdot = params[name]
            assert [len(a) for a in (t,dt,s,dsdot)]==[k+1,k,k+1,k]
            assert t[0]==0 and t[-1]==s[0]==1 and min(dt+s)>0
            assert all(b>a for a,b in zip(t,t[1:]))
        for name in ('time','stage','both'):
            h,c = params[name]
            assert len(h)==len(c)==k//2 and abs(sum(h)-1)<1e-6 and min(h)>0 and .25<=min(c)<=max(c)<=1
        rows = read(dest.with_suffix('.csv'))
        assert {r['solver'] for r in rows if r['split']=='main'}==ALL
        assert {r['solver'] for r in rows if r['split']=='disjoint'}==(NAMES if k==4 else set())
        for r in rows:
            assert (r['dataset'],int(r['seed']),int(r['nfe']))==(ds,seed,k)
            assert (r['split'],int(r['n'])) in [('main',1024),('disjoint',933)]
            add('primary',r)
        if k==2:
            for a,b in [('midpoint','time'),('stage','both')]:
                assert data['primary','main',ds,seed,k,a]==data['primary','main',ds,seed,k,b]
    for r in read(OUT/'matched.csv'):
        md = json.loads((OUT/f"match_{r['dataset']}_{r['seed']}.json").read_text())[r['solver']]
        losses = md['calibration_mse']
        assert float(r['lr'])==md['selected_lr']==md['rates'][losses.index(min(losses))]
        add('matched',r)
    assert len(data)==246
    for r in read(OUT.parent/'replication'/'main.csv'):
        if r['solver'] in ALL:
            vals = data['primary','main',r['dataset'],int(r['seed']),4,r['solver']]
            assert all(math.isclose(x,float(r[m]),rel_tol=1e-5) for x,m in zip(vals,METRICS))
    summary=[]
    for tag,split,ds,k,name in sorted({(a,b,c,d,e) for a,b,c,_,d,e in data}):
        for index,m in enumerate(METRICS[:3 if split=='main' else 2]):
            vals = [data[tag,split,ds,i,k,name][index] for i in range(3)]
            base = [data['primary',split,ds,i,k,'midpoint'][index] for i in range(3)]
            gain = [100*(1-a/b) for a,b in zip(vals,base)]
            summary.append(dict(run=tag,split=split,dataset=ds,nfe=k,solver=name,metric=m,
                  mean=mean(vals),sd=stdev(vals),gain=mean(gain),gain_sd=stdev(gain),
                  wins=sum(a<b for a,b in zip(vals,base)),s0=vals[0],s1=vals[1],s2=vals[2]))
    with (OUT/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0],lineterminator='\n')
        w.writeheader()
        w.writerows(summary)
    print(len(data),'records checked including aliases at NFE 2,',len(summary),'summary rows')


if __name__=='__main__':
    main()
