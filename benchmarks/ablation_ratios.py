"""Effect of the baseline ratios on Tanks and Temples (fastest) and on NYC and London (both settings), 3 runs each.   .venv/bin/python benchmarks/ablation_ratios.py   -> results/ablation_ratios.json"""

import os, sys, json, numpy as np

H = os.path.abspath(os.path.dirname(__file__) + "/..")
sys.path[:0] = [H, H + "/benchmarks/sfm"]
from data import load,scenes,score
import ours
R={}
for key in scenes('tnt')+['zip/nyc','zip/london']:
    o=load(key)
    for v in ('fastest','fine') if key.startswith('zip') else ('fastest',):
        for n,x in (('on',{}),('off',dict(ratio=False))):
            L=[]
            for i in range(4):
                q,t=ours.once(o,{**ours.SET[v],**ours.options(o),**x})
                c=q.c.cpu().numpy().astype(float);Rr=q.R.cpu().numpy();tt=-np.einsum('nij,nj->ni',Rr,c)
                e=score(o,{m:(Rr[j],tt[j]) for j,m in enumerate(o.names) if q.reg[j]})
                if i: L.append((e['auc1'],e['auc5']))
                del q
            R[f'{key} {v} {n}']=L
            print(f'{key:28s}{v:8s}{n:4s}',' '.join(f'{a:5.1f}/{b:5.1f}' for a,b in L),flush=True)
    del o
json.dump(R,open(H + '/results/ablation_ratios.json','w'))
for n in('on','off'):
    print(n,np.mean([np.mean(v,0) for k,v in R.items() if k.startswith('tnt') and k.endswith(' '+n)],0))
