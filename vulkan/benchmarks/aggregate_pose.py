"""Aggregate the 13-scene pose-only benchmark, preserving five raw runs."""
import argparse,csv,json,pathlib,statistics as st,collections,math
p=argparse.ArgumentParser();p.add_argument('source',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args()
a.out.mkdir(exist_ok=True,parents=True)
groups=collections.defaultdict(list);rows=[];raw=[]
for f in sorted(a.source.glob('pose_*_rep5.json')):
 d=json.loads(f.read_text());assert len(d)==5 and [x['iteration'] for x in d]==list(range(1,6)),f
 x=d[0];key=x['setting'],x['mode']
 assert all((y['scene'],y['setting'],y['mode'],y['n'])==(x['scene'],*key,x['n']) for y in d)
 assert all(math.isfinite(y['elapsed']) and y['elapsed']>0 and math.isfinite(y['score']['auc1']) and math.isfinite(y['score']['auc5']) for y in d)
 row={k:x[k] for k in ('scene','setting','mode','n')}
 row.update(seconds=st.median(y['elapsed'] for y in d),decode_seconds=st.median(y['decode'] for y in d),sfm_seconds=st.median(y['sfm'] for y in d),auc1=st.mean(y['score']['auc1'] for y in d),auc5=st.mean(y['score']['auc5'] for y in d),mean_registered=st.mean(y['registered'] for y in d),runs=len(d))
 raw.extend({k:v for k,v in y.items() if k!='backend_stats'} for y in d);groups[key].append(row);rows.append(row)
assert len(rows)==52 and len(raw)==260
assert len({(x['scene'],x['setting'],x['mode']) for x in rows})==52
summ=[]
for (setting,mode),r in sorted(groups.items()):
 assert len(r)==13
 for name,q in [('Mip-NeRF 360 (9)',[x for x in r if '/' not in x['scene']]),('all view-synthesis inputs (13)',r)]:
  out=dict(dataset=name,scenes=len(q),setting=setting,mode=mode,images=sum(x['n'] for x in q),mean_registered=sum(x['mean_registered'] for x in q))
  out.update({k:st.mean(x[k] for x in q) for k in ('seconds','decode_seconds','sfm_seconds','auc1','auc5')})
  summ.append(out)
out={'snapshot':'95ff9a3','scope':'Camera pose only; no Gaussian training. HIP and Vulkan SIFT+matching / HIP geometry. Same paper images, one warmup and five timed runs. Scene median time and mean AUC; aggregate is unweighted mean over scenes. Upstream RTX4090 figures are external references.','raw_run_count':len(raw),'scene_measurements':rows,'aggregate':summ,'paper_reference':{'paper':'https://arxiv.org/html/2612.45186v1','dataset':'Mip-NeRF 360 (9)','fastest':{'seconds':0.42,'auc1':88.8,'auc5':97.7},'fine':{'seconds':0.63,'auc1':90.9,'auc5':98.1}}}
(a.out/'pose_benchmark_summary.json').write_text(json.dumps(out,indent=2)+'\n')
(a.out/'pose_benchmark_raw.json').write_text(json.dumps(raw,indent=2)+'\n')
with (a.out/'pose_benchmark_scenes.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('Verified',len(rows),'cases,',len(raw),'valid raw runs')
