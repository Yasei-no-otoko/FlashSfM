"""Aggregate native RDNA floating atomics benchmark (26 cases, 130 measured runs)."""
import json,csv,pathlib,statistics as st,math
ROOT=pathlib.Path(__file__).resolve().parents[2]
src=ROOT/'results'
out=pathlib.Path(__file__).resolve().parent
base={(x['scene'],x['setting']):x for x in csv.DictReader((out/'pose_benchmark_scenes.csv').open()) if x['mode']=='hip'}
rows=[];raw=[]
for f in sorted(src.glob('pose_*_hip_native_atomic_rep5.json')):
 d=json.loads(f.read_text());assert len(d)==5 and [x['iteration'] for x in d]==list(range(1,6))
 x=d[0];key=x['scene'],x['setting'];b=base[key]
 assert all((y['scene'],y['setting'],y['mode'],y['n'])==(x['scene'],x['setting'],'hip',x['n']) for y in d)
 assert all(y['elapsed']>0 and math.isfinite(y['elapsed']) and math.isfinite(y['score']['auc1']) and math.isfinite(y['score']['auc5']) for y in d)
 r={k:x[k] for k in ('scene','setting','n')}
 r.update(seconds=st.median(y['elapsed'] for y in d),decode_seconds=st.median(y['decode'] for y in d),sfm_seconds=st.median(y['sfm'] for y in d),auc1=st.mean(y['score']['auc1'] for y in d),auc5=st.mean(y['score']['auc5'] for y in d),mean_registered=st.mean(y['registered'] for y in d),runs=5)
 r.update(baseline_seconds=float(b['seconds']),baseline_auc1=float(b['auc1']),baseline_auc5=float(b['auc5']),baseline_registered=float(b['mean_registered']),speedup=float(b['seconds'])/r['seconds'])
 rows.append(r);raw.extend({k:v for k,v in y.items() if k!='backend_stats'} for y in d)
assert len(rows)==26 and len(raw)==130 and len({(r['scene'],r['setting']) for r in rows})==26
summary=[]
for setting in ['fastest','fine']:
 for label,count in [('Mip-NeRF 360 (9)',9),('all view-synthesis inputs (13)',13)]:
  q=[r for r in rows if r['setting']==setting and (count==13 or '/' not in r['scene'])]
  assert len(q)==count
  z=dict(dataset=label,setting=setting,scenes=count,images=sum(r['n'] for r in q))
  for k in ['seconds','decode_seconds','sfm_seconds','auc1','auc5','baseline_seconds','baseline_auc1','baseline_auc5']:z[k]=st.mean(r[k] for r in q)
  z['registered']=sum(r['mean_registered'] for r in q);z['baseline_registered']=sum(r['baseline_registered'] for r in q);z['speedup']=z['baseline_seconds']/z['seconds']
  if count==9:
   paper=.42 if setting=='fastest' else .63
   z.update(paper_seconds=paper,relative_rtx_speed=paper/z['seconds'],relative_to_fp32_peak_ratio=(paper/z['seconds'])/(29.7/82.6))
  summary.append(z)
with (out/'rdna_native_atomic_scenes.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(out/'rdna_native_atomic_raw.json').write_text(json.dumps(raw,indent=2)+'\n')
(out/'rdna_native_atomic_summary.json').write_text(json.dumps({'source_commit':'71526ee','scope':'Camera pose only; same data/settings; median five measured runs per scene and unweighted mean of per-scene medians; AUC five-run unweighted mean. Baseline from 95ff9a3 published benchmark; external RTX4090 paper not measured here.','raw_run_count':len(raw),'aggregate':summary,'scene_measurements':rows},indent=2)+'\n')
print(json.dumps(summary,indent=2))
