"""Aggregate only numeric results (no images/paths/tensors)."""
import argparse,json,statistics as st
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--tag',default='gpucompact_both');p.add_argument('--candidate',default='both');p.add_argument('--partial',action='store_true');a=p.parse_args()
scenes='bicycle flowers garden stump treehill room counter kitchen bonsai tandt_truck tandt_train db_drjohnson db_playroom'.split()
def medrun(rows):
    out=dict(elapsed=st.median(r['elapsed'] for r in rows),auc1=st.median(r['score']['auc1'] for r in rows),auc5=st.median(r['score']['auc5'] for r in rows),registered_min=min(r['registered'] for r in rows),registered_max=max(r['registered'] for r in rows),n=rows[0]['n'],stages={k:st.median(r['stages'][k] for r in rows) for k in rows[0]['stages']})
    for key in ('vote','match'):
        out[key+'_gpu_ms']=st.median(sum(z[2] for z in r['backend_stats'] if z[0]==key) for r in rows)
        out[key+'_wall_ms']=st.median(sum(z[3] for z in r['backend_stats'] if z[0]==key) for r in rows)
    return out
report={}
for setting in ('fastest','fine'):
    pairs=[]
    for s in scenes:
        paths=[Path(f'results/pose_{s}_{setting}_match_vk_{a.tag}_{v}_rep5.json') for v in ('baseline',a.candidate)]
        if not all(x.exists() for x in paths):
            if a.partial:continue
            raise FileNotFoundError(paths)
        aa,bb=[json.loads(x.read_text()) for x in paths]
        if any(len(r)!=5 for r in (aa,bb)):raise ValueError('expected 5 measured trials')
        x,y=medrun(aa),medrun(bb)
        pairs.append(dict(scene=s,baseline=x,candidate=y,speedup=x['elapsed']/y['elapsed'],same_registration=(x['registered_min']==y['registered_min'] and x['registered_max']==y['registered_max']),auc1_delta=y['auc1']-x['auc1'],auc5_delta=y['auc5']-x['auc5'],pass_quality=(y['registered_min']>=x['registered_min'] and y['auc1']>=x['auc1']-.5 and y['auc5']>=x['auc5']-.2)))
    groups={}
    for name,rows in [('all13',pairs),('m360_9',[r for r in pairs if r['scene'] in scenes[:9]])]:
        if rows:
            agg={v:{k:st.mean(r[v][k] for r in rows) for k in ('elapsed','auc1','auc5','vote_gpu_ms','vote_wall_ms','match_gpu_ms','match_wall_ms')} for v in ('baseline','candidate')}
            agg['scenes']=len(rows);agg['speedup']=agg['baseline']['elapsed']/agg['candidate']['elapsed'];agg['all_quality_pass']=all(r['pass_quality'] for r in rows);agg['reg_sums']={v:sum(r[v]['registered_min'] for r in rows) for v in ('baseline','candidate')};groups[name]=agg
    report[setting]=dict(groups=groups,scenes=pairs)
print(json.dumps({k:v['groups'] for k,v in report.items()},indent=2))
if not a.partial:Path('vulkan/benchmarks/gpucompact_full_summary.json').write_text(json.dumps(report,indent=2))
