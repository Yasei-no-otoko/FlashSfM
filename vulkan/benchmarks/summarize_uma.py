"""Summarize existing five-rep UMA results; no GPU or source data access."""
from pathlib import Path
import argparse, json, statistics as st

SCENES=("bicycle","flowers","garden","stump","treehill","room","counter","kitchen","bonsai","tandt/truck","tandt/train","db/drjohnson","db/playroom")
M360=SCENES[:9]
SETTINGS=("fastest","fine")
VARIANTS=("baseline","sift32","sift64","batch","cache","overlap","combined")
def avg(xs):return st.mean(xs)
def med(xs):return st.median(xs)
def parse(p):
    vals=json.loads(p.read_text())
    if len(vals)!=5 or any(x["iteration"] not in (1,2,3,4,5) for x in vals) or len({x["iteration"] for x in vals})!=5:
        raise ValueError(f"{p} expected five distinct timed runs")
    return vals
def summary(vals):
    timing=[v["elapsed"] for v in vals]
    diags=[v.get("memory_diagnostics",{}) for v in vals]
    stages=sorted({s for v in vals for s in v.get("stages",{})})
    chosen={}
    for v in vals:
        for e in v.get("memory_policy",[]):
            if "selected" in e:chosen.setdefault(e["stage"],set()).add(e["selected"])
    return dict(seconds_median=med(timing),seconds_mean=avg(timing),seconds_min=min(timing),seconds_max=max(timing),
                auc1=avg([v["score"]["auc1"] for v in vals]),auc3=avg([v["score"]["auc3"] for v in vals]),
                auc5=avg([v["score"]["auc5"] for v in vals]),registered_min=min(v["registered"] for v in vals),
                registered_mean=avg([v["registered"] for v in vals]),photos=vals[0]["n"],
                decode_median=med([v["decode"] for v in vals]),sfm_median=med([v["sfm"] for v in vals]),
                decode_boundary=vals[0].get("decode_boundary","all_decoded_before_pipeline"),
                stages_median={s:med([v.get("stages",{}).get(s,0) for v in vals]) for s in stages},
                chosen={k:sorted(v) for k,v in chosen.items()},
                pytorch_peak_allocated_bytes=max((d.get("pytorch_peak_allocated",0) for d in diags),default=0),
                pytorch_peak_reserved_bytes=max((d.get("pytorch_peak_reserved",0) for d in diags),default=0),
                os_available_min_sampled_bytes=min((d[b]["os"]["available"] for d in diags for b in ("before","after") if b in d),default=0),
                hip_free_min_sampled_bytes=min((d[b]["hip_free_total"][0] for d in diags for b in ("before","after") if b in d),default=0))
def run(directory,tag,variants,selected_scenes=SCENES):
    raw={};out={}
    for variant in variants:
        raw[variant]={};out[variant]={}
        for setting in SETTINGS:
            raw[variant][setting]={};out[variant][setting]={}
            for scene in selected_scenes:
                p=directory/f"pose_{scene.replace('/','_')}_{setting}_match_vk_{tag}{variant}_rep5.json"
                if p.exists():
                    runs=parse(p);raw[variant][setting][scene]=runs;out[variant][setting][scene]=summary(runs)
    for variant in variants:
        for setting in SETTINGS:
            for scene,v in out[variant][setting].items():
                b=out.get("baseline",{}).get(setting,{}).get(scene)
                if b:
                    v["speedup_vs_baseline"]=b["seconds_median"]/v["seconds_median"]
                    v["auc1_delta"]=v["auc1"]-b["auc1"];v["auc5_delta"]=v["auc5"]-b["auc5"]
                    v["reg_delta"]=v["registered_min"]-b["registered_min"]
                    v["quality_gate"]=v["auc1_delta"]>=-0.5 and v["auc5_delta"]>=-0.2 and v["reg_delta"]>=-1
    aggregate={}
    for variant in variants:
        aggregate[variant]={}
        for setting in SETTINGS:
            d=out[variant][setting];aggregate[variant][setting]={}
            if d:
                found=list(d.values())
                aggregate[variant][setting]["measured_subset"]=dict(
                    scene_count=len(found),scenes=list(d),seconds_mean_scene_median=avg([x["seconds_median"] for x in found]),
                    auc1=avg([x["auc1"] for x in found]),auc5=avg([x["auc5"] for x in found]),
                    registered=sum(x["registered_min"] for x in found),photos=sum(x["photos"] for x in found),
                    all_scene_quality_pass=all(x.get("quality_gate",False) for x in found))
            for name,scene_set in (("m360",M360),("all13",SCENES)):
                found=[d[s] for s in scene_set if s in d]
                if len(found)==len(scene_set):
                    aggregate[variant][setting][name]=dict(seconds_mean_scene_median=avg([x["seconds_median"] for x in found]),
                       auc1=avg([x["auc1"] for x in found]),auc5=avg([x["auc5"] for x in found]),
                       registered=sum(x["registered_min"] for x in found),photos=sum(x["photos"] for x in found),
                       all_scene_quality_pass=all(x.get("quality_gate",False) for x in found))
    return dict(scenes=out,aggregate=aggregate),raw
def main():
    p=argparse.ArgumentParser();p.add_argument("--results",type=Path,default=Path("results"));p.add_argument("--tag",default="uma_");p.add_argument("--variants",nargs="+",default=list(VARIANTS));p.add_argument("--driver",required=True);p.add_argument("--output",type=Path);p.add_argument("--scenes",nargs="+",default=list(SCENES),choices=SCENES)
    a=p.parse_args();res,raw=run(a.results,a.tag,a.variants,a.scenes)
    res["driver"]=a.driver
    res["memory_scope"]="PyTorch allocation and reservation peaks only; OS and HIP free and Vulkan heap budgets are sampled. Not total peak."
    res["quality_gate"]="Per-scene candidate relative to baseline: AUC1 >= -0.5 percentage points, AUC5 >= -0.2 points, registered min >= -1; report each scene."
    if a.output:
        a.output.write_text(json.dumps(res,indent=2))
        # Retain every measured run and memory policy/diagnostics, not per-dispatch timing rows.
        slim={v:{setting:{scene:[{k:x for k,x in row.items() if k!="backend_stats"} for row in rows] for scene,rows in byscene.items()} for setting,byscene in bysetting.items()} for v,bysetting in raw.items()}
        a.output.with_name(a.output.stem+"_raw.json").write_text(json.dumps(slim,indent=1))
    for v in a.variants:
        for setting in SETTINGS:
            d=res["scenes"][v][setting]
            for scene,x in d.items():
                print(f"{v:9} {setting:7} {scene:15} {x['seconds_median']:7.4f}s AUC1 {x['auc1']:6.3f} AUC5 {x['auc5']:6.3f} reg={x['registered_min']}/{x['photos']} speedup={x.get('speedup_vs_baseline',0):.3f} quality={x.get('quality_gate','?')} chosen={x['chosen']}")
    print(json.dumps(res["aggregate"],indent=2))
if __name__=="__main__":main()
