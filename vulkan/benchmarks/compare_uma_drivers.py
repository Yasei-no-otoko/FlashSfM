"""Compare only verified same-scene driver pairs and summarize WDDM samples."""
import json, pathlib, statistics, argparse
P = pathlib.Path
def read(p): return json.loads(P(p).read_text(encoding="utf-8-sig"))
def aggr(a,scenes):
    rows=[a[s] for s in scenes]
    return dict(seconds=statistics.mean(r["seconds_median"] for r in rows),auc1=statistics.mean(r["auc1"] for r in rows),auc5=statistics.mean(r["auc5"] for r in rows),registered=sum(r["registered_min"] for r in rows),photos=sum(r["photos"] for r in rows))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--old",required=True)
    ap.add_argument("--new",required=True)
    ap.add_argument("--profiles",nargs="+",required=True)
    ap.add_argument("--output",required=True)
    a=ap.parse_args()
    old,new=read(a.old),read(a.new)
    out={"driver_pairs":{}, "sampled_wddm_profiles":[]}
    for setting in ["fastest","fine"]:
        for variant in ["baseline","overlap"]:
            o=old["scenes"][variant][setting];n=new["scenes"][variant][setting]
            ss=list(o)
            assert all(s in n for s in ss)
            ov,nv=aggr(o,ss),aggr(n,ss)
            out["driver_pairs"][f"{setting}_{variant}"]={"scenes":ss,"old":ov,"new":nv,"new_speedup":ov["seconds"]/nv["seconds"],"latency_reduction_percent":100*(1-nv["seconds"]/ov["seconds"])}
    for p in a.profiles:
        q=read(p)
        assert q["exitCode"]==0 and q["driverVersion"]=="32.0.32031.5009"
        rows=[]
        for v in q["samples"]:
            # GPU process records across adapters can include duplicate process allocations
            # on separate devices; this machine has one compute GPU and a remote display.
            # Publish only aggregates, not process names/LUIDs or IDs.
            row={"timestamp":v["time"],"gpu_process_records":len(v["gpuProcesses"]),
                 "wddm_process_shared_bytes":sum(x["sharedBytes"] for x in v["gpuProcesses"]),
                 "wddm_process_dedicated_bytes":sum(x["dedicatedBytes"] for x in v["gpuProcesses"]),
                 "wddm_process_committed_bytes":sum(x["committedBytes"] for x in v["gpuProcesses"]),
                 "process_working_set_bytes":sum(x["workingSetBytes"] for x in v["processes"]),
                 "process_private_commit_bytes":sum(x["privateCommitBytes"] for x in v["processes"]),
                 "os_available_bytes":v["osAvailableBytes"],"os_commit_available_bytes":v["osCommitAvailableBytes"]}
            rows.append(row)
        peaks={k:max(v[k] for v in rows) for k in rows[0] if k.endswith("_bytes") and not k.startswith("os_")}
        mins={k:min(v[k] for v in rows) for k in ("os_available_bytes","os_commit_available_bytes")}
        max_gpu_records=max(v["gpu_process_records"] for v in rows)
        out["sampled_wddm_profiles"].append(dict(variant=q["variant"],setting=q["setting"],scene=q["scene"],driver=q["driverVersion"],
            scope=q["scope"],num_samples=len(rows),max_gpu_records=max_gpu_records,peak_observed=peaks,min_observed=mins,samples=rows))
    P(a.output).write_text(json.dumps(out,indent=2))
    print(json.dumps(out["driver_pairs"],indent=1))
    print(json.dumps([{k:v for k,v in x.items() if k!="samples"} for x in out["sampled_wddm_profiles"]],indent=1))
if __name__=="__main__":main()
