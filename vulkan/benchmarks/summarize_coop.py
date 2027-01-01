import pathlib,json,statistics,csv,shutil
root=pathlib.Path.cwd()
out=root/'results/coop_full';out.mkdir(exist_ok=True)
rows=[]
for p in sorted((root/'results').glob('*coop_full_rep5.json')):
    j=json.loads(p.read_text())
    assert len(j)==5 and all(x['mode']=='match_vk' for x in j)
    shutil.copy2(p,out/p.name)
    row=dict(scene=j[0]['scene'],setting=j[0]['setting'],seconds=statistics.median(x['elapsed'] for x in j),auc1=statistics.mean(x['score']['auc1'] for x in j),auc5=statistics.mean(x['score']['auc5'] for x in j),registered_min=min(x['registered'] for x in j),registered_max=max(x['registered'] for x in j),n=j[0]['n'],decode_seconds=statistics.median(x['decode'] for x in j))
    rows.append(row)
assert len(rows)==26
agg=[]
for preset in ('fastest','fine'):
    for scope in ('m360','all13'):
        x=[r for r in rows if r['setting']==preset and (scope=='all13' or '/' not in r['scene'])]
        agg.append(dict(setting=preset,scope=scope,scenes=len(x),seconds=statistics.mean(r['seconds'] for r in x),auc1=statistics.mean(r['auc1'] for r in x),auc5=statistics.mean(r['auc5'] for r in x),decode_seconds=statistics.mean(r['decode_seconds'] for r in x)))
data=dict(rows=rows,aggregate=agg,preset_settings={'fastest':'upstream default','fine':'K=8192 KM=4096 KW=8192'},device='Ryzen AI Max+ 395/Radeon 8060S',backend='Vulkan cooperative matrix descriptor voting/matching + ROCm 10.4 HIP native atomic geometry; camera poses only')
(root/'vulkan/benchmarks/rdna_coop_summary.json').write_text(json.dumps(data,indent=2))
with (root/'vulkan/benchmarks/rdna_coop_summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print(json.dumps(agg,indent=2))

