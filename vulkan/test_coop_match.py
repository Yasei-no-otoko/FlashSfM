from pathlib import Path
import sys, json,statistics
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from batch import BatchMatcher
from benchmark_match import reference
rng=np.random.default_rng(294)
out=[]
with BatchMatcher(fast='coop') as m, BatchMatcher() as scalar:
 for K in (64,512,2048,4096):
  d=rng.integers(0,80,(3,K,128),dtype=np.uint8);d=np.round(d.astype(np.float32)/np.linalg.norm(d,axis=2)[:,:,None]*512).clip(0,255).astype(np.uint8)
  d[1,:K//2]=d[0,:K//2];d[1,0]=d[1,1];d[2,:K//3]=d[0,:K//3]
  c=np.array([K,K-7,K-1],np.uint32);d[1,K-7:]=0;d[2,K-1:]=0
  p=np.array([[0,1],[1,0],[0,2],[2,0],[1,2],[2,1]],np.uint32)
  ref=[reference(d[i,:int(c[i])],d[j]) for i,j in p]
  def check(q):
   a,n,v,t=q.go(d,c,p,K)
   for k,(r,rv) in enumerate(ref):
    assert int(n[k])==len(r) and int(v[k])==rv and np.array_equal(a[k,:int(n[k])],r),(K,k,int(n[k]),len(r),int(v[k]),rv,a[k,:min(3,int(n[k]))],r[:3])
   return t.tolist()
  check(m);check(scalar)
  a=[check(m) for _ in range(3)];b=[check(scalar) for _ in range(3)]
  row=dict(K=K,pairs=len(p),matches=[len(r) for r,v in ref],votes=[v for r,v in ref],coop_ms=a,scalar_ms=b,coop_med_gpu=statistics.median(x[0] for x in a),scalar_med_gpu=statistics.median(x[0] for x in b),parity=True)
  print(json.dumps(row),flush=True);out.append(row)
Path('results/vulkan_coop_synthetic.json').write_text(json.dumps(out,indent=2))
