"""CPU-only numerical/latency gate for rotation averaging. No protected data."""
import os,ctypes,time,statistics,pathlib,json,argparse
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['scalar','sse2','avx2','avx512'],required=True);p.add_argument('--rep',type=int,default=5);a=p.parse_args()
root=pathlib.Path(__file__).resolve().parents[1]
os.environ['FLASHSFM_RA_SIMD']=a.mode
base=ctypes.CDLL(str(root/'local/zen5_ra/ra_baseline.dll'))
simd=ctypes.CDLL(str(root/'local/zen5_ra/ra_simd.dll'))
simd.fs_ra_simd_mode.restype=ctypes.c_int
ptr=lambda x: x.ctypes.data_as(ctypes.c_void_p)
def test(lib,N,pairs,rel,w):
    R=np.empty((N,3,3),np.float32);reg=np.empty(N,np.uint8);err=np.empty(len(pairs),np.float32)
    t=time.perf_counter();n=lib.fs_rotavg(N,len(pairs),ptr(pairs),ptr(rel),ptr(w),ptr(R),ptr(reg),ptr(err),ctypes.c_float(5.),8,20);elapsed=time.perf_counter()-t
    return n,R,reg,err,elapsed
def rot(v):
    theta=np.linalg.norm(v);u=v/theta;x,y,z=u
    K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(theta)*K+(1-np.cos(theta))*(K@K)
rng=np.random.default_rng(4501);rows=[]
for N in [64,194,311,512]:
    R=np.stack([rot(v) for v in rng.normal(0,.2,(N,3))])
    edges={(i,i+1) for i in range(N-1)}
    for i in range(N):
        for j in rng.choice(N,min(18,N),replace=False):
            if i!=j:edges.add(tuple(sorted((i,int(j)))))
    pairs=np.array(sorted(edges),np.int32)
    rel=np.array([rot(rng.normal(0,.003,3))@R[j]@R[i].T for i,j in pairs],np.float32)
    w=rng.uniform(.5,2.,len(pairs)).astype(np.float32)
    test(base,N,pairs,rel,w);test(simd,N,pairs,rel,w)
    B=[];S=[];diff=[];e_diff=[]
    for i in range(a.rep):
        x=test(base,N,pairs,rel,w);y=test(simd,N,pairs,rel,w);B.append(x[-1]);S.append(y[-1])
        assert x[0]==y[0]==N and np.array_equal(x[2],y[2]) and np.isfinite(y[1]).all()
        diff.append(float(np.max(np.abs(x[1]-y[1]))));e_diff.append(float(np.max(np.abs(x[3]-y[3]))))
    result=dict(n=N,pairs=len(pairs),selected=simd.fs_ra_simd_mode(),mode=a.mode,baseline_ms=statistics.median(B)*1000,simd_ms=statistics.median(S)*1000,max_matrix_delta=max(diff),max_error_deg_delta=max(e_diff),baseline_ms_raw=[x*1000 for x in B],simd_ms_raw=[x*1000 for x in S])
    assert result['max_matrix_delta']<1e-5 and result['max_error_deg_delta']<1e-4,result
    print(json.dumps(result),flush=True);rows.append(result)
(root/'local/zen5_ra'/f'gate_{a.mode}.json').write_text(json.dumps(rows,indent=2))

