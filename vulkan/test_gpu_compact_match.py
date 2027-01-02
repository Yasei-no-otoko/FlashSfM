"""CPU-only mathematical oracle; --gpu explicitly requests actual Vulkan A/B."""
import argparse, json, os, statistics
from pathlib import Path
import numpy as np

def reference(best,col,M):
    v,n=0,0; out=np.zeros((M,2), np.uint32)
    for r,x in enumerate(best):
        if not x:continue
        v+=1;c=int(x)&65535
        if int(col[c])&65535==r:
            if n<M:out[n]=r,c
            n+=1
    return out,n,v

def wave_reference(best,col,M):
    K=len(best);out=np.zeros((M,2),np.uint32); n=v=0
    for b in range(0,K,128):
        rs=np.arange(b,b+128);xs=np.zeros(128,np.uint32);xs[:min(128,K-b)]=best[b:b+128]
        cs=xs&65535;live=xs!=0;mutual=live & ((col[np.minimum(cs,K-1)]&65535)==rs)
        ns=mutual.reshape(4,32).sum(1);vs=live.reshape(4,32).sum(1)
        pre=np.cumsum(ns)-ns
        for s in range(4):
            wave=mutual[s*32:(s+1)*32];offset=np.cumsum(wave)-wave
            for l in np.flatnonzero(wave):
                at=n+pre[s]+offset[l]
                if at<M:out[at]=rs[s*32+l],cs[s*32+l]
        n+=int(ns.sum());v+=int(vs.sum())
    return out,n,v

def cpu():
    rng=np.random.default_rng(294);tests=0
    for K in [1,31,32,33,64,127,128,129,256,511,512,2048,4096]:
        for density in [0,.01,.5,1]:
            for M in sorted({1,min(17,K),K}):
                for _ in range(3):
                    rows=np.arange(K,dtype=np.uint32); c=rng.integers(0,K,K,dtype=np.uint32)
                    score=rng.integers(1,65536,K,dtype=np.uint32)<<16
                    valid=rng.random(K)<density
                    best=np.where(valid,score|c,0).astype(np.uint32)
                    col=np.zeros(K,np.uint32);np.maximum.at(col,c[valid],(score|rows)[valid])
                    a=reference(best,col,M);b=wave_reference(best,col,M)
                    assert np.array_equal(a[0],b[0]) and a[1:]==b[1:]
                    tests+=1
    print(json.dumps(dict(cpu_oracle_cases=tests,parity=True)))

def gpu():
    if os.environ.get("FLASHSFM_MEMORY_GPU_EXCLUSIVE")!="YES":raise RuntimeError("exclusive GPU permission required")
    from batch import BatchMatcher
    rng=np.random.default_rng(294)
    os.environ["FLASHSFM_GPU_COMPACT_MATCH"]="0";os.environ["FLASHSFM_GPU_CULL_MATCH"]="0"; a=BatchMatcher(fast='coop')
    os.environ["FLASHSFM_GPU_COMPACT_MATCH"]="1"; b=BatchMatcher(fast='coop')
    os.environ["FLASHSFM_GPU_COMPACT_MATCH"]="0";os.environ["FLASHSFM_GPU_CULL_MATCH"]="1"; cull=BatchMatcher(fast='coop')
    os.environ["FLASHSFM_GPU_COMPACT_MATCH"]="1"; both=BatchMatcher(fast='coop')
    log=[]
    try:
        for K,P in [(64,9),(512,128),(2048,64),(4096,64)]:
            d=rng.integers(0,80,(6,K,128),dtype=np.uint8)
            d=np.round(d.astype(np.float32)/np.linalg.norm(d,axis=2)[:,:,None]*512).clip(0,255).astype(np.uint8)
            d[1,:K//2]=d[0,:K//2];d[1,0]=d[1,1];d[2,:K//3]=d[0,:K//3]
            c=np.array([K,K-7,K-1,0,1,K],np.uint32)
            for j in range(6):d[j,int(c[j]):]=0
            p=rng.integers(0,6,(P,2),dtype=np.uint32);p[0]=[0,1];p[1]=[3,4];p[2]=[4,3]
            for M in [1,min(1024,K)]:
                x=a.go(d,c,p,M);ys=[q.go(d,c,p,M) for q in (b,cull,both)]
                for y in ys:
                    for xx,yy in zip(x[:3],y[:3]):assert np.array_equal(xx,yy),(K,M)
                at=[];bt=[];ct=[];dt=[]
                for trial in range(6):
                    for q,ts in [(a,at),(b,bt),(cull,ct),(both,dt)] if trial%2==0 else [(both,dt),(cull,ct),(b,bt),(a,at)]:
                        z=q.go(d,c,p,M,resident=True)
                        for xx,zz in zip(x[:3],z[:3]):assert np.array_equal(xx,zz),(K,M,trial)
                        if trial:ts.append(z[3].tolist())
                row=dict(K=K,P=P,M=M,parity=True,median_baseline_ms=[statistics.median(x[i] for x in at) for i in range(2)],median_compact_ms=[statistics.median(x[i] for x in bt) for i in range(2)],baseline=at,compact=bt,cull=ct,both=dt,median_cull_ms=[statistics.median(x[i] for x in ct) for i in range(2)],median_both_ms=[statistics.median(x[i] for x in dt) for i in range(2)])
                log.append(row);print(json.dumps(row),flush=True)
    finally:a.close();b.close();cull.close();both.close()
    Path('results').mkdir(exist_ok=True);Path('results/gpu_compact_match_synthetic.json').write_text(json.dumps(log,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true');args=p.parse_args();cpu()
    if args.gpu:gpu()
