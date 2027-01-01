"""Two identical inputs and real paper-scene pair smoke test, no HIP needed."""
import pathlib,sys,json,statistics
import numpy as np,cv2
from sift import Sift
from batch import BatchMatcher
from benchmark_match import reference
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    p=sorted((ROOT/'data/bicycle/images_4').glob('*.JPG'))[:2]
    imgs=[cv2.imdecode(np.fromfile(f,dtype=np.uint8),cv2.IMREAD_GRAYSCALE) for f in p]
    size=np.array([[x.shape[1],x.shape[0]] for x in imgs],np.int32)
    g=np.zeros((len(imgs),max(x.shape[0] for x in imgs),max(x.shape[1] for x in imgs)),np.uint8)
    for i,x in enumerate(imgs):g[i,:x.shape[0],:x.shape[1]]=x
    with Sift() as m,BatchMatcher() as q:
        k,d,c,t=m.extract(g,size);print('sift',c,t,flush=True);assert np.all(c>0);assert np.all(np.isfinite(k))
        assert np.all(k[:,:,:2]>=0)
        pair=np.array([[0,1],[1,0]],np.uint32)
        K=2048;d=np.ascontiguousarray(d[:,:K]);cnt=c.clip(max=K)
        r,n,v,t=q.go(d,cnt,pair,K);print('matching',n,v,t,flush=True)
        for j,(a,b) in enumerate(pair):
            ref,rv=reference(d[a,:cnt[a]],d[b]);assert np.array_equal(r[j,:n[j]],ref) and v[j]==rv,(n[j],len(ref),v[j],rv)
        print('SIFT+batch match parity PASS')
if __name__=='__main__':main()
