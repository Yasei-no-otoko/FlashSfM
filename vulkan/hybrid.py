"""Opt-in hybrid FlashSfM test: original orchestration + native HIP kernels +
Vulkan matching. No implicit cross-API pointer import; host staging is measured.
This is a bridge to the full Vulkan port, not a Vulkan-only implementation."""
import atexit,os
import numpy as np
from .batch import BatchMatcher
from .sift import Sift
from .tracks import Tracks
from . import memory_adaptive as memory
from flashsfm import frontend as F, backend as B
_ORIGINAL_CALL=B.call
_CTX=None
_SIFT=None
_SIFT_BATCH=0
_TRACKS=None
STATS=[]
def ctx():
    global _CTX
    if _CTX is None:
        mode=os.environ.get("FLASHSFM_VK_DOT","0");_CTX=BatchMatcher(fast="coop" if mode=="coop" else mode!="0");atexit.register(_CTX.close)
    return _CTX
def _convert(desc,cnt,K):
    d=(desc[:,:K]*512).round().clamp(0,255).to(F.torch.uint8).cpu().numpy()
    return np.ascontiguousarray(d),cnt.clamp(max=K).cpu().numpy()
def raw(desc,cnt,K):
    d,c=memory.descriptor_raw(desc,cnt,K,_convert)
    return np.ascontiguousarray(d),np.ascontiguousarray(c)
def vote(desc,cnt,k=512,tile=8,ratio=.8,maxd=.7):
    d,c=raw(desc,cnt,k);N=len(d);p=np.stack(np.triu_indices(N,1),axis=1).astype(np.uint32)
    V=np.zeros((N,N),np.int32)
    if os.environ.get('FLASHSFM_MATCH_STATS','0')=='1':STATS.append(('vote_candidate_groups',int(np.ceil(c[p[:,0]]/16).sum()),len(p)*(k//16)))
    batch=memory.plan_match(N,k,len(p),1,1024,os.environ.get("FLASHSFM_VK_DOT","0")=="coop")
    for i in range(0,len(p),batch):
        q=p[i:i+batch];_,_,v,t=ctx().go(d,c,q,1,ratio,maxd,resident=i>0)
        V[q[:,0],q[:,1]]=v;V[q[:,1],q[:,0]]=v;STATS.append(('vote',len(q),*t.tolist()))
    return F.torch.from_numpy(V).to(F.DEV)
def match(desc,cnt,pairs,K=4096,M=1024,tile=None,ratio=.8,maxd=.7):
    d,c=raw(desc,cnt,K);p=pairs.cpu().numpy();P=len(p)
    out=np.zeros((P,M,2),np.int32);nm=np.zeros(P,np.int32)
    if os.environ.get('FLASHSFM_MATCH_STATS','0')=='1':STATS.append(('match_candidate_groups',int(np.ceil(c[p[:,0]]/16).sum()),P*(K//16)))
    batch=512 if os.environ.get("FLASHSFM_VK_DOT","0")=="coop" else max(8,min(512,512*1024*1024//(K*K)))
    batch=memory.plan_match(len(d),K,P,min(M,K),batch,os.environ.get("FLASHSFM_VK_DOT","0")=="coop")
    for i in range(0,P,batch):
        q=p[i:i+batch]
        a,n,_,t=ctx().go(d,c,q,min(M,K),ratio,maxd,resident=i>0)
        out[i:i+len(q),:a.shape[1]]=a;nm[i:i+len(q)]=n.clip(max=M)
        STATS.append(('match',len(q),*t.tolist()))
    return F.torch.from_numpy(out).to(F.DEV),F.torch.from_numpy(nm).to(F.DEV)
def extract(images,K=4096,B=16,peak=.02/3,edge=10.,ori=2):
    global _SIFT,_SIFT_BATCH
    if memory.enabled() and _SIFT is not None and B<_SIFT_BATCH:
        _SIFT.close();_SIFT=None
    _SIFT_BATCH=B
    if _SIFT is None:_SIFT=Sift();atexit.register(_SIFT.close)
    N=len(images.names);kp=np.zeros((N,K,4),np.float32);d=np.zeros((N,K,128),np.uint8);cnt=np.zeros(N,np.int32)
    for i in range(0,N,B):
        j=min(N,i+B);images.wait(j)
        a,b,c,t=_SIFT.extract(images.buf[i:j].numpy(),images.size[i:j],K,peak,edge,ori)
        kp[i:j]=a;d[i:j]=b;cnt[i:j]=c
        STATS.append(('sift',j-i,*t.tolist()))
    return F.torch.from_numpy(kp).to(F.DEV),F.torch.from_numpy(d).to(F.DEV).half().mul_(1/512.),F.torch.from_numpy(cnt).to(F.DEV)
def backend_call(name,*args,**kw):
    global _TRACKS
    if name!='fs_tracks':return _ORIGINAL_CALL(name,*args,**kw)
    L,n,p,m,inl,nm,use,K,M,P=args
    if _TRACKS is None:_TRACKS=Tracks();atexit.register(_TRACKS.close)
    out,t=_TRACKS.run(n,*[x.cpu().numpy() for x in (p,m,inl,nm,use)],K)
    L.copy_(F.torch.from_numpy(out.astype(np.int32)).to(F.DEV));STATS.append(('tracks',P,*t.tolist()))
def install(sift=True):
    if os.environ.get('FLASHSFM_VK_TRACKS','0')=='1':B.call=backend_call
    if sift:F.extract=extract
    F.vote=vote;F.match=match
