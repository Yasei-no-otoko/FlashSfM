"""Opt-in native Vulkan two-view bridge. HIP remains the other stages."""
import atexit
from flashsfm import frontend as F
from .twoview import TwoView
_CTX=None
STATS=[]
def two_view(kp,foc,pp,pairs,m,nm,thr=2.,hyps=2,sel=None,fscale=1.,want_inl=True,fsv=None):
    global _CTX
    if _CTX is None:
        _CTX=TwoView();atexit.register(_CTX.close)
    cpu=lambda x:None if x is None else x.detach().cpu().numpy()
    a=_CTX.solve(*[cpu(x) for x in (kp,foc,pp,pairs,m,nm)],thr=thr,hyps=hyps,sel=cpu(sel),fscale=fscale,want_inl=want_inl,fsv=cpu(fsv))
    STATS.append((len(a[0]),want_inl,*a[-1].tolist()))
    return tuple(None if x is None else F.torch.from_numpy(x).to(F.DEV) for x in a[:-1])
def install():
    F.two_view=two_view
