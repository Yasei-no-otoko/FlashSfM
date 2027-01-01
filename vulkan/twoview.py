"""Native Vulkan five-point RANSAC/two-view geometry (experimental)."""
import ctypes as C,pathlib,numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
class TwoView:
    def __init__(self,build=ROOT/'build'/'vulkan'):
        f=self.lib=C.CDLL(str(build/'Release'/'flashsfm_vk.dll'))
        f.fs_vk_twoview_create.argtypes=[C.c_char_p];f.fs_vk_twoview_create.restype=C.c_void_p
        f.fs_vk_twoview_destroy.argtypes=[C.c_void_p];f.fs_vk_error.restype=C.c_char_p
        f.fs_vk_twoview.argtypes=[C.c_void_p]*7+[C.c_int]*5+[C.c_float,C.c_int,C.c_void_p,C.c_float,C.c_void_p]+[C.c_void_p]*7
        f.fs_vk_twoview.restype=C.c_int
        self.ctx=f.fs_vk_twoview_create(str(build/'twoview.spv').encode())
        if not self.ctx:raise RuntimeError(f.fs_vk_error().decode())
    def close(self):
        if self.ctx:self.lib.fs_vk_twoview_destroy(self.ctx);self.ctx=None
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def solve(self,kp,foc,pp,pairs,m,nm,thr=2.,hyps=2,sel=None,fscale=1.,want_inl=True,fsv=None):
        kp,foc,pp=[np.ascontiguousarray(x,np.float32) for x in (kp,foc,pp)]
        pairs,m,nm=[np.ascontiguousarray(x,np.int32) for x in (pairs,m,nm)]
        N,K,D=kp.shape;P,M,_=m.shape;Q=P if sel is None else len(sel)
        assert D==4 and foc.shape==(N,) and pp.shape==(N,2) and pairs.shape==(P,2) and m.shape==(P,M,2) and nm.shape==(P,)
        sel=None if sel is None else np.ascontiguousarray(sel,np.int32)
        fsv=None if fsv is None else np.ascontiguousarray(fsv,np.float32)
        assert fsv is None or fsv.shape==(Q,)
        R=np.empty((Q,3,3),np.float32);t=np.empty((Q,3),np.float32);n=np.empty(Q,np.int32);a=np.empty(Q,np.float32);s=np.empty(Q,np.float32);inl=np.empty((Q,M),np.uint32) if want_inl else None;tim=np.zeros(2,np.float64)
        ptr=lambda x:None if x is None else x.ctypes.data
        rc=self.lib.fs_vk_twoview(self.ctx,*map(ptr,(kp,foc,pp,pairs,m,nm)),N,K,M,P,Q,thr,hyps,ptr(sel),fscale,ptr(fsv),*map(ptr,(R,t,n,a,s,inl,tim)))
        if rc:raise RuntimeError(f'Vulkan two-view error {rc}: {self.lib.fs_vk_error().decode()}')
        return R,t,n,a,s,None if inl is None else inl.astype(np.uint8),tim
def fixture():
    rng=np.random.default_rng(812);K=128
    X=np.column_stack((rng.uniform(-1.7,1.7,(K,2)),rng.uniform(3.,7.,K)))
    theta=.11;R=np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])
    t=np.array([.5,.02,.04]);Y=X@R.T+t
    foc=np.array([900.,920.],np.float32);pp=np.array([[640.,480.],[640.,480.]],np.float32)
    kp=np.zeros((2,K,4),np.float32);kp[0,:,:2]=(X[:,:2]/X[:,2:])*foc[0]+pp[0];kp[1,:,:2]=(Y[:,:2]/Y[:,2:])*foc[1]+pp[1]
    m=np.stack([np.arange(K),np.arange(K)],axis=-1)[None];p=np.array([[0,1]],np.int32);n=np.array([K],np.int32)
    return (kp,foc,pp,p,m,n),R,t/np.linalg.norm(t)
if __name__=='__main__':
    args,R,t=fixture()
    with TwoView() as v:
        for i in range(6):
            a,b,n,ang,sc,il,tim=v.solve(*args,hyps=2)
            rot=float(np.degrees(np.arccos(np.clip((np.trace(a[0]@R.T)-1)/2,-1,1))));trans=float(np.degrees(np.arccos(np.clip(b[0]@t,-1,1))))
            print('inliers',int(n[0]),'rotation_deg',rot,'translation_deg',trans,'ms',tim.tolist(),flush=True)
            assert n[0]>=125 and rot<1 and trans<1 and np.all(np.isfinite(a)) and np.all(np.isfinite(b))
