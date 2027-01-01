"""Vulkan lock-free union-find tracks (ported from csrc/match.cu)."""
import ctypes as C,pathlib,numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
class Tracks:
    def __init__(self,build=ROOT/'build'/'vulkan'):
        self.lib=C.CDLL(str(build/'Release'/'flashsfm_vk.dll'));f=self.lib
        f.fs_vk_tracks_create.argtypes=[C.c_char_p];f.fs_vk_tracks_create.restype=C.c_void_p
        f.fs_vk_tracks_destroy.argtypes=[C.c_void_p];f.fs_vk_error.restype=C.c_char_p
        f.fs_vk_tracks.argtypes=[C.c_void_p,C.c_void_p,C.c_uint32]+[C.c_void_p]*5+[C.c_uint32]*3+[C.c_void_p]
        f.fs_vk_tracks.restype=C.c_int
        self.ctx=f.fs_vk_tracks_create(str(build/'tracks.spv').encode())
        if not self.ctx:raise RuntimeError(f.fs_vk_error().decode())
    def close(self):
        if self.ctx:self.lib.fs_vk_tracks_destroy(self.ctx);self.ctx=None
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def run(self,n,pairs,m,inl,nm,use,K):
        p,m,i,c,u=[np.ascontiguousarray(x,np.uint32) for x in (pairs,m,inl,nm,use)]
        P,M=m.shape[:2];assert p.shape==(P,2) and m.shape==(P,M,2) and i.shape==(P,M) and c.shape==(P,) and u.shape==(P,)
        assert np.all(c<=M)
        out=np.empty(n,np.uint32);t=np.zeros(2,np.float64)
        rc=self.lib.fs_vk_tracks(self.ctx,out.ctypes.data,n,p.ctypes.data,m.ctypes.data,i.ctypes.data,c.ctypes.data,u.ctypes.data,K,M,P,t.ctypes.data)
        if rc:raise RuntimeError(f'Vulkan tracks error {rc}: {self.lib.fs_vk_error().decode()}')
        return out,t
def reference(n,p,m,inl,nm,use,K):
    L=np.arange(n,dtype=np.uint32)
    def root(x):
        while L[x]!=x:x=L[x]
        return x
    for j,(a,b) in enumerate(p):
        if not use[j]:continue
        for k in range(nm[j]):
            if not inl[j,k]:continue
            i,h=m[j,k];q,r=root(a*K+i),root(b*K+h)
            if q!=r:L[max(q,r)]=min(q,r)
    return np.array([root(x) for x in range(n)],np.uint32)
if __name__=='__main__':
    rng=np.random.default_rng(31);N,K,P,M=32,256,300,128
    p=rng.integers(0,N,(P,2),dtype=np.uint32);m=rng.integers(0,K,(P,M,2),dtype=np.uint32)
    i=rng.integers(0,2,(P,M),dtype=np.uint32);c=rng.integers(0,M+1,P,dtype=np.uint32);u=rng.integers(0,2,P,dtype=np.uint32)
    ref=reference(N*K,p,m,i,c,u,K)
    with Tracks() as t:
        for _ in range(6):
            out,tim=t.run(N*K,p,m,i,c,u,K);assert np.array_equal(out,ref);print('track union-find parity PASS',tim.tolist())
