"""Native Vulkan port of the upstream batched RootSIFT extractor."""
from pathlib import Path
import ctypes as C
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
class Sift:
    def __init__(self,build=ROOT/'build'/'vulkan'):
        self.lib=C.CDLL(str(build/'Release'/'flashsfm_vk.dll'));f=self.lib
        f.fs_vk_sift_create.argtypes=[C.c_char_p];f.fs_vk_sift_create.restype=C.c_void_p
        f.fs_vk_sift_destroy.argtypes=[C.c_void_p];f.fs_vk_error.restype=C.c_char_p
        f.fs_vk_sift.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_int,C.c_float,C.c_float,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p]
        f.fs_vk_sift.restype=C.c_int
        self.ctx=f.fs_vk_sift_create(str(build).encode())
        if not self.ctx:raise RuntimeError(f.fs_vk_error().decode())
    def close(self):
        if self.ctx:self.lib.fs_vk_sift_destroy(self.ctx);self.ctx=None
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def extract(self,gray,size,K=8192,peak=.004,edge=10.,ori=2):
        gray=np.ascontiguousarray(gray,np.uint8);size=np.ascontiguousarray(size,np.int32)
        B,H,W=gray.shape;assert size.shape==(B,2)
        kp=np.zeros((B,K,4),np.float32);d=np.zeros((B,K,128),np.uint8);c=np.zeros(B,np.uint32);t=np.zeros(2,np.float64)
        rc=self.lib.fs_vk_sift(self.ctx,gray.ctypes.data,size.ctypes.data,B,W,H,K,peak,edge,ori,kp.ctypes.data,d.ctypes.data,c.ctypes.data,t.ctypes.data)
        if rc:raise RuntimeError(f'Vulkan SIFT error {rc}: {self.lib.fs_vk_error().decode()}')
        # Same coarse-to-fine order as upstream torch gather; equal-scale ordering
        # can be nondeterministic due to atomic append.
        o=np.argsort(-kp[:,:,2],axis=1,kind='stable');b=np.arange(B)[:,None]
        return kp[b,o],d[b,o],c,t
