"""Native Vulkan batch matcher. Does not silently replace the remaining CUDA/HIP kernels."""
import ctypes as C
import pathlib
import os
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
class BatchMatcher:
    def __init__(self, build=ROOT/'build'/'vulkan', fast=False):
        self.lib=C.CDLL(str(build/'Release'/'flashsfm_vk.dll'));f=self.lib
        f.fs_vk_batch_create.argtypes=[C.c_char_p];f.fs_vk_batch_create.restype=C.c_void_p
        f.fs_vk_destroy.argtypes=[C.c_void_p];f.fs_vk_error.restype=C.c_char_p
        f.fs_vk_device.argtypes=[C.c_void_p];f.fs_vk_device.restype=C.c_char_p
        f.fs_vk_batch.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_uint32,C.c_uint32,C.c_uint32,C.c_uint32,C.c_float,C.c_float,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_int]
        f.fs_vk_batch.restype=C.c_int
        coop_shader='batch_match_coop_cull.spv' if os.environ.get("FLASHSFM_GPU_CULL_MATCH","0")=="1" else 'batch_match_coop.spv'
        if fast=='coop' and os.environ.get("FLASHSFM_GPU_COMPACT_MATCH","0")=="1":
            f.fs_vk_batch_create_compact.argtypes=[C.c_char_p,C.c_char_p];f.fs_vk_batch_create_compact.restype=C.c_void_p
            self.ctx=f.fs_vk_batch_create_compact(str(build/coop_shader).encode(),str(build/'batch_compact.spv').encode())
        else:self.ctx=f.fs_vk_batch_create(str(build/(coop_shader if fast=='coop' else ('batch_match_dot.spv' if fast else 'batch_match.spv'))).encode())
        if not self.ctx:raise RuntimeError(f.fs_vk_error().decode())
    def close(self):
        if self.ctx:self.lib.fs_vk_destroy(self.ctx);self.ctx=None
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def go(self,d,counts,pairs,M,ratio=.8,maxd=.7,resident=False):
        d=np.ascontiguousarray(d,np.uint8);counts=np.ascontiguousarray(counts,np.uint32);pairs=np.ascontiguousarray(pairs,np.uint32)
        N,K,D=d.shape;P=len(pairs);assert D==128 and counts.shape==(N,) and pairs.shape==(P,2) and 0<M<=K
        result=np.zeros((P,M,2),np.uint32);nm=np.zeros(P,np.uint32);votes=np.zeros(P,np.uint32);tim=np.zeros(2,np.float64)
        rc=self.lib.fs_vk_batch(self.ctx,d.ctypes.data,pairs.ctypes.data,counts.ctypes.data,N,K,P,M,ratio,maxd,result.ctypes.data,nm.ctypes.data,votes.ctypes.data,tim.ctypes.data,int(not resident))
        if rc:raise RuntimeError(f'Vulkan batch error {rc}: {self.lib.fs_vk_error().decode()}')
        return result,nm,votes,tim
