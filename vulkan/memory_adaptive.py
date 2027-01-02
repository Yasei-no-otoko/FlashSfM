"""Opt-in UMA-aware dispatch planning. No model/feature/settings changes.

Memory figures are conservative allocation estimates, not measured peak usage.
The policy never expands a Vulkan dispatch from nominal RAM alone: the driver
must report a heap budget and device limits. GPU tests are separate.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import atexit
import ctypes as C
import os
import weakref

MiB=1024**2
GiB=1024**3
ROOT=Path(__file__).resolve().parents[1]
LOG=[]

def enabled():
    return os.environ.get("FLASHSFM_MEMORY_ADAPTIVE","0")=="1"

@dataclass(frozen=True)
class OsMemory:
    total: int
    available: int
    commit_available: int

@dataclass(frozen=True)
class DeviceMemory:
    budget: int=0
    usage: int=0
    free: int=0
    max_allocation: int=0
    max_storage_range: int=0
    max_x: int=0
    max_y: int=0
    max_z: int=0
    eligible_heaps: int=0
    budget_available: bool=False

@dataclass(frozen=True)
class Budget:
    bytes: int
    os_bytes: int
    gpu_bytes: int|None
    gpu_known: bool

def os_memory():
    if os.name!="nt":
        # Fail closed for expansions: Linux free physical alone is insufficient
        # to establish comparable app commit capacity.
        return OsMemory(0,0,0)
    class MemoryStatus(C.Structure):
        _fields_=[("length",C.c_uint32),("load",C.c_uint32)]+[(k,C.c_uint64) for k in
            ("total_phys","avail_phys","total_page","avail_page","total_virtual","avail_virtual","avail_extended")]
    s=MemoryStatus();s.length=C.sizeof(s)
    if not C.windll.kernel32.GlobalMemoryStatusEx(C.byref(s)):
        raise OSError(C.get_last_error(),"GlobalMemoryStatusEx failed")
    return OsMemory(s.total_phys,s.avail_phys,s.avail_page)

class _ProbeSnapshot(C.Structure):
    _fields_=[("heap_budget",C.c_uint64),("heap_usage",C.c_uint64),
              ("heap_free",C.c_uint64),("max_allocation",C.c_uint64),
              ("max_storage_range",C.c_uint32),("max_x",C.c_uint32),
              ("max_y",C.c_uint32),("max_z",C.c_uint32),
              ("eligible_heaps",C.c_uint32),("budget_available",C.c_uint32)]

class Probe:
    def __init__(self):
        dll=ROOT/"build"/"memory_probe"/"Release"/"flashsfm_memory_probe.dll"
        self.lib=C.CDLL(str(dll)); f=self.lib
        f.fs_mem_probe_create.argtypes=[];f.fs_mem_probe_create.restype=C.c_void_p
        f.fs_mem_probe_destroy.argtypes=[C.c_void_p];f.fs_mem_probe_destroy.restype=None
        f.fs_mem_probe_snapshot.argtypes=[C.c_void_p,C.POINTER(_ProbeSnapshot)]
        f.fs_mem_probe_snapshot.restype=C.c_int
        self.ptr=f.fs_mem_probe_create()
        if not self.ptr:raise RuntimeError("Vulkan physical device query failed")
    def close(self):
        if self.ptr:self.lib.fs_mem_probe_destroy(self.ptr);self.ptr=None
    def snapshot(self):
        s=_ProbeSnapshot()
        if self.lib.fs_mem_probe_snapshot(self.ptr,C.byref(s)):
            raise RuntimeError("Vulkan memory budget query failed")
        return DeviceMemory(s.heap_budget,s.heap_usage,s.heap_free,s.max_allocation,
                            s.max_storage_range,s.max_x,s.max_y,s.max_z,s.eligible_heaps,
                            bool(s.budget_available))

_PROBE=None
def vk_memory():
    global _PROBE
    try:
        if _PROBE is None:
            _PROBE=Probe();atexit.register(_PROBE.close)
        return _PROBE.snapshot()
    except (OSError,RuntimeError):
        return DeviceMemory()

def budget(os_state, gpu=None, hip_free_total=None, ceiling=None):
    # Preserve OS/apps headroom on unified-memory systems, plus independent
    # commit reserve. Never add the CPU and GPU values (same physical RAM).
    physical=max(0,os_state.available-max(8*GiB,os_state.total*15//100))
    commit=max(0,os_state.commit_available-max(4*GiB,os_state.total*5//100))
    os_bytes=min(physical,commit)
    gpu_bytes=None
    if gpu is not None and gpu.budget_available:
        gpu_bytes=max(0,gpu.free-max(GiB,gpu.budget*5//100))
    if hip_free_total:
        free,total=hip_free_total
        hip_bytes=max(0,free-max(GiB,total*5//100))
        gpu_bytes=hip_bytes if gpu_bytes is None else min(gpu_bytes,hip_bytes)
    total=os_bytes if gpu_bytes is None else min(os_bytes,gpu_bytes)
    if ceiling is not None:total=min(total,max(0,ceiling))
    return Budget(total,os_bytes,gpu_bytes,gpu_bytes is not None)

def _int_env(name,default,lo,hi):
    try:v=int(os.environ.get(name,default))
    except ValueError:raise ValueError(name+" must be an integer")
    if not lo<=v<=hi:raise ValueError(f"{name} must be between {lo} and {hi}")
    return v

def _ceiling():
    v=_int_env("FLASHSFM_MEMORY_CAP_GIB",32,1,96)
    return v*GiB

def octave_pixels(W,H):
    return sum((W>>o)*(H>>o) for o in range(7) if (min(W,H)>>o)>=24)

def sift_buffers(B,W,H,K):
    """Exact requested bytes in SiftCtx::extract; excludes driver alignment."""
    npix=octave_pixels(W,H)*B
    M=max(4*K,16384)
    return [((B*W*H+3)//4)*4,npix*6*4,B*8,B*M*16,B*4,B*1024*4,
            B*K*16,B*4,B*K*16,B*K*128,B*4,228*4]

def sift_need(N,B,W,H,K,backend):
    # Include full result arrays, gather/FP16 conversion and retained gray
    # batches. In adaptive HIP, use the larger Vulkan workspace estimate.
    # Pinned decoding precedes this snapshot, already charged to available RAM.
    descriptor=N*K*(16+128+256+8+128)
    gray=(4 if backend=="hip" else 1)*B*W*H
    return sum(sift_buffers(B,W,H,K))+descriptor+gray

def _fits_vk_sift(B,W,H,K,gpu):
    if octave_pixels(W,H)*B*6>2**31-1:return False
    if not gpu.max_storage_range or not gpu.max_allocation:return False
    if max(sift_buffers(B,W,H,K))>min(gpu.max_storage_range,gpu.max_allocation):return False
    # SiftCtx dispatches blur/detect with B in z, describe with B in y.
    return K<=gpu.max_x and B<=min(gpu.max_y,gpu.max_z) and (W+31)//32<=gpu.max_x and (H+7)//8<=gpu.max_y

def choose_sift(N,W,H,K,base,cap,backend,b,gpu=None):
    cap=max(1,min(cap,N))
    if not b.gpu_known or (backend=="vk" and (gpu is None or not gpu.budget_available)):
        cap=min(cap,base)
    # Expansion consumes no more than half the fresh budget.
    cap=min(cap,64)
    for size in sorted(set([min(base,cap),cap,1,2,4,8,16,24,32,48,64]),reverse=True):
        if size>cap or size>N:continue
        if backend=="vk" and gpu and gpu.budget_available and not _fits_vk_sift(size,W,H,K,gpu):continue
        if backend=="hip" and octave_pixels(W,H)*size*6>2**31-1:continue
        if sift_need(N,size,W,H,K,backend)<=b.bytes//2:
            return size
    return 0

def _match_sizes(N,K,P,M):
    return [N*K*128,P*8,N*4,P*K*4,P*K*4]+([P*M*8,P*8] if os.environ.get("FLASHSFM_GPU_COMPACT_MATCH","0")=="1" else [])

def match_need(N,K,P,M):
    return sum(_match_sizes(N,K,P,M))+P*(M*8+8)

def choose_match(N,K,P,M,base,cap,b,gpu,coop):
    cap=max(1,min(P,cap))
    if not coop or not (b.gpu_known and gpu.budget_available):cap=min(cap,base)
    if gpu.max_x and K>gpu.max_x:return 0
    cap=min(cap,gpu.max_y or cap)
    # Watchdog guard: do not scale arbitrary uninterrupted GPU launches.
    # Room Fine observed 78ms at K4096/P512 on 8060S, prior pilot is
    # device-specific guidance, not a promised latency. Hard max is 2048
    # full-match pairs, 8192 coarse-vote pairs (target under ~250ms).
    cap=min(cap,8192 if M==1 else (1024 if K>=4096 else 2048))
    ranges=min(gpu.max_storage_range,gpu.max_allocation) if gpu.budget_available else 0
    for size in sorted(set([1,8,16,32,64,128,256,512,1024,2048,4096,8192,min(base,cap),cap]),reverse=True):
        if size>cap:continue
        if ranges and max(_match_sizes(N,K,size,M))>ranges:continue
        if match_need(N,K,size,M)<=b.bytes//2:return size
    return 0

class DescriptorCache:
    """Per-extraction, version-checked quantized CPU descriptors. Never reuse
    across tensor identities or in-place mutation. Weakrefs don't retain GPU tensors.
    """
    def __init__(self):
        self.ref=None;self.cnt_ref=None;self.version=None;self.k=0;self.data=None
    def clear(self):
        self.__init__()
    def get(self,desc,cnt,K,preferred,allow,convert):
        try:v=(desc._version,cnt._version)
        except (AttributeError,RuntimeError):return convert(desc,cnt,K)
        valid=(self.ref and self.ref() is desc and self.cnt_ref and self.cnt_ref() is cnt and self.version==v)
        if not valid:self.clear()
        if valid and self.data is not None and self.k>=K:
            D,Cnt=self.data
            # D can be strided here. Caller passes an explicitly contiguous
            # view to native code. Counts are clipped to the requested prefix.
            return D[:,:K],Cnt.clip(max=K)
        k=max(K,preferred) if allow else K
        result=convert(desc,cnt,k)
        if allow:
            def retire(ref):
                if self.ref is ref or self.cnt_ref is ref:self.clear()
            self.ref=weakref.ref(desc,retire);self.cnt_ref=weakref.ref(cnt,retire)
            self.version=v;self.k=k;self.data=result
        return result[0][:,:K],result[1].clip(max=K)

CACHE=DescriptorCache()
_SETTING="fastest"

def configure(setting):
    global _SETTING
    _SETTING=setting
    LOG.clear();CACHE.clear()

def _snapshot(backend,torch=None):
    os_state=os_memory()
    gpu=vk_memory() if backend=="vk" else None
    hip=None
    if torch is not None:
        try:hip=tuple(int(x) for x in torch.cuda.mem_get_info())
        except (RuntimeError,AttributeError):pass
    b=budget(os_state,gpu,hip,_ceiling())
    return os_state,gpu or DeviceMemory(),b

def plan_sift(images,K,base,backend,torch=None):
    if not enabled():return base
    os_state,gpu,b=_snapshot(backend,torch)
    cap=_int_env("FLASHSFM_MEMORY_SIFT_MAX",64,1,64)
    size=choose_sift(len(images.names),images.W,images.H,K,base,cap,backend,b,gpu)
    event=dict(stage="sift",backend=backend,selected=size,base=base,cap=cap,
               estimated_bytes=sift_need(len(images.names),size,images.W,images.H,K,backend),
               os=asdict(os_state),gpu=asdict(gpu),budget=asdict(b))
    LOG.append(event)
    if size==0:raise MemoryError("No safe SIFT batch fits measured UMA budget")
    return size

def plan_match(N,K,P,M,base,coop):
    if not enabled() or P==0:return base
    os_state,gpu,b=_snapshot("vk")
    cap=_int_env("FLASHSFM_MEMORY_VOTE_MAX",8192,1,8192) if M==1 else _int_env("FLASHSFM_MEMORY_MATCH_MAX",2048,1,2048)
    size=choose_match(N,K,P,M,base,cap,b,gpu,coop)
    LOG.append(dict(stage="vote" if M==1 else "match",backend="vk",selected=size,base=base,cap=cap,
               estimated_bytes=match_need(N,K,size,M),os=asdict(os_state),gpu=asdict(gpu),budget=asdict(b)))
    if size==0:raise MemoryError("No safe matcher batch fits measured UMA budget")
    return size

def descriptor_raw(desc,cnt,K,convert):
    if not enabled() or os.environ.get("FLASHSFM_MEMORY_DESC_CACHE","0")!="1":
        return convert(desc,cnt,K)
    os_state=os_memory();b=budget(os_state,ceiling=_ceiling())
    preferred=min(int(desc.shape[1]), 4096 if _SETTING=="fine" else 2048)
    k=max(K,preferred)
    # Only RAM is considered because retained quantized cache is CPU-side;
    # the same conversion GPU temporary was included in SIFT planning.
    need=int(desc.shape[0])*k*128
    allow=need<=min(512*MiB,b.bytes//8)
    LOG.append(dict(stage="descriptor_cache",preferred=preferred,requested=K,bytes=need,enabled=allow))
    if not allow:CACHE.clear()
    return CACHE.get(desc,cnt,K,preferred,allow,convert)
