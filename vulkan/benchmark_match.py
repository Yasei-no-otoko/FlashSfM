"""Parity/latency test for the Vulkan descriptor-match milestone, not a full SfM benchmark."""
import argparse, ctypes as C, json, pathlib, statistics, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
class Matcher:
    def __init__(self, build):
        self.lib=C.CDLL(str(build/'Release'/'flashsfm_vk.dll'))
        f=self.lib
        f.fs_vk_create.argtypes=[C.c_char_p];f.fs_vk_create.restype=C.c_void_p
        f.fs_vk_destroy.argtypes=[C.c_void_p]
        f.fs_vk_error.restype=C.c_char_p
        f.fs_vk_device.argtypes=[C.c_void_p];f.fs_vk_device.restype=C.c_char_p
        f.fs_vk_match.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_uint32,C.c_uint32,C.c_float,C.c_float,C.c_void_p,C.POINTER(C.c_uint32),C.c_void_p]
        f.fs_vk_match.restype=C.c_int
        self.ctx=f.fs_vk_create(str(build/'match.spv').encode())
        if not self.ctx: raise RuntimeError(f.fs_vk_error().decode())
    @property
    def device(self): return self.lib.fs_vk_device(self.ctx).decode()
    def __enter__(self): return self
    def __exit__(self,*exc): self.lib.fs_vk_destroy(self.ctx)
    def match(self,a,b,ratio=.8,maxd=.7):
        a=np.ascontiguousarray(a,np.uint8);b=np.ascontiguousarray(b,np.uint8)
        assert a.ndim==2 and b.ndim==2 and a.shape[1]==b.shape[1]==128
        out=np.empty((len(a),2),np.uint32);v=C.c_uint32();tim=np.zeros(2,np.float64)
        n=self.lib.fs_vk_match(self.ctx,a.ctypes.data,b.ctypes.data,len(a),len(b),ratio,maxd,out.ctypes.data,C.byref(v),tim.ctypes.data)
        if n<0:raise RuntimeError(self.lib.fs_vk_error().decode())
        return out[:n].copy(),v.value,tim.tolist()
def reference(a,b,ratio=.8,maxd=.7):
    # Original dot on half descriptors rounded to half, packed similarity+column.
    # FP32 is exact for the uint8 dot product; no dependency on CUDA or ROCm.
    dots=((a.astype(np.float32)@b.astype(np.float32).T)/262144).astype(np.float16)
    packed=(dots.view(np.uint16).astype(np.uint32)<<16)|np.arange(len(b),dtype=np.uint32)
    top=np.partition(packed,-2,axis=1)[:,-2:]
    x,y=top[:,1],top[:,0]
    d1=np.arccos(np.minimum((x>>16).astype(np.uint16).view(np.float16).astype(np.float32),1))
    d2=np.arccos(np.minimum((y>>16).astype(np.uint16).view(np.float16).astype(np.float32),1))
    ok=(d1<maxd)&(d1<ratio*d2);r=np.nonzero(ok)[0].astype(np.uint32);c=x[ok]&65535
    col=np.zeros(len(b),np.uint32);np.maximum.at(col,c,(x[ok]&0xffff0000)|r)
    keep=(col[c]&65535)==r
    return np.column_stack((r[keep],c[keep])),int(ok.sum())
def pair(m,a,b,name,runs):
    ref,v=reference(a,b)
    got,gv,cold=m.match(a,b)
    assert np.array_equal(got,ref) and gv==v,(name,got,ref,gv,v)
    t=[]
    for _ in range(runs):
        got,gv,tim=m.match(a,b); assert np.array_equal(got,ref) and gv==v;t.append(tim)
    return dict(name=name,queries=len(a),targets=len(b),matches=len(ref),votes=v,cold_ms=cold,ms=t,median_gpu_ms=statistics.median(x[0] for x in t),median_wall_ms=statistics.median(x[1] for x in t),parity=True)
def sift(path,k):
    import cv2
    im=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
    kp,d=cv2.SIFT_create(nfeatures=k,contrastThreshold=.012).detectAndCompute(im,None)
    order=np.argsort([-p.size for p in kp],kind='stable')[:k]
    return np.asarray(d[order].clip(0,255),np.uint8)
def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',default='');p.add_argument('--runs',type=int,default=5);p.add_argument('--k',type=int,default=2048);p.add_argument('--out',default='results/vulkan_match.json');args=p.parse_args()
    rng=np.random.default_rng(694);a=rng.integers(0,80,size=(257,128),dtype=np.uint8);a=np.round(a.astype(np.float32)/np.linalg.norm(a,axis=1)[:,None]*512).clip(0,255).astype(np.uint8)
    b=np.concatenate([a[:200],a[:12],rng.permutation(a[200:],axis=0)]);b[0,0]=max(int(b[0,0])-1,0)
    with Matcher(ROOT/'build'/'vulkan') as m:
        result={'device':m.device,'scope':'descriptor match only; OpenCV SIFT when using paper images (not upstream SIFT)','runs':args.runs,'results':[pair(m,a,b,'synthetic: ties, column conflicts and non-multiple-of-workgroup',args.runs)]}
        if args.scene:
            paths=sorted(x for x in pathlib.Path(args.scene).iterdir() if x.suffix.lower() in ['.jpg','.jpeg','.png']);assert len(paths)>=2
            a=sift(paths[0],args.k);b=sift(paths[1],args.k)
            result['results'].append(pair(m,a,b,f'{paths[0].parent.parent.name}: {paths[0].name} / {paths[1].name}',args.runs))
        print(json.dumps(result,indent=2))
        out=ROOT/args.out;out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
