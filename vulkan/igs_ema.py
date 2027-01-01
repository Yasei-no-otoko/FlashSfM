"""Native Vulkan InstantGS EMA operation gate. No model or training data."""
import ctypes as C,pathlib, numpy as np,json
ROOT=pathlib.Path(__file__).resolve().parents[1]
class Ema:
 def __init__(self,build=ROOT/'build/vulkan'):
  f=self.lib=C.CDLL(str(build/'Release/flashsfm_vk.dll'))
  f.fs_vk_igs_ema_create.argtypes=[C.c_char_p];f.fs_vk_igs_ema_create.restype=C.c_void_p
  f.fs_vk_igs_ema_destroy.argtypes=[C.c_void_p];f.fs_vk_error.restype=C.c_char_p
  f.fs_vk_igs_ema.argtypes=[C.c_void_p]*5+[C.c_int,C.c_int,C.c_float,C.c_void_p];f.fs_vk_igs_ema.restype=C.c_int
  self.ctx=f.fs_vk_igs_ema_create(str(build/'igs_ema.spv').encode())
  if not self.ctx:raise RuntimeError(f.fs_vk_error().decode())
 def close(self):
  if self.ctx:self.lib.fs_vk_igs_ema_destroy(self.ctx);self.ctx=None
 def __enter__(self):return self
 def __exit__(self,*exc):self.close()
 def run(self,opacity,scale,opres,scres,mode,weight):
  o=np.ascontiguousarray(opacity,np.float32).copy();s=np.ascontiguousarray(scale,np.float32).copy();N=len(o);assert o.shape==(N,) and s.shape==(N,3)
  def pack(v,shape):
   v=np.asarray(v,np.float16);assert v.shape==shape
   p=np.zeros((v.size+1)//2*2,np.float16);p[:v.size]=v.ravel();return p
  r=pack(opres,(N,));q=pack(scres,(N,3));tim=np.zeros(2,np.float64)
  rc=self.lib.fs_vk_igs_ema(self.ctx,o.ctypes.data,s.ctypes.data,r.ctypes.data,q.ctypes.data,N,mode,float(weight),tim.ctypes.data)
  if rc:raise RuntimeError(f'EMA {rc}: {self.lib.fs_vk_error().decode()}')
  return o,s,r[:N],q[:3*N].reshape(N,3),tim
if __name__=='__main__':
 rng=np.random.default_rng(991);rows=[]
 with Ema() as vk:
  for N in [1,31,257,100000]:
   o=rng.normal(0,1,N).astype(np.float32);s=rng.normal(0,1,(N,3)).astype(np.float32)
   r=rng.normal(0,.1,N).astype(np.float16);q=rng.normal(0,.1,(N,3)).astype(np.float16);r[::7]=0;q[::7]=0
   w=np.float32(.73)
   ro=(o.astype(np.float64)+r.astype(np.float64)*np.float64(w)).astype(np.float32);rs=(s.astype(np.float64)+q.astype(np.float64)*np.float64(w)).astype(np.float32)
   ro[r==0]=o[r==0];rs[q==0]=s[q==0]
   rr=(r.astype(np.float32)*w).astype(np.float16);rq=(q.astype(np.float32)*w).astype(np.float16)
   for mode in [0,1]:
    vk.run(o,s,r,q,mode,w);tim=[]
    for _ in range(5):
     a,b,c,d,ts=vk.run(o,s,r,q,mode,w);tim.append(ts.tolist())
    gold=(ro,rs,r,q) if mode==0 else (o,s,rr,rq)
    actual=(a,b,c,d);exact=[float(np.mean(x.view(np.uint8)==y.view(np.uint8))) for x,y in zip(actual,gold)]
    result=dict(n=N,mode=['commit','rescale'][mode],byte_exact_fraction=exact,gpu_wall_ms=np.median(tim,axis=0).tolist(),max_abs=[float(np.max(abs(x.astype(np.float64)-y.astype(np.float64)))) for x,y in zip(actual,gold)])
    print(json.dumps(result),flush=True);rows.append(result);assert min(exact)==1,result
 (ROOT/'local'/'igs_ema_synthetic.json').write_text(json.dumps(rows,indent=2))

