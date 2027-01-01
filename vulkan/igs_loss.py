"""InstantGS Vulkan loss-gradient validation against independent finite differences."""
import ctypes as C,pathlib,time,json,numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
class Loss:
 def __init__(self,build=ROOT/'build/vulkan'):
  f=self.lib=C.CDLL(str(build/'Release/flashsfm_vk.dll'))
  f.fs_vk_igs_loss_create.argtypes=[C.c_char_p,C.c_char_p];f.fs_vk_igs_loss_create.restype=C.c_void_p
  f.fs_vk_igs_loss_destroy.argtypes=[C.c_void_p];f.fs_vk_error.restype=C.c_char_p
  f.fs_vk_igs_loss.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p]+[C.c_int]*4+[C.c_float]*6+[C.c_void_p,C.c_void_p];f.fs_vk_igs_loss.restype=C.c_int
  self.ctx=f.fs_vk_igs_loss_create(str(build/'igs_loss_moments.spv').encode(),str(build/'igs_loss_grad.spv').encode())
  if not self.ctx:raise RuntimeError(f.fs_vk_error().decode())
 def close(self):
  if self.ctx:self.lib.fs_vk_igs_loss_destroy(self.ctx);self.ctx=None
 def __enter__(self):return self
 def __exit__(self,*exc):self.close()
 @staticmethod
 def pack(a):
  n,c,h,w=a.shape;v=np.zeros((n,c,(h+1)//2,w,2),np.float16)
  v[...,0]=a[:,:,0::2,:];v[:,:,:h//2,:,1]=a[:,:,1::2,:]
  return v.view(np.uint32).reshape(n,c,(h+1)//2,w)
 def solve(self,x,target,weights=(.2,.65,.15),scale=128.,c1=.0001,c2=.0009):
  x=np.asarray(x,np.float16);target=np.ascontiguousarray(target,np.uint8);assert target.shape==x.shape
  n,c,h,w=x.shape;p=self.pack(x);out=np.empty_like(p);tm=np.zeros(2,np.float64)
  rc=self.lib.fs_vk_igs_loss(self.ctx,p.ctypes.data,target.ctypes.data,n,c,h,w,c1,c2,*weights,scale,out.ctypes.data,tm.ctypes.data)
  if rc:raise RuntimeError(f'loss {rc}: {self.lib.fs_vk_error().decode()}')
  v=out.view(np.float16).reshape(n,c,(h+1)//2,w,2);g=np.empty_like(x)
  g[:,:,0::2,:]=v[...,0];g[:,:,1::2,:]=v[:,:,:h//2,:,1]
  if h%2:assert not v[:,:,-1,:,1].any()
  return g,tm
# Independent direct per-center mathematical expression with zero padding.
def smooth(x):
 n,c,h,w=x.shape;p=np.pad(x,((0,0),(0,0),(1,1),(1,1)))
 k=[.307801329123,.384397341753,.307801329123]
 return sum(k[j]*k[i]*p[:,:,j:j+h,i:i+w] for j in range(3) for i in range(3))
def objective(x,y,weights=(.2,.65,.15),c1=.0001,c2=.0009):
 a,b,c=weights;mx,my=smooth(x),smooth(y)
 v1,v2,cv=smooth(x*x)-mx*mx,smooth(y*y)-my*my,smooth(x*y)-mx*my
 s=(2*mx*my+c1)*(2*cv+c2)/((mx*mx+my*my+c1)*(v1+v2+c2))
 return float(np.mean(a*np.abs(x-y)+b*(1-s)+c*(x-y)**2))
def reference(x,y,weights,scale,c1=.0001,c2=.0009):
 a,b,c=weights;mx,my=smooth(x),smooth(y)
 v1,v2,cv=smooth(x*x)-mx*mx,smooth(y*y)-my*my,smooth(x*y)-mx*my
 A=mx*mx+my*my+c1;B=v1+v2+c2;Cc=2*mx*my+c1;Dd=2*cv+c2
 s=Cc*Dd/(A*B)
 # Chain rule through five moments, independent expression.
 dmx=(2*my*Dd-2*Cc*my)/(A*B)-s*(2*mx/A-2*mx/B)
 dmxx=-s/B;dmxy=2*Cc/(A*B)
 dg=smooth(dmx)+2*x*smooth(dmxx)+y*smooth(dmxy)
 return (a*np.sign(x-y)-b*dg+2*c*(x-y))*(scale/x.size)
if __name__=='__main__':
 rng=np.random.default_rng(889);rows=[];weights=(.2,.65,.15)
 with Loss() as l:
  for shape in [(2,3,17,19),(2,3,18,21),(4,3,180,320)]:
   x=rng.uniform(.02,.98,shape).astype(np.float16);tgt=rng.integers(0,256,shape,dtype=np.uint8)
   xx=x.astype(np.float64);yy=tgt.astype(np.float64)/255.;scale=128
   ref=reference(xx,yy,weights,scale)
   out,tm=l.solve(x,tgt,weights,scale);diff=abs(out.astype(np.float64)-ref)
   fd=[]
   if np.prod(shape)<10000:
    # Exclude L1 cusp when choosing finite-difference points.
    cand=np.flatnonzero(abs(xx.ravel()-yy.ravel())>.002);idx=rng.choice(cand,16,replace=False)
    for k in idx:
      v=xx.copy();v.flat[k]+=1e-5;a=objective(v,yy,weights);v.flat[k]-=2e-5;b=objective(v,yy,weights)
      fd.append(abs(ref.flat[k]-(a-b)/(2e-5)*scale))
   times=[]
   for i in range(5):
    _,tm=l.solve(x,tgt,weights,scale);times.append(tm.tolist())
   metric=dict(shape=shape,loss=objective(xx,yy,weights),max_error=float(diff.max()),rmse=float(np.sqrt(np.mean(diff**2))),max_reference_gradient=float(abs(ref).max()),fp16_reference_exact=float(np.mean(out==ref.astype(np.float16))),finite_difference_max_error=max(fd,default=None),vk_gpu_wall_ms_median=np.median(times,axis=0).tolist())
   print(json.dumps(metric),flush=True);rows.append(metric)
   assert metric['max_error']<=max(2e-6,abs(ref).max()*.0015),metric
   if fd:assert max(fd)<1e-5,metric
 (ROOT/'local'/'igs_loss_synthetic.json').write_text(json.dumps(rows,indent=2))

