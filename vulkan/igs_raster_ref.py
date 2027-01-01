"""Vulkan projected Gaussian reference raster and reverse alpha-compositing adjoint.
The caller supplies exact depth-sorted 16x16 tile lists. Float32 baseline only.
"""
import ctypes as C,pathlib,numpy as np,json,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'vulkan'))
from igs_loss import Loss,objective,reference as loss_reference
class Raster:
 def __init__(self,build=ROOT/'build/vulkan'):
  f=self.lib=C.CDLL(str(build/'Release/flashsfm_vk.dll'))
  f.fs_vk_igs_raster_create.argtypes=[C.c_char_p];f.fs_vk_igs_raster_create.restype=C.c_void_p
  f.fs_vk_igs_raster_destroy.argtypes=[C.c_void_p];f.fs_vk_error.restype=C.c_char_p
  f.fs_vk_igs_raster.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_int,C.c_void_p];f.fs_vk_igs_raster.restype=C.c_int
  self.ctx=f.fs_vk_igs_raster_create(str(build/'igs_raster_ref.spv').encode())
  if not self.ctx:raise RuntimeError(f.fs_vk_error().decode())
 def close(self):
  if self.ctx:self.lib.fs_vk_igs_raster_destroy(self.ctx);self.ctx=None
 def __enter__(self):return self
 def __exit__(self,*exc):self.close()
 def run(self,p,off,ids,h,w,bg,ig=None):
  p=np.ascontiguousarray(p,np.float32);off=np.ascontiguousarray(off,np.uint32);ids=np.ascontiguousarray(ids,np.uint32);bg=np.ascontiguousarray(bg,np.float32);assert p.ndim==2 and p.shape[1]==10
  rgb=np.zeros((h,w,3),np.float32);grad=np.zeros_like(p);tm=np.zeros(2,np.float64);g=None if ig is None else np.ascontiguousarray(ig,np.float32)
  rc=self.lib.fs_vk_igs_raster(self.ctx,p.ctypes.data,len(p),off.ctypes.data,ids.ctypes.data,len(ids),w,h,bg.ctypes.data,None if g is None else g.ctypes.data,rgb.ctypes.data,grad.ctypes.data,int(g is not None),tm.ctypes.data)
  if rc:raise RuntimeError(f'raster {rc}: {self.lib.fs_vk_error().decode()}')
  return (rgb if g is None else grad),tm

def tile_lists(p,h,w):
 # Conservative ellipse bounds; depth tie by original index.
 nx,ny=(w+15)//16,(h+15)//16;bins=[[] for _ in range(nx*ny)]
 for i in np.lexsort((np.arange(len(p)),p[:,9])):
  x,y,A,B,D,a=p[i,:6];cov=np.linalg.inv([[A,B],[B,D]]);r=np.sqrt(max(0,2*np.log(a*256))*np.diag(cov))+1
  x0,y0=np.floor(([x,y]-r)/16).astype(int);x1,y1=np.floor(([x,y]+r)/16).astype(int)
  for ty in range(max(0,y0),min(ny-1,y1)+1):
   for tx in range(max(0,x0),min(nx-1,x1)+1):bins[ty*nx+tx].append(i)
 return np.r_[0,np.cumsum([len(z) for z in bins])].astype(np.uint32),np.array([i for z in bins for i in z],np.uint32)

def cpu(p,off,ids,h,w,bg,ig=None):
 p=np.asarray(p,np.float64);rgb=np.empty((h,w,3),np.float64);grad=np.zeros_like(p);nx=(w+15)//16
 for y0 in range(0,h,16):
  for x0 in range(0,w,16):
   y,x=np.mgrid[y0:min(y0+16,h),x0:min(x0+16,w)];x=x+.5;y=y+.5
   col=np.zeros(x.shape+(3,));T=np.ones(x.shape);records=[];tile=y0//16*nx+x0//16
   for i in ids[off[tile]:off[tile+1]]:
    mx,my,A,B,D,op,*rest=p[i];c=np.array(rest[:3]);dx=x-mx;dy=y-my;e=np.exp(-.5*(A*dx*dx+2*B*dx*dy+D*dy*dy));raw=op*e;a=np.where((raw>=1/256)&(T>=1/8192),np.minimum(raw,255/256),0.);before=T.copy();col+=before[...,None]*a[...,None]*c;T*=1-a;records.append((i,before,a,e,raw,c,dx,dy))
   rgb[y0:y0+x.shape[0],x0:x0+x.shape[1]]=col+T[...,None]*bg
   if ig is not None:
    g=ig[y0:y0+x.shape[0],x0:x0+x.shape[1]];suffix=np.broadcast_to(bg,col.shape).copy()
    for i,before,a,e,raw,c,dx,dy in reversed(records):
     A,B,D=p[i,2:5];da=np.sum(g*(before[...,None]*(c-suffix)),axis=-1);m=(a>0)&(raw<255/256);s=da*raw*m
     grad[i,:6]+=np.array([np.sum(s*(A*dx+B*dy)),np.sum(s*(B*dx+D*dy)),np.sum(-.5*s*dx*dx),np.sum(-s*dx*dy),np.sum(-.5*s*dy*dy),np.sum(da*e*m)])
     grad[i,6:9]+=np.sum(g*(before*a)[...,None],axis=(0,1));suffix=a[...,None]*c+(1-a)[...,None]*suffix
 return rgb if ig is None else grad

def scene(rng,h,w,n):
 p=np.zeros((n,10),np.float32);p[:,:2]=rng.uniform([0,0],[w,h],(n,2));sx=rng.uniform(1.2,6,n);sy=rng.uniform(1.2,6,n);p[:,2]=1/sx**2;p[:,4]=1/sy**2;p[:,3]=rng.uniform(-.25,.25,n)*np.sqrt(p[:,2]*p[:,4]);p[:,5]=rng.uniform(.1,.8,n);p[:,6:9]=rng.uniform(.1,.9,(n,3));p[:,9]=rng.uniform(.5,10,n);return p

if __name__=='__main__':
 rng=np.random.default_rng(916);bg=np.array([.05,.1,.2],np.float32);rows=[]
 with Raster() as vk,Loss() as loss:
  for h,w,n in [(29,31,16),(80,96,128),(180,320,1000)]:
   p=scene(rng,h,w,n);off,ids=tile_lists(p,h,w);ref=cpu(p,off,ids,h,w,bg);out,t=vk.run(p,off,ids,h,w,bg);delta=out-ref
   # SSIM+L1/L2 chain: pack render, compute loss gradient, backpropagate it.
   x=out.transpose(2,0,1)[None].astype(np.float16);target=rng.integers(0,256,x.shape,np.uint8);ig,_=loss.solve(x,target,scale=128.);ig=np.ascontiguousarray(ig[0].transpose(1,2,0),np.float32);refg=cpu(p,off,ids,h,w,bg,ig);g,bt=vk.run(p,off,ids,h,w,bg,ig);err=g-refg
   fts=[];bts=[]
   for _ in range(5):_,t=vk.run(p,off,ids,h,w,bg);_,bt=vk.run(p,off,ids,h,w,bg,ig);fts.append(t.tolist());bts.append(bt.tolist())
   metric=dict(shape=[h,w,n],pairs=len(ids),render_max_error=float(abs(delta).max()),render_rmse=float(np.sqrt(np.mean(delta**2))),grad_max_error=float(abs(err).max()),grad_rmse=float(np.sqrt(np.mean(err**2))),grad_rel_l2=float(np.linalg.norm(err)/max(np.linalg.norm(refg),1e-20)),forward_ms=np.median(fts,axis=0).tolist(),backward_ms=np.median(bts,axis=0).tolist())
   print(json.dumps(metric),flush=True);rows.append(metric);assert metric['render_max_error']<2e-5 and metric['grad_rel_l2']<1e-3,metric
 (ROOT/'local'/'igs_raster_ref_synthetic.json').write_text(json.dumps(rows,indent=2))
