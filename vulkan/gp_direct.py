"""Direct Schur global positioning native Vulkan component gate. Upstream nd=0 equations."""
import ctypes as C,pathlib,numpy as np,json,sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
class Gp:
 def __init__(self,build=ROOT/'build/vulkan'):
  f=self.lib=C.CDLL(str(build/'Release/flashsfm_vk.dll'));f.fs_vk_gp_create.argtypes=[C.c_char_p];f.fs_vk_gp_create.restype=C.c_void_p;f.fs_vk_gp_destroy.argtypes=[C.c_void_p];f.fs_vk_error.restype=C.c_char_p
  f.fs_vk_gp.argtypes=[C.c_void_p]*7+[C.c_int]*3+[C.c_float]*2+[C.c_void_p]*8+[C.c_int,C.c_void_p];f.fs_vk_gp.restype=C.c_int
  self.ctx=f.fs_vk_gp_create(str(build/'gp_direct.spv').encode())
  if not self.ctx:raise RuntimeError(f.fs_vk_error().decode())
 def close(self):
  if self.ctx:self.lib.fs_vk_gp_destroy(self.ctx);self.ctx=None
 def __enter__(self):return self
 def __exit__(self,*exc):self.close()
 def run(self,ptr,oc,ov,c,x,d,lam,hub,dc=None,vi=None):
  ptr,oc=[np.ascontiguousarray(a,np.int32) for a in (ptr,oc)];ov,c,x,d=[np.ascontiguousarray(a,np.float32) for a in (ov,c,x,d)];N,nt,no=len(c),len(x),len(oc)
  n3=3*N;S=np.zeros((n3,n3),np.float32);rhs=np.zeros(n3,np.float32);diag=rhs.copy();cost=np.zeros(nt,np.float32);Vi=np.zeros((nt,9),np.float32) if vi is None else np.ascontiguousarray(vi,np.float32).copy();dc=np.zeros_like(c) if dc is None else np.ascontiguousarray(dc,np.float32);x2=np.zeros_like(x);d2=np.zeros_like(d);tm=np.zeros(2,np.float64)
  rc=self.lib.fs_vk_gp(self.ctx,*[a.ctypes.data for a in (ptr,oc,ov,c,x,d)],nt,N,no,lam,hub,*[a.ctypes.data for a in (S,rhs,diag,Vi,cost,dc,x2,d2)],int(vi is not None),tm.ctypes.data)
  if rc:raise RuntimeError(f'gp {rc}: {self.lib.fs_vk_error().decode()}')
  return ((S,rhs,diag,Vi,cost) if vi is None else (x2,d2)),tm

def cpu(ptr,oc,ov,c,x,d,lam,hub,dc=None,vi=None):
 c,x,ov,d=[np.asarray(a,np.float64) for a in (c,x,ov,d)];N,nt,no=len(c),len(x),len(oc);S=np.zeros((3*N,3*N));rhs=np.zeros(3*N);diag=rhs.copy();cost=np.zeros(nt);Vout=np.zeros((nt,9));x2=np.zeros_like(x);d2=np.zeros_like(d)
 for t in range(nt):
  a,b=ptr[t:t+2];v=ov[a:b];u=x[t]-c[oc[a:b]];dd=d[a:b];r=v-dd[:,None]*u;r2=(r*r).sum(1);rn=np.sqrt(r2);w=np.minimum(1,hub/np.maximum(rn,1e-20));h=(u*u).sum(1)*(1+lam)+1e-12;A=(w*dd*dd)[:,None,None]*(np.eye(3)[None,:,:]-u[:,:,None]*u[:,None,:]/h[:,None,None]);go=(-dd*w)[:,None]*(r-u*((u*r).sum(1)/h)[:,None]);g=go.sum(0)
  if vi is None:
   V=A.sum(0);V+=np.diag(np.diag(V)*lam+1e-9);I=np.linalg.inv(V);idx=np.triu_indices(3);Vout[t]=np.r_[I[idx],g];cost[t]=np.where(rn<=hub,.5*r2,hub*(rn-.5*hub)).sum()
   for z,kCam in enumerate(oc[a:b]):
    k=3*kCam;S[k:k+3,k:k+3]+=np.tril(A[z]);rhs[k:k+3]+=go[z]-A[z]@I@g;diag[k:k+3]+=A[z].diagonal()
    for j,lCam in enumerate(oc[a:a+z+1]):
     l=3*lCam;M=A[z]@I@A[j];S[k:k+3,l:l+3]-=np.tril(M) if z==j else M
  else:
   q=vi[t];I=np.array([[q[0],q[1],q[2]],[q[1],q[3],q[4]],[q[2],q[4],q[5]]]);g=q[6:]-np.einsum('nij,nj->i',A,dc[oc[a:b]]);dx=-I@g;x2[t]=x[t]+dx;d2[a:b]=np.maximum(1e-5,dd+((u*r).sum(1)-dd*(u*(dx-dc[oc[a:b]])).sum(1))/h)
 return (S,rhs,diag,Vout,cost) if vi is None else (x2,d2)

def fixture(r,N,nt):
 c=r.normal(0,.8,(N,3));x=r.uniform([-1,-1,3],[1,1,6],(nt,3));o=[];p=[0]
 for i in range(nt):o.extend(sorted(r.choice(N,int(r.integers(3,min(N,10)+1)),replace=False)));p.append(len(o))
 ptr=np.array(p,np.int32);oc=np.array(o,np.int32);u=np.repeat(x,np.diff(ptr),axis=0)-c[oc];d=1/np.linalg.norm(u,axis=1);ov=u*d[:,None]+r.normal(0,.003,u.shape);x+=r.normal(0,.05,x.shape);d*=r.uniform(.95,1.05,len(d));return (ptr,oc,ov.astype(np.float32),c.astype(np.float32),x.astype(np.float32),d.astype(np.float32))
def compare(a,b):
 return [dict(max=float(np.max(abs(x-y))),relative_l2=float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-12))) for x,y in zip(a,b)]
if __name__=='__main__':
 rng=np.random.default_rng(345);rows=[];lam=.01;hub=.1
 with Gp() as vk:
  for N,nt in [(8,32),(64,2048)]:
   a=fixture(rng,N,nt);ref=cpu(*a,lam,hub);out,_=vk.run(*a,lam,hub);dc=rng.normal(0,.002,(N,3)).astype(np.float32);upref=cpu(*a,lam,hub,dc,ref[3]);up,_=vk.run(*a,lam,hub,dc,out[3]);ts=[];us=[]
   for _ in range(5):_,t=vk.run(*a,lam,hub);_,u=vk.run(*a,lam,hub,dc,out[3]);ts.append(t.tolist());us.append(u.tolist())
   row=dict(cameras=N,tracks=nt,observations=len(a[1]),build=compare(out,ref),update=compare(up,upref),build_gpu_wall_median=np.median(ts,axis=0).tolist(),update_gpu_wall_median=np.median(us,axis=0).tolist());print(json.dumps(row),flush=True);rows.append(row)
   assert all(x['relative_l2']<.003 for x in row['build']+row['update']),row
 (ROOT/'local'/'gp_direct_synthetic.json').write_text(json.dumps(rows,indent=2))
