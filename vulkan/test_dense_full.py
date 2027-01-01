"""Whole-scene dense point seeding, exact same upstream data to HIP and Vulkan.
No training or redistribution of image, point or pose data."""
import os,pathlib,time,json,ctypes,sys,argparse
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
if os.environ.get('FLASHSFM_HIP_RUNTIME'):
 lib=os.environ['FLASHSFM_HIP_RUNTIME'];d=os.add_dll_directory(str(pathlib.Path(lib).parent));_hip=ctypes.WinDLL(lib)
import torch,numpy as np
from flashsfm import pipeline as P,dense as D
from flashsfm.io import RGBImages
from flashsfm.lib import call
from vulkan.dense import Dense
from vulkan import hybrid
import importlib.util
spec=importlib.util.spec_from_file_location("paperdata",ROOT/"benchmarks/sfm/data.py");pdata=importlib.util.module_from_spec(spec);spec.loader.exec_module(pdata)
parser=argparse.ArgumentParser();parser.add_argument('--scene',default='bicycle');parser.add_argument('--n',type=int,default=100000);parser.add_argument('--rep',type=int,default=3);a=parser.parse_args()
o=pdata.load('m360/'+a.scene)
p=next(ROOT/'data'/a.scene/x for x in ['images_undist','images_4','images_2','images'] if (ROOT/'data'/a.scene/x).is_dir())
im=RGBImages(str(p),o.names);hybrid.install(sift=False)
r=P.run(im);torch.cuda.synchronize()
N=len(r.reg);use=torch.as_tensor(r.reg,device='cuda',dtype=torch.bool);S=max(256,int(3*a.n/int(use.sum())))
nb,dep=D.neighbours(r,use,4);tr=r.tracks;o=torch.argsort(tr.img.long(),stable=True)
obs=torch.cat([tr.xy.float(),1/dep.clamp(min=1e-6)[:,None]],1)[o].contiguous()
ptr=torch.zeros(N+1,dtype=torch.int32,device='cuda');ptr[1:]=torch.bincount(tr.img.long(),minlength=N).cumsum(0)
t=-torch.einsum('nij,nj->ni',r.R,r.c)
cam=torch.cat([r.R.reshape(N,9),t,r.fxy[r.ci.long()]],1).float().contiguous()
size=torch.as_tensor(r.size,device='cuda').int().contiguous()
out=torch.zeros((N*S,5),device='cuda');torch.cuda.synchronize()
def hip():
 torch.cuda.synchronize();t0=time.perf_counter()
 call('fs_dense',im.rgb,N,im.W,im.H,cam,size,nb,4,ptr,obs,S,1.,24,0,out)
 torch.cuda.synchronize();h=out.cpu().numpy().copy();return h,(time.perf_counter()-t0)*1000
tensors=(im.rgb,cam,size,nb,ptr,obs)
t0=time.perf_counter();args=[x.cpu().numpy() for x in tensors];d2h=(time.perf_counter()-t0)*1000
print('N,S, RGB bytes, upload prep ms',N,S,args[0].nbytes,d2h,flush=True)
with Dense() as vk:
 h,_=hip();v,_=vk.solve(*args,S=S);times=[]
 for _ in range(a.rep):
  h,hms=hip();v,vms=vk.solve(*args,S=S);times.append([hms,*vms.tolist()]);print('times',times[-1],flush=True)
g=v[:,4]>.75;hg=h[:,4]>.75;j=g&hg
assert j.any() and np.isfinite(v[g]).all() and np.isfinite(h[hg]).all()
delta=np.linalg.norm(v[j,:3]-h[j,:3],axis=1);scale=np.maximum(np.linalg.norm(h[j,:3],axis=1),1e-6)
result=dict(scene=a.scene,views=N,registered=int(use.sum()),dimensions=[im.W,im.H],samples_per_view=S,candidates=N*S,rgb_bytes=args[0].nbytes,device_to_host_prep_ms=d2h,hip_valid=int(hg.sum()),vk_valid=int(g.sum()),valid_agreement=float(np.mean(g==hg)),joint=int(j.sum()),xyz_rel_median=float(np.median(delta/scale)),xyz_rel_p95=float(np.quantile(delta/scale,.95)),score_abs_p95=float(np.quantile(abs(v[j,4]-h[j,4]),.95)),rgb_exact_fraction=float(np.mean(v[j,3].view(np.uint32)==h[j,3].view(np.uint32))),timing_ms=times,median_ms=np.median(times,axis=0).tolist(),ms_fields=['hip_end_to_end_including_readback','vulkan_gpu','vulkan_host_wall_excluding_hip_download'])
print(json.dumps(result,indent=2));(ROOT/'local'/f'dense_full_{a.scene}.json').write_text(json.dumps(result,indent=2))

