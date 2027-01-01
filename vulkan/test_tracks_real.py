"""Validate native Vulkan union-find roots against HIP on real pose pipeline inputs."""
import os,pathlib,time,json,ctypes,sys,argparse,numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
if os.environ.get('FLASHSFM_HIP_RUNTIME'):
 lib=os.environ['FLASHSFM_HIP_RUNTIME'];d=os.add_dll_directory(str(pathlib.Path(lib).parent));_hip=ctypes.WinDLL(lib)
import torch
from flashsfm import pipeline as P,backend as B
from flashsfm.io import Images
from vulkan import hybrid
from vulkan.tracks import Tracks
import importlib.util
spec=importlib.util.spec_from_file_location("paperdata",ROOT/"benchmarks/sfm/data.py");pdata=importlib.util.module_from_spec(spec);spec.loader.exec_module(pdata)
parser=argparse.ArgumentParser();parser.add_argument('--scene',default='bicycle');parser.add_argument('--rep',type=int,default=3);a=parser.parse_args()
o=pdata.load('m360/'+a.scene)
p=next(ROOT/'data'/a.scene/x for x in ['images_undist','images_4','images_2','images'] if (ROOT/'data'/a.scene/x).is_dir())
im=Images(str(p),o.names);im.wait();hybrid.install(sift=False)
orig=B.call;rows=[]
with Tracks() as vk:
 def intercept(name,*args,**kw):
  if name!='fs_tracks':return orig(name,*args,**kw)
  L,n,p,m,inl,nm,use,K,M,P_=args
  torch.cuda.synchronize();t0=time.perf_counter();r=orig(name,*args,**kw);torch.cuda.synchronize();hm=(time.perf_counter()-t0)*1e3
  ref=L.cpu().numpy().astype(np.uint32)
  t0=time.perf_counter();inputs=[x.cpu().numpy() for x in (p,m,inl,nm,use)];d2h=(time.perf_counter()-t0)*1e3
  other,tm=vk.run(n,*inputs,K)
  ts=[];same=float(np.mean(other==ref))
  for _ in range(a.rep):
   x,elapsed=vk.run(n,*inputs,K);assert np.array_equal(x,other);ts.append(elapsed.tolist())
  # Compare compressed components even if a kernel returns a different nonminimal parent.
  def canonical(r):
   z=r.copy();i=np.arange(len(z),dtype=np.uint32)
   for k in range(32):
    v=z[z]
    if np.array_equal(v,z):return v
    z=v
   raise ValueError('union-find failed to converge')
  same_components=float(np.mean(canonical(other)==canonical(ref)))
  row=dict(n=int(n),pair_count=int(P_),features=int(K),matches_per_pair=int(M),root_exact_fraction=same,component_exact_fraction=same_components,hip_wall_ms=hm,vk_gpu_wall_ms_median=np.median(ts,axis=0).tolist(),device_to_host_inputs_ms=d2h)
  print(json.dumps(row),flush=True);rows.append(row)
  assert same_components==1.0,row
  return r
 B.call=intercept
 try:r=P.run(im);torch.cuda.synchronize()
 finally:B.call=orig
print('registered',int(r.reg.sum()),'tracks',int(r.tracks.nt),'calls',len(rows))
assert rows
(ROOT/'local'/f'tracks_real_{a.scene}.json').write_text(json.dumps(dict(scene=a.scene,registered=int(r.reg.sum()),tracks=int(r.tracks.nt),rows=rows),indent=2))

