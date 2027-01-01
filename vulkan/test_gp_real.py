"""Compare native Vulkan direct GP kernels on actual paper-scene pipeline inputs.
Original hybrid pose pipeline is not modified; one matching direct HIP call is timed separately.
"""
import os,pathlib,time,json,ctypes,sys,argparse,numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
if os.environ.get('FLASHSFM_HIP_RUNTIME'):
 lib=os.environ['FLASHSFM_HIP_RUNTIME'];dll_dir=os.add_dll_directory(str(pathlib.Path(lib).parent));_hip=ctypes.WinDLL(lib)
import torch
from flashsfm import pipeline as P, backend as B
from flashsfm.io import Images
from vulkan import hybrid
from vulkan.gp_direct import Gp,compare
import importlib.util
spec=importlib.util.spec_from_file_location('paperdata',ROOT/'benchmarks/sfm/data.py');pdata=importlib.util.module_from_spec(spec);spec.loader.exec_module(pdata)
parser=argparse.ArgumentParser();parser.add_argument('--scene',default='bicycle');a=parser.parse_args();o=pdata.load('m360/'+a.scene)
p=next(ROOT/'data'/a.scene/x for x in ['images_undist','images_4','images_2','images'] if (ROOT/'data'/a.scene/x).is_dir());im=Images(str(p),o.names);im.wait();hybrid.install(sift=False);orig=B.call;rows={}
with Gp() as vk:
 def intercept(name,*args,**kw):
  result=orig(name,*args,**kw)
  if name=='fs_gp_build' and 'build' not in rows:
   ptr,oc,ov,c,x,d,nt,n3,lam,hub,S,rhs,diag,Vi,cost,Z,nd=args
   torch.cuda.synchronize();t=time.perf_counter();host=[z.cpu().numpy() for z in (ptr,oc,ov,c,x,d)];stage=(time.perf_counter()-t)*1000
   hs,hr,hd,hv,hcost=[torch.empty_like(z) for z in (S,rhs,diag,Vi,cost)];empty=torch.empty((n3,0),device=c.device)
   def hip():
    torch.cuda.synchronize();t=time.perf_counter();orig(name,ptr,oc,ov,c,x,d,nt,n3,lam,hub,hs,hr,hd,hv,hcost,empty,0);torch.cuda.synchronize();return (time.perf_counter()-t)*1000
   hip();ht=[hip() for _ in range(5)];ref=[z.cpu().numpy() for z in (hs,hr,hd,hv)];v,_=vk.run(*host,lam,hub);times=[]
   for _ in range(5):v,tm=vk.run(*host,lam,hub);times.append(tm.tolist())
   row=dict(tracks=nt,observations=len(host[1]),cameras=n3//3,upstream_nd=nd,compare=compare(v[:4],ref),cost_vk=float(v[4].sum(dtype=np.float64)),cost_hip=hcost.item(),hip_wall_median=float(np.median(ht)),vk_gpu_wall_median=np.median(times,axis=0).tolist(),staging_ms=stage)
   rows['build']=row;print(json.dumps(row),flush=True)
  if name=='fs_gp_update' and 'update' not in rows:
   ptr,oc,ov,c,dc,x,d,nt,lam,hub,Vi,X2,d2=args
   torch.cuda.synchronize();t=time.perf_counter();host=[z.cpu().numpy() for z in (ptr,oc,ov,c,x,d,dc,Vi)];stage=(time.perf_counter()-t)*1000;ref=[z.cpu().numpy() for z in (X2,d2)]
   def hip():
    torch.cuda.synchronize();t=time.perf_counter();orig(name,*args,**kw);torch.cuda.synchronize();return (time.perf_counter()-t)*1000
   ht=[hip() for _ in range(5)];times=[]
   for _ in range(5):v,tm=vk.run(*host[:6],lam,hub,*host[6:]);times.append(tm.tolist())
   row=dict(compare=compare(v,ref),hip_wall_median=float(np.median(ht)),vk_gpu_wall_median=np.median(times,axis=0).tolist(),staging_ms=stage);rows['update']=row;print(json.dumps(row),flush=True)
  return result
 B.call=intercept
 try:r=P.run(im,gp_iters=1);torch.cuda.synchronize()
 finally:B.call=orig
assert set(rows)=={'build','update'}
assert all(z['relative_l2']<.002 for q in rows.values() for z in q['compare']),rows
(ROOT/'local'/f'gp_direct_real_{a.scene}.json').write_text(json.dumps(dict(scene=a.scene,registered=int(r.reg.sum()),rows=rows),indent=2))
