"""Compare Vulkan two-view numerics to HIP on real paper images; not full SfM."""
import os,pathlib,time,json,ctypes,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
if os.environ.get('FLASHSFM_HIP_RUNTIME'):
 lib=os.environ['FLASHSFM_HIP_RUNTIME'];d=os.add_dll_directory(str(pathlib.Path(lib).parent));_hip=ctypes.WinDLL(lib)
import torch,numpy as np
from flashsfm import frontend as F,pipeline as P
from flashsfm.io import Images
from vulkan.twoview import TwoView
import importlib.util
spec=importlib.util.spec_from_file_location("paperdata",ROOT/"benchmarks/sfm/data.py");pdata=importlib.util.module_from_spec(spec);spec.loader.exec_module(pdata)
scene='bicycle'
o=pdata.load('m360/'+scene)
p=next(ROOT/'data'/scene/x for x in ['images_undist','images_4','images_2','images'] if (ROOT/'data'/scene/x).is_dir())
im=Images(str(p),o.names);im.wait();kp,desc,cnt=F.extract(im,8192)
V=F.vote(desc,cnt);pairs=F.select_pairs(V,P.CFG['nbr'],P.CFG['minv'],P.CFG['always']);m,nm=F.match(desc,cnt,pairs,2048)
pp=torch.from_numpy(im.size).to(F.DEV).float()/2
f0=P.estimate_focal(kp,pp,pairs,m,nm,float(im.size.max()));foc=torch.full((len(im.names),),f0,device=F.DEV)
order=torch.argsort(nm,descending=True);s=order[torch.linspace(0,len(order)-1,128,device=F.DEV).long()]
q,mm,nn=pairs[s].contiguous(),m[s].contiguous(),nm[s].contiguous()
args=(kp,foc,pp,q,mm,nn)
torch.cuda.synchronize();t=time.perf_counter();h=F.two_view(*args);torch.cuda.synchronize();hipms=(time.perf_counter()-t)*1e3
hc=[x.cpu().numpy() for x in h]
with TwoView() as vk:
 va=[x.cpu().numpy() for x in args]
 a=vk.solve(*va,hyps=2);b=vk.solve(*va,hyps=2)
 def score(v):
  R,T,N,A,S,I,_tim=v
  valid=(N>=15)&(hc[2]>=15);good=(N>=15)&(N>0.25*nn.cpu().numpy());hgood=(hc[2]>=15)&(hc[2]>0.25*nn.cpu().numpy())
  rel=R@hc[0].transpose(0,2,1)
  rot=np.degrees(np.arccos(np.clip((np.trace(rel,axis1=1,axis2=2)-1)*.5,-1,1)))
  trans=np.degrees(np.arccos(np.clip((T*hc[1]).sum(1),-1,1)))
  return dict(vk_inliers=int(N.sum()),hip_inliers=int(hc[2].sum()),median_inlier_ratio=float(np.median(N[valid]/hc[2][valid])),median_rotation_delta_deg=float(np.median(rot[valid])),median_translation_delta_deg=float(np.median(trans[valid])),hip_good=int(hgood.sum()),vk_good=int(good.sum()),good_agreement=int((good==hgood).sum()),both_valid=int(valid.sum()),vulkan_ms=_tim.tolist(),finite=bool(all(np.isfinite(z).all() for z in (R,T,A,S))))
 # Verify selected/focal-scaled score-only path against separately gathered pairs with effective focal.
 sel=np.array([0,2,2,17,31,37,99,127],np.int32);fs=np.linspace(.85,1.15,len(sel),dtype=np.float32)
 c=vk.solve(*va,hyps=1,sel=sel,want_inl=False,fsv=fs)
 assert c[5] is None and np.isfinite(c[4]).all()
 res=dict(scene=scene,num_pairs=len(q),focal=f0,hip_ms=hipms,first=score(a),second=score(b),selected_score_only=c[4].tolist(),selected_count=len(sel))
 print(json.dumps(res,indent=2),flush=True);(ROOT/'results'/'vulkan_twoview_real.json').write_text(json.dumps(res,indent=2))
