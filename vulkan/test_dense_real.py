"""Controlled real dense-parity test on selected views from an official M360 scene.
No source images, poses or dense points are redistributed; output is scalar metrics."""
import os,pathlib,time,json,ctypes,sys,argparse,statistics
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
if os.environ.get('FLASHSFM_HIP_RUNTIME'):
 lib=os.environ['FLASHSFM_HIP_RUNTIME'];d=os.add_dll_directory(str(pathlib.Path(lib).parent));_hip=ctypes.WinDLL(lib)
import torch,numpy as np
from flashsfm import pipeline as P,dense as D
from flashsfm.io import Images,_read
from flashsfm.lib import call
from vulkan.dense import Dense
from vulkan import hybrid
import importlib.util
spec=importlib.util.spec_from_file_location("paperdata",ROOT/"benchmarks/sfm/data.py");pdata=importlib.util.module_from_spec(spec);spec.loader.exec_module(pdata)
parser=argparse.ArgumentParser();parser.add_argument('--scene',default='bicycle');parser.add_argument('--samples',type=int,default=256);a=parser.parse_args()
o=pdata.load('m360/'+a.scene)
p=next(ROOT/'data'/a.scene/x for x in ['images_undist','images_4','images_2','images'] if (ROOT/'data'/a.scene/x).is_dir())
im=Images(str(p),o.names);im.wait();hybrid.install(sift=False)
r=P.run(im);torch.cuda.synchronize()
use=torch.as_tensor(r.reg,device='cuda',dtype=torch.bool)
nb,dep=D.neighbours(r,use,4);nbc=nb.cpu().numpy()
counts=(nbc>=0).sum(1);assert counts.max()==4
idx=int(np.argmax(counts));sel=np.unique(np.r_[idx,nbc[idx]]).astype(np.int64)
sub=torch.zeros_like(use);sub[torch.from_numpy(sel).to('cuda')]=True
nb,dep=D.neighbours(r,sub,4);nbc=nb.cpu().numpy()[sel]
lookup={j:i for i,j in enumerate(sel)}
nbr=np.array([[lookup.get(int(j),-1) for j in row] for row in nbc],np.int32)
N=len(sel);V=nbr.shape[1];S=a.samples
size=np.asarray(r.size)[sel].astype(np.int32);W,H=map(int,size.max(0))
rgb=np.zeros((N,3,H,W),np.uint8)
for i,j in enumerate(sel):
    w,h=size[i];v=_read(str(p/o.names[j]),False)
    assert v.shape==(h,w,3),(v.shape,(h,w,3))
    rgb[i,:,:h,:w]=v.transpose(2,0,1)
t=-torch.einsum("nij,nj->ni",r.R,r.c)
cam=torch.cat([r.R.reshape(len(r.reg),9),t,r.fxy[r.ci.long()]],1).float().contiguous().cpu().numpy()[sel]
tr=r.tracks;ti=tr.img.cpu().numpy();xy=tr.xy.cpu().numpy();de=dep.cpu().numpy()
rows=[];offset=[0]
for j in sel:
    k=np.where((ti==j)&np.isfinite(de)&(de>1e-6))[0]
    v=np.c_[xy[k],1/de[k]].astype(np.float32)
    rows.append(v);offset.append(offset[-1]+len(v))
obs=np.concatenate(rows);ptr=np.array(offset,np.int32)
args=(rgb,cam,size,nbr,ptr,obs)
arr=[torch.from_numpy(np.ascontiguousarray(x)).to('cuda') for x in args]
out=torch.zeros((N*S,5),device='cuda')
def hip():
    torch.cuda.synchronize();t0=time.perf_counter()
    call('fs_dense',arr[0],N,W,H,arr[1],arr[2],arr[3],V,arr[4],arr[5],S,1.,24,0,out)
    torch.cuda.synchronize();return out.cpu().numpy().copy(),(time.perf_counter()-t0)*1000
with Dense() as vk:
    h,_=hip();v,_=vk.solve(*args,S=S);times=[]
    for _ in range(5):
        h,hms=hip();v,vms=vk.solve(*args,S=S);times.append([hms,*vms.tolist()])
g=v[:,4]>.75;hg=h[:,4]>.75;j=g&hg;assert j.any()
delta=np.linalg.norm(v[j,:3]-h[j,:3],axis=1);scale=np.maximum(np.linalg.norm(h[j,:3],axis=1),1e-6)
result=dict(scene=a.scene,views=N,dimensions=[W,H],samples=S,observations=len(obs),hip_valid=int(hg.sum()),vk_valid=int(g.sum()),valid_agreement=float(np.mean(g==hg)),joint=int(j.sum()),
    xyz_rel_median=float(np.median(delta/scale)),xyz_rel_p95=float(np.quantile(delta/scale,.95)),score_abs_p95=float(np.quantile(abs(v[j,4]-h[j,4]),.95)),
    rgb_exact_fraction=float(np.mean(v[j,3].view(np.uint32)==h[j,3].view(np.uint32))),timing_ms=times,median_ms=np.median(times,axis=0).tolist(),ms_fields=['hip_end_to_end_including_readback','vulkan_gpu','vulkan_host_wall'])
print(json.dumps(result,indent=2));(ROOT/'local'/f'dense_real_{a.scene}.json').write_text(json.dumps(result,indent=2))

