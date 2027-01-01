"""Research-only FlashSfM-pose static 3DGS demo.

Not InstantGS and not a reproduction of the paper's training speed.
FlashSfM HIP SIFT/geometry + Vulkan matcher, HIP dense seeding, then an
independent static Gaussian optimizer using SceneHarbour native HIP raster.
The original datasets and generated models stay local.
"""
import argparse
import ctypes
import json
import math
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
D = "cuda"
SH0 = 0.28209479177387814

def sync():
    torch.cuda.synchronize()

def quat_matrix(q):
    q = torch.nn.functional.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(-1,3,3)

def render(params, R, center, intr, h, w, raster):
    xyz, ls, q, color, opacity = params
    X,Y,Z = ((xyz-center) @ R.T).unbind(-1)
    z = Z.clamp_min(0.02)
    fx, fy, cx, cy = intr
    XZ, YZ = X/z, Y/z
    px, py = (fx*XZ+cx)*2/w-1, 1-(fy*YZ+cy)*2/h
    zero = torch.zeros_like(z)
    jac = torch.stack((
        torch.stack((fx/z, zero, -fx*XZ.clamp(-2.5,2.5)/z), -1)*2/w,
        torch.stack((zero, fy/z, -fy*YZ.clamp(-2.5,2.5)/z), -1)*(-2/h),
    ), 1) @ R
    F = quat_matrix(q)*ls.clamp(-9.0, -0.5).exp()[:,None,:]
    L=jac@F
    C=L@L.transpose(1,2)
    a=C[:,0,0]+1.2/(w*w); b=C[:,0,1]; c=C[:,1,1]+1.2/(h*h)
    det=(a*c-b*b).clamp_min(1e-24)
    alpha=torch.where(Z>0.02, opacity.sigmoid().flatten(), torch.zeros_like(Z))
    radius_sq=(2*torch.log((alpha.detach()*255).clamp_min(1))).clamp(0,40)
    radii=torch.stack(((radius_sq*a.detach()).clamp_min(0).sqrt(),
                       (radius_sq*c.detach()).clamp_min(0).sqrt()),1)
    p=torch.cat((torch.stack((px,py,c/det,-b/det,a/det,z.detach(),alpha),1),
                 color.sigmoid(), radii),1).contiguous()
    return raster.apply(p, torch.zeros(len(p),device=D,dtype=torch.bool), h, w)

def save_ply(path,params):
    with torch.no_grad():
        xyz,ls,q,color,opacity=params
        ar=np.concatenate([xyz.cpu().numpy(),np.zeros((len(xyz),3),np.float32),
                          (color.sigmoid().cpu().numpy()-.5)/SH0,opacity.cpu().numpy(),
                          ls.clamp(-9.0,-0.5).cpu().numpy(),
                          torch.nn.functional.normalize(q,dim=-1).cpu().numpy()],axis=1).astype('<f4')
    assert ar.shape[1]==17 and np.isfinite(ar).all()
    names=['x','y','z','nx','ny','nz','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3']
    header=('ply\nformat binary_little_endian 1.0\nelement vertex %d\n'%len(ar)
            + ''.join('property float '+s+'\n' for s in names)+'end_header\n').encode('ascii')
    tmp=path.with_suffix('.ply.partial')
    with tmp.open('wb') as f:
        f.write(header)
        f.write(ar.tobytes())
    os.replace(tmp,path)

def cameras_json(out,names,R,cen,intr,size,train,test,normalization):
    cam=[];frames=[]
    train=set(train);test=set(test)
    for i in sorted(train|test):
        rot=R[i].T
        assert np.allclose(rot.T@rot,np.eye(3),atol=2e-4) and np.linalg.det(rot)>0
        cv=np.eye(4);cv[:3,:3]=rot;cv[:3,3]=cen[i]
        gl=cv@np.diag([1,-1,-1,1])
        assert np.allclose(cv[:3,3],gl[:3,3])
        fx,fy,cx,cy=intr[i];w,h=size[i]
        row=dict(id=i,img_name=names[i],position=cen[i].tolist(),rotation=rot.tolist(),
                 width=int(w),height=int(h),fx=float(fx),fy=float(fy),cx=float(cx),cy=float(cy),
                 split='train' if i in train else 'test',transform_matrix=cv.tolist())
        cam.append(row)
        frames.append(dict(file_path=names[i],transform_matrix=gl.tolist(),w=int(w),h=int(h),
                           fl_x=float(fx),fl_y=float(fy),cx=float(cx),cy=float(cy),
                           split=row['split']))
    (out/'cameras.json').write_text(json.dumps(cam,indent=2))
    (out/'transforms.json').write_text(json.dumps(dict(camera_model='OPENCV',coordinate_system='OpenGL c2w, right/up/back',
        normalization=normalization,frames=frames),indent=2))
    (out/'camera_conventions.json').write_text(json.dumps(dict(cameras_json='camera-to-world OpenCV columns right/down/forward; position normalized',transforms_json='camera-to-world OpenGL columns right/up/back',normalization=normalization),indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--scene',default='bicycle',choices=['bicycle','room','bonsai'])
    p.add_argument('--setting',default='fastest',choices=['fastest','fine'])
    p.add_argument('--steps',type=int,default=1400)
    p.add_argument('--dense',type=int,default=100000)
    p.add_argument('--max-points',type=int,default=150000)
    p.add_argument('--width',type=int,default=768)
    p.add_argument('--out',type=pathlib.Path,required=True)
    p.add_argument('--raster-repo',type=pathlib.Path,required=True)
    args=p.parse_args()
    if os.environ.get('FLASHSFM_MEMORY_GPU_EXCLUSIVE')!='YES':raise RuntimeError('GPU exclusive permission required')
    if not os.environ.get('FLASHSFM_HIP_RUNTIME'):raise RuntimeError('Explicit HIP runtime DLL required')
    assert 100<=args.steps<=10000 and 1000<=args.dense<=100000 and 10000<=args.max_points<=300000 and 256<=args.width<=1024
    out=args.out.resolve()
    if not out.is_relative_to(ROOT/'local'):raise RuntimeError('Output must stay in local/ (not distributed)')
    out.mkdir(parents=True,exist_ok=False)
    runtime=os.environ['FLASHSFM_HIP_RUNTIME'];_dll=os.add_dll_directory(str(pathlib.Path(runtime).parent));_hip=ctypes.WinDLL(runtime)
    os.environ['GPU_JPEG']='0'
    os.environ['FLASHSFM_VK_DOT']='coop'
    global np,torch
    import numpy as np,torch
    from scipy.spatial import cKDTree
    from PIL import Image
    from flashsfm.io import RGBImages
    from flashsfm import pipeline,dense
    from vulkan import hybrid,memory_adaptive as memory
    sys.path.append(str(args.raster_repo.resolve()))
    from stage13_native_raster import NativeRaster
    torch.manual_seed(12345);rng=np.random.default_rng(12345)
    report=dict(scene=args.scene,setting=args.setting,license_scope='Local non-commercial research; no data or model distribution',
        backend='FlashSfM HIP SIFT/geometry + Vulkan coop matcher, upstream HIP dense seeding; independent SceneHarbour native HIP differentiable raster and PyTorch ROCm optimizer (not InstantGS)',
        torch=torch.__version__,hip=torch.version.hip,gpu=torch.cuda.get_device_name(0),steps=args.steps,width=args.width)
    def log(k,v):
        report[k]=v;(out/'metrics.json').write_text(json.dumps(report,indent=2));print(k,json.dumps(v),flush=True)
    log('status','pose')
    hybrid.install(sift=False);memory.configure(args.setting)
    src=next(ROOT/'data'/args.scene/x for x in ['images_undist','images_4','images_2','images'] if (ROOT/'data'/args.scene/x).is_dir())
    t=time.perf_counter();im=RGBImages(str(src));res=pipeline.run(im,**({} if args.setting=='fastest' else dict(K=8192,KM=4096,KW=8192)),sync=False)
    sync();log('pose_seconds',time.perf_counter()-t)
    registered=np.flatnonzero(np.asarray(res.reg))
    train=[int(i) for i in registered if i%8];test=[int(i) for i in registered if i%8==0]
    assert len(train)>50 and len(test)>5
    log('registered',dict(n=len(res.reg),registered=len(registered),train=len(train),holdout=len(test)))
    # Ensure all RGB data is decoded/uploaded, then seed only from training pixels.
    t=time.perf_counter()
    for i in range(0,len(res.reg),16):im.gray(i,min(i+16,len(res.reg)))
    pts,rgb=dense.points(im,res,train,n=args.dense)
    # The upstream dense helper also returns all sparse points, colors from
    # arbitrary first observations. Replace those colors by a train observation
    # per track and drop any sparse point with no train observation.
    ns=int(len(res.X));tr=res.tracks
    tids=tr.tid().cpu().numpy().astype(np.int64);obs=tr.img.cpu().numpy().astype(np.int64)
    valid=np.isin(obs,train);indices=np.flatnonzero(valid)
    _,chosen=np.unique(tids[indices],return_index=True);chosen=indices[chosen]
    tid=tids[chosen]
    uv=tr.xy[torch.as_tensor(chosen,device=D)].long()
    idx=torch.as_tensor(obs[chosen],device=D,dtype=torch.long)
    sc=im.rgb[idx,:,uv[:,1].clamp(0,im.H-1),uv[:,0].clamp(0,im.W-1)].float().cpu().numpy()/255
    pts=np.concatenate([pts[tid],pts[ns:]],axis=0);rgb=np.concatenate([sc,rgb[ns:]],axis=0)
    R=res.R.cpu().numpy();C=res.c.cpu().numpy()
    intr=np.concatenate([res.fxy[res.ci.long()].cpu().numpy(),res.pp.cpu().numpy()],axis=1)
    if not np.allclose(res.intr.cpu().numpy()[:,1],0,atol=1e-7):raise RuntimeError('Demo requires estimated pinhole intrinsics/no radial distortion')
    mid=np.median(C[train],axis=0);scale=float(np.median(np.linalg.norm(C[train]-mid,axis=1)));assert scale>1e-6
    C=(C-mid)/scale;pts=(pts-mid)/scale
    ok=np.isfinite(pts).all(1)&np.isfinite(rgb).all(1)&(np.linalg.norm(pts,axis=1)<50)
    pts,rgb=pts[ok],rgb[ok]
    if len(pts)>args.max_points:
        ii=rng.choice(len(pts),args.max_points,replace=False);pts,rgb=pts[ii],rgb[ii]
    assert len(pts)>5000
    neigh=cKDTree(pts).query(pts,k=4,workers=4)[0][:,1:]
    sig=np.clip(np.mean(neigh,axis=1)*0.8,.001,.22).astype(np.float32)
    log('initial_gaussians',len(pts));sync();log('dense_seed_seconds',time.perf_counter()-t)
    normalization=dict(original_origin=mid.tolist(),original_units_per_output_unit=scale)
    cameras_json(out,im.names,R,C,intr,res.size,train,test,normalization)
    # Decode/resize from the existing GPU RGB stack, never duplicate source files.
    xyz=torch.tensor(pts,dtype=torch.float32,device=D,requires_grad=True)
    ls=torch.tensor(np.log(sig)[:,None].repeat(3,1),device=D,requires_grad=True)
    q=torch.zeros(len(pts),4,device=D);q[:,0]=1;q.requires_grad_()
    rgb=np.clip(rgb,.005,.995);color=torch.tensor(np.log(rgb/(1-rgb)),dtype=torch.float32,device=D,requires_grad=True)
    opacity=torch.full((len(pts),1),-0.6,device=D,requires_grad=True)
    params=[xyz,ls,q,color,opacity];rates=[.00075,.012,.003,.024,.018]
    opt=torch.optim.Adam([dict(params=[v],lr=lr) for v,lr in zip(params,rates)])
    cam_R=torch.tensor(R,dtype=torch.float32,device=D);cam_C=torch.tensor(C,dtype=torch.float32,device=D)
    def view(i,width):
        ow,oh=map(int,res.size[i]);w=min(ow,width);h=max(1,round(oh*w/ow))
        tg=im.rgb[i:i+1,:,:oh,:ow].float()/255
        tg=torch.nn.functional.interpolate(tg,size=(h,w),mode='area')[0].permute(1,2,0).contiguous()
        v=intr[i]*np.array([w/ow,h/oh,w/ow,h/oh])
        k=torch.tensor(v,dtype=torch.float32,device=D)
        return tg,k,h,w
    base_probe=train[::max(1,len(train)//8)][:8]
    def psnr(target,pred):
        return float(-10*torch.log10((target-pred).square().mean().clamp_min(1e-12)))
    def eval_view(indices,width,write=False):
        scores=[]
        with torch.no_grad():
            for i in indices:
                tg,k,h,w=view(i,width);pr=render(params,cam_R[i],cam_C[i],k,h,w,NativeRaster).clamp(0,1)
                scores.append(dict(image=im.names[i],psnr=psnr(tg,pr)))
                if write and i==indices[0]:
                    for n,v in [('heldout_render',pr),('heldout_target',tg)]:
                        Image.fromarray((v.cpu().numpy()*255+.5).astype(np.uint8)).save(out/(n+'.jpg'),quality=94)
        return dict(psnr_mean=float(np.mean([x['psnr'] for x in scores])),scores=scores,width=width)
    width=args.width
    log('holdout_note','Every 8th registered photo excluded from dense pixel seeding and photometric optimization. All photos used by SfM (pose and geometry), so not independent reconstruction or paper InstantGS comparison.')
    log('initial_holdout',eval_view(test,width))
    ref=xyz.detach().clone();best=-1.;started=time.perf_counter();order=[]
    log('status','training')
    hist=[];last_loss=None
    for step in range(1,args.steps+1):
        if not order:order=rng.permutation(train).tolist()
        i=order.pop()
        ww=min(width,512) if step<=args.steps//3 else width
        tg,k,h,w=view(i,ww)
        opt.zero_grad(set_to_none=True)
        pr=render(params,cam_R[i],cam_C[i],k,h,w,NativeRaster)
        err=(pr-tg).abs().mean()
        loss=err + 0.12*((pr-tg).square().mean()) + .002*(xyz-ref).square().mean()
        loss.backward()
        if not all(torch.isfinite(v.grad).all() for v in params):raise RuntimeError('nonfinite gradients')
        factor=max(.25,1-.75*step/args.steps)
        for group,lr in zip(opt.param_groups,rates):group['lr']=factor*lr
        opt.step()
        with torch.no_grad():
            ls.clamp_(-9.,-.5);opacity.clamp_(-8.,8.);color.clamp_(-8.,8.)
            q.copy_(torch.nn.functional.normalize(q,dim=-1))
        last_loss=float(loss)
        if step%100==0 or step==args.steps:
            probe=eval_view(base_probe,width)
            row=dict(step=step,loss=last_loss,train_probe_psnr=probe['psnr_mean'],seconds=time.perf_counter()-started)
            hist.append(row);log('history',hist)
            # Always preserve best trained state, not the unoptimized seed.
            if probe['psnr_mean']>best:
                best=probe['psnr_mean'];best_step=step;best_params=[v.detach().clone() for v in params]
                save_ply(out/'model.ply',best_params)
    assert best>0
    with torch.no_grad():
        for v,s in zip(params,best_params):v.copy_(s)
    log('best_step',best_step);log('training_seconds',time.perf_counter()-started)
    log('final_holdout',eval_view(test,width,True))
    log('training_probe',eval_view(train[::max(1,len(train)//8)][:8],width))
    log('model_format','standard Gaussian PLY; DC color, log scale, opacity logits and normalized WXYZ quaternion; fixed Gaussian population, optimized anisotropy, rotations, opacity, colors and positions')
    log('status','complete')

if __name__=='__main__':main()
