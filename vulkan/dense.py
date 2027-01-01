"""Dense input and native Vulkan depth-seed solve; Python manages buffers only."""
import ctypes as C,pathlib,numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
class Dense:
    def __init__(self,build=ROOT/'build'/'vulkan'):
        f=self.lib=C.CDLL(str(build/'Release'/'flashsfm_vk.dll'))
        f.fs_vk_dense_create.argtypes=[C.c_char_p];f.fs_vk_dense_create.restype=C.c_void_p
        f.fs_vk_dense_destroy.argtypes=[C.c_void_p];f.fs_vk_error.restype=C.c_char_p
        f.fs_vk_dense.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_int,C.c_void_p,C.c_void_p,C.c_int,C.c_float,C.c_int,C.c_uint32,C.c_void_p,C.c_void_p]
        f.fs_vk_dense.restype=C.c_int
        self.ctx=f.fs_vk_dense_create(str(build/'dense.spv').encode())
        if not self.ctx:raise RuntimeError(f.fs_vk_error().decode())
    def close(self):
        if self.ctx:self.lib.fs_vk_dense_destroy(self.ctx);self.ctx=None
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def solve(self,rgb,cam,size,nbr,optr,obs,S=256,step=1.,hyp=24,seed=0):
        rgb=np.ascontiguousarray(rgb,np.uint8);cam=np.ascontiguousarray(cam,np.float32)
        size,nbr,optr=[np.ascontiguousarray(x,np.int32) for x in (size,nbr,optr)]
        obs=np.ascontiguousarray(obs,np.float32);N,C3,H,W=rgb.shape
        if C3!=3 or cam.shape!=(N,14) or size.shape!=(N,2) or nbr.ndim!=2 or nbr.shape[0]!=N or optr.shape!=(N+1,) or obs.shape!=(int(optr[-1]),3):raise ValueError("Dense input shape mismatch")
        if np.any(optr<0) or np.any(np.diff(optr)<0) or optr[0]!=0 or not np.isfinite(cam).all() or not np.isfinite(obs).all() or np.any(obs[:,2]<=0):raise ValueError("Dense input invalid")
        V=nbr.shape[1];out=np.zeros((N*S,5),np.float32);tim=np.zeros(2,np.float64)
        ptr=lambda x:x.ctypes.data
        rc=self.lib.fs_vk_dense(self.ctx,ptr(rgb),N,W,H,ptr(cam),ptr(size),ptr(nbr),V,ptr(optr),ptr(obs),S,step,hyp,seed,ptr(out),ptr(tim))
        if rc:raise RuntimeError(f'Vulkan dense error {rc}: {self.lib.fs_vk_error().decode()}')
        return out,tim
def fixture():
    """Three parallel pinhole cameras viewing a textured plane at Z=5."""
    N,W,H=3,128,96;f=100.;d=5.
    rng=np.random.default_rng(804)
    base=rng.integers(0,256,(3,H,W),dtype=np.uint8)
    t=np.array([-.2,0.,.2])
    # A world point X projects at x_i = f * (X + t_i) / Z. Each image
    # therefore shifts the central-view texture by f*t_i/Z pixels.
    rgb=np.stack([np.roll(base,int(round(f*tx/d)),axis=2) for tx in t])
    cam=np.zeros((N,14),np.float32);cam[:,:9]=np.eye(3).reshape(1,9);cam[:,9]=t;cam[:,12:14]=f
    size=np.tile([W,H],(N,1)).astype(np.int32)
    nbr=np.array([[1,2],[0,2],[0,1]],np.int32)
    obs=np.array([[x,y,1/d] for y in (12,40,68,84) for x in (12,46,80,116)],np.float32)
    optr=np.arange(N+1,dtype=np.int32)*len(obs)
    return rgb,cam,size,nbr,optr,np.tile(obs,(N,1))
if __name__=='__main__':
    import os,sys,json,time
    args=fixture();S=256
    # GPU reference requires explicit HIP runtime and isolated library.
    if os.environ.get('FLASHSFM_HIP_RUNTIME'):
        path=pathlib.Path(os.environ['FLASHSFM_HIP_RUNTIME'])
        _dir=os.add_dll_directory(str(path.parent));_dll=C.WinDLL(str(path))
    sys.path.insert(0,str(ROOT));import torch
    from flashsfm.lib import call
    arrays=[torch.from_numpy(a).to('cuda') for a in args]
    N,_,H,W=args[0].shape;V=args[3].shape[1]
    href=torch.zeros((N*S,5),device='cuda')
    torch.cuda.synchronize();t0=time.perf_counter();call('fs_dense',arrays[0],N,W,H,arrays[1],arrays[2],arrays[3],V,arrays[4],arrays[5],S,1.,24,0,href)
    torch.cuda.synchronize();hip_ms=(time.perf_counter()-t0)*1000;ref=href.cpu().numpy()
    with Dense() as v:
        out,tim=v.solve(*args,S=S)
    good=out[:,4]>.75;hgood=ref[:,4]>.75;joint=good&hgood
    assert np.count_nonzero(good)>.7*N*S and np.count_nonzero(hgood)>.7*N*S
    assert np.isfinite(out[good]).all() and np.isfinite(ref[hgood]).all()
    # Packed RGB is interpreted as integer bits, not float numeric tolerance.
    metrics={'n':int(N*S),'valid_vk':int(good.sum()),'valid_hip':int(hgood.sum()),'valid_agreement':float(np.mean(good==hgood)),
             'depth_mae_vk':float(np.mean(abs(out[good,2]-5))),'depth_mae_hip':float(np.mean(abs(ref[hgood,2]-5))),
             'joint_xyz_max':float(np.max(abs(out[joint,:3]-ref[joint,:3]))),'joint_score_max':float(np.max(abs(out[joint,4]-ref[joint,4]))),
             'joint_rgb_exact_fraction':float(np.mean(out[joint,3].view(np.uint32)==ref[joint,3].view(np.uint32))),
             'vk_gpu_ms':float(tim[0]),'vk_wall_ms':float(tim[1]),'hip_wall_ms':hip_ms}
    print(json.dumps(metrics,indent=2))
    assert metrics['valid_agreement']>.95 and metrics['depth_mae_vk']<.12 and metrics['depth_mae_hip']<.12
    (ROOT/'local'/'dense_synthetic.json').write_text(json.dumps(metrics,indent=2))

