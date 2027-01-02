"""Timed camera-pose pipeline only. HIP baseline and Vulkan SIFT+match/HIP
geometry bridge, same upstream data/settings; not a fully Vulkan pipeline."""
import pathlib,os,sys,time,json,statistics,argparse,ctypes
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
if os.environ.get('FLASHSFM_HIP_RUNTIME'):
    lib=os.environ['FLASHSFM_HIP_RUNTIME'];_dll_dir=os.add_dll_directory(str(pathlib.Path(lib).parent));_hip=ctypes.WinDLL(lib)
import numpy as np
import torch
from flashsfm.io import Images
from flashsfm import pipeline
from flashsfm import frontend
ORIGINAL=(frontend.extract,frontend.vote,frontend.match,frontend.two_view)
from vulkan import hybrid,twoview_bridge,memory_adaptive as memory
import importlib.util
spec=importlib.util.spec_from_file_location("flashsfm_paper_data",ROOT/"benchmarks"/"sfm"/"data.py");pdata=importlib.util.module_from_spec(spec);spec.loader.exec_module(pdata)
def run(scene,setting,mode,rep,sync_stages=False,diagnostics=False):
    for f,v in zip(('extract','vote','match','two_view'),ORIGINAL):setattr(frontend,f,v)
    if mode in ('hybrid','hybrid_twoview'):hybrid.install()
    if mode in ('match_vk','match_vk_twoview'):hybrid.install(sift=False)
    if mode in ('twoview','hybrid_twoview','match_vk_twoview'):twoview_bridge.install()
    if memory.enabled():
        extract=frontend.extract
        kind="vk" if mode in ("hybrid","hybrid_twoview") else "hip"
        def adaptive_extract(images,K=4096,B=16,peak=.02/3,edge=10.,ori=2):
            size=memory.plan_sift(images,K,B,kind,torch if kind=="hip" else None)
            return extract(images,K,size,peak,edge,ori)
        frontend.extract=adaptive_extract
    d=next(pathlib.Path(os.environ.get('FLASHSFM_DATA_ROOT',ROOT/'data'))/scene/x for x in ['images_undist','images_4','images_2','images'] if (pathlib.Path(os.environ.get('FLASHSFM_DATA_ROOT',ROOT/'data'))/scene/x).is_dir())
    kw={} if setting=='fastest' else dict(K=8192,KM=4096,KW=8192)
    data=[]
    o=pdata.load(("nvs4/" if "/" in scene else "m360/")+scene)
    for i in range(rep+1):
        memory.configure(setting);hybrid.STATS.clear();twoview_bridge.STATS.clear();torch.cuda.synchronize()
        if diagnostics:
            torch.cuda.reset_peak_memory_stats()
            initial_memory=dict(os=memory.asdict(memory.os_memory()),vk=memory.asdict(memory.vk_memory()),
                                hip_free_total=list(torch.cuda.mem_get_info()))
        start=time.perf_counter()
        im=Images(str(d),o.names)
        overlap=memory.enabled() and os.environ.get("FLASHSFM_MEMORY_OVERLAP_DECODE","0")=="1"
        if not overlap:im.wait()
        decoded=time.perf_counter();r=pipeline.run(im,**kw,sync=sync_stages);im.wait();torch.cuda.synchronize();end=time.perf_counter(); memory.CACHE.clear(); R=r.R.cpu().numpy();c=r.c.cpu().numpy().astype(float);tt=-np.einsum("nij,nj->ni",R,c);score=pdata.score(o,{n:(R[j],tt[j]) for j,n in enumerate(o.names) if r.reg[j]})
        item=dict(scene=scene,setting=setting,mode=mode,iteration=i,elapsed=end-start,decode=decoded-start,sfm=end-decoded,score=score,
                  registered=int(r.reg.sum()),n=len(r.reg),points=int(r.X.shape[0]),stages=r.T,backend_stats=hybrid.STATS.copy()+[('twoview',*x) for x in twoview_bridge.STATS])
        if diagnostics:
            item["memory_diagnostics"]={"before":initial_memory,
                "after":{"os":memory.asdict(memory.os_memory()),"vk":memory.asdict(memory.vk_memory()),
                         "hip_free_total":list(torch.cuda.mem_get_info())},
                "pytorch_peak_allocated":torch.cuda.max_memory_allocated(),
                "pytorch_peak_reserved":torch.cuda.max_memory_reserved(),
                "note":"PyTorch peaks exclude raw HIP, Vulkan, driver and other processes; heap only sampled."}
        if memory.enabled():
            item["memory_policy"]=memory.LOG.copy()
            item["decode_boundary"]="headers_before_pipeline; remaining decode included in sfm" if overlap else "all_decoded_before_pipeline"
        print(json.dumps({k:v for k,v in item.items() if k!="backend_stats"}),flush=True)
        if i:data.append(item)
        if i==0 and rep==0:data.append(item)
    return data
def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',default='bicycle');p.add_argument('--setting',default='fastest',choices=['fastest','fine']);p.add_argument('--mode',default='hip',choices=['hip','hybrid','twoview','hybrid_twoview','match_vk','match_vk_twoview']);p.add_argument('--rep',type=int,default=5);p.add_argument('--tag',default='');p.add_argument('--sync-stages',action='store_true');p.add_argument('--memory-diagnostics',action='store_true');args=p.parse_args()
    dll=ctypes.windll.kernel32.GetModuleHandleW;dll.restype=ctypes.c_void_p
    h=dll('amdhip64_7.dll');buf=ctypes.create_unicode_buffer(2048)
    ctypes.windll.kernel32.GetModuleFileNameW(ctypes.c_void_p(h),buf,2048)
    print('torch',torch.__version__,'hip',torch.version.hip,'dll',buf.value,flush=True)
    d=run(args.scene,args.setting,args.mode,args.rep,args.sync_stages,args.memory_diagnostics);out=ROOT/'results'/f'pose_{args.scene.replace("/","_")}_{args.setting}_{args.mode}{('_'+args.tag) if args.tag else ''}_rep{args.rep}.json'
    out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(d,indent=2));print('median',statistics.median(x['elapsed'] for x in d),flush=True)
if __name__=='__main__':main()
