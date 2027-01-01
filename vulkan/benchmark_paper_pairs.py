"""Use the original upstream SIFT extractor on exactly two benchmark images
per scene; verify Vulkan matches vs half-similarity CPU reference. Partial
stage measurements only; no end-to-end speed claim."""
import pathlib,sys,json,statistics,os
root=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(root));sys.path.insert(0,str(root/'vulkan'))
import numpy as np
from benchmark_match import reference
from batch import BatchMatcher
import torch
from flashsfm.io import Images,list_images
from flashsfm import frontend
SCENES='bicycle flowers garden stump treehill room counter kitchen bonsai tandt/truck tandt/train db/drjohnson db/playroom'.split()
def main():
    out={'scope':'original SIFT descriptors from two photos per original scene; batched matching stage only','torch':torch.__version__,'hip':torch.version.hip,'results':[]}
    mode=os.environ.get("FLASHSFM_VK_DOT","0")
    with BatchMatcher(fast="coop" if mode=="coop" else mode!="0") as m:
        for s in SCENES:
            folder=next(root/'data'/s/x for x in ['images_undist','images_4','images_2','images'] if (root/'data'/s/x).is_dir())
            names=list_images(folder)[:2];im=Images(str(folder),names);kp,de,cn=frontend.extract(im,8192)
            torch.cuda.synchronize()
            for K in (2048,4096):
                d=(de[:,:K]*512).round().clamp(0,255).to(torch.uint8).cpu().numpy();c=cn.clamp(max=K).cpu().numpy();p=np.array([[0,1],[1,0]],np.uint32)
                ref=[reference(d[i,:int(c[i])],d[j]) for i,j in p]
                def check():
                    a,n,v,t=m.go(d,c,p,K)
                    for k,(r,rv) in enumerate(ref):
                        assert int(n[k])==len(r) and int(v[k])==rv and np.array_equal(a[k,:int(n[k])],r),(s,K,k,int(n[k]),len(r),int(v[k]),rv)
                    return t.tolist()
                check();times=[check() for _ in range(5)]
                x={'scene':s,'names':names,'K':K,'counts':c.tolist(),'matches':[len(r) for r,v in ref],'votes':[v for r,v in ref],'med_gpu_ms':statistics.median(x[0] for x in times),'med_wall_ms':statistics.median(x[1] for x in times),'times_ms':times,'parity':True}
                print(json.dumps(x),flush=True);out['results'].append(x)
                path=root/'results'/('vulkan_coop_upstream_descriptors.json' if mode=='coop' else 'vulkan_upstream_descriptors.json');path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
