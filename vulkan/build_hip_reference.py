# Build a HIP compatibility baseline; original CUDA files remain untouched.
import pathlib,re,subprocess
root=pathlib.Path(__file__).resolve().parents[1]
out=root/'local'/'hip104';out.mkdir(parents=True,exist_ok=True)
for p in (root/'csrc').iterdir():
    s=p.read_text()
    s=s.replace('<cuda_runtime.h>','<hip/hip_runtime.h>').replace('<cuda_fp16.h>','<hip/hip_fp16.h>')
    s=re.sub(r'\bcuda(Free|Malloc|MemsetAsync|Error_t|GetErrorString|Success|MemcpyToSymbol)\b',r'hip\1',s)
    s=s.replace('hipMemcpyToSymbol(c_k,','hipMemcpyToSymbol(HIP_SYMBOL(c_k),').replace('hipMemcpyToSymbol(c_r,','hipMemcpyToSymbol(HIP_SYMBOL(c_r),').replace('hipMemcpyToSymbol(c_oct,','hipMemcpyToSymbol(HIP_SYMBOL(c_oct),')
    s=s.replace('__attribute__((visibility("default")))','__declspec(dllexport)')
    s=re.sub(r'__shfl_xor_sync\(~0u, (b[12]), s\)',r'__shfl_xor(\1, s, 32)',s)
    (out/(p.stem+'.hip' if p.suffix=='.cu' else p.name)).write_text(s)
src=[str(p) for p in out.glob('*.hip')]+[str(out/'ra.cpp')]
subprocess.run(['hipcc','--offload-arch=gfx1151','-O3','-std=c++17','-shared','-D_USE_MATH_DEFINES','-DM_PI=3.14159265358979323846','-Wno-ignored-attributes',*src,'-o',str(out/'libflashsfm.dll')],check=True)
