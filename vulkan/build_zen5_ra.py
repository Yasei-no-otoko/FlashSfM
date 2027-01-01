"""Build isolated CPU rotation averaging variants; no GPU library replacement."""
import argparse, pathlib, shutil, subprocess
p=argparse.ArgumentParser()
p.add_argument('--clang', default='clang++')
a=p.parse_args()
root=pathlib.Path(__file__).resolve().parents[1]
out=root/'local'/'zen5_ra'
out.mkdir(parents=True, exist_ok=True)
s=(root/'csrc'/'ra.cpp').read_text().replace('__attribute__((visibility("default")))','__declspec(dllexport)')
src=out/'ra.cpp';src.write_text(s)
common=[a.clang,'-O3','-std=c++17','-D_USE_MATH_DEFINES','-DM_PI=3.14159265358979323846','-Wno-ignored-attributes','-ffp-contract=off','-shared']
for name, flags in [('baseline',[]),('simd',['-mtune=znver5','-DFLASHSFM_ZEN5_RA=1'])]:
    subprocess.run(common+flags+[str(src),'-o',str(out/f'ra_{name}.dll')],check=True)
    if name=='simd':
        subprocess.run([a.clang,'-O3','-std=c++17','-D_USE_MATH_DEFINES','-DM_PI=3.14159265358979323846','-mtune=znver5','-DFLASHSFM_ZEN5_RA=1','-ffp-contract=off','-S',str(src),'-o',str(out/'ra_simd.asm')],check=True)

