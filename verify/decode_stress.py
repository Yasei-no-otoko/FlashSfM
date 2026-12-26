"""GPU-decoded photos must equal CPU-decoded ones, every time, also while the GPU is busy with SfM.  toolchain/igs/bin/python verify/decode_stress.py [repeats]"""

import sys, os, torch

sys.path.insert(0, ".")
from flashsfm import io, pipeline

nv = io._gpu_decoder()
assert nv, "GPU decoder not available"
n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
bad = tot = 0
for d in ("data/room/images_2", "data/db/playroom/images", "data/garden/images_4", "data/tandt/truck/images"):
    if not os.path.isdir(d):
        continue
    io._nv = False
    im = io.RGBImages(d)
    im.gray(0, len(im.names))
    torch.cuda.synchronize()
    ref = im.rgb.clone()
    io._nv = nv
    w = 0
    for k in range(n):
        im = io.RGBImages(d)
        pipeline.run(im, sync=False) if k % 2 else [f.result() for f in im.fut]
        torch.cuda.synchronize()
        e = torch.stack([(im.rgb[i].float() - ref[i].float()).abs().mean() for i in range(len(ref))])
        bad += int((e > 2).sum())
        tot += len(e)
        w = max(w, float(e.max()))
    print(f"{d}: worst photo differs by {w:.2f} grey levels on average", flush=True)
print(f"{bad} wrong photos out of {tot} decoded")
