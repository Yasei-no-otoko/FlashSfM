"""ETH3D photos (24 Mpx) -> JPEG files with the given longer side.   .venv/bin/python tools/shrink_eth3d.py datasets/eth3d datasets/eth3d_small 3200"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

src, dst, longer = sys.argv[1], sys.argv[2], int(sys.argv[3])


def shrink(job):
    p, q = job
    if os.path.exists(q):
        return
    im = Image.open(p).convert("RGB")
    s = longer / max(im.size)
    im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS).save(q, quality=95, subsampling=0)


for scene in sorted(os.listdir(src)):
    if not os.path.isdir(f"{src}/{scene}/images"):
        continue
    os.makedirs(f"{dst}/{scene}", exist_ok=True)
    jobs = [
        (os.path.join(b, f), f"{dst}/{scene}/{f}")
        for b, _, fs in os.walk(f"{src}/{scene}/images")
        for f in fs
        if f.upper().endswith(".JPG")
    ]
    list(ThreadPoolExecutor(8).map(shrink, jobs))
    print(scene, len(jobs), flush=True)
