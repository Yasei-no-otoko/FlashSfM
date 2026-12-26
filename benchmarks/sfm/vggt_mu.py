"""VGGT-mu on any scene of data.py: its cameras from one forward pass (vggtmu_raw) and its own refinement with LoMa matches and bundle adjustment (vggtmu_ref).
  toolchain/vggtmu/bin/python benchmarks/sfm/vggt_mu.py raw,ref m360 [...] [--rep 3]
Undistorted sets have the principal point in the image centre; as every method is told so, it is kept there. Model loading and one warm-up run are not counted. Times (s) start at the photo files."""

import argparse, time, numpy as np, torch
from data import *
import vggtmu.reconstruction as V
from vggtmu import VGGTMu, load_images
from loma import LoMa, LoMaB

_refine = V.refine


def centred(cams, m, mode, log=print):
    g = cams.group
    z = torch.as_tensor(SIZES, device=cams.calib.device, dtype=cams.calib.dtype)
    cams.calib[g, 1:] = z / 2
    return _refine(cams, m, "focal", log=log)


def once(m, o):
    global SIZES
    p = [f"{o.img}/{n}" for n in o.names]
    quiet = lambda *_: None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if m == "raw":
        x = load_images(p)
        t1 = time.perf_counter()
        q = model.predict(x.cuda())
        E = q["extrinsics"][0].double().cpu().numpy()
        K = q["intrinsics"][0].double().cpu().numpy()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        sz = [Image.open(a).size for a in p]
        f = np.array([K[i, 0, 0] * max(w, h) / max(x.shape[-2:]) for i, (w, h) in enumerate(sz)])
        return E, dict(decode=t1 - t0, solver=t2 - t1, total=t2 - t0), None, f
    SIZES = [Image.open(a).size for a in p]
    V.refine = centred if o.model == "PINHOLE" and not o.off_centre else _refine
    r = V.reconstruct(model, p, shared_camera=o.shared, matcher=matcher, log=quiet)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    return r.extrinsics, dict(total=t2 - t0), r, r.intrinsics[:, 0, 0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    model = VGGTMu.from_pretrained().cuda()
    matcher = LoMa(LoMaB())
    warm = set()
    for key in [k for s in a.scenes for k in scenes(s)]:
        for v in a.method.split(","):
            m = "vggtmu_" + v
            n = 0 if a.redo else done(m, key)
            if n >= a.rep:
                continue
            o = load(key)
            if v not in warm:
                once(v, load("eth3d/door"))
                warm.add(v)
            for i in range(n, a.rep):
                try:
                    torch.cuda.reset_peak_memory_stats()
                    E, t, r, f = once(v, o)
                    e = score(o, {x: (E[j, :, :3], E[j, :, 3]) for j, x in enumerate(o.names)})
                    e.update(time=t, mem=torch.cuda.max_memory_allocated() / 1e9)
                except (RuntimeError, ValueError, torch.cuda.OutOfMemoryError) as x:
                    e = dict(
                        auc1=0.0,
                        auc3=0.0,
                        auc5=0.0,
                        reg=0,
                        n=len(o.names),
                        time={},
                        fail=type(x).__name__ + " " + str(x)[:150],
                    )
                    torch.cuda.empty_cache()
                    r = E = None
                save(m, key, e, a.redo and i == 0)
                print(line(m, key, e), flush=True)
                if e.get("fail"):
                    break
            if E is not None:
                d = f"{OUT}/models/{m}/{key}"
                os.makedirs(d, exist_ok=True)
                np.savez(d + "/poses.npz", names=np.array(o.names), E=E, f=f)
                r and r.save(d + "/text")
