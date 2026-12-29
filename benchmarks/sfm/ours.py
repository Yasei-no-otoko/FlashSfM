"""Our SfM on any scene of data.py, two fixed settings.   .venv/bin/python benchmarks/sfm/ours.py fastest,fine m360 [eth3d ...] [--rep 3]
Times (s): sfm = photos decoded in memory -> poses and points; total = photo files -> poses and points. One warm-up run per scene is not counted."""

import argparse, gc, time, numpy as np, torch
from data import *
from flashsfm import pipeline, photo_collections
from flashsfm.io import Images
from flashsfm.export import write_colmap

SET = dict(fastest=dict(), fine=dict(K=8192, KM=4096, KW=8192))


def options(o):
    if o.web:
        return {}
    if o.known is not None:
        return dict(aspect=False, focal=float(np.median(o.known[:, 0])))
    if o.model == "SIMPLE_RADIAL":
        return dict(aspect=False, opt_k=True)
    return dict(opt_pp=True) if o.off_centre else {}


def once(o, kw):
    f = photo_collections.run if o.web else pipeline.run
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    im = Images(o.img, o.names)
    im.focal = o.focal
    if o.known is not None:
        im.pp = o.known[:, 2:].astype(np.float32)
    im.wait()
    t1 = time.perf_counter()
    q = f(im, **kw, sync=False)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    return q, dict(decode=t1 - t0, sfm=t2 - t1, total=t2 - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("setting")
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--rep", type=int, default=3)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    X = {k: eval(v) for k, v in (x.split("=") for x in a.set)}
    for key in [k for s in a.scenes for k in scenes(s)]:
        for v in a.setting.split(","):
            m = "ours_" + v
            if not a.redo and not a.dry and done(m, key) >= a.rep:
                continue
            o = load(key)
            q = None
            gc.collect()
            torch._C._host_emptyCache()
            kw = {**SET[v], **options(o), **X}
            L = []
            q = None
            for i in range(a.rep + 1):
                gc.collect()  # one set of photos in memory at a time: 1900 photos are 8 GB
                try:
                    q, t = once(o, kw)
                    R = q.R.cpu().numpy()
                    c = q.c.cpu().numpy().astype(float)
                    tt = -np.einsum("nij,nj->ni", R, c)
                    e = score(o, {n: (R[j], tt[j]) for j, n in enumerate(o.names) if q.reg[j]})
                    q = q if i == a.rep else None
                    e["time"] = t
                    e["mem"] = torch.cuda.max_memory_allocated() / 1e9
                except RuntimeError as x:
                    e = dict(auc1=0.0, auc3=0.0, auc5=0.0, reg=0, n=len(o.names), time={}, fail=str(x)[:120])
                    torch.cuda.empty_cache()
                if i:
                    L.append(e)
            if not a.dry:
                for i, e in enumerate(L):
                    save(m, key, e, i == 0)
                if q is not None:
                    write_colmap(q, f"{OUT}/models/{m}/{key}/sparse/0")
            print(
                line(
                    m,
                    key,
                    {
                        **L[-1],
                        **{k: np.mean([x[k] for x in L]) for k in ("auc1", "auc3", "auc5")},
                        "time": {k: np.median([x["time"].get(k, np.nan) for x in L]) for k in L[-1]["time"]},
                    },
                ),
                flush=True,
            )
