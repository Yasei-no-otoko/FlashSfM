"""JPEG files on disk -> trained model, one process, 13 scenes, the same settings for every scene.   toolchain/igs/bin/python benchmarks/end_to_end.py [setting ...]
Settings are defined in raw2gs.PRESETS. Timing runs train on all photos (median of REP, after a warm-up run); quality runs hold out every 8th photo (mean of 2). Environment: SCENES, REP, OUT."""

import sys, os, io, json, contextlib, numpy as np

sys.path.insert(0, ".")
import raw2gs

S = os.environ.get(
    "SCENES",
    "bicycle flowers garden stump treehill room counter kitchen bonsai tandt/truck tandt/train db/drjohnson db/playroom",
).split()
REP = int(os.environ.get("REP", 3))
V = sys.argv[1:] or ["fastest", "fine"]
R = {v: {} for v in V}
OUT = os.environ.get("OUT", "results/end_to_end.json")


def go(d, v, ev, s):
    a, sfm, init = raw2gs.preset(v, "tandt" if "tandt" in s else "360")
    with contextlib.redirect_stdout(io.StringIO()):
        _, r, T, m = raw2gs.run(d, a, ev, sfm, init=init)
    return [T["load+sfm"] * 1e3, T["gs setup"] * 1e3, T["gs train"] * 1e3, T["TOTAL"] * 1e3, T["n_gauss"] / 1e6], m


for s in S:
    d = [
        f"data/{s}/{x}" for x in ("images_undist", "images_4", "images_2", "images") if os.path.isdir(f"data/{s}/{x}")
    ][0]
    line = f"{s:13s}"
    go(d, V[0], False, s)
    for v in V:
        go(d, v, False, s)
        t = np.array([go(d, v, False, s)[0] for _ in range(REP)])
        m = np.array([go(d, v, True, s)[1] for _ in range(2)])
        R[v][s] = dict(ms=t.tolist(), psnr=m[:, 0].tolist(), ssim=m[:, 1].tolist(), lpips=m[:, 2].tolist())
        line += " | {:4.0f} + {:3.0f} + {:4.0f} = {:4.0f} ms  {:.2f}M  {:5.2f} dB {:.4f} {:.4f}".format(
            *np.median(t, 0), *m.mean(0)
        )
    print(line, flush=True)
    json.dump(R, open(OUT, "w"), indent=1)
print(
    "MEAN         "
    + "".join(
        " | {:4.0f} + {:3.0f} + {:4.0f} = {:4.0f} ms  {:.2f}M  {:5.2f} dB {:.4f} {:.4f}".format(
            *np.mean([np.median(x["ms"], 0) for x in R[v].values()], 0),
            *(np.mean([np.mean(x[k]) for x in R[v].values()]) for k in ("psnr", "ssim", "lpips")),
        )
        for v in V
    )
    + f"\n(photos+cameras, setup, training, total, Gaussians; columns: {', '.join(V)})"
)
