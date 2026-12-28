"""What each choice of the pipeline contributes: one option changed at a time, starting from 'fine'.   .venv/bin/python benchmarks/ablation.py [variant ...]
Pose accuracy and time on the 13 view synthesis scenes and on ETH3D with known intrinsics (mean of 3 runs after a warm-up run), and the time of every stage.
The steps made for large or hardly connected scenes are examined on Tanks and Temples as well. -> results/ablation.json"""

import sys, os, json, numpy as np, torch

H = os.path.abspath(os.path.dirname(__file__) + "/..")
sys.path[:0] = [H, H + "/benchmarks/sfm"]
from data import load, scenes, score
import ours
from flashsfm.io import Images
from flashsfm import pipeline

FINE = ours.SET["fine"]
V = dict(
    fine={},
    features_4096=dict(KM=2048, KW=4096),
    features_2048=dict(K=2048, KM=2048, KW=2048),
    neighbours_12=dict(nbr=12),
    neighbours_48=dict(nbr=48),
    all_pairs=dict(nbr=100000, always=100000, minv=0),
    joint_positioning=dict(lud=False, gp_iters=100),
    no_aspect=dict(aspect=False),
    principal_point=dict(opt_pp=True),
    no_ratios=dict(ratio=False),
    free_rotations=dict(fixr=0, lam=1e-4),
    no_small_rule=dict(small=()),
    one_ba_round=dict(scales=(8.0,), itf=1),
    no_loose=dict(loose=0),
    no_lens_search=dict(ks=()),
)
LARGE = ("fine", "no_ratios", "free_rotations", "no_loose", "no_lens_search")  # also on Tanks and Temples; the last two only there
OUT = H + "/results/ablation.json"
D = json.load(open(OUT)) if os.path.exists(OUT) else {}
KEYS = scenes("m360") + scenes("nvs4") + scenes("eth3d_known")
TNT = scenes("tnt")


def once(o, kw):
    return ours.once(o, kw)


for v in sys.argv[1:] or V:
    for key in ([] if v in LARGE[3:] else KEYS) + (TNT if v in LARGE else []):
        if key in D.get(v, {}):
            continue
        o = load(key)
        kw = {**FINE, **ours.options(o), **V[v]}
        L = []
        for i in range(4):
            try:
                q, t = ours.once(o, kw)
                R = q.R.cpu().numpy()
                c = q.c.cpu().numpy().astype(float)
                tt = -np.einsum("nij,nj->ni", R, c)
                e = score(o, {n: (R[j], tt[j]) for j, n in enumerate(o.names) if q.reg[j]})
                e.update(time=t, pairs=q.log["pairs"], points=int(q.X.shape[0]))
            except RuntimeError as x:
                e = dict(auc1=0.0, auc3=0.0, auc5=0.0, fail=str(x)[:100], time=dict(sfm=float("nan")))
            if i:
                L.append(e)
        D.setdefault(v, {})[key] = L
    json.dump(D, open(OUT, "w"))
    a = lambda ks, f: np.mean([np.mean([f(e) for e in D[v][k]]) for k in ks])
    print(
        f"{v:20s}",
        " | ".join(
            f"{n} AUC {a(ks, lambda e: e['auc1']):.1f} {a(ks, lambda e: e['auc3']):.1f} {a(ks, lambda e: e['auc5']):.1f} {1e3 * a(ks, lambda e: e['time']['sfm']):.0f} ms"
            for n, ks in (("nvs13", KEYS[:13]), ("eth3d", KEYS[13:]), ("tnt", TNT))
            if all(k in D[v] for k in ks)
        ),
        flush=True,
    )
st = {}
for v in ("fastest", "fine"):  # time of every stage, with a GPU synchronization after each
    for key in KEYS[:9]:
        o = load(key)
        T = []
        for i in range(4):
            im = Images(o.img, o.names)
            im.wait()
            q = pipeline.run(im, **{**ours.SET[v], **ours.options(o)}, sync=True)
            T.append(q.T)
        st.setdefault(v, {})[key] = {k: float(np.median([t[k] for t in T[1:]])) for k in T[-1]}
json.dump(st, open(H + "/results/stages.json", "w"), indent=1)
print({v: {k: round(1e3 * np.mean([x[k] for x in st[v].values()]), 1) for k in next(iter(st[v].values()))} for v in st})
