"""1DSfM scenes: photos shrunk once to 1600 px, metadata focal lengths, Bundler reference, scoring."""

import os, numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from flashsfm.evalpose import evaluate, rot_err
from flashsfm.evalpose_math import umeyama

ROOT = os.environ.get("ONEDSFM", os.path.abspath(os.path.dirname(__file__) + "/../../datasets/1dsfm"))


def bundle(p, n):
    f = open(p)
    f.readline()
    N = int(f.readline().split()[0])
    assert N == n
    R, t, F = np.zeros((N, 3, 3)), np.zeros((N, 3)), np.zeros(N)
    D = np.diag([1.0, -1, -1])
    for i in range(N):
        F[i] = float(f.readline().split()[0])
        M = np.array([f.readline().split() for _ in range(4)], float)
        R[i] = D @ M[:3]
        t[i] = D @ M[3]
    return R, t, F


def load(s):
    """-> photo folder, names, focal length at 1600 px (0 = unknown), reference R, t, has_reference, photos listed but missing"""
    g = f"{ROOT}/gt/home/wilsonkl/projects/SfM_Init/datasets/{s}"
    L = [l.split() for l in open(g + "/list.txt")]
    nm = [os.path.basename(l[0]) for l in L]
    Rg, tg, Fg = bundle(g + "/gt_bundle.out", len(L))
    src, dst = f"{ROOT}/raw/{s}/images", f"{ROOT}/small/{s}"
    os.makedirs(dst, exist_ok=True)

    def one(n):
        w = Image.open(f"{src}/{n}").size
        if not os.path.exists(f"{dst}/{n}"):
            im = Image.open(f"{src}/{n}").convert("RGB")
            k = min(1, 1600 / max(im.size))
            im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS).save(f"{dst}/{n}", quality=95)
        return w

    ex = [os.path.exists(f"{src}/{n}") for n in nm]
    W = list(ThreadPoolExecutor(12).map(one, [n for n, e in zip(nm, ex) if e]))
    names = [n for n, e in zip(nm, ex) if e]
    I = np.nonzero(ex)[0]
    Rg, tg, Fg = Rg[I], tg[I], Fg[I]
    has = Fg > 0
    f = np.array([float(L[i][2]) if len(L[i]) > 2 else 0 for i in I])
    z = [Image.open(f"{dst}/{n}").size for n in names]
    f = f * np.array([max(x) for x in z]) / np.array([max(w) for w in W])
    return dst, names, f, Rg, tg, has, len(nm) - len(names)


def align(c, cg, n=3000):
    """similarity transform with the lowest median error over random samples of 4 photos: a least-squares start is misled by photos placed far away -> rotation, errors"""
    g, best = np.random.default_rng(0), (np.inf,)
    for _ in range(n):
        i = g.choice(len(c), 4, replace=False)
        s, A, t = umeyama(c[i], cg[i], np.ones(4))
        e = np.linalg.norm(s * c @ A.T + t - cg, axis=1)
        if np.median(e) < best[0]:
            best = (np.median(e), A, e)
    return best[1:]


def score(R, c, reg, Rg, tg, has):
    k = reg & has
    cg = -np.einsum("nji,nj->ni", Rg, tg)
    A, e = align(c[k], cg[k])
    rw = np.einsum("nij,jk->nik", R[k], A.T)
    ev = evaluate(R, c, reg, np.where(has[:, None, None], Rg, np.nan), tg)
    return dict(
        placed=int(reg.sum()),
        ref=int(has.sum()),
        ref_placed=int(k.sum()),
        med=float(np.median(e)),
        mean=float(e.mean()),
        w1=float(100 * (e < 1).sum() / has.sum()),
        w5=float(100 * (e < 5).sum() / has.sum()),
        rot=float(np.median(rot_err(rw, Rg[k]))),
        auc1=ev["auc1"],
        auc3=ev["auc3"],
        auc5=ev["auc5"],
    )


def line(d):
    return f"placed {d['placed']} ({d['ref_placed']} of {d['ref']} reference) | position error median {d['med']:.2f} mean {d['mean']:.1f} m, within 1 m {d['w1']:.0f}%, 5 m {d['w5']:.0f}% of reference | rotation median {d['rot']:.2f} deg | AUC@1/3/5 {d['auc1']:.1f} {d['auc3']:.1f} {d['auc5']:.1f}"
