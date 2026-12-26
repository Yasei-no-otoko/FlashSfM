import numpy as np, os, pycolmap
from .evalpose_math import umeyama, align


def load_gt(scene, names):
    for p in ("sparse/0", "sparse"):
        if os.path.exists(os.path.join(scene, p, "images.bin")):
            break
    r = pycolmap.Reconstruction(os.path.join(scene, p))
    by = {os.path.splitext(im.name)[0]: im for im in r.images.values()}
    R = np.full((len(names), 3, 3), np.nan)
    t = np.full((len(names), 3), np.nan)
    f = np.full(len(names), np.nan)
    wh = np.zeros((len(names), 2))
    for i, n in enumerate(names):
        im = by.get(os.path.splitext(n)[0])
        if im is None:
            continue
        T = im.cam_from_world().matrix()
        R[i] = T[:, :3]
        t[i] = T[:, 3]
        c = r.cameras[im.camera_id]
        f[i] = c.focal_length_x / c.width if c.model.name == "PINHOLE" or True else 0
        wh[i] = c.width, c.height
    return R, t, f, r


def rot_err(A, B):
    return np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", A, B) - 1) / 2, -1, 1)))


def evaluate(R, c, reg, Rg, tg):
    """pairwise relative-pose AUC (max of rotation/translation-direction error, unregistered = failure) + aligned centre error"""
    N = len(R)
    has = ~np.isnan(Rg[:, 0, 0])
    cg = -np.einsum("nji,nj->ni", Rg, tg)
    ok = reg & has & np.isfinite(c).all(1)
    i, j = np.triu_indices(N, 1)
    m = has[i] & has[j]
    i, j = i[m], j[m]
    rel = lambda R, c: (np.einsum("nij,nkj->nik", R[j], R[i]), np.einsum("nij,nj->ni", R[j], c[i] - c[j]))
    A, a = rel(R.astype(float), c.astype(float))
    G, g = rel(Rg, cg)
    re = rot_err(A, G)
    te = np.degrees(
        np.arccos(np.clip((a * g).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(g, axis=1) + 1e-12), -1, 1))
    )
    e = np.maximum(re, te)
    e[~(ok[i] & ok[j])] = 180
    e = np.nan_to_num(e, nan=180)
    x = np.sort(e)
    auc = {}
    for th in (1, 3, 5):
        k = x[x < th]
        auc[th] = 100 * (th - k).sum() / th / len(x)
    s, Ra, t, ce = align(c[ok], cg[ok])
    ext = np.median(np.linalg.norm(cg[has] - np.median(cg[has], 0), axis=1))
    Rw = np.einsum("nij,jk->nik", R[ok], Ra.T)
    return dict(
        auc1=auc[1],
        auc3=auc[3],
        auc5=auc[5],
        reg=int(ok.sum()),
        n=int(has.sum()),
        rot=float(np.median(rot_err(Rw, Rg[ok]))),
        ate=float(100 * np.median(ce) / ext),
        ate_max=float(100 * ce.max() / ext),
    )
