"""SfM for photo collections: every image has its own camera (focal length, one distortion term), many images may not belong to the scene at all.
Same kernels as pipeline.py. images.focal: [N] focal length in pixels from metadata, 0 = unknown (then found by a 1-D search against the image's neighbours)."""

import torch, numpy as np, math
from types import SimpleNamespace as NS
from . import frontend as F, backend as B
from .frontend import Timer
from .lib import call

DEV = "cuda"
CFG = dict(
    K=4096,
    KM=2048,
    nbr=50,
    always=0,
    world=4.0,
    minv=6,
    thr=2.0,
    hyps=2,
    min_inl=30,
    min_ratio=0.25,
    gp_q=100,
    scales=(32.0, 8.0, 2.0),
    peak=0.004,
    sf=0.15,
    sk=0.1,
    sync=True,
)


def focals(foc, known, long, kp, pp, pairs, m, nm, thr, n=17, top=10):
    N = len(foc)
    med = (foc[known] / long[known]).median() if known.any() else foc.new_tensor(1.2)
    foc = torch.where(known, foc, med * long)
    if known.all():
        return foc
    i, j = pairs[:, 0].long(), pairs[:, 1].long()
    u = ~known
    rank = torch.zeros(N, N, device=DEV)
    rank[i, j] = nm.float()
    rank[j, i] = nm.float()
    kth = rank.topk(min(top, N - 1), 1)[0][:, -1]
    sel = ((u[i] & (nm >= kth[i])) | (u[j] & (nm >= kth[j]))) & (nm >= 20)
    sel = sel.nonzero()[:, 0].int().contiguous()
    q = sel.long()
    T = torch.zeros(n, N, device=DEV)
    G = torch.logspace(math.log10(0.45), math.log10(2.6), n, device=DEV)
    if len(sel) == 0:
        return foc
    for a in range(n):
        s = F.two_view(kp, torch.where(u, foc * G[a], foc).contiguous(), pp, pairs, m, nm, thr, 1, sel, 1.0, False)[
            4
        ] / nm[q].clamp(min=1)
        T[a].index_add_(0, i[q], s).index_add_(0, j[q], s)
    return torch.where(u & (T.sum(0) > 0), foc * G[T.argmax(0)], foc)


def run(images, **kw):
    C = NS(**{**CFG, **kw})
    T = Timer(C.sync)
    T.start()
    N0 = len(images.names)
    log = {}
    size = torch.from_numpy(images.size).to(DEV)
    pp = (size / 2.0).float().contiguous()
    long = size.max(1)[0].float()
    kp, desc, cnt = F.extract(images, C.K, peak=C.peak)
    T.lap("sift")
    V = F.vote(desc, cnt)
    pairs = F.select_pairs(V, C.nbr, C.minv, C.always)
    T.lap("vote")
    m, nm = F.match(desc, cnt, pairs, C.KM)
    del desc
    T.lap("match")
    k = nm >= C.min_inl
    pairs, m, nm = pairs[k].contiguous(), m[k].contiguous(), nm[k].contiguous()
    f0 = torch.as_tensor(images.focal, device=DEV).float()
    known = f0 > 0
    foc = focals(f0, known, long, kp, pp, pairs, m, nm, C.thr).contiguous()
    T.lap("focal")
    Rr, tr_, ni, ang, sc, inl = F.two_view(kp, foc, pp, pairs, m, nm, C.thr, C.hyps)
    T.lap("twoview")
    p_ = pairs.cpu().numpy()
    n_ = ni.cpu().numpy()
    r_ = (ni / nm.clamp(min=1)).cpu().numpy()
    w = np.where((n_ >= C.min_inl) & (r_ > C.min_ratio), np.minimum(n_, 300) / 300.0, 0).astype(np.float32)
    Rn = Rr.cpu().numpy()
    for _ in range(3):
        R, reg, err, _n = B.rotation_averaging(N0, p_, Rn, w)
        w[err > 8] = 0
    R, reg, err, _n = B.rotation_averaging(N0, p_, Rn, w)
    use = (w > 0) & reg[p_[:, 0]] & reg[p_[:, 1]]
    T.lap("rotavg")
    tr = B.build_tracks(kp, pairs, m, nm, inl, torch.from_numpy(use.astype(np.uint8)).to(DEV))
    T.lap("tracks")
    # keep only the images of the main component
    ids = np.nonzero(reg)[0]
    N = len(ids)
    lut = np.full(N0, -1)
    lut[ids] = np.arange(N)
    lt = torch.from_numpy(lut).to(DEV)
    it = torch.from_numpy(ids).to(DEV)
    u = torch.from_numpy(use).to(DEV)
    P = lt[pairs[u].long()].int().contiguous()
    tr.img = lt[tr.img.long()].int().contiguous()
    pp = pp[it].contiguous()
    f = foc[it]
    R = torch.from_numpy(R).to(DEV)[it].contiguous()
    ci = torch.arange(N, dtype=torch.int32, device=DEV)
    intr = torch.stack([f, torch.zeros_like(f)], 1).contiguous()
    pw = torch.stack([torch.where(known[it], 1.0, 0.25) / C.sf**2, torch.full_like(f, 1 / C.sk**2)], 1)
    prior = (torch.stack([f.log(), torch.zeros_like(f)], 1), pw * 4)
    every = torch.ones(N, dtype=torch.bool, device=DEV)
    t3 = B.subset(tr, tr.len >= 3)
    sub = B.subset(t3, B.pick_subset(t3, N, C.gp_q))
    wt = torch.from_numpy(w).to(DEV)[u] * (ang[u] / 0.05).clamp(0.02, 1.0)
    c = B.lud_positions(N, P, R, tr_[u], wt, every)
    mu = c.median(0)[0]
    c = ((c - mu) / (c - mu).norm(dim=1).median()).contiguous()
    T.lap("lud")
    bl = []
    ba = lambda t, X, it_, s, tol, fk: B.bundle_adjust(
        t, R, c, intr, ci, pp, X, it_, s, fk, tol=tol, log=bl, prior=prior
    )
    X = B.triangulate(sub, R, c, intr, ci, pp, C.scales[0])
    for s in C.scales:
        R, c, intr, X = ba(sub, X, 10, s, 1e-2, s > 8)
    T.lap("ba0")
    cur = t3
    X = B.triangulate(t3, R, c, intr, ci, pp, 4.0)
    for th, s, n in ((12.0, 2.0, 10), (6.0, 1.0, 10), (4.0, 1.0, 12)):
        k, ln, ca, e = B.stats(cur, R, c, intr, ci, pp, X, th)
        full, X = cur.filter(k, ca < math.cos(math.radians(1.0)), 3, X)
        R, c, intr, X = ba(full, X.contiguous(), n, s, 2e-3, False)
        if th > 4:
            cur = t3
            X = B.triangulate(
                t3, R, c, intr, ci, pp, 4.0
            )  # points dropped under the earlier, worse cameras get another chance
        T.lap("ba")
    nobs = torch.bincount(full.img.long(), minlength=N).cpu().numpy()
    fr = (intr[:, 0] / long[it]).cpu().numpy()
    good = (nobs >= 15) & (fr > 0.25) & (fr < 12)
    q = np.zeros(N0, bool)
    q[ids[good]] = True
    Rf = torch.eye(3, device=DEV).repeat(N0, 1, 1)
    Rf[it] = R
    cf = torch.zeros(N0, 3, device=DEV)
    cf[it] = c
    inf = torch.stack([foc, torch.zeros_like(foc)], 1)
    inf[it] = intr
    full.img = it[full.img.long()].int().contiguous()
    log.update(pairs=len(p_), used=int(use.sum()), comp=N, t3=t3.nt, full=(full.nt, full.no), ba=bl)
    T.lap("end")
    return NS(
        R=Rf,
        c=cf * C.world,
        intr=inf,
        fxy=inf[:, :1].repeat(1, 2),
        X=X * C.world,
        tracks=full,
        reg=q,
        names=images.names,
        T=T.t,
        log=log,
        size=images.size,
        ci=torch.arange(N0, dtype=torch.int32, device=DEV),
    )
