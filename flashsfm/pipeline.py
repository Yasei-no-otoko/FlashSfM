import torch, numpy as np, math
from types import SimpleNamespace as NS
from . import frontend as F, backend as B
from .frontend import Timer
from .lib import call

DEV = "cuda"
CFG = dict(
    K=4096,
    KM=2048,
    nbr=24,
    always=10,
    world=4.0,
    minv=6,
    thr=2.0,
    hyps=2,
    min_inl=20,
    gp_q=100,
    gp_iters=0,
    scales=(32.0, 8.0, 2.0),
    peak=0.004,
    bapt=2,
    tolf=1e-3,
    itf=8,
    it0=8,
    tol0=1e-2,
    tol1=3e-3,
    gp_len=64,
    lud=True,
    ba_scale=2.0,
    opt_k=False,
    aspect=True,
    opt_pp=False,
    focal=None,
    verbose=0,
    sync=True,
)


def estimate_focal(kp, pp, pairs, m, nm, base, thr, n=128, dbg=None):
    """1-D search: the focal length for which 5-point RANSAC explains most matches, over many pairs in one launch"""
    n = min(n, len(pairs))
    idx = torch.linspace(0, min(len(pairs), 4 * n) - 1, n, device=DEV).long()
    sel = torch.argsort(nm, descending=True)[idx].int().contiguous()
    fs = base * torch.logspace(math.log10(0.35), math.log10(2.8), 28, device=DEV)
    one = torch.ones(kp.shape[0], device=DEV)

    def ev(fs):  # every (focal, pair) hypothesis is one thread block of a single launch
        F_ = fs.shape[0]
        return F.two_view(
            kp, one, pp, pairs, m, nm, thr, 1, sel.repeat(F_), 1.0, False, fs.float().repeat_interleave(n).contiguous()
        )[4].view(F_, n)

    s = ev(fs)
    s = s / nm[sel.long()].clamp(min=1)
    tot = s.sum(1)
    i = int(tot.argmax())
    lo, hi = fs[max(0, i - 1)], fs[min(len(fs) - 1, i + 1)]
    f2 = torch.exp(torch.linspace(math.log(float(lo)), math.log(float(hi)), 9, device=DEV))
    t2 = (ev(f2) / nm[sel.long()].clamp(min=1)).sum(1)
    j = int(t2.argmax())
    if dbg is not None:
        dbg.append((fs.cpu().numpy(), tot.cpu().numpy()))
    return float(f2[j])


def run(images, **kw):
    C = NS(**{**CFG, **kw})
    T = Timer(C.sync)
    T.start()
    N = len(images.names)
    log = {}
    size = torch.from_numpy(images.size).to(DEV)
    pp = (
        (size / 2.0).float().contiguous()
        if getattr(images, "pp", None) is None
        else torch.as_tensor(images.pp, device=DEV).float().contiguous()
    )
    wh = images.size.max(1)
    _, ci = np.unique(images.size, axis=0, return_inverse=True)
    G = ci.max() + 1
    ci = torch.from_numpy(ci.reshape(-1).astype(np.int32)).to(DEV)
    if G > 4:
        ci = torch.zeros_like(ci)
        G = 1  # near-identical sizes (undistorted sets): one physical camera
    kp, desc, cnt = F.extract(images, C.K, peak=C.peak)
    T.lap("sift")
    V = F.vote(desc, cnt)
    pairs = F.select_pairs(V, C.nbr, C.minv, C.always)
    T.lap("vote")
    m, nm = F.match(desc, cnt, pairs, C.KM)
    T.lap("match")
    f0 = C.focal or estimate_focal(kp, pp, pairs, m, nm, float(wh.max()), C.thr)
    T.lap("focal")
    log["f0"] = f0
    foc = torch.full((N,), f0, device=DEV)
    Rr, tr_, ni, ang, sc, inl = F.two_view(kp, foc, pp, pairs, m, nm, C.thr, C.hyps)
    T.lap("twoview")
    p_ = pairs.cpu().numpy()
    n_ = ni.cpu().numpy()
    r_ = (ni / nm.clamp(min=1)).cpu().numpy()
    ok = (n_ >= C.min_inl) & (r_ > 0.25)
    w = np.where(ok, np.minimum(n_, 300) / 300.0, 0).astype(np.float32)
    Rn = Rr.cpu().numpy()
    R, reg, err, nreg = B.rotation_averaging(N, p_, Rn, w)
    w[err > 5] = 0
    R, reg, err, nreg = B.rotation_averaging(N, p_, Rn, w)
    use = (w > 0) & (err < 5)
    T.lap("rotavg")
    R = torch.from_numpy(R).to(DEV)
    intr = torch.tensor([[f0, 0.0]] * G, device=DEV)
    tr = B.build_tracks(kp, pairs, m, nm, inl, torch.from_numpy(use.astype(np.uint8)).to(DEV))
    T.lap("tracks")
    t3 = B.subset(tr, tr.len >= 3)
    sub = B.subset(t3, B.pick_subset(t3, N, C.gp_q))
    v = B.bearings(sub, R, intr, ci, pp)
    gl = []
    rg = torch.from_numpy(reg).to(DEV)

    def norm(c, *xs):
        mu = c[rg].median(0)[0]
        s = (c[rg] - mu).norm(dim=1).median()
        return [(a - mu) / s for a in (c, *xs)]

    if C.lud:
        wt = torch.from_numpy(w * use).to(DEV) * (ang / 0.05).clamp(0.02, 1.0)
        (c0,) = norm(B.lud_positions(N, pairs, R, tr_, wt, rg))
        log["c_lud"] = c0
        T.lap("lud")
        c = c0.contiguous()
        X = torch.zeros(sub.nt, 3, device=DEV)
        if C.gp_iters:
            c, X = B.global_positioning(
                sub, N, v, C.gp_iters, c0=c, X0=B.triangulate(sub, R, c, intr, ci, pp, 32.0, 1), log=gl
            )
    else:
        c, X = B.global_positioning(sub, N, v, C.gp_iters, log=gl)
    log["gp"] = gl
    T.lap("gp")
    c, X = norm(c, X)
    log["c_gp"] = c.clone()
    log["R_gp"] = R.clone()
    bl = []
    fixk = not C.opt_k
    asp = C.aspect and fixk
    call("fs_ba_mode", int(asp))  # pixel aspect ratio (undistorted sets often have fx != fy) takes the slot of k
    # coarse BA on the positioning subset, then BA on everything that survives filtering
    X = B.triangulate(sub, R, c, intr, ci, pp, C.scales[0])
    for sc_ in C.scales:
        R, c, intr, X = B.bundle_adjust(sub, R, c, intr, ci, pp, X, C.it0, sc_, fixk, tol=C.tol0, log=bl)
    T.lap("ba0")
    X = B.triangulate(t3, R, c, intr, ci, pp, 4.0)
    k, ln, ca, e = B.stats(t3, R, c, intr, ci, pp, X, 8.0)
    full, X = t3.filter(k, ca < math.cos(math.radians(1.0)), 3, X)
    X = X.contiguous()
    R, c, intr, X = B.bundle_adjust(full, R, c, intr, ci, pp, X, 8, C.ba_scale, fixk and not asp, tol=C.tol1, log=bl)
    T.lap("ba1")
    if C.opt_pp:
        call("fs_ba_mode", int(asp) + 2)
        intr = torch.cat([intr, torch.zeros(G, 2, device=DEV)], 1)
        R, c, intr, X = B.bundle_adjust(
            full, R, c, intr, ci, pp, X, 8, C.ba_scale, fixk and not asp, tol=C.tol1, log=bl
        )
    k, ln, ca, e = B.stats(full, R, c, intr, ci, pp, X, 4.0)
    full, X = full.filter(k, ca < math.cos(math.radians(1.0)), 3, X)
    X = X.contiguous()
    R, c, intr, X = B.bundle_adjust(full, R, c, intr, ci, pp, X, C.itf, 1.0, fixk and not asp, tol=C.tolf, log=bl)
    T.lap("ba2")
    log["ba"] = bl
    nobs = torch.bincount(full.img.long(), minlength=N)
    reg = reg & (nobs.cpu().numpy() >= 15)
    call("fs_ba_mode", 0)
    if C.opt_pp:
        pp = (pp + intr[ci.long(), 2:]).contiguous()
        intr = intr[:, :2].contiguous()
    fxy = intr[:, :1].repeat(1, 2)
    if asp:
        fxy[:, 1] *= 1 + intr[:, 1]
        intr = intr * intr.new_tensor([1.0, 0.0])
    log.update(
        pairs=len(p_),
        used=int(use.sum()),
        tracks=tr.nt,
        t3=t3.nt,
        sub=(sub.nt, sub.no),
        full=(full.nt, full.no),
        nreg=int(reg.sum()),
    )
    c = c * C.world
    X = X * C.world  # 3DGS trainers have absolute-scale thresholds tuned for COLMAP-like extents
    return NS(
        R=R,
        c=c,
        intr=intr,
        fxy=fxy,
        ci=ci,
        pp=pp,
        X=X,
        tracks=full,
        reg=reg,
        names=images.names,
        T=T.t,
        log=log,
        size=images.size,
    )
