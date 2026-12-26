"""Many good starting points for 3DGS, from the photos and a finished SfM result, in a few milliseconds."""

import torch, numpy as np
from .lib import call

DEV = "cuda"


def neighbours(r, use, V=4):
    """overlapping photos: many shared points, seen from a usefully different angle"""
    tr = r.tracks
    N = len(r.reg)
    tid = tr.tid()
    im = tr.img.long()
    Z = torch.zeros(N, tr.nt, dtype=torch.half, device=DEV)
    Z[im, tid] = 1 / 16.0
    C = (Z @ Z.t()).float() * 256
    dep = torch.einsum("nj,nj->n", r.R[im, 2], r.X[tid] - r.c[im])
    md = torch.zeros(N, device=DEV).index_add_(0, im, dep) / torch.bincount(im, minlength=N).clamp(min=1)
    ang = torch.cdist(r.c, r.c) / md[:, None].clamp(min=1e-6)
    W = C * (ang / 0.12).clamp(max=1) * torch.exp(-((ang / 0.5) ** 2))
    W[~use] = 0
    W[:, ~use] = 0
    W.fill_diagonal_(0)
    w, j = W.topk(V, 1)
    j[(w < 5)] = -1
    return j.int().contiguous(), dep


def points(im, r, rows, n=100000, S=None, step=1.0, hyp=24, V=4, minz=0.75, seed=0):
    """-> (points, colours in 0..1): SfM points plus up to n verified dense ones. Only the photos in rows are read."""
    N = len(r.reg)
    use = torch.zeros(N, dtype=torch.bool, device=DEV)
    use[torch.as_tensor(rows, device=DEV)] = True
    S = S or max(256, int(3 * n / len(rows)))
    tr = r.tracks
    nb, dep = neighbours(r, use, V)
    o = torch.argsort(tr.img.long(), stable=True)
    obs = torch.cat([tr.xy.float(), 1 / dep.clamp(min=1e-6)[:, None]], 1)[o].contiguous()
    ptr = torch.zeros(N + 1, dtype=torch.int32, device=DEV)
    ptr[1:] = torch.bincount(tr.img.long(), minlength=N).cumsum(0)
    t = -torch.einsum("nij,nj->ni", r.R, r.c)
    cam = torch.cat([r.R.reshape(N, 9), t, r.fxy[r.ci.long()]], 1).float().contiguous()
    size = torch.as_tensor(r.size, device=DEV).int().contiguous()
    out = torch.empty(N * S, 5, device=DEV)
    call("fs_dense", im.rgb, N, im.W, im.H, cam, size, nb, V, ptr, obs, S, float(step), hyp, seed, out)
    k = (out[:, 4] > minz).nonzero()[:, 0]
    k = k[torch.randperm(len(k), device=DEV)[:n]]
    d = out[k]
    c = d[:, 3].contiguous().view(torch.int32)
    first = tr.ptr[:-1].long()
    xy = tr.xy[first].long()
    sc = im.rgb[tr.img[first].long(), :, xy[:, 1].clamp(0, im.H - 1), xy[:, 0].clamp(0, im.W - 1)].float() / 255
    return torch.cat([r.X.float(), d[:, :3]]).cpu().numpy(), torch.cat(
        [sc, torch.stack([c & 255, c >> 8 & 255, c >> 16 & 255], 1).float() / 255]
    ).cpu().numpy()
