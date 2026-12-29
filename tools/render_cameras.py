"""Picture of a reconstruction: coloured points with every camera drawn as a red frustum.
  toolchain/igs/bin/python tools/render_cameras.py data/garden/images_4 out.png [--elev 35] [--azim 0] [--zoom 1] [--points 1500000] [--radial]
SfM runs with the 'fine' setting; the points are SfM points plus verified dense ones (flashsfm/dense.py)."""

import sys, os, argparse, math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from PIL import Image

DEV = "cuda"


def splat(img, z, X, col, P, W, H, r=1, bias=0.0):
    """z-buffered square dots. X [M,3] world, col [M,3] 0..1, P = (R, c, f)"""
    R, c, f = P
    p = (X - c) @ R.T
    k = p[:, 2] > 1e-3
    p, col = p[k], col[k]
    u = (p[:, 0] / p[:, 2] * f + W / 2).floor().long()
    v = (p[:, 1] / p[:, 2] * f + H / 2).floor().long()
    d = p[:, 2] * (1 - bias)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > r * r + 0.5:
                continue
            a, b = u + dx, v + dy
            g = (a >= 0) & (b >= 0) & (a < W) & (b < H)
            i = b[g] * W + a[g]
            o = torch.argsort(d[g], descending=True)
            i, dd, cc = i[o], d[g][o], col[g][o]
            m = torch.full((W * H,), 1e30, device=DEV).scatter_reduce_(0, i, dd, "amin")
            w = dd <= m[i]
            i, dd, cc = i[w], dd[w], cc[w]
            n = dd < z[i]
            z[i[n]] = dd[n]
            img[i[n]] = cc[n]


def segments(a, b, n):
    t = torch.linspace(0, 1, n, device=DEV)[None, :, None]
    return (a[:, None] * (1 - t) + b[:, None] * t).reshape(-1, 3)


def frusta(R, c, asp, foc, s, n):
    """corner rays of every camera as densely sampled line segments"""
    x, y = 1 / foc, asp / foc
    K = torch.tensor([[-x, -y, 1.0], [x, -y, 1], [x, y, 1], [-x, y, 1]], device=DEV) * s
    C = torch.einsum("nji,kj->nki", R, K) + c[:, None]
    o = c[:, None].expand(-1, 4, -1)
    return torch.cat(
        [segments(o.reshape(-1, 3), C.reshape(-1, 3), n), segments(C.reshape(-1, 3), C.roll(-1, 1).reshape(-1, 3), n)]
    )


def view(R, c, X, elev, azim, zoom, W, H, target=None):
    """look at the scene from above. 'Up' is the mean up direction of the photos"""
    up = -R[:, 1].mean(0)
    up = up / up.norm()
    t = X.median(0)[0] if target is None else target
    e1 = (
        R[:, 2].mean(0)
        if (R[:, 2].mean(0) - up * (R[:, 2].mean(0) @ up)).norm() > 0.3
        else torch.linalg.svd(c - c.mean(0))[2][0]
    )
    e1 = e1 - up * (e1 @ up)
    e1 = e1 / e1.norm()
    e2 = torch.linalg.cross(up, e1)
    a, e = math.radians(azim), math.radians(elev)
    d = (e1 * math.cos(a) + e2 * math.sin(a)) * math.cos(e) + up * math.sin(e)
    ctr = (t + c.mean(0)) / 2 if target is None else t
    z = -d
    x = torch.linalg.cross(z, up)
    x = x / x.norm()
    y = torch.linalg.cross(z, x)
    Rv = torch.stack([x, y, z])
    f = 1.6 * W
    o = (c - ctr) @ Rv.T
    ext = max(float(o[:, 0].abs().quantile(0.98)) / (W / 2), float(o[:, 1].abs().quantile(0.98)) / (H / 2)) * f
    D = (1.25 * ext + float(o[:, 2].abs().quantile(0.9)) * 0.3) / zoom
    return Rv, ctr + d * D, f, D


def draw(r, X, col, a, SS=3):
    W, H = a.width * SS, a.height * SS
    R = r.R[torch.as_tensor(r.reg)]
    c = r.c[torch.as_tensor(r.reg)]
    rad = (c - c.median(0)[0]).norm(dim=1).quantile(0.95)
    k = (X - c.median(0)[0]).norm(dim=1) < a.clip * rad
    X, col = X[k], col[k]
    Rv, cv, f, D = view(R, c, X, a.elev, a.azim, a.zoom, W, H)
    img = torch.ones(W * H, 3, device=DEV)
    z = torch.full((W * H,), 1e30, device=DEV)
    splat(img, z, X, col, (Rv, cv, f), W, H, a.dot)
    s = a.cam * float(rad)
    L = frusta(R, c, a.asp, 1.6, s, max(20, int(s / D * f * 1.5)))
    splat(
        img,
        z,
        L,
        torch.tensor([0.86, 0.08, 0.1], device=DEV).expand(len(L), 3),
        (Rv, cv, f),
        W,
        H,
        SS - 1 if a.bold else 1,
        a.bias,
    )
    im = img.view(H, W, 3).permute(2, 0, 1)[None]
    im = torch.nn.functional.avg_pool2d(im, SS)[0]
    return Image.fromarray((im.permute(1, 2, 0) * 255).round().clamp(0, 255).byte().cpu().numpy())


def four_views(r, g, path, W=1500, H=1000):
    """One picture with the solved cameras from four sides (front, back, left, top). r: SfM result, g: trained Gaussians, drawn as colored dots"""
    with torch.no_grad():
        size = g.get_scaling.max(1)[0].float()
        k = (g.get_opacity[:, 0] > 0.15) & (size < size[torch.randperm(len(size), device=size.device)[:1000000]].quantile(0.97))
        X = g.get_xyz[k].float()
        col = (0.5 + 0.28209479 * g.get_features[k, 0].float()).clamp(0, 1)
        out = Image.new("RGB", (2 * W, 2 * H))
        for i, (elev, azim) in enumerate([(35, 0), (35, 180), (30, 90), (85, 0)]):
            a = argparse.Namespace(
                width=W, height=H, elev=elev, azim=azim, zoom=1, cam=0.05, clip=3, bias=0.0, dot=5, bold=True
            )
            a.asp = float(r.size[0, 1] / r.size[0, 0])
            out.paste(draw(r, X, col, a), (i % 2 * W, i // 2 * H))
    out.save(path)


def options(argv):
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("out")
    [
        p.add_argument("--" + k, type=float, default=v)
        for k, v in dict(elev=35, azim=0, zoom=1, cam=0.05, clip=4, bias=0.0).items()
    ]
    [
        p.add_argument("--" + k, type=int, default=v)
        for k, v in dict(points=1500000, width=1200, height=800, dot=1).items()
    ]
    p.add_argument("--radial", action="store_true")
    p.add_argument("--bold", action="store_true")
    return p.parse_args(argv)


def reconstruct(a):
    from flashsfm import pipeline, dense
    from flashsfm.io import RGBImages

    im = RGBImages(a.folder)
    r = pipeline.run(im, KM=4096, KW=8192, **(dict(aspect=False, opt_k=True) if a.radial else {}))
    im.wait() if hasattr(im, "wait") else None
    X, col = dense.points(im, r, [i for i in range(len(r.reg)) if r.reg[i]], a.points, minz=0.85)
    a.asp = float(r.size[0, 1] / r.size[0, 0])
    return r, torch.tensor(X, device=DEV).float(), torch.tensor(col, device=DEV).float()


if __name__ == "__main__":
    a = options(sys.argv[1:])
    r, X, col = reconstruct(a)
    draw(r, X, col, a).save(a.out)
    print(a.out, int(r.reg.sum()), "cameras", len(X), "points")
