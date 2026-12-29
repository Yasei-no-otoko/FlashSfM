"""Cameras and points of any SfM method -> scene folders that InstantGS and 3DGS read (undistorted photos, principal point in the centre, common scale).
  .venv/bin/python benchmarks/nvs_baselines/prepare.py glomap fastmap instantsfm vggtmu_ref vggtmu_raw      (after benchmarks/sfm/run.py and vggt_mu.py on m360 and nvs4)
Writes results/nvs/roots/<method>/<scene>/{images_4 -> photos, sparse/0}. vggtmu_raw has no points of its own: it gets our matches triangulated with its cameras."""

import sys, os, struct

sys.path.insert(0, "benchmarks/sfm")
from data import *
from flashsfm.export import rot2quat

NP = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8}


def cameras(p):
    b = open(p, "rb").read()
    o, C = 8, {}
    for _ in range(struct.unpack_from("<Q", b)[0]):
        i, m, w, h = struct.unpack_from("<iiQQ", b, o)
        o += 24
        v = struct.unpack_from(f"<{NP[m]}d", b, o)
        o += 8 * NP[m]
        C[i] = (w, h, v[0], v[1] if m in (1, 4) else v[0])
    return C


def points(p):
    b = open(p, "rb").read()
    o = 8
    n = struct.unpack_from("<Q", b)[0]
    X, c = np.empty((n, 3)), np.empty((n, 3), np.uint8)
    for i in range(n):
        v = struct.unpack_from("<Q3d3BdQ", b, o)
        X[i] = v[1:4]
        c[i] = v[4:7]
        o += 51 + 8 * v[8]
    return X, c


def text(d):
    C, P = {}, {}
    L = lambda f: [l for l in open(f"{d}/{f}") if l[0] != "#"]
    for l in L("cameras.txt"):
        v = l.split()
        assert v[1] == "SIMPLE_PINHOLE"
        C[int(v[0])] = (int(v[2]), int(v[3]), float(v[4]), float(v[4]))
    for l in L("images.txt")[::2]:
        v = l.split()
        w, x, y, z = map(float, v[1:5])
        P[" ".join(v[9:])] = (
            np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ]
            ),
            np.array(list(map(float, v[5:8]))),
            int(v[8]),
        )
    a = np.array([list(map(float, l.split()[1:7])) for l in L("points3D.txt")])
    return C, P, a[:, :3], a[:, 3:].astype(np.uint8)


def write(out, C, P, X, c, world=4.0):
    """Every method returns another scale, and 3DGS trainers have thresholds that depend on it: all get the scale that our own export uses (median distance of the cameras from their centre = 4)"""
    os.makedirs(out, exist_ok=True)
    names = sorted(P)
    q = np.array([-R.T @ t for R, t, _ in P.values()])
    m = np.median(q, 0)
    z = world / np.median(np.linalg.norm(q - m, axis=1))
    P = {n: (R, z * (t + R @ m), k) for n, (R, t, k) in P.items()}
    X = z * (X - m)
    with open(out + "/cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", len(C)))
        [f.write(struct.pack("<iiQQ4d", i, 1, w, h, fx, fy, w / 2, h / 2)) for i, (w, h, fx, fy) in C.items()]
    q = rot2quat(np.stack([P[n][0] for n in names]))
    with open(out + "/images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(names)))
        [
            f.write(struct.pack("<i7di", i + 1, *q[i], *P[n][1], P[n][2]) + n.encode() + b"\0" + struct.pack("<Q", 0))
            for i, n in enumerate(names)
        ]
    with open(out + "/points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", len(X)))
        [f.write(struct.pack("<Q3d3BdQ", i + 1, *X[i], *map(int, c[i]), 0.0, 0)) for i in range(len(X))]
    v = np.zeros(len(X), dtype=[("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)])
    v["p"] = X
    v["c"] = c
    with open(out + "/points3D.ply", "wb") as f:
        f.write(
            (
                "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(X)
                + "".join("property float %s\n" % s for s in ("x", "y", "z", "nx", "ny", "nz"))
                + "".join("property uchar %s\n" % s for s in ("red", "green", "blue"))
                + "end_header\n"
            ).encode()
        )
        f.write(v.tobytes())


def raw(o, E, f):
    """points for cameras that come without any: our verified matches, triangulated with the given cameras"""
    import torch
    from flashsfm import pipeline, backend as B
    from flashsfm.io import Images

    r = pipeline.run(Images(o.img, o.names).wait())
    R = torch.tensor(E[:, :, :3], device="cuda").float().contiguous()
    c = -torch.einsum("nji,nj->ni", R, torch.tensor(E[:, :, 3], device="cuda").float()).contiguous()
    it = torch.tensor([[float(np.median(f)), 0.0]], device="cuda")
    X = B.triangulate(r.tracks, R, c, it, r.ci * 0, r.pp, 16.0)
    k, ln, ca, e = B.stats(r.tracks, R, c, it, r.ci * 0, r.pp, X, 32.0)
    g = (ln >= 2) & (ca < 0.9998)
    fi = r.tracks.ptr[:-1].long()[g].cpu().numpy()
    im = r.tracks.img.cpu().numpy()[fi]
    xy = r.tracks.xy.cpu().numpy()[fi].astype(int)
    col = np.zeros((len(fi), 3), np.uint8)
    for i in np.unique(im):
        a = np.array(Image.open(f"{o.img}/{o.names[i]}").convert("RGB"))
        m = im == i
        col[m] = a[xy[m, 1].clip(0, a.shape[0] - 1), xy[m, 0].clip(0, a.shape[1] - 1)]
    return X[g].cpu().numpy(), col


for m in sys.argv[1:]:
    for key in scenes("m360") + scenes("nvs4"):
        o = load(key)
        d = f"{OUT}/models/{m}/{key}"
        out = f"{H}/results/nvs/roots/{m}/{o.scene}"
        if os.path.exists(out + "/sparse/0/points3D.ply"):
            continue
        if m == "vggtmu_ref":
            C, P, X, c = text(d + "/text")
        elif m == "vggtmu_raw":
            z = np.load(d + "/poses.npz")
            E = z["E"]
            X, c = raw(o, E, z["f"])
            w, h = Image.open(f"{o.img}/{o.names[0]}").size
            f = float(np.median(z["f"]))
            C = {1: (w, h, f, f)}
            P = {n: (E[i, :, :3], E[i, :, 3], 1) for i, n in enumerate(o.names)}
        elif os.path.exists(d + "/sparse/0/images.bin"):
            s = d + "/sparse/0"
            C = cameras(s + "/cameras.bin")
            P = {os.path.basename(n): v for n, v in read_poses(s + "/images.bin").items()}
            X, c = points(s + "/points3D.bin")
        else:
            print(m, key, "has no model")
            continue
        write(out + "/sparse/0", C, P, X, c)
        l = f"{out}/{os.path.basename(o.img)}"
        os.path.lexists(l) or os.symlink(os.path.realpath(o.img), l)
        print(m, key, len(P), "cameras", len(X), "points", flush=True)
