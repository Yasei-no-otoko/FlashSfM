"""Geometry check without our evaluator: COLMAP's own verified matches (8192-feature database) against our poses, plus pycolmap's model alignment."""

import sys, json, sqlite3, numpy as np, pycolmap

ours, ref, db, mp = sys.argv[1:]
M = json.load(open(mp))
A = pycolmap.Reconstruction(ours)
B = pycolmap.Reconstruction(ref)
print("exported model: %d images, %d points" % (A.num_reg_images(), len(A.points3D)))


def poses(r, name):
    return {name(i.name): (i.cam_from_world().matrix(), r.cameras[i.camera_id]) for i in r.images.values()}


PA, PB = poses(A, lambda n: M[n]), poses(B, lambda n: n)
c = sqlite3.connect(db)
nm = dict(c.execute("select image_id,name from images"))
K = {
    i: np.frombuffer(d, np.float32).reshape(r, k)[:, :2]
    for i, r, k, d in c.execute("select image_id,rows,cols,data from keypoints")
}
W = next(iter(A.cameras.values())).width


def Kc(c):
    k = c.calibration_matrix().copy()
    k[:2] *= W / c.width
    return k  # reference cameras are for the full-size photos


def F(P, a, b):
    (Ta, ca), (Tb, cb) = P[a], P[b]
    R = Tb[:, :3] @ Ta[:, :3].T
    t = Tb[:, 3] - R @ Ta[:, 3]
    x = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    return np.linalg.inv(Kc(cb)).T @ x @ R @ np.linalg.inv(Kc(ca))


E = {"ours": [], "COLMAP reference": [], "control: cameras shifted by one": []}
ks = sorted(PA)
sh = {k: PA[ks[(i + 1) % len(ks)]] for i, k in enumerate(ks)}
for pid, r, d in c.execute("select pair_id,rows,data from two_view_geometries where rows>=30"):
    j = pid % 2147483647
    i = (pid - j) // 2147483647
    m = np.frombuffer(d, np.uint32).reshape(r, 2)
    x = np.c_[K[i][m[:, 0]], np.ones(r)]
    y = np.c_[K[j][m[:, 1]], np.ones(r)]
    for k, P in zip(E, (PA, PB, sh)):
        f = F(P, nm[i], nm[j])
        l = x @ f.T
        q = y @ f
        E[k].append(np.abs((y * l).sum(1)) / np.sqrt((l[:, :2] ** 2).sum(1) + (q[:, :2] ** 2).sum(1)))
for k, v in E.items():
    v = np.concatenate(v)
    print(
        f"{k:34s} epipolar error on {len(v)} COLMAP matches: median {np.median(v):.3f} px, within 1 px {100 * (v < 1).mean():.1f}%, within 2 px {100 * (v < 2).mean():.1f}%"
    )
print(
    "focal ours",
    [round(c.focal_length_x, 1) for c in A.cameras.values()][:1],
    "reference",
    [round(c.focal_length_x, 1) for c in B.cameras.values()][:1],
    [(c.width, c.height) for c in A.cameras.values()][:1],
    [(c.width, c.height) for c in B.cameras.values()][:1],
)
