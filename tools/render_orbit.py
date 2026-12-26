"""Orbit video from a dump made by verify/train.py: render_orbit.py <dump.npz> <out.mp4> [seconds]"""

import sys, numpy as np, torch, gsplat, imageio_ffmpeg
from PIL import Image

z = np.load(sys.argv[1])
out = sys.argv[2]
sec = float(sys.argv[3]) if len(sys.argv) > 3 else 12
fps = 30
n = int(sec * fps)
W, H = 1920, 1080
R, c = z["R"].astype(float), z["c"].astype(float)
d = R[:, 2]
up = -R[:, 1].mean(0)
up /= np.linalg.norm(up)
P = np.eye(3)[None] - d[:, :, None] * d[:, None, :]
look = np.linalg.solve(P.sum(0), np.einsum("nij,nj->i", P, c))  # point all cameras look at
u = np.cross(up, [1.0, 0, 0])
u /= np.linalg.norm(u)
v = np.cross(up, u)
q = c - look
h = q @ up
pu, pv = q @ u, q @ v
rad = np.median(np.hypot(pu, pv))
a0 = np.arctan2(pv[0], pu[0])
f = float(np.median(z["f"])) * H / float(np.median(z["size"][:, 1]))
g = lambda k: torch.tensor(z[k], device="cuda")
X, Q, S, O, SH = g("xyz"), g("rot"), g("sc"), g("op").squeeze(-1), g("sh")
K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]], device="cuda").float()
wr = imageio_ffmpeg.write_frames(
    out, (W, H), fps=fps, macro_block_size=1, codec="libx264", output_params=["-crf", "18", "-movflags", "+faststart"]
)
wr.send(None)
keep = []
for i in range(n):
    a = a0 + 2 * np.pi * i / n
    e = look + 0.95 * rad * (np.cos(a) * u + np.sin(a) * v) + up * (np.median(h) + 0.12 * rad * np.sin(2 * a))
    fw = look - e
    fw /= np.linalg.norm(fw)
    r = np.cross(fw, up)
    r /= np.linalg.norm(r)
    Rc = np.stack([r, np.cross(fw, r), fw])
    T = np.eye(4)
    T[:3, :3] = Rc
    T[:3, 3] = -Rc @ e
    x = gsplat.rasterization(
        X,
        Q,
        S,
        O,
        SH,
        torch.tensor(T, device="cuda").float()[None],
        K[None],
        W,
        H,
        sh_degree=3,
        packed=True,
        rasterize_mode="antialiased",
        eps2d=0.1,
    )[0][0].clamp(0, 1)
    x = (x * 255).round().byte().cpu().numpy()
    wr.send(x.tobytes())
    if i % (n // 6) == 0 and len(keep) < 6:
        keep.append(x[::2, ::2])
    if i == 0:
        Image.fromarray(x).save(out[:-4] + ".png")
wr.close()
Image.fromarray(np.concatenate([np.concatenate(keep[:3], 1), np.concatenate(keep[3:], 1)])).save(
    out[:-4] + "_sheet.png"
)
print("frames", n, "radius", rad, "heights", h.min(), np.median(h), h.max())
