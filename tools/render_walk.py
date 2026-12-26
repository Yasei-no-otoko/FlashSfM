"""Smoothed replay of the capture path: render_walk.py <dump.npz> <out.mp4> <input fps>
Dump: verify/train.py format plus idx = frame numbers"""

import sys, numpy as np, torch, gsplat, imageio_ffmpeg
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

z = np.load(sys.argv[1])
out = sys.argv[2]
ifps = float(sys.argv[3])
W, H = 1920, 1080
g = lambda k: torch.tensor(z[k], device="cuda")
X, Q, S, O, SH = g("xyz"), g("rot"), g("sc"), g("op").squeeze(-1), g("sh")
f = float(np.median(z["f"]))
t = z["idx"] / ifps
T = np.arange(t[0], t[-1], 1 / 30)
sg = 12
C = gaussian_filter1d(np.stack([np.interp(T, t, z["c"][:, i]) for i in range(3)], 1), sg, axis=0)
q = Slerp(t, Rotation.from_matrix(z["R"].astype(float)))(T).as_quat()
for i in range(1, len(q)):
    q[i] *= np.sign(q[i] @ q[i - 1])
Rm = Rotation.from_quat(gaussian_filter1d(q, sg, axis=0)).as_matrix()
K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]], device="cuda").float()
w = imageio_ffmpeg.write_frames(
    out, (W, H), fps=30, macro_block_size=1, codec="libx264", output_params=["-crf", "19", "-movflags", "+faststart"]
)
w.send(None)
keep = []
for i in range(len(T)):
    M = np.eye(4)
    M[:3, :3] = Rm[i]
    M[:3, 3] = -Rm[i] @ C[i]
    x = gsplat.rasterization(
        X,
        Q,
        S,
        O,
        SH,
        torch.tensor(M, device="cuda").float()[None],
        K[None],
        W,
        H,
        sh_degree=3,
        packed=True,
        rasterize_mode="antialiased",
        eps2d=0.1,
    )[0][0].clamp(0, 1)
    x = (x * 255).round().byte().cpu().numpy()
    w.send(x.tobytes())
    if i % (len(T) // 9) == len(T) // 18 and len(keep) < 9:
        keep.append(x[::2, ::2])
w.close()
Image.fromarray(np.concatenate([np.concatenate(keep[j : j + 3], 1) for j in (0, 3, 6)])).save(out[:-4] + "_sheet.png")
print("frames", len(T))
