"""Render held-out views with gsplat (not InstantGS) and score against the original JPEG files."""

import sys, numpy as np, torch, gsplat
from PIL import Image

MODE, EPS = (
    (sys.argv[3], float(sys.argv[4])) if len(sys.argv) > 4 else ("antialiased", 0.1)
)  # InstantGS filters splats with variance 0.1
z = np.load(sys.argv[1])
d = lambda k: torch.tensor(z[k], device="cuda")
P = []
sh = d("sh")
print("gaussians", len(z["xyz"]), "sh", tuple(sh.shape))
if sh.shape[1] == 3 and sh.shape[2] != 3:
    sh = sh.transpose(1, 2)
for i, n in enumerate(z["names"]):
    gt = torch.tensor(np.array(Image.open(f"{sys.argv[2]}/{n}").convert("RGB")), device="cuda").float() / 255
    h, w = gt.shape[:2]
    T = torch.eye(4, device="cuda")
    R = d("R")[i]
    T[:3, :3] = R
    T[:3, 3] = -R @ d("c")[i]
    fx, fy = map(float, z["f"][i])
    K = torch.tensor([[fx, 0, w / 2], [0, fy, h / 2], [0, 0, 1.0]], device="cuda")
    x = gsplat.rasterization(
        d("xyz"),
        d("rot"),
        d("sc"),
        d("op").squeeze(-1),
        sh,
        T[None],
        K[None],
        w,
        h,
        sh_degree=int(sh.shape[1] ** 0.5) - 1,
        packed=True,
        rasterize_mode=MODE,
        eps2d=EPS,
    )[0][0].clamp(0, 1)
    P.append(float(-10 * torch.log10(((x - gt) ** 2).mean())))
    if i == 5:
        Image.fromarray((torch.cat([gt, x], 1).cpu().numpy() * 255).astype("uint8")).save(sys.argv[1][:-4] + ".png")
print("GSPLAT PSNR on %d held-out photos: mean %.2f  min %.2f  max %.2f" % (len(P), np.mean(P), min(P), max(P)))
