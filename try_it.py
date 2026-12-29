#!/usr/bin/env python
"""Time it yourself.   toolchain/igs/bin/python try_it.py            (--fine: more features and longer training, about 1 s slower)
Give it a photo folder or a video, press Enter, and use your own stopwatch. The clock runs from reading the first
photo until the trained 3D model is in normal memory. Nothing is saved or reused between runs: change, delete or swap photos and see."""

import time

t_launch = time.time()
import os, sys, subprocess, io, contextlib

H = os.path.dirname(os.path.abspath(__file__))
os.chdir(H)
sys.path.insert(0, H)
import numpy as np, torch, raw2gs
from PIL import Image
from flashsfm.export import write_colmap, point_colors
from tools.render_cameras import four_views

SETTING = "fine" if "--fine" in sys.argv else "fastest"
args, SFM, INIT = raw2gs.preset(SETTING)
FPS = "2"
OUT = "results/try_it"
os.makedirs(OUT, exist_ok=True)
print(
    f"Python + libraries loaded in {time.time() - t_launch:.2f} s. The GPU has not been used yet, so the first run is a cold one.\n"
)


def train(folder):  # everything that is timed happens in here
    with contextlib.redirect_stdout(io.StringIO()):
        g, r, T, _ = raw2gs.run(folder, args, False, SFM, init=INIT)
    model = [p.detach().cpu() for p in (g.get_xyz, g.get_opacity, g.get_scaling, g.get_rotation, g.get_features)]
    return g, r, T, model


def preview(
    folder, g, r, path, n=3
):  # not timed: real photo (left) next to the 3D model seen from the same spot (right)
    from instantgs import image_ops
    from scene.cameras import CameraMetadata

    ok = np.where(r.reg)[0]
    ids = [int(ok[int(len(ok) * (k + 0.5) / n)]) for k in range(n)]
    R = r.R.cpu().numpy().astype(float)
    c = r.c.cpu().numpy().astype(float)
    t = -np.einsum("nij,nj->ni", R, c)
    f = r.fxy[r.ci.long()].cpu().numpy()
    Rt = R.transpose(0, 2, 1).copy()
    sz = r.size
    info = [
        CameraMetadata(
            2 * np.arctan(sz[i, 1] / 2 / f[i, 1]),
            2 * np.arctan(sz[i, 0] / 2 / f[i, 0]),
            "",
            str(i),
            int(sz[i, 0]),
            int(sz[i, 1]),
        )
        for i in range(len(R))
    ]
    W, Hh = sz[ids].max(0)
    st = np.zeros((n, Hh, W, 3), np.uint8)
    for k, i in enumerate(ids):
        a = np.array(Image.open(f"{folder}/{r.names[i]}").convert("RGB"))
        st[k, : a.shape[0], : a.shape[1]] = a

    class S:
        pass

    s = S()
    s.gaussians = g
    s.background = torch.zeros(3, device="cuda")
    s.cameras_extent = 1.0
    v = (
        raw2gs.Views(Rt, t, info, ids)
        .attach(
            torch.tensor(st, device="cuda").permute(0, 3, 1, 2).contiguous(),
            raw2gs.camera_upload.upload_camera_transforms(Rt[ids], t[ids]),
            ids,
            sz,
        )
        .cameras
    )
    rows = []
    with torch.no_grad():
        for p, cam in zip(raw2gs.prepare_render_state(s, args.compact_box_mult).render_byte_images(v), v):
            x, y = image_ops.metric_image_pair(p, cam.original_image)
            rows.append(torch.cat([y.squeeze(), x.squeeze()], 2))
    Image.fromarray((torch.cat(rows, 1).clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()).save(path)


def show(path):  # open a picture in the default image viewer, if there is a screen
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        try:
            subprocess.Popen(
                ["xdg-open", os.path.abspath(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            pass


folder, n = "data/garden/images_4", 0
while True:
    try:
        a = input(f"Photo folder or video [Enter = {folder}, q = quit]: ").strip().strip("'\"")
    except EOFError:
        break
    if a.lower() == "q":
        break
    a = os.path.expanduser(a) or folder
    if os.path.isfile(a):
        d = f"{OUT}/" + os.path.splitext(os.path.basename(a))[0]
        print("Preparing the video (separate program, not part of the timing):", flush=True)
        if subprocess.run([sys.executable, "tools/prepare_video.py", a, d, FPS]).returncode:
            print("  could not prepare that video\n")
            continue
        a = d
    if not os.path.isdir(a):
        print("  not found\n")
        continue
    from flashsfm.io import list_images

    N = len(list_images(a))
    if N < 10:
        print(f"  only {N} photos directly in that folder; it needs a set of overlapping photos of one place\n")
        continue
    folder = a
    try:
        input(f"{N} photos. Get your stopwatch ready and press Enter to START... ")
    except EOFError:
        pass
    print(f"  START  {time.strftime('%H:%M:%S')}", flush=True)
    t = time.time()
    try:
        g, r, T, model = train(folder)
    except Exception as e:
        print(f"  failed: {type(e).__name__}: {str(e)[:200]}\n")
        continue
    dt = time.time() - t
    n += 1
    print(
        f"\a  DONE   {time.strftime('%H:%M:%S')}   >>> {dt:.2f} seconds <<<"
        + ("   (first run, cold GPU)" if n == 1 else "")
    )
    print(
        f"     cameras {T['load+sfm']:.2f} s | 3D model {T['gs setup'] + T['gs train']:.2f} s | {int(r.reg.sum())} of {N} photos placed | {len(model[0]):,} Gaussians"
    )
    p = f"{OUT}/" + time.strftime("%Y%m%d_%H%M%S")
    os.makedirs(p)
    g.save_ply(p + "/scene.ply")
    write_colmap(
        r, p + "/sparse/0", point_colors(r, lambda i: np.array(Image.open(f"{folder}/{r.names[i]}").convert("RGB")))
    )
    four_views(r, g, p + "/cameras.png")
    show(p + "/cameras.png")
    preview(folder, g, r, p + "/preview.png")
    print(
        f"     saved in {p}/: scene.ply (3D model), sparse/0 (cameras, COLMAP format), cameras.png (the solved cameras in red, from four sides), preview.png (left: your photo, right: the 3D model)\n"
    )
