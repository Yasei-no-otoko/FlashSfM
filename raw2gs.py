#!/usr/bin/env python
"""Raw JPEG folder -> camera poses -> trained 3D Gaussians, in one process, nothing written to disk in between.
toolchain/igs/bin/python raw2gs.py data/garden/images_4 [--setting fastest|fine] [--eval] [--runs 3] [--out model_dir]"""

import sys, os, time, argparse, random, contextlib

H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H, H + "/third_party/InstantGS"]
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
from flashsfm.io import RGBImages
from flashsfm import pipeline
from arguments import add_scene_arguments, add_training_arguments
from arguments.schedule import training_schedule
from scene.gaussian_model import GaussianModel
from scene.cameras import CameraSet, CameraMetadata, Camera
from utils.graphics_utils import BasicPointCloud
from instantgs import camera_upload, prepare_training_state, prepare_render_state, device as igs_device


def quick(a, n=100000):
    """shorter training that starts from many verified dense points instead of the sparse SfM ones (idea from EDGS); use with it=0.65. Returns the init function for run()"""
    from flashsfm import dense

    a.densify_grad_abs_threshold = 0.0006
    a.sh_degree_iterations = [40, 100, 180]
    return lambda im, r, train: dense.points(im, r, train, n)


def gs_args(preset, it):
    p = argparse.ArgumentParser()
    add_scene_arguments(p, training=True)
    add_training_arguments(p)
    a = p.parse_args(
        ["--compact_box_mult", "0.7", "--lambda_dssim", "1"]
        if preset == "tandt"
        else ["--compact_box_mult", "0.25", "--lambda_dssim", "0.65"]
    )
    if it != 1:  # compress the whole schedule, keep its shape
        r = lambda x: max(1, int(round(x * it)))
        for k in (
            "iterations",
            "densification_interval",
            "densify_from_iter",
            "densify_until_iter",
            "structure_densification_interval",
            "opacity_reset_after_structure_densify",
            "opacity_entropy_window",
            "freq_stats_interval",
        ):
            setattr(a, k, r(getattr(a, k)))
        for k in ("sh_degree_iterations", "res_downscale_until_iter", "batch_size_until_iter", "prune_iterations"):
            setattr(a, k, [r(x) for x in getattr(a, k)])
    return a


# name: (length of the training schedule, dense starting points or 0 = sparse SfM points, SfM options). The same for every scene.
PRESETS = dict(fastest=(0.65, 100000, {}), fine=(1.5, 100000, dict(K=8192, KM=4096, KW=8192)))


def preset(name, kind="360"):
    """name from PRESETS, or 'schedule:points[:K:KM]' -> InstantGS arguments, SfM options, init function: the three things run() needs"""
    if name in PRESETS:
        it, n, sfm = PRESETS[name]
    else:
        v = name.split(":")
        it, n, sfm = float(v[0]), int(v[1]), dict(K=int(v[2]), KM=int(v[3])) if len(v) > 2 else {}
    a = gs_args(kind, it)
    return a, dict(sfm), quick(a, n) if n else None


class Views(CameraSet):
    """InstantGS camera set whose pixels are already on the GPU"""

    def attach(s, stack, tf, rows, size, schedule=None):
        s.stacked_transforms, poses = tf
        s.cameras = [
            Camera(
                u,
                s.info[i].image_name,
                poses[u],
                float(np.tan(s.info[i].fov_x / 2)),
                float(np.tan(s.info[i].fov_y / 2)),
                stack,
                stack[u],
                u,
            )
            for u, i in enumerate(s.indices)
        ]
        s.resolution_cameras = [s.cameras]
        if schedule is None:
            return s
        for level in camera_upload.downscale_camera_images(
            [(c.image_stack, c.image_index) for c in s.cameras], tuple(x for x, _ in schedule.resolution_schedule)
        ):
            s.resolution_cameras.append(
                [
                    Camera(
                        c.uid,
                        c.image_name,
                        (c.world_view_transform, c.camera_center, c.view_rotation),
                        c.tanfovx,
                        c.tanfovy,
                        *im,
                    )
                    for c, im in zip(s.cameras, level)
                ]
            )
        return s


def run(folder, a, evaluate=False, sfm={}, sync=False, init=None, renders=None):
    """renders: dict that receives the rendered held-out photos by name. init(images, sfm_result, train_rows) -> (points, colours in 0..1) replaces the sparse starting points"""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    igs_device.reset_rasterizer_state()
    torch.cuda.synchronize()
    T = {}
    t0 = tl = time.perf_counter()

    def lap(k):
        nonlocal tl
        torch.cuda.synchronize()
        t = time.perf_counter()
        T[k] = t - tl
        tl = t

    im = RGBImages(folder)
    r = pipeline.run(im, **{**sfm, "sync": sync})
    lap("load+sfm")
    N = len(im.names)
    R = r.R.cpu().numpy().astype(np.float64)
    c = r.c.cpu().numpy().astype(np.float64)
    t = -np.einsum("nij,nj->ni", R, c)
    f = r.fxy[r.ci.long()].cpu().numpy()
    first = r.tracks.ptr[:-1].long()
    xy = r.tracks.xy[first].long()
    fi = r.tracks.img[first].long()
    col = im.rgb[fi, :, xy[:, 1].clamp(0, im.H - 1), xy[:, 0].clamp(0, im.W - 1)].float() / 255
    rows = [i for i in range(N) if r.reg[i]]
    info = [
        CameraMetadata(
            2 * np.arctan(im.size[i, 1] / 2 / f[i, 1]),
            2 * np.arctan(im.size[i, 0] / 2 / f[i, 0]),
            im.paths[i],
            os.path.splitext(im.names[i])[0],
            int(im.size[i, 0]),
            int(im.size[i, 1]),
        )
        for i in range(N)
    ]
    test = [i for i in rows if i % 8 == 0] if evaluate else []
    train = [i for i in rows if i % 8] if evaluate else rows  # split by file, so an unregistered photo cannot shift it
    Rt = R.transpose(0, 2, 1).copy()
    sch = training_schedule(a)
    random.shuffle(train)

    class S:
        pass

    s = S()
    s.gaussians = g = GaussianModel()
    s.bg_color = (0, 0, 0)
    s.background = torch.zeros(3, device="cuda")
    cc = c[train]
    s.cameras_extent = float(np.linalg.norm(cc - cc.mean(0), axis=1).max() * 1.1)
    pts = r.X.cpu().numpy()
    col = col.cpu().numpy()
    if init:
        pts, col = init(im, r, train)
    g.create_from_pcd(BasicPointCloud(pts, col), s.cameras_extent, a.pcd_init_opacity)
    g.setup_training(a, sch, pts, a.initial_capacity)
    mk = lambda idx, sc: Views(Rt, t, info, idx).attach(
        im.rgb[torch.tensor(idx, device="cuda")],
        camera_upload.upload_camera_transforms(Rt[idx], t[idx]),
        idx,
        im.size,
        sc,
    )
    s.train_cameras = mk(train, sch)
    st = prepare_training_state(s, a, sch)
    lap("gs setup")
    for i in range(1, a.iterations):
        st.train_step(i)
        if i in sch.density_iterations:
            st.densify_and_prune(i)
    st.finalize_training()
    lap("gs train")
    T["TOTAL"] = time.perf_counter() - t0
    T["n_gauss"] = g.get_xyz.shape[0]
    st.release_buffers()
    g.release_training_storage()
    s.train_cameras = None
    m = None
    if evaluate:
        from instantgs import image_ops
        from utils.loss_utils import ssim
        from utils.image_utils import psnr, load_lpips

        v = mk(test, None).cameras
        rs = prepare_render_state(s, a.compact_box_mult)
        P, Q, L = [], [], []
        lpips = load_lpips()
        with torch.no_grad():
            for k in range(0, len(v), 8):
                for p, c_ in zip(rs.render_byte_images(v[k : k + 8]), v[k : k + 8]):
                    if renders is not None:
                        renders[c_.image_name] = p.cpu().numpy()
                    x, y = image_ops.metric_image_pair(p, c_.original_image)
                    P.append(psnr(x, y).mean().item())
                    Q.append(ssim(x, y).mean().item())
                    L.append(lpips(x, y).mean().item())
        m = (np.mean(P), np.mean(Q), np.mean(L))
    return g, r, T, m


def main():
    ap = argparse.ArgumentParser(description="Photo folder -> camera poses -> trained 3D Gaussians")
    ap.add_argument("folder")
    ap.add_argument(
        "--setting",
        choices=list(PRESETS),
        default="fine",
        help="fastest: about 1 s, fine: about 2 s and better quality",
    )
    ap.add_argument("--eval", action="store_true", help="hold out every 8th photo and report PSNR, SSIM and LPIPS")
    ap.add_argument("--runs", type=int, default=1, help="repeat; the first run also pays for starting up the GPU")
    ap.add_argument("--out", help="save the Gaussians and a COLMAP model here")
    o = ap.parse_args()
    a, sfm, init = preset(o.setting)
    for k in range(o.runs):
        with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
            g, r, T, m = run(o.folder, a, o.eval, sfm, init=init)
        print(
            f"run {k + 1}: photos + cameras {T['load+sfm']:.2f} s, setup {T['gs setup']:.2f} s, training {T['gs train']:.2f} s, total {T['TOTAL']:.2f} s | {int(r.reg.sum())} of {len(r.reg)} photos placed, {T['n_gauss'] / 1e6:.2f} M Gaussians"
            + (f" | PSNR {m[0]:.2f} SSIM {m[1]:.4f} LPIPS {m[2]:.4f}" if m else ""),
            flush=True,
        )
    if o.out:
        from flashsfm.export import write_colmap

        g.save_ply(f"{o.out}/point_cloud/iteration_{a.iterations}/point_cloud.ply")
        write_colmap(r, o.out + "/sparse/0")
        print("saved to", o.out)


if __name__ == "__main__":
    main()
