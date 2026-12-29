"""Train a released Gaussian Splatting method on prepared scene folders and collect PSNR / SSIM / LPIPS of the held-out photos (every 8th) and the training time.
  .venv/bin/python benchmarks/nvs_baselines/train.py instantgs <name>=<root> ... [--rep 2]      one process for all scenes, time = train_time_sec reported by InstantGS
  .venv/bin/python benchmarks/nvs_baselines/train.py 3dgs reference=data                       30,000 iterations, time = the whole training process
Results: results/nvs/<trainer>_<name>.json"""

import os, json, time, shutil, argparse, subprocess as sp, numpy as np

H = os.path.abspath(os.path.dirname(__file__) + "/../..")
IG = os.path.abspath(H + "/toolchain/igs")
GS = os.environ.get("GS3D_PKGS", H + "/toolchain/gs3d")
S = os.environ.get(
    "SCENES",
    "bicycle flowers garden stump treehill room counter kitchen bonsai tandt/train tandt/truck db/drjohnson db/playroom",
).split()
ap = argparse.ArgumentParser()
ap.add_argument("trainer")
ap.add_argument("roots", nargs="+")
ap.add_argument("--rep", type=int, default=1)
a = ap.parse_args()
for r in a.roots:
    n, root = r.split("=")
    p = f"{H}/results/nvs/{a.trainer}_{n}.json"
    D = json.load(open(p)) if os.path.exists(p) else {}

    def add(s, **e):
        D.setdefault(s, []).append(e)
        json.dump(D, open(p, "w"), indent=1)
        print(
            f"{a.trainer:10s} {n:12s} {s:14s} {e['psnr']:.2f} dB {e['ssim']:.4f} {e['lpips']:.4f}  {e['sec']:.2f} s  {e['gauss'] / 1e6:.2f}M",
            flush=True,
        )

    for k in range(a.rep):
        T = [s for s in S if len(D.get(s, [])) <= k and os.path.isdir(f"{H}/{root}/{s}")]
        f = lambda s: (
            f"{H}/{root}/{s}",
            [x for x in ("images_4", "images_2", "images") if os.path.exists(f"{H}/{root}/{s}/{x}")][0],
            f"{H}/results/nvs/out/{a.trainer}_{n}/{s}",
        )
        if not T:
            continue
        if a.trainer == "instantgs":
            c = [IG + "/bin/python", "-u", "train.py"]
            for s in T:
                d, i, o = f(s)
                shutil.rmtree(o, ignore_errors=True)
                c += [
                    "--scene",
                    "-s",
                    d,
                    "-m",
                    o,
                    "--eval",
                    "--iterations",
                    "1000",
                    "-i",
                    i,
                    *(
                        ["--compact_box_mult", "0.7", "--lambda_dssim", "1"]
                        if "tandt" in s
                        else ["--compact_box_mult", "0.25", "--lambda_dssim", "0.65"]
                    ),
                    "--metrics_only",
                    "--quiet",
                ]
            q = sp.run(c, cwd=H + "/third_party/InstantGS", capture_output=True, text=True)
            if q.returncode:
                print(q.stdout[-1500:], q.stderr[-3000:])
            for s in T:
                try:
                    m = json.load(open(f(s)[2] + "/results.json"))["ours_1000"]
                    add(
                        s,
                        psnr=float(m["PSNR"]),
                        ssim=float(m["SSIM"]),
                        lpips=float(m["LPIPS"]),
                        sec=m["train_time_sec"],
                        gauss=m["gaussian_number"],
                    )
                except (OSError, KeyError) as x:
                    print(n, s, "failed", x)
        else:
            env = {**os.environ, "PYTHONPATH": GS, "CUDA_HOME": IG, "PATH": IG + "/bin:" + os.environ["PATH"]}
            g = lambda *c: sp.run(
                [IG + "/bin/python", *map(str, c)],
                cwd=H + "/third_party/gaussian-splatting",
                env=env,
                capture_output=True,
                text=True,
            )
            for s in T:
                d, i, o = f(s)
                shutil.rmtree(o, ignore_errors=True)
                t = time.time()
                q = g(
                    "train.py",
                    "-s",
                    d,
                    "-i",
                    i,
                    "-m",
                    o,
                    "--eval",
                    "--disable_viewer",
                    "--quiet",
                    "--test_iterations",
                    -1,
                )
                t = time.time() - t
                q2 = g("render.py", "-m", o, "--skip_train", "--quiet")
                q3 = g("metrics.py", "-m", o)
                try:
                    m = json.load(open(o + "/results.json"))["ours_30000"]
                    add(
                        s,
                        psnr=m["PSNR"],
                        ssim=m["SSIM"],
                        lpips=m["LPIPS"],
                        sec=t,
                        gauss=int(
                            [
                                l
                                for l in open(o + "/point_cloud/iteration_30000/point_cloud.ply", "rb")
                                .read(400)
                                .split(b"\n")
                                if b"element vertex" in l
                            ][0].split()[-1]
                        ),
                    )
                except (OSError, KeyError, IndexError) as x:
                    print(n, s, "failed", x, q.stderr[-800:], q2.stderr[-500:], q3.stderr[-500:])
                shutil.rmtree(o + "/point_cloud/iteration_7000", ignore_errors=True)
    if D:
        v = [[np.mean([e[k] for e in x]) for k in ("psnr", "ssim", "lpips", "sec", "gauss")] for x in D.values()]
        print(f"{a.trainer} {n}: MEAN of {len(v)}", *np.round(np.mean(v, 0), 4))
