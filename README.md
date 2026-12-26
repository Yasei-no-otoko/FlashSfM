# FlashSfM

**From photos to camera poses in a fraction of a second, and to a trained 3D Gaussian Splatting model in about one second.**

Hao Xuan Zhang<sup>1,2</sup> · Zhengbo Zou<sup>2</sup>

<sup>1</sup> The University of British Columbia  <sup>2</sup> Columbia University

[Paper](docs/paper.pdf) · [Install](#install) · [Use](#use) · [Reproduce](#reproduce-the-paper) · [Citation](#citation) · [Acknowledgements](#acknowledgements) · [DOI: 10.5281/zenodo.25646203](https://doi.org/10.5281/zenodo.25646203)

![Cameras found for the garden scene, and quality against time](docs/teaser.png)

FlashSfM is a complete structure-from-motion pipeline in CUDA with a thin PyTorch layer: SIFT, pair selection, matching, 5-point RANSAC,
rotation averaging, position estimation and bundle adjustment. It has no learned components and needs no COLMAP.
[InstantGS](https://github.com/jonggul2/InstantGS) is included as a submodule and trains the Gaussians in the same process, without
intermediate files.

![Reconstructions with their cameras in red](docs/cameras.jpg)

## Results
One desktop (RTX 4090, Ryzen 7 5800X), the same two settings for every scene. Times are means per scene in a running process, after one
warm-up run.

**Photos to Gaussians**, 13 scenes of Mip-NeRF 360, Tanks and Temples and Deep Blending. Every 8th photo is held out.

<!-- VIEWS -->
|  | cameras | training | total | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|---|
| **Ours, `fastest`** | 0.35 s | 0.61 s | **0.96 s** | 26.87 | 0.828 | 0.233 |
| **Ours, `fine`** | 0.61 s | 1.28 s | **1.90 s** | 27.41 | 0.843 | 0.210 |
| Reference poses + InstantGS | not counted | 0.84 s |  | 27.18 | 0.841 | 0.215 |
| GLOMAP + InstantGS | 348 s | 0.84 s | 349 s | 26.86 | 0.833 | 0.224 |
| FastMap + InstantGS | 254 s | 0.67 s | 255 s | 24.21 | 0.768 | 0.307 |
| InstantSfM + InstantGS | 330 s | 0.84 s | 330 s | 26.10 | 0.816 | 0.240 |
| VGGT-μ, refined + InstantGS | 58.7 s | 0.84 s | 59.5 s | 26.00 | 0.831 | 0.232 |
| VGGT-μ + InstantGS | 3.55 s | 0.60 s | 4.15 s | 19.86 | 0.538 | 0.499 |
<!-- /VIEWS -->

![Held-out views rendered after training on the cameras of each method](docs/views.jpg)

For each scene the picture shows the held-out view with the median PSNR over the methods, so none was picked by hand.

`fine` trains for longer and from more points than InstantGS with the reference poses. With identical training, our poses give 27.03 dB and
the reference poses 27.18 dB.

**Photos to camera poses**, pose accuracy as AUC at 1° / 5° in % (higher is better), intrinsics unknown. Times start at the photo files. For
Tanks and Temples we use the feature databases published with FastMap, so only the solver time is known there; ours includes features and
matching.

<!-- POSES -->
|  | Mip-NeRF 360 (9) | time | Tanks and Temples (21) | solver time | ETH3D (25) | time |
|---|---|---|---|---|---|---|
| **Ours, `fastest`** | 88.2 / 97.5 | 0.43 s | 77.0 / 89.9 | 0.64 s | 70.2 / 83.6 | 0.19 s |
| **Ours, `fine`** | 90.0 / 98.0 | 0.66 s | 82.4 / 92.8 | 1.02 s | 76.6 / 89.8 | 0.22 s |
| GLOMAP | 94.4 / 98.9 | 331 s | 81.8 / 86.8 | 405 s | 70.5 / 82.7 | 31.0 s |
| FastMap | 88.8 / 97.7 | 226 s | 52.7 / 78.7 | 41.0 s | 38.2 / 64.0 | 33.9 s |
| InstantSfM | 83.3 / 92.3 | 295 s | 72.7 / 82.2 | 328 s | 32.8 / 51.8 | 37.8 s |
| VGGT-μ, refined | 82.0 / 94.6 | 55.1 s | 11.2 / 56.2 | 83.8 s (total) | 81.2 / 94.8 | 9.50 s |
| VGGT-μ | 3.8 / 55.4 | 3.80 s | 12.3 / 63.9 | 1.01 s | 8.7 / 48.0 | 2.25 s |
<!-- /POSES -->

FlashSfM is not the most accurate method everywhere: GLOMAP is more precise at 1° on 17 of the 21 Tanks and Temples scenes and on all of
Mip-NeRF 360, and refined VGGT-μ is better on ETH3D. VGGT-μ has no lens distortion model, which costs it accuracy on Tanks and Temples, where
the photos are not undistorted. InstantSfM (crash) and refined VGGT-μ (out of memory) gave no result on Courthouse, which counts as 0. The
[paper](docs/paper.pdf) has the full comparison.

## Install
You need Linux, an NVIDIA GPU (RTX 30-series or newer, tested on an RTX 4090 with 24 GB), driver 575 or newer, `git`, `curl`, `g++`,
[uv](https://docs.astral.sh/uv/) and about 20 GB of disk space.

**1. Get the code**, including InstantGS:

    git clone --recursive https://github.com/harryzhangzhx/FlashSfM.git
    cd FlashSfM

**2. Install.** Everything goes into this folder; nothing on the system is changed, and no system CUDA is needed:

    setup/install.sh

For another GPU than an RTX 40-series card, set its architecture, e.g. `CUDA_ARCH=sm_86 setup/install.sh` for the RTX 30-series. Only the
RTX 4090 has been tested.

**3. Check it** with your own photos (undistorted, taken with one camera) or a video:

    toolchain/igs/bin/python try_it.py

| installed into | |
|---|---|
| `third_party/InstantGS` | the Gaussian trainer, unmodified, at the version we tested |
| `toolchain/igs` | Python environment with InstantGS compiled in; runs everything from photos to Gaussians |
| `toolchain/cuda` | CUDA compiler for our library |
| `.venv` | Python environment for videos and benchmarks |

## Use
Your own photos or video, with a stopwatch; the results are saved as a `.ply` model and a COLMAP-format camera model:

    toolchain/igs/bin/python try_it.py                # --fine for better quality

One folder of photos:

    toolchain/igs/bin/python raw2gs.py path/to/photos --setting fastest --runs 3 --out results/my_scene

Only the cameras, from Python:

```python
from flashsfm import pipeline
from flashsfm.export import write_colmap
from flashsfm.io import Images

photos = Images("path/to/photos")
r = pipeline.run(photos)                                    # undistorted photos, focal length unknown
r = pipeline.run(photos, opt_k=True, aspect=False)          # photos straight from a camera: also estimates radial distortion
r = pipeline.run(photos, K=8192, KM=4096)                   # the 'fine' setting
r.R, r.c, r.fxy, r.X, r.reg                                 # rotations, centres, focal lengths, points, which photos were placed
write_colmap(r, "sparse/0")
```

Internet photo collections, where every photo has its own camera, use `flashsfm.many.run`. All settings are in `CFG` in `flashsfm/pipeline.py`.

`python tools/render_cameras.py path/to/photos out.png` (with `toolchain/igs/bin/python`) draws a reconstruction with its cameras, as in the picture above.

`.ply` files are in InstantGS's compressed format; use its viewer.

## Reproduce the paper
Download the data (about 3 GB for view synthesis, about 150 GB for all SfM datasets):

    .venv/bin/python tools/download_data.py data
    benchmarks/sfm/download.sh                        # needs 7z; or only: download.sh eth3d

Our own results need nothing else:

    toolchain/igs/bin/python benchmarks/end_to_end.py fastest fine                       # view synthesis, 13 scenes, about 5 minutes
    .venv/bin/python benchmarks/sfm/ours.py fastest,fine m360 eth3d_known eth3d tnt      # camera poses

Install the methods we compare with (each in its own environment, about 40 GB together):

    benchmarks/rivals/install_instantsfm.sh           # also installs COLMAP 4.2, which contains GLOMAP
    benchmarks/rivals/install_fastmap.sh
    benchmarks/rivals/install_vggtmu.sh
    benchmarks/rivals/install_3dgs.sh                 # optional, the original 3DGS

Then `benchmarks/reproduce.sh` runs the experiments and rebuilds the tables of this page. It takes about a day, nearly all of it for the
compared methods, and continues where it stopped if it is interrupted.

## Layout
| | |
|---|---|
| `csrc/`, `flashsfm/` | the SfM library: CUDA kernels and the Python pipeline |
| `raw2gs.py`, `try_it.py` | photos to Gaussians; interactive version |
| `tools/` | dataset download, video to frames, lens correction, pictures and videos of the results |
| `benchmarks/` | all experiments; `sfm/` camera poses, `nvs_rivals/` view synthesis, `rivals/` installation of the compared methods |
| `verify/` | checks that do not rely on our own evaluation code: anonymized photo copies, outside wall clock, COLMAP's matches, a second renderer |
| `docs/` | the paper and the pictures of this page |

## Citation
```bibtex
@misc{zhang2026flashsfm,
  title  = {Subsecond Structure from Motion: From Photos to Trained Gaussians in About One Second},
  author = {Zhang, Hao Xuan and Zou, Zhengbo},
  year   = {2026},
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.25646203},
  howpublished = {\url{https://github.com/harryzhangzhx/FlashSfM}}
}
```
If you train Gaussians with it, please also cite [InstantGS](https://github.com/jonggul2/InstantGS).

## Acknowledgements
This project is inspired by [InstantGS](https://github.com/jonggul2/InstantGS) and [InstantSfM](https://github.com/cre185/InstantSfM).
We also thank the authors of [COLMAP](https://github.com/colmap/colmap), [GLOMAP](https://github.com/colmap/glomap),
[FastMap](https://github.com/pals-ttic/fastmap), [VGGT-μ](https://github.com/davnords/VGGT-Mu) and
[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), and of the datasets we use.

## Licence
FlashSfM is released under the [Apache License 2.0](LICENSE). InstantGS (also Apache 2.0) and the compared methods keep their own licences. InstantSfM (CC BY-NC 4.0) and the original 3D Gaussian Splatting code
are restricted to non-commercial use; they are only downloaded if you install them for the comparison.
