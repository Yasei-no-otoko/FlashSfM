# Static 3DGS demonstration trained from FlashSfM poses (research only)

The FlashSfM Vulkan/HIP work had previously benchmarked camera pose
estimation, dense seeding and standalone kernels, but did not save an
InstantGS trained Gaussian checkpoint. This experiment makes a genuine
trained static 3DGS demonstration from a reconstructed benchmark scene.
It is **not** a Vulkan port of InstantGS training or a reproduction of
the paper's reported full training performance.

## Pipeline

- Bicycle in the official Mip-NeRF360 benchmark image set, with 194 images.
- FlashSfM upstream HIP SIFT/geometry with native Vulkan cooperative
  matching; estimated pinhole intrinsics and camera poses, no ground
  truth camera poses used to initialize training.
- Original ROCm/HIP dense seed kernel with target 100k verified dense
  samples and sparse tracks. Train-view-only colors: sparse points
  recolored from a training observation, dense seeding uses training views.
- Independent PyTorch ROCm static Gaussian optimizer with native
  differentiable HIP SceneHarbour rasterizer (requires separately built
  rdna_train_raster.dll from SceneHarbour-Flash4DGS-Clean).
- Photometric optimization of positions, anisotropic scale, quaternion
  orientation, DC color and opacity with a fixed population, not
  InstantGS' adaptive densification or full SH training.
- All 194 images were involved in SfM geometry; every eighth registered
  frame was excluded from dense photometric sampling and training:
  169 train and 25 holdout. The holdout is not an independent
  reconstruction test because the geometry/poses used all images.
  Best step selected on a training subset, not the holdout images.

## Verified on Radeon 8060S (2027-01-02 JST)

Adrenalin 26.12.1 / 32.0.32031.5009, Vulkan SDK 1.4.370.0, PyTorch
2.17.0a0+rocm10.4.0a20261220, HIP 7.19.26504. The 100-step smoke first
completed; the 1400-step independent run then completed under GPU
exclusive use. CPU projection/covariance gradient and camera/PLY
convention tests pass (2/2).

| Run | Gaussian count | Width | Steps | Initial holdout PSNR | Final holdout PSNR | Training stage |
|---|---:|---:|---:|---:|---:|---:|
| Smoke | 20,000 | 384 | 100 | 15.7314 dB | 17.5988 dB | 1.597 s |
| Full demo | 106,049 | 768 | 1400 | 14.9129 dB | 21.4399 dB | 29.183 s |

The full demo's 25 held-out photo mean PSNR improves 6.5270 dB
over its own initial seed; training probe 17.8747 dB. Registered 194/194.
Model selection chose 1400 steps. File-to-pose elapsed 4.7955 s and dense
preparation 1.1337 s in this separate one-off RGB pipeline (includes
cold start, RGB decode and synchronization). These differ from the
warmup+five-run pose-only benchmark and must not replace it. Full
paper InstantGS training quality/time not claimed.

The local result is a standard 3DGS binary little-endian Gaussian PLY,
106,049 vertices, 17 float properties (DC/log-scale/opacity logit/WXYZ);
all values finite, all quaternion norms within 2e-7 of 1. Includes
194 estimated camera transforms:
- cameras.json: OpenCV camera-to-world, arrays, right/down/forward,
  position, rotation, fx/fy/cx/cy, width/height, train/test split.
- transforms.json: OpenGL camera-to-world, right/up/back.
- Both use the exact Gaussian scene normalization.
Camera rotation determinants lie within 4.5e-7 of 1.
The model (7,211,748 bytes), cameras and heldout previews remain local.
No images, camera files, derived checkpoints, or trained model are
included in public Git. Public metrics contain aggregate numerical
results only; local files are for non-commercial research.

## Reproduction

Prerequisites: existing FlashSfM Windows ROCm 10.4 native library and
Vulkan SDK build, the local paper data, independently built
SceneHarbour native HIP raster library. Use the same conservative memory
policy and driver guard from README_MEMORY_ADAPTIVE_VULKAN; do not run
alongside another GPU job. Existing directory local/ is Git-ignored.
In the verified ROCm environment, with FLASHSFM_MEMORY_GPU_EXCLUSIVE=YES,
FLASHSFM_HIP_RUNTIME and FLASHSFM_LIB configured:

    python vulkan/test_static_demo_cpu.py
    python vulkan/train_static_demo.py --scene bicycle --setting fastest --steps 1400 --width 768 --dense 100000 --max-points 150000 --out local/bicycle_static_demo --raster-repo PATH_TO_SCENEHARBOUR_NATIVE_HIP_RASTER

Output must be new and under local/; source images are never copied.
As with upstream dataset use, obtain appropriate licenses before any
commercial or public model/visual distribution.
