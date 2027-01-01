# Vulkan backend (Windows / AMD RDNA 3.5) — milestone 2

This branch starts an incremental port of upstream FlashSfM eefa597 (Apache-2.0).
See the original LICENSE, NOTICE, and paper https://arxiv.org/abs/2612.45186.
Pinned InstantGS e2a14b9 is Apache-2.0 as well. Benchmark datasets and optional
comparison methods retain their own terms. No dataset images, camera or
trained-model assets are included here; use publicly distributed benchmark
datasets only for the permitted evaluation.

## Status
- Native Vulkan compute descriptor matching (similarity, top-two/ratio test,
  column conflict resolution) derived from csrc/match.cu.
- FP16 similarity rounded explicitly to nearest-even with integer arithmetic.
  GLSL packHalf2x16 rounding and native acos on the tested driver did not preserve all matches; explicit rounding and accurate half-angle series repair the vote gate.
- The upstream batched RootSIFT blur, DoG detection, histogram selection, and orientation/descriptor kernels now run in native Vulkan.
- The full two-view geometry, bundle adjustment,
  dense initialization, and InstantGS trainer are **not Vulkan-ported yet**.
  This milestone is not a paper-level end-to-end reproduction.
- Host-visible cached output, many-pair dispatch and resident descriptor staging are available. Single-pair dispatch remains for parity tests.
  Upstream dispatch uses resident tensors and batch processing.

## Build and test
On MS-S1 Max with the official LunarG Vulkan SDK 1.4.370.0 and MSVC:
```powershell
$env:VULKAN_SDK = 'C:\VulkanSDK\1.4.370.0'
$env:Path = "$env:VULKAN_SDK\Bin;$env:Path"
cmake -S vulkan -B build/vulkan -G 'Visual Studio 17 2022' -A x64
cmake --build build/vulkan --config Release
& "$env:VULKAN_SDK\Bin\spirv-val.exe" --target-env vulkan1.2 build/vulkan/match.spv
python vulkan/benchmark_match.py --runs 5
# Optional paper input images; OpenCV feature extractor is diagnostic only:
python vulkan/benchmark_match.py --scene data/bicycle/images_4 --runs 5
```
The Python test requires NumPy and (only for the optional real-image test)
OpenCV. It compares the exact set of untruncated matches and votes against a
CPU reference using half-rounded similarities and original packed conflict
semantics. Vulkan timings include GPU timestamp and host wall clock. A single
image pair with OpenCV descriptors is not comparable to the paper's full-scene
RTX 4090 batch timing. Upstream's fastest/fine total time on its 13-scene
benchmark is 0.95/1.81 s (including the InstantGS trainer).

## Hardware
AMD Radeon 8060S (Ryzen AI Max+ 395); driver Adrenalin 26.11.2, SDK 1.4.370.0.
Do not publish a comparative throughput claim before complete stage parity,
same settings, exact scene names, five warm repetitions and held-out
PSNR/SSIM/LPIPS or relative-pose AUC (as applicable).

## Milestone 2 experimental hybrid pose pipeline
The original upstream Python orchestration and a generated HIP compatibility
DLL run the rest of SfM (two-view, tracks, bundle adjustment, etc.); only SIFT
and pair matching use native Vulkan. This is explicitly not a completed
Vulkan-only photos-to-Gaussians port. We do not ship compiled HIP runtime
libraries or benchmarks data. To build the Windows HIP comparison library,
use a known-compatible isolated ROCm environment with hipcc in PATH:
```powershell
python vulkan/build_hip_reference.py
$env:FLASHSFM_LIB = (Resolve-Path local/hip104/libflashsfm.dll).Path
# Explicit matching ROCm DLL location for Windows loading if necessary
# $env:FLASHSFM_HIP_RUNTIME = '...\_rocm_sdk_core\bin\amdhip64_7.dll'
python vulkan/benchmark_pose_hybrid.py --scene bicycle --setting fastest --mode hip --rep 5
python vulkan/benchmark_pose_hybrid.py --scene bicycle --setting fastest --mode hybrid --rep 5
```
Native SIFT smoke test: python vulkan/test_sift.py. Native descriptor matching
against original SIFT descriptors: python vulkan/benchmark_paper_pairs.py.
The batch scalar path is the default: on the 8060S a packed-int8 hardware
dot-product variant was slower in the full scene test despite advertising
accelerated support; opt in using FLASHSFM_VK_DOT=1 for experiments.

Initial verification on the original bicycle JPEGs: both implementations
produce 3665/4227 descriptors at K8192; every keypoint matches geometry within
0.01 (in x/y/scale/sin-cos orientation space). Mean absolute descriptor byte
errors: 0.000215 and 0.000347, respectively. Exact descriptor fraction:
97.35% and 97.87%. All 26 initial original-descriptor batch cases (13 scenes,
K2048 and K4096, both directions) pass CPU reference votes and match-set parity.
The original SIFT uses atomic append and its ordering is not deterministic.
No complete image-to-Gaussians quality or speed claim is made.

- Native Vulkan union-find tracks kernel is available, with six exact synthetic
  parity repetitions. It is optional in the hybrid runner (FLASHSFM_VK_TRACKS=1)
  until full-scene parity has been verified.

First full-scene (camera reconstruction only) timing: bicycle, 194 images,
one warm-up + five logged runs, fastest preset, same reference evaluator.

| implementation | total median | SfM median | AUC@1deg mean | AUC@5deg mean |
| --- | ---: | ---: | ---: | ---: |
| ROCm 10.4 compatibility baseline | 2.55820 s | 2.28016 s | 90.3100% | 97.3434% |
| Vulkan SIFT + matching / HIP remaining geometry | 3.74961 s | 3.52074 s | 90.3891% | 97.1967% |

Hybrid is currently slower; this result is not an RTX4090 13-scene average.
Same source photos and accuracy evaluator, but not full 3DGS training.
