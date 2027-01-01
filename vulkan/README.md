# Vulkan backend (Windows / AMD RDNA 3.5) — milestone 1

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
  GLSL packHalf2x16 rounding on the tested driver did not preserve all matches.
- The full upstream batched SIFT, two-view geometry, bundle adjustment,
  dense initialization, and InstantGS trainer are **not Vulkan-ported yet**.
  This milestone is not a paper-level end-to-end reproduction.
- Host mapped buffer staging and serialized per-pair submission are temporary.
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
