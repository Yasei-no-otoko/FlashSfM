# RDNA 3.5 cooperative matching: complete pose benchmark

Radeon 8060S (Ryzen AI Max+ 395, Windows, Vulkan SDK 1.4.370.0, AMD 26.11.2). Native Vulkan KHR cooperative matrices, wave32, 16x16x16 uint8 inputs/int32 accumulation for preemptive voting and descriptor matching. SIFT and the remaining geometry use HIP / ROCm 10.4, with native RDNA float atomics. This is a **hybrid CUDA-free camera-pose pipeline**, not complete Vulkan SfM or Gaussian training.

Same 13 scenes (2,980 images) and upstream presets; one warm-up plus 5 timed runs each, 130 measured trials. Per-scene latency median; arithmetic mean of scene medians and mean pose AUC. 9 M360 scenes are the matched paper pose comparison; all 13 pose-only times are supplementary.

| Preset | 9-scene mean | AUC1 / AUC5 | Paper RTX 4090 timing / AUC1 / AUC5 |
|---|---:|---:|---:|
| Fastest | 1.444961 s | 89.7109 / 97.8200 | 0.42 s / 88.8 / 97.7 |
| Fine | 1.866990 s | 92.1965 / 98.4085 | 0.63 s / 90.9 / 98.1 |

All 13 pose-only: 1.430007 s (fastest) and 1.824903 s (fine). Previous native-atomic HIP M360 fastest 2.056330 s, initial HIP 5.782577 s: 1.42x / 4.00x speedup respectively. The 0.42/1.444961 ratio is 29.07% of reported RTX 4090 speed. Theoretical FP32 peak ratio (29.7/82.6 TFLOPS) is 35.96%; measured ratio is 80.84% of that comparison. This is a reference, **not** an equal hardware or kernel-efficiency measurement. The published RTX result is external, not replicated on local NVIDIA hardware. No claim of full Vulkan or end-to-end photos-to-Gaussians speed. Actual data matched official descriptors across 26 cases. Camera-pose results are not identical across RNG/matching paths, with full accuracy recorded here.

Paper: https://arxiv.org/abs/2612.45186

Raw timings: `results/coop_full/`. Summary: `vulkan/benchmarks/rdna_coop_summary.json` and CSV. Reproduction: run `vulkan/benchmark_pose_hybrid.py --mode match_vk --rep 5` with `FLASHSFM_VK_DOT=coop` and the isolated native-atomic HIP library; choose scenes and preset per raw file.

