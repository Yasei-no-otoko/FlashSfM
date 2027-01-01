# FlashSfM on AMD Radeon 8060S — camera-pose benchmark (2027-01-01)

**Scope:** 13 original view-synthesis input scenes; camera poses only, **not**
photos-to-trained-Gaussians. This measures the full HIP compatibility path
and the mixed Vulkan SIFT/matching + HIP geometry path. The CUDA upstream
algorithm and two presets are retained. Vulkan tracks, two-view RANSAC and
InstantGS training are not included in this measurement.

Hardware: MINISFORUM MS-S1 Max (Ryzen AI Max+ 395, Radeon 8060S iGPU / gfx1151),
Windows, Adrenalin 26.11.2. HIP 7.19.26504, ROCm 10.4.0a20261220, torch
2.17.0a0, Vulkan SDK 1.4.370.0. Snapshot commit **95ff9a3**.
One warm-up plus five timed repetitions per scene/preset/backend in the
running process, with JPEG/PNG decode included in total wall time and
evaluation excluded. GPU synchronize before and after each run; per-layer
host timings without completion synchronization are diagnostic only, not
isolated GPU times. Each scene reports median time and mean AUC; aggregates
are unweighted means of scene results. 52 cases, 260 measured runs,
all successful (no missing records).

## Like-for-scope comparison: Mip-NeRF 360, nine scenes

| Backend | Fastest seconds | AUC@1 / @5 | Fine seconds | AUC@1 / @5 |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 (FlashSfM v1 paper, Table I) | 0.42 | 88.8 / 97.7 | 0.63 | 90.9 / 98.1 |
| AMD 8060S HIP 10.4 | 5.783 | 89.67 / 97.83 | 10.561 | 91.79 / 98.33 |
| AMD 8060S Vulkan + HIP | 7.477 | 89.84 / 97.85 | 12.119 | 91.46 / 98.26 |

The RTX 4090 result is published reference hardware, not our matched
cross-device execution. The AMD HIP implementation is currently faster
on these averages. Pose quality is near the published result, with
nearly all cameras registered, but speed is lower than the nominal GPU
FP32/DRAM bandwidth ratios suggest. The original paper's 0.95 / 1.81 s
13-scene photo-to-Gaussian training figures are not comparable to this
pose-only experiment. GPU/driver/BLAS/CPU and host-device differences
are not isolated in the published comparison.

## All 13 view-synthesis input scenes, pose-only

| Backend | Fastest total (s) | Fine total (s) |
| --- | ---: | ---: |
| AMD 8060S HIP 10.4 | 5.449 | 9.481 |
| AMD 8060S Vulkan + HIP | 7.225 | 10.756 |

## Files and reproduction

- [Per-scene CSV](vulkan/benchmarks/pose_benchmark_scenes.csv)
- [Summary and published references](vulkan/benchmarks/pose_benchmark_summary.json)
- [All 260 individual timed records](vulkan/benchmarks/pose_benchmark_raw.json)
- Run the existing `vulkan/benchmark_pose_hybrid.py` on the snapshot commit
  with both `--setting fastest|fine`, `--mode hip|hybrid`, `--rep 5` and each
  scene in the CSV. Use the isolated ROCm DLL and checkpoint-specific
  build described in [the Vulkan README](vulkan/README.md).
- The aggregation command is:
  `python vulkan/benchmarks/aggregate_pose.py <results-dir> <output-dir>`.
- Paper: [FlashSfM, arXiv:2612.45186v1](https://arxiv.org/html/2612.45186v1).
- Dataset images and reference poses are not redistributed; the original
  repo's downloader obtains the data separately. Only aggregate numeric
  timings, accuracy and camera registration counts are published here.
## RDNA native floating-point atomic pilot (2027-01-01)
On gfx1151, opt-in unsafeAtomicAdd for the GPU-resident Schur float accumulation buffers emits native global_atomic_add_f32 instead of CAS emulation (251 static sites). This is not a global fast-math change. FP64 accumulation remains CAS. Original CUDA and default HIP builds are unchanged. Build: python vulkan/build_hip_reference.py --rdna-native-atomics. Select the resulting local/hip104atomic/libflashsfm.dll with FLASHSFM_LIB.
Same original scenes and fastest settings; 1 warm-up + 5 measured repetitions, fresh reference and native variant, image decode included. AUC values are 5-run means, latency is median.

| Scene | HIP default seconds | Native atomic seconds | AUC1 default / native | AUC5 default / native |
|---|---:|---:|---:|---:|
| room | 11.0581 | 3.3281 | 87.6094 / 89.5089 | 97.5100 / 97.8898 |
| bicycle | 2.5198 | 1.5439 | 90.5949 / 90.4812 | 97.5603 / 97.5298 |
| kitchen | 10.9639 | 3.0747 | 94.3984 / 94.2917 | 98.8797 / 98.8583 |

All 5 room and kitchen repetitions registered every camera on both variants. Bicycle registered 193–194 of 194 on both variants with the same distribution. Floating-point summation order and RANSAC variation are expected; these are not bitwise equivalent outputs. This is a 3-scene pilot, not the paper's 9-scene mean or full image-to-Gaussians benchmark. Full evaluation is pending.
Raw results: results/rdna_native_atomic_pilot/.
