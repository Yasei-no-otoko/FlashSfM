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
## Full native-atomic benchmark (26 cases / 130 measured runs)
The opt-in native floating atomic path was evaluated on every original scene and both presets. Same one warm-up and five measured repetitions per scene; median latency, mean AUC, then unweighted scene means. Baseline is the earlier published HIP benchmark; external RTX 4090 paper values are not locally measured.

| Dataset / preset | Default HIP seconds | Native RDNA atomic seconds | Speedup | AUC1 / AUC5 (native) |
|---|---:|---:|---:|---:|
| Mip-NeRF 360 (9), Fastest | 5.7826 | 2.0563 | 2.81x | 89.8437 / 97.8804 |
| Mip-NeRF 360 (9), Fine | 10.5607 | 3.8253 | 2.76x | 91.9812 / 98.3679 |
| All 13, Fastest | 5.4487 | 2.0430 | 2.67x | 89.0812 / 97.6078 |
| All 13, Fine | 9.4810 | 3.8564 | 2.46x | 90.7674 / 97.9763 |

Registration mean summed across M360 scenes 1939.4/1940 (Fastest), 1940/1940 (Fine), compared with baseline 1939.2/1940 and 1940/1940. All 13 registered 2979.0/2980 (Fastest), 2979.4/2980 (Fine). Slight stochastic AUC/registration fluctuations expected; not bit-exact.

M360 Fastest measured 2.0563s vs paper RTX 4090 0.42s: **20.42% of desktop GPU speed** (56.80% of theoretical peak FP32 ratio 29.7/82.6=35.96%). The FP32-only illustrative equal-efficiency time would be 1.17s; this is not a performance guarantee. Fine measured 3.8253s vs paper 0.63s, 16.47% of RTX 4090 speed. No claim of reaching theory-normalized parity. Includes image decoding; no Gaussian training.

See [scene CSV](vulkan/benchmarks/rdna_native_atomic_scenes.csv), [raw 130 runs](vulkan/benchmarks/rdna_native_atomic_raw.json), [summary](vulkan/benchmarks/rdna_native_atomic_summary.json), and [aggregator](vulkan/benchmarks/aggregate_atomic.py).
## Vulkan two-view geometry (experimental hybrid mode)
The Vulkan SDK shader implements the upstream five-point/RANSAC/MSAC, cheirality and refinement stages, including indexed selection and per-hypothesis focal length. On Radeon 8060S, six synthetic tests recover 128/128 inliers, 0.00768-degree rotation and 0.02038-degree translation error. Real Bicycle 128 matched pairs: 8,443 vs HIP 8,435 total inliers, median ratio 1.0, all 128 good-pair decisions identical (89 accepted); median relative rotation and translation deltas 0 degrees to reported precision. Warm Vulkan compute 1.08 ms, round trip 2.40 ms versus HIP synchronized 1.77 ms (different timing boundaries). The score-only selected interface passed finite-value tests.

Full Bicycle Fastest, native atomic HIP for all remaining stages, Vulkan two-view: 1 warm-up + five runs, median 1.6129s, mean AUC1/5 90.3916/97.3584. Native atomic HIP baseline 1.5439s and 90.4812/97.5298. This bridge is not faster end-to-end yet and is opt-in: benchmark_pose_hybrid.py --mode twoview (or hybrid_twoview for Vulkan SIFT/match too). The default accelerated HIP variant remains fastest validated. Native two-view is not the full Vulkan SfM pipeline.

Numerics and measured timings: results/twoview_experimental/.
## Cooperative matrix matcher (Wave32, unsigned INT8)
The previous scalar Vulkan matcher was the main remaining GPU bottleneck. On the Radeon 8060S, the Vulkan driver exposes KHR cooperative matrices 16x16x16 unsigned INT8 × unsigned INT8 with INT32 accumulator. The new opt-in batch_match_coop shader requires Wave32 and computes integer descriptor dots using native cooperative matrix multiply-add, preserving original FP16 rounding, ordered top-2, inverse column conflict handling and angular ratio test. The old scalar and integer dot paths remain available; no hardware or driver changes.

Synthetic parity including ties and partial keypoint counts: all 24 directed pairs across K64, 512, 2048, 4096 matched CPU exact reference. Six-pair GPU medians: K2048 0.23664 ms vs scalar 2.64272 ms (11.17x); K4096 0.88808 vs 13.1846 ms (14.85x). Upstream SIFT on two official photos in each of 13 scenes, K2048/4096: 26/26 cases and both directions passed exact CPU reference, median GPU latency 0.0823 / 0.2952 ms. All 5 repeated runs per pair case passed. These are matcher-only, not total pipeline speed. Initial full-pipeline gate is running. Enable environment FLASHSFM_VK_DOT=coop and use --mode match_vk or match_vk_twoview; others are unchanged. Never imply the hybrid pipeline is fully Vulkan.

Synchronized profiling (four scenes, three paths, three measured trials) corrected misleading asynchronous stage labels: HIP match took 0.646–0.959 s, while focal estimation took only 0.026–0.030 s. Hence descriptor matching is the primary optimization target, followed by SIFT and BA. See results/cooperative_matrix/ for exact synthetic and paper-pair timing and results/pose_sync_profile/ for diagnostic profile results.
