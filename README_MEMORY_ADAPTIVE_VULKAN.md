# Experimental UMA-adaptive dispatch planning (CPU-only validation)

This optional path is for the CUDA-free HIP + Vulkan cooperative matcher
benchmark on Ryzen AI Max+ 395. It does **not** change SIFT/geometry feature
counts, matching thresholds, camera model, dataset, holdout or training schedule.
It is not a complete native Vulkan pipeline. There is currently no measured GPU
speedup or full-run accuracy claim for this candidate.

## Guardrails

* Windows `GlobalMemoryStatusEx`: use available physical and available commit
  memory, not installed memory. Reserve max(8 GiB, 15% physical) and
  max(4 GiB, 5% physical) respectively. The GPU heap and RAM share memory;
  do not add them. Take their minimum.
* `memory_probe`: physical device query only (no VkDevice, dispatch or
  allocation), same first AMD-device selection as the existing Vulkan backend.
  Use `VK_EXT_memory_budget`'s reported budget minus usage of the most
  constrained coherent host-visible heap; reserve max(1 GiB, 5% of budget).
  These driver numbers are advisory. If no budget is available, disallow
  Vulkan expansion. HIP uses `torch.cuda.mem_get_info()`.
* Hard absolute test cap 32 GiB by default, and individual stage estimators
  must fit in half the measured budget. Use real storage range and dispatch
  limits and 32-bit SIFT index guard. If an adaptive SIFT/match operation
  cannot fit even its smallest batch, abort rather than paging or OOM.
* Per-call SIFT cap 64 (default 16 in original code), coarse vote cap 8192
  pairs (original 1024), full match cap 2048 for K=2048 and 1024 for K>=4096
  (original cooperative path 512). These are **test candidates**, not
  predicted speedups. Guard the single-dispatch runtime rather than filling
  all available memory. A larger batch can reduce host/driver overhead but
  may yield no gain if wave occupancy or memory bandwidth dominates.
* Optional CPU quantized descriptor-prefix cache, keyed by the two tensor
  identities and mutation versions. Preserve exact uint8 quantization and
  clip counts to requested K. Clear cache across runs/extraction lifetime.
  This can avoid a second HIP -> CPU descriptor conversion/upload, at the
  cost of additional temporary memory. It never caches across timed runs.
* Optional overlap the existing threaded grayscale image decode with SIFT
  instead of blocking all images before starting. Time from files through
  poses still includes every decode. Do not compare its internal decode/
  SfM split against baseline (decode moves into pipeline interval).
* Do not confuse `torch.cuda.max_memory_allocated` and reserved memory
  with whole application GPU peak. They exclude raw HIP allocations,
  Vulkan heaps, driver and other processes. Heap values are stage snapshots.
  A separate sampling profile is required for real peak.

## Build

    cmake -S vulkan/memory_probe -B build/memory_probe
    cmake --build build/memory_probe --config Release
    python -m unittest vulkan.test_memory_adaptive -v

The probe is built separately from the compute library to avoid conflicts.
The candidate's pure CPU policy/cache tests pass 10/10, and SDK 1.4.370.0
build succeeds. GPU runtime probe and benchmarks must run only when no
other GPU work is in progress. Any test should be in a separate result
tag/worktree; do not overwrite verified previous results.

## Benchmark

Use the current validated HIP library and baseline Vulkan shaders unchanged.
Enable only the desired candidate flags; keep all defaults disabled for the
matched baseline.

    FLASHSFM_MEMORY_ADAPTIVE=1
    FLASHSFM_MEMORY_SIFT_MAX=64
    FLASHSFM_MEMORY_VOTE_MAX=8192
    FLASHSFM_MEMORY_MATCH_MAX=2048
    FLASHSFM_MEMORY_DESC_CACHE=1
    FLASHSFM_MEMORY_OVERLAP_DECODE=1

    python vulkan/benchmark_pose_adaptive.py --scene room --setting fine --mode match_vk --rep 5 --tag uma_combined --memory-diagnostics

Adaptive and baseline variants use the paper's one warm-up and five timed
runs per setting, all camera images. Compare per-scene medians and pose AUC
plus registration, first room/bicycle/bonsai/kitchen, then all 13 scenes.
Only keep an optimization after equivalent accuracy and repeatable
end-to-end speed. No cross-scene decoded image cache or precomputed features
may be used for a paper comparison.

Increasing the dense BA/GP track cap from 6144 is a separate numerical/
kernel experiment. For long tracks the Z matrix grows by
`(6*N + I*G) * 3 * extra_tracks * 4` bytes in BA (or `3*N` for GP).
Changing the cap increases GEMM work and changes FP32 accumulation order,
so it needs actual long-track counts, a fixed-input parity/accuracy gate,
and timing; it is deliberately not modified here.
