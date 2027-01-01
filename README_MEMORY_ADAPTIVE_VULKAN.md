# Experimental UMA-adaptive dispatch planning (CPU-only validation)

This optional path is for the CUDA-free HIP + Vulkan cooperative matcher
benchmark on Ryzen AI Max+ 395. It does **not** change SIFT/geometry feature
counts, matching thresholds, camera model, dataset, holdout or training schedule.
It is not a complete native Vulkan pipeline. Only the measured pilot is validated below; no all-scene or complete
training speed claim is made yet.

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

## Measured pilot: driver 26.11.2 (32.0.32029.2010)

After the ACE Music service had been stopped and Windows restarted, the
Radeon 8060S / HIP 10.4 hybrid benchmark ran without competing GPU compute.
Physical free memory before the pilot was about 97.8 GiB, free process
commit ~101.7 GiB. Vulkan probe reported a minimum eligible coherent heap
budget of 35,265,916,928 B (32.84 GiB), max single allocation 2 GiB,
and storage buffer range 4 GiB minus 1 byte. HIP's sampled free memory
during the first baseline trials was ~95–96 GiB. These measurements are
different views of the UMA resources, not additive pools.

Room (311 official images, 1557×1038), 1 warmup + 5 measured trials each,
14 cases / 70 measured runs. Times from photo files to poses, not training:

| Variant | Fastest median (s) | Fine median (s) |
|---|---:|---:|
| Baseline B16 / vote1024 / match512 | 2.1466 | 2.7722 |
| SIFT B32 | 2.1304 | 2.7820 |
| SIFT B64 | 2.3285 | 2.7885 |
| Larger Vulkan pair dispatches | 2.1449 | 2.8013 |
| Descriptor cache | 2.1576 | 2.8400 |
| Decode/SIFT overlap with default batch sizes | 1.9417 | **2.6487** |
| Combined B64 + larger dispatch + cache + overlap | **1.9266** | 2.8491 |

All variants registered 311/311 in every trial. Fastest AUC1/AUC5
87.738–87.749 / 97.536–97.539; Fine 91.065–91.099 / 98.198–98.205.
[Summary](vulkan/benchmarks/uma_pilot_26_11_2.json) and
[raw per-run data](vulkan/benchmarks/uma_pilot_26_11_2_raw.json).
The prior non-reboot Room baseline was 2.5512/2.8747 s; the new baseline is
15.9%/3.6% shorter, but changes in background workload and reboot make
isolating ACE Music's causal impact impossible.

The larger batch/caches alone are not consistently faster despite abundant
memory. The combined candidate regresses Fine by 2.8%; overlap alone is
a robust candidate across the two presets. Continue to gate it on four
scenes and all 13 before claiming overall improvement. PyTorch-only peak
allocation on baseline Fastest is ~1.06 GiB; other allocation sources are
not included.

## Clean prior-driver subset and interrupted driver transition

The full 13-scene suite was **interrupted by the AMD installer while it was
running**, despite the benchmark-side exclusive-use coordination. It was
stopped at the first HIP initialization error. We did not restart or retry
the old driver. A read-only timestamp audit was performed on Windows
SetupAPI, Kernel-PnP and AMD CIM installer logs, using the same JST clock as
the benchmark runner:

- ATI Setup 26.12.1 installer starts at **2027-01-01 23:57:43.059 JST**.
- Display installation starts at 23:58:31.246 (AMD CIM); SetupAPI starts
  at 23:58:31.264. Components are configured at 23:59:28 and 23:59:29.
- Physical 8060S is configured with 32.0.32031.5009 at 23:59:37.4125198.
  Device restart from 23:59:37.415 to 23:59:42.105; transient PnP 411
  startup problem at 23:59:39.1556858.
- The next Truck Fastest overlap process fails on the very first
  PyTorch HIP lazy initialization ("No CUDA GPUs are available");
  its process started at 23:59:36.9612444 and exits at 23:59:41.9334569,
  during the physical device restart. No timing trial is recorded.
- New Vulkan driver component configured at 23:59:44.0182396. Display
  installation completed 23:59:49.413. CIM confirms active 8060S
  32.0.32031.5009 at 2027-01-02 00:01:07.685. Provider AMD, signed,
  Microsoft Windows Hardware Compatibility Publisher. The observed
  execution was AMD installer, not a matching Windows Update event;
  we do not assert which person or automation initiated it.

The old-driver performance summary conservatively includes **only complete
five-run cases whose process ended before the first installer activity
at 23:57:43.059**, not just before the GPU switched. Thus Stump (both
variants), Treehill baseline (detection stage), Treehill overlap,
Counter (both), and Truck baseline (display setup stage) are excluded.
Truck overlap failed and is neither an old nor a new driver benchmark.
The earlier provisional 9-scene result is **invalid for clean-driver
comparison** and is not presented here. We do not publish any excluded
timing metrics. No full 9-/13-scene old-driver mean can be claimed from
this run.

Clean strict comparison (same scene subsets respectively, 5 measured runs
after warmup, means of scene medians, all per-scene quality gates pass):

| Subset | Baseline (s) | Overlap (s) | Speedup | Baseline AUC1 / AUC5 (%) | Overlap AUC1 / AUC5 (%) | Registered min sum |
|---|---:|---:|---:|---:|---:|---:|
| Fastest, 6 scenes | 1.538655 | 1.390721 | 1.106× | 90.1001 / 97.8657 | 90.1347 / 97.8727 | 1433 / 1434, both |
| Fine, 4 scenes | 2.359608 | 2.217194 | 1.064× | 92.1412 / 98.4163 | 92.1227 / 98.4126 | 1076 / 1076, both |

Fastest: bicycle, flowers, garden, room, kitchen, bonsai.
Fine: bicycle, room, kitchen, bonsai. This is a **partial subset
comparison**, not directly comparable to the original paper's 9-scene
averages (RTX 4090 0.42/0.63 seconds). The previously released 70-run
Room pilot completed before the installer. Including that pilot
and subsequent gate/partial trials, 150 unique measured trials across
30 process cases preceded the installer; 100 of those belong to the
paired baseline-versus-overlap clean comparison.

[Clean partial summary](vulkan/benchmarks/uma_clean_partial_26_11_2.json),
[clean per-run timing and memory diagnostic data](vulkan/benchmarks/uma_clean_partial_26_11_2_raw.json),
[case timestamps and driver transition provenance (no excluded metrics)](vulkan/benchmarks/uma_driver_transition_26_11_2.json).
The new driver must be measured with a separate tag and only its same
6/4 scene subset can be used for an old-vs-new direct paired comparison.
All 13 new-driver experiments are still useful on their own. The runner
now checks the physical driver version/status and visible AMD installer
at case boundaries, writes per-case provenance and rejects reused result
tags from another driver. These extra runtime guards are syntax-checked
but not yet tested through a deliberate driver change.

## AMD Adrenalin 26.12.1 completed rerun (2027-01-02 JST)

Radeon 8060S, driver 32.0.32031.5009, Vulkan SDK 1.4.370.0, HIP ROCm 10.4.
Identical 13 scenes and presets, one warmup plus five timed trials per
case, 52 process cases / **260 measured trials**. All case-boundary
driver checks succeeded, AMD installer inactive, exit code zero.
Windows Kernel-PnP Configuration event query during the experiment
returned no matching AMD display configuration events. ACE Music had
already stopped and the GPU was exclusively assigned. Measurements
are file-to-pose elapsed time, not full 3D Gaussian training.

| Dataset / preset | Baseline (s) | Overlap (s) | Baseline AUC1 / AUC5 (%) | Overlap AUC1 / AUC5 (%) | Registered min sum |
|---|---:|---:|---:|---:|---:|
| Mip-NeRF360 (9), Fastest | 1.334862 | **1.216794** | 89.6942 / 97.8167 | 89.6794 / 97.8137 | 1939/1940 both |
| Mip-NeRF360 (9), Fine | 1.807751 | **1.673401** | 92.2045 / 98.4101 | 92.1845 / 98.4061 | 1940/1940 both |
| All13, Fastest | 1.323726 | **1.218277** | 88.9703 / 97.5745 | 88.9785 / 97.5855 | 2978/2980 both |
| All13, Fine | 1.771386 | **1.663289** | 91.0331 / 98.0592 | 91.0283 / 98.0684 | 2979/2980 both |

All 26 candidate-vs-baseline per-scene quality gates passed. On all13
the overlap saves **7.97% Fastest / 6.10% Fine** elapsed time, while
no registration is lost. Fine Stump alone is 0.8% slower; this is not
a universal speedup. Selected adaptive batch sizes remained SIFT16,
vote1024 and match512 across every case, so the benefit comes from
decode/SIFT overlap, not allocating all available memory.

The matching Mip-NeRF360 paper ([arXiv v1](https://arxiv.org/html/2612.45186v1))
RTX 4090 pose-only timing is 0.42s Fastest and 0.63s Fine. The 8060S
achieves 34.52% and 37.65% of these reported rates, respectively.
As context only, nominal FP32 throughput ratio 29.7/82.6 TFLOPS is
35.96%, so the measured relative rates are 96.0% and 104.7% of that
ratio. Different GPU architectures, CPUs, host overheads and
implementations preclude equating this with theoretical GPU utilization.
The paper AUC1/5 is 88.8/97.7 for Fastest and 90.9/98.1 for Fine.
No 4090 was locally measured; no 3DGS training performance claim.

### Direct old-vs-new driver comparison: strict matched subsets only

| Setting / variant | Old 26.11.2 (s) | New 26.12.1 (s) | Elapsed time reduction |
|---|---:|---:|---:|
| Fastest, baseline (6) | 1.538655 | 1.526377 | 0.80% |
| Fastest, overlap (6) | 1.390721 | 1.378210 | 0.90% |
| Fine, baseline (4) | 2.359608 | 2.381173 | -0.91% |
| Fine, overlap (4) | 2.217194 | 2.192286 | 1.12% |

No material driver-only performance change established. There is
separate run-to-run variance and a reboot; the ±1% differences should
not be presented as a statistically established enhancement. Registration
identical on each strict subset. No use of the interrupted old-driver cases.

### Measured memory, not just a nominal budget

Full260 timed trials include PyTorch allocation/reservation instrumentation:
maximum 1,869,997,056 B (1.742 GiB) allocated and 2,592,079,872 B
(2.414 GiB) reserved, both Room Fastest overlap. These exclude direct HIP
and Vulkan mallocs. Four separate Room memory diagnostics (311 images;
Fastest/Fine x baseline/overlap, one warmup and five repeats each) sampled
Windows WDDM process counters, process working set and OS memory;
110 samples total, no concurrency with timed benchmark. Process tree
counting detected one GPU process record at any sample. The following
observed maximum GPU-process commitments include WDDM tracked allocations:

| Room preset | Baseline total committed | Overlap total committed |
|---|---:|---:|
| Fastest | 5,045,178,368 B (4.70 GiB) | 5,045,178,368 B (4.70 GiB) |
| Fine | 4,467,208,192 B (4.16 GiB) | 4,467,208,192 B (4.16 GiB) |

Fastest max separately sampled dedicated/shared counters 3,821,051,904 /
1,224,126,464 B; Fine 3,234,693,120 / 1,232,515,072 B. These represent
logical WDDM pools on UMA, not separate physical memory chips. Minimum
sampled system-available RAM for profiles 101,494,714,368 B (94.52 GiB);
maximum process-tree private commit 3,845,206,016 B (3.58 GiB).
GPU commitment and CPU process memory cannot simply be added on UMA.
These are **sampled observed peaks, lower bounds**; very short peaks or
driver-managed buffers may not be captured. Neither 13-scene global
WDDM peak nor mobile real-device peak has been established. The separate
memory profile timings are excluded from the performance table.

Read the [full summary](vulkan/benchmarks/uma_full_26_12_1.json),
[260 raw timing rows](vulkan/benchmarks/uma_full_26_12_1_raw.json),
[per-case driver provenance](vulkan/benchmarks/uma_driver_provenance_26_12_1.json),
and [strict comparison + sampled memory diagnostics](vulkan/benchmarks/uma_driver_comparison_26_12_1.json).
Diagnostic raw process IDs and adapter identifiers are not published.

**Recommended validated configuration:** default batch sizes and the
opt-in conservative memory-aware decode/SIFT overlap; do not increase
allocation to the entire available shared memory. Keep actual OS,
commit, Vulkan budget and per-allocation guards. Larger pilot batches
and caches did not consistently improve speed and are not recommended.
The validated path is HIP SIFT + Vulkan cooperative matching and HIP/
existing remaining pose stages, not a claim of fully-Vulkan BA/training.

Reproduce with the runner documented above, use TagPrefix
uma_d26121_ with Suite full and Variants baseline,overlap, and
run_uma_memory_profile.ps1 in separate exclusive Room runs. The latter
is not suitable for timing comparisons. All datasets remain local;
no input images, weights, compiled binaries or private path logs are
distributed.
