# GPU-resident stable matching post-pass and query-block culling (RDNA 3.5)

Upstream FlashSfM HEAD verified at eefa597536ebf11c272cc613cd42bde6b11905ae; Apache-2.0 source, original README still CUDA-only for SfM. InstantGS is a separate upstream project with its own Vulkan backend. This branch starts from public hybrid memory-adaptive commit 293ff79 and changes only the Vulkan matcher and benchmark plumbing. It neither contains SceneHarbour proprietary training nor claims a full Vulkan SfM migration.

## Changes

- The existing 16x16x16 uint8/int32 cooperative matrix computes the same packed half-domain row winners and per-column mutual winners. Its original CPU loop reads both P*K result arrays and scans all rows, even for vote-only M=1.
- Optional **GPU compact** records one per-pair stable row-ordered output and untruncated mutual count plus pre-mutual vote count. Four Wave32 subgroups perform prefix scans in 128-row blocks. Retained rows and ordering, truncation to M, ties, counts and threshold are unchanged. Buffer barriers order compute to compute and compute to host; only the bounded compact results are copied to CPU. The candidate requests subgroup arithmetic and full Wave32, bounds the new storage buffers, and accounts for their bytes in UMA planning. Logical capacity is not a measured peak.
- Optional **query row-block cull** rejects an entire 16-row workgroup when its first row lies beyond the actual feature count; writes exactly the reference zero best records. It does not assume invalid destination descriptor columns are zero or change the dot-product domain. Both variants remain opt-in.
- No model, keypoint count, descriptors, matching thresholds, cameras, dataset, GPU memory reservation setting, or train split is changed. No native BA or training code copied from the private repository.

Build with Vulkan SDK 1.4.370.0:
```powershell
cmake -S vulkan -B build/vulkan
cmake --build build/vulkan --config Release
python vulkan/test_gpu_compact_match.py # CPU only
spirv-val --target-env vulkan1.3 build/vulkan/batch_compact.spv
spirv-val --target-env vulkan1.3 build/vulkan/batch_match_coop_cull.spv
```

CPU oracle: 444 cases across empty/all-active/partially active records, K 1/31/32/33/64/127/128/129/256/511/512/2048/4096, repeated columns, output truncation. All match exact stable CPU loop. Existing memory policy tests 10/10. CMake Release and SPIR-V validation passed. Actual Radeon 8060S GPU synthetic test: baseline vs compact, cull, combined; all eight K/P/M cases byte-exact outputs, untruncated nm and vote counts, repeated resident dispatch. At K4096/P64/M1024 synthetic intentionally sparse rows, combined GPU median 5.582 vs baseline8.423ms (1.51x), synchronized wrapper6.052 vs9.291ms. Real data may have much less padding. Numeric evidence: vulkan/benchmarks/gpucompact_synthetic.json.

## Full pose benchmark: Radeon 8060S 26.12.1

Ryzen AI Max+ 395 with 64GB dedicated UMA configuration, Windows driver32.0.32031.5009, Vulkan SDK1.4.370.0, isolated HIP ROCm10.4 runtime. Current baseline is the already validated decode/SIFT overlap plus cooperative matching; SIFT batch16, vote1024, match512. Same files, presets, features, GPU and host, order of baseline/candidate alternates per scene. One warm-up plus five measured runs in each of 52 process cases (260 measured trials) across all13 source datasets, both presets. Every benchmark process exits successfully. Driver state was checked at boundaries. No recent event4101 display reset observed. Measurements are photo-file-to-pose, NOT Gaussian learning.

| Dataset/preset | Baseline sec | Combined sec | Speedup | Baseline AUC1/AUC5 | Combined AUC1/AUC5 | Min registrations |
|---|---:|---:|---:|---:|---:|---:|
| All13 Fastest | 1.230038 | 1.178315 | 1.04390x | 88.96537/97.56144 | 88.99488/97.61244 | 2978->2979/2980 |
| M360-9 Fastest | 1.246087 | 1.195068 | 1.04269x | 89.70033/97.81790 | 89.70127/97.81808 | 1939->1939/1940 |
| All13 Fine | 1.651736 | 1.491262 | 1.10761x | 91.05221/98.07423 | 91.08178/98.11053 | 2979->2978/2980 |
| M360-9 Fine | 1.675596 | 1.588629 | 1.05474x | 92.20377/98.40992 | 92.17639/98.40446 | 1940->1940/1940 |

Arithmetic mean of scene medians, median per-scene AUC; minimum registered per five trials summed. Fine DrJohnson minimum registration fell from262->261/262 despite AUC1 +0.6195 and AUC5 +0.5189 points; the absolute-registration gate fails for this scene. Fastest 13/13, Fine 12/13 meet the fixed comparison gate (no lower min registration, AUC1 >= baseline - 0.5pt and AUC5 >= baseline - 0.2pt). Prior multiple atomic-order results vary; synthetic exact matching does not establish whole-pipeline bit identity. **No global default change**. Candidate is useful for Fastest and in particular Fine M360, but use baseline if strict full-suite registration equivalence is required. Some scenes are slower, e.g. Counter Fastest and Flowers Fine. No causal quality superiority claimed.

All13 Fastest vote wall107.67->81.04ms, match wall172.86->144.43ms, GPU vote69.58->70.70ms, GPU match138.13->128.04ms. Fine vote wall111.40->83.25ms, match wall560.70->432.88ms, GPU vote69.79->69.68ms, GPU match502.72->406.40ms. Compaction reduces CPU scanning/transfer overhead especially for vote. Combined Fine GPU times improve more than Fastest; culling is a plausible reason when query rows are sparse, but the real suite does not isolate it from compaction. The additional post shader itself is not free. These stage averages overlap with host work and are not additive wall-clock intervals.

Paper RTX4090 external M360 pose-only reference0.42/0.63s: combined 8060S M3601.195068/1.588629s (35.14%/39.66% reference rates). Different systems, not matched hardware or kernel-efficiency proof. This branch does not benchmark full native C++ Vulkan front: it is the faster public HIP/Vulkan hybrid. Existing proprietary native C++ / full training implementation is separate and excluded. No dataset, weight, camera output, binary or private assets are published.

Reproduce with the documented ROCm10.4 environment, a separately built Vulkan memory probe and existing official data; GPU exclusive check is mandatory:
```powershell
$env:FLASHSFM_MEMORY_GPU_EXCLUSIVE='YES'
# FLASHSFM_HIP_RUNTIME must be the verified isolated HIP runtime DLL.
.\vulkan\benchmarks\run_gpu_compact_match.ps1 -Suite full -Variants baseline,both
python vulkan/benchmarks/summarize_gpucompact.py
```
Defaults remain unchanged; set FLASHSFM_GPU_COMPACT_MATCH=1 and FLASHSFM_GPU_CULL_MATCH=1 independently for experiments with the cooperative matcher. The runner uses reference data in the existing local data directory (no duplicate copy) and saves only local raw numeric logs. The repo contains sanitized aggregate numeric results.
