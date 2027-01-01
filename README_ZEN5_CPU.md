# Zen 5 CPU rotation averaging (experimental)

CPU-only Cholesky inner-product kernels: portable scalar, SSE2, AVX2/FMA and AVX-512F/FMA selected by CPU/OS feature support at runtime. Separate DLL, baseline binding is unchanged unless `FLASHSFM_RA_LIB` is set. AMD clang 24 (ROCm LLVM), `-mtune=znver5`, FP contraction explicitly off globally; explicit FMA intrinsics only in vector kernels.

Build using `python vulkan/build_zen5_ra.py --clang <ROCm clang++.exe>`. Test using `python vulkan/test_zen5_ra.py --mode avx2` (also scalar, sse2, avx512). Real pipeline select DLL via `FLASHSFM_RA_LIB`, `FLASHSFM_RA_SIMD` mode. The compiler disassembly of the actual DLL in `results/zen5_ra/disassembly.txt` shows SSE2 MULPD, FMA instructions on YMM and ZMM. Runtime selected actual 128/256/512-bit paths on Ryzen AI Max+ 395.

Synthetic rotation graphs (seed 4501, one warmup plus five alternating baseline/variant repetitions, 64/194/311/512 cameras) matched all registrations; maximum FP32 rotation matrix delta 1.11e-16, maximum reported residual error delta 0 degrees. 311 cameras AVX512 30.13 -> 12.91 ms (2.33x), 512 cameras AVX2 137.28 -> 42.91 ms (3.20x). AVX512 was not invariably fastest (47.18ms at 512). Synthetic-gate evidence is not whole-pipeline throughput. Real 4-scene A/B timing and accuracy gate is underway. Preserve the original default before acceptance.


## Real-scene gate (M360, synchronized stage timing)

Four scenes, original GPU+CPU pipeline vs isolated AVX2 / AVX-512 RA; 5 timed runs each, all 60 completed. Original → AVX-512 rotation averaging median (ms): bicycle 25.14 → 16.03 (1.57x), bonsai 89.45 → 34.62 (2.58x), kitchen 68.03 → 30.82 (2.21x), room 92.11 → 38.05 (2.42x). Registration exactly matched (193 / 292 / 279 / 311 across all trials). AUC1 shifts between -0.29 and +0.01 percentage points, AUC5 shifts within 0.05 points. Original → AVX512 end-to-end medians (s): bicycle 1.02→1.01, bonsai 2.20→2.01, kitchen 2.07→2.13, room 2.28→2.30. The CPU kernel clearly improves, but whole-pipeline timing is small and variable: further repeated unsynchronized full 13-scene validation needed before promoting the alternative. Default unchanged.
Raw 60-run results: results/zen5_ra_real/.

