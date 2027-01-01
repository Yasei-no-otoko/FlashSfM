# Zen 5 CPU rotation averaging (experimental)

CPU-only Cholesky inner-product kernels: portable scalar, SSE2, AVX2/FMA and AVX-512F/FMA selected by CPU/OS feature support at runtime. Separate DLL, baseline binding is unchanged unless `FLASHSFM_RA_LIB` is set. AMD clang 24 (ROCm LLVM), `-mtune=znver5`, FP contraction explicitly off globally; explicit FMA intrinsics only in vector kernels.

Build using `python vulkan/build_zen5_ra.py --clang <ROCm clang++.exe>`. Test using `python vulkan/test_zen5_ra.py --mode avx2` (also scalar, sse2, avx512). Real pipeline select DLL via `FLASHSFM_RA_LIB`, `FLASHSFM_RA_SIMD` mode. The compiler disassembly of the actual DLL in `results/zen5_ra/disassembly.txt` shows SSE2 MULPD, FMA instructions on YMM and ZMM. Runtime selected actual 128/256/512-bit paths on Ryzen AI Max+ 395.

Synthetic rotation graphs (seed 4501, one warmup plus five alternating baseline/variant repetitions, 64/194/311/512 cameras) matched all registrations; maximum FP32 rotation matrix delta 1.11e-16, maximum reported residual error delta 0 degrees. 311 cameras AVX512 30.13 -> 12.91 ms (2.33x), 512 cameras AVX2 137.28 -> 42.91 ms (3.20x). AVX512 was not invariably fastest (47.18ms at 512). Synthetic-gate evidence is not whole-pipeline throughput. Real 4-scene A/B timing and accuracy gate is underway. Preserve the original default before acceptance.

