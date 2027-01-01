# Radeon 8060S Vulkan tracks and InstantGS EMA gates

MS-S1 Max Radeon 8060S, Vulkan SDK 1.4.370.0, ROCm 10.4 HIP comparison. Native Vulkan tracker tested on real Mip-NeRF360 Bicycle inputs: 1,589,248 feature nodes, 2,789 image pairs, 100% root/component agreement against the existing HIP call. 193 registered cameras, 15,636 tracks. Median of three Vulkan calls: GPU 0.62932 ms, synchronous wrapper 4.2546 ms; one HIP synchronous call 1.5131 ms. Transfer of HIP inputs to host takes an additional 2.2058 ms. Thus Vulkan is not an end-to-end win with this bridge; default HIP remains unchanged. Raw log: `vulkan/benchmarks/tracks_real_bicycle.json`.

InstantGS EMA commit/rescale: standalone native Vulkan kernel, float32 FMA and explicit binary16 round-to-nearest-even residual packing. Synthetic N=1,31,257,100000, five runs per operation; every output byte equals the mathematical CPU reference. At 100000 entries median GPU 0.06452 ms commit / 0.01756 ms rescale; synchronous wrapper 0.4376 / 0.3701 ms. SPIR-V validates for Vulkan 1.3. Raw log: `vulkan/benchmarks/igs_ema_synthetic.json`.

These are isolated component gates, not an integrated Vulkan InstantGS training result. Future integration must maintain GPU-resident buffers and validate paper-level accuracy and full pipeline runtime. No datasets or model weights redistributed.
