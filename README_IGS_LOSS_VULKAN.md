# Experimental Vulkan InstantGS loss gradient

This ports the mathematical 3×3 zero-padded SSIM derivative and L1/L2 component of upstream InstantGS (Apache-2.0, pinned submodule) to two Vulkan compute passes. The first computes per-center derivative coefficients from FP16 vertical half2 image packing and uint8 planar targets. The second filters the coefficients and writes packed half2 gradients. Intermediate coefficients remain on-device. Explicit RNE float→half conversion reproduces the upstream rounding policy rather than implementation-defined GLSL pack rounding.

Reproduced the input packing, boundary padding, normalization and gradient scale; this is a **standalone loss-kernel reference**, not an integration with the InstantGS training loop or native Vulkan raster backward.

Independent NumPy mathematical reference and central finite differences; deterministic synthetic values, one warmup, five timings per shape, gradient scale 128. Example 4-view 180×320×3 output: 99.9469% exact FP16 gradient words per value vs CPU reference, RMSE 8.99e−8, max absolute error 4.77e−7, native GPU median 0.135ms / host wall 0.858ms. Odd and even height tests at 17×19 and 18×21: exact FP16 per-value match 99.74% and 99.78%; finite-difference reference max error 1.05e−9; max GPU error 1.20e−4 and 1.04e−4 for much larger scaled gradients. No bit-exact or training quality/speed claim. Actual CUDA fused-strip kernel not yet reproduced or measured in this test; still need equivalent GPU integration, forward/backward rasterizer, optimizer, storage and training schedule.

Build CMake Vulkan with SDK 1.4.370.0; both SPIR-V pass spirv-val. Reproduce: `python vulkan/igs_loss.py`. Raw numeric metrics `results/igs_loss_vulkan/synthetic.json`.

