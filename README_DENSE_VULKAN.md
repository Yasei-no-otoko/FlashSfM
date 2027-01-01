# Native Vulkan dense initialization (experimental)

Port of the upstream Apache-2.0 dense point seeding kernel (csrc/dense.cu) into Vulkan GLSL compute, with matched R2 sample locations, nearest-eight inverse-depth bounds, 7×7 NCC, two-best-view score, and local search. Native Vulkan buffers, 8-bit image storage, dispatch chunks and GPU timestamps. Experimental wrapper; other stages and the default pipeline still use HIP. This is not a complete GPU-only photos-to-Gaussians system.

**Synthetic** three cameras observing known textured plane at z=5: 768 candidates, HIP/Vulkan accepted 735 each, 100% acceptance agreement, median depth context MAE 0.001649 vs 0.001649, joint xyz max delta 0.0001793, packed RGB 100% identical. Real M360 datasets: controlled five overlapping view subsets from full upstream poses per scene, 256 candidates/view, same inputs to both kernels. One warmup + five repeats per scene.

| Scene | Acceptance agreement | XYZ relative P95 | Packed RGB exact among jointly accepted | HIP wall ms | Vulkan GPU ms | Vulkan wall ms |
|---|---:|---:|---:|---:|---:|---:|
| Bicycle | 100% | 7.84e-5 | 98.39% | 3.692 | 2.245 | 3.230 |
| Room | 99.92% | 6.81e-5 | 98.91% | 3.774 | 2.347 | 3.681 |
| Kitchen | 100% | 4.55e-5 | 99.36% | 4.339 | 2.535 | 3.766 |
| Bonsai | 99.92% | 5.46e-5 | 98.91% | 3.692 | 2.387 | 3.712 |

5,118/5,120 real candidate acceptance flags agree (99.96%); the output is not bit-exact, and the controlled subsets are not novel-view quality or full 13-scene training results. Wall times: HIP reference includes GPU execution / sync / host output readback, Vulkan includes host upload, dispatch and readback; neither includes the initial full pipeline or gathering the subset. GPU timings differ from wall times. No claim of full training speed.

Build CMake Vulkan, then `python vulkan/dense.py` (synthetic) and `python vulkan/test_dense_real.py --scene bicycle` (also room, kitchen, bonsai) with existing HIP runtime DLL environment and data. Use `FLASHSFM_VK_DOT=coop` for the preceding pose pipeline. Scalar metric JSON only is retained in `results/dense_vulkan/`; no images/poses/points distributed.


## Full Bicycle scene, original dense seed budget

194 registered cameras, 1,237×822, 591,785,748 RGB bytes; 1,546 candidates per view (299,924 attempts), original 100,000 target seed preset. One warm-up and three timed repeats of the same gathered inputs. 96,995 HIP accepted vs 96,977 Vulkan accepted with 99.66925% acceptance agreement; 96,490 jointly accepted; relative XYZ error P95 0.0011953, score delta P95 0.006389, RGB exact 97.606% among joint. Vulkan GPU median 1,251.54 ms and wall 1,293.46 ms, HIP synchronized wall 1,034.82 ms. Vulkan also incurs an additional measured 605.40 ms for this one-time HIP to host staging of the full color data. The whole-scene prototype is slower and numerically non-identical; do not replace the production default. Initial controlled-subset speed is not a full scene throughput claim. Further native data sharing and dense kernel optimizations necessary.

Reproduction: `python vulkan/test_dense_full.py --scene bicycle --rep 3` with ROCm/FlashSfM library, paper data and matching shader configured as above.

