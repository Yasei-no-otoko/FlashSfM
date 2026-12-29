#!/bin/bash
# The original 3D Gaussian Splatting inside the InstantGS environment; its compiled modules go to toolchain/gs3d
set -eo pipefail; cd "$(dirname "$0")/../.."; bash setup/third_party.sh gaussian-splatting; source benchmarks/baselines/build_env.sh
cd third_party/gaussian-splatting/submodules
"$IG/bin/python" -m pip install --no-build-isolation --no-deps --target "$H/toolchain/gs3d" ./simple-knn ./diff-gaussian-rasterization ./fused-ssim
"$IG/bin/python" -m pip install --no-deps --target "$H/toolchain/gs3d" plyfile tqdm joblib opencv-python-headless torchvision==0.23.0; echo INSTALL_OK
