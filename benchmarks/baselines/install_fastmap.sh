#!/bin/bash
# FastMap inside the InstantGS environment (toolchain/igs); its few extra packages go to toolchain/fastmap
set -eo pipefail; cd "$(dirname "$0")/../.."; bash setup/third_party.sh fastmap; source benchmarks/baselines/build_env.sh
"$IG/bin/python" -m pip install --no-deps --target "$H/toolchain/fastmap" dacite==1.9.3 loguru==0.8.0 prettytable==3.19.0 psutil==7.2.2 "pyglet==1.5.31" pyyaml==6.0.5 trimesh==5.2.6 wcwidth==0.9.6
cd third_party/fastmap; "$IG/bin/python" setup.py build_ext --inplace; echo INSTALL_OK
