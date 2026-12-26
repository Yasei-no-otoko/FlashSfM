#!/bin/bash
# VGGT-mu with its reconstruction extra (LoMa matches, bundle adjustment), in an environment of its own: toolchain/vggtmu
set -eo pipefail; cd "$(dirname "$0")/../.."; bash setup/third_party.sh VGGT-Mu
uv venv -q -p 3.12 toolchain/vggtmu
VIRTUAL_ENV=$PWD/toolchain/vggtmu uv pip install torch==2.16.0 torchvision --torch-backend=cu132
VIRTUAL_ENV=$PWD/toolchain/vggtmu uv pip install -e "third_party/VGGT-Mu[reconstruction]" pycolmap==4.2.1; echo INSTALL_OK
