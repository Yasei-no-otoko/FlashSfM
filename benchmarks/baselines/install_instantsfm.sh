#!/bin/bash
# InstantSfM and COLMAP 4.2 (which contains GLOMAP). InstantSfM per its README (conda + pip install -e . + bae), CUDA 13 versions as in its Dockerfile. Installs into toolchain/instantsfm (or $ISFM_HOME), about 25 GB.
set -exo pipefail; H=$(cd "$(dirname "$0")/../.." && pwd); I=${ISFM_HOME:-$H/toolchain/instantsfm}; mkdir -p $I; I=$(cd $I && pwd -P)
export MAMBA_ROOT_PREFIX=$I/mamba PIP_CACHE_DIR=$I/pipcache TMPDIR=$I/tmp; mkdir -p $TMPDIR
MM=$H/toolchain/micromamba
$MM create -y -n instantsfm -c conda-forge python=3.12 pip git "suitesparse=5.10" "cuda-version=13.0" cuda-nvcc cuda-cudart-dev cuda-libraries-dev cuda-profiler-api gxx_linux-64 cmake ninja
CONDA_OVERRIDE_CUDA=12.9 $MM create -y -n colmap -c conda-forge colmap
E=$MAMBA_ROOT_PREFIX/envs/instantsfm; export CONDA_PREFIX=$E PATH=$E/bin:$PATH
$MAMBA_ROOT_PREFIX/envs/colmap/bin/colmap help | head -3
python -m pip install "torch==2.9.1" torchvision --index-url https://download.pytorch.org/whl/cu130
python -m pip install "nvidia-cudss-cu13<=0.7.1.6" "setuptools>=75.8,<81" wheel
export SUITESPARSE_INCLUDE_DIR=$E/include/suitesparse SUITESPARSE_LIBRARY_DIR=$E/lib
export CUDA_HOME=$E TORCH_CUDA_ARCH_LIST=8.9 FUSED_SSIM_FORCE_CUDA=1 MAX_JOBS=6
export CC=$E/bin/x86_64-conda-linux-gnu-gcc CXX=$E/bin/x86_64-conda-linux-gnu-g++
S=$E/lib/python3.12/site-packages/nvidia/cu13; export CPATH=$E/targets/x86_64-linux/include:$S/include LIBRARY_PATH=$S/lib:$E/lib
bash $H/setup/third_party.sh InstantSfM; cp $H/benchmarks/baselines/instantsfm_calibrated.py $H/third_party/InstantSfM/instantsfm/config/calibrated.py; cd $H/third_party/InstantSfM
python -m pip install --no-build-isolation "git+https://github.com/rahul-goel/fused-ssim"
python -m pip install -e .
python -m pip install --no-build-isolation "git+https://github.com/sair-lab/bae.git"
python -c "import torch,bae,instantsfm;print(torch.__version__,torch.version.cuda,torch.cuda.is_available())"
which ins-feat ins-sfm; echo INSTALL_OK
