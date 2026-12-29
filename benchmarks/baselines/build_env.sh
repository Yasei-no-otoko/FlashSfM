# Sourced by the install scripts: compile CUDA extensions with the compilers inside toolchain/igs
H=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); IG=$(cd "$H/toolchain/igs" && pwd -P); CU=$H/toolchain/cuda
export CUDA_HOME=$IG PATH=$IG/bin:$PATH TORCH_CUDA_ARCH_LIST=8.9 FUSED_SSIM_FORCE_CUDA=1
export CPATH=$IG/targets/x86_64-linux/include:$CU/targets/x86_64-linux/include LIBRARY_PATH=$IG/targets/x86_64-linux/lib
export CC=$IG/bin/x86_64-conda-linux-gnu-gcc CXX=$IG/bin/x86_64-conda-linux-gnu-g++
export NVCC_PREPEND_FLAGS="-ccbin $CXX"
