#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NATIVE_DIR="${REPO_ROOT}/src/main/native"
OUT_DIR="${REPO_ROOT}/target/native"
CUDA_ARCH="${CUDA_ARCH:-86}"

if [[ -z "${JAVA_HOME:-}" ]]; then
  JAVA_HOME="$(dirname "$(dirname "$(readlink -f "$(which javac)")")")"
fi

mkdir -p "${OUT_DIR}"
nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC \
  -gencode "arch=compute_${CUDA_ARCH},code=sm_${CUDA_ARCH}" \
  -gencode "arch=compute_${CUDA_ARCH},code=compute_${CUDA_ARCH}" \
  -I"${NATIVE_DIR}" \
  -I"${JAVA_HOME}/include" \
  -I"${JAVA_HOME}/include/linux" \
  "${NATIVE_DIR}/cuda_io.cu" \
  "${NATIVE_DIR}/jni_cuda_io.cpp" \
  -o "${OUT_DIR}/libccg_cuda_io.so"

echo "Successfully built: ${OUT_DIR}/libccg_cuda_io.so"
