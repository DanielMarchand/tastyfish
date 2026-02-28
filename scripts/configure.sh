#!/usr/bin/env bash
# Configure the tastyfish build. Auto-detects core count for vcpkg parallelism.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

JOBS="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
export VCPKG_MAX_CONCURRENCY="$JOBS"

echo "==> Configuring tastyfish (VCPKG_MAX_CONCURRENCY=$JOBS)"

cmake -B "$PROJECT_DIR/build" -S "$PROJECT_DIR" \
    -DCMAKE_TOOLCHAIN_FILE="$PROJECT_DIR/vcpkg/scripts/buildsystems/vcpkg.cmake" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE:-RelWithDebInfo}" \
    -DTF_USE_MPI="${TF_USE_MPI:-ON}" \
    -DTF_USE_POLYSCOPE="${TF_USE_POLYSCOPE:-ON}" \
    -DTF_USE_DART="${TF_USE_DART:-ON}" \
    -DTF_BUILD_TESTS="${TF_BUILD_TESTS:-ON}" \
    -DTF_USE_CUDA="${TF_USE_CUDA:-OFF}" \
    "$@"
