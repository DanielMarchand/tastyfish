#!/usr/bin/env bash
# Build tastyfish with auto-detected parallelism.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

JOBS="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"

echo "==> Building tastyfish (-j$JOBS)"
cmake --build "$PROJECT_DIR/build" -j"$JOBS" "$@"
