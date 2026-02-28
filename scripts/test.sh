#!/usr/bin/env bash
# Run tests.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "==> Running tests"
cd "$PROJECT_DIR/build" && ctest --output-on-failure "$@"
