#!/usr/bin/env bash
# Launcher script for strata-localai-backend
#
# Usage:
#   ./run.sh [config_path]
#   CONFIG_PATH=/path/to/config.json ./run.sh
#   LISTEN_ADDR=0.0.0.0:50051 ./run.sh
#
# Environment variables:
#   CONFIG_PATH   - Path to the multi-model config JSON file (default: models.json)
#   LISTEN_ADDR   - Address to bind the gRPC server (default: 0.0.0.0:50051)
#   RUST_LOG      - Logging level (default: info)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Set defaults
export CONFIG_PATH="${CONFIG_PATH:-${SCRIPT_DIR}/models.json}"
export LISTEN_ADDR="${LISTEN_ADDR:-0.0.0.0:50051}"
export RUST_LOG="${RUST_LOG:-info}"

echo "Starting strata-localai-backend..."
echo "  Config:  ${CONFIG_PATH}"
echo "  Listen:  ${LISTEN_ADDR}"
echo "  Log:     ${RUST_LOG}"

# Try release binary first, build if needed
if [ ! -f "./target/release/strata-localai-backend" ]; then
    echo "Building release binary..."
    cargo build --release
fi
exec "./target/release/strata-localai-backend" "$@"
