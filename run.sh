#!/usr/bin/env bash
# Launcher script for strata-localai-backend
#
# Usage:
#   ./run.sh [--addr 127.0.0.1:50051]
#
# Environment variables:
#   RUST_LOG      - Logging level (default: debug; the binary itself falls back to info)
#   LOG_FILE      - Log file name in the working directory (default: server.log)
#
# Notes:
#   - CONFIG_PATH is still exported below for legacy compatibility with the
#     old Python bridge; the Rust binary ignores it (model config arrives
#     via gRPC ModelOptions).
#   - The listen address is set only via --addr; there is no LISTEN_ADDR fallback.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CURDIR=$(dirname "$(realpath "$0")")

# Set defaults
export LD_LIBRARY_PATH=./lib/
export PATH=./:./.venv/bin/:$PATH
export CONFIG_PATH="${CONFIG_PATH:-${SCRIPT_DIR}/models.json}"
export RUST_LOG="${RUST_LOG:-debug}"

echo "Starting strata-localai-backend..."
echo "  Curdir:  ${CURDIR}"
echo "  Python3 binary:  $(which python3)"
echo "  Config:  ${CONFIG_PATH}"
echo "  Params:  $@"
echo "  Log:     ${RUST_LOG}"

# Debug mode: if lldb-server is present, run the backend under it
LLDB="./lldb-server"
if [ -x "$LLDB" ]; then
	echo "  LLDB:    debug build detected, starting under lldb-server"
	exec "$LLDB" g 0.0.0.0:8888 -- ./strata-localai-backend "$@"
else
	exec "./strata-localai-backend" "$@"
fi
