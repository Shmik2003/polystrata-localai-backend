# Strata ↔ LocalAI gRPC Bridge (v3 — Rust)

A Rust gRPC bridge between [LocalAI](https://github.com/mudler/LocalAI) and [PolyStrata](https://github.com/VecSzn/PolyStrata) inference engines. Exposes PolyStrata models as OpenAI-compatible chat completions through LocalAI's gRPC backend protocol.

## Architecture

```
OpenAI-compatible client
    → LocalAI /v1/chat/completions
    → external gRPC backend on port 50051
    → Rust bridge (this project)
    → HTTP /v1/chat/completions → PolyStrata HTTP server (serve/server.py)
    → PolyStrata engine (Strata/PolyStrata --serve)
```

The Rust gRPC service manages PolyStrata HTTP server processes as child processes and communicates via the OpenAI-compatible API. No per-backend parsing or stdin/stdout protocol implementation is needed.

## Features

- **Multi-model support** — Run multiple PolyStrata models on different ports
- **Model switching** — Switch between models without restarting the bridge
- **Vision** — Forward images in OpenAI `image_url` format to PolyStrata server
- **Tool calling** — Send/receive tool calls in OpenAI format
- **Anthropic API** — Accept Anthropic Messages API format, forward to PolyStrata `/v1/messages`
- **Streaming** — SSE streaming support via `PredictStream` RPC
- **Metrics** — Generation and GPU metrics via `GetMetrics` RPC
- **Auto-discovery** — Model registry auto-discovers models from config files
- **Auto-recovery** — Automatic PolyStrata server restart on crash

## Quick Start

```bash
# Start with default config
./run.sh

# Or specify a config file
./run.sh /path/to/models.json

# Or set environment variables
CONFIG_PATH=models.json LISTEN_ADDR=0.0.0.0:50051 ./run.sh
```

## Configuration

See [docs/CONFIG.md](docs/CONFIG.md) for configuration details.

## API

See [docs/API.md](docs/API.md) for gRPC API documentation.

## Troubleshooting

See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## Docker

```bash
docker build -t strata-localai-backend .
docker run -p 50051:50051 strata-localai-backend
```
