# Strata / PolyStrata ↔ LocalAI gRPC Bridge (Rust)

A Rust gRPC bridge between [LocalAI](https://github.com/mudler/LocalAI) and the [Strata](https://github.com/Niko1221/Strata) and [PolyStrata](https://github.com/simplexai-labs/PolyStrata) inference engines. Exposes models as OpenAI-compatible chat completions through LocalAI's gRPC backend protocol.

This project is a Rust rewrite of the original Python bridge at [jangatzke/strata-localai-backend](https://github.com/jangatzke/strata-localai-backend). It implements the same `LoadModel` → `Predict` / `PredictStream` → `Free` lifecycle, but manages engine HTTP server processes (Strata or PolyStrata) as children and communicates via the OpenAI-compatible `/v1/chat/completions` API — no per-backend parsing or stdin/stdout protocol implementation is needed.

## Project Status

**Updated 2027-01-01.** Development is currently slow — limited maintainer availability.

- **Performance overhead from the bridge (known issue).** Every request crosses two extra hops — LocalAI → gRPC → Rust bridge → HTTP → the engine's Python server (`serve/server.py`) → engine — and the Python HTTP layer between LocalAI and the engine adds latency on top. This limits throughput below what the engine alone achieves; the RustingStrata migration in the Roadmap is expected to address it.

## Roadmap

1. **Migrate to [RustingStrata](https://github.com/RustingStudio/RustingStrata)** — a pure-Rust inference engine for GGUF models that fully covers the PolyStrata functionality this bridge relies on. Being pure Rust, it can integrate with the bridge more tightly: no CLI-argument wrangling, no internal OpenAI-like HTTP hop, fewer moving parts — which is also expected to address the performance overhead above.
2. **Strata engine support is not a priority** — it is not tested and remains as-is.

## Architecture

```text
OpenAI-compatible client
    → LocalAI /v1/chat/completions
    → gRPC backend on port 50051
    → Rust bridge (this project)
    → HTTP /v1/chat/completions → engine HTTP server (serve/server.py)
    → engine binary (strata / strata-poly), spawned by serve/server.py
      from the bridge's JSON config (exe + args fields)
```

The gRPC service manages engine HTTP server processes (Strata or PolyStrata) as child processes. `LoadModel` spawns the configured engine, waits for the health endpoint to return ready, and tracks its lifecycle. `Predict` and `PredictStream` forward requests to the engine via HTTP, parse structured content/reasoning/tool-call deltas from the response, and emit them through LocalAI's gRPC `Reply.chat_deltas`. `Free` sends a cancellation signal and cleans up resources.

## Features

- **Multi-model support** — Run multiple model instances on different ports, each with its own engine process (Strata or PolyStrata)
- **Vision** — image inputs are forwarded to the engine as OpenAI `image_url` content parts
- **Tool calling** — Send/receive tool calls; structured `ChatDelta.tool_calls` parsing
- **Streaming** — SSE streaming support via `PredictStream` RPC
- **Metrics** — Generation metrics (tokens/sec, prompt tokens, generated tokens) via `GetMetrics` RPC
- **Health monitoring** — Periodic HTTP health checks of engine processes

## Quick Start

### Build from source

```bash
# Install build dependencies (Ubuntu/Debian):
#   cargo, protobuf-compiler, libssl-dev

# Clone and build
git clone <repo>
cd polystrata-localai-backend
git submodule update --init  # pulls polystrata/ — the PolyStrata repo; its engine/ builds both strata and strata-poly binaries

cargo build --release
```

### Run

```bash
# Start with default config (listens on 0.0.0.0:50051)
./run.sh

# Bind to a different address
./run.sh --addr 127.0.0.1:50051

# Set log level
RUST_LOG=debug ./run.sh
```

### Docker Build

The `Dockerfile` uses a four-stage build to produce a minimal `scratch`-based image containing both inference engines (Strata and PolyStrata) and the Rust bridge:

```bash
# STRATA_COMMIT is REQUIRED: the terminal packaging stage needs the submodule's
# 40-hex commit SHA (polystrata/.git is a gitdir file, unavailable inside Docker).
STRATA_COMMIT=$(git -C polystrata rev-parse HEAD)

# Build with defaults (all CUDA archs, vision enabled)
docker build --build-arg STRATA_COMMIT=$STRATA_COMMIT -t strata-localai-backend .

# Narrow to your GPU architecture for a faster build
docker build --build-arg STRATA_COMMIT=$STRATA_COMMIT --build-arg CUDA_ARCHITECTURES=89 -t strata-localai-backend .

# Debug build with lldb-server included
docker build --build-arg STRATA_COMMIT=$STRATA_COMMIT --build-arg DEBUG_BUILD=1 -t strata-localai-backend .

# Skip vision encoder build (smaller image, text-only)
docker build --build-arg STRATA_COMMIT=$STRATA_COMMIT --build-arg BUILD_VISION=0 -t strata-localai-backend .
```

#### Build Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `CUDA_ARCHITECTURES` | Semicolon-separated list of CUDA compute capabilities. The engine is compiled as a fat binary with a cubin per arch; the runtime picks the matching one. Narrow to your GPU for a faster build — an unsupported card needs a rebuild. | `70;75;80;86;89;120` (RTX 20/30/40/50 + A-series) |
| `BUILD_VISION` | Whether to build the `strata-vision` image encoder (`1`) or skip it (`0`). Text-only deployments can set this to `0`. | `1` |
| `STRATA_ISA_FLOOR` | Minimum CPU instruction set for the native code that builds the image (llama.cpp, vision encoder). Set to `none` for maximum portability at the cost of performance. | `avx` |
| `DEBUG_BUILD` | Build debug binary and include `lldb-server` (`1`) or release binary without debugger (`0`). Debug build is slower but enables remote debugging via `run.sh`'s lldb integration. | `0` |
| `STRATA_COMMIT` | **Required.** 40-hex git commit of the `polystrata/` submodule, used by the terminal packaging stage. The build fails without it. | — |
| `BUILD_HY4` | Build the HY4 multi-token engine (`1`) or skip it (`0`). | `0` |
| `ENGINE_VERSION` | Override the engine version string. | version from `engine/CMakeLists.txt` |

#### Multi-Stage Build

The Dockerfile has four stages:

**Stage 1a — `engine-build` (engines)**
Based on `nvidia/cuda:12.9.1-devel-ubuntu24.04`. Compiles from the `polystrata/` submodule the engine binaries and a vision encoder:

- **`strata`** — the [Strata](https://github.com/niko1221/Strata) main inference engine with CUDA, Q6K experts, MMQ kquants, experimental SM60 support. Used by models that target the Strata architecture.
- **`strata-vision`** — image encoder (only when `BUILD_VISION=1`)
- **`strata-poly`** — the [PolyStrata](https://github.com/simplexai-labs/PolyStrata) engine for GLM 5.3, Gemma 4, Ornith, Qwen3.6, DeepSeek V4, etc. Used by models that target the PolyStrata architecture.
- **`strata-hy4`** — optional HY4 multi-token engine (only when `BUILD_HY4=1`)

Writes a `BUILD.json` metadata file (engine version, CUDA version, compiled architectures, portability flag).

**Stage 1b — `terminal` (Python serve environment)**
Based on `ubuntu:24.04`. Packages the PolyStrata terminal (`serve/server.py`, `strata_control`, tools) with a bundled Python 3.12 into a release archive. **Requires `STRATA_COMMIT`** (the submodule's 40-hex commit SHA).

**Stage 2 — `builder` (Rust bridge)**
Based on `rust:1.94-slim`. Compiles the gRPC bridge binary:
- Installs `protobuf-compiler`, OpenSSL dev headers, and optionally `lldb`
- Generates Rust types from `backend.proto` via `tonic-build`
- Release build with LTO, single codegen unit, stripping (debug when `DEBUG_BUILD=1`)

**Stage 3 — `scratch` (runtime)**
A zero-layer image. Copies only the exact shared libraries needed:
- NVIDIA CUDA runtime (`libcudart`, `libcublas`, `libcublasLt`)
- System libs: `libnccl` etc. from the engine-build stage, `libstdc++` from the builder stage
- Engine binaries (`strata` / Strata, `strata-poly` / PolyStrata, `strata-vision`, `serve`) and Python venv
- Rust bridge binary + OpenSSL/LLVM libs from builder
- `run.sh` launcher script

## Prebuilt Backends and Models

LocalAI discovers backends and models through *galleries* — YAML index files that list installable artifacts (referenced from JSON environment variables). This repository publishes two gallery indexes:

- **`gallery/backends.yaml`** — the backend gallery; registers the `polystrata` backend that model configs reference via `backend: polystrata`.
- **`gallery/index.yaml`** — the model gallery; lists ready-to-install model configurations (download URLs, checksums, and engine overrides).

LocalAI reads these galleries from two environment variables:

| Variable | Purpose |
|----------|---------|
| `LOCALAI_BACKEND_GALLERIES` | Backend galleries (JSON array of gallery entries) |
| `GALLERIES` | Model galleries (JSON array of gallery entries) |

Each variable is a JSON array with two gallery entries: the **official LocalAI gallery** (`name: localai`, served from `index.localai.io` with GitHub and OCI mirrors) and **this project's gallery** (`name: polystrata`, served from this repository) — so you keep access to all standard LocalAI models and backends alongside the project's own.

These are plain environment variables — they work in any environment that can set them (Docker Compose, Kubernetes, systemd, ...). The example values below already include both galleries.

### Docker Compose

```yaml
services:
  localai:
    image: localai/localai:latest
    ports:
      - "8080:8080"
    environment:
      LOCALAI_BACKEND_GALLERIES: '[{"url":"https://index.localai.io/backends","mirrors":["github:mudler/LocalAI/backend/index.yaml@master","oci://quay.io/go-skynet/local-ai-backends:gallery-backends"],"name":"localai","artifact_verification":{"issuer":"https://token.actions.githubusercontent.com","identity":"https://github.com/mudler/LocalAI/.github/workflows/gallery_publish.yml@refs/heads/master"}},{"url":"github:Shmik2003/polystrata-localai-backend/gallery/backends.yaml@main","name":"polystrata"}]'
      GALLERIES: '[{"url":"https://index.localai.io/models","mirrors":["github:mudler/LocalAI/gallery/index.yaml@master","oci://quay.io/go-skynet/local-ai-backends:gallery-models"],"name":"localai","artifact_verification":{"issuer":"https://token.actions.githubusercontent.com","identity":"https://github.com/mudler/LocalAI/.github/workflows/gallery_publish.yml@refs/heads/master"}},{"url":"github:Shmik2003/polystrata-localai-backend/gallery/index.yaml@main","name":"polystrata"}]'
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

### Kubernetes

```yaml
env:
  - name: LOCALAI_BACKEND_GALLERIES
    value: '[{"url":"https://index.localai.io/backends","mirrors":["github:mudler/LocalAI/backend/index.yaml@master","oci://quay.io/go-skynet/local-ai-backends:gallery-backends"],"name":"localai","artifact_verification":{"issuer":"https://token.actions.githubusercontent.com","identity":"https://github.com/mudler/LocalAI/.github/workflows/gallery_publish.yml@refs/heads/master"}},{"url":"github:Shmik2003/polystrata-localai-backend/gallery/backends.yaml@main","name":"polystrata"}]'
  - name: GALLERIES
    value: '[{"url":"https://index.localai.io/models","mirrors":["github:mudler/LocalAI/gallery/index.yaml@master","oci://quay.io/go-skynet/local-ai-backends:gallery-models"],"name":"localai","artifact_verification":{"issuer":"https://token.actions.githubusercontent.com","identity":"https://github.com/mudler/LocalAI/.github/workflows/gallery_publish.yml@refs/heads/master"}},{"url":"github:Shmik2003/polystrata-localai-backend/gallery/index.yaml@main","name":"polystrata"}]'
```

### Manual installation by URL

The backend can also be installed manually in the LocalAI Web UI by URL — paste:

```
oci://docker.io/shirmik/polystrata-localai-backend:0.0.4
```

### Prebuilt image status

> **Note:** The maintainer currently has no time to set up CI/CD, so only a single prebuilt backend image is published: `docker.io/shirmik/polystrata-localai-backend:0.0.4`. It is built for CUDA 12 and supports older GPUs such as the V100, and is compiled with `STRATA_ISA_FLOOR=x86-64-v2` — a low CPU instruction-set floor — so the engine also runs inside virtual machines with older CPU instruction sets.

## CLI Options

The binary accepts a single argument:

| Flag | Description | Default |
|------|-------------|---------|
| `--addr` / `-a` | Address to bind the gRPC server | `0.0.0.0:50051` |
| `--version` | Print version and exit | — |

The listen address is set only via `--addr`; there is no environment-variable fallback.

Example:

```bash
./strata-localai-backend --addr 127.0.0.1:50051
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `RUST_LOG` | Logging level filter | `info` (binary); `run.sh` defaults to `debug` |
| `LOG_FILE` | Log file name in the working directory | `server.log` |
| `HEALTH_CHECK_INTERVAL` | Seconds between health checks of engine processes | `30` |
| `HEALTH_CHECK_TIMEOUT` | Timeout for each health check request (seconds) | `10` |

## Configuration

The bridge receives model configuration from LocalAI through gRPC `ModelOptions` messages (generated from `backend.proto`). LocalAI loads models from YAML files in its model directory — the bridge parses these options and builds a JSON config for the engine subprocess (Strata or PolyStrata, depending on the `backend` field).

### Model YAML (LocalAI side)

LocalAI reads `.yaml` files from its model directory. The bridge expects:

```yaml
name: qwen3.6-35b-a3b-strata        # Model identity — must match across LocalAI and bridge
backend: polystrata                   # Engine selection: "strata" → Strata engine, anything else (or omitted) → PolyStrata

context_size: 64000                   # Maps to ModelOptions.ContextSize
threads: 8                            # Maps to ModelOptions.Threads

parameters:
  model: path/to/model.gguf           # GGUF model file

mmproj: path/to/mmproj.gguf           # Vision projector (ModelOptions.MMProj) — top-level key

function:
  automatic_tool_parsing_fallback: true

template:
  use_tokenizer_template: true
```

> **Note:** The `backend` field maps to LocalAI's `ModelOptions.Type`, which the bridge uses to select the engine binary. See [Engine selection](#engine-selection-modeloptionstype) for details.

### Engine selection (`backend` / `ModelOptions.Type`)

The bridge determines which engine binary to spawn from LocalAI's `ModelOptions.Type` field, which is populated from the model YAML's `backend` key:

| YAML `backend` | `ModelOptions.Type` | Engine binary used |
|----------------|--------------------|--------------------|
| (missing / empty) | `""` | **PolyStrata** (`strata-poly`) — default |
| `polystrata` | `"polystrata"` | **PolyStrata** (`strata-poly`) |
| `strata` | `"strata"` | **Strata** (`strata`) |
| any other value | (whatever LocalAI sends) | **PolyStrata** (`strata-poly`) — treated as unknown, falls back to default |

The logic in the bridge is:

```rust
// Empty Type → default to polystrata
let engine_type = if opts.type.is_empty() {
    "polystrata".to_string()
} else {
    opts.type.clone()
};

// Only "strata" selects the strata binary; everything else → PolyStrata.
// LocalAI's name stays "polystrata"; the engine binary is "strata-poly" —
// the name PolyStrata ships and serve/server.py's poly_engine() recognizes.
let engine = resolve_engine_name(&engine_type, parsed.enforce_engine.as_deref());
```

This means `backend: strata` is the **only** value that switches to the Strata engine. Any other value (including `polystrata`, missing, or unknown strings) uses PolyStrata. The `polystrata` name never reaches the engine config: the bridge resolves it to the `strata-poly` binary name internally.

#### Overriding engine selection with `enforce_engine`

The `enforce_engine` option lets you override the resolved engine name without changing the YAML's `backend` field:

```yaml
backend: strata  # LocalAI sends type="strata"
options:
  - enforce_engine:polystrata  # bridge uses strata-poly anyway
```

This is useful for development (e.g. mapping `"polystrata-dev"` to production `"polystrata"`) or when you want the YAML `backend` value to differ from the actual engine binary selected.

#### Connecting to an external server with `existing_polystrata`

Instead of spawning a local engine process, you can point the bridge at an already-running engine HTTP server:

```yaml
options:
  - existing_polystrata:http://127.0.0.1:9000
```

When this option is set, the bridge skips process spawning entirely and communicates directly with the given URL via HTTP. This is useful for:
- Running the engine in a separate container or on another host
- Using an engine instance managed by another orchestrator
- Testing without needing GPU access on the bridge host

The `host` and `port` options are ignored when `existing_polystrata` is set.

> **How options reach the engine:** known keys (the tables below) are parsed into the JSON config written to `serve/server.py` (vision, sampling defaults, `api_monitor`, `reasoning_budget_tokens`) or into the engine binary's CLI arguments (`--expert-profile`, `--conversation-cache-mib`, `--tail-skip`, `--vision`, …). Unknown keys are forwarded verbatim to the engine binary as `--kebab-case key value` arguments. The engine exits with code 2 on unknown flags — only pass flags the engine actually supports.

#### Core

| Option | Description |
|--------|-------------|
| `port:<n>` | Port for the engine HTTP server (default: 8081; ignored when `existing_polystrata` is set) |
| `host:<addr>` | Bind address for the HTTP server, must be localhost/127.0.0.1 (SSRF protection; ignored when `existing_polystrata` is set) |

#### Engine selection

| Option | Description |
|--------|-------------|
| `enforce_engine:<name>` | Override the resolved engine name (`strata` or `polystrata`; `polystrata` resolves to the `strata-poly` binary). Useful for dev-to-prod mapping. |
| `existing_polystrata:<url>` | HTTP URL of an external engine server — skip spawning, connect to an existing process instead. |

#### Expert / MoE

| Option | Description |
|--------|-------------|
| `expert_profile:<name>` | Expert profile name |
| `resident_budget_gib:<GiB>` | Resident expert budget in GiB (0 = disabled) |
| `resident_experts:<n>` | Number of resident experts |
| `mmap_experts:<n>` | Number of mmap-backed experts |
| `layer_split:<n>` | Layer split index |

#### KV Cache

| Option | Description |
|--------|-------------|
| `kv:<mode>` | VRAM mode for KV cache (e.g. `vram`, `q4_0`, `int8`, `k8v4`) |
| `kv_resident:<bool>` | Keep KV cache resident |
| `rope_scaling:<strategy>` | RoPE scaling strategy (`linear`, `yarn`, etc.) |
| `rope_scale:<float>` | RoPE scale factor |
| `vram_reserve_mib:<MiB>` | Reserve VRAM in MiB |

#### Generation

| Option | Description |
|--------|-------------|
| `mtp_layers:<n>` | Multi-token prediction layers (**strata engine only** — ignored by `strata-poly`) |
| `spec_layers:<n>` | Speculative decoding layers (**strata engine only** — ignored by `strata-poly`) |
| `spec_min_p:<float>` | Speculative min_p threshold (**strata engine only** — ignored by `strata-poly`) |
| `reasoning_budget_tokens:<n>` | Max thinking tokens per request (0 or omitted = no cap) |
| `conversation_cache_mib:<MiB>` | Conversation cache size |
| `tail_skip:<n>` | Tail skip sampling (0 = disabled) |

#### Sampling

| Option | Description |
|--------|-------------|
| `temperature:<float>` | Sampling temperature (default: 1.0) |
| `top_p:<float>` | Top-p threshold (default: 0.95) |
| `top_k:<n>` | Top-k count (default: 20) |

> Note: `min_p`, `frequency_penalty`, `presence_penalty`, and `penalty_repeat` passed via `options:` become engine-level sampling defaults (forwarded to the engine config when non-zero). Per-request values from `PredictOptions` (e.g. `min_p`, `frequency_penalty`, `presence_penalty`, `penalty`, `logit_bias`) are forwarded with each chat request.

#### System

| Option | Description |
|--------|-------------|
| `pool_workers:<n>` | Pool worker count |
| `ignore_batch:<bool>` | Ignore batch mode |
| `share_webui:<bool>` | Share WebUI port (binds to 0.0.0.0) |
| `api_monitor:<bool>` | Keep last 100 requests in memory for `/api-monitor` |

#### Vision

| Option | Description |
|--------|-------------|
| `vision:true\|false` | Enable vision encoder (required for multimodal models) |
| `vision_exe:<path>` | Path to strata-vision binary (auto-detected from engine dir) |
| `vision_gpu:true\|false` | Run encoder on GPU or CPU (default: true) |
| `vision_max_tokens:<n>` | Max tokens per image (default: 256) |
| `vision_threads:<n>` | CPU threads when gpu=false (auto: cpu_count/2) |

> The vision encoder always uses the text model's GGUF — there is no separate vision-model option. Only the mmproj projector is model-specific.

> With `engine_type: strata`, the bridge writes `--vision` into the engine args — the native engine
> refuses image requests without it — plus `--vram-reserve-mib 700` unless `vision_gpu:false` or an
> explicit `vram_reserve_mib` option is set (the reserve keeps VRAM free for the GPU encoder).
> `strata-poly` has no such flag: pictures reach it through the server's shared-memory channel, and
> passing the flag would make the engine exit with "unknown option".

### ServerConfig structure

The bridge builds an internal `ServerConfig` from LocalAI's gRPC options. Key fields:

```rust
pub struct ServerConfig {
    pub model_name: String,           // From ModelOptions.Model
    pub model_file: String,           // From ModelOptions.ModelFile (field 21); ModelPath (59) is validated separately
    pub port: u16,                    // Engine HTTP server port
    pub host: String,                 // Engine bind address
    pub engine: String,               // Engine binary name (`strata` / Strata or `strata-poly` / PolyStrata)
    pub context_length: u32,          // From ModelOptions.ContextSize
    pub gpu_id: u32,                  // GPU device index
    pub threads: u32,                 // From ModelOptions.Threads
    pub batch_size: u32,              // From ModelOptions.NBatch
    pub reasoning_budget_tokens: Option<i64>,
    pub expert_profile: Option<String>,
    pub conversation_cache_mib: Option<u32>,
    pub tail_skip: Option<u32>,
    pub vision: bool,
    pub mm_proj: Option<String>,      // Vision projector path
    pub mock_scripts: Option<Vec<String>>,  // Test mode only
    pub raw_args: HashMap<String, String>,  // Arbitrary forwarded engine args
    // ... and more
}
```

## gRPC Service

The bridge implements LocalAI's `backend.Backend` service with the following RPCs:

| RPC | Description |
|-----|-------------|
| `LoadModel` | Spawn engine HTTP server, wait for ready |
| `Predict` | Forward request via HTTP, parse and return structured response |
| `PredictStream` | Stream response chunks over HTTP SSE |
| `Free` | Cancel generation and unload the engine process |
| `Health` | Check if the bridge is responsive |
| `GetMetrics` | Return generation metrics (tokens/sec, prompt tokens, etc.) |
| `Score` | Score candidate completions through the chat engine (log-probs) |
| `Embedding` | Forward embedding requests to the engine's `/v1/embeddings` endpoint |
| `Rerank` | Rerank documents through the chat engine |
| `ModelMetadata` | Return per-model tool-call format metadata |

All other LocalAI backend RPCs (image generation, TTS, audio transcription, fine-tuning, quantization, stores, etc.) return `UNIMPLEMENTED`.

## File Structure

| Path | Purpose |
|------|---------|
| `src/bin/main.rs` | Binary entry point, CLI parsing, gRPC server startup |
| `src/lib.rs` | Library root — re-exports all modules |
| `src/backend.rs` | Generated protobuf types from `backend.proto` |
| `src/grpc/` | gRPC service implementation (Predict, LoadModel, Free, etc.) |
| `src/server_manager/` | Engine process lifecycle management (Strata or PolyStrata) |
| `src/genai_client.rs` | HTTP client for engine API communication |
| `src/metrics.rs` | Metrics collection and reporting |
| `src/error.rs` | Error types |
| `backend.proto` | LocalAI gRPC protocol definition (see license below) |
| `build.rs` | Build script — generates Rust code from proto file |
| `Cargo.toml` | Rust package manifest |
| `Dockerfile` | Multi-stage Docker build (engine + bridge in one image) |
| `run.sh` | Launcher script with environment setup |
| `gallery/` | LocalAI gallery indexes: `backends.yaml` (backend gallery) and `index.yaml` (model gallery) |

## Third-party License Notices

### backend.proto

The file `backend.proto` is copied from [LocalAI's `backend/backend.proto`](https://github.com/mudler/LocalAI/blob/main/backend/backend.proto). It defines the gRPC protocol used by LocalAI to communicate with external backends. This proto file is used solely for code generation (Rust gRPC stubs) and is **not** part of the bridge's runtime logic as a separate component — the generated Rust types are embedded in the binary.

`backend.proto` is licensed under the MIT License, copyright 2023-2025 Ettore Di Giacinto (mudler@localai.io). See [LICENSE.LocalAI](LICENSE.LocalAI) for the full license text.

### Inference engines

The `polystrata/` submodule is the [PolyStrata](https://github.com/simplexai-labs/PolyStrata) repository; its `engine/` directory builds both the [Strata](https://github.com/Niko1221/Strata) engine binary (`strata`) and the PolyStrata engine binary (`strata-poly`) — PolyStrata is built on top of Strata. Engine binaries, model weights, vision projectors, and tokenizer packs are **not** included in this repository — they must be built or obtained separately.

## Development

```bash
# Run tests (uses mock engines, no GPU required)
cargo test

# Run with debug logging
RUST_LOG=debug cargo run -- --addr 127.0.0.1:50051

# Check code
cargo clippy --all-targets --all-features
cargo fmt --check
```
