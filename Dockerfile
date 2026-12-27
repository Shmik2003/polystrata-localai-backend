# syntax=docker/dockerfile:1
#
# PolyStrata: Qwen3.8-Flash-Next on NVIDIA GPUs (RTX 30/40/50, 12+ GB VRAM; two or
# three cards can share one model, 8 GB each - docs/MULTI_GPU.md).
#
# Build stages (BuildKit):
#   1a. engine-build — compiles Strata engine from polystrata/ submodule (CUDA)
#   1b. terminal     — builds Terminal release archive with Python 3.12 + serve
#   2.  builder      — compiles Rust backend (strata-localai-backend)
#   3.  scratch      — runtime image assembled from the above three stages
#
# The engine is compiled during docker build, so the first container start only
# downloads the model (~70 GB) and starts the server. docker build has no GPU,
# so the CUDA architectures are fixed here instead of read from nvidia-smi: the
# engine is a fat binary with a cubin per listed arch, and the runtime picks the
# one matching your card. Narrow CUDA_ARCHITECTURES to your card for a faster
# build; a card outside the set needs a rebuild with its own arch.
#
# Prerequisite: polystrata/ must be initialized before docker build
#   git submodule update --init polystrata
#
# Build:
#   docker build -t strata .                                        # engine only (no terminal)
#   docker build -t strata --build-arg CUDA_ARCHITECTURES=89 .      # RTX 40 only
#   docker build -t strata --build-arg BUILD_HY4=1 .                # include HY4 engine
#   docker build -t strata \                                          # full build (requires STRATA_COMMIT)
#     --build-arg STRATA_COMMIT=$(git -C polystrata rev-parse HEAD) \
#     .
#
# Run (host needs an NVIDIA driver >= 580 and nvidia-container-toolkit):
#   docker run --rm --gpus all \
#     -p 8080:8080 \
#     --ulimit memlock=-1 \
#     -v strata-data:/data \
#     -e MODEL=IQ2_XS \
#     strata
#
# Build arguments (scoped to their stage; top-level ARG DEBUG_BUILD applies to builder):
#   DEBUG_BUILD=0        — build debug binary with lldb-server (builder stage)
#   CUDA_ARCHITECTURES   — CUDA compute targets, e.g. 70;75;80;86;89;120 (engine-build)
#   BUILD_VISION=1       — build image encoder (engine-build)
#   BUILD_HY4=0          — build HY4 multi-token engine (engine-build)
#   ENGINE_VERSION=      — override engine version string (engine-build)
#   STRATA_ISA_FLOOR=avx — CPU instruction floor for portable builds (engine-build)
#   STRATA_COMMIT        — REQUIRED: 40-hex git commit of polystrata/ submodule (terminal stage)
#
# Setup choices are env vars, read by run.sh: FAMILY, MODEL, CONTEXT,
# VISION (no | yes | cpu), KV (int8 | q4_0 | k8v4), GPU (one card) or GPUS ("0,2"
# or "all", with LAYER_SPLIT), LOW_RAM (auto | on | off), HOST, PORT, API_KEY,
# GGUF_DIR (GGUF files you already have), RESIDENT_BUDGET_GIB, KV_STREAMING.
#
# Only the model files, the prepared pack, the MTP layer and the install config
# live in the /data volume; the engine is part of the image. PolyStrata loads 32-62 GB
# into RAM, so a capped container needs -e LOW_RAM=on: setup.py reads the RAM from
# /proc/meminfo, which here is the host's total, not the container's limit. Add an
# API key before exposing the port to a network: -e API_KEY=<secret>. Pass
# -e REINSTALL=1 to change the model settings later.
#
# --gpus all on a host with two usable cards: setup takes both (the layer split is
# its recommended default). Pin one card with -e GPU=0, or name them with
# -e GPUS=0,2. A volume set up for one card switches to the pair on its first start
# on a two-card host unless GPU or GPUS pins it. LOW_RAM=on runs on one card.

ARG DEBUG_BUILD=0

# ---- 1a. Engine Build (compiles Strata engine from polystrata/ submodule)
FROM docker.io/nvidia/cuda:12.9.1-devel-ubuntu24.04 AS engine-build

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PATH=/venv/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git libgomp1 libatomic1 \
        python3 python3-pip python3-venv unzip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY polystrata .

ARG CUDA_ARCHITECTURES=70;75;80;86;89;120
ARG BUILD_VISION=1
ARG BUILD_HY4=0
ARG ENGINE_VERSION=
ARG STRATA_ISA_FLOOR=avx

RUN python3 -m venv /venv && \
    /venv/bin/pip install --no-cache-dir -r terminal/requirements.txt -r terminal/requirements-build.txt

# Build engine + vision (mirrors Dockerfile.src)
RUN set -e; \
    real=""; for a in $(echo "$CUDA_ARCHITECTURES" | tr ';,' '  '); do real="$real;${a}-real"; done; real=${real#;}; \
    last=$(echo "$CUDA_ARCHITECTURES" | tr ';,' '  ' | awk '{print $NF}'); \
    sm60=OFF; for a in $(echo "$CUDA_ARCHITECTURES" | tr ';,' '  '); do if [ "$a" -lt 75 ]; then sm60=ON; fi; done; \
    hy4=OFF; [ "$BUILD_HY4" = "1" ] && hy4=ON || true; \
    /venv/bin/cmake -G Ninja -S engine -B build -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
        -DSTRATA_EXPERIMENTAL_SM60=$sm60 -DSTRATA_BUILD_HY4=$hy4 \
        -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${real};${last}-virtual" \
        -DCMAKE_CXX_FLAGS="-march=$STRATA_ISA_FLOOR"; \
    . tools/packaging/engine_targets.sh; targets="$(engine_targets /venv/bin/cmake build) strata-poly"; \
    [ "$BUILD_HY4" = "1" ] && targets="$targets strata-hy4" || true; \
    /venv/bin/cmake --build build --target $targets -j "$(nproc)"; \
    if [ "$BUILD_VISION" = "1" ]; then \
      /venv/bin/cmake -G Ninja -S terminal/tools/vision -B build-vision \
          -DSTRATA_VISION_CUDA=ON -DSTRATA_PORTABLE=ON \
          "-DCMAKE_CUDA_ARCHITECTURES=${real};${last}-virtual"; \
      /venv/bin/cmake --build build-vision --target strata-vision -j "$(nproc)"; \
    fi; \
    test -f build/strata || { echo "ERROR: engine build failed"; exit 1; }

# Package engine (collect_libs + package_engine verification, same as Dockerfile.src)
RUN set -e; \
    mkdir -p /stage /engine; \
    cp build/strata /stage/; \
    cp build/strata-poly /stage/; \
    [ -f build/strata-hy4 ] && cp build/strata-hy4 /stage/ || true; \
    [ -f build/libstrata_kq.so ] && cp build/libstrata_kq.so /stage/ || true; \
    [ -f build-vision/bin/strata-vision ] && cp build-vision/bin/strata-vision /stage/ || true; \
    ver="${ENGINE_VERSION:-$(sed -n 's/^[[:space:]]*project([^)]*VERSION[[:space:]]*\([0-9][0-9.]*\).*/\1/p' engine/CMakeLists.txt | head -1)}"; \
    cudafull=$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1); cudamajor=${cudafull%%.*}; \
    if [ "$cudamajor" = 13 ]; then mindriver=580.65; else mindriver=575.51; fi; \
    vision_archs=""; [ -f /stage/strata-vision ] && vision_archs=", \"vision_archs\": \"$CUDA_ARCHITECTURES\""; \
    echo "{\"version\": \"$ver\", \"source\": \"docker build\", \"archs\": \"$CUDA_ARCHITECTURES\", \"cuda\": \"$cudafull\", \"portable\": true${vision_archs}}" > /stage/BUILD.json; \
    python3 tools/packaging/collect_libs.py --binary build/strata --search /usr/local/cuda/lib64 --out /stage --also 'libcublasLt.so*'; \
    archs=""; for a in $(echo "$CUDA_ARCHITECTURES" | tr ';,' '  '); do archs="$archs --arch sm_$a"; done; \
    last=$(echo "$CUDA_ARCHITECTURES" | tr ';,' '  ' | awk '{print $NF}'); \
    python3 tools/packaging/package_engine.py --src /stage --backend cuda --version "$ver" --out /engine \
        $archs --arch "compute_$last" \
        --min-driver nvidia=$mindriver --variant cuda$cudamajor \
        --platform linux-x86_64 \
        --build-id "docker-source-${ver}-cuda${cudafull}" \
        --include SYSTEM-LIBS.txt --include 'libstrata_kq*' --include strata-vision; \
    for d in /engine/*/; do \
      python3 tools/packaging/package_engine.py --verify "$d"; \
      python3 tools/packaging/binary_deps.py "$d"; \
    done

# ---- 1b. Terminal Build (builds Terminal release archive with Python 3.12 + serve)
FROM ubuntu:24.04 AS terminal
ARG STRATA_COMMIT=
ENV STRATA_BUILD_COMMIT=${STRATA_COMMIT}
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

# package_terminal.py requires a 40-hex-digit commit SHA (it writes COMMIT into the archive).
# polystrata/.git is a gitdir file pointing to .git/modules/polystrata, which is not available
# inside Docker — so we require the caller to pass it explicitly.
RUN if [ -z "${STRATA_BUILD_COMMIT}" ] || ! echo "$STRATA_BUILD_COMMIT" | grep -qE '^[0-9a-f]{40}$'; then \
        echo "ERROR: STRATA_COMMIT must be passed as --build-arg."; \
        echo "Example: docker build --build-arg STRATA_COMMIT=\$(git -C polystrata rev-parse HEAD) ."; \
        exit 1; \
    fi

COPY polystrata/terminal /src/terminal
COPY polystrata/tools/packaging/package_terminal.py /src/tools/packaging/
COPY polystrata/tools/packaging/locks /src/tools/packaging/locks
COPY polystrata/engine/CMakeLists.txt /src/engine/CMakeLists.txt
COPY polystrata/engine/metal/tools/metal_repack.py /src/engine/metal/tools/
COPY polystrata/engine/metal/tools/stream_experts.py /src/engine/metal/tools/
COPY polystrata/engine/third_party/strata-gguf-py /src/engine/third_party/strata-gguf-py
COPY polystrata/docs/MANAGEMENT_PROTOCOL.md /src/docs/
COPY polystrata/docs/TERMINAL_LAUNCH.md /src/docs/
COPY polystrata/terminal/bin /src/terminal/bin
COPY polystrata/terminal/strata.py /src/terminal/
COPY polystrata/terminal/strata_control /src/terminal/strata_control
COPY polystrata/terminal/strata_cli /src/terminal/strata_cli
COPY polystrata/terminal/serve /src/terminal/serve
COPY polystrata/terminal/requirements.txt /src/terminal/
COPY polystrata/terminal/requirements-monitor.txt /src/terminal/
COPY polystrata/terminal/data /src/terminal/data
COPY polystrata/terminal/bench/prompts/standard-v1 /src/terminal/bench/prompts/standard-v1
COPY polystrata/terminal/setup.py /src/terminal/setup.py
COPY polystrata/terminal/ref/load.py /src/terminal/ref/

RUN find polystrata/terminal/tools -name '*.py' 2>/dev/null | while read f; do \
        d=$(dirname "$f"); mkdir -p "/src/$d"; cp "$f" "/src/$f"; \
    done || true

RUN python3 /src/tools/packaging/package_terminal.py --out /out --cache /cache \
 && mkdir -p /opt/strata \
 && tar -xzf /out/strata-terminal-*-linux-x86_64.tar.gz -C /opt/strata \
 && mv /opt/strata/strata-terminal-* /opt/strata/terminal \
 && /opt/strata/terminal/bin/strata --version

RUN test -f /opt/strata/terminal/third_party/strata-gguf-py/gguf/__init__.py

# Stage 1: Build
FROM docker.io/rust:1.94-slim AS builder

# Install protoc
RUN apt-get update && apt-get install -y protobuf-compiler librust-openssl-dev libssl-dev && \
    rm -rf /var/lib/apt/lists/* && \
    apt autoclean

ARG DEBUG_BUILD

# (and lldb-server for debug builds)
RUN apt-get update && \
    if [ "$DEBUG_BUILD" = "1" ]; then apt-get install -y lldb; fi && \
    rm -rf /var/lib/apt/lists/* && \
    apt autoclean


WORKDIR /app

# Copy Cargo.toml and Cargo.lock for dependency caching
COPY Cargo.toml Cargo.lock ./
COPY backend.proto ./
COPY build.rs ./
COPY src ./src

# Build the project
RUN if [ "$DEBUG_BUILD" = "1" ]; then \
        cargo build; \
    else \
        cargo build --release; \
    fi

# Prepare binary for final scratch stage
RUN if [ "$DEBUG_BUILD" = "1" ]; then \
        cp /app/target/debug/strata-localai-backend /app/strata-binary \
        && cp /usr/bin/lldb-server /app/lldb-server; \
    else \
        cp /app/target/release/strata-localai-backend /app/strata-binary \
        && : > /app/lldb-server; \
    fi

# Stage 2: Runtime
# FROM docker.io/busybox:latest
FROM scratch

# ---- 3. Runtime (scratch — LocalAI compatible)

# CUDA libraries from engine-build stage
COPY --from=engine-build /usr/local/cuda-12.9/targets/x86_64-linux/lib/libcudart.so.12 /lib/
COPY --from=engine-build /usr/local/cuda-12.9/targets/x86_64-linux/lib/libcublas.so.12 /lib/

# System libraries from Rust builder (consolidated)
COPY --from=builder /usr/lib/x86_64-linux-gnu/libstdc++.so.6 /lib/

# System libraries from engine-build stage
COPY --from=engine-build /usr/lib/x86_64-linux-gnu/libdl.so.2 /lib/
COPY --from=engine-build /usr/lib/x86_64-linux-gnu/librt.so.1 /lib/
COPY --from=engine-build /usr/lib/x86_64-linux-gnu/libnccl.so.2 /lib/
COPY --from=engine-build /usr/local/cuda-12.9/targets/x86_64-linux/lib/libcublasLt.so.12 /lib/

# Python venv (terminal stage, bundled Python 3.12)
COPY --from=terminal /opt/strata/terminal/python /.venv

# Engine binary and metadata (collect_libs.py output in /stage/)
COPY --from=engine-build /stage/strata /strata
# The bridge resolves the PolyStrata engine to "strata-poly" (the name serve/server.py's
# poly_engine() recognizes), so the image ships the binary under that name.
COPY --from=engine-build /stage/strata-poly /strata-poly
COPY --from=engine-build /stage/BUILD.json /BUILD.json

# K-quant MMQ library
# COPY --from=engine-build /stage/libstrata_kq.so /libstrata_kq.so

# Vision encoder (if built) — two destinations for compatibility
COPY --from=engine-build /stage/strata-vision /strata-vision
COPY --from=engine-build /stage/strata-vision /polystrata-vision

# HY4 engine — new pipeline names it strata-hy4, copy as strata-poly for compat
# COPY --from=engine-build /stage/strata-hy4 /strata-poly

# Terminal: serve + strata_control + tools (bundled with Python in terminal stage)
COPY --from=terminal /opt/strata/terminal/serve /serve
COPY --from=terminal /opt/strata/terminal/strata_control /strata_control
COPY --from=terminal /opt/strata/terminal/strata_cli /strata_cli
COPY --from=terminal /opt/strata/terminal/tools /tools/

# Python stdlib for healthcheck.sh and other scripts
# COPY --from=terminal /opt/strata/terminal/python/lib/python3.12 /lib/python3.12
COPY --from=builder /app/strata-binary /strata-localai-backend
COPY --from=builder /app/lldb-server /lldb-server
COPY --from=builder /usr/lib/x86_64-linux-gnu/libssl.so /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libssl.so.3 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libcrypto.so /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libcrypto.so.3 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libgcc_s.so.1 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libz.so.1 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libzstd.so.1 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libpanel.so.6 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libncurses.so.6 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libtinfo.so.6 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libform.so.6 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libxml2.so.2 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libedit.so.2 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libclang-cpp.so.19.1 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libLLVM.so.19.1 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/liblzma.so.5 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libbsd.so.0 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libffi.so.8 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libz3.so.4 /lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libmd.so.0 /lib/

COPY run.sh /run.sh
