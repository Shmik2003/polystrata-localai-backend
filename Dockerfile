# syntax=docker/dockerfile:1
#
# PolyStrata: Qwen3.8-Flash-Next on NVIDIA GPUs (RTX 30/40/50, 12+ GB VRAM; two or
# three cards can share one model, 8 GB each - docs/MULTI_GPU.md).
#
# The engine is compiled during docker build, so the first container start only
# downloads the model (~70 GB) and starts the server. docker build has no GPU,
# so the CUDA architectures are fixed here instead of read from nvidia-smi: the
# engine is a fat binary with a cubin per listed arch, and the runtime picks the
# one matching your card. Narrow CUDA_ARCHITECTURES to your card for a faster
# build; a card outside the set needs a rebuild with its own arch.
#
# Build:
#   docker build -t strata .
#   docker build -t strata --build-arg CUDA_ARCHITECTURES=89 .        # RTX 40 only
#
# Run (host needs an NVIDIA driver >= 580 and nvidia-container-toolkit):
#   docker run --rm --gpus all \
#     -p 8080:8080 \
#     --ulimit memlock=-1 \
#     -v strata-data:/data \
#     -e MODEL=IQ2_XS \
#     strata
#
# Setup choices are env vars, read by docker-entrypoint.sh: FAMILY, MODEL, CONTEXT,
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

FROM docker.io/nvidia/cuda:12.9.1-devel-ubuntu24.04 AS polybuild

# STRATA_EXECV=1: setup.py replaces itself with the server, so the server is PID 1
# and docker stop's SIGTERM reaches it (see setup.start). Normal Linux starts, which
# don't set it, keep spawning the server as a child.
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 LANG=C.UTF-8 STRATA_EXECV=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git libatomic1 libgomp1 \
        python3 python3-pip python3-venv unzip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/strata
COPY ./polystrata .

# RTX 20 (75), RTX 30 (86), RTX 40 (89), RTX 50 (120), plus 80 for A-series. CMakeLists
# refuses anything below 75. BUILD_VISION=0 skips the image encoder build.
ARG CUDA_ARCHITECTURES=70;75;80;86;89;120
ARG BUILD_VISION=1
ARG STRATA_ISA_FLOOR=avx
ENV STRATA_CUDA=12

RUN python3 -m venv .venv \
    && .venv/bin/pip install --no-cache-dir --upgrade pip \
    && .venv/bin/pip install --no-cache-dir -r requirements.txt

# llama.cpp at the pinned commit, then the engine and the image encoder, built
# exactly the way setup.py builds them: native code for the CPU that builds the
# image, so build it on the PC it runs on. BUILD.json is what setup.py reads to
# decide whether an engine is current: source=local with a matching src hash
# means the first start reuses it instead of recompiling.
RUN .venv/bin/python - <<'PYEOF'
import json, os, pathlib, shutil
import setup

llama = setup.get_llama_cpp()
nvcc, _ = setup.find_nvcc()
arch = os.environ.get("CUDA_ARCHITECTURES", "75;80;86;89;120").strip().strip('"').replace(",", ";")
avx_support = os.environ.get("STRATA_ISA_FLOOR", "none")
vision = "gpu" if os.environ.get("BUILD_VISION", "1") == "1" else "none"

setup.cmake_build(setup.ROOT, setup.ROOT / "build", "strata",
    ["-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_Q6K_EXPERTS=ON", "-DSTRATA_MMQ_KQUANTS=ON", "-DSTRATA_EXPERIMENTAL_SM60=ON", "-DSTRATA_BUILD_TESTS=OFF",
     f"-DCMAKE_CUDA_ARCHITECTURES={arch}", f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DSTRATA_ISA_FLOOR={avx_support}",
     f"-DSTRATA_GGML_DIR={llama}"], None, "build-strata.bat")
if vision != "none":
    setup.cmake_build(setup.ROOT / "tools" / "vision", setup.ROOT / "build-vision", "strata-vision",
        [f"-DLLAMA_DIR={llama}", "-DSTRATA_VISION_CUDA=ON", "-DSTRATA_EXPERIMENTAL_SM60=ON", "-DSTRATA_PORTABLE=OFF",
         f"-DCMAKE_CUDA_ARCHITECTURES={arch}", f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DSTRATA_ISA_FLOOR={avx_support}"], None, "build-vision.bat")

eng = setup.ROOT / "engine"
eng.mkdir(exist_ok=True)
shutil.copy2(setup.ROOT / "build" / setup.EXE, eng / setup.EXE)
if (setup.ROOT / "build" / setup.KQ_LIB).exists():      # the K-quant MMQ prompt library (UD-Q4/Q5/Q6_K_XL files)
    shutil.copy2(setup.ROOT / "build" / setup.KQ_LIB, eng / setup.KQ_LIB)
if vision != "none":
    shutil.copy2(setup.ROOT / "build-vision" / "bin" / setup.VEXE, eng / setup.VEXE)
bindir = pathlib.Path(nvcc).parent
meta = {"source": "local", "version": setup.source_version(),
        "archs": [int(a.split("-")[0]) for a in arch.split(";") if a.split("-")[0].isdigit()], "vision": vision,
        "cuda_dirs": [str(d) for d in (bindir, bindir / "x64", bindir.parent / "lib64") if d.is_dir()],
        "src": setup.source_hash(setup.ENGINE_SOURCES),
        "vision_src": setup.source_hash(setup.VISION_SOURCES) if vision != "none" else None}
(eng / "BUILD.json").write_text(json.dumps(meta, indent=1))

# Build strata-poly (the poly engine for GLM 5.3, Gemma 4, Ornith, Qwen3.6, DeepSeek V4, etc.)
# Same CMake flags as the main engine, but target is "strata-poly"; output goes to engine-poly/
poly_defs = ["-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_EXPERIMENTAL_SM60=ON",
             f"-DCMAKE_CUDA_ARCHITECTURES={arch}", f"-DSTRATA_ISA_FLOOR={avx_support}",
             f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DSTRATA_GGML_DIR={llama}"]
setup.cmake_build(setup.ROOT, setup.ROOT / "build-poly", "strata-poly",
    poly_defs, None, "build-strata-poly.bat")
poly_eng = setup.ROOT / setup.ENGINE_POLY_DIR
poly_eng.mkdir(exist_ok=True)
shutil.copy2(setup.ROOT / "build-poly" / setup.POLY_EXE, poly_eng / setup.POLY_EXE)
poly_bindir = pathlib.Path(nvcc).parent
poly_meta = {"source": "local", "version": setup.source_version(),
             "archs": [int(a.split("-")[0]) for a in arch.split(";") if a.split("-")[0].isdigit()],
             "cuda_dirs": [str(d) for d in (poly_bindir, poly_bindir / "x64", poly_bindir.parent / "lib64") if d.is_dir()],
             "src": setup.source_hash(setup.ENGINE_SOURCES)}
(poly_eng / "BUILD.json").write_text(json.dumps(poly_meta, indent=1))

shutil.rmtree("build")
shutil.rmtree("build-vision")
shutil.rmtree("build-poly")
PYEOF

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

COPY --from=polybuild /usr/local/cuda-12.9/targets/x86_64-linux/lib/libcudart.so.12 /lib/
COPY --from=polybuild /usr/local/cuda-12.9/targets/x86_64-linux/lib/libcublas.so.12 /lib/
COPY --from=polybuild /usr/lib/x86_64-linux-gnu/libstdc++.so.6 /lib/
COPY --from=polybuild /usr/lib/x86_64-linux-gnu/libdl.so.2 /lib/
COPY --from=polybuild /usr/lib/x86_64-linux-gnu/librt.so.1 /lib/
COPY --from=polybuild /usr/lib/x86_64-linux-gnu/libnccl.so.2 /lib/
COPY --from=polybuild /usr/local/cuda-12.9/targets/x86_64-linux/lib/libcublasLt.so.12 /lib/
COPY --from=polybuild /opt/strata/.venv /.venv
COPY --from=polybuild /opt/strata/engine/strata /strata
COPY --from=polybuild /opt/strata/engine/strata-vision /strata-vision
COPY --from=polybuild /opt/strata/engine-poly/strata-poly /polystrata
COPY --from=polybuild /opt/strata/engine/strata-vision /polystrata-vision
# COPY --from=polybuild /opt/strata/engine-poly/BUILD.json /polystrata-poly-build.json
# COPY --from=polybuild /opt/strata/engine/libstrata_kq.so /lib/
COPY --from=polybuild /opt/strata/engine/libstrata_kq.so /
COPY --from=polybuild /opt/strata/serve /serve
COPY --from=polybuild /opt/strata/tools/ /tools/
COPY --from=polybuild /opt/strata/.venv/lib/python3.12 /lib/python3.12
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
