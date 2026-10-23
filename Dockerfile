# Stage 1: Build
FROM rust:1.80-slim AS builder

# Install protoc
RUN apt-get update && apt-get install -y protobuf-compiler && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy Cargo.toml and Cargo.lock for dependency caching
COPY Cargo.toml Cargo.lock ./
COPY backend.proto ./
COPY build.rs ./
COPY src ./src

# Build the project
RUN cargo build --release

# Stage 2: Runtime
FROM debian:bookworm-slim

# Install Python and required dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Install grpc_health_probe for HEALTHCHECK
RUN GRPC_HEALTH_PROBE_VERSION=v0.4.24 && \
    wget -qO/bin/grpc_health_probe https://github.com/grpc-ecosystem/grpc-health-probe/releases/download/${GRPC_HEALTH_PROBE_VERSION}/grpc_health_probe-linux-amd64 && \
    chmod +x /bin/grpc_health_probe

WORKDIR /app

# Copy the compiled binary
COPY --from=builder /app/target/release/strata-localai-backend /usr/local/bin/

# Copy configuration files
COPY run.sh /app/run.sh
COPY strata-backend.example.json /app/
COPY strata-poly-backend.example.json /app/
COPY gallery /app/gallery
COPY config /app/config
COPY docs /app/docs

RUN chmod +x /app/run.sh

EXPOSE 50051

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD ["grpc_health_probe", "-addr=:50051"] || exit 1

ENTRYPOINT ["/app/run.sh"]
