FROM ubuntu:22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN set -eux; \
    APT_OPTS="-o Acquire::Retries=3 -o Acquire::http::Timeout=15 -o Acquire::ForceIPv4=true"; \
    install_pkgs() { rm -rf /var/lib/apt/lists/* && apt-get $APT_OPTS update && apt-get $APT_OPTS install -y --no-install-recommends ca-certificates curl build-essential pkg-config; }; \
    if ! install_pkgs; then \
        sed -i 's|http://archive.ubuntu.com/ubuntu|http://azure.archive.ubuntu.com/ubuntu|g; s|http://security.ubuntu.com/ubuntu|http://azure.archive.ubuntu.com/ubuntu|g' /etc/apt/sources.list; \
        if ! install_pkgs; then \
            sed -i 's|http://azure.archive.ubuntu.com/ubuntu|http://mirrors.edge.kernel.org/ubuntu|g' /etc/apt/sources.list; \
            install_pkgs; \
        fi; \
    fi; \
    rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH

RUN curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable

WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN cargo build --release -p rinfer-cli --features cuda,nccl \
    && strip /build/target/release/rinfer

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS runtime-cuda

LABEL org.opencontainers.image.source="https://github.com/skundu42/rinfer" \
      org.opencontainers.image.description="rinfer - Unified AI inference engine (CUDA + NCCL)" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HOME=/root/.cache/huggingface \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH}

RUN set -eux; \
    APT_OPTS="-o Acquire::Retries=3 -o Acquire::http::Timeout=15 -o Acquire::ForceIPv4=true"; \
    install_pkgs() { rm -rf /var/lib/apt/lists/* && apt-get $APT_OPTS update && apt-get $APT_OPTS install -y --no-install-recommends ca-certificates curl; }; \
    if ! install_pkgs; then \
        sed -i 's|http://archive.ubuntu.com/ubuntu|http://azure.archive.ubuntu.com/ubuntu|g; s|http://security.ubuntu.com/ubuntu|http://azure.archive.ubuntu.com/ubuntu|g' /etc/apt/sources.list; \
        if ! install_pkgs; then \
            sed -i 's|http://azure.archive.ubuntu.com/ubuntu|http://mirrors.edge.kernel.org/ubuntu|g' /etc/apt/sources.list; \
            install_pkgs; \
        fi; \
    fi; \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/target/release/rinfer /usr/local/bin/rinfer

EXPOSE 8000
ENTRYPOINT ["rinfer"]
CMD ["--help"]
