<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
  <img alt="rinfer - Rust Inference Engine" src="assets/logo-dark.svg" width="520">
</picture>

<p>
  <strong>Single-binary pure-Rust inference engine for LLMs, Vision-Language Models, and Diffusion on Apple Metal, NVIDIA CUDA, and CPU.</strong>
</p>

<p>
  <img src="https://img.shields.io/badge/Rust-2021%20Edition-E85D2A?style=flat-square&logo=rust&logoColor=white" alt="Rust">
  <img src="https://img.shields.io/badge/License-Apache--2.0-22D3EE?style=flat-square" alt="Apache-2.0">
  <img src="https://img.shields.io/badge/Backends-Metal%20%7C%20CUDA%20%7C%20CPU-0F172A?style=flat-square" alt="Backends">
  <img src="https://img.shields.io/badge/ML%20Frameworks-None%20(Zero)-16A34A?style=flat-square" alt="Zero ML Frameworks">
</p>

[Documentation](docs/README.md) | [Getting Started](docs/getting-started.md) | [CLI Reference](docs/cli-reference.md) | [OpenAI API](docs/openai-api.md) | [Supported Models](docs/models-and-quantization.md)

</div>

---

## Overview

`rinfer` (`rinfer-engine`) is an end-to-end text and image inference engine written from scratch in pure Rust. It compiles into a single self-contained `rinfer` binary with zero external ML framework dependencies (no `candle`, `burn`, `tch`, `ort`, or `llama.cpp` bindings). Every GPU kernel, tensor allocator, KV cache manager, tokenizer pipeline, model loader, continuous batching scheduler, and HTTP/SSE server lives inside a 12-crate Cargo workspace targeting Apple Silicon Metal, NVIDIA CUDA with NCCL, and SIMD/Accelerate CPUs.

## Key Features

- **21 Model Architecture Families**: Full 2026 vLLM family parity across dense transformers, MoE, Multi-Head Latent Attention (MLA), and hybrid recurrent architectures (`Llama`, `Llama-4`, `Qwen2 / Qwen2.5-VL`, `Qwen3 / Qwen3-MoE / Qwen3-VL`, `Qwen3.5 / 3.6 / 3.8 / Next` Gated DeltaNet, `Gemma-2`, `Gemma-3`, `Gemma-4`, `DeepSeek-V2 / V3 / V4`, `GLM-4.5 / GLM-5`, `Kimi K2 / K2.5 / K3 / Linear`, `OpenAI GPT-OSS`, `Mistral-3 / Large-3`, `NVIDIA Nemotron-H / 3`, `IBM Granite-4 Hybrid`, `MiniMax-M2 / M3`, `ERNIE-4.5 / 5`, `SmolLM3 / SmolVLM`, `Cohere Command-A / 2`, `AI21 Jamba`, and `Phi-3 / Phi-4`).
- **Multimodal Vision-Language Inference**: Native `QwenVlVisionEncoder` (2D Spatial Vision RoPE, spatial window attention, dynamic resolution patching) and `SiglipVisionEncoder` (standard MLP and Gemma 3/4 avg-pool RMSNorm projectors) with 3D M-RoPE and multimodal prefix cache hashing.
- **Diffusion and Flow-Matching Image Generation**: End-to-end `FLUX.1` (Dual + Single MMDiT blocks, QK-RMSNorm, 2D Axial RoPE, CLIP + T5) and `SDXL` / `SD 1.5` (multi-resolution UNet + cross-attention) pipelines with `FlowMatchEuler`, `EulerDiscrete`, `DDIM`, and `DPM-Solver++` schedulers, VAE decoding, and sequential stage offloading.
- **10 Weight & KV Formats**: Zero-copy memory-mapped Safetensors (single, sharded, TP-sliced) and GGUF v2/v3 loaders supporting `BF16`, `F16`, `F32`, `FP8 (E4M3)`, `Q4_0`, `Q4_K`, `Q8_0`, `AWQ (INT4)`, `GPTQ (INT4)`, and `MXFP4 (FP4 E2M1 + E8M0)`.
- **PagedAttention & Hybrid State Management**: Per-layer KV pools (`Standard`, `SharedFrom`, and recurrent `None`), Automatic Prefix Caching (APC), Copy-on-Write (CoW), host swap preemption, FP8 KV cache compression, and `HybridStatePool` for causal Conv1D and recurrent linear/SSM state.
- **Multi-GPU `TP x PP` Execution**: Tensor Parallelism across Dense, `SparseMoE` (single AllReduce per layer), and `MLA` blocks, plus micro-batched Pipeline Parallelism (`PP > 1`) backed by NCCL on NVIDIA GPUs and crossbeam shared channels locally.
- **OpenAI-Compatible Server & CLI**: Unified `rinfer` CLI (`run`, `serve`, `bench`, `image`, `inspect`, `models`), Axum HTTP/SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/images/generations`, `/v1/models`), streaming `<think>` (`reasoning_content`) and `<tool_call>` (`tool_calls`) parsing, and Prometheus `/metrics`.

---

## Quick Start

### 1. Build from Source

Requires Rust (stable toolchain). On macOS, Xcode Command Line Tools provide `xcrun metal` and `xcrun metallib` to compile shaders AOT into the binary. On Linux/Windows with NVIDIA GPUs, CUDA 12.4+ (`libcuda`, `libnvrtc`, `libcublas`) and optionally `libnccl` are loaded dynamically at runtime via `cudarc`.

```bash
git clone https://github.com/skundu42/rinfer.git
cd rinfer

# macOS Apple Silicon (Metal + Accelerate AMX CPU)
cargo build --release --bin rinfer

# NVIDIA CUDA
cargo build --release --bin rinfer --features cuda

# NVIDIA Multi-GPU CUDA + NCCL
cargo build --release --bin rinfer --features cuda,nccl
```

### 2. Run Text or Multimodal Inference

`rinfer` resolves local `.gguf` files, local HuggingFace Safetensors directories, or cached repositories from `$HF_HOME/hub` (default `~/.cache/huggingface/hub`).

```bash
# One-shot streaming generation
./target/release/rinfer run Qwen/Qwen3-0.6B \
  --device auto \
  --max-tokens 128 \
  --prompt "Explain PagedAttention in one paragraph."

# Multimodal VLM generation with an image
./target/release/rinfer run Qwen/Qwen2.5-VL-3B-Instruct \
  --image ./photo.png \
  --prompt "Describe everything visible in this image."

# Interactive REPL (supports /image <path> and prefix caching across turns)
./target/release/rinfer run Qwen/Qwen3-0.6B
```

### 3. Start the OpenAI-Compatible Server

```bash
# Serve an LLM / VLM with FP8 KV cache on port 8000
./target/release/rinfer serve Qwen/Qwen3-0.6B \
  --host 0.0.0.0 \
  --port 8000 \
  --kv-dtype fp8

# Serve an LLM and a Diffusion pipeline from one server
./target/release/rinfer serve Qwen/Qwen3-0.6B \
  --diffusion-model /path/to/flux-dir \
  --diffusion-offload \
  --port 8000
```

### 4. Generate Images & Benchmark

```bash
# Generate an image using Flow-Matching (FLUX) or DPM++ (SD/SDXL)
./target/release/rinfer image /path/to/flux-dir \
  --prompt "a misty mountain valley at dawn" \
  --size 512x512 \
  --steps 20 \
  --scheduler flowmatch \
  --output output.png

# Inspect model architecture, parameters, and KV footprint (works config-only too)
./target/release/rinfer inspect Qwen/Qwen3-0.6B

# List all 21 supported model families and quantization formats
./target/release/rinfer models

# Benchmark TTFT and concurrent throughput
./target/release/rinfer bench Qwen/Qwen3-0.6B --prompt-len 256 --gen-len 64 --concurrency 1,4,8
```

---

## Architecture

<div align="center">
  <img src="assets/architecture.svg" alt="rinfer workspace architecture" width="900">
</div>

| Crate | Responsibility |
|---|---|
| `rinfer-core` | Core `Tensor`, `Shape`, `Strides`, `DType` (including `FP8 E4M3` & `MXFP4`), `BufferPool`, `ComputeBackend`, `Communicator` |
| `rinfer-cpu` | Apple `Accelerate` AMX GEMM, NEON/SIMD GEMV, quantized matmuls, CPU PagedAttention, Conv2d, GroupNorm |
| `rinfer-metal` | `objc2-metal` unified-memory backend, AOT `rinfer.metallib`, simdgroup GEMM, batched GEMV, single-command-buffer step batching |
| `rinfer-cuda` | `cudarc` dynamic-loading runtime, `cuBLAS` `gemm_ex`, NVRTC kernels, `DecodeGraphCache`, `NcclCommunicator` |
| `rinfer-formats` | `memmap2` Safetensors (single, sharded, TP slice) and GGUF v2/v3 parsers, HuggingFace snapshot resolver |
| `rinfer-kv` | Per-layer `KvBlockPool` (`Standard` / `SharedFrom` / `None`), `HybridStatePool`, APC prefix hashing, CoW, host swap |
| `rinfer-models` | 21-family classifier, `ModelConfig`, `DecoderTransformer`, `SparseMoE`, `MultiHeadLatentAttn`, `GatedDeltaNetLayer`, `LightningLinearAttnLayer`, `Mamba2SsmLayer` |
| `rinfer-vision` | Image loader (`path`, `file://`, `http://`, base64), `QwenVlVisionEncoder` (2D RoPE + window attention), `SiglipVisionEncoder` |
| `rinfer-diffusion` | `FluxTransformer` MMDiT, `UNet2DConditionModel`, `PromptTextEncoder` (CLIP + T5), `AutoencoderKlDecoder`, 4 schedulers, sequential stage offload |
| `rinfer-engine` | `ContinuousScheduler` (chunked prefill + swap + hybrid cleanup), `StepScratchpad`, VLM embedding merge + 3D M-RoPE, `MultiDeviceExecutor` (`TP x PP`) |
| `rinfer-server` | Axum OpenAI HTTP/SSE server, `<think>` (`reasoning_content`) and `<tool_call>` (`tool_calls`) stream/non-stream parsers, `/metrics` |
| `rinfer-cli` | Unified `rinfer` CLI binary (`run`, `serve`, `bench`, `image`, `inspect`, `models`) |

---

## Performance Snapshot

Measured on **Apple M3 Pro** (`Qwen/Qwen3-0.6B`, release build):

| Benchmark | Result |
|---|---|
| `rinfer run` Metal (`bf16` KV, `temp=0`, 64 tokens) | `65.4 tok/s` |
| `rinfer run` Metal (`fp8` KV, `temp=0`, 64 tokens) | `63.4 tok/s` (`110.0ms` TTFT) |
| `rinfer bench` Metal `concurrency=1` (`256+64`) | `29.8 tok/s` |
| `rinfer bench` Metal `concurrency=4` (`256+64`) | `109.7 tok/s` aggregate (`112.2 tok/s` peak) |
| `rinfer bench` Metal `concurrency=8` (`256+64`) | `122.6 tok/s` aggregate (`127.8 tok/s` peak) |

---

## Documentation

Full guides live in [`docs/`](docs/README.md):

| Guide | Topics Covered |
|---|---|
| [Documentation Index](docs/README.md) | Overview and reading paths by role |
| [Getting Started](docs/getting-started.md) | Prerequisites, Rust feature flags, building, model resolution, first runs |
| [CLI Reference](docs/cli-reference.md) | Every `rinfer` subcommand, flag, default value, and environment variable |
| [OpenAI API & Metrics](docs/openai-api.md) | HTTP/SSE endpoints, multimodal payloads, reasoning/tool-call parsing, Prometheus `/metrics` |
| [Models & Quantization](docs/models-and-quantization.md) | All 21 model families, attention/SSM mechanisms, 10 weight/KV formats, KV sizing |
| [Vision & Diffusion](docs/vision-and-diffusion.md) | VLM patching/M-RoPE, FLUX.1 & SDXL/SD1.5 pipelines, schedulers, stage offloading |
| [Distributed & Backends](docs/distributed-and-backends.md) | `TP x PP` sharding, NCCL, Apple Metal, NVIDIA CUDA, and CPU backend tuning |
| [Internal Architecture](docs/architecture.md) | Workspace crate graph, `ComputeBackend`, Paged KV & `HybridStatePool`, scheduler, tests |
| [Branding Guidelines](docs/branding.md) | Logo lockups, color tokens, clear space, and diagram usage |

---

## License

Licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
