<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
  <img alt="rinfer" src="assets/logo-dark.svg" width="360">
</picture>

<p>
  <strong>Single-binary pure-Rust inference engine for LLMs, VLMs, Audio, Embeddings, and Diffusion.</strong>
</p>

<p>
  <img src="https://img.shields.io/badge/Rust-2021-E85D2A?style=flat-square&logo=rust&logoColor=white" alt="Rust">
  <img src="https://img.shields.io/badge/Backends-Metal%20%7C%20CUDA%20%7C%20CPU-0F172A?style=flat-square" alt="Backends">
  <img src="https://img.shields.io/badge/ML%20Frameworks-Zero-16A34A?style=flat-square" alt="Zero Dependencies">
  <img src="https://img.shields.io/badge/License-Apache--2.0-22D3EE?style=flat-square" alt="Apache-2.0">
</p>

[Docs](docs/README.md) &middot; [Quickstart](#quickstart) &middot; [API Reference](docs/openai-api.md) &middot; [Supported Models](docs/models-and-quantization.md)

</div>

---

`rinfer` (`rinfer-engine`) builds a single self-contained binary with custom Metal, CUDA, and CPU kernels and zero external ML framework dependencies (`candle`, `burn`, `tch`, `ort`, or `llama.cpp`).

## Highlights

- **27 Model Families**: Dense, Sparse/Fine-Grained MoE, MLA, Gated DeltaNet, Mamba-2, Lightning Linear Attention, and bidirectional BERT/RoBERTa encoders ([full matrix](docs/models-and-quantization.md)).
- **vLLM-Grade Decoding**: Chunked prefill, PagedAttention (BF16/F16/FP8), Automatic Prefix Caching (APC), NVMe L2 KV offload, speculative decoding (`ngram`, `draft`, `mtp`), and JSON Schema/regex guided decoding.
- **Multi-LoRA & Sleep/Reload**: Hot-load PEFT adapters via HTTP with batched SGMV execution and isolated APC namespaces, plus `/sleep`, `/wake_up`, and zero-downtime weight reloads.
- **Full OpenAI & Multimodal API**: Chat, Responses, Batches, Embeddings (Matryoshka/float/base64), Rerank/Score/Pooling, Whisper Audio (`input_audio`, `/v1/audio/*`), multi-frame Video 3D M-RoPE, and FLUX/SDXL Diffusion.
- **Distributed Serving**: Tensor (`--tp`), Expert (`--ep`), Pipeline (`--pp`), and Data Parallelism (`--dp`), NCCL, full-mesh TCP multi-node collectives, and disaggregated Prefill/Decode.
- **Hardware Kernels**: AOT Apple Metal (FlashPagedAttention prefill, 4-row SIMD GEMV), CUDA Graphs with dynamic W8A8 FP8 cuBLAS/NVRTC kernels, and Apple Accelerate AMX CPU fallbacks.

## Quickstart

```bash
# Build (macOS Metal+CPU, or pass --features cuda / --features cuda,nccl on NVIDIA)
cargo build --release --bin rinfer

# Chat & multimodal generation
rinfer run Qwen/Qwen3-0.6B --prompt "Explain PagedAttention in two sentences."
rinfer run Qwen/Qwen2.5-VL-3B-Instruct --image photo.png --prompt "Describe this image."

# OpenAI-compatible HTTP/SSE server
rinfer serve Qwen/Qwen3-0.6B --host 0.0.0.0 --port 8000 --kv-dtype fp8

# Embeddings, audio transcription, image generation, and benchmarking
rinfer embed BAAI/bge-base-en-v1.5 --input "Rust GPU inference" --dimensions 256
rinfer transcribe Qwen/Qwen2-Audio --audio clip.wav
rinfer image /path/to/flux --prompt "misty mountain valley at dawn" --steps 20 -o out.png
rinfer bench Qwen/Qwen3-0.6B --prompt-len 128 --gen-len 64 --concurrency 1,4,8
```

## Benchmarks

Apple **M3 Pro** (`Qwen/Qwen3-0.6B`, `--release`, Metal):

| Workload | Result | Notes |
|---|---|---|
| Single-stream decode (`rinfer run`) | `70.6 tok/s` (peak `79.4 tok/s`) | BF16 KV, `temp=0`, 64 tokens |
| FP8 KV decode (`--kv-dtype fp8`) | `60.3 tok/s` (`107.1ms` TTFT) | Dynamic per-layer E4M3 KV scaling |
| Concurrent `c=4` / `c=8` (`128+64`) | `167.7` / `247.5 tok/s` (peak `284.0`) | Aggregate throughput across requests |

## Architecture

<div align="center">
  <img src="assets/architecture.svg" alt="rinfer workspace architecture" width="860">
</div>

12-crate workspace covering compute kernels, formats, KV/hybrid memory, models, multimodal encoders, continuous scheduler, HTTP server, and CLI. See [Internal Architecture](docs/architecture.md).

## Documentation

- [Getting Started](docs/getting-started.md) - Prerequisites, build flags, and HuggingFace model downloads
- [CLI Reference](docs/cli-reference.md) - Subcommands (`run`, `serve`, `embed`, `transcribe`, `image`, `bench`) and flags
- [OpenAI API & Metrics](docs/openai-api.md) - Endpoints (`/v1/*`, `/rerank`, `/pooling`, `/sleep`), tool calling, Prometheus
- [Models & Quantization](docs/models-and-quantization.md) - All 27 architecture families, LoRA, GGUF/Safetensors, FP8/AWQ/GPTQ/MXFP4
- [Vision, Audio & Diffusion](docs/vision-and-diffusion.md) - Image/video M-RoPE, Whisper FFT encoder, FLUX & SDXL pipelines
- [Distributed & Backends](docs/distributed-and-backends.md) - `TP`/`PP`/`EP`/`DP`, TCP multi-node, disaggregated P/D, NVMe KV offload

## License

Licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
