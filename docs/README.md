# Documentation

Welcome to the `rinfer-engine` documentation. `rinfer` is a standalone, zero-ML-framework Rust inference engine compiled into a single binary with native Apple Metal, NVIDIA CUDA/NCCL, and Apple Accelerate / NEON / AVX2 CPU execution paths.

---

## Guides

| Document | Scope |
|---|---|
| [Getting Started](getting-started.md) | Toolchain prerequisites, Cargo build profiles, HuggingFace resolution & `--download`, and verified quickstart runs |
| [CLI Reference](cli-reference.md) | Complete reference for `run`, `serve`, `bench`, `embed`, `transcribe`, `image`, `inspect`, and `models` |
| [OpenAI-Compatible API](openai-api.md) | HTTP/SSE endpoints (`/v1/chat/completions`, `/v1/responses`, `/v1/batches`, `/v1/embeddings`, `/v1/rerank`, `/v1/audio/*`, `/v1/images/generations`), tool calling, structured outputs, LoRA & sleep endpoints, auth, and metrics |
| [Models & Quantization](models-and-quantization.md) | All 27 supported 2026 LLM/VLM/Embedding/Reranker architecture families, weight formats, KV cache precision, and Dynamic Multi-LoRA |
| [Vision, Audio & Diffusion](vision-and-diffusion.md) | Multimodal VLM patching (`Qwen2.5-VL`, `Qwen3-VL`, `Gemma 3/4`), multi-frame video, Whisper audio encoder, and FLUX / SDXL / SD 1.5 image generation |
| [Distributed Execution & Backends](distributed-and-backends.md) | `TP x PP x EP x DP`, multi-node `TcpCommunicator`, NCCL, Disaggregated Prefill/Decode, NVMe Disk KV Offload, Metal FlashPagedAttention & CUDA Graphs |
| [Architecture](architecture.md) | Workspace crate dependency layout, end-to-end execution flow, PagedAttention/APC + hybrid recurrent state, and async output loop |
| [Branding & Visual Identity](branding.md) | Project name rationale, emblem design, color palette, typography, and SVG asset inventory |

---

## Quick Verification

```bash
# Run the full Rust workspace test suite
cargo test --workspace

# Check CUDA + NCCL compilation (does not require local CUDA hardware)
cargo check -p rinfer-cuda --features cuda,nccl
cargo check -p rinfer-cli --features cuda,nccl

# Build the optimized release binary and inspect compatibility
cargo build --release -p rinfer-cli
./target/release/rinfer models
```
