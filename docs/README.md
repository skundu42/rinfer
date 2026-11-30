# rinfer Documentation

Welcome to the technical documentation for **`rinfer` (`rinfer-engine`)**, a zero-ML-framework, single-binary Rust inference engine for Text LLMs, Vision-Language Models (VLM), and Diffusion / Flow-Matching image generation across Apple Metal, NVIDIA CUDA, and CPU.

---

## Documentation Map

### Users & Operators
- [Getting Started](getting-started.md): Requirements, Cargo feature flags, building from source, model resolution (`HF_HOME`, `.gguf`, Safetensors), and first inference commands.
- [CLI Reference](cli-reference.md): Complete reference for `run`, `serve`, `bench`, `image`, `inspect`, and `models`, including interactive REPL commands, device strings, schedulers, and environment variables.
- [Distributed & Backends](distributed-and-backends.md): Tensor Parallelism (`TP`), Pipeline Parallelism (`PP`), NCCL multi-GPU configuration, and performance tuning across Metal, CUDA, and CPU.

### API Integrators & Application Developers
- [OpenAI API & Metrics](openai-api.md): OpenAI-compatible HTTP and SSE endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/images/generations`, `/v1/models`), streaming usage, reasoning/tool-call parsing, multimodal `image_url`, and Prometheus `/metrics`.

### Model Support & Pipelines
- [Models & Quantization](models-and-quantization.md): Full 21-family 2026 model compatibility matrix, attention/SSM mechanisms (`MLA`, `GatedDeltaNet`, `Mamba-2`, `Lightning`, `SparseMoE`), weight quantization formats (`BF16`, `F16`, `F32`, `FP8`, `Q4_0`, `Q4_K`, `Q8_0`, `AWQ`, `GPTQ`, `MXFP4`), and KV cache sizing.
- [Vision & Diffusion Pipelines](vision-and-diffusion.md): VLM image patching and 3D M-RoPE (`QwenVlVisionEncoder`, `SiglipVisionEncoder`), `FLUX.1` MMDiT and `SDXL`/`SD 1.5` UNet image generation, schedulers, synthetic pipelines, and sequential stage offloading.

### Contributors & Maintainers
- [Internal Architecture](architecture.md): 12-crate workspace design, `ComputeBackend` trait, `BufferPool` deferred release, `KvBlockPool` + `HybridStatePool`, `ContinuousScheduler`, and verification test suites.
- [Branding & Assets](branding.md): Official `rinfer` logo marks, color tokens, dark/light lockups, and architecture diagram usage.

---

## Quick Navigation by Task

| Goal | Start Here |
|---|---|
| Build `rinfer` for Apple Silicon or NVIDIA CUDA | [Getting Started](getting-started.md) |
| Launch an OpenAI-compatible server for chat, VLMs, or images | [OpenAI API & Metrics](openai-api.md) |
| Run multi-GPU inference with `--tp` and `--pp` | [Distributed & Backends](distributed-and-backends.md) |
| Check if a 2026 LLM, VLM, or quantization format is supported | [Models & Quantization](models-and-quantization.md) |
| Generate images with `rinfer image` or Diffusers directories | [Vision & Diffusion Pipelines](vision-and-diffusion.md) |
| Understand kernels, schedulers, and crate boundaries | [Internal Architecture](architecture.md) |
