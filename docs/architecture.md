# Architecture Overview

`rinfer-engine` is organized as a 12-crate Cargo workspace compiled into a single binary (`rinfer`). Each layer isolates clear responsibilities so model architectures, KV memory management, distributed transports, and HTTP serving reuse the same `ComputeBackend` and `Communicator` traits across Metal, CUDA, and CPU.

![rinfer architecture diagram](../assets/architecture.svg)

---

## Crate Dependency Graph

```text
rinfer-cli (binary: rinfer)
 ├── rinfer-server (Axum OpenAI HTTP/SSE, auth, tool/reasoning/batch handlers)
 │    ├── rinfer-engine (ContinuousScheduler, Async Output Loop, Speculative, LoRA, EP/DP, Disagg)
 │    ├── rinfer-diffusion (FLUX MMDiT, SD UNet, CLIP/T5, VAE, FlowMatch/Euler/DDIM/DPM++)
 │    └── rinfer-vision (QwenVL, SigLIP, Multi-frame Video M-RoPE, WhisperAudioEncoder)
 └── rinfer-models (27-family Registry, DecoderTransformer, BertEncoderModel, SparseMoE, MLA, Mamba2, GatedDeltaNet)
      ├── rinfer-kv (KvBlockPool, HybridStatePool, APC PrefixCache, DiskKvOffloader)
      └── rinfer-formats (memmap2 Safetensors, GGUF v2/v3, HuggingFace Resolver & Downloader)
           ├── rinfer-cuda (CUDA NVRTC JIT, cuBLAS, CudaGraph, NcclCommunicator)
           ├── rinfer-metal (objc2-metal unified memory, AOT .metallib, 1-CB batching)
           └── rinfer-cpu (Accelerate AMX, NEON/AVX2, quantized GEMV)
                └── rinfer-core (Tensor, BufferPool, DType + FP8, MXFP4, ComputeBackend, Communicator, TcpCommunicator)
```

---

## Core Design Patterns

### 1. Unified Tensor & Zero-Copy Memory (`rinfer-core`, `rinfer-kv`)

- `Tensor` holds typed GPU/CPU device pointers alongside `Shape`, `Strides`, and `DType` (`F32`, `BF16`, `F16`, `FP8 E4M3`).
- `BufferPool` tracks deferred deallocations cleanly so step scratch buffers (`StepScratchpad`) can be recycled across continuous-batching iterations with zero allocator fragmentation.
- `KvBlockPool` manages fixed-token physical blocks with Copy-on-Write (`CoW`), SHA-256 content-addressed Automatic Prefix Caching (`APC`) salted with multimodal hashes (`mm_hashes`) and LoRA adapter IDs, host swap-out, and bounded NVMe disk spillover (`DiskKvOffloader`).

### 2. Asynchronous Continuous-Batching & Speculative Loop (`rinfer-engine`)

```text
HTTP / CLI Request ──▶ Tokenize + Guided NFA / JSON Schema compile + Media Encode
                           │
                           ▼
                    ContinuousScheduler (Prefill chunking + Running decode batch + Prefix lookup)
                           │
        ┌──────────────────┴──────────────────┐
        ▼                                     ▼
Standalone / TP×PP×EP Executor         Disaggregated Prefill ─(TCP KV)─▶ Decode Worker
  (1 command buffer / CudaGraph)
        │
        ▼
  rinfer-output-loop (background thread: async UTF-8 detokenize, stop matching, logprobs, SSE emit)
```

- **Zero-alloc decode step metadata**: Hot decode loops reuse pre-allocated block tables and context-length buffers without per-step heap churn.
- **Async Output Loop (`rinfer-output-loop`)**: Detokenization, incremental UTF-8 flushing, stop-string boundary scanning, auto-cancellation on match, and SSE chunk delivery run asynchronously off the GPU dispatch thread.
- **Speculative Decoding (`SpeculativeConfig`)**: Supports `NGram` prompt/history match, `DraftModel` dual-engine lookahead, and `Mtp` head verification, rolling back rejected tokens cleanly via lossless KV truncation (`truncate_sequence`).

### 3. Composable 27-Family Model Graph (`rinfer-models`)

- **`DecoderTransformer`**: Evaluates heterogeneous layer lists combining `FullAttn`, `SlidingAttn`, `ChunkedAttn`, `MLA`, `SharedFrom(layer)`, `GatedDeltaNet`, `LightningLinearAttn`, and `Mamba-2 SSM` token mixers with Dense SwiGLU, parallel Dense+MoE, or `SparseMoE` channel mixers.
- **`BertEncoderModel`**: Dedicated bidirectional transformer for `BERT`, `RoBERTa`, `ModernBERT`, `XLM-RoBERTa` (`BGE-M3`), and cross-encoder `BGE-Reranker` tasks alongside `EncoderExecutor` (`engine.rs`) with `KvBlockPool::empty`.

---

## Directory Layout

| Path | Contents |
|---|---|
| [`crates/rinfer-core/`](file:///Users/sk/dev/rinfer-engine/crates/rinfer-core) | Tensor primitives, quantization types, `BufferPool`, `ComputeBackend`, `Communicator`, `TcpCommunicator` |
| [`crates/rinfer-cpu/`](file:///Users/sk/dev/rinfer-engine/crates/rinfer-cpu) | CPU BLAS (`Accelerate`), NEON/AVX2 kernels, quantized matmul kernels |
| [`crates/rinfer-metal/`](file:///Users/sk/dev/rinfer-engine/crates/rinfer-metal) | Metal shaders (`paged_attention.metal`, `gemv.metal`, `gemm.metal`, `quant_gemv.metal`) + Rust runtime |
| [`crates/rinfer-cuda/`](file:///Users/sk/dev/rinfer-engine/crates/rinfer-cuda) | CUDA `.cu` JIT kernels, `CudaGraph` capture/replay, `NcclCommunicator` |
| [`crates/rinfer-formats/`](file:///Users/sk/dev/rinfer-engine/crates/rinfer-formats) | Safetensors / GGUF / HuggingFace cache resolver & downloader |
| [`crates/rinfer-kv/`](file:///Users/sk/dev/rinfer-engine/crates/rinfer-kv) | `KvBlockPool`, `HybridStatePool`, APC prefix cache, `DiskKvOffloader` |
| [`crates/rinfer-models/`](file:///Users/sk/dev/rinfer-engine/crates/rinfer-models) | 27-family registry, `DecoderTransformer`, `BertEncoderModel`, `SparseMoE`, `MLA`, linear/SSM layers |
| [`crates/rinfer-engine/`](file:///Users/sk/dev/rinfer-engine/crates/rinfer-engine) | Scheduler, guided NFA/JSON FSM, speculative verification, `LoraRegistry`, `EncoderExecutor`, `DataParallelRouter`, `disagg.rs` |
| [`crates/rinfer-vision/`](file:///Users/sk/dev/rinfer-engine/crates/rinfer-vision) | Image/video patching, `QwenVlVisionEncoder`, `SiglipVisionEncoder`, `WhisperAudioEncoder`, WAV + FFT |
| [`crates/rinfer-diffusion/`](file:///Users/sk/dev/rinfer-engine/crates/rinfer-diffusion) | `FluxTransformer`, `UNet2DConditionModel`, `ClipTextEncoder`/`T5TextEncoder`, `AutoencoderKlDecoder` |
| [`crates/rinfer-server/`](file:///Users/sk/dev/rinfer-engine/crates/rinfer-server) | Axum OpenAI HTTP/SSE router, auth middleware, batch queue, reasoning & tool-call parsers |
| [`crates/rinfer-cli/`](file:///Users/sk/dev/rinfer-engine/crates/rinfer-cli) | `rinfer` CLI binary entry point |
