# Internal Architecture

`rinfer-engine` is organized as a 12-crate pure-Rust workspace with strict separation between core tensor abstractions, compute backends, format parsers, KV/recurrent memory pools, model definitions, scheduler runtime, HTTP server, and CLI.

---

## Crate Dependency Graph

```text
rinfer-cli
 ├── rinfer-server
 │    ├── rinfer-engine
 │    │    ├── rinfer-models
 │    │    │    ├── rinfer-kv ── rinfer-core
 │    │    │    └── rinfer-formats ── rinfer-core
 │    │    ├── rinfer-vision ── rinfer-models, rinfer-formats, rinfer-core
 │    │    ├── rinfer-cpu ── rinfer-core
 │    │    ├── rinfer-metal ── rinfer-cpu, rinfer-core
 │    │    └── rinfer-cuda ── rinfer-core
 │    └── rinfer-diffusion ── rinfer-models, rinfer-formats, rinfer-core
```

---

## Core Abstractions (`rinfer-core`)

- **`Shape` & `Strides`**: Zero-allocation fixed-capacity (`MAX_DIMS = 8`) stack metadata supporting zero-copy slicing and transposes.
- **`DType` & Quant Types**: `F32`, `F16`, `BF16`, `F8E4M3` (with fast LUT dequant and software rounding), `U8`, `I32`, `U32`, `I64`, plus `QuantizedTensor` (`GgufQ4_0`, `GgufQ4K`, `GgufQ8_0`, `AwqInt4`, `GptqInt4`, `Fp8E4M3`, `MxFp4`).
- **`BufferPool` (Deferred GPU Release)**: Allocates power-of-two size buckets (`bucket_size`) and intercepts `Drop` via `defer_release` so recycled device allocations are only returned to free buckets at `end_step_and_sync()` after active GPU command buffers finish executing.
- **`ComputeBackend` Trait**: Unified synchronous-command-stream API implemented identically by `CpuBackend`, `MetalBackend`, and `CudaBackend` covering buffer lifecycle, step batching (`begin_step`, `end_step_and_sync`), GEMM/GEMV, quantized matmul, fused `add_rmsnorm`, `qk_norm_rope`, `mrope`, `silu_mul`/`gelu_mul`, `layer_norm`, `group_norm`, `ada_ln_zero`, `conv2d`, `upsample_nearest_2x`, `split_qkv`, `concat_last_dim`, `select_rows`, `argmax_rows`, `reshape_and_cache`, `paged_attention_decode`, `paged_attention_prefill`, `copy_blocks`, and `full_attention`.
- **`Communicator` Trait**: Collective interface (`rank`, `world_size`, `all_reduce_sum`, `all_gather`, `broadcast`, `send`, `recv`) with `SingleDeviceComm`, `LocalChannelComm`, and `NcclCommunicator`.

---

## KV Cache & Hybrid Recurrent State (`rinfer-kv`)

- **`KvBlockPool`**: Allocates physical cache tensors per transformer layer using `KvLayerSpec`:
  - `Standard { num_kv_heads, head_dim }`: Allocates `[num_blocks, num_kv_heads, block_size, head_dim]` K and V caches in `BF16`, `F16`, `F32`, or `F8E4M3` (with dynamic per-layer scales `k_scales`/`v_scales`).
  - `SharedFrom(layer_idx)`: Reuses physical blocks from an earlier layer (e.g. Gemma-4 KV sharing).
  - `None`: Allocates zero KV blocks for recurrent/SSM layers (Gated DeltaNet, Lightning Linear Attention, Mamba-2).
- **`KvCacheManager` & `prefix_cache`**: Tracks logical-to-physical block tables (`DEFAULT_BLOCK_SIZE = 16`), 128-bit prefix block hashes (`hash_kv_block`) combining token IDs, parent hashes, and multimodal `mm_hashes` for Automatic Prefix Caching (APC), reference-counted Copy-on-Write (`CoW`), and block eviction / host swap.
- **`HybridStatePool`**: Manages per-sequence `SeqHybridState` containing causal `Conv1dState` ring buffers and fixed-shape `RecurrentMatrixState` tensors across hybrid linear/SSM layers (`remove_seq` clears state across all distributed ranks).

---

## Scheduler & Execution Loop (`rinfer-engine`)

- **`ContinuousScheduler`**: Iteration-level scheduler merging waiting queue admission, swap-in preemption recovery, chunked prefill up to `max_num_batched_tokens`, and single-token decode into one unified `ForwardBatch` per step.
- **`StepScratchpad`**: Pre-allocated activation and workspace buffers reused across decode steps to eliminate per-step GPU heap allocations.
- **Greedy Fast Path (`forward_batch_greedy`)**: When `temperature == 0.0` without penalties or logit bias, `DecoderTransformer::forward_greedy` selects only the final token rows (`select_rows`), projects `lm_head`, and runs `backend.argmax_rows` on GPU, copying only `u32` token IDs back to the host.
- **Tokenizer & Chat Templates (`rinfer-engine/src/tokenizer.rs`)**: Loads HuggingFace `tokenizer.json` and `tokenizer_config.json`, renders Jinja2 `chat_template` via `minijinja` + `minijinja-contrib` (`pycompat`), and tracks streaming UTF-8 token deltas cleanly via `StreamingDecoder`.

---

## Testing & Parity Verification

Every backend, model family, vision encoder, diffusion pipeline, and multi-GPU runtime includes automated parity tests against CPU `F32` reference execution:

```bash
# Run full workspace suite on macOS (Metal + CPU)
cargo test --workspace

# Run NVIDIA CUDA & NCCL kernel and multi-GPU distributed parity suites (Linux/CUDA host)
RINFER_REQUIRE_MULTI_GPU=1 cargo test --release -p rinfer-cuda --features cuda,nccl
RINFER_REQUIRE_MULTI_GPU=1 cargo test --release -p rinfer-engine --features cuda,nccl
cargo test --release -p rinfer-models -p rinfer-vision -p rinfer-diffusion --features cuda
```
