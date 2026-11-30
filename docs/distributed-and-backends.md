# Distributed Execution & Compute Backends

`rinfer-engine` supports multi-GPU Tensor Parallelism (`TP`), Pipeline Parallelism (`PP`), and hybrid `TP x PP` execution alongside platform-native backends for Apple Metal, NVIDIA CUDA, and CPU.

---

## Multi-GPU `TP x PP` Architecture

### 2D Process Grid & Communicators

`ParallelConfig` defines a 2D mesh of size `world = tp_size * pp_size` over `devices`:
- Each Pipeline Stage (`pp_r` in `0..pp_size`) hosts a Tensor-Parallel group of `tp_size` ranks (`tp_comms[pp_r][0..tp_size]`).
- Each Tensor-Parallel lane (`tp_r` in `0..tp_size`) connects corresponding stages across `pp_size` pipeline stages (`pp_comms[tp_r][0..pp_size]`).
- On Linux/Windows built with `--features nccl` and distinct CUDA ordinals, `build_2d_comms` initializes `NcclCommunicator::from_streams` sharing each worker's CUDA stream (`CudaBackend::stream()`), eliminating cross-stream host stalls.
- When running on CPU, Apple Metal, or virtual multi-rank setups, `LocalChannelComm` executes all-reduce, all-gather, broadcast, and point-to-point send/recv over lock-free crossbeam channels.

### Tensor Parallel Sharding (`--tp`)

| Layer Component | Sharding Strategy | Collective per Layer |
|---|---|---|
| Attention `Q / K / V` & Output | `Q`, `K`, `V` column-sharded across heads (`ParallelMode::ColumnParallel`); `O_proj` row-sharded (`ParallelMode::RowParallel`) | 1 `all_reduce_sum` |
| Dense MLP (`SwiGLU` / `GeGLU`) | `gate_proj` and `up_proj` column-sharded; `down_proj` row-sharded | 1 `all_reduce_sum` |
| `SparseMoE` | Experts keep full router logits (`Replicated`), shard `gate_proj`/`up_proj` column-wise (`ParallelMode::ColumnParallel`), shard `down_proj` along input dimension (`dim=1`) | 1 `all_reduce_sum` at end of `SparseMoE::forward` |
| `MultiHeadLatentAttn` (`MLA`) | Shards attention heads across TP ranks (`q_b_proj`, `kv_b_proj`, `o_proj`) | 1 `all_reduce_sum` |
| Weight Loading (`rinfer-formats`) | `TensorSlice::new_tp` slices weights directly from mmap Safetensors at load time | No full weight copy per worker |

### Pipeline Parallel Micro-Batching (`--pp`)

When `pp_size > 1`, `DecoderTransformer` partitions transformer layers evenly across stages (`stage_layer_range`). Intermediate activations travel stage-to-stage (`send` -> `recv`), and `MultiDeviceExecutor` calls `split_batch_into_microbatches` to split multi-sequence batches (mixed prefills and decodes) into up to `pp_size` disjoint micro-batches, overlapping stage compute and gathering logits back in original sequence order.

### Synchronized KV Swap & Hybrid State Cleanup

All `MultiDeviceExecutor` workers execute rank-synchronized commands for:
- `SwapOut` / `SwapIn`: Extracts and restores paged KV blocks in lockstep across all `tp * pp` workers during memory preemption.
- `FreeSeqState`: Frees `HybridStatePool` Conv1D/recurrent states and any swapped KV host buffers on every rank when a sequence finishes or is aborted.

### Multi-GPU CLI Usage

```bash
# 2-GPU Tensor Parallelism on CUDA:0 and CUDA:1
./target/release/rinfer serve Qwen/Qwen3-0.6B \
  --device cuda \
  --tp 2 \
  --devices cuda:0,cuda:1

# 2x2 TP x PP across 4 CUDA GPUs
./target/release/rinfer run Qwen/Qwen3-0.6B \
  --device cuda \
  --tp 2 \
  --pp 2 \
  --devices cuda:0,cuda:1,cuda:2,cuda:3 \
  --prompt "Explain 2D parallelism."

# Benchmarking TP=2 scaling
./target/release/rinfer bench Qwen/Qwen3-0.6B \
  --device cuda \
  --tp 2 \
  --prompt-len 256 \
  --gen-len 64 \
  --concurrency 4
```

---

## Compute Backends

### Apple Metal (`rinfer-metal`)

- Uses `objc2-metal` unified memory (`MTLResourceStorageModeShared`) so CPU and GPU share physical memory without PCIe copies.
- Compiles `.metal` kernels AOT at build time via `xcrun metal -std=metal3.1 -O3 -ffast-math` into `rinfer.metallib` embedded directly in the binary.
- `MetalContext::prewarm_core_pipelines()` pre-compiles core compute pipeline states (`PSO`) at startup.
- Batches an entire forward step into a single `MTLCommandBuffer` (`begin_step()` / `end_step_and_sync()`).
- Includes `copy_bytes_kernel` (float4 vectorized GPU copies without host sync), `gemv_generic`, `gemv_batched_4`, `gemv_batched_8`, `32x32x32` simdgroup `gemm_f16_f16` / `gemm_bf16_bf16`, quantized GEMVs (`Q4_0`, `Q4_K`, `Q8_0`, `AWQ`, `GPTQ`, `FP8`, `MXFP4`), `paged_attention_v1`/`v2`/`prefill` up to `head_dim <= 512`, `mrope_kernel`, and `argmax_rows_kernel`.

### NVIDIA CUDA & NCCL (`rinfer-cuda`)

- Dynamically loads `libcuda`, `libnvrtc`, `libcublas`, and `libnccl` at runtime via `cudarc` (`--features cuda` / `--features cuda,nccl`).
- Compiles kernels (`common.cuh`, `gemv_quant.cu`, `paged_attention.cu`, `elementwise.cu`) via NVRTC JIT with fast math enabled (`CompileOptions { use_fast_math: Some(true), .. }`).
- Dispatches `gemv_generic` / `gemv_batched` for small `M <= 8` and `cuBLAS` `gemm_ex` (Tensor Cores with `CUBLAS_COMPUTE_32F`) for prefill (`M > 8`).
- Binds CUDA primary contexts cleanly on multi-GPU worker threads (`bind_to_thread()`) before cuBLAS and NCCL operations.
- Supports `F32`, `F16`, and `BF16` native NCCL `all_reduce_in_place` and general arbitrary-dimension `all_gather` (direct fast path for `dim=0`, staging repack for `dim > 0`).

### CPU (`rinfer-cpu`)

- Uses Apple `Accelerate` `cblas_sgemm` (AMX) on macOS for compute-bound prefill (`M > 4`), and a Rayon-parallel tiled fallback on Linux/other targets.
- Uses ARM NEON intrinsics (`dot_f32_neon`, `dot_f32_bf16_neon`) and Rayon row-parallel execution for decode (`M <= 4`) without expanding BF16/F16 or quantized weights into temporary F32 matrices.
- Provides a full scalar/SIMD reference implementation for every `ComputeBackend` op, used directly by automated parity test suites to validate Metal and CUDA numerical accuracy.
