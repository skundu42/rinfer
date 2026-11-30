# Distributed Execution & Compute Backends

`rinfer` scales from a single Apple Silicon laptop or CPU workstation up to multi-GPU single-node (`NCCL`) and multi-node (`TcpCommunicator`) clusters across four orthogonal parallelism dimensions: **Tensor (`TP`)**, **Pipeline (`PP`)**, **Expert (`EP`)**, and **Data (`DP`)**.

---

## Parallelism Topologies

### 1. Tensor Parallelism (`--tp N`)

Splits attention heads (QKV column-parallel, O row-parallel) and MLP projections (gate/up column-parallel, down row-parallel) evenly across `N` ranks:
- `SparseMoE` shards routed experts across TP ranks with one `comm.all_reduce_sum` per layer.
- `MultiHeadLatentAttn` (`MLA`) shards attention heads across TP ranks.
- `LoraRegistry` SGMV shards LoRA `A`/`B` slices consistently with the host projection.

### 2. Pipeline Parallelism (`--pp N`)

Partitions transformer layers evenly across `N` pipeline stages inside `MultiDeviceExecutor`. Active sequences run micro-batched across stages while `DistributedCommand` broadcasts keep `KvBlockPool` swap-out/swap-in and `HybridStatePool` sequence cleanup strictly rank-synchronized.

### 3. Expert Parallelism (`--ep N`)

Designed for wide Mixture-of-Experts checkpoints (`SparseMoE`):
- `SparseMoE::load_ep` partitions routed experts modulo `--ep` across workers (`experts_per_rank`), while replicating shared dense experts locally.
- `SparseMoE::forward_with_ep` dispatches hidden states over `Communicator::all_to_all` to the owning rank, evaluates local experts, and gathers outputs back with a second `all_to_all`.

### 4. Data Parallelism (`--dp N`)

`rinfer serve` and `rinfer bench` can spawn `N` independent engine replicas coordinated by `DataParallelRouter` (`crates/rinfer-engine/src/dp.rs`):
- Uses FNV-1a prefix hashing so prompts with matching prefixes consistently hit the same replica's Automatic Prefix Cache (APC).
- Automatically spills over to the least-loaded replica when an engine's waiting queue exceeds threshold imbalance.

---

## Multi-Node Transport & NCCL

- **Single-Node Multi-GPU CUDA (`cuda,nccl`)**: `NcclCommunicator` dynamically resolves `libnccl.so.2`, binds directly to the active CUDA execution stream with zero host stalls, and supports `all_reduce_sum`, `broadcast`, `all_gather` (arbitrary leading dimensions), and P2P `all_to_all` (`ncclSend` / `ncclRecv` inside `ncclGroupStart` / `ncclGroupEnd`).
- **Multi-Node & Cross-Host TCP (`TcpCommunicator`)**: Pure-Rust zero-dependency coordinator + binary mesh TCP communicator (`--node-rank`, `--num-nodes`, `--master-addr <HOST:PORT>`). Supports `all_reduce_sum`, `all_gather`, `broadcast`, and `all_to_all` across nodes with automatic ring/mesh handshake and configurable payload serialization.

---

## Disaggregated Prefill / Decode Serving (`--role prefill|decode`)

Isolate Time-to-First-Token (`TTFT`) prefill bursts from latency-sensitive autoregressive decode workers using TCP KV + recurrent state handoff (`crates/rinfer-engine/src/disagg.rs`):

```bash
# Node A: dedicated Prefill worker exposing TCP KV cache transfer
rinfer serve Qwen/Qwen3-0.6B \
  --role prefill \
  --host 0.0.0.0 --port 8001 \
  --disagg-addr 0.0.0.0:9100

# Node B: dedicated Decode worker pulling KV + hybrid recurrent state from Node A
rinfer serve Qwen/Qwen3-0.6B \
  --role decode \
  --host 0.0.0.0 --port 8000 \
  --prefill-peer 10.0.0.1:9100
```

`PrefillKvServer` serializes the sequence's physical KV blocks and `SeqHybridState` (Conv1d + Recurrent Matrix states for hybrid SSM/DeltaNet models) directly to `DecodeKvClient`, which installs them into its local `KvBlockPool` and immediately runs decode step 1.

---

## NVMe Disk KV Block Offloading (`DiskKvOffloader`)

When active GPU/unified-memory KV blocks fill up under burst traffic, `DiskKvOffloader` (`crates/rinfer-kv/src/offload.rs`) evicts cold blocks to local NVMe storage up to a bounded GiB budget instead of dropping prefix caches:
- Enable with `--kv-offload-dir /mnt/nvme/rinfer-kv --kv-offload-max-gb 16`
- Preserves block content hashes so subsequent cache lookups page evicted blocks back into GPU VRAM transparently.

---

## Hardware Kernel Backends

### Apple Metal (`rinfer-metal`)

- Unified memory (`MTLStorageModeShared`) eliminates CPU-GPU copies for embeddings and sampled tokens.
- AOT-compiled `rinfer.metallib` shaders with startup PSO pre-warming (`prewarm_core_pipelines()`).
- **Single-`MTLCommandBuffer` step batching**: Entire forward passes enqueue into one command buffer before synchronizing once at step end.
- **Custom Compute Kernels**:
  - `FlashPagedAttention` tiled Metal prefill + split-K PagedAttention `v1`/`v2` up to `head_dim=512` (supporting Gemma-4 full attention).
  - 4-row-per-simdgroup BF16/F16/FP8 `gemv` and `32x32x32` simdgroup `gemm`.
  - Dynamic W8A8 FP8 matmul, fused on-GPU `SparseMoE` top-k routing + weighted combine, `mxfp4`/`awq`/`gptq`/`q4_0`/`q8_0` dequant GEMV, GPU `argmax_rows`, and 2D/3D `mrope`.

### NVIDIA CUDA (`rinfer-cuda`)

- Zero compile-time `nvcc` requirement: kernels compile JIT via `libnvrtc` and execute via `libcuda` + `libcublas` (`gemm_ex`).
- **Real `CudaGraph` Capture & Replay**: Steady-state fixed-batch decode steps capture (`cuStreamBeginCapture` / `cuStreamEndCapture`) and replay (`cuGraphLaunch`) indexed by `(batch_size, max_seq_len)` to remove CPU kernel launch overhead.
- **Kernels**: `gemv_batched`, W8A8 FP8 matmul, `mxfp4`/`q4_0`/`q8_0`/`awq`/`gptq` dequant GEMV, `paged_attention_v1`/`v2`, and fused MoE / RoPE / normalization primitives.

### CPU (`rinfer-cpu`)

- **macOS**: Apple `Accelerate` (`cblas_sgemm` on AMX) + `aarch64` NEON vector primitives.
- **Linux / Windows**: `x86_64` AVX2/FMA and portable scalar fallbacks, plus zero-materialization quantized matmuls.
