use crate::device::{DeviceId, QuantizedTensor, Tensor};
use crate::dtype::DType;
use crate::error::Result;
use crate::shape::Shape;
use serde::{Deserialize, Serialize};

/// Rotary Position Embedding pairing convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RopeStyle {
    /// Pair `(x[i], x[i + head_dim/2])` - used by Llama, Qwen2, Qwen3, Mistral, Gemma.
    NeoX,
    /// Interleaved `(x[2*i], x[2*i + 1])` - used by GPT-J / older models.
    GptJ,
}

/// Optional RoPE frequency scaling parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RopeScaling {
    None,
    Linear { factor: f32 },
    Llama3 {
        factor: f32,
        low_freq_factor: f32,
        high_freq_factor: f32,
        original_max_position_embeddings: usize,
    },
    YaRN {
        factor: f32,
        original_max_position_embeddings: usize,
        beta_fast: f32,
        beta_slow: f32,
        attention_factor: f32,
    },
    MRope {
        sections: [usize; 3],
        interleaved: bool,
    },
}

#[derive(Debug, Clone)]
pub struct RopeConfig {
    pub theta: f32,
    pub rotary_dim: usize,
    pub style: RopeStyle,
    pub scaling: RopeScaling,
}

/// 2D Convolution parameters (`NCHW` tensors).
#[derive(Debug, Clone, Copy)]
pub struct Conv2dParams {
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Default for Conv2dParams {
    fn default() -> Self {
        Self {
            stride: [1, 1],
            padding: [0, 0],
            dilation: [1, 1],
            groups: 1,
        }
    }
}

/// Synchronization handle returned by `ComputeBackend::commit_step_async`.
pub trait StepHandle: Send {
    /// Blocks the host until all asynchronous work committed in this step has completed.
    fn wait(self: Box<Self>) -> Result<()>;
}

/// Immediate synchronous handle used by backends without async step overlap.
pub struct SyncStepHandle;

impl StepHandle for SyncStepHandle {
    fn wait(self: Box<Self>) -> Result<()> {
        Ok(())
    }
}

/// Host-known per-step attention bounds pushed once per step before layer kernels run,
/// allowing backends like CUDA to skip per-layer GPU-to-CPU reads.
#[derive(Debug, Clone, Copy, Default)]
pub struct StepAttentionHints {
    pub decode_max_ctx: Option<usize>,
    pub prefill_max_q_len: Option<usize>,
    pub prefill_num_seqs: Option<usize>,
}

/// Core hardware abstraction implemented by CPU, Metal, and CUDA backends.
pub trait ComputeBackend: Send + Sync {
    fn as_any(&self) -> &dyn std::any::Any;
    fn device_id(&self) -> DeviceId;
    fn name(&self) -> &'static str;
    fn total_memory_bytes(&self) -> usize;
    fn free_memory_bytes(&self) -> usize;

    /// Begins a batched forward step (e.g. opens a single Metal command buffer).
    fn begin_step(&self) -> Result<()>;

    /// Flushes and synchronizes the current step and drains deferred buffer frees.
    fn end_step_and_sync(&self) -> Result<()>;

    /// Returns true if the backend supports non-blocking `commit_step_async`.
    fn supports_async_steps(&self) -> bool {
        false
    }

    /// Commits the current step without blocking the host, returning a handle to wait on later.
    fn commit_step_async(&self) -> Result<Box<dyn StepHandle>> {
        self.end_step_and_sync()?;
        Ok(Box::new(SyncStepHandle))
    }

    /// Provides host-known bounds for the current forward step before layer execution.
    fn set_step_attention_hints(&self, _hints: StepAttentionHints) {}

    // ---- Memory operations ----
    fn alloc(&self, shape: Shape, dtype: DType) -> Result<Tensor>;
    fn alloc_zeros(&self, shape: Shape, dtype: DType) -> Result<Tensor>;
    fn from_host_bytes(&self, bytes: &[u8], shape: Shape, dtype: DType) -> Result<Tensor>;
    /// Zero-copy creation from an owned memory-mapped region when alignment permits.
    ///
    /// # Safety
    /// `base_ptr` must remain valid for `total_len` bytes while `owner` is alive,
    /// and `byte_offset + slice_len <= total_len`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn from_mmap_slice(
        &self,
        _owner: std::sync::Arc<dyn std::any::Any + Send + Sync>,
        base_ptr: *const u8,
        total_len: usize,
        byte_offset: usize,
        slice_len: usize,
        min_align: usize,
        shape: Shape,
        dtype: DType,
    ) -> Result<Tensor> {
        let _ = (total_len, min_align);
        let slice = std::slice::from_raw_parts(base_ptr.add(byte_offset), slice_len);
        self.from_host_bytes(slice, shape, dtype)
    }
    fn copy_to_host(&self, tensor: &Tensor) -> Result<Vec<u8>>;
    fn copy_tensor(&self, src: &Tensor, dst: &mut Tensor) -> Result<()>;

    // ---- Core LLM operations ----
    /// `table [vocab, hidden]`, `token_ids [T] U32/I32` -> `out [T, hidden]`
    fn embedding_gather(&self, table: &Tensor, token_ids: &Tensor, out: &mut Tensor) -> Result<()>;

    /// Quantized embedding gather from `QuantizedTensor` table `[vocab, hidden]` -> `out [T, hidden]`.
    fn quant_embedding_gather(
        &self,
        table: &QuantizedTensor,
        token_ids: &Tensor,
        out: &mut Tensor,
    ) -> Result<()>;

    /// Dense matrix multiplication: `a [M, K] @ b_t [N, K]^T -> out [M, N]`.
    fn matmul(&self, a: &Tensor, b_t: &Tensor, out: &mut Tensor) -> Result<()>;

    /// Quantized matrix multiplication: `a [M, K] @ w [N, K]^T -> out [M, N]`.
    fn quant_matmul(&self, a: &Tensor, w: &QuantizedTensor, out: &mut Tensor) -> Result<()>;

    /// RMSNorm: `out = x / sqrt(mean(x^2) + eps) * (weight + offset)`.
    fn rmsnorm(
        &self,
        x: &Tensor,
        weight: &Tensor,
        eps: f32,
        offset: f32,
        out: &mut Tensor,
    ) -> Result<()>;

    /// Fused residual add + RMSNorm: `x += residual; norm_out = rmsnorm(x, weight, eps, offset)`.
    fn add_rmsnorm(
        &self,
        x: &mut Tensor,
        residual: &Tensor,
        weight: &Tensor,
        eps: f32,
        offset: f32,
        norm_out: &mut Tensor,
    ) -> Result<()>;

    /// Fused optional per-head QK-RMSNorm followed by RoPE on `q [T, num_q_heads, head_dim]`
    /// and `k [T, num_kv_heads, head_dim]` with `positions [T]` (U32/I32).
    fn qk_norm_rope(
        &self,
        q: &mut Tensor,
        k: &mut Tensor,
        q_norm: Option<&Tensor>,
        k_norm: Option<&Tensor>,
        positions: &Tensor,
        rope: &RopeConfig,
        eps: f32,
    ) -> Result<()>;

    /// Multimodal 3D M-RoPE on `q [T, num_q_heads, head_dim]`, `k [T, num_kv_heads, head_dim]`,
    /// with `positions_3d [3, T]` (temporal, height, width).
    fn mrope(
        &self,
        q: &mut Tensor,
        k: &mut Tensor,
        q_norm: Option<&Tensor>,
        k_norm: Option<&Tensor>,
        positions_3d: &Tensor,
        rope: &RopeConfig,
        eps: f32,
    ) -> Result<()>;

    /// Fused QKV split + optional per-head QK-RMSNorm + RoPE (1D; skipped if `rope.rotary_dim == 0`)
    /// + optional Llama 4 position-dependent query temperature scaling (`attn_temp_tuning`)
    /// + paged KV cache write (`reshape_and_cache`) in a single kernel launch.
    #[allow(clippy::too_many_arguments)]
    fn fused_qkv_norm_rope_cache(
        &self,
        qkv: &Tensor,
        q_norm_w: Option<&Tensor>,
        k_norm_w: Option<&Tensor>,
        positions: &Tensor,
        slot_mapping: &Tensor,
        rope_cfg: &RopeConfig,
        rms_eps: f32,
        attn_temp_tuning: Option<(f32, f32)>,
        kv_scale: Option<(f32, f32)>,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        q_out: &mut Tensor,
        k_cache: &mut Tensor,
        v_cache: &mut Tensor,
    ) -> Result<()>;

    /// Fused SwiGLU activation: `gate_up [T, 2*I]` -> `out [T, I]` where `out = silu(gate) * up`.
    fn silu_mul(&self, gate_up: &Tensor, out: &mut Tensor) -> Result<()>;

    /// Fused GeGLU activation (tanh approx): `gate_up [T, 2*I]` -> `out [T, I]`.
    fn gelu_mul(&self, gate_up: &Tensor, out: &mut Tensor) -> Result<()>;

    fn add_inplace(&self, a: &mut Tensor, b: &Tensor) -> Result<()>;
    fn add_bias_inplace(&self, a: &mut Tensor, bias: &Tensor) -> Result<()>;
    fn scale_inplace(&self, a: &mut Tensor, scale: f32) -> Result<()>;
    fn cast_dtype(&self, src: &Tensor, dst: &mut Tensor) -> Result<()>;

    // ---- Layout / selection / fast greedy argmax ----
    /// Splits packed `qkv [T, q_dim + k_dim + v_dim]` -> `q [T, q_dim]`, `k [T, k_dim]`, `v [T, v_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn split_qkv(
        &self,
        qkv: &Tensor,
        q_dim: usize,
        k_dim: usize,
        v_dim: usize,
        q: &mut Tensor,
        k: &mut Tensor,
        v: &mut Tensor,
    ) -> Result<()>;

    /// Concatenates `a [T, d0]` and `b [T, d1]` along the last dimension -> `out [T, d0 + d1]`.
    fn concat_last_dim(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()>;

    /// Gathers rows `indices [K]` (I32/U32) from `src [T, H]` -> `out [K, H]`.
    fn select_rows(&self, src: &Tensor, indices: &Tensor, out: &mut Tensor) -> Result<()>;

    /// Greedy argmax over last dim of `logits [rows, cols]` -> `out_ids [rows]` (U32).
    fn argmax_rows(&self, logits: &Tensor, out_ids: &mut Tensor) -> Result<()>;

    // ---- KV Cache & PagedAttention operations ----
    /// Writes `k [T, num_kv_heads, head_dim]` and `v [T, num_kv_heads, head_dim]`
    /// into paged caches `[num_blocks, num_kv_heads, block_size, head_dim]` using `slot_mapping [T]` (I32).
    fn reshape_and_cache(
        &self,
        k: &Tensor,
        v: &Tensor,
        k_cache: &mut Tensor,
        v_cache: &mut Tensor,
        slot_mapping: &Tensor,
        kv_scale: Option<(f32, f32)>,
    ) -> Result<()>;

    /// PagedAttention decode for active decode queries `q [num_seqs, num_q_heads, head_dim]`.
    fn paged_attention_decode(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        block_tables: &Tensor,
        context_lens: &Tensor,
        scale: f32,
        sliding_window: Option<usize>,
        logit_softcap: Option<f32>,
        kv_scale: Option<(f32, f32)>,
        out: &mut Tensor,
    ) -> Result<()>;

    /// Causal paged prefill attention for packed queries `q [T, num_q_heads, head_dim]`.
    /// `query_start_loc [num_seqs + 1]` (I32) marks packed token ranges; `seq_lens [num_seqs]` (I32)
    /// gives total context length per sequence (including prefix-cached tokens already in `k_cache`).
    fn paged_attention_prefill(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        block_tables: &Tensor,
        query_start_loc: &Tensor,
        seq_lens: &Tensor,
        scale: f32,
        sliding_window: Option<usize>,
        logit_softcap: Option<f32>,
        kv_scale: Option<(f32, f32)>,
        out: &mut Tensor,
    ) -> Result<()>;

    /// TurboQuant3 quantization & write into packed U8 KV caches (`[num_blocks, H_kv, B, row_bytes]`).
    fn reshape_and_cache_tq3(
        &self,
        k: &Tensor,
        v: &Tensor,
        k_cache: &mut Tensor,
        v_cache: &mut Tensor,
        slot_mapping: &Tensor,
        head_dim: usize,
    ) -> Result<()>;

    /// TurboQuant3 paged attention decode for queries `q [num_seqs, num_q_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn paged_attention_tq3_decode(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        block_tables: &Tensor,
        context_lens: &Tensor,
        head_dim: usize,
        scale: f32,
        sliding_window: Option<usize>,
        logit_softcap: Option<f32>,
        out: &mut Tensor,
    ) -> Result<()>;

    /// TurboQuant3 causal paged prefill attention for packed queries `q [T, num_q_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn paged_attention_tq3_prefill(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        block_tables: &Tensor,
        query_start_loc: &Tensor,
        seq_lens: &Tensor,
        head_dim: usize,
        scale: f32,
        sliding_window: Option<usize>,
        logit_softcap: Option<f32>,
        out: &mut Tensor,
    ) -> Result<()>;

    /// FlashInfer Cascade Attention Stage 1: evaluates shared prefix KV `[0..prefix_len)` once across
    /// active decode queries `q [B, H_q, D]` -> `prefix_out [B, H_q, D]` (F32) and `prefix_lse [B, H_q]` (F32).
    #[allow(clippy::too_many_arguments)]
    fn paged_attention_cascade_prefix(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        shared_block_table: &Tensor,
        prefix_len: usize,
        scale: f32,
        logit_softcap: Option<f32>,
        kv_scale: Option<(f32, f32)>,
        prefix_out: &mut Tensor,
        prefix_lse: &mut Tensor,
    ) -> Result<()>;

    /// FlashInfer Cascade Attention Stage 2: evaluates suffix `[prefix_len..ctx_len[s])` and merges
    /// with Stage 1 `(prefix_out, prefix_lse)` using log-sum-exp rescaling -> `out [B, H_q, D]`.
    #[allow(clippy::too_many_arguments)]
    fn paged_attention_cascade_suffix_merge(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        block_tables: &Tensor,
        context_lens: &Tensor,
        prefix_len: usize,
        prefix_out: &Tensor,
        prefix_lse: &Tensor,
        scale: f32,
        logit_softcap: Option<f32>,
        kv_scale: Option<(f32, f32)>,
        out: &mut Tensor,
    ) -> Result<()>;

    /// Copies physical KV blocks `(src_block, dst_block)` across all layer caches (Copy-on-Write).
    fn copy_blocks(
        &self,
        k_caches: &mut [Tensor],
        v_caches: &mut [Tensor],
        block_pairs: &[(u32, u32)],
    ) -> Result<()>;

    // ---- Vision & Diffusion operations ----
    fn layer_norm(
        &self,
        x: &Tensor,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        eps: f32,
        out: &mut Tensor,
    ) -> Result<()>;

    /// GroupNorm on `NCHW` `[B, C, H, W]`.
    fn group_norm(
        &self,
        x: &Tensor,
        num_groups: usize,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        eps: f32,
        out: &mut Tensor,
    ) -> Result<()>;

    fn gelu_inplace(&self, x: &mut Tensor, approx_tanh: bool) -> Result<()>;
    fn silu_inplace(&self, x: &mut Tensor) -> Result<()>;

    /// `input [B, Cin, H, W]`, `weight [Cout, Cin/groups, KH, KW]`, `bias [Cout]` -> `out [B, Cout, OH, OW]`.
    fn conv2d(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: Conv2dParams,
        out: &mut Tensor,
    ) -> Result<()>;

    /// Nearest-neighbor 2x spatial upsample on `NCHW` `[B, C, H, W] -> [B, C, 2*H, 2*W]`.
    fn upsample_nearest_2x(&self, input: &Tensor, out: &mut Tensor) -> Result<()>;

    /// Multi-head self/cross-attention on `[B, Sq, H, D]`, `[B, Skv, H_kv, D]`, `[B, Skv, H_kv, D]`.
    fn full_attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        is_causal: bool,
        out: &mut Tensor,
    ) -> Result<()>;

    /// DiT adaptive LayerNorm zero modulation: `out = layernorm(x) * (1 + scale) + shift`.
    fn ada_ln_zero(
        &self,
        x: &Tensor,
        shift: &Tensor,
        scale: &Tensor,
        eps: f32,
        out: &mut Tensor,
    ) -> Result<()>;

    // ---- Zero-alloc & W8A8 & MoE & Graph extensions (Milestone 2) ----

    /// Writes `bytes` in place into an existing contiguous device tensor without reallocating.
    fn write_host_bytes(&self, dst: &mut Tensor, bytes: &[u8]) -> Result<()>;

    /// Writes `bytes` in place without synchronizing unrelated in-flight async work.
    /// Callers must ensure `dst` is not read by an earlier in-flight GPU step.
    fn write_host_bytes_unsynced(&self, dst: &mut Tensor, bytes: &[u8]) -> Result<()> {
        self.write_host_bytes(dst, bytes)
    }

    /// Copies tensor data to host without forcing synchronization on unrelated async steps.
    /// Callers must wait on the owning `StepHandle` before invoking this.
    fn copy_to_host_unsynced(&self, tensor: &Tensor) -> Result<Vec<u8>> {
        self.copy_to_host(tensor)
    }

    /// Zeroes `tensor` storage in place on device.
    fn zero_fill(&self, tensor: &mut Tensor) -> Result<()>;

    /// Accumulates weighted rows in place: `dst[indices[r], :] += weights[r] * src[r, :]`.
    fn scatter_add_weighted(
        &self,
        src: &Tensor,
        indices: &Tensor,
        weights: &Tensor,
        dst: &mut Tensor,
    ) -> Result<()>;

    /// Dynamic per-token FP8 E4M3 quantization: `out_scales[m] = max(amax(x[m])/448, 1e-12)`.
    fn quantize_fp8_per_token(
        &self,
        x: &Tensor,
        out_fp8: &mut Tensor,
        out_scales: &mut Tensor,
    ) -> Result<()>;

    /// W8A8 FP8 E4M3 matmul: `out[m, n] = a_scales[m] * sum_k fp8(a_fp8[m, k]) * fp8(w_fp8[n, k]) * w_scale_inv[...]`.
    fn matmul_fp8_w8a8(
        &self,
        a_fp8: &Tensor,
        a_scales: &Tensor,
        w_fp8: &Tensor,
        w_scale_inv: &Tensor,
        block_size: [usize; 2],
        out: &mut Tensor,
    ) -> Result<()>;

    // ---- CUDA Graph capture / replay hooks ----
    fn supports_cuda_graphs(&self) -> bool {
        false
    }
    fn begin_graph_capture(&self) -> Result<()> {
        Ok(())
    }
    fn end_graph_capture(&self, _key: u64) -> Result<bool> {
        Ok(false)
    }
    fn replay_graph(&self, _key: u64) -> Result<bool> {
        Ok(false)
    }
    fn has_captured_graph(&self, _key: u64) -> bool {
        false
    }
    fn clear_captured_graphs(&self) {}

    // ---- GPU-Resident MLA, MoE & Hybrid Linear/SSM Extensions ----

    /// Batched per-head projection: `a [T, H, D_in] @ w [H, D_out, D_in]^T -> out [T, H, D_out]`.
    fn batched_head_matmul(&self, a: &Tensor, w: &Tensor, out: &mut Tensor) -> Result<()>;

    /// Packs `c_kv_norm [T, R]` and `k_pe [T, D_rope]` into `latent_cache [num_blocks, 1, block_size, R + D_rope]`.
    fn mla_cache_latent(
        &self,
        c_kv_norm: &Tensor,
        k_pe: &Tensor,
        latent_cache: &mut Tensor,
        slot_mapping: &Tensor,
        kv_scale: Option<f32>,
    ) -> Result<()>;

    /// Absorbed Multi-Head Latent Attention directly over paged `latent_cache`.
    /// When `is_prefill == true`, `seq_meta_a` is `query_start_loc` and `seq_meta_b` is `Some(seq_lens)`.
    /// When `is_prefill == false`, `seq_meta_a` is `context_lens` and `seq_meta_b` is `None`.
    #[allow(clippy::too_many_arguments)]
    fn mla_paged_attention(
        &self,
        q_absorbed: &Tensor,
        q_pe: &Tensor,
        latent_cache: &Tensor,
        block_tables: &Tensor,
        seq_meta_a: &Tensor,
        seq_meta_b: Option<&Tensor>,
        scale: f32,
        is_prefill: bool,
        kv_scale: Option<f32>,
        out_lat: &mut Tensor,
    ) -> Result<()>;

    /// Top-K MoE routing on device: `logits [T, E]` -> `out_expert_ids [T, top_k]` (U32), `out_weights [T, top_k]` (F32).
    #[allow(clippy::too_many_arguments)]
    fn moe_topk_route(
        &self,
        logits: &Tensor,
        correction_bias: Option<&Tensor>,
        top_k: usize,
        is_sigmoid: bool,
        norm_topk_prob: bool,
        scaling_factor: f32,
        out_expert_ids: &mut Tensor,
        out_weights: &mut Tensor,
    ) -> Result<()>;

    /// Grouped MoE GEMM over stacked `[E_local, N, K]` weights -> `out [T * top_k, N]`.
    fn moe_grouped_gemm(
        &self,
        x: &Tensor,
        w_experts: &Tensor,
        expert_ids: &Tensor,
        ep_start: usize,
        is_first_stage: bool,
        out: &mut Tensor,
    ) -> Result<()>;

    /// Clamped SwiGLU for GPT-OSS MoE: `out = silu(min(g, limit)) * (clamp(u, -limit, limit) + 1.0)`.
    fn silu_mul_clamped(&self, gate_up: &Tensor, limit: f32, out: &mut Tensor) -> Result<()>;

    /// Weighted reduction across top-k expert outputs: `expert_outs [T * top_k, H]` -> `out [T, H]`.
    fn moe_weighted_reduce(
        &self,
        expert_outs: &Tensor,
        weights: &Tensor,
        expert_ids: &Tensor,
        ep_start: usize,
        ep_end: usize,
        out: &mut Tensor,
    ) -> Result<()>;

    /// Computes `dst[t, h] += sigmoid(gate_logits[t, 0]) * src[t, h]`.
    fn sigmoid_gate_add(&self, src: &Tensor, gate_logits: &Tensor, dst: &mut Tensor) -> Result<()>;

    /// GPU/device-resident Mamba-2 SSD step across a contiguous sequence token range `proj [S, ...]`.
    #[allow(clippy::too_many_arguments)]
    fn mamba2_ssd_step(
        &self,
        proj: &Tensor,
        conv_w: &Tensor,
        a_log: &Tensor,
        d_skip: &Tensor,
        dt_bias: &Tensor,
        norm_w: &Tensor,
        conv_state: &mut Tensor,
        ssm_state: &mut Tensor,
        num_heads: usize,
        head_dim: usize,
        d_state: usize,
        d_conv: usize,
        n_groups: usize,
        out: &mut Tensor,
    ) -> Result<()>;

    /// GPU/device-resident Gated DeltaNet step across a contiguous sequence token range.
    #[allow(clippy::too_many_arguments)]
    fn gated_deltanet_step(
        &self,
        qkv: &Tensor,
        z: &Tensor,
        a: &Tensor,
        b_in: &Tensor,
        conv_w: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
        norm_w: &Tensor,
        conv_state: &mut Tensor,
        s_state: &mut Tensor,
        num_k_heads: usize,
        num_v_heads: usize,
        k_head_dim: usize,
        v_head_dim: usize,
        conv_kernel_size: usize,
        out: &mut Tensor,
    ) -> Result<()>;

    /// GPU/device-resident Lightning Linear Attention step across a contiguous sequence token range.
    #[allow(clippy::too_many_arguments)]
    fn lightning_linear_attn_step(
        &self,
        qkvg: &Tensor,
        slopes: &Tensor,
        norm_w: &Tensor,
        s_state: &mut Tensor,
        num_heads: usize,
        head_dim: usize,
        out: &mut Tensor,
    ) -> Result<()>;

    // ---- GPU-side sampling operations ----
    /// Applies per-sequence repetition, frequency, and presence penalties in-place on `logits [B, V]`.
    /// `history_tokens` `[B, H]` U32 and `history_counts` `[B, H]` U32 hold deduplicated per-sequence
    /// token IDs and their occurrence counts (unused slots have `count == 0` or `tok >= V`).
    /// `rep_penalties`, `freq_penalties`, and `pres_penalties` are `[B]` F32.
    fn apply_sampling_penalties(
        &self,
        logits: &mut Tensor,
        history_tokens: &Tensor,
        history_counts: &Tensor,
        rep_penalties: &Tensor,
        freq_penalties: &Tensor,
        pres_penalties: &Tensor,
    ) -> Result<()>;

    /// Masks disallowed token logits in-place to `-inf` using `bitmask [B, ceil(V / 32)]` U32.
    fn apply_token_bitmask(&self, logits: &mut Tensor, bitmask: &Tensor) -> Result<()>;

    /// Samples one token ID per row from `logits [B, V]` into `out_tokens [B]` U32 on device.
    /// `temperatures` `[B]` F32 (`<= 0` greedy), `top_ks` `[B]` U32 (`0` off),
    /// `top_ps` `[B]` F32 (`>= 1` or `<= 0` off), `min_ps` `[B]` F32 (`<= 0` off),
    /// `seeds` `[B]` U64.
    #[allow(clippy::too_many_arguments)]
    fn sample_logits(
        &self,
        logits: &Tensor,
        temperatures: &Tensor,
        top_ks: &Tensor,
        top_ps: &Tensor,
        min_ps: &Tensor,
        seeds: &Tensor,
        out_tokens: &mut Tensor,
    ) -> Result<()>;

    // ---- Tree speculative attention & KV slot compaction ----
    /// Tree-masked PagedAttention for speculative verification (`q [N, H_q, D]`, `tree_mask [N, mask_words]` U32).
    #[allow(clippy::too_many_arguments)]
    fn paged_attention_tree(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        block_tables: &Tensor,
        prefix_len: usize,
        tree_mask: &Tensor,
        scale: f32,
        sliding_window: Option<usize>,
        logit_softcap: Option<f32>,
        kv_scale: Option<(f32, f32)>,
        out: &mut Tensor,
    ) -> Result<()>;

    /// Compacts KV cache slots across all layers (`src_slots[i]` -> `dst_slots[i]`).
    fn compact_kv_slots(
        &self,
        k_caches: &mut [Tensor],
        v_caches: &mut [Tensor],
        src_slots: &[i32],
        dst_slots: &[i32],
    ) -> Result<()>;

    // ---- Inkling-2 Loop architecture operations ----

    /// Scales each `[T, H, D]` vector by optional `scale [H, D]`, clips its L2 norm to `threshold`,
    /// and optionally scales by `1 + log_alpha * ln(max((pos + 1) / log_n_floor, 1))`.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_l2_clip_scale(
        &self,
        _x: &mut Tensor,
        _scale: Option<&Tensor>,
        _positions: Option<&Tensor>,
        _threshold: f32,
        _log_alpha: f32,
        _log_n_floor: f32,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_l2_clip_scale not implemented".into(),
        ))
    }

    /// Unweighted RMSNorm along the last dimension: `out = x * rsqrt(mean(x^2) + eps)`.
    fn inkling2_unweighted_rmsnorm(
        &self,
        _x: &Tensor,
        _eps: f32,
        _out: &mut Tensor,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_unweighted_rmsnorm not implemented".into(),
        ))
    }

    /// Static depthwise causal short convolution (`weight [C, K]`, tap 0 = oldest `t-(K-1)`, tap K-1 = current)
    /// with residual scaling `(conv + x) / sqrt(K + 1)`, updating `conv_pool [max_slots, C, K - 1]` F32.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_sconv_static(
        &self,
        _x: &Tensor,
        _weight: &Tensor,
        _conv_pool: &mut Tensor,
        _seq_slots: &Tensor,
        _query_start_loc: Option<&Tensor>,
        _num_seqs: usize,
        _kernel_size: usize,
        _out: &mut Tensor,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_sconv_static not implemented".into(),
        ))
    }

    /// Dynamic depthwise causal short convolution (`static_w [K, C]`, `dyn_w [T, H, K]`, tap 0 = current `t`)
    /// with residual scaling `(conv + x) / sqrt(2*K + 1)`, updating `conv_pool [max_slots, C, K - 1]` F32.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_sconv_dynamic(
        &self,
        _x: &Tensor,
        _static_w: &Tensor,
        _dyn_w: &Tensor,
        _conv_pool: &mut Tensor,
        _seq_slots: &Tensor,
        _query_start_loc: Option<&Tensor>,
        _num_seqs: usize,
        _num_heads: usize,
        _kernel_size: usize,
        _out: &mut Tensor,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_sconv_dynamic not implemented".into(),
        ))
    }

    /// Block Attention Residual mixing over `states` (`1..=6` tensors of `[T, H]`) using `queries [Q, H]` F32,
    /// writing normalized softmax-weighted mixtures into `out [Q, T, H]` F32.
    fn inkling2_attn_res_mix(
        &self,
        _states: &[&Tensor],
        _queries: &Tensor,
        _eps: f32,
        _out: &mut Tensor,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_attn_res_mix not implemented".into(),
        ))
    }

    /// Cross-pass gated residual message mix:
    /// `out = (1 - tanh(forget_pre)) * hidden + tanh(gain_pre) * message` in F32.
    fn inkling2_message_gate(
        &self,
        _hidden: &Tensor,
        _message: &Tensor,
        _forget_pre: &Tensor,
        _gain_pre: &Tensor,
        _out: &mut Tensor,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_message_gate not implemented".into(),
        ))
    }

    /// Sigmoid output gating: `out = a * sigmoid(gate)`.
    fn inkling2_sigmoid_mul(
        &self,
        _a: &Tensor,
        _gate: &Tensor,
        _out: &mut Tensor,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_sigmoid_mul not implemented".into(),
        ))
    }

    /// Inkling-2 PagedAttention decode with learned relative position bias + per-token attention sinks + optional sigmoid gate.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_paged_attention_decode(
        &self,
        _q: &Tensor,
        _k_cache: &Tensor,
        _v_cache: &Tensor,
        _block_tables: &Tensor,
        _context_lens: &Tensor,
        _rel_states: &Tensor,
        _rel_proj_t: &Tensor,
        _sinks: &Tensor,
        _scale: f32,
        _sliding_window: Option<usize>,
        _kv_scale: Option<(f32, f32)>,
        _gate: Option<&Tensor>,
        _out: &mut Tensor,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_paged_attention_decode not implemented".into(),
        ))
    }

    /// Inkling-2 causal PagedAttention prefill with learned relative position bias + per-token attention sinks + optional sigmoid gate.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_paged_attention_prefill(
        &self,
        _q: &Tensor,
        _k_cache: &Tensor,
        _v_cache: &Tensor,
        _block_tables: &Tensor,
        _query_start_loc: &Tensor,
        _seq_lens: &Tensor,
        _rel_states: &Tensor,
        _rel_proj_t: &Tensor,
        _sinks: &Tensor,
        _scale: f32,
        _sliding_window: Option<usize>,
        _kv_scale: Option<(f32, f32)>,
        _gate: Option<&Tensor>,
        _out: &mut Tensor,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_paged_attention_prefill not implemented".into(),
        ))
    }

    /// Fused Inkling-2 NVFP4 MoE (interleaved gate/up + softcapped SwiGLU + down + weighted reduce).
    #[allow(clippy::too_many_arguments)]
    fn inkling2_moe_nvfp4(
        &self,
        _x: &Tensor,
        _w13_qdata: &Tensor,
        _w13_scales: &Tensor,
        _w13_expert_scales: &Tensor,
        _w2_qdata: &Tensor,
        _w2_scales: &Tensor,
        _w2_expert_scales: &Tensor,
        _expert_ids: &Tensor,
        _weights: &Tensor,
        _gate_softcap: f32,
        _up_softcap: f32,
        _inter_buf: &mut Tensor,
        _out: &mut Tensor,
        _out_prezeroed: bool,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_moe_nvfp4 not implemented".into(),
        ))
    }

    /// Fused Inkling-2 MXFP8 MoE (interleaved gate/up + softcapped SwiGLU + down + weighted reduce).
    #[allow(clippy::too_many_arguments)]
    fn inkling2_moe_mxfp8(
        &self,
        _x: &Tensor,
        _w13_fp8: &Tensor,
        _w13_scales: &Tensor,
        _w2_fp8: &Tensor,
        _w2_scales: &Tensor,
        _expert_ids: &Tensor,
        _weights: &Tensor,
        _gate_softcap: f32,
        _up_softcap: f32,
        _inter_buf: &mut Tensor,
        _out: &mut Tensor,
        _out_prezeroed: bool,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_moe_mxfp8 not implemented".into(),
        ))
    }

    /// In-place tanh logit/activation softcap: `x = cap * tanh(x / cap)`.
    fn softcap_inplace(&self, _x: &mut Tensor, _cap: f32) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "softcap_inplace not implemented".into(),
        ))
    }

    /// Repack Inkling-2 NVFP4 `[E, N, K/2]` qdata and `[E, N, K/16]` scales into Marlin-aligned layout.
    /// Returns `Ok(None)` when the backend has no Marlin repack support.
    fn inkling2_repack_nvfp4(
        &self,
        _qdata: &Tensor,
        _scales: &Tensor,
    ) -> Result<Option<(Tensor, Tensor)>> {
        Ok(None)
    }

    /// Fused Inkling-2 NVFP4 MoE using Marlin-repacked weights and F16 intermediates.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_moe_nvfp4_marlin(
        &self,
        _x: &Tensor,
        _w13_packed: &Tensor,
        _w13_scales_t: &Tensor,
        _w13_expert_scales: &Tensor,
        _w2_packed: &Tensor,
        _w2_scales_t: &Tensor,
        _w2_expert_scales: &Tensor,
        _expert_ids: &Tensor,
        _weights: &Tensor,
        _gate_softcap: f32,
        _up_softcap: f32,
        _inter_buf: &mut Tensor,
        _out: &mut Tensor,
        _out_prezeroed: bool,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_moe_nvfp4_marlin not implemented".into(),
        ))
    }

    /// Fused `[unweighted_rmsnorm(h), unweighted_rmsnorm(m)]` into `out_cat [T, 2*H]`.
    fn inkling2_dual_rmsnorm_concat(
        &self,
        _h: &Tensor,
        _m: &Tensor,
        _eps: f32,
        _out_cat: &mut Tensor,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_dual_rmsnorm_concat not implemented".into(),
        ))
    }

    /// Fused Inkling-2 message gate down projection: `cat @ down_w^T -> out`.
    fn inkling2_message_gate_down(
        &self,
        cat: &Tensor,
        down_w: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        if cat.dtype == down_w.dtype && down_w.dtype == out.dtype {
            return self.matmul(cat, down_w, out);
        }
        let cat_f = if cat.dtype == DType::F32 {
            None
        } else {
            let mut f = self.alloc(cat.shape, DType::F32)?;
            self.cast_dtype(cat, &mut f)?;
            Some(f)
        };
        let dw_f = if down_w.dtype == DType::F32 {
            None
        } else {
            let mut f = self.alloc(down_w.shape, DType::F32)?;
            self.cast_dtype(down_w, &mut f)?;
            Some(f)
        };
        let cat_r = cat_f.as_ref().unwrap_or(cat);
        let dw_r = dw_f.as_ref().unwrap_or(down_w);
        if out.dtype == DType::F32 {
            self.matmul(cat_r, dw_r, out)
        } else {
            let mut out_f = self.alloc(out.shape, DType::F32)?;
            self.matmul(cat_r, dw_r, &mut out_f)?;
            self.cast_dtype(&out_f, out)
        }
    }

    /// Batched 3x dual unweighted RMSNorm + concat for Q/K/V message gates (`out_cat`: `[3*T, 2*H]`).
    fn inkling2_dual_rmsnorm_concat_3(
        &self,
        hs: [&Tensor; 3],
        ms: [&Tensor; 3],
        eps: f32,
        out_cat: &mut Tensor,
    ) -> Result<()> {
        let t = hs[0].shape.dim(0)?;
        for i in 0..3 {
            let mut sub = out_cat.slice_outer(i * t, (i + 1) * t)?;
            self.inkling2_dual_rmsnorm_concat(hs[i], ms[i], eps, &mut sub)?;
        }
        Ok(())
    }

    /// Batched 3x message gate down projection (`cat`: `[3*T, 2*H]`, `out_down`: `[3*T, rank]`).
    fn inkling2_message_gate_down_3(
        &self,
        cat: &Tensor,
        dws: [&Tensor; 3],
        out_down: &mut Tensor,
    ) -> Result<()> {
        let t = cat.shape.dim(0)? / 3;
        for i in 0..3 {
            let sub_cat = cat.slice_outer(i * t, (i + 1) * t)?;
            let mut sub_out = out_down.slice_outer(i * t, (i + 1) * t)?;
            self.inkling2_message_gate_down(&sub_cat, dws[i], &mut sub_out)?;
        }
        Ok(())
    }

    /// Batched 3x fused `(1 - tanh(fg)) * h + tanh(gn) * m` (`down`: `[3*T, rank]`).
    #[allow(clippy::too_many_arguments)]
    fn inkling2_fused_fg_message_gate_3(
        &self,
        hs: [&Tensor; 3],
        ms: [&Tensor; 3],
        down: &Tensor,
        fws: [&Tensor; 3],
        gws: [&Tensor; 3],
        outs: &mut [&mut Tensor; 3],
    ) -> Result<()> {
        let t = hs[0].shape.dim(0)?;
        for i in 0..3 {
            let sub_down = down.slice_outer(i * t, (i + 1) * t)?;
            self.inkling2_fused_fg_message_gate(hs[i], ms[i], &sub_down, fws[i], gws[i], outs[i])?;
        }
        Ok(())
    }

    /// Batched 3x RMSNorm across Q/K/V streams.
    fn inkling2_rmsnorm_3(
        &self,
        xs: [&Tensor; 3],
        ws: [&Tensor; 3],
        eps: f32,
        offset: f32,
        outs: &mut [&mut Tensor; 3],
    ) -> Result<()> {
        for i in 0..3 {
            self.rmsnorm(xs[i], ws[i], eps, offset, outs[i])?;
        }
        Ok(())
    }

    /// Fused `down @ forget_w`, `down @ gain_w`, and `(1 - tanh(fg)) * h + tanh(gn) * m`.
    fn inkling2_fused_fg_message_gate(
        &self,
        _h: &Tensor,
        _m: &Tensor,
        _down: &Tensor,
        _forget_w: &Tensor,
        _gain_w: &Tensor,
        _out: &mut Tensor,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_fused_fg_message_gate not implemented".into(),
        ))
    }

    /// Split fused `[q_dim | q_dim | h_q*d_rel | h_q]` output and apply L2 clip + optional log scaling.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_split_qgrs_l2_clip(
        &self,
        _qgrs: &Tensor,
        _q_scale: &Tensor,
        _rel_scale: &Tensor,
        _positions: Option<&Tensor>,
        _num_heads: usize,
        _head_dim: usize,
        _d_rel: usize,
        _qk_thresh: f32,
        _rel_thresh: f32,
        _log_alpha: f32,
        _log_n_floor: f32,
        _q_out: &mut Tensor,
        _gate_out: &mut Tensor,
        _rel_out: &mut Tensor,
        _sink_out: &mut Tensor,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_split_qgrs_l2_clip not implemented".into(),
        ))
    }

    /// Fused static short convolution + F32 residual add + optional compute-dtype cast.
    /// When `residual_in` is `Some(r_in)`, `residual_f32 = f32(r_in) + conv_out`;
    /// when `residual_in` is `None`, `residual_f32 += conv_out`.
    /// When `out_dt` is `Some(o)`, writes the updated residual cast to `o.dtype`.
    /// When `clear_x` is `true` and `x.dtype == DType::F32`, zeroes `x` after reading it.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_sconv_static_add_residual(
        &self,
        _x: &mut Tensor,
        _weight: &Tensor,
        _conv_pool: &mut Tensor,
        _seq_slots: &Tensor,
        _query_start_loc: Option<&Tensor>,
        _num_seqs: usize,
        _kernel_size: usize,
        _residual_in: Option<&Tensor>,
        _residual_f32: &mut Tensor,
        _out_dt: Option<&mut Tensor>,
        _clear_x: bool,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_sconv_static_add_residual not implemented".into(),
        ))
    }

    /// Fused Inkling-2 MoE router: F32 cast + `x @ gate_weight^T` + sigmoid/softmax + optional bias + top-k + normalize * `route_scale`.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_router_topk_fused(
        &self,
        _x: &Tensor,
        _gate_weight: &Tensor,
        _gate_bias: Option<&Tensor>,
        _top_k: usize,
        _norm_topk_prob: bool,
        _use_sigmoid: bool,
        _route_scale: f32,
        _out_expert_ids: &mut Tensor,
        _out_weights: &mut Tensor,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_router_topk_fused not implemented".into(),
        ))
    }

    /// Fused Inkling-2 message gate: dual unweighted RMSNorm + `[norm(h), norm(m)] @ down_weight^T` + `(1 - tanh(fg)) * h + tanh(gn) * m`.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_message_gate_fused(
        &self,
        _h: &Tensor,
        _m: &Tensor,
        _down_w: &Tensor,
        _forget_w: &Tensor,
        _gain_w: &Tensor,
        _eps: f32,
        _out: &mut Tensor,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_message_gate_fused not implemented".into(),
        ))
    }

    /// Fused Inkling-2 block attention residual mixing + per-query weighted RMSNorm into `outs[0..Q]`.
    fn inkling2_attn_res_mix_rmsnorm(
        &self,
        _states: &[&Tensor],
        _queries: &Tensor,
        _norm_weights: &[&Tensor],
        _eps: f32,
        _outs: &mut [&mut Tensor],
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_attn_res_mix_rmsnorm not implemented".into(),
        ))
    }

    /// Fully fused AttnRes (or pass-through S[0]) + per-stream MessageGate + weighted RMSNorm.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_attn_res_msg_gate_rmsnorm(
        &self,
        states: &[&Tensor],
        queries: Option<&Tensor>,
        shared_res_q: bool,
        msgs: &[&Tensor],
        down_ws: &[&Tensor],
        forget_ws: &[&Tensor],
        gain_ws: &[&Tensor],
        norm_ws: &[&Tensor],
        eps: f32,
        outs: &mut [&mut Tensor],
    ) -> Result<()> {
        let q = outs.len();
        if q == 0 || msgs.len() != q || down_ws.len() != q || forget_ws.len() != q || gain_ws.len() != q || norm_ws.len() != q {
            return Err(crate::error::RinferError::InvalidArgument(
                "inkling2_attn_res_msg_gate_rmsnorm shape count mismatch".into(),
            ));
        }
        let t = states[0].shape.dim(0)?;
        let h = states[0].shape.dim(1)?;
        if t == 0 || h == 0 {
            return Ok(());
        }
        let ar_opt = if let Some(q_t) = queries {
            let num_q = if shared_res_q { 1 } else { q };
            let mut ar = self.alloc(Shape::new(&[num_q, t, h])?, DType::F32)?;
            self.inkling2_attn_res_mix(states, q_t, eps, &mut ar)?;
            Some(ar)
        } else {
            None
        };
        let rank = down_ws[0].shape.dim(0)?;
        let mut cat = self.alloc(Shape::new(&[t, 2 * h])?, DType::F32)?;
        let mut down = self.alloc(Shape::new(&[t, rank])?, DType::F32)?;
        let mut gated = self.alloc(Shape::new(&[t, h])?, DType::F32)?;
        for qi in 0..q {
            let h_view = if let Some(ref ar) = ar_opt {
                let slice_i = if shared_res_q { 0 } else { qi };
                ar.slice_outer(slice_i, slice_i + 1)?.view_reshape(&[t, h])?
            } else {
                let mut f = self.alloc(Shape::new(&[t, h])?, DType::F32)?;
                self.cast_dtype(states[0], &mut f)?;
                f
            };
            self.inkling2_dual_rmsnorm_concat(&h_view, msgs[qi], eps, &mut cat)?;
            self.inkling2_message_gate_down(&cat, down_ws[qi], &mut down)?;
            self.inkling2_fused_fg_message_gate(
                &h_view,
                msgs[qi],
                &down,
                forget_ws[qi],
                gain_ws[qi],
                &mut gated,
            )?;
            self.rmsnorm(&gated, norm_ws[qi], eps, 0.0, outs[qi])?;
        }
        Ok(())
    }

    /// Fused decode K/V short convolution (static or dynamic) + K L2-clip + V RMSNorm + paged KV cache write.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_kv_sconv_norm_cache(
        &self,
        k_proj: &Tensor,
        v_proj: &Tensor,
        k_static_w: &Tensor,
        k_dyn_w: Option<&Tensor>,
        v_static_w: &Tensor,
        v_dyn_w: Option<&Tensor>,
        k_conv_pool: &mut Tensor,
        v_conv_pool: &mut Tensor,
        seq_slots: &Tensor,
        k_cache: &mut Tensor,
        v_cache: &mut Tensor,
        slot_mapping: &Tensor,
        num_kv_heads: usize,
        head_dim: usize,
        kernel_size: usize,
        qk_thresh: f32,
        eps: f32,
        kv_scales: Option<(f32, f32)>,
    ) -> Result<()> {
        let t = k_proj.shape.dim(0)?;
        let kv_dim = k_proj.shape.dim(1)?;
        if t == 0 || kv_dim == 0 {
            return Ok(());
        }
        let mut k_conv = self.alloc(Shape::new(&[t, kv_dim])?, k_proj.dtype)?;
        let mut v_conv = self.alloc(Shape::new(&[t, kv_dim])?, v_proj.dtype)?;
        if let Some(kdw) = k_dyn_w {
            self.inkling2_sconv_dynamic(
                k_proj,
                k_static_w,
                kdw,
                k_conv_pool,
                seq_slots,
                None,
                t,
                num_kv_heads,
                kernel_size,
                &mut k_conv,
            )?;
        } else {
            self.inkling2_sconv_static(
                k_proj,
                k_static_w,
                k_conv_pool,
                seq_slots,
                None,
                t,
                kernel_size,
                &mut k_conv,
            )?;
        }
        if let Some(vdw) = v_dyn_w {
            self.inkling2_sconv_dynamic(
                v_proj,
                v_static_w,
                vdw,
                v_conv_pool,
                seq_slots,
                None,
                t,
                num_kv_heads,
                kernel_size,
                &mut v_conv,
            )?;
        } else {
            self.inkling2_sconv_static(
                v_proj,
                v_static_w,
                v_conv_pool,
                seq_slots,
                None,
                t,
                kernel_size,
                &mut v_conv,
            )?;
        }
        let k_h = k_conv.view_reshape(&[t, num_kv_heads, head_dim])?;
        let v_h = v_conv.view_reshape(&[t, num_kv_heads, head_dim])?;
        self.inkling2_kv_norm_and_cache(
            &k_h,
            &v_h,
            k_cache,
            v_cache,
            slot_mapping,
            qk_thresh,
            eps,
            kv_scales,
        )
    }

    /// Fused K L2-clip + V unweighted RMSNorm + paged KV cache write.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_kv_norm_and_cache(
        &self,
        _k: &Tensor,
        _v: &Tensor,
        _k_cache: &mut Tensor,
        _v_cache: &mut Tensor,
        _slot_mapping: &Tensor,
        _qk_thresh: f32,
        _eps: f32,
        _kv_scale: Option<(f32, f32)>,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "inkling2_kv_norm_and_cache not implemented".into(),
        ))
    }

    /// Optional GPU stream event handle for Inkling-2 stage profiling.
    fn inkling2_record_event(&self) -> Result<Option<Box<dyn std::any::Any + Send + Sync>>> {
        Ok(None)
    }

    /// Elapsed milliseconds between two events recorded via `inkling2_record_event`.
    fn inkling2_elapsed_ms(
        &self,
        _start: &dyn std::any::Any,
        _end: &dyn std::any::Any,
    ) -> Result<Option<f32>> {
        Ok(None)
    }

    /// Split per-head Q+gate (`[num_heads, 2 * head_dim]`) and optional K, V
    /// from `[T, 2*q_dim]` or `[T, 2*q_dim + 2*kv_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn split_qgate_kv(
        &self,
        _fused: &Tensor,
        _q_dim: usize,
        _head_dim: usize,
        _kv_dim: usize,
        _q_out: &mut Tensor,
        _gate_out: &mut Tensor,
        _k_out: Option<&mut Tensor>,
        _v_out: Option<&mut Tensor>,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "split_qgate_kv not implemented".into(),
        ))
    }

    /// Batched slot-indexed Gated DeltaNet step across prefill/decode sequences.
    #[allow(clippy::too_many_arguments)]
    fn gated_deltanet_batched(
        &self,
        _qkvz: &Tensor,
        _ab: &Tensor,
        _conv_w: &Tensor,
        _a_log: &Tensor,
        _dt_bias: &Tensor,
        _norm_w: &Tensor,
        _conv_pool: &mut Tensor,
        _s_pool: &mut Tensor,
        _seq_slots: &Tensor,
        _query_start_loc: Option<&Tensor>,
        _num_seqs: usize,
        _num_k_heads: usize,
        _num_v_heads: usize,
        _k_head_dim: usize,
        _v_head_dim: usize,
        _conv_kernel_size: usize,
        _conv_out_buf: Option<&mut Tensor>,
        _out: &mut Tensor,
    ) -> Result<()> {
        Err(crate::error::RinferError::Unsupported(
            "gated_deltanet_batched not implemented".into(),
        ))
    }
}
