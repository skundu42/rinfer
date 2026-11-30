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
}
