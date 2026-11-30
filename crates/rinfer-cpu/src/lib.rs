pub mod allocator;
pub mod attention;
pub mod gemm;
pub mod ops;
pub mod quant;
pub mod vision_ops;

use allocator::{cpu_bytes, cpu_bytes_mut, new_cpu_pool, CpuBuffer, CpuBufferPool};
use rinfer_core::{
    ComputeBackend, Conv2dParams, DType, DeviceBuffer, DeviceId, QuantizedTensor, Result,
    RinferError, RopeConfig, Shape, Tensor,
};
use std::sync::Arc;

/// High-performance CPU backend using Apple Accelerate AMX (on macOS),
/// NEON/SIMD GEMV, zero-materialization quantized kernels, and Rayon parallelism.
pub struct CpuBackend {
    pool: Arc<CpuBufferPool>,
}

impl CpuBackend {
    pub fn new() -> Self {
        Self {
            pool: new_cpu_pool(),
        }
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ComputeBackend for CpuBackend {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn device_id(&self) -> DeviceId {
        DeviceId::Cpu
    }

    fn name(&self) -> &'static str {
        #[cfg(all(target_os = "macos", feature = "accelerate"))]
        {
            "cpu (accelerate-amx + neon + rayon)"
        }
        #[cfg(not(all(target_os = "macos", feature = "accelerate")))]
        {
            "cpu (simd + rayon)"
        }
    }

    fn total_memory_bytes(&self) -> usize {
        16 * 1024 * 1024 * 1024
    }

    fn free_memory_bytes(&self) -> usize {
        8 * 1024 * 1024 * 1024
    }

    fn begin_step(&self) -> Result<()> {
        Ok(())
    }

    fn end_step_and_sync(&self) -> Result<()> {
        Ok(())
    }

    fn alloc(&self, shape: Shape, dtype: DType) -> Result<Tensor> {
        let len_bytes = shape.numel() * dtype.size_bytes();
        let buf = CpuBuffer::alloc(len_bytes, Arc::clone(&self.pool))?;
        Tensor::from_buffer(DeviceBuffer::new(buf), shape, dtype)
    }

    fn alloc_zeros(&self, shape: Shape, dtype: DType) -> Result<Tensor> {
        let mut t = self.alloc(shape, dtype)?;
        cpu_bytes_mut(&mut t)?.fill(0);
        Ok(t)
    }

    fn from_host_bytes(&self, bytes: &[u8], shape: Shape, dtype: DType) -> Result<Tensor> {
        let expected = shape.numel() * dtype.size_bytes();
        if bytes.len() != expected {
            return Err(RinferError::ShapeMismatch(format!(
                "from_host_bytes len {} != expected {} for {} ({})",
                bytes.len(),
                expected,
                shape,
                dtype
            )));
        }
        let mut t = self.alloc(shape, dtype)?;
        cpu_bytes_mut(&mut t)?.copy_from_slice(bytes);
        Ok(t)
    }

    fn copy_to_host(&self, tensor: &Tensor) -> Result<Vec<u8>> {
        if !tensor.is_contiguous() {
            return Err(RinferError::ShapeMismatch(
                "copy_to_host requires contiguous tensor".into(),
            ));
        }
        Ok(cpu_bytes(tensor)?.to_vec())
    }

    fn copy_tensor(&self, src: &Tensor, dst: &mut Tensor) -> Result<()> {
        if src.shape != dst.shape || src.dtype != dst.dtype {
            return Err(RinferError::ShapeMismatch(
                "copy_tensor shape/dtype mismatch".into(),
            ));
        }
        let sb = cpu_bytes(src)?.to_vec();
        cpu_bytes_mut(dst)?.copy_from_slice(&sb);
        Ok(())
    }

    fn embedding_gather(&self, table: &Tensor, token_ids: &Tensor, out: &mut Tensor) -> Result<()> {
        ops::embedding_gather(table, token_ids, out)
    }

    fn matmul(&self, a: &Tensor, b_t: &Tensor, out: &mut Tensor) -> Result<()> {
        gemm::matmul(a, b_t, out)
    }

    fn quant_matmul(&self, a: &Tensor, w: &QuantizedTensor, out: &mut Tensor) -> Result<()> {
        quant::quant_matmul(a, w, out)
    }

    fn rmsnorm(
        &self,
        x: &Tensor,
        weight: &Tensor,
        eps: f32,
        offset: f32,
        out: &mut Tensor,
    ) -> Result<()> {
        ops::rmsnorm(x, weight, eps, offset, out)
    }

    fn add_rmsnorm(
        &self,
        x: &mut Tensor,
        residual: &Tensor,
        weight: &Tensor,
        eps: f32,
        offset: f32,
        norm_out: &mut Tensor,
    ) -> Result<()> {
        ops::add_rmsnorm(x, residual, weight, eps, offset, norm_out)
    }

    fn qk_norm_rope(
        &self,
        q: &mut Tensor,
        k: &mut Tensor,
        q_norm: Option<&Tensor>,
        k_norm: Option<&Tensor>,
        positions: &Tensor,
        rope: &RopeConfig,
        eps: f32,
    ) -> Result<()> {
        ops::qk_norm_rope(q, k, q_norm, k_norm, positions, rope, eps)
    }

    fn mrope(
        &self,
        q: &mut Tensor,
        k: &mut Tensor,
        q_norm: Option<&Tensor>,
        k_norm: Option<&Tensor>,
        positions_3d: &Tensor,
        rope: &RopeConfig,
        eps: f32,
    ) -> Result<()> {
        ops::mrope(q, k, q_norm, k_norm, positions_3d, rope, eps)
    }

    fn silu_mul(&self, gate_up: &Tensor, out: &mut Tensor) -> Result<()> {
        ops::silu_mul(gate_up, out)
    }

    fn gelu_mul(&self, gate_up: &Tensor, out: &mut Tensor) -> Result<()> {
        ops::gelu_mul(gate_up, out)
    }

    fn add_inplace(&self, a: &mut Tensor, b: &Tensor) -> Result<()> {
        ops::add_inplace(a, b)
    }

    fn add_bias_inplace(&self, a: &mut Tensor, bias: &Tensor) -> Result<()> {
        ops::add_bias_inplace(a, bias)
    }

    fn scale_inplace(&self, a: &mut Tensor, scale: f32) -> Result<()> {
        ops::scale_inplace(a, scale)
    }

    fn cast_dtype(&self, src: &Tensor, dst: &mut Tensor) -> Result<()> {
        ops::cast_dtype(src, dst)
    }

    fn split_qkv(
        &self,
        qkv: &Tensor,
        q_dim: usize,
        k_dim: usize,
        v_dim: usize,
        q: &mut Tensor,
        k: &mut Tensor,
        v: &mut Tensor,
    ) -> Result<()> {
        ops::split_qkv(qkv, q_dim, k_dim, v_dim, q, k, v)
    }

    fn concat_last_dim(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
        ops::concat_last_dim(a, b, out)
    }

    fn select_rows(&self, src: &Tensor, indices: &Tensor, out: &mut Tensor) -> Result<()> {
        ops::select_rows(src, indices, out)
    }

    fn argmax_rows(&self, logits: &Tensor, out_ids: &mut Tensor) -> Result<()> {
        ops::argmax_rows(logits, out_ids)
    }

    fn reshape_and_cache(
        &self,
        k: &Tensor,
        v: &Tensor,
        k_cache: &mut Tensor,
        v_cache: &mut Tensor,
        slot_mapping: &Tensor,
        kv_scale: Option<(f32, f32)>,
    ) -> Result<()> {
        attention::reshape_and_cache(k, v, k_cache, v_cache, slot_mapping, kv_scale)
    }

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
    ) -> Result<()> {
        attention::paged_attention_decode(
            q,
            k_cache,
            v_cache,
            block_tables,
            context_lens,
            scale,
            sliding_window,
            logit_softcap,
            kv_scale,
            out,
        )
    }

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
    ) -> Result<()> {
        attention::paged_attention_prefill(
            q,
            k_cache,
            v_cache,
            block_tables,
            query_start_loc,
            seq_lens,
            scale,
            sliding_window,
            logit_softcap,
            kv_scale,
            out,
        )
    }

    fn copy_blocks(
        &self,
        k_caches: &mut [Tensor],
        v_caches: &mut [Tensor],
        block_pairs: &[(u32, u32)],
    ) -> Result<()> {
        attention::copy_blocks(k_caches, v_caches, block_pairs)
    }

    fn layer_norm(
        &self,
        x: &Tensor,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        eps: f32,
        out: &mut Tensor,
    ) -> Result<()> {
        ops::layer_norm(x, weight, bias, eps, out)
    }

    fn group_norm(
        &self,
        x: &Tensor,
        num_groups: usize,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        eps: f32,
        out: &mut Tensor,
    ) -> Result<()> {
        ops::group_norm(x, num_groups, weight, bias, eps, out)
    }

    fn gelu_inplace(&self, x: &mut Tensor, approx_tanh: bool) -> Result<()> {
        ops::gelu_inplace(x, approx_tanh)
    }

    fn silu_inplace(&self, x: &mut Tensor) -> Result<()> {
        ops::silu_inplace(x)
    }

    fn conv2d(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: Conv2dParams,
        out: &mut Tensor,
    ) -> Result<()> {
        vision_ops::conv2d(input, weight, bias, params, out)
    }

    fn upsample_nearest_2x(&self, input: &Tensor, out: &mut Tensor) -> Result<()> {
        vision_ops::upsample_nearest_2x(input, out)
    }

    fn full_attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        is_causal: bool,
        out: &mut Tensor,
    ) -> Result<()> {
        attention::full_attention(q, k, v, scale, is_causal, out)
    }

    fn ada_ln_zero(
        &self,
        x: &Tensor,
        shift: &Tensor,
        scale: &Tensor,
        eps: f32,
        out: &mut Tensor,
    ) -> Result<()> {
        ops::ada_ln_zero(x, shift, scale, eps, out)
    }
}
