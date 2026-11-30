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

    fn quant_embedding_gather(
        &self,
        table: &QuantizedTensor,
        token_ids: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        quant::quant_embedding_gather(table, token_ids, out)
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

    fn write_host_bytes(&self, dst: &mut Tensor, bytes: &[u8]) -> Result<()> {
        let buf = cpu_bytes_mut(dst)?;
        if bytes.len() > buf.len() {
            return Err(RinferError::ShapeMismatch(format!(
                "write_host_bytes len {} > dst len {}",
                bytes.len(),
                buf.len()
            )));
        }
        buf[..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn zero_fill(&self, tensor: &mut Tensor) -> Result<()> {
        cpu_bytes_mut(tensor)?.fill(0);
        Ok(())
    }

    fn scatter_add_weighted(
        &self,
        src: &Tensor,
        indices: &Tensor,
        weights: &Tensor,
        dst: &mut Tensor,
    ) -> Result<()> {
        use rinfer_core::dtype::{read_f32_elem, write_f32_elem};
        let rows = src.shape.dim(0)?;
        let cols = src.shape.dim(1)?;
        if rows == 0 {
            return Ok(());
        }
        let sb = cpu_bytes(src)?;
        let ib = cpu_bytes(indices)?;
        let wb = cpu_bytes(weights)?;
        let dst_dt = dst.dtype;
        let src_dt = src.dtype;
        let w_dt = weights.dtype;
        let dst_rows = dst.shape.dim(0)?;
        let db = cpu_bytes_mut(dst)?;
        for r in 0..rows {
            let idx = match indices.dtype {
                DType::U32 => u32::from_le_bytes(ib[r * 4..r * 4 + 4].try_into().unwrap()) as usize,
                DType::I32 => i32::from_le_bytes(ib[r * 4..r * 4 + 4].try_into().unwrap()).max(0) as usize,
                _ => {
                    return Err(RinferError::Unsupported(
                        "scatter_add_weighted indices must be U32 or I32".into(),
                    ))
                }
            };
            if idx >= dst_rows {
                continue;
            }
            let w = read_f32_elem(wb, r, w_dt);
            for c in 0..cols {
                let s_val = read_f32_elem(sb, r * cols + c, src_dt);
                let cur = read_f32_elem(db, idx * cols + c, dst_dt);
                write_f32_elem(db, idx * cols + c, dst_dt, cur + w * s_val);
            }
        }
        Ok(())
    }

    fn quantize_fp8_per_token(
        &self,
        x: &Tensor,
        out_fp8: &mut Tensor,
        out_scales: &mut Tensor,
    ) -> Result<()> {
        use rinfer_core::dtype::{f32_to_e4m3, read_f32_elem, write_f32_elem};
        let rows = x.shape.dim(0)?;
        let cols = x.shape.dim(1)?;
        let xb = cpu_bytes(x)?;
        let x_dt = x.dtype;
        let mut fp8_bytes = vec![0u8; rows * cols];
        let mut scales = vec![1.0f32; rows];
        for m in 0..rows {
            let mut amax = 0.0f32;
            for k in 0..cols {
                amax = amax.max(read_f32_elem(xb, m * cols + k, x_dt).abs());
            }
            let sc = (amax / 448.0).max(1e-12);
            scales[m] = sc;
            let inv = 1.0 / sc;
            for k in 0..cols {
                fp8_bytes[m * cols + k] = f32_to_e4m3(read_f32_elem(xb, m * cols + k, x_dt) * inv);
            }
        }
        cpu_bytes_mut(out_fp8)?[..rows * cols].copy_from_slice(&fp8_bytes);
        let sc_dt = out_scales.dtype;
        let sb = cpu_bytes_mut(out_scales)?;
        for (m, &sc) in scales.iter().enumerate() {
            write_f32_elem(sb, m, sc_dt, sc);
        }
        Ok(())
    }

    fn matmul_fp8_w8a8(
        &self,
        a_fp8: &Tensor,
        a_scales: &Tensor,
        w_fp8: &Tensor,
        w_scale_inv: &Tensor,
        block_size: [usize; 2],
        out: &mut Tensor,
    ) -> Result<()> {
        use rinfer_core::dtype::{e4m3_to_f32, read_f32_elem, write_f32_elem};
        let m_dim = a_fp8.shape.dim(0)?;
        let k_dim = a_fp8.shape.dim(1)?;
        let n_dim = w_fp8.shape.dim(0)?;
        let ab = cpu_bytes(a_fp8)?;
        let ascb = cpu_bytes(a_scales)?;
        let wb = cpu_bytes(w_fp8)?;
        let wscb = cpu_bytes(w_scale_inv)?;
        let as_dt = a_scales.dtype;
        let ws_dt = w_scale_inv.dtype;
        let out_dt = out.dtype;
        let ws_elems = w_scale_inv.numel();
        let br = block_size[0];
        let bc = block_size[1];
        let ob = cpu_bytes_mut(out)?;

        for m in 0..m_dim {
            let a_sc = read_f32_elem(ascb, m, as_dt);
            for n in 0..n_dim {
                let acc = if br == 0 || bc == 0 {
                    let w_sc = if ws_elems == 1 {
                        read_f32_elem(wscb, 0, ws_dt)
                    } else {
                        read_f32_elem(wscb, n, ws_dt)
                    };
                    let mut s = 0.0f32;
                    for k in 0..k_dim {
                        s += e4m3_to_f32(ab[m * k_dim + k]) * e4m3_to_f32(wb[n * k_dim + k]);
                    }
                    s * a_sc * w_sc
                } else {
                    let sc_cols = k_dim.div_ceil(bc);
                    let rb = n / br;
                    let mut s = 0.0f32;
                    for k in 0..k_dim {
                        let w_sc = read_f32_elem(wscb, rb * sc_cols + k / bc, ws_dt);
                        s += e4m3_to_f32(ab[m * k_dim + k]) * e4m3_to_f32(wb[n * k_dim + k]) * w_sc;
                    }
                    s * a_sc
                };
                write_f32_elem(ob, m * n_dim + n, out_dt, acc);
            }
        }
        Ok(())
    }
}
