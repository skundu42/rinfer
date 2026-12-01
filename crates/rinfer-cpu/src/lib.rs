pub mod allocator;
pub mod attention;
pub mod gemm;
pub mod inkling2;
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
    ) -> Result<()> {
        ops::fused_qkv_norm_rope_cache(
            qkv,
            q_norm_w,
            k_norm_w,
            positions,
            slot_mapping,
            rope_cfg,
            rms_eps,
            attn_temp_tuning,
            kv_scale,
            num_q_heads,
            num_kv_heads,
            head_dim,
            q_out,
            k_cache,
            v_cache,
        )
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

    fn reshape_and_cache_tq3(
        &self,
        k: &Tensor,
        v: &Tensor,
        k_cache: &mut Tensor,
        v_cache: &mut Tensor,
        slot_mapping: &Tensor,
        head_dim: usize,
    ) -> Result<()> {
        attention::reshape_and_cache_tq3(k, v, k_cache, v_cache, slot_mapping, head_dim)
    }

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
    ) -> Result<()> {
        attention::paged_attention_tq3_decode(
            q,
            k_cache,
            v_cache,
            block_tables,
            context_lens,
            head_dim,
            scale,
            sliding_window,
            logit_softcap,
            out,
        )
    }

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
    ) -> Result<()> {
        attention::paged_attention_tq3_prefill(
            q,
            k_cache,
            v_cache,
            block_tables,
            query_start_loc,
            seq_lens,
            head_dim,
            scale,
            sliding_window,
            logit_softcap,
            out,
        )
    }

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
    ) -> Result<()> {
        attention::paged_attention_cascade_prefix(
            q,
            k_cache,
            v_cache,
            shared_block_table,
            prefix_len,
            scale,
            logit_softcap,
            kv_scale,
            prefix_out,
            prefix_lse,
        )
    }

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
    ) -> Result<()> {
        attention::paged_attention_cascade_suffix_merge(
            q,
            k_cache,
            v_cache,
            block_tables,
            context_lens,
            prefix_len,
            prefix_out,
            prefix_lse,
            scale,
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

    fn batched_head_matmul(&self, a: &Tensor, w: &Tensor, out: &mut Tensor) -> Result<()> {
        ops::batched_head_matmul(a, w, out)
    }

    fn mla_cache_latent(
        &self,
        c_kv_norm: &Tensor,
        k_pe: &Tensor,
        latent_cache: &mut Tensor,
        slot_mapping: &Tensor,
        kv_scale: Option<f32>,
    ) -> Result<()> {
        attention::mla_cache_latent(c_kv_norm, k_pe, latent_cache, slot_mapping, kv_scale)
    }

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
    ) -> Result<()> {
        attention::mla_paged_attention(
            q_absorbed,
            q_pe,
            latent_cache,
            block_tables,
            seq_meta_a,
            seq_meta_b,
            scale,
            is_prefill,
            kv_scale,
            out_lat,
        )
    }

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
    ) -> Result<()> {
        ops::moe_topk_route(
            logits,
            correction_bias,
            top_k,
            is_sigmoid,
            norm_topk_prob,
            scaling_factor,
            out_expert_ids,
            out_weights,
        )
    }

    fn moe_grouped_gemm(
        &self,
        x: &Tensor,
        w_experts: &Tensor,
        expert_ids: &Tensor,
        ep_start: usize,
        is_first_stage: bool,
        out: &mut Tensor,
    ) -> Result<()> {
        ops::moe_grouped_gemm(x, w_experts, expert_ids, ep_start, is_first_stage, out)
    }

    fn silu_mul_clamped(&self, gate_up: &Tensor, limit: f32, out: &mut Tensor) -> Result<()> {
        ops::silu_mul_clamped(gate_up, limit, out)
    }

    fn moe_weighted_reduce(
        &self,
        expert_outs: &Tensor,
        weights: &Tensor,
        expert_ids: &Tensor,
        ep_start: usize,
        ep_end: usize,
        out: &mut Tensor,
    ) -> Result<()> {
        ops::moe_weighted_reduce(expert_outs, weights, expert_ids, ep_start, ep_end, out)
    }

    fn sigmoid_gate_add(&self, src: &Tensor, gate_logits: &Tensor, dst: &mut Tensor) -> Result<()> {
        ops::sigmoid_gate_add(src, gate_logits, dst)
    }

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
    ) -> Result<()> {
        ops::mamba2_ssd_step(
            proj, conv_w, a_log, d_skip, dt_bias, norm_w, conv_state, ssm_state, num_heads,
            head_dim, d_state, d_conv, n_groups, out,
        )
    }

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
    ) -> Result<()> {
        ops::gated_deltanet_step(
            qkv,
            z,
            a,
            b_in,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            conv_state,
            s_state,
            num_k_heads,
            num_v_heads,
            k_head_dim,
            v_head_dim,
            conv_kernel_size,
            out,
        )
    }

    fn lightning_linear_attn_step(
        &self,
        qkvg: &Tensor,
        slopes: &Tensor,
        norm_w: &Tensor,
        s_state: &mut Tensor,
        num_heads: usize,
        head_dim: usize,
        out: &mut Tensor,
    ) -> Result<()> {
        ops::lightning_linear_attn_step(qkvg, slopes, norm_w, s_state, num_heads, head_dim, out)
    }

    fn apply_sampling_penalties(
        &self,
        logits: &mut Tensor,
        history_tokens: &Tensor,
        history_counts: &Tensor,
        rep_penalties: &Tensor,
        freq_penalties: &Tensor,
        pres_penalties: &Tensor,
    ) -> Result<()> {
        ops::apply_sampling_penalties(
            logits,
            history_tokens,
            history_counts,
            rep_penalties,
            freq_penalties,
            pres_penalties,
        )
    }

    fn apply_token_bitmask(&self, logits: &mut Tensor, bitmask: &Tensor) -> Result<()> {
        ops::apply_token_bitmask(logits, bitmask)
    }

    fn sample_logits(
        &self,
        logits: &Tensor,
        temperatures: &Tensor,
        top_ks: &Tensor,
        top_ps: &Tensor,
        min_ps: &Tensor,
        seeds: &Tensor,
        out_tokens: &mut Tensor,
    ) -> Result<()> {
        ops::sample_logits(logits, temperatures, top_ks, top_ps, min_ps, seeds, out_tokens)
    }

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
    ) -> Result<()> {
        attention::paged_attention_tree(
            q,
            k_cache,
            v_cache,
            block_tables,
            prefix_len,
            tree_mask,
            scale,
            sliding_window,
            logit_softcap,
            kv_scale,
            out,
        )
    }

    fn compact_kv_slots(
        &self,
        k_caches: &mut [Tensor],
        v_caches: &mut [Tensor],
        src_slots: &[i32],
        dst_slots: &[i32],
    ) -> Result<()> {
        attention::compact_kv_slots(k_caches, v_caches, src_slots, dst_slots)
    }

    fn inkling2_l2_clip_scale(
        &self,
        x: &mut Tensor,
        scale: Option<&Tensor>,
        positions: Option<&Tensor>,
        threshold: f32,
        log_alpha: f32,
        log_n_floor: f32,
    ) -> Result<()> {
        inkling2::l2_clip_scale(x, scale, positions, threshold, log_alpha, log_n_floor)
    }

    fn inkling2_unweighted_rmsnorm(
        &self,
        x: &Tensor,
        eps: f32,
        out: &mut Tensor,
    ) -> Result<()> {
        inkling2::unweighted_rmsnorm(x, eps, out)
    }

    fn inkling2_sconv_static(
        &self,
        x: &Tensor,
        weight: &Tensor,
        conv_pool: &mut Tensor,
        seq_slots: &Tensor,
        query_start_loc: Option<&Tensor>,
        num_seqs: usize,
        kernel_size: usize,
        out: &mut Tensor,
    ) -> Result<()> {
        inkling2::sconv_static(
            x,
            weight,
            conv_pool,
            seq_slots,
            query_start_loc,
            num_seqs,
            kernel_size,
            out,
        )
    }

    fn inkling2_sconv_dynamic(
        &self,
        x: &Tensor,
        static_w: &Tensor,
        dyn_w: &Tensor,
        conv_pool: &mut Tensor,
        seq_slots: &Tensor,
        query_start_loc: Option<&Tensor>,
        num_seqs: usize,
        num_heads: usize,
        kernel_size: usize,
        out: &mut Tensor,
    ) -> Result<()> {
        inkling2::sconv_dynamic(
            x,
            static_w,
            dyn_w,
            conv_pool,
            seq_slots,
            query_start_loc,
            num_seqs,
            num_heads,
            kernel_size,
            out,
        )
    }

    fn inkling2_attn_res_mix(
        &self,
        states: &[&Tensor],
        queries: &Tensor,
        eps: f32,
        out: &mut Tensor,
    ) -> Result<()> {
        inkling2::attn_res_mix(states, queries, eps, out)
    }

    fn inkling2_message_gate(
        &self,
        hidden: &Tensor,
        message: &Tensor,
        forget_pre: &Tensor,
        gain_pre: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        inkling2::message_gate(hidden, message, forget_pre, gain_pre, out)
    }

    fn inkling2_sigmoid_mul(&self, a: &Tensor, gate: &Tensor, out: &mut Tensor) -> Result<()> {
        inkling2::sigmoid_mul(a, gate, out)
    }

    fn inkling2_paged_attention_decode(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        block_tables: &Tensor,
        context_lens: &Tensor,
        rel_states: &Tensor,
        rel_proj_t: &Tensor,
        sinks: &Tensor,
        scale: f32,
        sliding_window: Option<usize>,
        kv_scale: Option<(f32, f32)>,
        gate: Option<&Tensor>,
        out: &mut Tensor,
    ) -> Result<()> {
        inkling2::paged_attention_decode(
            q,
            k_cache,
            v_cache,
            block_tables,
            context_lens,
            rel_states,
            rel_proj_t,
            sinks,
            scale,
            sliding_window,
            kv_scale,
            gate,
            out,
        )
    }

    fn inkling2_paged_attention_prefill(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        block_tables: &Tensor,
        query_start_loc: &Tensor,
        seq_lens: &Tensor,
        rel_states: &Tensor,
        rel_proj_t: &Tensor,
        sinks: &Tensor,
        scale: f32,
        sliding_window: Option<usize>,
        kv_scale: Option<(f32, f32)>,
        gate: Option<&Tensor>,
        out: &mut Tensor,
    ) -> Result<()> {
        inkling2::paged_attention_prefill(
            q,
            k_cache,
            v_cache,
            block_tables,
            query_start_loc,
            seq_lens,
            rel_states,
            rel_proj_t,
            sinks,
            scale,
            sliding_window,
            kv_scale,
            gate,
            out,
        )
    }

    fn inkling2_moe_nvfp4(
        &self,
        x: &Tensor,
        w13_qdata: &Tensor,
        w13_scales: &Tensor,
        w13_expert_scales: &Tensor,
        w2_qdata: &Tensor,
        w2_scales: &Tensor,
        w2_expert_scales: &Tensor,
        expert_ids: &Tensor,
        weights: &Tensor,
        gate_softcap: f32,
        up_softcap: f32,
        inter_buf: &mut Tensor,
        out: &mut Tensor,
        out_prezeroed: bool,
    ) -> Result<()> {
        inkling2::moe_nvfp4(
            x,
            w13_qdata,
            w13_scales,
            w13_expert_scales,
            w2_qdata,
            w2_scales,
            w2_expert_scales,
            expert_ids,
            weights,
            gate_softcap,
            up_softcap,
            inter_buf,
            out,
            out_prezeroed,
        )
    }

    fn inkling2_moe_mxfp8(
        &self,
        x: &Tensor,
        w13_fp8: &Tensor,
        w13_scales: &Tensor,
        w2_fp8: &Tensor,
        w2_scales: &Tensor,
        expert_ids: &Tensor,
        weights: &Tensor,
        gate_softcap: f32,
        up_softcap: f32,
        inter_buf: &mut Tensor,
        out: &mut Tensor,
        out_prezeroed: bool,
    ) -> Result<()> {
        inkling2::moe_mxfp8(
            x,
            w13_fp8,
            w13_scales,
            w2_fp8,
            w2_scales,
            expert_ids,
            weights,
            gate_softcap,
            up_softcap,
            inter_buf,
            out,
            out_prezeroed,
        )
    }

    fn softcap_inplace(&self, x: &mut Tensor, cap: f32) -> Result<()> {
        inkling2::softcap_inplace(x, cap)
    }

    fn inkling2_dual_rmsnorm_concat(
        &self,
        h: &Tensor,
        m: &Tensor,
        eps: f32,
        out_cat: &mut Tensor,
    ) -> Result<()> {
        inkling2::dual_rmsnorm_concat(h, m, eps, out_cat)
    }

    fn inkling2_fused_fg_message_gate(
        &self,
        h: &Tensor,
        m: &Tensor,
        down: &Tensor,
        forget_w: &Tensor,
        gain_w: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        inkling2::fused_fg_message_gate(h, m, down, forget_w, gain_w, out)
    }

    fn inkling2_split_qgrs_l2_clip(
        &self,
        qgrs: &Tensor,
        q_scale: &Tensor,
        rel_scale: &Tensor,
        positions: Option<&Tensor>,
        num_heads: usize,
        head_dim: usize,
        d_rel: usize,
        qk_thresh: f32,
        rel_thresh: f32,
        log_alpha: f32,
        log_n_floor: f32,
        q_out: &mut Tensor,
        gate_out: &mut Tensor,
        rel_out: &mut Tensor,
        sink_out: &mut Tensor,
    ) -> Result<()> {
        inkling2::split_qgrs_l2_clip(
            qgrs,
            q_scale,
            rel_scale,
            positions,
            num_heads,
            head_dim,
            d_rel,
            qk_thresh,
            rel_thresh,
            log_alpha,
            log_n_floor,
            q_out,
            gate_out,
            rel_out,
            sink_out,
        )
    }

    fn inkling2_sconv_static_add_residual(
        &self,
        x: &mut Tensor,
        weight: &Tensor,
        conv_pool: &mut Tensor,
        seq_slots: &Tensor,
        query_start_loc: Option<&Tensor>,
        num_seqs: usize,
        kernel_size: usize,
        residual_in: Option<&Tensor>,
        residual_f32: &mut Tensor,
        out_dt: Option<&mut Tensor>,
        clear_x: bool,
    ) -> Result<()> {
        inkling2::sconv_static_add_residual(
            x,
            weight,
            conv_pool,
            seq_slots,
            query_start_loc,
            num_seqs,
            kernel_size,
            residual_in,
            residual_f32,
            out_dt,
            clear_x,
        )
    }

    fn inkling2_router_topk_fused(
        &self,
        x: &Tensor,
        gate_weight: &Tensor,
        gate_bias: Option<&Tensor>,
        top_k: usize,
        norm_topk_prob: bool,
        use_sigmoid: bool,
        route_scale: f32,
        out_expert_ids: &mut Tensor,
        out_weights: &mut Tensor,
    ) -> Result<()> {
        inkling2::router_topk_fused(
            x,
            gate_weight,
            gate_bias,
            top_k,
            norm_topk_prob,
            use_sigmoid,
            route_scale,
            out_expert_ids,
            out_weights,
        )
    }

    fn inkling2_message_gate_fused(
        &self,
        h: &Tensor,
        m: &Tensor,
        down_w: &Tensor,
        forget_w: &Tensor,
        gain_w: &Tensor,
        eps: f32,
        out: &mut Tensor,
    ) -> Result<()> {
        inkling2::message_gate_fused(h, m, down_w, forget_w, gain_w, eps, out)
    }

    fn inkling2_attn_res_mix_rmsnorm(
        &self,
        states: &[&Tensor],
        queries: &Tensor,
        norm_weights: &[&Tensor],
        eps: f32,
        outs: &mut [&mut Tensor],
    ) -> Result<()> {
        inkling2::attn_res_mix_rmsnorm(states, queries, norm_weights, eps, outs)
    }

    fn inkling2_kv_norm_and_cache(
        &self,
        k: &Tensor,
        v: &Tensor,
        k_cache: &mut Tensor,
        v_cache: &mut Tensor,
        slot_mapping: &Tensor,
        qk_thresh: f32,
        eps: f32,
        kv_scale: Option<(f32, f32)>,
    ) -> Result<()> {
        inkling2::kv_norm_and_cache(
            k,
            v,
            k_cache,
            v_cache,
            slot_mapping,
            qk_thresh,
            eps,
            kv_scale,
        )
    }

    fn split_qgate_kv(
        &self,
        fused: &Tensor,
        q_dim: usize,
        head_dim: usize,
        kv_dim: usize,
        q_out: &mut Tensor,
        gate_out: &mut Tensor,
        k_out: Option<&mut Tensor>,
        v_out: Option<&mut Tensor>,
    ) -> Result<()> {
        inkling2::split_qgate_kv(fused, q_dim, head_dim, kv_dim, q_out, gate_out, k_out, v_out)
    }

    fn gated_deltanet_batched(
        &self,
        qkvz: &Tensor,
        ab: &Tensor,
        conv_w: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
        norm_w: &Tensor,
        conv_pool: &mut Tensor,
        s_pool: &mut Tensor,
        seq_slots: &Tensor,
        query_start_loc: Option<&Tensor>,
        num_seqs: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        k_head_dim: usize,
        v_head_dim: usize,
        conv_kernel_size: usize,
        _conv_out_buf: Option<&mut Tensor>,
        out: &mut Tensor,
    ) -> Result<()> {
        inkling2::gated_deltanet_batched(
            qkvz,
            ab,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            conv_pool,
            s_pool,
            seq_slots,
            query_start_loc,
            num_seqs,
            num_k_heads,
            num_v_heads,
            k_head_dim,
            v_head_dim,
            conv_kernel_size,
            out,
        )
    }
}
