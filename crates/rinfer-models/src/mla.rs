use crate::linear::{load_linear, Linear, ParallelMode, WeightKind};
use rinfer_core::{
    read_f32_elem, write_f32_elem, Communicator, ComputeBackend, DType, Result, RopeConfig,
    Shape, Tensor,
};
use rinfer_formats::WeightSource;
use rinfer_kv::KvBlockPool;

fn extract_absorbed_mla_mats(
    kv_b_proj: &Linear,
    local_heads: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    v_head_dim: usize,
    backend: &dyn ComputeBackend,
) -> Result<(Tensor, Tensor)> {
    let dt = match &kv_b_proj.weight {
        WeightKind::Dense(t) => t.dtype,
        WeightKind::Quantized(_) => DType::BF16,
    };
    let total_rows = local_heads * (qk_nope_head_dim + v_head_dim);
    let full_dense = match &kv_b_proj.weight {
        WeightKind::Dense(t) => t.clone(),
        WeightKind::Quantized(q) => {
            // Materialize W_B = [total_rows, R] by applying quant_matmul to eye(R) on device.
            let mut eye_f32 = vec![0.0f32; kv_lora_rank * kv_lora_rank];
            for i in 0..kv_lora_rank {
                eye_f32[i * kv_lora_rank + i] = 1.0;
            }
            let eye_f = backend.from_host_bytes(
                bytemuck::cast_slice(&eye_f32),
                Shape::new(&[kv_lora_rank, kv_lora_rank])?,
                DType::F32,
            )?;
            let eye = if dt == DType::F32 {
                eye_f
            } else {
                let mut cast_t =
                    backend.alloc(Shape::new(&[kv_lora_rank, kv_lora_rank])?, dt)?;
                backend.cast_dtype(&eye_f, &mut cast_t)?;
                cast_t
            };
            let mut wb_t = backend.alloc(Shape::new(&[kv_lora_rank, total_rows])?, dt)?;
            backend.quant_matmul(&eye, q, &mut wb_t)?;
            let raw = backend.copy_to_host(&wb_t)?;
            let mut transposed = vec![0u8; total_rows * kv_lora_rank * dt.size_bytes()];
            for r in 0..total_rows {
                for c in 0..kv_lora_rank {
                    write_f32_elem(
                        &mut transposed,
                        r * kv_lora_rank + c,
                        dt,
                        read_f32_elem(&raw, c * total_rows + r, dt),
                    );
                }
            }
            backend.from_host_bytes(&transposed, Shape::new(&[total_rows, kv_lora_rank])?, dt)?
        }
    };

    // Transpose W_{UK}: [H, R, D_nope] and slice W_{UV}: [H, D_v, R].
    let full_bytes = backend.copy_to_host(&full_dense)?;
    let mut w_uk_t_bytes =
        vec![0u8; local_heads * kv_lora_rank * qk_nope_head_dim * dt.size_bytes()];
    let mut w_uv_bytes = vec![0u8; local_heads * v_head_dim * kv_lora_rank * dt.size_bytes()];
    let stride = qk_nope_head_dim + v_head_dim;

    for h in 0..local_heads {
        let row_k0 = h * stride;
        let row_v0 = row_k0 + qk_nope_head_dim;
        for d in 0..qk_nope_head_dim {
            for r in 0..kv_lora_rank {
                let val = read_f32_elem(&full_bytes, (row_k0 + d) * kv_lora_rank + r, dt);
                write_f32_elem(
                    &mut w_uk_t_bytes,
                    (h * kv_lora_rank + r) * qk_nope_head_dim + d,
                    dt,
                    val,
                );
            }
        }
        for dv in 0..v_head_dim {
            for r in 0..kv_lora_rank {
                let val = read_f32_elem(&full_bytes, (row_v0 + dv) * kv_lora_rank + r, dt);
                write_f32_elem(
                    &mut w_uv_bytes,
                    (h * v_head_dim + dv) * kv_lora_rank + r,
                    dt,
                    val,
                );
            }
        }
    }

    let w_uk_t = backend.from_host_bytes(
        &w_uk_t_bytes,
        Shape::new(&[local_heads, kv_lora_rank, qk_nope_head_dim])?,
        dt,
    )?;
    let w_uv = backend.from_host_bytes(
        &w_uv_bytes,
        Shape::new(&[local_heads, v_head_dim, kv_lora_rank])?,
        dt,
    )?;
    Ok((w_uk_t, w_uv))
}

/// Multi-Head Latent Attention (MLA) used in DeepSeek-V2/V3/V4, GLM-5, Kimi K2/K3, Mistral-Large-3.
pub struct MultiHeadLatentAttn {
    pub local_heads: usize,
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub attn_head_dim: usize,
    pub attn_scale: f32,
    pub rope_cfg: RopeConfig,
    q_proj: Option<Linear>,
    q_a_proj: Option<Linear>,
    q_a_layernorm: Option<Tensor>,
    q_b_proj: Option<Linear>,
    kv_a_proj_with_mqa: Linear,
    kv_a_layernorm: Tensor,
    kv_b_proj: Linear,
    w_uk_t: Tensor,
    w_uv: Tensor,
    o_proj: Linear,
    rms_eps: f32,
}

impl MultiHeadLatentAttn {
    #[allow(clippy::too_many_arguments)]
    pub fn from_synthetic(
        hidden_size: usize,
        local_heads: usize,
        q_lora_rank: Option<usize>,
        kv_lora_rank: usize,
        qk_nope_head_dim: usize,
        qk_rope_head_dim: usize,
        v_head_dim: usize,
        rope_cfg: RopeConfig,
        rms_eps: f32,
        tp_rank: usize,
        tp_size: usize,
        backend: &dyn ComputeBackend,
        dt: DType,
        seed: u64,
    ) -> Result<Self> {
        let make_full = |rows: usize, cols: usize, salt: u64| -> Vec<f32> {
            let n = rows * cols;
            let mut vals = Vec::with_capacity(n);
            let mut st = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(salt.wrapping_mul(1442695040888963407))
                | 1;
            let sc = 1.0f32 / (cols as f32).sqrt().max(1.0);
            for _ in 0..n {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = (((st >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
                vals.push(u * sc * 0.4);
            }
            vals
        };
        let to_tensor = |vals: &[f32], rows: usize, cols: usize| -> Result<Tensor> {
            let f = backend.from_host_bytes(bytemuck::cast_slice(vals), Shape::new(&[rows, cols])?, DType::F32)?;
            if dt == DType::F32 {
                Ok(f)
            } else {
                let mut o = backend.alloc(Shape::new(&[rows, cols])?, dt)?;
                backend.cast_dtype(&f, &mut o)?;
                Ok(o)
            }
        };
        let make_w = |rows: usize, cols: usize, salt: u64| -> Result<Tensor> {
            to_tensor(&make_full(rows, cols, salt), rows, cols)
        };
        let tp_size = tp_size.max(1);
        let full_heads = local_heads * tp_size;
        let make_col = |full_rows: usize, cols: usize, salt: u64| -> Result<Tensor> {
            let vals = make_full(full_rows, cols, salt);
            let shard = full_rows / tp_size;
            let r0 = tp_rank * shard;
            to_tensor(&vals[r0 * cols..(r0 + shard) * cols], shard, cols)
        };
        let make_row = |rows: usize, full_cols: usize, salt: u64| -> Result<Tensor> {
            let vals = make_full(rows, full_cols, salt);
            let shard = full_cols / tp_size;
            let c0 = tp_rank * shard;
            let mut sub = Vec::with_capacity(rows * shard);
            for r in 0..rows {
                sub.extend_from_slice(&vals[r * full_cols + c0..r * full_cols + c0 + shard]);
            }
            to_tensor(&sub, rows, shard)
        };
        let ones = |n: usize| -> Result<Tensor> {
            let f = backend.from_host_bytes(bytemuck::cast_slice(&vec![1.0f32; n]), Shape::new(&[n])?, DType::F32)?;
            if dt == DType::F32 { Ok(f) } else {
                let mut o = backend.alloc(Shape::new(&[n])?, dt)?;
                backend.cast_dtype(&f, &mut o)?;
                Ok(o)
            }
        };

        let qk_hd = qk_nope_head_dim + qk_rope_head_dim;
        let (q_proj, q_a_proj, q_a_layernorm, q_b_proj) = if let Some(qr) = q_lora_rank {
            (
                None,
                Some(Linear::from_dense(make_w(qr, hidden_size, 1)?, None, ParallelMode::Replicated)?),
                Some(ones(qr)?),
                Some(Linear::from_dense(make_col(full_heads * qk_hd, qr, 2)?, None, ParallelMode::ColumnParallel)?),
            )
        } else {
            (
                Some(Linear::from_dense(make_col(full_heads * qk_hd, hidden_size, 3)?, None, ParallelMode::ColumnParallel)?),
                None,
                None,
                None,
            )
        };

        let attn_head_dim = qk_hd.max(v_head_dim);
        let kv_b_proj = Linear::from_dense(
            make_col(full_heads * (qk_nope_head_dim + v_head_dim), kv_lora_rank, 5)?,
            None,
            ParallelMode::ColumnParallel,
        )?;
        let (w_uk_t, w_uv) = extract_absorbed_mla_mats(
            &kv_b_proj,
            local_heads,
            kv_lora_rank,
            qk_nope_head_dim,
            v_head_dim,
            backend,
        )?;
        Ok(Self {
            local_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            attn_head_dim,
            attn_scale: 1.0 / (qk_hd as f32).sqrt(),
            rope_cfg,
            q_proj,
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            kv_a_proj_with_mqa: Linear::from_dense(
                make_w(kv_lora_rank + qk_rope_head_dim, hidden_size, 4)?,
                None,
                ParallelMode::Replicated,
            )?,
            kv_a_layernorm: ones(kv_lora_rank)?,
            kv_b_proj,
            w_uk_t,
            w_uv,
            o_proj: Linear::from_dense(
                make_row(hidden_size, full_heads * v_head_dim, 6)?,
                None,
                ParallelMode::RowParallel,
            )?,
            rms_eps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        source: &WeightSource,
        layer_prefix: &str,
        local_heads: usize,
        q_lora_rank: Option<usize>,
        kv_lora_rank: usize,
        qk_nope_head_dim: usize,
        qk_rope_head_dim: usize,
        v_head_dim: usize,
        rope_cfg: RopeConfig,
        rms_eps: f32,
        tp_rank: usize,
        tp_size: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<Self> {
        let ap = format!("{layer_prefix}.self_attn");
        let (q_proj, q_a_proj, q_a_layernorm, q_b_proj) = if q_lora_rank.is_some()
            && source.contains(&format!("{ap}.q_a_proj.weight"))
        {
            (
                None,
                Some(load_linear(source, &format!("{ap}.q_a_proj"), false, ParallelMode::Replicated, tp_rank, tp_size, backend)?),
                Some(source.load_tensor(&format!("{ap}.q_a_layernorm.weight"), backend)?),
                Some(load_linear(source, &format!("{ap}.q_b_proj"), false, ParallelMode::ColumnParallel, tp_rank, tp_size, backend)?),
            )
        } else {
            (
                Some(load_linear(source, &format!("{ap}.q_proj"), false, ParallelMode::ColumnParallel, tp_rank, tp_size, backend)?),
                None,
                None,
                None,
            )
        };
        let kv_a_proj_with_mqa = load_linear(
            source,
            &format!("{ap}.kv_a_proj_with_mqa"),
            false,
            ParallelMode::Replicated,
            tp_rank,
            tp_size,
            backend,
        )?;
        let kv_a_layernorm = source.load_tensor(&format!("{ap}.kv_a_layernorm.weight"), backend)?;
        let kv_b_proj = load_linear(
            source,
            &format!("{ap}.kv_b_proj"),
            false,
            ParallelMode::ColumnParallel,
            tp_rank,
            tp_size,
            backend,
        )?;
        let o_proj = load_linear(
            source,
            &format!("{ap}.o_proj"),
            false,
            ParallelMode::RowParallel,
            tp_rank,
            tp_size,
            backend,
        )?;
        let qk_hd = qk_nope_head_dim + qk_rope_head_dim;
        let (w_uk_t, w_uv) = extract_absorbed_mla_mats(
            &kv_b_proj,
            local_heads,
            kv_lora_rank,
            qk_nope_head_dim,
            v_head_dim,
            backend,
        )?;
        Ok(Self {
            local_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            attn_head_dim: qk_hd.max(v_head_dim),
            attn_scale: 1.0 / (qk_hd as f32).sqrt(),
            rope_cfg,
            q_proj,
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            kv_b_proj,
            w_uk_t,
            w_uv,
            o_proj,
            rms_eps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        b: &dyn ComputeBackend,
        tp_comm: &dyn Communicator,
        norm_x: &Tensor,
        pos_t: &Tensor,
        slot_t: &Tensor,
        local_l: usize,
        p_toks: usize,
        prefill_meta: Option<&(Tensor, Tensor, Tensor)>,
        decode_meta: Option<&(Tensor, Tensor)>,
        kv_pool: &mut KvBlockPool,
        out: &mut Tensor,
    ) -> Result<()> {
        let t = norm_x.shape.dim(0)?;
        let dt = norm_x.dtype;
        let qk_hd = self.qk_nope_head_dim + self.qk_rope_head_dim;

        // 1. Query low-rank or direct projection
        let q_full = if let (Some(qa), Some(qn), Some(qb)) =
            (&self.q_a_proj, &self.q_a_layernorm, &self.q_b_proj)
        {
            let qr = qa.out_features;
            let mut ql = b.alloc(Shape::new(&[t, qr])?, dt)?;
            let mut qn_out = b.alloc(Shape::new(&[t, qr])?, dt)?;
            qa.forward(b, tp_comm, norm_x, &mut ql)?;
            b.rmsnorm(&ql, qn, self.rms_eps, 0.0, &mut qn_out)?;
            let mut qf = b.alloc(Shape::new(&[t, self.local_heads * qk_hd])?, dt)?;
            qb.forward(b, tp_comm, &qn_out, &mut qf)?;
            qf
        } else {
            let qp = self.q_proj.as_ref().unwrap();
            let mut qf = b.alloc(Shape::new(&[t, self.local_heads * qk_hd])?, dt)?;
            qp.forward(b, tp_comm, norm_x, &mut qf)?;
            qf
        };

        // 2. KV compressed latent + MQA k_pe (100% device-resident)
        let mut kv_a = b.alloc(Shape::new(&[t, self.kv_lora_rank + self.qk_rope_head_dim])?, dt)?;
        self.kv_a_proj_with_mqa.forward(b, tp_comm, norm_x, &mut kv_a)?;
        let mut c_kv = b.alloc(Shape::new(&[t, self.kv_lora_rank])?, dt)?;
        let mut k_pe = b.alloc(Shape::new(&[t, self.qk_rope_head_dim])?, dt)?;
        let mut dummy_v = b.alloc(Shape::new(&[t, 0])?, dt)?;
        b.split_qkv(
            &kv_a,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            0,
            &mut c_kv,
            &mut k_pe,
            &mut dummy_v,
        )?;

        let mut c_kv_norm = b.alloc(Shape::new(&[t, self.kv_lora_rank])?, dt)?;
        b.rmsnorm(&c_kv, &self.kv_a_layernorm, self.rms_eps, 0.0, &mut c_kv_norm)?;

        // 3. Split Q into q_nope & q_pe on device, then apply RoPE to q_pe & k_pe on device
        let q_packed = q_full.view_reshape(&[t * self.local_heads, qk_hd])?;
        let mut q_nope_2d = b.alloc(Shape::new(&[t * self.local_heads, self.qk_nope_head_dim])?, dt)?;
        let mut q_pe_2d = b.alloc(Shape::new(&[t * self.local_heads, self.qk_rope_head_dim])?, dt)?;
        let mut dummy_qv = b.alloc(Shape::new(&[t * self.local_heads, 0])?, dt)?;
        b.split_qkv(
            &q_packed,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            0,
            &mut q_nope_2d,
            &mut q_pe_2d,
            &mut dummy_qv,
        )?;

        let q_nope = q_nope_2d.view_reshape(&[t, self.local_heads, self.qk_nope_head_dim])?;
        let mut q_pe = q_pe_2d.view_reshape(&[t, self.local_heads, self.qk_rope_head_dim])?;
        let mut k_pe_3d = k_pe.view_reshape(&[t, 1, self.qk_rope_head_dim])?;
        b.qk_norm_rope(
            &mut q_pe,
            &mut k_pe_3d,
            None,
            None,
            pos_t,
            &self.rope_cfg,
            self.rms_eps,
        )?;

        // 4. Pack [c_kv_norm, k_pe] into paged latent cache & compute absorbed Q = q_nope @ W_UK^T
        let k_scale = kv_pool.kv_scale.map(|(ks, _)| ks);
        b.mla_cache_latent(
            &c_kv_norm,
            &k_pe,
            &mut kv_pool.k_caches[local_l],
            slot_t,
            k_scale,
        )?;
        let mut q_absorbed = b.alloc(Shape::new(&[t, self.local_heads, self.kv_lora_rank])?, dt)?;
        b.batched_head_matmul(&q_nope, &self.w_uk_t, &mut q_absorbed)?;

        // 5. Absorbed online-softmax attention over latent cache -> expand via W_UV -> o_proj
        let o_lat = b.alloc(Shape::new(&[t, self.local_heads, self.kv_lora_rank])?, dt)?;
        if let Some((q_starts, seq_lens, p_bt)) = prefill_meta {
            let qa_p = q_absorbed.slice_outer(0, p_toks)?;
            let qp_p = q_pe.slice_outer(0, p_toks)?;
            let mut op = o_lat.slice_outer(0, p_toks)?;
            b.mla_paged_attention(
                &qa_p,
                &qp_p,
                &kv_pool.k_caches[local_l],
                p_bt,
                q_starts,
                Some(seq_lens),
                self.attn_scale,
                true,
                k_scale,
                &mut op,
            )?;
        }
        if let Some((ctx_lens, d_bt)) = decode_meta {
            let qa_d = q_absorbed.slice_outer(p_toks, t)?;
            let qp_d = q_pe.slice_outer(p_toks, t)?;
            let mut od = o_lat.slice_outer(p_toks, t)?;
            b.mla_paged_attention(
                &qa_d,
                &qp_d,
                &kv_pool.k_caches[local_l],
                d_bt,
                ctx_lens,
                None,
                self.attn_scale,
                false,
                k_scale,
                &mut od,
            )?;
        }

        let mut o_v = b.alloc(Shape::new(&[t, self.local_heads, self.v_head_dim])?, dt)?;
        b.batched_head_matmul(&o_lat, &self.w_uv, &mut o_v)?;
        let o_in = o_v.view_reshape(&[t, self.local_heads * self.v_head_dim])?;
        self.o_proj.forward(b, tp_comm, &o_in, out)
    }

    pub fn size_bytes(&self) -> usize {
        self.q_proj.as_ref().map_or(0, |l| l.size_bytes())
            + self.q_a_proj.as_ref().map_or(0, |l| l.size_bytes())
            + self.q_a_layernorm.as_ref().map_or(0, |t| t.size_bytes())
            + self.q_b_proj.as_ref().map_or(0, |l| l.size_bytes())
            + self.kv_a_proj_with_mqa.size_bytes()
            + self.kv_a_layernorm.size_bytes()
            + self.kv_b_proj.size_bytes()
            + self.w_uk_t.size_bytes()
            + self.w_uv.size_bytes()
            + self.o_proj.size_bytes()
    }
}
