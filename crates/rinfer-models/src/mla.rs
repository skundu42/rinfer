use crate::linear::{load_linear, Linear, ParallelMode};
use rinfer_core::{
    read_f32_elem, write_f32_elem, Communicator, ComputeBackend, DType, Result, RopeConfig,
    Shape, Tensor,
};
use rinfer_formats::WeightSource;
use rinfer_kv::KvBlockPool;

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
            kv_b_proj: Linear::from_dense(
                make_col(full_heads * (qk_nope_head_dim + v_head_dim), kv_lora_rank, 5)?,
                None,
                ParallelMode::ColumnParallel,
            )?,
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

        // 2. KV compressed latent + MQA k_pe
        let mut kv_a = b.alloc(Shape::new(&[t, self.kv_lora_rank + self.qk_rope_head_dim])?, dt)?;
        self.kv_a_proj_with_mqa.forward(b, tp_comm, norm_x, &mut kv_a)?;
        let mut c_kv = b.alloc(Shape::new(&[t, self.kv_lora_rank])?, dt)?;
        let mut k_pe = b.alloc(Shape::new(&[t, self.qk_rope_head_dim])?, dt)?;
        let mut dummy_v = b.alloc(Shape::new(&[t, 0])?, dt)?;
        b.split_qkv(&kv_a, self.kv_lora_rank, self.qk_rope_head_dim, 0, &mut c_kv, &mut k_pe, &mut dummy_v)?;

        let mut c_kv_norm = b.alloc(Shape::new(&[t, self.kv_lora_rank])?, dt)?;
        b.rmsnorm(&c_kv, &self.kv_a_layernorm, self.rms_eps, 0.0, &mut c_kv_norm)?;

        let kv_b_dim = self.local_heads * (self.qk_nope_head_dim + self.v_head_dim);
        let mut kv_b = b.alloc(Shape::new(&[t, kv_b_dim])?, dt)?;
        self.kv_b_proj.forward(b, tp_comm, &c_kv_norm, &mut kv_b)?;

        // 3. Extract q_nope, q_pe, k_nope, v_heads; apply RoPE on q_pe & k_pe; pack into attn_head_dim
        let qb = b.copy_to_host(&q_full)?;
        let kvb = b.copy_to_host(&kv_b)?;
        let mut kpe_b = b.copy_to_host(&k_pe)?;

        let mut qpe_f32 = vec![0.0f32; t * self.local_heads * self.qk_rope_head_dim];
        let mut q_packed_bytes = vec![0u8; t * self.local_heads * self.attn_head_dim * dt.size_bytes()];
        let mut k_packed_bytes = vec![0u8; t * self.local_heads * self.attn_head_dim * dt.size_bytes()];
        let mut v_packed_bytes = vec![0u8; t * self.local_heads * self.attn_head_dim * dt.size_bytes()];

        for ti in 0..t {
            for h in 0..self.local_heads {
                let qh_off = (ti * self.local_heads + h) * qk_hd;
                let dst_off = (ti * self.local_heads + h) * self.attn_head_dim;
                for d in 0..self.qk_nope_head_dim {
                    write_f32_elem(&mut q_packed_bytes, dst_off + d, dt, read_f32_elem(&qb, qh_off + d, dt));
                }
                for d in 0..self.qk_rope_head_dim {
                    qpe_f32[(ti * self.local_heads + h) * self.qk_rope_head_dim + d] =
                        read_f32_elem(&qb, qh_off + self.qk_nope_head_dim + d, dt);
                }

                let kvh_off = (ti * self.local_heads + h) * (self.qk_nope_head_dim + self.v_head_dim);
                for d in 0..self.qk_nope_head_dim {
                    write_f32_elem(&mut k_packed_bytes, dst_off + d, dt, read_f32_elem(&kvb, kvh_off + d, dt));
                }
                for d in 0..self.v_head_dim {
                    write_f32_elem(
                        &mut v_packed_bytes,
                        dst_off + d,
                        dt,
                        read_f32_elem(&kvb, kvh_off + self.qk_nope_head_dim + d, dt),
                    );
                }
            }
        }

        // Apply RoPE to q_pe & k_pe on backend via qk_norm_rope (norm=None)
        let mut qpe_bytes = vec![0u8; qpe_f32.len() * dt.size_bytes()];
        for (i, &v) in qpe_f32.iter().enumerate() {
            write_f32_elem(&mut qpe_bytes, i, dt, v);
        }
        let mut qpe_t = b.from_host_bytes(&qpe_bytes, Shape::new(&[t, self.local_heads, self.qk_rope_head_dim])?, dt)?;
        let mut kpe_t = b.from_host_bytes(&kpe_b, Shape::new(&[t, 1, self.qk_rope_head_dim])?, dt)?;
        b.qk_norm_rope(&mut qpe_t, &mut kpe_t, None, None, pos_t, &self.rope_cfg, self.rms_eps)?;
        let qpe_rot = b.copy_to_host(&qpe_t)?;
        kpe_b = b.copy_to_host(&kpe_t)?;

        for ti in 0..t {
            for h in 0..self.local_heads {
                let dst_off = (ti * self.local_heads + h) * self.attn_head_dim + self.qk_nope_head_dim;
                let qp_off = (ti * self.local_heads + h) * self.qk_rope_head_dim;
                let kp_off = ti * self.qk_rope_head_dim;
                for d in 0..self.qk_rope_head_dim {
                    write_f32_elem(&mut q_packed_bytes, dst_off + d, dt, read_f32_elem(&qpe_rot, qp_off + d, dt));
                    write_f32_elem(&mut k_packed_bytes, dst_off + d, dt, read_f32_elem(&kpe_b, kp_off + d, dt));
                }
            }
        }

        let q_3d = b.from_host_bytes(&q_packed_bytes, Shape::new(&[t, self.local_heads, self.attn_head_dim])?, dt)?;
        let k_3d = b.from_host_bytes(&k_packed_bytes, Shape::new(&[t, self.local_heads, self.attn_head_dim])?, dt)?;
        let v_3d = b.from_host_bytes(&v_packed_bytes, Shape::new(&[t, self.local_heads, self.attn_head_dim])?, dt)?;

        b.reshape_and_cache(
            &k_3d,
            &v_3d,
            &mut kv_pool.k_caches[local_l],
            &mut kv_pool.v_caches[local_l],
            slot_t,
            kv_pool.kv_scale,
        )?;

        let attn_out = b.alloc(Shape::new(&[t, self.local_heads, self.attn_head_dim])?, dt)?;
        if let Some((q_starts, seq_lens, p_bt)) = prefill_meta {
            let qp = q_3d.slice_outer(0, p_toks)?;
            let mut op = attn_out.slice_outer(0, p_toks)?;
            b.paged_attention_prefill(
                &qp,
                &kv_pool.k_caches[local_l],
                &kv_pool.v_caches[local_l],
                p_bt,
                q_starts,
                seq_lens,
                self.attn_scale,
                None,
                None,
                kv_pool.kv_scale,
                &mut op,
            )?;
        }
        if let Some((ctx_lens, d_bt)) = decode_meta {
            let qd = q_3d.slice_outer(p_toks, t)?;
            let mut od = attn_out.slice_outer(p_toks, t)?;
            b.paged_attention_decode(
                &qd,
                &kv_pool.k_caches[local_l],
                &kv_pool.v_caches[local_l],
                d_bt,
                ctx_lens,
                self.attn_scale,
                None,
                None,
                kv_pool.kv_scale,
                &mut od,
            )?;
        }

        // Trim padded v dimension back to [T, local_heads * v_head_dim] if attn_head_dim != v_head_dim
        let o_in = if self.attn_head_dim == self.v_head_dim {
            attn_out.view_reshape(&[t, self.local_heads * self.v_head_dim])?
        } else {
            let ab = b.copy_to_host(&attn_out)?;
            let mut trimmed = vec![0u8; t * self.local_heads * self.v_head_dim * dt.size_bytes()];
            for ti in 0..t {
                for h in 0..self.local_heads {
                    let s0 = (ti * self.local_heads + h) * self.attn_head_dim;
                    let d0 = (ti * self.local_heads + h) * self.v_head_dim;
                    for d in 0..self.v_head_dim {
                        write_f32_elem(&mut trimmed, d0 + d, dt, read_f32_elem(&ab, s0 + d, dt));
                    }
                }
            }
            b.from_host_bytes(&trimmed, Shape::new(&[t, self.local_heads * self.v_head_dim])?, dt)?
        };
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
            + self.o_proj.size_bytes()
    }
}
