use crate::linear::{load_linear, Linear, ParallelMode};
use crate::traits::ForwardBatch;
use rinfer_core::{
    read_f32_elem, write_f32_elem, Communicator, ComputeBackend, DType, Result, Shape, Tensor,
};
use rinfer_formats::WeightSource;
use rinfer_kv::{Conv1dState, KvBlockPool, RecurrentMatrixState};

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Qwen3.5 / Qwen3.6 / Qwen3.8 / Qwen3-Next / Kimi-Linear Gated DeltaNet Linear Attention layer.
pub struct GatedDeltaNetLayer {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub num_local_layers: usize,
    in_proj_qkv: Linear,
    in_proj_z: Linear,
    in_proj_a: Linear,
    in_proj_b: Linear,
    out_proj: Linear,
    conv_w: Vec<f32>, // [conv_dim, conv_kernel_size]
    a_log: Vec<f32>,  // [num_v_heads]
    dt_bias: Vec<f32>,
    norm_w: Vec<f32>, // [v_head_dim]
}

impl GatedDeltaNetLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn from_synthetic(
        hidden_size: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        k_head_dim: usize,
        v_head_dim: usize,
        conv_kernel_size: usize,
        num_local_layers: usize,
        backend: &dyn ComputeBackend,
        dt: DType,
        seed: u64,
    ) -> Result<Self> {
        let make_w = |rows: usize, cols: usize, salt: u64| -> Result<Tensor> {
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
            let f = backend.from_host_bytes(bytemuck::cast_slice(&vals), Shape::new(&[rows, cols])?, DType::F32)?;
            if dt == DType::F32 { Ok(f) } else {
                let mut o = backend.alloc(Shape::new(&[rows, cols])?, dt)?;
                backend.cast_dtype(&f, &mut o)?;
                Ok(o)
            }
        };

        let key_dim = num_k_heads * k_head_dim;
        let val_dim = num_v_heads * v_head_dim;
        let conv_dim = 2 * key_dim + val_dim;

        Ok(Self {
            num_k_heads,
            num_v_heads,
            k_head_dim,
            v_head_dim,
            conv_kernel_size,
            num_local_layers,
            in_proj_qkv: Linear::from_dense(make_w(conv_dim, hidden_size, 1)?, None, ParallelMode::Replicated)?,
            in_proj_z: Linear::from_dense(make_w(val_dim, hidden_size, 2)?, None, ParallelMode::Replicated)?,
            in_proj_a: Linear::from_dense(make_w(num_v_heads, hidden_size, 3)?, None, ParallelMode::Replicated)?,
            in_proj_b: Linear::from_dense(make_w(num_v_heads, hidden_size, 4)?, None, ParallelMode::Replicated)?,
            out_proj: Linear::from_dense(make_w(hidden_size, val_dim, 5)?, None, ParallelMode::Replicated)?,
            conv_w: vec![0.25f32 / (conv_kernel_size as f32); conv_dim * conv_kernel_size],
            a_log: vec![-1.0f32; num_v_heads],
            dt_bias: vec![0.1f32; num_v_heads],
            norm_w: vec![1.0f32; v_head_dim],
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        source: &WeightSource,
        layer_prefix: &str,
        num_k_heads: usize,
        num_v_heads: usize,
        k_head_dim: usize,
        v_head_dim: usize,
        conv_kernel_size: usize,
        num_local_layers: usize,
        tp_rank: usize,
        tp_size: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<Self> {
        let ap = format!("{layer_prefix}.linear_attn");
        let load_vec = |name: &str| -> Result<Vec<f32>> {
            let t = source.load_tensor(name, backend)?;
            let raw = backend.copy_to_host(&t)?;
            Ok((0..t.numel()).map(|i| read_f32_elem(&raw, i, t.dtype)).collect())
        };
        Ok(Self {
            num_k_heads,
            num_v_heads,
            k_head_dim,
            v_head_dim,
            conv_kernel_size,
            num_local_layers,
            in_proj_qkv: load_linear(source, &format!("{ap}.in_proj_qkv"), false, ParallelMode::Replicated, tp_rank, tp_size, backend)?,
            in_proj_z: load_linear(source, &format!("{ap}.in_proj_z"), false, ParallelMode::Replicated, tp_rank, tp_size, backend)?,
            in_proj_a: load_linear(source, &format!("{ap}.in_proj_a"), false, ParallelMode::Replicated, tp_rank, tp_size, backend)?,
            in_proj_b: load_linear(source, &format!("{ap}.in_proj_b"), false, ParallelMode::Replicated, tp_rank, tp_size, backend)?,
            out_proj: load_linear(source, &format!("{ap}.out_proj"), false, ParallelMode::Replicated, tp_rank, tp_size, backend)?,
            conv_w: load_vec(&format!("{ap}.conv1d.weight"))?,
            a_log: load_vec(&format!("{ap}.A_log"))?,
            dt_bias: load_vec(&format!("{ap}.dt_bias"))?,
            norm_w: load_vec(&format!("{ap}.norm.weight"))?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        b: &dyn ComputeBackend,
        tp_comm: &dyn Communicator,
        norm_x: &Tensor,
        batch: &ForwardBatch,
        local_l: usize,
        kv_pool: &mut KvBlockPool,
        out: &mut Tensor,
    ) -> Result<()> {
        let t = norm_x.shape.dim(0)?;
        let dt = norm_x.dtype;
        let key_dim = self.num_k_heads * self.k_head_dim;
        let val_dim = self.num_v_heads * self.v_head_dim;
        let conv_dim = 2 * key_dim + val_dim;

        let mut qkv_t = b.alloc(Shape::new(&[t, conv_dim])?, dt)?;
        let mut z_t = b.alloc(Shape::new(&[t, val_dim])?, dt)?;
        let mut a_t = b.alloc(Shape::new(&[t, self.num_v_heads])?, dt)?;
        let mut b_t = b.alloc(Shape::new(&[t, self.num_v_heads])?, dt)?;

        self.in_proj_qkv.forward(b, tp_comm, norm_x, &mut qkv_t)?;
        self.in_proj_z.forward(b, tp_comm, norm_x, &mut z_t)?;
        self.in_proj_a.forward(b, tp_comm, norm_x, &mut a_t)?;
        self.in_proj_b.forward(b, tp_comm, norm_x, &mut b_t)?;

        let qkv_b = b.copy_to_host(&qkv_t)?;
        let z_b = b.copy_to_host(&z_t)?;
        let a_b = b.copy_to_host(&a_t)?;
        let b_b = b.copy_to_host(&b_t)?;

        // Map each token index 0..T to its sequence ID
        let mut token_seq_ids = vec![0u64; t];
        for (si, &sid) in batch.prefill_seq_ids.iter().enumerate() {
            let s0 = *batch.prefill_query_start_loc.get(si).unwrap_or(&0) as usize;
            let s1 = *batch.prefill_query_start_loc.get(si + 1).unwrap_or(&(batch.num_prefill_tokens as i32)) as usize;
            for ti in s0..s1.min(t) {
                token_seq_ids[ti] = sid;
            }
        }
        for (di, &sid) in batch.decode_seq_ids.iter().enumerate() {
            let ti = batch.num_prefill_tokens + di;
            if ti < t {
                token_seq_ids[ti] = sid;
            }
        }

        let mut out_val_bytes = vec![0u8; t * val_dim * dt.size_bytes()];
        let mut conv_in = vec![0.0f32; conv_dim];
        let mut conv_out = vec![0.0f32; conv_dim];
        let mut q_h = vec![0.0f32; self.k_head_dim];
        let mut k_h = vec![0.0f32; self.k_head_dim];
        let mut o_h = vec![0.0f32; self.v_head_dim];
        let mut pred = vec![0.0f32; self.v_head_dim];

        for ti in 0..t {
            let sid = token_seq_ids[ti];
            let seq_st = kv_pool.hybrid_states.get_or_init(sid, self.num_local_layers);
            let l_st = seq_st.ensure_layer(local_l);
            if l_st.conv.is_none() {
                l_st.conv = Some(Conv1dState::new(conv_dim, self.conv_kernel_size));
            }
            if l_st.matrix.is_none() {
                l_st.matrix = Some(RecurrentMatrixState::new(
                    self.num_v_heads,
                    self.k_head_dim,
                    self.v_head_dim,
                ));
            }

            for c in 0..conv_dim {
                conv_in[c] = read_f32_elem(&qkv_b, ti * conv_dim + c, dt);
            }
            l_st.conv.as_mut().unwrap().step(&conv_in, &self.conv_w, None, &mut conv_out);
            for v in &mut conv_out {
                *v = *v / (1.0 + (-*v).exp()); // SiLU
            }

            let mat = l_st.matrix.as_mut().unwrap();
            let q_slice = &conv_out[0..key_dim];
            let k_slice = &conv_out[key_dim..2 * key_dim];
            let v_slice = &conv_out[2 * key_dim..];
            let scale = 1.0f32 / (self.k_head_dim as f32).sqrt();

            for vh in 0..self.num_v_heads {
                let kh = vh * self.num_k_heads / self.num_v_heads.max(1);
                let mut q_ss = 1e-12f32;
                let mut k_ss = 1e-12f32;
                for d in 0..self.k_head_dim {
                    let qv = q_slice[kh * self.k_head_dim + d];
                    let kv = k_slice[kh * self.k_head_dim + d];
                    q_ss += qv * qv;
                    k_ss += kv * kv;
                    q_h[d] = qv;
                    k_h[d] = kv;
                }
                let q_inv = scale / q_ss.sqrt();
                let k_inv = 1.0f32 / k_ss.sqrt();
                for d in 0..self.k_head_dim {
                    q_h[d] *= q_inv;
                    k_h[d] *= k_inv;
                }

                let a_val = read_f32_elem(&a_b, ti * self.num_v_heads + vh, dt);
                let b_val = read_f32_elem(&b_b, ti * self.num_v_heads + vh, dt);
                let g = (-self.a_log[vh].exp() * softplus(a_val + self.dt_bias[vh])).exp();
                let beta = 1.0 / (1.0 + (-b_val).exp());

                let s_mat = mat.head_slice_mut(vh); // [k_head_dim, v_head_dim]
                let v_head = &v_slice[vh * self.v_head_dim..(vh + 1) * self.v_head_dim];

                for s_val in s_mat.iter_mut() {
                    *s_val *= g;
                }
                pred.fill(0.0);
                for kd in 0..self.k_head_dim {
                    let kv = k_h[kd];
                    let row = &s_mat[kd * self.v_head_dim..(kd + 1) * self.v_head_dim];
                    for vd in 0..self.v_head_dim {
                        pred[vd] += row[vd] * kv;
                    }
                }
                for kd in 0..self.k_head_dim {
                    let kv = k_h[kd] * beta;
                    let row = &mut s_mat[kd * self.v_head_dim..(kd + 1) * self.v_head_dim];
                    for vd in 0..self.v_head_dim {
                        row[vd] += kv * (v_head[vd] - pred[vd]);
                    }
                }
                o_h.fill(0.0);
                for kd in 0..self.k_head_dim {
                    let qv = q_h[kd];
                    let row = &s_mat[kd * self.v_head_dim..(kd + 1) * self.v_head_dim];
                    for vd in 0..self.v_head_dim {
                        o_h[vd] += row[vd] * qv;
                    }
                }

                // Per-head RMSNorm * silu(z)
                let mut o_ss = 0.0f32;
                for &ov in &o_h {
                    o_ss += ov * ov;
                }
                let rms_inv = 1.0f32 / (o_ss / (self.v_head_dim as f32) + 1e-6).sqrt();
                let dst_base = ti * val_dim + vh * self.v_head_dim;
                for vd in 0..self.v_head_dim {
                    let zv = read_f32_elem(&z_b, dst_base + vd, dt);
                    let z_silu = zv / (1.0 + (-zv).exp());
                    let gated = (o_h[vd] * rms_inv * self.norm_w[vd]) * z_silu;
                    write_f32_elem(&mut out_val_bytes, dst_base + vd, dt, gated);
                }
            }
        }

        let val_t = b.from_host_bytes(&out_val_bytes, Shape::new(&[t, val_dim])?, dt)?;
        self.out_proj.forward(b, tp_comm, &val_t, out)
    }

    pub fn size_bytes(&self) -> usize {
        self.in_proj_qkv.size_bytes()
            + self.in_proj_z.size_bytes()
            + self.in_proj_a.size_bytes()
            + self.in_proj_b.size_bytes()
            + self.out_proj.size_bytes()
            + (self.conv_w.len() + self.a_log.len() + self.dt_bias.len() + self.norm_w.len()) * 4
    }
}

/// MiniMax-M2 / M3 Lightning Linear Attention layer (per-head exponential decay + gated norm).
pub struct LightningLinearAttnLayer {
    pub num_heads: usize,
    pub head_dim: usize,
    pub num_local_layers: usize,
    qkvg_proj: Linear,
    out_proj: Linear,
    slopes: Vec<f32>,
    norm_w: Vec<f32>,
}

impl LightningLinearAttnLayer {
    pub fn from_synthetic(
        hidden_size: usize,
        num_heads: usize,
        head_dim: usize,
        num_local_layers: usize,
        backend: &dyn ComputeBackend,
        dt: DType,
        seed: u64,
    ) -> Result<Self> {
        let make_w = |rows: usize, cols: usize, salt: u64| -> Result<Tensor> {
            let n = rows * cols;
            let mut vals = Vec::with_capacity(n);
            let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(salt * 97) | 1;
            let sc = 1.0f32 / (cols as f32).sqrt().max(1.0);
            for _ in 0..n {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = (((st >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
                vals.push(u * sc * 0.4);
            }
            let f = backend.from_host_bytes(bytemuck::cast_slice(&vals), Shape::new(&[rows, cols])?, DType::F32)?;
            if dt == DType::F32 { Ok(f) } else {
                let mut o = backend.alloc(Shape::new(&[rows, cols])?, dt)?;
                backend.cast_dtype(&f, &mut o)?;
                Ok(o)
            }
        };
        let dim = num_heads * head_dim;
        let slopes = (0..num_heads)
            .map(|h| 2.0f32.powf(-8.0 * ((h + 1) as f32) / (num_heads as f32)))
            .collect();
        Ok(Self {
            num_heads,
            head_dim,
            num_local_layers,
            qkvg_proj: Linear::from_dense(make_w(4 * dim, hidden_size, 11)?, None, ParallelMode::Replicated)?,
            out_proj: Linear::from_dense(make_w(hidden_size, dim, 12)?, None, ParallelMode::Replicated)?,
            slopes,
            norm_w: vec![1.0; head_dim],
        })
    }

    pub fn forward(
        &self,
        b: &dyn ComputeBackend,
        tp_comm: &dyn Communicator,
        norm_x: &Tensor,
        batch: &ForwardBatch,
        local_l: usize,
        kv_pool: &mut KvBlockPool,
        out: &mut Tensor,
    ) -> Result<()> {
        let t = norm_x.shape.dim(0)?;
        let dt = norm_x.dtype;
        let dim = self.num_heads * self.head_dim;
        let mut qkvg = b.alloc(Shape::new(&[t, 4 * dim])?, dt)?;
        self.qkvg_proj.forward(b, tp_comm, norm_x, &mut qkvg)?;
        let raw = b.copy_to_host(&qkvg)?;

        let mut token_seq_ids = vec![0u64; t];
        for (si, &sid) in batch.prefill_seq_ids.iter().enumerate() {
            let s0 = *batch.prefill_query_start_loc.get(si).unwrap_or(&0) as usize;
            let s1 = *batch.prefill_query_start_loc.get(si + 1).unwrap_or(&(batch.num_prefill_tokens as i32)) as usize;
            for ti in s0..s1.min(t) { token_seq_ids[ti] = sid; }
        }
        for (di, &sid) in batch.decode_seq_ids.iter().enumerate() {
            let ti = batch.num_prefill_tokens + di;
            if ti < t { token_seq_ids[ti] = sid; }
        }

        let mut out_bytes = vec![0u8; t * dim * dt.size_bytes()];
        let mut o_h = vec![0.0f32; self.head_dim];
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        for ti in 0..t {
            let sid = token_seq_ids[ti];
            let l_st = kv_pool.hybrid_states.get_or_init(sid, self.num_local_layers).ensure_layer(local_l);
            if l_st.matrix.is_none() {
                l_st.matrix = Some(RecurrentMatrixState::new(self.num_heads, self.head_dim, self.head_dim));
            }
            let mat = l_st.matrix.as_mut().unwrap();
            let base = ti * 4 * dim;
            for h in 0..self.num_heads {
                let ho = h * self.head_dim;
                let decay = (-self.slopes[h]).exp();
                let s_mat = mat.head_slice_mut(h);
                for kd in 0..self.head_dim {
                    let kv = read_f32_elem(&raw, base + dim + ho + kd, dt);
                    let k_act = kv / (1.0 + (-kv).exp());
                    let row = &mut s_mat[kd * self.head_dim..(kd + 1) * self.head_dim];
                    for vd in 0..self.head_dim {
                        let vv = read_f32_elem(&raw, base + 2 * dim + ho + vd, dt);
                        row[vd] = decay * row[vd] + k_act * vv;
                    }
                }
                o_h.fill(0.0);
                for kd in 0..self.head_dim {
                    let qv = read_f32_elem(&raw, base + ho + kd, dt);
                    let q_act = (qv / (1.0 + (-qv).exp())) * scale;
                    let row = &s_mat[kd * self.head_dim..(kd + 1) * self.head_dim];
                    for vd in 0..self.head_dim {
                        o_h[vd] += row[vd] * q_act;
                    }
                }
                let mut ss = 0.0f32;
                for &ov in &o_h { ss += ov * ov; }
                let inv = 1.0f32 / (ss / (self.head_dim as f32) + 1e-6).sqrt();
                for vd in 0..self.head_dim {
                    let gv = read_f32_elem(&raw, base + 3 * dim + ho + vd, dt);
                    let g_sig = 1.0 / (1.0 + (-gv).exp());
                    write_f32_elem(&mut out_bytes, ti * dim + ho + vd, dt, o_h[vd] * inv * self.norm_w[vd] * g_sig);
                }
            }
        }

        let val_t = b.from_host_bytes(&out_bytes, Shape::new(&[t, dim])?, dt)?;
        self.out_proj.forward(b, tp_comm, &val_t, out)
    }

    pub fn size_bytes(&self) -> usize {
        self.qkvg_proj.size_bytes() + self.out_proj.size_bytes() + (self.slopes.len() + self.norm_w.len()) * 4
    }
}
