use crate::linear::{load_linear, Linear, ParallelMode};
use crate::traits::ForwardBatch;
use rinfer_core::{
    read_f32_elem, Communicator, ComputeBackend, DType, Result, Shape, Tensor,
};
use rinfer_formats::WeightSource;
use rinfer_kv::KvBlockPool;

fn upload_f32_vec(backend: &dyn ComputeBackend, vals: &[f32], shape: &[usize]) -> Result<Tensor> {
    backend.from_host_bytes(bytemuck::cast_slice(vals), Shape::new(shape)?, DType::F32)
}

fn seq_token_spans(batch: &ForwardBatch, t: usize) -> Vec<(u64, usize, usize)> {
    let mut spans = Vec::new();
    for (si, &sid) in batch.prefill_seq_ids.iter().enumerate() {
        let s0 = (*batch.prefill_query_start_loc.get(si).unwrap_or(&0) as usize).min(t);
        let s1 = (*batch
            .prefill_query_start_loc
            .get(si + 1)
            .unwrap_or(&(batch.num_prefill_tokens as i32)) as usize)
            .min(t);
        if s0 < s1 {
            spans.push((sid, s0, s1));
        }
    }
    for (di, &sid) in batch.decode_seq_ids.iter().enumerate() {
        let ti = batch.num_prefill_tokens + di;
        if ti < t {
            spans.push((sid, ti, ti + 1));
        }
    }
    if spans.is_empty() && t > 0 {
        spans.push((0, 0, t));
    }
    spans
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
    conv_w_dev: Tensor,
    a_log_dev: Tensor,
    dt_bias_dev: Tensor,
    norm_w_dev: Tensor,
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

        let conv_w = vec![0.25f32 / (conv_kernel_size as f32); conv_dim * conv_kernel_size];
        let a_log = vec![-1.0f32; num_v_heads];
        let dt_bias = vec![0.1f32; num_v_heads];
        let norm_w = vec![1.0f32; v_head_dim];
        let conv_w_dev = upload_f32_vec(backend, &conv_w, &[conv_dim, conv_kernel_size])?;
        let a_log_dev = upload_f32_vec(backend, &a_log, &[num_v_heads])?;
        let dt_bias_dev = upload_f32_vec(backend, &dt_bias, &[num_v_heads])?;
        let norm_w_dev = upload_f32_vec(backend, &norm_w, &[v_head_dim])?;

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
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            conv_w_dev,
            a_log_dev,
            dt_bias_dev,
            norm_w_dev,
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
        let load_vec = |name: &str| -> Result<(Vec<f32>, Tensor)> {
            let t = source.load_tensor(name, backend)?;
            let raw = backend.copy_to_host(&t)?;
            let vec: Vec<f32> = (0..t.numel()).map(|i| read_f32_elem(&raw, i, t.dtype)).collect();
            let dev = upload_f32_vec(backend, &vec, t.shape.as_slice())?;
            Ok((vec, dev))
        };
        let (conv_w, conv_w_dev) = load_vec(&format!("{ap}.conv1d.weight"))?;
        let (a_log, a_log_dev) = load_vec(&format!("{ap}.A_log"))?;
        let (dt_bias, dt_bias_dev) = load_vec(&format!("{ap}.dt_bias"))?;
        let (norm_w, norm_w_dev) = load_vec(&format!("{ap}.norm.weight"))?;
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
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            conv_w_dev,
            a_log_dev,
            dt_bias_dev,
            norm_w_dev,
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

        let val_t = b.alloc(Shape::new(&[t, val_dim])?, dt)?;
        for (sid, s0, s1) in seq_token_spans(batch, t) {
            let qkv_s = qkv_t.slice_outer(s0, s1)?;
            let z_s = z_t.slice_outer(s0, s1)?;
            let a_s = a_t.slice_outer(s0, s1)?;
            let b_s = b_t.slice_outer(s0, s1)?;
            let mut val_s = val_t.slice_outer(s0, s1)?;
            let (conv_opt, s_st) = kv_pool.hybrid_states.ensure_layer_device(
                sid,
                self.num_local_layers,
                local_l,
                b,
                Some((conv_dim, self.conv_kernel_size)),
                (self.num_v_heads, self.k_head_dim, self.v_head_dim),
            )?;
            let conv_st = conv_opt.unwrap();
            b.gated_deltanet_step(
                &qkv_s,
                &z_s,
                &a_s,
                &b_s,
                &self.conv_w_dev,
                &self.a_log_dev,
                &self.dt_bias_dev,
                &self.norm_w_dev,
                conv_st,
                s_st,
                self.num_k_heads,
                self.num_v_heads,
                self.k_head_dim,
                self.v_head_dim,
                self.conv_kernel_size,
                &mut val_s,
            )?;
        }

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
    slopes_dev: Tensor,
    norm_w_dev: Tensor,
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
        let slopes: Vec<f32> = (0..num_heads)
            .map(|h| 2.0f32.powf(-8.0 * ((h + 1) as f32) / (num_heads as f32)))
            .collect();
        let norm_w = vec![1.0f32; head_dim];
        let slopes_dev = upload_f32_vec(backend, &slopes, &[num_heads])?;
        let norm_w_dev = upload_f32_vec(backend, &norm_w, &[head_dim])?;
        Ok(Self {
            num_heads,
            head_dim,
            num_local_layers,
            qkvg_proj: Linear::from_dense(make_w(4 * dim, hidden_size, 11)?, None, ParallelMode::Replicated)?,
            out_proj: Linear::from_dense(make_w(hidden_size, dim, 12)?, None, ParallelMode::Replicated)?,
            slopes,
            norm_w,
            slopes_dev,
            norm_w_dev,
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
        let val_t = b.alloc(Shape::new(&[t, dim])?, dt)?;

        for (sid, s0, s1) in seq_token_spans(batch, t) {
            let qkvg_s = qkvg.slice_outer(s0, s1)?;
            let mut val_s = val_t.slice_outer(s0, s1)?;
            let (_conv, s_st) = kv_pool.hybrid_states.ensure_layer_device(
                sid,
                self.num_local_layers,
                local_l,
                b,
                None,
                (self.num_heads, self.head_dim, self.head_dim),
            )?;
            b.lightning_linear_attn_step(
                &qkvg_s,
                &self.slopes_dev,
                &self.norm_w_dev,
                s_st,
                self.num_heads,
                self.head_dim,
                &mut val_s,
            )?;
        }

        self.out_proj.forward(b, tp_comm, &val_t, out)
    }

    pub fn size_bytes(&self) -> usize {
        self.qkvg_proj.size_bytes() + self.out_proj.size_bytes() + (self.slopes.len() + self.norm_w.len()) * 4
    }
}
