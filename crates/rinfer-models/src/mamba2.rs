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

/// Mamba-2 State-Space Duality (SSD) layer for Nemotron-3/H, Granite 4 Hybrid, and Jamba.
pub struct Mamba2SsmLayer {
    pub num_heads: usize,
    pub head_dim: usize,
    pub d_state: usize,
    pub d_conv: usize,
    pub n_groups: usize,
    pub num_local_layers: usize,
    in_proj: Linear,
    out_proj: Linear,
    conv_w: Vec<f32>,
    a_log: Vec<f32>,
    d_skip: Vec<f32>,
    dt_bias: Vec<f32>,
    norm_w: Vec<f32>,
    conv_w_dev: Tensor,
    a_log_dev: Tensor,
    d_skip_dev: Tensor,
    dt_bias_dev: Tensor,
    norm_w_dev: Tensor,
}

impl Mamba2SsmLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn from_synthetic(
        hidden_size: usize,
        num_heads: usize,
        head_dim: usize,
        d_state: usize,
        d_conv: usize,
        n_groups: usize,
        num_local_layers: usize,
        backend: &dyn ComputeBackend,
        dt: DType,
        seed: u64,
    ) -> Result<Self> {
        let make_w = |rows: usize, cols: usize, salt: u64| -> Result<Tensor> {
            let n = rows * cols;
            let mut vals = Vec::with_capacity(n);
            let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(salt * 131) | 1;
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
        let d_inner = num_heads * head_dim;
        let d_bc = n_groups * d_state;
        let conv_dim = d_inner + 2 * d_bc;
        let in_dim = 2 * d_inner + 2 * d_bc + num_heads;
        let conv_w = vec![0.25f32 / (d_conv as f32); conv_dim * d_conv];
        let a_log = vec![-1.0f32; num_heads];
        let d_skip = vec![1.0f32; num_heads];
        let dt_bias = vec![0.1f32; num_heads];
        let norm_w = vec![1.0f32; d_inner];
        let conv_w_dev = upload_f32_vec(backend, &conv_w, &[conv_dim, d_conv])?;
        let a_log_dev = upload_f32_vec(backend, &a_log, &[num_heads])?;
        let d_skip_dev = upload_f32_vec(backend, &d_skip, &[num_heads])?;
        let dt_bias_dev = upload_f32_vec(backend, &dt_bias, &[num_heads])?;
        let norm_w_dev = upload_f32_vec(backend, &norm_w, &[d_inner])?;
        Ok(Self {
            num_heads,
            head_dim,
            d_state,
            d_conv,
            n_groups: n_groups.max(1),
            num_local_layers,
            in_proj: Linear::from_dense(make_w(in_dim, hidden_size, 21)?, None, ParallelMode::Replicated)?,
            out_proj: Linear::from_dense(make_w(hidden_size, d_inner, 22)?, None, ParallelMode::Replicated)?,
            conv_w,
            a_log,
            d_skip,
            dt_bias,
            norm_w,
            conv_w_dev,
            a_log_dev,
            d_skip_dev,
            dt_bias_dev,
            norm_w_dev,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        source: &WeightSource,
        layer_prefix: &str,
        num_heads: usize,
        head_dim: usize,
        d_state: usize,
        d_conv: usize,
        n_groups: usize,
        num_local_layers: usize,
        tp_rank: usize,
        tp_size: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<Self> {
        let mp = if source.contains(&format!("{layer_prefix}.mixer.in_proj.weight")) {
            format!("{layer_prefix}.mixer")
        } else {
            format!("{layer_prefix}.mamba")
        };
        let load_vec = |name: &str| -> Result<(Vec<f32>, Tensor)> {
            let t = source.load_tensor(name, backend)?;
            let raw = backend.copy_to_host(&t)?;
            let vec: Vec<f32> = (0..t.numel()).map(|i| read_f32_elem(&raw, i, t.dtype)).collect();
            let dev = upload_f32_vec(backend, &vec, t.shape.as_slice())?;
            Ok((vec, dev))
        };
        let (conv_w, conv_w_dev) = load_vec(&format!("{mp}.conv1d.weight"))?;
        let (a_log, a_log_dev) = load_vec(&format!("{mp}.A_log"))?;
        let (d_skip, d_skip_dev) = load_vec(&format!("{mp}.D"))?;
        let (dt_bias, dt_bias_dev) = load_vec(&format!("{mp}.dt_bias"))?;
        let (norm_w, norm_w_dev) = load_vec(&format!("{mp}.norm.weight"))?;
        Ok(Self {
            num_heads,
            head_dim,
            d_state,
            d_conv,
            n_groups: n_groups.max(1),
            num_local_layers,
            in_proj: load_linear(source, &format!("{mp}.in_proj"), false, ParallelMode::Replicated, tp_rank, tp_size, backend)?,
            out_proj: load_linear(source, &format!("{mp}.out_proj"), false, ParallelMode::Replicated, tp_rank, tp_size, backend)?,
            conv_w,
            a_log,
            d_skip,
            dt_bias,
            norm_w,
            conv_w_dev,
            a_log_dev,
            d_skip_dev,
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
        let d_inner = self.num_heads * self.head_dim;
        let d_bc = self.n_groups * self.d_state;
        let conv_dim = d_inner + 2 * d_bc;
        let in_dim = d_inner + conv_dim + self.num_heads;

        let mut proj = b.alloc(Shape::new(&[t, in_dim])?, dt)?;
        self.in_proj.forward(b, tp_comm, norm_x, &mut proj)?;
        let val_t = b.alloc(Shape::new(&[t, d_inner])?, dt)?;

        for (sid, s0, s1) in seq_token_spans(batch, t) {
            let proj_s = proj.slice_outer(s0, s1)?;
            let mut val_s = val_t.slice_outer(s0, s1)?;
            let (conv_opt, ssm_st) = kv_pool.hybrid_states.ensure_layer_device(
                sid,
                self.num_local_layers,
                local_l,
                b,
                Some((conv_dim, self.d_conv)),
                (self.num_heads, self.head_dim, self.d_state),
            )?;
            let conv_st = conv_opt.unwrap();
            b.mamba2_ssd_step(
                &proj_s,
                &self.conv_w_dev,
                &self.a_log_dev,
                &self.d_skip_dev,
                &self.dt_bias_dev,
                &self.norm_w_dev,
                conv_st,
                ssm_st,
                self.num_heads,
                self.head_dim,
                self.d_state,
                self.d_conv,
                self.n_groups,
                &mut val_s,
            )?;
        }

        self.out_proj.forward(b, tp_comm, &val_t, out)
    }

    pub fn size_bytes(&self) -> usize {
        self.in_proj.size_bytes()
            + self.out_proj.size_bytes()
            + (self.conv_w.len()
                + self.a_log.len()
                + self.d_skip.len()
                + self.dt_bias.len()
                + self.norm_w.len())
                * 4
    }
}
