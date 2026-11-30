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
        Ok(Self {
            num_heads,
            head_dim,
            d_state,
            d_conv,
            n_groups: n_groups.max(1),
            num_local_layers,
            in_proj: Linear::from_dense(make_w(in_dim, hidden_size, 21)?, None, ParallelMode::Replicated)?,
            out_proj: Linear::from_dense(make_w(hidden_size, d_inner, 22)?, None, ParallelMode::Replicated)?,
            conv_w: vec![0.25f32 / (d_conv as f32); conv_dim * d_conv],
            a_log: vec![-1.0f32; num_heads],
            d_skip: vec![1.0f32; num_heads],
            dt_bias: vec![0.1f32; num_heads],
            norm_w: vec![1.0f32; d_inner],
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
        let load_vec = |name: &str| -> Result<Vec<f32>> {
            let t = source.load_tensor(name, backend)?;
            let raw = backend.copy_to_host(&t)?;
            Ok((0..t.numel()).map(|i| read_f32_elem(&raw, i, t.dtype)).collect())
        };
        Ok(Self {
            num_heads,
            head_dim,
            d_state,
            d_conv,
            n_groups: n_groups.max(1),
            num_local_layers,
            in_proj: load_linear(source, &format!("{mp}.in_proj"), false, ParallelMode::Replicated, tp_rank, tp_size, backend)?,
            out_proj: load_linear(source, &format!("{mp}.out_proj"), false, ParallelMode::Replicated, tp_rank, tp_size, backend)?,
            conv_w: load_vec(&format!("{mp}.conv1d.weight"))?,
            a_log: load_vec(&format!("{mp}.A_log"))?,
            d_skip: load_vec(&format!("{mp}.D"))?,
            dt_bias: load_vec(&format!("{mp}.dt_bias"))?,
            norm_w: load_vec(&format!("{mp}.norm.weight"))?,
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
        let raw = b.copy_to_host(&proj)?;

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

        let mut out_bytes = vec![0u8; t * d_inner * dt.size_bytes()];
        let mut conv_in = vec![0.0f32; conv_dim];
        let mut conv_out = vec![0.0f32; conv_dim];
        let mut y_buf = vec![0.0f32; d_inner];

        for ti in 0..t {
            let sid = token_seq_ids[ti];
            let l_st = kv_pool.hybrid_states.get_or_init(sid, self.num_local_layers).ensure_layer(local_l);
            if l_st.conv.is_none() {
                l_st.conv = Some(Conv1dState::new(conv_dim, self.d_conv));
            }
            if l_st.matrix.is_none() {
                l_st.matrix = Some(RecurrentMatrixState::new(self.num_heads, self.head_dim, self.d_state));
            }

            let base = ti * in_dim;
            for c in 0..conv_dim {
                conv_in[c] = read_f32_elem(&raw, base + d_inner + c, dt);
            }
            l_st.conv.as_mut().unwrap().step(&conv_in, &self.conv_w, None, &mut conv_out);
            for v in &mut conv_out {
                *v = *v / (1.0 + (-*v).exp());
            }

            let mat = l_st.matrix.as_mut().unwrap();
            let x_sl = &conv_out[0..d_inner];
            let b_sl = &conv_out[d_inner..d_inner + d_bc];
            let c_sl = &conv_out[d_inner + d_bc..];

            y_buf.fill(0.0);
            for h in 0..self.num_heads {
                let grp = h * self.n_groups / self.num_heads.max(1);
                let dt_raw = read_f32_elem(&raw, base + d_inner + conv_dim + h, dt);
                let dt_val = softplus(dt_raw + self.dt_bias[h]);
                let da = (-self.a_log[h].exp() * dt_val).exp();
                let b_vec = &b_sl[grp * self.d_state..(grp + 1) * self.d_state];
                let c_vec = &c_sl[grp * self.d_state..(grp + 1) * self.d_state];
                let st_mat = mat.head_slice_mut(h); // [head_dim, d_state]

                for p in 0..self.head_dim {
                    let xp = x_sl[h * self.head_dim + p];
                    let row = &mut st_mat[p * self.d_state..(p + 1) * self.d_state];
                    let mut y_acc = self.d_skip[h] * xp;
                    for s in 0..self.d_state {
                        let ns = da * row[s] + dt_val * b_vec[s] * xp;
                        row[s] = ns;
                        y_acc += ns * c_vec[s];
                    }
                    let zv = read_f32_elem(&raw, base + h * self.head_dim + p, dt);
                    let z_silu = zv / (1.0 + (-zv).exp());
                    y_buf[h * self.head_dim + p] = y_acc * z_silu;
                }
            }

            let mut ss = 0.0f32;
            for &yv in &y_buf { ss += yv * yv; }
            let inv = 1.0f32 / (ss / (d_inner as f32) + 1e-6).sqrt();
            for i in 0..d_inner {
                write_f32_elem(&mut out_bytes, ti * d_inner + i, dt, y_buf[i] * inv * self.norm_w[i]);
            }
        }

        let val_t = b.from_host_bytes(&out_bytes, Shape::new(&[t, d_inner])?, dt)?;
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
