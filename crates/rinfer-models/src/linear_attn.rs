use crate::linear::{load_linear, try_fuse_linears, Linear, ParallelMode};
use crate::traits::ForwardBatch;
use rinfer_core::{
    read_f32_elem, Communicator, ComputeBackend, DType, Result, RinferError, Shape, Tensor,
};
use rinfer_formats::WeightSource;
use rinfer_kv::KvBlockPool;
use std::collections::HashMap;

/// Pooled fixed-slot state storage for Gated DeltaNet layers across concurrent sequences,
/// keeping tensor addresses stable so CUDA Graph capture/replay works with zero allocations.
pub struct GdnStatePool {
    max_slots: usize,
    seq_to_slot: HashMap<u64, u32>,
    free_slots: Vec<u32>,
    pub conv_pools: Vec<Tensor>, // [max_slots, conv_dim, conv_k - 1] F32 per GDN layer
    pub s_pools: Vec<Tensor>,    // [max_slots, num_v_heads, k_head_dim, v_head_dim] F32 per GDN layer
}

impl GdnStatePool {
    pub fn new(
        num_gdn_layers: usize,
        conv_dim: usize,
        conv_k: usize,
        num_v_heads: usize,
        k_head_dim: usize,
        v_head_dim: usize,
        max_slots: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<Self> {
        let hist = conv_k.saturating_sub(1).max(1);
        let mut conv_pools = Vec::with_capacity(num_gdn_layers);
        let mut s_pools = Vec::with_capacity(num_gdn_layers);
        for _ in 0..num_gdn_layers {
            conv_pools.push(backend.alloc_zeros(Shape::new(&[max_slots, conv_dim, hist])?, DType::F32)?);
            s_pools.push(backend.alloc_zeros(
                Shape::new(&[max_slots, num_v_heads, k_head_dim, v_head_dim])?,
                DType::F32,
            )?);
        }
        let free_slots = (0..max_slots as u32).rev().collect();
        Ok(Self {
            max_slots,
            seq_to_slot: HashMap::new(),
            free_slots,
            conv_pools,
            s_pools,
        })
    }

    pub fn alloc_or_get_slot(&mut self, seq_id: u64, backend: &dyn ComputeBackend) -> Result<u32> {
        if let Some(&s) = self.seq_to_slot.get(&seq_id) {
            return Ok(s);
        }
        let slot = self.free_slots.pop().ok_or_else(|| {
            RinferError::OutOfMemory(format!(
                "GdnStatePool exhausted ({} concurrent seqs max)",
                self.max_slots
            ))
        })?;
        let su = slot as usize;
        for pool in self.conv_pools.iter_mut().chain(self.s_pools.iter_mut()) {
            let mut row = pool.slice_outer(su, su + 1)?;
            backend.zero_fill(&mut row)?;
        }
        self.seq_to_slot.insert(seq_id, slot);
        Ok(slot)
    }

    pub fn free_slot(&mut self, seq_id: u64) {
        if let Some(slot) = self.seq_to_slot.remove(&seq_id) {
            self.free_slots.push(slot);
        }
    }

    pub fn active_count(&self) -> usize {
        self.seq_to_slot.len()
    }
}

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

enum QkvzProj {
    Fused(Linear),
    Unfused { qkv: Linear, z: Linear },
}

enum AbProj {
    Fused(Linear),
    Unfused { a: Linear, b: Linear },
}

/// Qwen3.5 / Qwen3.6 / Qwen3.8 / Qwen3-Next / Kimi-Linear Gated DeltaNet Linear Attention layer.
pub struct GatedDeltaNetLayer {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub num_local_layers: usize,
    in_proj_qkvz: QkvzProj,
    in_proj_ab: AbProj,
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
    pub fn conv_dim(&self) -> usize {
        2 * self.num_k_heads * self.k_head_dim + self.num_v_heads * self.v_head_dim
    }

    pub fn val_dim(&self) -> usize {
        self.num_v_heads * self.v_head_dim
    }

    fn build_qkvz(qkv: Linear, z: Linear, backend: &dyn ComputeBackend) -> Result<QkvzProj> {
        Ok(match try_fuse_linears(vec![qkv, z], backend)? {
            Ok(fused) => QkvzProj::Fused(fused),
            Err(mut v) => {
                let z = v.pop().unwrap();
                let qkv = v.pop().unwrap();
                QkvzProj::Unfused { qkv, z }
            }
        })
    }

    fn build_ab(a: Linear, b: Linear, backend: &dyn ComputeBackend) -> Result<AbProj> {
        Ok(match try_fuse_linears(vec![a, b], backend)? {
            Ok(fused) => AbProj::Fused(fused),
            Err(mut v) => {
                let b = v.pop().unwrap();
                let a = v.pop().unwrap();
                AbProj::Unfused { a, b }
            }
        })
    }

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

        let qkv = Linear::from_dense(make_w(conv_dim, hidden_size, 1)?, None, ParallelMode::Replicated)?;
        let z = Linear::from_dense(make_w(val_dim, hidden_size, 2)?, None, ParallelMode::Replicated)?;
        let a = Linear::from_dense(make_w(num_v_heads, hidden_size, 3)?, None, ParallelMode::Replicated)?;
        let b = Linear::from_dense(make_w(num_v_heads, hidden_size, 4)?, None, ParallelMode::Replicated)?;

        Ok(Self {
            num_k_heads,
            num_v_heads,
            k_head_dim,
            v_head_dim,
            conv_kernel_size,
            num_local_layers,
            in_proj_qkvz: Self::build_qkvz(qkv, z, backend)?,
            in_proj_ab: Self::build_ab(a, b, backend)?,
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
        let conv_dim = 2 * num_k_heads * k_head_dim + num_v_heads * v_head_dim;
        let load_vec = |name: &str, shape: &[usize]| -> Result<(Vec<f32>, Tensor)> {
            let t = source.load_tensor(name, backend)?;
            let raw = backend.copy_to_host(&t)?;
            let vec: Vec<f32> = (0..t.numel()).map(|i| read_f32_elem(&raw, i, t.dtype)).collect();
            let dev = upload_f32_vec(backend, &vec, shape)?;
            Ok((vec, dev))
        };
        let (conv_w, conv_w_dev) = load_vec(&format!("{ap}.conv1d.weight"), &[conv_dim, conv_kernel_size])?;
        let (a_log, a_log_dev) = load_vec(&format!("{ap}.A_log"), &[num_v_heads])?;
        let (dt_bias, dt_bias_dev) = load_vec(&format!("{ap}.dt_bias"), &[num_v_heads])?;
        let (norm_w, norm_w_dev) = load_vec(&format!("{ap}.norm.weight"), &[v_head_dim])?;
        let qkv = load_linear(source, &format!("{ap}.in_proj_qkv"), false, ParallelMode::Replicated, tp_rank, tp_size, backend)?;
        let z = load_linear(source, &format!("{ap}.in_proj_z"), false, ParallelMode::Replicated, tp_rank, tp_size, backend)?;
        let a = load_linear(source, &format!("{ap}.in_proj_a"), false, ParallelMode::Replicated, tp_rank, tp_size, backend)?;
        let b = load_linear(source, &format!("{ap}.in_proj_b"), false, ParallelMode::Replicated, tp_rank, tp_size, backend)?;
        Ok(Self {
            num_k_heads,
            num_v_heads,
            k_head_dim,
            v_head_dim,
            conv_kernel_size,
            num_local_layers,
            in_proj_qkvz: Self::build_qkvz(qkv, z, backend)?,
            in_proj_ab: Self::build_ab(a, b, backend)?,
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
        gdn_layer_idx: usize,
        gdn_pool: &mut GdnStatePool,
        kv_pool: &mut KvBlockPool,
        qkvz_scratch: &mut Tensor,
        ab_scratch: &mut Tensor,
        conv_out_scratch: &mut Tensor,
        val_scratch: &mut Tensor,
        p_slots_t: Option<&Tensor>,
        p_qsl_t: Option<&Tensor>,
        d_slots_t: Option<&Tensor>,
        out: &mut Tensor,
    ) -> Result<()> {
        let t = norm_x.shape.dim(0)?;
        let dt = norm_x.dtype;
        let key_dim = self.num_k_heads * self.k_head_dim;
        let val_dim = self.num_v_heads * self.v_head_dim;
        let conv_dim = 2 * key_dim + val_dim;
        let qkvz_dim = conv_dim + val_dim;
        let ab_dim = 2 * self.num_v_heads;

        let mut qkvz_t = qkvz_scratch.slice_outer(0, t)?;
        match &self.in_proj_qkvz {
            QkvzProj::Fused(lin) => {
                lin.forward(b, tp_comm, norm_x, &mut qkvz_t)?;
            }
            QkvzProj::Unfused { qkv, z } => {
                let mut qkv_tmp = b.alloc(Shape::new(&[t, conv_dim])?, dt)?;
                let mut z_tmp = b.alloc(Shape::new(&[t, val_dim])?, dt)?;
                qkv.forward(b, tp_comm, norm_x, &mut qkv_tmp)?;
                z.forward(b, tp_comm, norm_x, &mut z_tmp)?;
                b.concat_last_dim(&qkv_tmp, &z_tmp, &mut qkvz_t)?;
            }
        }

        let mut ab_t = ab_scratch.slice_outer(0, t)?;
        match &self.in_proj_ab {
            AbProj::Fused(lin) => {
                lin.forward(b, tp_comm, norm_x, &mut ab_t)?;
            }
            AbProj::Unfused { a, b: b_lin } => {
                let mut a_tmp = b.alloc(Shape::new(&[t, self.num_v_heads])?, dt)?;
                let mut b_tmp = b.alloc(Shape::new(&[t, self.num_v_heads])?, dt)?;
                a.forward(b, tp_comm, norm_x, &mut a_tmp)?;
                b_lin.forward(b, tp_comm, norm_x, &mut b_tmp)?;
                b.concat_last_dim(&a_tmp, &b_tmp, &mut ab_t)?;
            }
        }

        let val_t = val_scratch.slice_outer(0, t)?;
        let conv_out_t = conv_out_scratch.slice_outer(0, t)?;
        let p_toks = batch.num_prefill_tokens;
        let p_seqs = batch.prefill_seq_ids.len();
        let d_seqs = batch.num_decode_seqs;
        let has_batched_meta = (p_toks > 0 && p_slots_t.is_some() && p_qsl_t.is_some())
            || (d_seqs > 0 && d_slots_t.is_some());

        let mut used_batched = false;
        if has_batched_meta {
            let mut try_ok = true;
            if p_toks > 0 {
                let pqkvz = qkvz_t.slice_outer(0, p_toks)?;
                let pab = ab_t.slice_outer(0, p_toks)?;
                let mut pco = conv_out_t.slice_outer(0, p_toks)?;
                let mut pvo = val_t.slice_outer(0, p_toks)?;
                match b.gated_deltanet_batched(
                    &pqkvz,
                    &pab,
                    &self.conv_w_dev,
                    &self.a_log_dev,
                    &self.dt_bias_dev,
                    &self.norm_w_dev,
                    &mut gdn_pool.conv_pools[gdn_layer_idx],
                    &mut gdn_pool.s_pools[gdn_layer_idx],
                    p_slots_t.unwrap(),
                    Some(p_qsl_t.unwrap()),
                    p_seqs,
                    self.num_k_heads,
                    self.num_v_heads,
                    self.k_head_dim,
                    self.v_head_dim,
                    self.conv_kernel_size,
                    Some(&mut pco),
                    &mut pvo,
                ) {
                    Ok(()) => {}
                    Err(RinferError::Unsupported(_)) => try_ok = false,
                    Err(e) => return Err(e),
                }
            }
            if try_ok && d_seqs > 0 {
                let dqkvz = qkvz_t.slice_outer(p_toks, t)?;
                let dab = ab_t.slice_outer(p_toks, t)?;
                let mut dco = conv_out_t.slice_outer(p_toks, t)?;
                let mut dvo = val_t.slice_outer(p_toks, t)?;
                match b.gated_deltanet_batched(
                    &dqkvz,
                    &dab,
                    &self.conv_w_dev,
                    &self.a_log_dev,
                    &self.dt_bias_dev,
                    &self.norm_w_dev,
                    &mut gdn_pool.conv_pools[gdn_layer_idx],
                    &mut gdn_pool.s_pools[gdn_layer_idx],
                    d_slots_t.unwrap(),
                    None,
                    d_seqs,
                    self.num_k_heads,
                    self.num_v_heads,
                    self.k_head_dim,
                    self.v_head_dim,
                    self.conv_kernel_size,
                    Some(&mut dco),
                    &mut dvo,
                ) {
                    Ok(()) => {}
                    Err(RinferError::Unsupported(_)) => try_ok = false,
                    Err(e) => return Err(e),
                }
            }
            if p_toks == 0 && d_seqs == 0 {
                try_ok = false;
            }
            used_batched = try_ok;
        }

        if !used_batched {
            let mut qkv_all = b.alloc(Shape::new(&[t, conv_dim])?, dt)?;
            let mut z_all = b.alloc(Shape::new(&[t, val_dim])?, dt)?;
            let mut a_all = b.alloc(Shape::new(&[t, self.num_v_heads])?, dt)?;
            let mut b_all = b.alloc(Shape::new(&[t, self.num_v_heads])?, dt)?;
            let mut dummy = b.alloc(Shape::new(&[t, 1])?, dt)?;
            let _ = (qkvz_dim, ab_dim);
            b.split_qkv(&qkvz_t, conv_dim, val_dim, 0, &mut qkv_all, &mut z_all, &mut dummy)?;
            b.split_qkv(&ab_t, self.num_v_heads, self.num_v_heads, 0, &mut a_all, &mut b_all, &mut dummy)?;
            for (sid, s0, s1) in seq_token_spans(batch, t) {
                let qkv_s = qkv_all.slice_outer(s0, s1)?;
                let z_s = z_all.slice_outer(s0, s1)?;
                let a_s = a_all.slice_outer(s0, s1)?;
                let b_s = b_all.slice_outer(s0, s1)?;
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
        }

        self.out_proj.forward(b, tp_comm, &val_t, out)
    }

    pub fn size_bytes(&self) -> usize {
        let qkvz_sz = match &self.in_proj_qkvz {
            QkvzProj::Fused(l) => l.size_bytes(),
            QkvzProj::Unfused { qkv, z } => qkv.size_bytes() + z.size_bytes(),
        };
        let ab_sz = match &self.in_proj_ab {
            AbProj::Fused(l) => l.size_bytes(),
            AbProj::Unfused { a, b } => a.size_bytes() + b.size_bytes(),
        };
        qkvz_sz
            + ab_sz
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
