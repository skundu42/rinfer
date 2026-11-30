use crate::config::{HiddenAct, RouterKind};
use crate::linear::{load_linear, Linear, ParallelMode, WeightKind};
use rinfer_core::{
    read_f32_elem, Communicator, ComputeBackend, DType, Result, Shape,
    SingleDeviceComm, Tensor,
};
use rinfer_formats::WeightSource;

pub struct ExpertMlp {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

pub struct SparseMoE {
    pub router: Linear,
    pub e_score_correction_bias: Option<Vec<f32>>,
    pub e_score_correction_bias_dev: Option<Tensor>,
    pub experts: Vec<ExpertMlp>,
    pub stacked_gate_up: Option<Tensor>,
    pub stacked_down: Option<Tensor>,
    pub shared_expert: Option<(ExpertMlp, Option<Linear>)>,
    pub top_k: usize,
    pub router_kind: RouterKind,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub swiglu_limit: Option<f32>,
    pub hidden_act: HiddenAct,
    pub tp_sharded: bool,
    pub ep_rank: usize,
    pub ep_size: usize,
    pub num_global_experts: usize,
}

fn upload_bias_dev(bias: Option<&[f32]>, backend: &dyn ComputeBackend) -> Result<Option<Tensor>> {
    match bias {
        Some(v) => Ok(Some(backend.from_host_bytes(
            bytemuck::cast_slice(v),
            Shape::new(&[v.len()])?,
            DType::F32,
        )?)),
        None => Ok(None),
    }
}

fn build_stacked_experts(
    experts: &[ExpertMlp],
    backend: &dyn ComputeBackend,
) -> Result<Option<(Tensor, Tensor)>> {
    if experts.is_empty() {
        return Ok(None);
    }
    let first = &experts[0];
    let (
        WeightKind::Dense(ref g0),
        WeightKind::Dense(ref u0),
        WeightKind::Dense(ref d0),
    ) = (
        &first.gate_proj.weight,
        &first.up_proj.weight,
        &first.down_proj.weight,
    ) else {
        return Ok(None);
    };
    let dt = g0.dtype;
    let inter = first.gate_proj.out_features;
    let h = first.gate_proj.in_features;
    if u0.dtype != dt
        || d0.dtype != dt
        || first.up_proj.out_features != inter
        || first.down_proj.out_features != h
        || first.down_proj.in_features != inter
    {
        return Ok(None);
    }
    for exp in experts {
        if exp.gate_proj.bias.is_some()
            || exp.up_proj.bias.is_some()
            || exp.down_proj.bias.is_some()
        {
            return Ok(None);
        }
        let (
            WeightKind::Dense(ref gt),
            WeightKind::Dense(ref ut),
            WeightKind::Dense(ref dt_t),
        ) = (&exp.gate_proj.weight, &exp.up_proj.weight, &exp.down_proj.weight)
        else {
            return Ok(None);
        };
        if gt.dtype != dt || ut.dtype != dt || dt_t.dtype != dt {
            return Ok(None);
        }
    }

    let e_local = experts.len();
    let es = dt.size_bytes();
    let gu_each = inter * h * es;
    let dn_each = h * inter * es;
    let mut gu_bytes = Vec::with_capacity(e_local * 2 * gu_each);
    let mut dn_bytes = Vec::with_capacity(e_local * dn_each);
    for exp in experts {
        let WeightKind::Dense(ref gt) = exp.gate_proj.weight else { unreachable!() };
        let WeightKind::Dense(ref ut) = exp.up_proj.weight else { unreachable!() };
        let WeightKind::Dense(ref dt_t) = exp.down_proj.weight else { unreachable!() };
        gu_bytes.extend_from_slice(&backend.copy_to_host(gt)?);
        gu_bytes.extend_from_slice(&backend.copy_to_host(ut)?);
        dn_bytes.extend_from_slice(&backend.copy_to_host(dt_t)?);
    }
    let s_gu = backend.from_host_bytes(&gu_bytes, Shape::new(&[e_local, 2 * inter, h])?, dt)?;
    let s_dn = backend.from_host_bytes(&dn_bytes, Shape::new(&[e_local, h, inter])?, dt)?;
    Ok(Some((s_gu, s_dn)))
}

fn ep_expert_range(num_experts: usize, ep_rank: usize, ep_size: usize) -> (usize, usize) {
    let es = ep_size.max(1);
    let er = ep_rank.min(es - 1);
    let chunk = num_experts.div_ceil(es);
    let start = (er * chunk).min(num_experts);
    let end = ((er + 1) * chunk).min(num_experts);
    (start, end)
}

impl SparseMoE {
    #[allow(clippy::too_many_arguments)]
    pub fn from_synthetic(
        hidden_size: usize,
        moe_inter: usize,
        shared_inter: Option<usize>,
        num_experts: usize,
        top_k: usize,
        router_kind: RouterKind,
        has_bias_corr: bool,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        swiglu_limit: Option<f32>,
        hidden_act: HiddenAct,
        tp_rank: usize,
        tp_size: usize,
        backend: &dyn ComputeBackend,
        dt: DType,
        seed: u64,
    ) -> Result<Self> {
        Self::from_synthetic_ep(
            hidden_size,
            moe_inter,
            shared_inter,
            num_experts,
            top_k,
            router_kind,
            has_bias_corr,
            norm_topk_prob,
            routed_scaling_factor,
            swiglu_limit,
            hidden_act,
            tp_rank,
            tp_size,
            0,
            1,
            backend,
            dt,
            seed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_synthetic_ep(
        hidden_size: usize,
        moe_inter: usize,
        shared_inter: Option<usize>,
        num_experts: usize,
        top_k: usize,
        router_kind: RouterKind,
        has_bias_corr: bool,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        swiglu_limit: Option<f32>,
        hidden_act: HiddenAct,
        tp_rank: usize,
        tp_size: usize,
        ep_rank: usize,
        ep_size: usize,
        backend: &dyn ComputeBackend,
        dt: DType,
        seed: u64,
    ) -> Result<Self> {
        let make_full = |rows: usize, cols: usize, salt: u64| -> Vec<f32> {
            let mut vals = Vec::with_capacity(rows * cols);
            let mut st = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(salt.wrapping_mul(1442695040888963407))
                | 1;
            let sc = 1.0f32 / (cols as f32).sqrt().max(1.0);
            for _ in 0..rows * cols {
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

        let router = Linear::from_dense(
            make_w(num_experts, hidden_size, 1)?,
            None,
            ParallelMode::Replicated,
        )?;
        let e_score_correction_bias = if has_bias_corr {
            Some((0..num_experts).map(|e| ((e % 5) as f32 - 2.0) * 0.01).collect())
        } else {
            None
        };

        let ep_size = ep_size.max(1);
        let ep_rank = ep_rank.min(ep_size - 1);
        let (ep_start, ep_end) = ep_expert_range(num_experts, ep_rank, ep_size);
        let mut experts = Vec::with_capacity(ep_end - ep_start);
        for e in ep_start..ep_end {
            let base = 100 + (e as u64) * 17;
            experts.push(ExpertMlp {
                gate_proj: Linear::from_dense(make_col(moe_inter, hidden_size, base)?, None, ParallelMode::ColumnParallel)?,
                up_proj: Linear::from_dense(make_col(moe_inter, hidden_size, base + 1)?, None, ParallelMode::ColumnParallel)?,
                down_proj: Linear::from_dense(make_row(hidden_size, moe_inter, base + 2)?, None, ParallelMode::Replicated)?,
            });
        }

        let shared_expert = if ep_rank == 0 {
            match shared_inter {
                Some(si) if si > 0 => Some((
                    ExpertMlp {
                        gate_proj: Linear::from_dense(make_col(si, hidden_size, 9001)?, None, ParallelMode::ColumnParallel)?,
                        up_proj: Linear::from_dense(make_col(si, hidden_size, 9002)?, None, ParallelMode::ColumnParallel)?,
                        down_proj: Linear::from_dense(make_row(hidden_size, si, 9003)?, None, ParallelMode::Replicated)?,
                    },
                    Some(Linear::from_dense(make_w(1, hidden_size, 9004)?, None, ParallelMode::Replicated)?),
                )),
                _ => None,
            }
        } else {
            None
        };

        let e_score_correction_bias_dev =
            upload_bias_dev(e_score_correction_bias.as_deref(), backend)?;
        let stacked = build_stacked_experts(&experts, backend)?;
        let (stacked_gate_up, stacked_down) = match stacked {
            Some((gu, dn)) => (Some(gu), Some(dn)),
            None => (None, None),
        };
        Ok(Self {
            router,
            e_score_correction_bias,
            e_score_correction_bias_dev,
            experts,
            stacked_gate_up,
            stacked_down,
            shared_expert,
            top_k: top_k.max(1).min(num_experts.max(1)),
            router_kind,
            norm_topk_prob,
            routed_scaling_factor,
            swiglu_limit,
            hidden_act,
            tp_sharded: tp_size > 1,
            ep_rank,
            ep_size,
            num_global_experts: num_experts,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        source: &WeightSource,
        layer_prefix: &str,
        hidden_size: usize,
        moe_inter: usize,
        shared_inter: Option<usize>,
        num_experts: usize,
        top_k: usize,
        router_kind: RouterKind,
        has_bias_corr: bool,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        swiglu_limit: Option<f32>,
        hidden_act: HiddenAct,
        tp_rank: usize,
        tp_size: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<Self> {
        Self::load_ep(
            source,
            layer_prefix,
            hidden_size,
            moe_inter,
            shared_inter,
            num_experts,
            top_k,
            router_kind,
            has_bias_corr,
            norm_topk_prob,
            routed_scaling_factor,
            swiglu_limit,
            hidden_act,
            tp_rank,
            tp_size,
            0,
            1,
            backend,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_ep(
        source: &WeightSource,
        layer_prefix: &str,
        hidden_size: usize,
        moe_inter: usize,
        shared_inter: Option<usize>,
        num_experts: usize,
        top_k: usize,
        router_kind: RouterKind,
        has_bias_corr: bool,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        swiglu_limit: Option<f32>,
        hidden_act: HiddenAct,
        tp_rank: usize,
        tp_size: usize,
        ep_rank: usize,
        ep_size: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<Self> {
        let moe_p = format!("{layer_prefix}.mlp");
        let gate_pfx = if source.contains(&format!("{moe_p}.router.weight")) {
            format!("{moe_p}.router")
        } else {
            format!("{moe_p}.gate")
        };
        let router = load_linear(
            source,
            &gate_pfx,
            false,
            ParallelMode::Replicated,
            tp_rank,
            tp_size,
            backend,
        )?;

        let e_score_correction_bias = if has_bias_corr
            && source.contains(&format!("{gate_pfx}.e_score_correction_bias"))
        {
            let bt = source.load_tensor(&format!("{gate_pfx}.e_score_correction_bias"), backend)?;
            let raw = backend.copy_to_host(&bt)?;
            Some((0..bt.numel()).map(|i| read_f32_elem(&raw, i, bt.dtype)).collect())
        } else {
            None
        };

        // Load per-expert weights (or slice fused 3D packed tensors experts.gate_up_proj & experts.down_proj)
        let tp_size = tp_size.max(1);
        let ep_size = ep_size.max(1);
        let ep_rank = ep_rank.min(ep_size - 1);
        let (ep_start, ep_end) = ep_expert_range(num_experts, ep_rank, ep_size);
        let packed_gu_key = format!("{moe_p}.experts.gate_up_proj");
        let packed_dn_key = format!("{moe_p}.experts.down_proj");
        let mut experts = Vec::with_capacity(ep_end - ep_start);
        let load_down_sharded = |name: &str, full_cols: usize| -> Result<Linear> {
            if tp_size <= 1 {
                load_linear(source, name, false, ParallelMode::Replicated, tp_rank, tp_size, backend)
            } else {
                let mut lin = load_linear(source, name, false, ParallelMode::RowParallel, tp_rank, tp_size, backend)?;
                // Avoid per-expert AllReduce inside the loop; single AllReduce runs at end of SparseMoE::forward.
                let _ = full_cols;
                lin.parallel = ParallelMode::Replicated;
                Ok(lin)
            }
        };
        if source.contains(&packed_gu_key) && source.contains(&packed_dn_key) {
            let gu_full = source.load_tensor(&packed_gu_key, backend)?;
            let dn_full = source.load_tensor(&packed_dn_key, backend)?;
            let dt = gu_full.dtype;
            let gu_bytes = backend.copy_to_host(&gu_full)?;
            let dn_bytes = backend.copy_to_host(&dn_full)?;
            let es = dt.size_bytes();
            let half_gu = moe_inter * hidden_size * es;
            let inter_local = moe_inter / tp_size;
            let shard_gu_bytes = inter_local * hidden_size * es;
            let r_off_bytes = tp_rank * shard_gu_bytes;
            let expert_dn_bytes = hidden_size * moe_inter * es;
            let c0 = tp_rank * inter_local;
            for e in ep_start..ep_end {
                let g_off = e * 2 * half_gu + r_off_bytes;
                let u_off = e * 2 * half_gu + half_gu + r_off_bytes;
                let g_w = backend.from_host_bytes(
                    &gu_bytes[g_off..g_off + shard_gu_bytes],
                    Shape::new(&[inter_local, hidden_size])?,
                    dt,
                )?;
                let u_w = backend.from_host_bytes(
                    &gu_bytes[u_off..u_off + shard_gu_bytes],
                    Shape::new(&[inter_local, hidden_size])?,
                    dt,
                )?;
                let d_base = e * expert_dn_bytes;
                let mut d_sub = Vec::with_capacity(hidden_size * inter_local * es);
                for row in 0..hidden_size {
                    let row_off = d_base + (row * moe_inter + c0) * es;
                    d_sub.extend_from_slice(&dn_bytes[row_off..row_off + inter_local * es]);
                }
                let d_w = backend.from_host_bytes(
                    &d_sub,
                    Shape::new(&[hidden_size, inter_local])?,
                    dt,
                )?;
                experts.push(ExpertMlp {
                    gate_proj: Linear::from_dense(g_w, None, ParallelMode::ColumnParallel)?,
                    up_proj: Linear::from_dense(u_w, None, ParallelMode::ColumnParallel)?,
                    down_proj: Linear::from_dense(d_w, None, ParallelMode::Replicated)?,
                });
            }
        } else {
            for e in ep_start..ep_end {
                let ep = format!("{moe_p}.experts.{e}");
                let (g_name, u_name, d_name) = if source.contains(&format!("{ep}.w1.weight")) {
                    (format!("{ep}.w1"), format!("{ep}.w3"), format!("{ep}.w2"))
                } else {
                    (
                        format!("{ep}.gate_proj"),
                        format!("{ep}.up_proj"),
                        format!("{ep}.down_proj"),
                    )
                };
                experts.push(ExpertMlp {
                    gate_proj: load_linear(source, &g_name, false, ParallelMode::ColumnParallel, tp_rank, tp_size, backend)?,
                    up_proj: load_linear(source, &u_name, false, ParallelMode::ColumnParallel, tp_rank, tp_size, backend)?,
                    down_proj: load_down_sharded(&d_name, moe_inter)?,
                });
            }
        }

        let shared_expert = if ep_rank == 0
            && shared_inter.is_some_and(|s| s > 0)
            && source.contains(&format!("{moe_p}.shared_expert.gate_proj.weight"))
        {
            let sp = format!("{moe_p}.shared_expert");
            let gate_lin = if source.contains(&format!("{moe_p}.shared_expert_gate.weight")) {
                Some(load_linear(
                    source,
                    &format!("{moe_p}.shared_expert_gate"),
                    false,
                    ParallelMode::Replicated,
                    tp_rank,
                    tp_size,
                    backend,
                )?)
            } else {
                None
            };
            Some((
                ExpertMlp {
                    gate_proj: load_linear(source, &format!("{sp}.gate_proj"), false, ParallelMode::ColumnParallel, tp_rank, tp_size, backend)?,
                    up_proj: load_linear(source, &format!("{sp}.up_proj"), false, ParallelMode::ColumnParallel, tp_rank, tp_size, backend)?,
                    down_proj: load_down_sharded(&format!("{sp}.down_proj"), shared_inter.unwrap_or(moe_inter))?,
                },
                gate_lin,
            ))
        } else {
            None
        };

        let e_score_correction_bias_dev =
            upload_bias_dev(e_score_correction_bias.as_deref(), backend)?;
        let stacked = build_stacked_experts(&experts, backend)?;
        let (stacked_gate_up, stacked_down) = match stacked {
            Some((gu, dn)) => (Some(gu), Some(dn)),
            None => (None, None),
        };
        Ok(Self {
            router,
            e_score_correction_bias,
            e_score_correction_bias_dev,
            experts,
            stacked_gate_up,
            stacked_down,
            shared_expert,
            top_k: top_k.max(1).min(num_experts.max(1)),
            router_kind,
            norm_topk_prob,
            routed_scaling_factor,
            swiglu_limit,
            hidden_act,
            tp_sharded: tp_size > 1,
            ep_rank,
            ep_size,
            num_global_experts: num_experts,
        })
    }

    pub fn is_fully_device_resident(&self) -> bool {
        self.stacked_gate_up.is_some() && self.stacked_down.is_some()
    }

    fn run_expert_mlp(
        &self,
        exp: &ExpertMlp,
        b: &dyn ComputeBackend,
        comm: &dyn Communicator,
        x: &Tensor,
    ) -> Result<Tensor> {
        let t = x.shape.dim(0)?;
        let h = x.shape.dim(1)?;
        let inter = exp.gate_proj.out_features;
        let dt = x.dtype;
        let mut g = b.alloc(Shape::new(&[t, inter])?, dt)?;
        let mut u = b.alloc(Shape::new(&[t, inter])?, dt)?;
        exp.gate_proj.forward(b, comm, x, &mut g)?;
        exp.up_proj.forward(b, comm, x, &mut u)?;

        let mut gu = b.alloc(Shape::new(&[t, 2 * inter])?, dt)?;
        b.concat_last_dim(&g, &u, &mut gu)?;
        let mut act = b.alloc(Shape::new(&[t, inter])?, dt)?;
        if let Some(limit) = self.swiglu_limit {
            b.silu_mul_clamped(&gu, limit, &mut act)?;
        } else {
            match self.hidden_act {
                HiddenAct::Silu => b.silu_mul(&gu, &mut act)?,
                HiddenAct::GeluTanh => b.gelu_mul(&gu, &mut act)?,
            }
        }

        let mut out = b.alloc(Shape::new(&[t, h])?, dt)?;
        exp.down_proj.forward(b, comm, &act, &mut out)?;
        Ok(out)
    }

    pub fn forward(
        &self,
        b: &dyn ComputeBackend,
        comm: &dyn Communicator,
        x: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        let s = SingleDeviceComm;
        self.forward_with_ep(b, comm, &s, x, out)
    }

    pub fn forward_with_ep(
        &self,
        b: &dyn ComputeBackend,
        comm: &dyn Communicator,
        ep_comm: &dyn Communicator,
        x: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        let t = x.shape.dim(0)?;
        let h = x.shape.dim(1)?;
        let dt = x.dtype;
        let ne = self.num_global_experts;
        if t == 0 || ne == 0 {
            return Ok(());
        }
        let (ep_start, ep_end) = ep_expert_range(ne, self.ep_rank, self.ep_size);

        let mut logits = b.alloc(Shape::new(&[t, ne])?, dt)?;
        self.router.forward(b, comm, x, &mut logits)?;
        let mut expert_ids = b.alloc(Shape::new(&[t, self.top_k])?, DType::U32)?;
        let mut weights = b.alloc(Shape::new(&[t, self.top_k])?, DType::F32)?;
        b.moe_topk_route(
            &logits,
            self.e_score_correction_bias_dev.as_ref(),
            self.top_k,
            matches!(self.router_kind, RouterKind::Sigmoid),
            self.norm_topk_prob,
            self.routed_scaling_factor,
            &mut expert_ids,
            &mut weights,
        )?;

        if let (Some(s_gu), Some(s_dn)) = (&self.stacked_gate_up, &self.stacked_down) {
            let slots = t * self.top_k;
            let inter = s_dn.shape.dim(2)?;
            let mut gu_buf = b.alloc(Shape::new(&[slots, 2 * inter])?, dt)?;
            b.moe_grouped_gemm(x, s_gu, &expert_ids, ep_start, true, &mut gu_buf)?;
            let mut act_buf = b.alloc(Shape::new(&[slots, inter])?, dt)?;
            if let Some(limit) = self.swiglu_limit {
                b.silu_mul_clamped(&gu_buf, limit, &mut act_buf)?;
            } else {
                match self.hidden_act {
                    HiddenAct::Silu => b.silu_mul(&gu_buf, &mut act_buf)?,
                    HiddenAct::GeluTanh => b.gelu_mul(&gu_buf, &mut act_buf)?,
                }
            }
            let mut dn_buf = b.alloc(Shape::new(&[slots, h])?, dt)?;
            b.moe_grouped_gemm(&act_buf, s_dn, &expert_ids, ep_start, false, &mut dn_buf)?;
            b.moe_weighted_reduce(&dn_buf, &weights, &expert_ids, ep_start, ep_end, out)?;
        } else {
            let eid_bytes = b.copy_to_host(&expert_ids)?;
            let w_bytes = b.copy_to_host(&weights)?;
            let eids: &[u32] = bytemuck::cast_slice(&eid_bytes);
            let wts: &[f32] = bytemuck::cast_slice(&w_bytes);
            let mut expert_assign: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
            for ti in 0..t {
                for ki in 0..self.top_k {
                    let slot = ti * self.top_k + ki;
                    expert_assign[eids[slot] as usize].push((ti, wts[slot]));
                }
            }
            b.zero_fill(out)?;
            for e in ep_start..ep_end {
                let assign = &expert_assign[e];
                if assign.is_empty() {
                    continue;
                }
                let local_e = e - ep_start;
                let idx_u32: Vec<u32> = assign.iter().map(|&(ti, _)| ti as u32).collect();
                let w_f32: Vec<f32> = assign.iter().map(|&(_, w)| w).collect();
                let idx_t = b.from_host_bytes(
                    bytemuck::cast_slice(&idx_u32),
                    Shape::new(&[assign.len()])?,
                    DType::U32,
                )?;
                let w_t = b.from_host_bytes(
                    bytemuck::cast_slice(&w_f32),
                    Shape::new(&[assign.len()])?,
                    DType::F32,
                )?;
                let mut sub_x = b.alloc(Shape::new(&[assign.len(), h])?, dt)?;
                b.select_rows(x, &idx_t, &mut sub_x)?;
                let sub_out = self.run_expert_mlp(&self.experts[local_e], b, comm, &sub_x)?;
                b.scatter_add_weighted(&sub_out, &idx_t, &w_t, out)?;
            }
        }

        if let Some((shared, gate_opt)) = &self.shared_expert {
            let shared_out = self.run_expert_mlp(shared, b, comm, x)?;
            if let Some(glin) = gate_opt {
                let mut gt = b.alloc(Shape::new(&[t, 1])?, dt)?;
                glin.forward(b, comm, x, &mut gt)?;
                b.sigmoid_gate_add(&shared_out, &gt, out)?;
            } else {
                b.add_inplace(out, &shared_out)?;
            }
        }

        if self.tp_sharded && comm.world_size() > 1 {
            comm.all_reduce_sum(b, out)?;
        }
        if self.ep_size > 1 && ep_comm.world_size() > 1 {
            ep_comm.all_reduce_sum(b, out)?;
        }
        Ok(())
    }

    pub fn size_bytes(&self) -> usize {
        let mut s = self.router.size_bytes();
        for e in &self.experts {
            s += e.gate_proj.size_bytes() + e.up_proj.size_bytes() + e.down_proj.size_bytes();
        }
        if let Some((sh, gl)) = &self.shared_expert {
            s += sh.gate_proj.size_bytes() + sh.up_proj.size_bytes() + sh.down_proj.size_bytes();
            s += gl.as_ref().map_or(0, |g| g.size_bytes());
        }
        s
    }
}

#[allow(dead_code)]
fn _unused(_w: WeightKind) {}
