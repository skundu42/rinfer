use crate::config::{HiddenAct, RouterKind};
use crate::linear::{load_linear, Linear, ParallelMode, WeightKind};
use rinfer_core::{
    read_f32_elem, write_f32_elem, Communicator, ComputeBackend, DType, Result, Shape, Tensor,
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
    pub experts: Vec<ExpertMlp>,
    pub shared_expert: Option<(ExpertMlp, Option<Linear>)>,
    pub top_k: usize,
    pub router_kind: RouterKind,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub swiglu_limit: Option<f32>,
    pub hidden_act: HiddenAct,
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
            if dt == DType::F32 {
                Ok(f)
            } else {
                let mut o = backend.alloc(Shape::new(&[rows, cols])?, dt)?;
                backend.cast_dtype(&f, &mut o)?;
                Ok(o)
            }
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

        let mut experts = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let base = 100 + (e as u64) * 17;
            experts.push(ExpertMlp {
                gate_proj: Linear::from_dense(make_w(moe_inter, hidden_size, base)?, None, ParallelMode::Replicated)?,
                up_proj: Linear::from_dense(make_w(moe_inter, hidden_size, base + 1)?, None, ParallelMode::Replicated)?,
                down_proj: Linear::from_dense(make_w(hidden_size, moe_inter, base + 2)?, None, ParallelMode::Replicated)?,
            });
        }

        let shared_expert = match shared_inter {
            Some(si) if si > 0 => Some((
                ExpertMlp {
                    gate_proj: Linear::from_dense(make_w(si, hidden_size, 9001)?, None, ParallelMode::Replicated)?,
                    up_proj: Linear::from_dense(make_w(si, hidden_size, 9002)?, None, ParallelMode::Replicated)?,
                    down_proj: Linear::from_dense(make_w(hidden_size, si, 9003)?, None, ParallelMode::Replicated)?,
                },
                Some(Linear::from_dense(make_w(1, hidden_size, 9004)?, None, ParallelMode::Replicated)?),
            )),
            _ => None,
        };

        Ok(Self {
            router,
            e_score_correction_bias,
            experts,
            shared_expert,
            top_k: top_k.max(1).min(num_experts.max(1)),
            router_kind,
            norm_topk_prob,
            routed_scaling_factor,
            swiglu_limit,
            hidden_act,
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
        let packed_gu_key = format!("{moe_p}.experts.gate_up_proj");
        let packed_dn_key = format!("{moe_p}.experts.down_proj");
        let mut experts = Vec::with_capacity(num_experts);
        if source.contains(&packed_gu_key) && source.contains(&packed_dn_key) {
            let gu_full = source.load_tensor(&packed_gu_key, backend)?;
            let dn_full = source.load_tensor(&packed_dn_key, backend)?;
            let dt = gu_full.dtype;
            let gu_bytes = backend.copy_to_host(&gu_full)?;
            let dn_bytes = backend.copy_to_host(&dn_full)?;
            let es = dt.size_bytes();
            let half_gu = moe_inter * hidden_size * es;
            let expert_dn_bytes = hidden_size * moe_inter * es;
            for e in 0..num_experts {
                let g_off = e * 2 * half_gu;
                let u_off = g_off + half_gu;
                let d_off = e * expert_dn_bytes;
                let g_w = backend.from_host_bytes(
                    &gu_bytes[g_off..g_off + half_gu],
                    Shape::new(&[moe_inter, hidden_size])?,
                    dt,
                )?;
                let u_w = backend.from_host_bytes(
                    &gu_bytes[u_off..u_off + half_gu],
                    Shape::new(&[moe_inter, hidden_size])?,
                    dt,
                )?;
                let d_w = backend.from_host_bytes(
                    &dn_bytes[d_off..d_off + expert_dn_bytes],
                    Shape::new(&[hidden_size, moe_inter])?,
                    dt,
                )?;
                experts.push(ExpertMlp {
                    gate_proj: Linear::from_dense(g_w, None, ParallelMode::Replicated)?,
                    up_proj: Linear::from_dense(u_w, None, ParallelMode::Replicated)?,
                    down_proj: Linear::from_dense(d_w, None, ParallelMode::Replicated)?,
                });
            }
        } else {
            for e in 0..num_experts {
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
                    down_proj: load_linear(source, &d_name, false, ParallelMode::RowParallel, tp_rank, tp_size, backend)?,
                });
            }
        }

        let shared_expert = if shared_inter.is_some_and(|s| s > 0)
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
                    down_proj: load_linear(source, &format!("{sp}.down_proj"), false, ParallelMode::RowParallel, tp_rank, tp_size, backend)?,
                },
                gate_lin,
            ))
        } else {
            None
        };

        Ok(Self {
            router,
            e_score_correction_bias,
            experts,
            shared_expert,
            top_k: top_k.max(1).min(num_experts.max(1)),
            router_kind,
            norm_topk_prob,
            routed_scaling_factor,
            swiglu_limit,
            hidden_act,
        })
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

        let act = if let Some(limit) = self.swiglu_limit {
            let gb = b.copy_to_host(&g)?;
            let ub = b.copy_to_host(&u)?;
            let mut out_f32 = vec![0.0f32; t * inter];
            for i in 0..t * inter {
                let gv = read_f32_elem(&gb, i, dt).min(limit);
                let uv = read_f32_elem(&ub, i, dt).clamp(-limit, limit);
                let silu_g = gv / (1.0 + (-gv).exp());
                out_f32[i] = silu_g * (uv + 1.0);
            }
            let f = b.from_host_bytes(bytemuck::cast_slice(&out_f32), Shape::new(&[t, inter])?, DType::F32)?;
            if dt == DType::F32 {
                f
            } else {
                let mut o = b.alloc(Shape::new(&[t, inter])?, dt)?;
                b.cast_dtype(&f, &mut o)?;
                o
            }
        } else {
            let mut gu = b.alloc(Shape::new(&[t, 2 * inter])?, dt)?;
            b.concat_last_dim(&g, &u, &mut gu)?;
            let mut o = b.alloc(Shape::new(&[t, inter])?, dt)?;
            match self.hidden_act {
                HiddenAct::Silu => b.silu_mul(&gu, &mut o)?,
                HiddenAct::GeluTanh => b.gelu_mul(&gu, &mut o)?,
            }
            o
        };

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
        let t = x.shape.dim(0)?;
        let h = x.shape.dim(1)?;
        let dt = x.dtype;
        let ne = self.experts.len();
        if t == 0 || ne == 0 {
            return Ok(());
        }

        let mut logits = b.alloc(Shape::new(&[t, ne])?, dt)?;
        self.router.forward(b, comm, x, &mut logits)?;
        let l_bytes = b.copy_to_host(&logits)?;

        // Route each token to top-k experts
        let mut expert_assign: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        for ti in 0..t {
            let mut scores = Vec::with_capacity(ne);
            match self.router_kind {
                RouterKind::Softmax => {
                    let mut max_v = f32::NEG_INFINITY;
                    for e in 0..ne {
                        let v = read_f32_elem(&l_bytes, ti * ne + e, dt);
                        if v > max_v { max_v = v; }
                        scores.push(v);
                    }
                    let mut sum_e = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_v).exp();
                        sum_e += *s;
                    }
                    for s in &mut scores { *s /= sum_e.max(1e-12); }
                }
                RouterKind::Sigmoid => {
                    for e in 0..ne {
                        let v = read_f32_elem(&l_bytes, ti * ne + e, dt);
                        scores.push(1.0 / (1.0 + (-v).exp()));
                    }
                }
            }

            let mut ranked: Vec<(usize, f32, f32)> = (0..ne)
                .map(|e| {
                    let sel = scores[e] + self.e_score_correction_bias.as_ref().map_or(0.0, |c| c[e]);
                    (e, sel, scores[e])
                })
                .collect();
            ranked.sort_by(|a, c| c.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            ranked.truncate(self.top_k);

            let w_sum: f32 = ranked.iter().map(|r| r.2).sum::<f32>().max(1e-12);
            for (e, _, raw_w) in ranked {
                let w = if self.norm_topk_prob { raw_w / w_sum } else { raw_w } * self.routed_scaling_factor;
                expert_assign[e].push((ti, w));
            }
        }

        let mut acc = vec![0.0f32; t * h];
        for (e, assign) in expert_assign.iter().enumerate() {
            if assign.is_empty() {
                continue;
            }
            let idx_u32: Vec<u32> = assign.iter().map(|&(ti, _)| ti as u32).collect();
            let idx_t = b.from_host_bytes(bytemuck::cast_slice(&idx_u32), Shape::new(&[assign.len()])?, DType::U32)?;
            let mut sub_x = b.alloc(Shape::new(&[assign.len(), h])?, dt)?;
            b.select_rows(x, &idx_t, &mut sub_x)?;
            let sub_out = self.run_expert_mlp(&self.experts[e], b, comm, &sub_x)?;
            let sub_b = b.copy_to_host(&sub_out)?;
            for (row_i, &(ti, w)) in assign.iter().enumerate() {
                for hi in 0..h {
                    acc[ti * h + hi] += w * read_f32_elem(&sub_b, row_i * h + hi, dt);
                }
            }
        }

        if let Some((shared, gate_opt)) = &self.shared_expert {
            let shared_out = self.run_expert_mlp(shared, b, comm, x)?;
            let sh_b = b.copy_to_host(&shared_out)?;
            let g_weights = if let Some(glin) = gate_opt {
                let mut gt = b.alloc(Shape::new(&[t, 1])?, dt)?;
                glin.forward(b, comm, x, &mut gt)?;
                let gb = b.copy_to_host(&gt)?;
                Some((0..t).map(|ti| 1.0 / (1.0 + (-read_f32_elem(&gb, ti, dt)).exp())).collect::<Vec<f32>>())
            } else {
                None
            };
            for ti in 0..t {
                let gw = g_weights.as_ref().map_or(1.0, |v| v[ti]);
                for hi in 0..h {
                    acc[ti * h + hi] += gw * read_f32_elem(&sh_b, ti * h + hi, dt);
                }
            }
        }

        let mut out_bytes = vec![0u8; t * h * dt.size_bytes()];
        for (i, &v) in acc.iter().enumerate() {
            write_f32_elem(&mut out_bytes, i, dt, v);
        }
        let res = b.from_host_bytes(&out_bytes, Shape::new(&[t, h])?, dt)?;
        b.copy_tensor(&res, out)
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
