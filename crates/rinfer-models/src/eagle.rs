use crate::config::ModelConfig;
use crate::linear::{Linear, ParallelMode, WeightKind};
use crate::transformer::make_synth_tensor_pub;
use rinfer_core::{
    read_f32_elem, write_f32_elem, ComputeBackend, DType, Result, Shape, SingleDeviceComm, Tensor,
};
use rinfer_formats::SafetensorsArchive;
use std::collections::BinaryHeap;
use std::path::Path;
use std::sync::Arc;

/// Computes the 3 transformer layer indices tapped for EAGLE-3 feature fusion (`[low, mid, high]`).
pub fn eagle3_tap_layers(num_layers: usize) -> [usize; 3] {
    if num_layers == 0 {
        return [0, 0, 0];
    }
    let last = num_layers - 1;
    let l0 = 2.min(last);
    let l1 = (num_layers / 2).min(last);
    let l2 = num_layers.saturating_sub(3).min(last);
    [l0, l1, l2]
}

/// Dynamic speculative draft tree proposed by EAGLE-2 / EAGLE-3 (`N` total nodes, node `0` = root).
#[derive(Debug, Clone)]
pub struct DraftTree {
    /// `token_ids[0]` is the verified root token; `token_ids[1..]` are proposed draft tokens.
    pub token_ids: Vec<u32>,
    /// `parent_indices[0] = -1`; `parent_indices[i]` is parent node index in `0..i`.
    pub parent_indices: Vec<i32>,
    /// Tree depth relative to root (`depth_offsets[0] = 0`).
    pub depth_offsets: Vec<i32>,
    /// Optional per-node draft probability distribution (given its parent) for stochastic verify.
    pub draft_probs: Option<Vec<Vec<f32>>>,
    /// Number of U32 words per row (`ceil(N / 32)`).
    pub mask_words: usize,
    /// Flattened `[N * mask_words]` U32 ancestor-visibility bitmask.
    pub tree_mask: Vec<u32>,
}

/// Lightweight single-layer EAGLE-2 / EAGLE-3 speculative draft model.
pub struct EagleDraftModel {
    pub backend: Arc<dyn ComputeBackend>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub draft_vocab_size: usize,
    pub rms_norm_eps: f32,
    pub fc: Linear,
    pub w_q: Linear,
    pub w_k: Linear,
    pub w_v: Linear,
    pub w_o: Linear,
    pub w_gate: Linear,
    pub w_up: Linear,
    pub w_down: Linear,
    pub norm: Tensor,
    pub lm_head: Linear,
    pub embed_tokens: WeightKind,
    pub d2t: Option<Vec<i32>>,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// True when the EAGLE fusion layer (`fc`) expects 3-layer fused target hidden features (`3 * H` or `4 * H`).
    pub is_eagle3: bool,
}

impl EagleDraftModel {
    fn from_synthetic_with_fc_in(
        config: &ModelConfig,
        backend: Arc<dyn ComputeBackend>,
        seed: u64,
        fc_in_mult: usize,
        is_eagle3: bool,
    ) -> Result<Self> {
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let v = config.vocab_size;
        let dt = config.compute_dtype;
        let b = backend.as_ref();

        let mk = |rows: usize, cols: usize, salt: u64| -> Result<Linear> {
            let t = make_synth_tensor_pub(b, rows, cols, seed ^ salt, dt)?;
            Linear::from_dense(t, None, ParallelMode::Replicated)
        };
        let emb_t = make_synth_tensor_pub(b, v, h, seed ^ 0x101, dt)?;
        let norm = {
            let ones = vec![1.0f32; h];
            let f = b.from_host_bytes(bytemuck::cast_slice(&ones), Shape::new(&[h])?, DType::F32)?;
            if dt == DType::F32 {
                f
            } else {
                let mut o = b.alloc(Shape::new(&[h])?, dt)?;
                b.cast_dtype(&f, &mut o)?;
                o
            }
        };

        let num_heads = config.num_attention_heads.max(1);
        let num_kv_heads = config.num_key_value_heads.max(1);
        let head_dim = (h / num_heads).max(1);
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        Ok(Self {
            backend: Arc::clone(&backend),
            hidden_size: h,
            intermediate_size: inter,
            vocab_size: v,
            draft_vocab_size: v,
            rms_norm_eps: config.rms_norm_eps,
            fc: mk(h, fc_in_mult * h, 0x201)?,
            w_q: mk(q_dim, h, 0x202)?,
            w_k: mk(kv_dim, h, 0x203)?,
            w_v: mk(kv_dim, h, 0x204)?,
            w_o: mk(h, q_dim, 0x205)?,
            w_gate: mk(inter, h, 0x206)?,
            w_up: mk(inter, h, 0x207)?,
            w_down: mk(h, inter, 0x208)?,
            norm,
            lm_head: mk(v, h, 0x209)?,
            embed_tokens: WeightKind::Dense(emb_t),
            d2t: None,
            num_heads,
            num_kv_heads,
            head_dim,
            is_eagle3,
        })
    }

    /// Deterministic synthetic EAGLE-2 draft model matching `config` for testing & benchmarks.
    pub fn from_synthetic(
        config: &ModelConfig,
        backend: Arc<dyn ComputeBackend>,
        seed: u64,
    ) -> Result<Self> {
        Self::from_synthetic_with_fc_in(config, backend, seed, 2, false)
    }

    /// Deterministic synthetic EAGLE-3 draft model (`fc: 3*H -> H`) matching `config` for testing.
    pub fn from_synthetic_eagle3(
        config: &ModelConfig,
        backend: Arc<dyn ComputeBackend>,
        seed: u64,
    ) -> Result<Self> {
        Self::from_synthetic_with_fc_in(config, backend, seed, 3, true)
    }

    /// Loads an EAGLE-2 / EAGLE-3 safetensors checkpoint directory, falling back to synthetic
    /// tensors for optional components when inspecting partial test bundles.
    pub fn load_from_dir(
        dir: &Path,
        target_config: &ModelConfig,
        backend: Arc<dyn ComputeBackend>,
    ) -> Result<Self> {
        let archive = SafetensorsArchive::open_dir_or_file(dir)?;
        let dt = target_config.compute_dtype;
        let b = backend.as_ref();
        let find_tensor = |names: &[&str], cast_to_dt: bool| -> Result<Option<Tensor>> {
            for &name in names {
                if archive.contains(name) {
                    let t = archive.load_tensor(name, b)?;
                    if cast_to_dt && t.dtype != dt {
                        let mut out = b.alloc(t.shape, dt)?;
                        b.cast_dtype(&t, &mut out)?;
                        return Ok(Some(out));
                    }
                    return Ok(Some(t));
                }
            }
            Ok(None)
        };

        let mut model = Self::from_synthetic(target_config, Arc::clone(&backend), 0xE461)?;
        if let Some(t) = find_tensor(&["fc.weight", "model.fc.weight"], true)? {
            model.fc = Linear::from_dense(t, None, ParallelMode::Replicated)?;
        }
        model.is_eagle3 = model.fc.in_features >= 3 * model.hidden_size;
        if let Some(t) = find_tensor(&[
            "midlayer.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_proj.weight",
        ], true)? {
            model.w_q = Linear::from_dense(t, None, ParallelMode::Replicated)?;
        }
        if let Some(t) = find_tensor(&[
            "midlayer.self_attn.k_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
        ], true)? {
            model.w_k = Linear::from_dense(t, None, ParallelMode::Replicated)?;
        }
        if let Some(t) = find_tensor(&[
            "midlayer.self_attn.v_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
        ], true)? {
            model.w_v = Linear::from_dense(t, None, ParallelMode::Replicated)?;
        }
        if let Some(t) = find_tensor(&[
            "midlayer.self_attn.o_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
        ], true)? {
            model.w_o = Linear::from_dense(t, None, ParallelMode::Replicated)?;
        }
        if let Some(t) = find_tensor(&[
            "midlayer.mlp.gate_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
        ], true)? {
            model.w_gate = Linear::from_dense(t, None, ParallelMode::Replicated)?;
        }
        if let Some(t) = find_tensor(&[
            "midlayer.mlp.up_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
        ], true)? {
            model.w_up = Linear::from_dense(t, None, ParallelMode::Replicated)?;
        }
        if let Some(t) = find_tensor(&[
            "midlayer.mlp.down_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
        ], true)? {
            model.w_down = Linear::from_dense(t, None, ParallelMode::Replicated)?;
        }
        if let Some(t) = find_tensor(&["norm.weight", "model.norm.weight"], true)? {
            model.norm = t;
        }
        if let Some(t) = find_tensor(&["lm_head.weight"], true)? {
            model.draft_vocab_size = t.shape.dim(0)?;
            model.lm_head = Linear::from_dense(t, None, ParallelMode::Replicated)?;
        }
        if let Some(t) = find_tensor(&["embed_tokens.weight", "model.embed_tokens.weight"], true)? {
            model.embed_tokens = WeightKind::Dense(t);
        }
        if archive.contains("d2t") {
            let t = archive.load_tensor("d2t", b)?;
            let raw = b.copy_to_host(&t)?;
            if t.dtype == DType::I32 {
                model.d2t = Some(bytemuck::cast_slice(&raw).to_vec());
            } else {
                let mut v = Vec::with_capacity(t.numel());
                for i in 0..t.numel() {
                    v.push(read_f32_elem(&raw, i, t.dtype) as i32);
                }
                model.d2t = Some(v);
            }
        }
        Ok(model)
    }

    fn forward_single_step(
        &self,
        tok_id: u32,
        prev_hidden_f32: &[f32],
        ancestor_kvs: &[(Vec<f32>, Vec<f32>)],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let b = self.backend.as_ref();
        let h = self.hidden_size;
        let dt = self.lm_head.out_features.max(1);
        let _ = dt;
        let comp_dt = self.norm.dtype;
        let comm = SingleDeviceComm;

        b.begin_step()?;
        let id_t = b.from_host_bytes(bytemuck::cast_slice(&[tok_id]), Shape::new(&[1])?, DType::U32)?;
        let mut emb_t = b.alloc(Shape::new(&[1, h])?, comp_dt)?;
        match &self.embed_tokens {
            WeightKind::Dense(tbl) => b.embedding_gather(tbl, &id_t, &mut emb_t)?,
            WeightKind::Quantized(qt) => b.quant_embedding_gather(qt, &id_t, &mut emb_t)?,
        }
        b.end_step_and_sync()?;
        let emb_bytes = b.copy_to_host(&emb_t)?;

        let fc_in_dim = self.fc.in_features;
        let mut fused_f32 = vec![0.0f32; fc_in_dim];
        let mut add_emb_to_hid = false;
        if fc_in_dim >= 4 * h {
            // EAGLE-3 [emb(h), tap0(h), tap1(h), tap2(h)] -> H
            for i in 0..h {
                fused_f32[i] = read_f32_elem(&emb_bytes, i, comp_dt);
            }
            if prev_hidden_f32.len() >= 3 * h {
                fused_f32[h..h + 3 * h].copy_from_slice(&prev_hidden_f32[..3 * h]);
            } else {
                for rep in 0..3 {
                    for i in 0..h.min(prev_hidden_f32.len()) {
                        fused_f32[h + rep * h + i] = prev_hidden_f32[i];
                    }
                }
            }
        } else if fc_in_dim >= 3 * h {
            // EAGLE-3 3-layer feature fusion [tap0, tap1, tap2] -> H (+ residual token embedding)
            if prev_hidden_f32.len() >= 3 * h {
                fused_f32[..3 * h].copy_from_slice(&prev_hidden_f32[..3 * h]);
            } else {
                for rep in 0..3 {
                    for i in 0..h.min(prev_hidden_f32.len()) {
                        fused_f32[rep * h + i] = prev_hidden_f32[i];
                    }
                }
            }
            add_emb_to_hid = true;
        } else {
            for i in 0..h.min(fc_in_dim) {
                fused_f32[i] = read_f32_elem(&emb_bytes, i, comp_dt);
            }
            for i in 0..h.min(fc_in_dim.saturating_sub(h)) {
                fused_f32[h + i] = prev_hidden_f32.get(i).copied().unwrap_or(0.0);
            }
        }

        let in_f32_t = b.from_host_bytes(
            bytemuck::cast_slice(&fused_f32),
            Shape::new(&[1, fc_in_dim])?,
            DType::F32,
        )?;
        let in_dt_t = if comp_dt == DType::F32 {
            in_f32_t
        } else {
            let mut tmp = b.alloc(Shape::new(&[1, fc_in_dim])?, comp_dt)?;
            b.cast_dtype(&in_f32_t, &mut tmp)?;
            tmp
        };

        b.begin_step()?;
        let mut hid = b.alloc(Shape::new(&[1, h])?, comp_dt)?;
        self.fc.forward(b, &comm, &in_dt_t, &mut hid)?;
        if add_emb_to_hid {
            b.add_inplace(&mut hid, &emb_t)?;
        }

        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let mut q_t = b.alloc(Shape::new(&[1, q_dim])?, comp_dt)?;
        let mut k_t = b.alloc(Shape::new(&[1, kv_dim])?, comp_dt)?;
        let mut v_t = b.alloc(Shape::new(&[1, kv_dim])?, comp_dt)?;
        self.w_q.forward(b, &comm, &hid, &mut q_t)?;
        self.w_k.forward(b, &comm, &hid, &mut k_t)?;
        self.w_v.forward(b, &comm, &hid, &mut v_t)?;
        b.end_step_and_sync()?;

        let qb = b.copy_to_host(&q_t)?;
        let kb = b.copy_to_host(&k_t)?;
        let vb = b.copy_to_host(&v_t)?;
        let k_cur: Vec<f32> = (0..kv_dim).map(|i| read_f32_elem(&kb, i, comp_dt)).collect();
        let v_cur: Vec<f32> = (0..kv_dim).map(|i| read_f32_elem(&vb, i, comp_dt)).collect();
        let q_cur: Vec<f32> = (0..q_dim).map(|i| read_f32_elem(&qb, i, comp_dt)).collect();

        // Single-path ancestor causal attention over ancestor_kvs + (k_cur, v_cur)
        let gqa = (self.num_heads / self.num_kv_heads).max(1);
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let mut attn_out_f32 = vec![0.0f32; q_dim];
        for qh in 0..self.num_heads {
            let kvh = qh / gqa;
            let qv = &q_cur[qh * self.head_dim..(qh + 1) * self.head_dim];
            let n_steps = ancestor_kvs.len() + 1;
            let mut logits = Vec::with_capacity(n_steps);
            let mut max_l = f32::NEG_INFINITY;
            for step in 0..n_steps {
                let kvec = if step < ancestor_kvs.len() {
                    &ancestor_kvs[step].0
                } else {
                    &k_cur
                };
                let ks = &kvec[kvh * self.head_dim..(kvh + 1) * self.head_dim];
                let mut dot = 0.0f32;
                for d in 0..self.head_dim {
                    dot += qv[d] * ks[d];
                }
                let l = dot * scale;
                max_l = max_l.max(l);
                logits.push(l);
            }
            let mut sum = 0.0f32;
            for l in &mut logits {
                *l = (*l - max_l).exp();
                sum += *l;
            }
            let inv = 1.0 / sum.max(1e-12);
            for (step, &p_raw) in logits.iter().enumerate() {
                let p = p_raw * inv;
                let vvec = if step < ancestor_kvs.len() {
                    &ancestor_kvs[step].1
                } else {
                    &v_cur
                };
                let vs = &vvec[kvh * self.head_dim..(kvh + 1) * self.head_dim];
                for d in 0..self.head_dim {
                    attn_out_f32[qh * self.head_dim + d] += p * vs[d];
                }
            }
        }

        let mut attn_bytes = vec![0u8; q_dim * comp_dt.size_bytes()];
        for (i, &val) in attn_out_f32.iter().enumerate() {
            write_f32_elem(&mut attn_bytes, i, comp_dt, val);
        }
        let attn_t = b.from_host_bytes(&attn_bytes, Shape::new(&[1, q_dim])?, comp_dt)?;

        b.begin_step()?;
        let mut o_proj = b.alloc(Shape::new(&[1, h])?, comp_dt)?;
        self.w_o.forward(b, &comm, &attn_t, &mut o_proj)?;
        b.add_inplace(&mut hid, &o_proj)?;

        let mut g_t = b.alloc(Shape::new(&[1, self.intermediate_size])?, comp_dt)?;
        let mut u_t = b.alloc(Shape::new(&[1, self.intermediate_size])?, comp_dt)?;
        let mut gu_t = b.alloc(Shape::new(&[1, 2 * self.intermediate_size])?, comp_dt)?;
        let mut act_t = b.alloc(Shape::new(&[1, self.intermediate_size])?, comp_dt)?;
        let mut down_t = b.alloc(Shape::new(&[1, h])?, comp_dt)?;
        self.w_gate.forward(b, &comm, &hid, &mut g_t)?;
        self.w_up.forward(b, &comm, &hid, &mut u_t)?;
        b.concat_last_dim(&g_t, &u_t, &mut gu_t)?;
        b.silu_mul(&gu_t, &mut act_t)?;
        self.w_down.forward(b, &comm, &act_t, &mut down_t)?;
        b.add_inplace(&mut hid, &down_t)?;

        let mut normed = b.alloc(Shape::new(&[1, h])?, comp_dt)?;
        b.rmsnorm(&hid, &self.norm, self.rms_norm_eps, 0.0, &mut normed)?;

        let mut logits_t = b.alloc(Shape::new(&[1, self.draft_vocab_size])?, comp_dt)?;
        self.lm_head.forward(b, &comm, &normed, &mut logits_t)?;
        b.end_step_and_sync()?;

        let hb = b.copy_to_host(&hid)?;
        let lb = b.copy_to_host(&logits_t)?;
        let next_hidden: Vec<f32> = (0..h).map(|i| read_f32_elem(&hb, i, comp_dt)).collect();

        let mut target_logits = vec![f32::NEG_INFINITY; self.vocab_size];
        if let Some(ref map) = self.d2t {
            for (d_id, &off) in map.iter().enumerate() {
                if d_id < self.draft_vocab_size {
                    let t_id = (d_id as i32 + off) as usize;
                    if t_id < self.vocab_size {
                        target_logits[t_id] = read_f32_elem(&lb, d_id, comp_dt);
                    }
                }
            }
        } else {
            let n_copy = self.vocab_size.min(self.draft_vocab_size);
            for i in 0..n_copy {
                target_logits[i] = read_f32_elem(&lb, i, comp_dt);
            }
        }
        Ok((next_hidden, target_logits, k_cur, v_cur))
    }

    /// Expands a confidence-scored EAGLE-2/3 speculative draft tree rooted at `(root_token, root_hidden_f32)`.
    pub fn propose_tree(
        &self,
        root_token: u32,
        root_hidden_f32: &[f32],
        depth: usize,
        top_k: usize,
        max_nodes: usize,
        temperature: f32,
    ) -> Result<DraftTree> {
        let depth = depth.max(1);
        let top_k = top_k.max(1);
        let max_nodes = max_nodes.clamp(2, 128);

        struct NodeMeta {
            token_id: u32,
            parent: i32,
            depth_off: i32,
            cum_logprob: f32,
            hidden: Vec<f32>,
            kv_chain: Vec<(Vec<f32>, Vec<f32>)>,
            parent_probs: Vec<f32>,
        }

        let inv_t = if temperature > 0.0 {
            1.0f32 / temperature.max(1e-5)
        } else {
            1.0f32
        };

        let mut nodes: Vec<NodeMeta> = vec![NodeMeta {
            token_id: root_token,
            parent: -1,
            depth_off: 0,
            cum_logprob: 0.0,
            hidden: root_hidden_f32.to_vec(),
            kv_chain: Vec::new(),
            parent_probs: Vec::new(),
        }];

        #[derive(Clone, Copy)]
        struct FrontierNode {
            score: f32,
            node_idx: usize,
        }
        impl PartialEq for FrontierNode {
            fn eq(&self, other: &Self) -> bool {
                self.score == other.score && self.node_idx == other.node_idx
            }
        }
        impl Eq for FrontierNode {}
        impl PartialOrd for FrontierNode {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for FrontierNode {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.score
                    .partial_cmp(&other.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            }
        }

        let mut pq = BinaryHeap::new();
        pq.push(FrontierNode {
            score: 0.0,
            node_idx: 0,
        });

        while nodes.len() < max_nodes {
            let Some(FrontierNode { node_idx: p_idx, .. }) = pq.pop() else {
                break;
            };
            let p_depth = nodes[p_idx].depth_off as usize;
            if p_depth >= depth {
                continue;
            }
            let (ptok, phid, pkvs, pscore) = (
                nodes[p_idx].token_id,
                nodes[p_idx].hidden.clone(),
                nodes[p_idx].kv_chain.clone(),
                nodes[p_idx].cum_logprob,
            );
            let (next_h, raw_logits, k_cur, v_cur) =
                self.forward_single_step(ptok, &phid, &pkvs)?;
            let max_l = raw_logits
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f32::NEG_INFINITY, f32::max);
            let mut probs = vec![0.0f32; self.vocab_size];
            let mut sum = 0.0f32;
            for (i, &l) in raw_logits.iter().enumerate() {
                if l.is_finite() {
                    let e = ((l - max_l) * inv_t).exp();
                    probs[i] = e;
                    sum += e;
                }
            }
            if sum > 0.0 {
                for p in &mut probs {
                    *p /= sum;
                }
            } else if !probs.is_empty() {
                probs[0] = 1.0;
            }

            let mut ranked: Vec<(u32, f32)> = probs
                .iter()
                .enumerate()
                .map(|(i, &p)| (i as u32, p))
                .collect();
            let take_k = top_k.min(ranked.len());
            if take_k < ranked.len() {
                ranked.select_nth_unstable_by(take_k, |a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });
                ranked.truncate(take_k);
            }
            ranked.sort_unstable_by(|a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });

            let mut child_kvs = pkvs;
            child_kvs.push((k_cur, v_cur));
            let next_depth = (p_depth + 1) as i32;
            for (tok, p) in ranked {
                if nodes.len() >= max_nodes {
                    break;
                }
                let child_score = pscore + p.max(1e-12).ln();
                let id = nodes.len();
                nodes.push(NodeMeta {
                    token_id: tok,
                    parent: p_idx as i32,
                    depth_off: next_depth,
                    cum_logprob: child_score,
                    hidden: next_h.clone(),
                    kv_chain: child_kvs.clone(),
                    parent_probs: probs.clone(),
                });
                if (next_depth as usize) < depth {
                    pq.push(FrontierNode {
                        score: child_score,
                        node_idx: id,
                    });
                }
            }
        }

        let n = nodes.len();
        let mask_words = n.div_ceil(32);
        let mut tree_mask = vec![0u32; n * mask_words];
        for i in 0..n {
            let mut cur = i as i32;
            while cur >= 0 {
                let j = cur as usize;
                tree_mask[i * mask_words + (j >> 5)] |= 1u32 << (j & 31);
                cur = nodes[j].parent;
            }
        }

        let draft_probs = if temperature > 0.0 {
            Some(nodes.iter().map(|m| m.parent_probs.clone()).collect())
        } else {
            None
        };

        Ok(DraftTree {
            token_ids: nodes.iter().map(|m| m.token_id).collect(),
            parent_indices: nodes.iter().map(|m| m.parent).collect(),
            depth_offsets: nodes.iter().map(|m| m.depth_off).collect(),
            draft_probs,
            mask_words,
            tree_mask,
        })
    }
}
