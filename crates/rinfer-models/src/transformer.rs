use crate::config::{HiddenAct, ModelConfig};
use crate::linear::{load_linear, try_fuse_linears, Linear, ParallelMode};
use crate::traits::{ForwardBatch, TextModel};
use rinfer_core::{
    Communicator, ComputeBackend, DType, Result, RinferError, RopeConfig, Shape, Tensor,
};
use rinfer_formats::WeightSource;
use rinfer_kv::KvBlockPool;
use std::sync::{Arc, Mutex};

struct StepScratchpad {
    cap_t: usize,
    h: usize,
    q_dim: usize,
    kv_dim: usize,
    inter_local: usize,
    dt: DType,
    norm_buf: Tensor,
    qkv_buf: Tensor,
    q_buf: Tensor,
    k_buf: Tensor,
    v_buf: Tensor,
    attn_out: Tensor,
    proj_out: Tensor,
    gate_up_buf: Tensor,
    gate_tmp: Tensor,
    up_tmp: Tensor,
    mlp_act: Tensor,
}

impl StepScratchpad {
    fn new(
        b: &dyn ComputeBackend,
        cap_t: usize,
        h: usize,
        q_dim: usize,
        kv_dim: usize,
        inter_local: usize,
        dt: DType,
    ) -> Result<Self> {
        Ok(Self {
            cap_t,
            h,
            q_dim,
            kv_dim,
            inter_local,
            dt,
            norm_buf: b.alloc(Shape::new(&[cap_t, h])?, dt)?,
            qkv_buf: b.alloc(Shape::new(&[cap_t, q_dim + 2 * kv_dim])?, dt)?,
            q_buf: b.alloc(Shape::new(&[cap_t, q_dim])?, dt)?,
            k_buf: b.alloc(Shape::new(&[cap_t, kv_dim])?, dt)?,
            v_buf: b.alloc(Shape::new(&[cap_t, kv_dim])?, dt)?,
            attn_out: b.alloc(Shape::new(&[cap_t, q_dim])?, dt)?,
            proj_out: b.alloc(Shape::new(&[cap_t, h])?, dt)?,
            gate_up_buf: b.alloc(Shape::new(&[cap_t, 2 * inter_local])?, dt)?,
            gate_tmp: b.alloc(Shape::new(&[cap_t, inter_local])?, dt)?,
            up_tmp: b.alloc(Shape::new(&[cap_t, inter_local])?, dt)?,
            mlp_act: b.alloc(Shape::new(&[cap_t, inter_local])?, dt)?,
        })
    }

    fn matches(&self, t: usize, h: usize, q_dim: usize, kv_dim: usize, inter_local: usize, dt: DType) -> bool {
        self.cap_t >= t
            && self.h == h
            && self.q_dim == q_dim
            && self.kv_dim == kv_dim
            && self.inter_local == inter_local
            && self.dt == dt
    }
}

enum QkvProj {
    Fused(Linear),
    Unfused { q: Linear, k: Linear, v: Linear },
}

enum MlpProj {
    Fused(Linear),
    Unfused { gate: Linear, up: Linear },
}

struct TransformerLayer {
    input_layernorm: Tensor,
    qkv: QkvProj,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    o_proj: Linear,
    post_attention_layernorm: Tensor,
    gate_up: MlpProj,
    down_proj: Linear,
}

/// Unified Transformer Decoder supporting Llama, Mistral, Qwen2/2.5, Qwen3, Gemma 2/3,
/// with optional Tensor Parallelism (`TP`) and Pipeline Parallelism (`PP`).
pub struct DecoderTransformer {
    pub config: ModelConfig,
    pub backend: Arc<dyn ComputeBackend>,
    pub tp_comm: Arc<dyn Communicator>,
    pub pp_comm: Arc<dyn Communicator>,
    pub start_layer: usize,
    pub end_layer: usize,
    pub local_q_heads: usize,
    pub local_kv_heads: usize,
    embed_tokens: Option<Tensor>,
    layers: Vec<TransformerLayer>,
    final_norm: Option<Tensor>,
    lm_head: Option<Linear>,
    rope_cfg: RopeConfig,
    attn_scale: f32,
    scratch: Mutex<Option<StepScratchpad>>,
}

impl DecoderTransformer {
    pub fn load(
        config: ModelConfig,
        source: &WeightSource,
        backend: Arc<dyn ComputeBackend>,
        tp_comm: Arc<dyn Communicator>,
        pp_comm: Arc<dyn Communicator>,
    ) -> Result<Self> {
        let tp_rank = tp_comm.rank();
        let tp_size = tp_comm.world_size();
        let pp_rank = pp_comm.rank();
        let pp_size = pp_comm.world_size();

        if config.num_attention_heads % tp_size != 0 || config.num_key_value_heads % tp_size != 0 {
            return Err(RinferError::ConfigError(format!(
                "heads (q={}, kv={}) not divisible by tp_size={}",
                config.num_attention_heads, config.num_key_value_heads, tp_size
            )));
        }

        let layers_per_stage = config.num_hidden_layers.div_ceil(pp_size);
        let start_layer = (pp_rank * layers_per_stage).min(config.num_hidden_layers);
        let end_layer = ((pp_rank + 1) * layers_per_stage).min(config.num_hidden_layers);

        let local_q_heads = config.num_attention_heads / tp_size;
        let local_kv_heads = config.num_key_value_heads / tp_size;

        let embed_tokens = if pp_rank == 0 {
            Some(source.load_tensor("model.embed_tokens.weight", backend.as_ref())?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(end_layer - start_layer);
        for l in start_layer..end_layer {
            let p = format!("model.layers.{l}");
            let input_layernorm =
                source.load_tensor(&format!("{p}.input_layernorm.weight"), backend.as_ref())?;
            let q_lin = load_linear(
                source,
                &format!("{p}.self_attn.q_proj"),
                config.attention_bias,
                ParallelMode::ColumnParallel,
                tp_rank,
                tp_size,
                backend.as_ref(),
            )?;
            let k_lin = load_linear(
                source,
                &format!("{p}.self_attn.k_proj"),
                config.attention_bias,
                ParallelMode::ColumnParallel,
                tp_rank,
                tp_size,
                backend.as_ref(),
            )?;
            let v_lin = load_linear(
                source,
                &format!("{p}.self_attn.v_proj"),
                config.attention_bias,
                ParallelMode::ColumnParallel,
                tp_rank,
                tp_size,
                backend.as_ref(),
            )?;
            let qkv = match try_fuse_linears(vec![q_lin, k_lin, v_lin], backend.as_ref())? {
                Ok(fused) => QkvProj::Fused(fused),
                Err(mut v) => {
                    let v_p = v.pop().unwrap();
                    let k_p = v.pop().unwrap();
                    let q_p = v.pop().unwrap();
                    QkvProj::Unfused {
                        q: q_p,
                        k: k_p,
                        v: v_p,
                    }
                }
            };

            let q_norm = if config.use_qk_norm && source.contains(&format!("{p}.self_attn.q_norm.weight")) {
                Some(source.load_tensor(&format!("{p}.self_attn.q_norm.weight"), backend.as_ref())?)
            } else {
                None
            };
            let k_norm = if config.use_qk_norm && source.contains(&format!("{p}.self_attn.k_norm.weight")) {
                Some(source.load_tensor(&format!("{p}.self_attn.k_norm.weight"), backend.as_ref())?)
            } else {
                None
            };

            let o_proj = load_linear(
                source,
                &format!("{p}.self_attn.o_proj"),
                false,
                ParallelMode::RowParallel,
                tp_rank,
                tp_size,
                backend.as_ref(),
            )?;
            let post_attention_layernorm = source.load_tensor(
                &format!("{p}.post_attention_layernorm.weight"),
                backend.as_ref(),
            )?;
            let gate_lin = load_linear(
                source,
                &format!("{p}.mlp.gate_proj"),
                false,
                ParallelMode::ColumnParallel,
                tp_rank,
                tp_size,
                backend.as_ref(),
            )?;
            let up_lin = load_linear(
                source,
                &format!("{p}.mlp.up_proj"),
                false,
                ParallelMode::ColumnParallel,
                tp_rank,
                tp_size,
                backend.as_ref(),
            )?;
            let gate_up = match try_fuse_linears(vec![gate_lin, up_lin], backend.as_ref())? {
                Ok(fused) => MlpProj::Fused(fused),
                Err(mut v) => {
                    let up = v.pop().unwrap();
                    let gate = v.pop().unwrap();
                    MlpProj::Unfused { gate, up }
                }
            };
            let down_proj = load_linear(
                source,
                &format!("{p}.mlp.down_proj"),
                false,
                ParallelMode::RowParallel,
                tp_rank,
                tp_size,
                backend.as_ref(),
            )?;

            layers.push(TransformerLayer {
                input_layernorm,
                qkv,
                q_norm,
                k_norm,
                o_proj,
                post_attention_layernorm,
                gate_up,
                down_proj,
            });
        }

        let (final_norm, lm_head) = if pp_rank == pp_size - 1 {
            let norm = source.load_tensor("model.norm.weight", backend.as_ref())?;
            let head = if source.contains("lm_head.weight") {
                load_linear(
                    source,
                    "lm_head",
                    false,
                    ParallelMode::Replicated,
                    tp_rank,
                    tp_size,
                    backend.as_ref(),
                )?
            } else if config.tie_word_embeddings {
                let emb = match &embed_tokens {
                    Some(e) => e.clone(),
                    None => source.load_tensor("model.embed_tokens.weight", backend.as_ref())?,
                };
                Linear::from_dense(emb, None, ParallelMode::Replicated)?
            } else {
                return Err(RinferError::FormatError(
                    "missing lm_head.weight and tie_word_embeddings is false".into(),
                ));
            };
            (Some(norm), Some(head))
        } else {
            (None, None)
        };

        let rope_cfg = RopeConfig {
            theta: config.rope_theta,
            rotary_dim: config.head_dim,
            style: config.rope_style,
            scaling: config.rope_scaling.clone(),
        };
        let attn_scale = 1.0f32 / (config.head_dim as f32).sqrt();

        Ok(Self {
            config,
            backend,
            tp_comm,
            pp_comm,
            start_layer,
            end_layer,
            local_q_heads,
            local_kv_heads,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            rope_cfg,
            attn_scale,
            scratch: Mutex::new(None),
        })
    }

    /// Builds a deterministic synthetic transformer (or TP/PP shard) for unit & parity tests.
    pub fn from_synthetic(
        config: ModelConfig,
        backend: Arc<dyn ComputeBackend>,
        tp_comm: Arc<dyn Communicator>,
        pp_comm: Arc<dyn Communicator>,
        seed: u64,
    ) -> Result<Self> {
        let tp_rank = tp_comm.rank();
        let tp_size = tp_comm.world_size();
        let pp_rank = pp_comm.rank();
        let pp_size = pp_comm.world_size();

        let layers_per_stage = config.num_hidden_layers.div_ceil(pp_size);
        let start_layer = (pp_rank * layers_per_stage).min(config.num_hidden_layers);
        let end_layer = ((pp_rank + 1) * layers_per_stage).min(config.num_hidden_layers);
        let local_q_heads = config.num_attention_heads / tp_size;
        let local_kv_heads = config.num_key_value_heads / tp_size;

        let make_tensor = |rows: usize, cols: usize, salt: u64, row_off: usize, col_off: usize, full_cols: usize| -> Result<Tensor> {
            let mut data = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let gr = row_off + r;
                    let gc = col_off + c;
                    let x = ((seed ^ salt).wrapping_mul(6364136223846793005).wrapping_add((gr * full_cols + gc) as u64)) % 997;
                    data[r * cols + c] = (x as f32 / 997.0 - 0.5) * 0.2;
                }
            }
            let f32_t = backend.from_host_bytes(bytemuck::cast_slice(&data), Shape::new(&[rows, cols])?, DType::F32)?;
            if config.compute_dtype == DType::F32 {
                Ok(f32_t)
            } else {
                let mut out = backend.alloc(Shape::new(&[rows, cols])?, config.compute_dtype)?;
                backend.cast_dtype(&f32_t, &mut out)?;
                Ok(out)
            }
        };
        let make_ones = |len: usize| -> Result<Tensor> {
            let data = vec![1.0f32; len];
            let f32_t = backend.from_host_bytes(bytemuck::cast_slice(&data), Shape::new(&[len])?, DType::F32)?;
            if config.compute_dtype == DType::F32 {
                Ok(f32_t)
            } else {
                let mut out = backend.alloc(Shape::new(&[len])?, config.compute_dtype)?;
                backend.cast_dtype(&f32_t, &mut out)?;
                Ok(out)
            }
        };

        let embed_tokens = if pp_rank == 0 {
            Some(make_tensor(config.vocab_size, config.hidden_size, 1, 0, 0, config.hidden_size)?)
        } else {
            None
        };

        let h = config.hidden_size;
        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let q_local = local_q_heads * config.head_dim;
        let kv_local = local_kv_heads * config.head_dim;
        let inter_local = config.intermediate_size / tp_size;

        let mut layers = Vec::new();
        for l in start_layer..end_layer {
            let salt = (l as u64 + 1) * 100;
            let q_lin = Linear::from_dense(
                make_tensor(q_local, h, salt + 1, tp_rank * q_local, 0, h)?,
                None,
                ParallelMode::ColumnParallel,
            )?;
            let k_lin = Linear::from_dense(
                make_tensor(kv_local, h, salt + 2, tp_rank * kv_local, 0, h)?,
                None,
                ParallelMode::ColumnParallel,
            )?;
            let v_lin = Linear::from_dense(
                make_tensor(kv_local, h, salt + 3, tp_rank * kv_local, 0, h)?,
                None,
                ParallelMode::ColumnParallel,
            )?;
            let qkv = match try_fuse_linears(vec![q_lin, k_lin, v_lin], backend.as_ref())? {
                Ok(f) => QkvProj::Fused(f),
                Err(_) => unreachable!(),
            };
            let o_proj = Linear::from_dense(
                make_tensor(h, q_local, salt + 4, 0, tp_rank * q_local, q_dim)?,
                None,
                ParallelMode::RowParallel,
            )?;
            let gate_lin = Linear::from_dense(
                make_tensor(inter_local, h, salt + 5, tp_rank * inter_local, 0, h)?,
                None,
                ParallelMode::ColumnParallel,
            )?;
            let up_lin = Linear::from_dense(
                make_tensor(inter_local, h, salt + 6, tp_rank * inter_local, 0, h)?,
                None,
                ParallelMode::ColumnParallel,
            )?;
            let gate_up = match try_fuse_linears(vec![gate_lin, up_lin], backend.as_ref())? {
                Ok(f) => MlpProj::Fused(f),
                Err(_) => unreachable!(),
            };
            let down_proj = Linear::from_dense(
                make_tensor(h, inter_local, salt + 7, 0, tp_rank * inter_local, config.intermediate_size)?,
                None,
                ParallelMode::RowParallel,
            )?;
            layers.push(TransformerLayer {
                input_layernorm: make_ones(h)?,
                qkv,
                q_norm: if config.use_qk_norm { Some(make_ones(config.head_dim)?) } else { None },
                k_norm: if config.use_qk_norm { Some(make_ones(config.head_dim)?) } else { None },
                o_proj,
                post_attention_layernorm: make_ones(h)?,
                gate_up,
                down_proj,
            });
        }

        let (final_norm, lm_head) = if pp_rank == pp_size - 1 {
            (
                Some(make_ones(h)?),
                Some(Linear::from_dense(
                    make_tensor(config.vocab_size, h, 999, 0, 0, h)?,
                    None,
                    ParallelMode::Replicated,
                )?),
            )
        } else {
            (None, None)
        };

        let rope_cfg = RopeConfig {
            theta: config.rope_theta,
            rotary_dim: config.head_dim,
            style: config.rope_style,
            scaling: config.rope_scaling.clone(),
        };
        let attn_scale = 1.0 / (config.head_dim as f32).sqrt();
        let _ = kv_dim;

        Ok(Self {
            config,
            backend,
            tp_comm,
            pp_comm,
            start_layer,
            end_layer,
            local_q_heads,
            local_kv_heads,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            rope_cfg,
            attn_scale,
            scratch: Mutex::new(None),
        })
    }
}

impl DecoderTransformer {
    /// Forward pass returning un-synced device logits (`[num_out, vocab_size]` in `compute_dtype`),
    /// or `None` when this stage has no outputs (`t == 0`, `num_out == 0`, or non-final PP stage).
    fn forward_logits_dt(
        &self,
        batch: &ForwardBatch,
        kv_pool: &mut KvBlockPool,
    ) -> Result<Option<Tensor>> {
        let t = batch.total_tokens;
        let h = self.config.hidden_size;
        let dt = self.config.compute_dtype;
        let b = self.backend.as_ref();

        if t == 0 {
            return Ok(None);
        }

        b.begin_step()?;

        // Execute any Copy-on-Write KV block copies before attention layers
        if !batch.cow_copies.is_empty() {
            b.copy_blocks(&mut kv_pool.k_caches, &mut kv_pool.v_caches, &batch.cow_copies)?;
        }

        // Input hidden states: either embed_tokens / pre-merged VLM embeds on pp_rank==0, or pp_recv
        let mut hidden = b.alloc(Shape::new(&[t, h])?, dt)?;
        if self.pp_comm.rank() == 0 {
            if let Some(embeds_f32) = &batch.input_embeds_f32 {
                let emb_f32_t = b.from_host_bytes(
                    bytemuck::cast_slice(embeds_f32),
                    Shape::new(&[t, h])?,
                    DType::F32,
                )?;
                b.cast_dtype(&emb_f32_t, &mut hidden)?;
            } else {
                let emb_tbl = self
                    .embed_tokens
                    .as_ref()
                    .ok_or_else(|| RinferError::ConfigError("pp_rank 0 missing embed_tokens".into()))?;
                let ids_t = b.from_host_bytes(
                    bytemuck::cast_slice(&batch.input_ids),
                    Shape::new(&[t])?,
                    DType::U32,
                )?;
                b.embedding_gather(emb_tbl, &ids_t, &mut hidden)?;
            }
        } else {
            self.pp_comm.recv(b, &mut hidden, self.pp_comm.rank() - 1)?;
        }

        // Upload positions & slot_mapping once per step
        let pos_t = if let Some(p3d) = &batch.positions_3d {
            b.from_host_bytes(bytemuck::cast_slice(p3d), Shape::new(&[3, t])?, DType::I32)?
        } else {
            b.from_host_bytes(
                bytemuck::cast_slice(&batch.positions),
                Shape::new(&[t])?,
                DType::I32,
            )?
        };
        let slot_t = b.from_host_bytes(
            bytemuck::cast_slice(&batch.slot_mapping),
            Shape::new(&[t])?,
            DType::I32,
        )?;

        let p_toks = batch.num_prefill_tokens;
        let d_seqs = batch.num_decode_seqs;
        let prefill_meta = if p_toks > 0 {
            let num_p_seqs = batch.prefill_seq_lens.len();
            Some((
                b.from_host_bytes(
                    bytemuck::cast_slice(&batch.prefill_query_start_loc),
                    Shape::new(&[num_p_seqs + 1])?,
                    DType::I32,
                )?,
                b.from_host_bytes(
                    bytemuck::cast_slice(&batch.prefill_seq_lens),
                    Shape::new(&[num_p_seqs])?,
                    DType::I32,
                )?,
                b.from_host_bytes(
                    bytemuck::cast_slice(&batch.prefill_block_tables),
                    Shape::new(&[num_p_seqs, batch.prefill_max_blocks.max(1)])?,
                    DType::I32,
                )?,
            ))
        } else {
            None
        };
        let decode_meta = if d_seqs > 0 {
            Some((
                b.from_host_bytes(
                    bytemuck::cast_slice(&batch.decode_context_lens),
                    Shape::new(&[d_seqs])?,
                    DType::I32,
                )?,
                b.from_host_bytes(
                    bytemuck::cast_slice(&batch.decode_block_tables),
                    Shape::new(&[d_seqs, batch.decode_max_blocks.max(1)])?,
                    DType::I32,
                )?,
            ))
        } else {
            None
        };

        let hd = self.config.head_dim;
        let q_dim = self.local_q_heads * hd;
        let kv_dim = self.local_kv_heads * hd;
        let inter_local = self.config.intermediate_size / self.tp_comm.world_size();

        // Persistent step scratchpad: avoids per-step GPU buffer pool alloc/free churn.
        let mut scratch_guard = self.scratch.lock().map_err(|_| {
            RinferError::BackendError("transformer scratchpad mutex poisoned".into())
        })?;
        let need_realloc = match scratch_guard.as_ref() {
            Some(s) => !s.matches(t, h, q_dim, kv_dim, inter_local, dt),
            None => true,
        };
        if need_realloc {
            let cap_t = t.max(16);
            *scratch_guard = Some(StepScratchpad::new(
                b,
                cap_t,
                h,
                q_dim,
                kv_dim,
                inter_local,
                dt,
            )?);
        }
        let sp = scratch_guard.as_ref().unwrap();
        let mut norm_buf = sp.norm_buf.slice_outer(0, t)?;
        let mut qkv_buf = sp.qkv_buf.slice_outer(0, t)?;
        let mut q_buf = sp.q_buf.slice_outer(0, t)?;
        let mut k_buf = sp.k_buf.slice_outer(0, t)?;
        let mut v_buf = sp.v_buf.slice_outer(0, t)?;
        let attn_out = sp.attn_out.slice_outer(0, t)?;
        let mut proj_out = sp.proj_out.slice_outer(0, t)?;
        let mut gate_up_buf = sp.gate_up_buf.slice_outer(0, t)?;
        let mut gate_tmp = sp.gate_tmp.slice_outer(0, t)?;
        let mut up_tmp = sp.up_tmp.slice_outer(0, t)?;
        let mut mlp_act = sp.mlp_act.slice_outer(0, t)?;

        for (local_l, layer) in self.layers.iter().enumerate() {
            // 1. Pre-attention RMSNorm
            b.rmsnorm(
                &hidden,
                &layer.input_layernorm,
                self.config.rms_norm_eps,
                self.config.rms_norm_offset,
                &mut norm_buf,
            )?;

            // 2. QKV Projection (zero host round-trips, single GPU split kernel for fused)
            match &layer.qkv {
                QkvProj::Fused(lin) => {
                    lin.forward(b, self.tp_comm.as_ref(), &norm_buf, &mut qkv_buf)?;
                    b.split_qkv(&qkv_buf, q_dim, kv_dim, kv_dim, &mut q_buf, &mut k_buf, &mut v_buf)?;
                }
                QkvProj::Unfused { q, k, v } => {
                    q.forward(b, self.tp_comm.as_ref(), &norm_buf, &mut q_buf)?;
                    k.forward(b, self.tp_comm.as_ref(), &norm_buf, &mut k_buf)?;
                    v.forward(b, self.tp_comm.as_ref(), &norm_buf, &mut v_buf)?;
                }
            }

            // 3. QK-Norm + RoPE (or 3D M-RoPE)
            let mut q_3d = q_buf.view_reshape(&[t, self.local_q_heads, hd])?;
            let mut k_3d = k_buf.view_reshape(&[t, self.local_kv_heads, hd])?;
            let v_3d = v_buf.view_reshape(&[t, self.local_kv_heads, hd])?;
            if batch.positions_3d.is_some() {
                b.mrope(
                    &mut q_3d,
                    &mut k_3d,
                    layer.q_norm.as_ref(),
                    layer.k_norm.as_ref(),
                    &pos_t,
                    &self.rope_cfg,
                    self.config.rms_norm_eps,
                )?;
            } else {
                b.qk_norm_rope(
                    &mut q_3d,
                    &mut k_3d,
                    layer.q_norm.as_ref(),
                    layer.k_norm.as_ref(),
                    &pos_t,
                    &self.rope_cfg,
                    self.config.rms_norm_eps,
                )?;
            }

            // 4. Write K/V into Paged KV Pool
            b.reshape_and_cache(
                &k_3d,
                &v_3d,
                &mut kv_pool.k_caches[local_l],
                &mut kv_pool.v_caches[local_l],
                &slot_t,
                kv_pool.kv_scale,
            )?;

            // 5. Split PagedAttention: Prefill + Decode
            let attn_3d = attn_out.view_reshape(&[t, self.local_q_heads, hd])?;
            if let Some((q_starts, seq_lens, p_bt)) = &prefill_meta {
                let qp = q_3d.slice_outer(0, p_toks)?;
                let mut op = attn_3d.slice_outer(0, p_toks)?;
                b.paged_attention_prefill(
                    &qp,
                    &kv_pool.k_caches[local_l],
                    &kv_pool.v_caches[local_l],
                    p_bt,
                    q_starts,
                    seq_lens,
                    self.attn_scale,
                    self.config.sliding_window,
                    self.config.logit_softcap,
                    kv_pool.kv_scale,
                    &mut op,
                )?;
            }
            if let Some((ctx_lens, d_bt)) = &decode_meta {
                let qd = q_3d.slice_outer(p_toks, t)?;
                let mut od = attn_3d.slice_outer(p_toks, t)?;
                b.paged_attention_decode(
                    &qd,
                    &kv_pool.k_caches[local_l],
                    &kv_pool.v_caches[local_l],
                    d_bt,
                    ctx_lens,
                    self.attn_scale,
                    self.config.sliding_window,
                    self.config.logit_softcap,
                    kv_pool.kv_scale,
                    &mut od,
                )?;
            }

            // 6. Output projection (+ TP AllReduce) + Fused Residual Add & Post-Attn RMSNorm
            layer.o_proj.forward(b, self.tp_comm.as_ref(), &attn_out, &mut proj_out)?;
            b.add_rmsnorm(
                &mut hidden,
                &proj_out,
                &layer.post_attention_layernorm,
                self.config.rms_norm_eps,
                self.config.rms_norm_offset,
                &mut norm_buf,
            )?;

            // 7. MLP (SwiGLU / GeGLU)
            match &layer.gate_up {
                MlpProj::Fused(lin) => {
                    lin.forward(b, self.tp_comm.as_ref(), &norm_buf, &mut gate_up_buf)?;
                }
                MlpProj::Unfused { gate, up } => {
                    gate.forward(b, self.tp_comm.as_ref(), &norm_buf, &mut gate_tmp)?;
                    up.forward(b, self.tp_comm.as_ref(), &norm_buf, &mut up_tmp)?;
                    b.concat_last_dim(&gate_tmp, &up_tmp, &mut gate_up_buf)?;
                }
            }

            match self.config.hidden_act {
                HiddenAct::Silu => b.silu_mul(&gate_up_buf, &mut mlp_act)?,
                HiddenAct::GeluTanh => b.gelu_mul(&gate_up_buf, &mut mlp_act)?,
            }
            layer.down_proj.forward(b, self.tp_comm.as_ref(), &mlp_act, &mut proj_out)?;
            b.add_inplace(&mut hidden, &proj_out)?;
        }

        // Pipeline send if not last stage
        if self.pp_comm.rank() + 1 < self.pp_comm.world_size() {
            self.pp_comm.send(b, &hidden, self.pp_comm.rank() + 1)?;
            b.end_step_and_sync()?;
            return Ok(None);
        }

        let norm = self.final_norm.as_ref().unwrap();
        let lm_head = self.lm_head.as_ref().unwrap();

        let num_out = batch.last_token_indices.len();
        if num_out == 0 {
            b.end_step_and_sync()?;
            return Ok(None);
        }

        let selected_hidden = if num_out == t && batch.last_token_indices.iter().enumerate().all(|(i, &idx)| i == idx) {
            hidden
        } else {
            let idx_u32: Vec<u32> = batch.last_token_indices.iter().map(|&i| i as u32).collect();
            let idx_t = b.from_host_bytes(bytemuck::cast_slice(&idx_u32), Shape::new(&[num_out])?, DType::U32)?;
            let mut sel = b.alloc(Shape::new(&[num_out, h])?, dt)?;
            b.select_rows(&hidden, &idx_t, &mut sel)?;
            sel
        };

        let mut normed_last = b.alloc(Shape::new(&[num_out, h])?, dt)?;
        b.rmsnorm(
            &selected_hidden,
            norm,
            self.config.rms_norm_eps,
            self.config.rms_norm_offset,
            &mut normed_last,
        )?;

        let mut logits_dt = b.alloc(Shape::new(&[num_out, self.config.vocab_size])?, dt)?;
        lm_head.forward(b, self.tp_comm.as_ref(), &normed_last, &mut logits_dt)?;
        Ok(Some(logits_dt))
    }

    /// Greedy-fast forward pass computing on-device `argmax_rows` without F32 cast or full-vocab host transfer.
    pub fn forward_greedy(&self, batch: &ForwardBatch, kv_pool: &mut KvBlockPool) -> Result<Vec<u32>> {
        let Some(logits_dt) = self.forward_logits_dt(batch, kv_pool)? else {
            return Ok(Vec::new());
        };
        let b = self.backend.as_ref();
        let num_out = logits_dt.shape.dim(0)?;
        let mut out_ids = b.alloc(Shape::new(&[num_out])?, DType::U32)?;
        b.argmax_rows(&logits_dt, &mut out_ids)?;
        b.end_step_and_sync()?;
        let bytes = b.copy_to_host(&out_ids)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }
}

impl TextModel for DecoderTransformer {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn num_local_layers(&self) -> usize {
        self.layers.len()
    }

    fn num_local_kv_heads(&self) -> usize {
        self.local_kv_heads
    }

    fn forward(&self, batch: &ForwardBatch, kv_pool: &mut KvBlockPool) -> Result<Tensor> {
        let b = self.backend.as_ref();
        let dt = self.config.compute_dtype;
        let Some(logits_dt) = self.forward_logits_dt(batch, kv_pool)? else {
            return b.alloc_zeros(Shape::new(&[0, self.config.vocab_size])?, DType::F32);
        };
        let num_out = logits_dt.shape.dim(0)?;
        let logits_f32 = if dt == DType::F32 {
            logits_dt
        } else {
            let mut out = b.alloc(Shape::new(&[num_out, self.config.vocab_size])?, DType::F32)?;
            b.cast_dtype(&logits_dt, &mut out)?;
            out
        };
        b.end_step_and_sync()?;
        Ok(logits_f32)
    }

    fn embed_tokens_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let Some(emb) = &self.embed_tokens else {
            return Err(RinferError::Unsupported(
                "embed_tokens_f32 unavailable on non-pp0 stage".into(),
            ));
        };
        let t = token_ids.len();
        let h = self.config.hidden_size;
        if t == 0 {
            return Ok(Vec::new());
        }
        let b = self.backend.as_ref();
        b.begin_step()?;
        let ids_t = b.from_host_bytes(bytemuck::cast_slice(token_ids), Shape::new(&[t])?, DType::U32)?;
        let mut out = b.alloc(Shape::new(&[t, h])?, self.config.compute_dtype)?;
        b.embedding_gather(emb, &ids_t, &mut out)?;
        let out_f32 = if out.dtype == DType::F32 {
            out
        } else {
            let mut f = b.alloc(Shape::new(&[t, h])?, DType::F32)?;
            b.cast_dtype(&out, &mut f)?;
            f
        };
        b.end_step_and_sync()?;
        let bytes = b.copy_to_host(&out_f32)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }
}
