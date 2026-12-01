use crate::config::{Inkling2LoopConfig, ModelConfig};
use crate::traits::{ForwardBatch, TextModel};
use crate::transformer::GpuSampleRequest;
use half::bf16;
use rinfer_core::{
    e4m3_to_f32, read_f32_elem, write_f32_elem, ComputeBackend, DType, Result, RinferError, Shape,
    StepAttentionHints, StepHandle, Tensor,
};
use rinfer_formats::WeightSource;
use rinfer_kv::{KvBlockPool, KvLayerSpec};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const DEFAULT_CONV_MAX_SLOTS: usize = 64;

fn load_cast_tensor(
    source: &WeightSource,
    name: &str,
    target_dtype: DType,
    backend: &dyn ComputeBackend,
) -> Result<Tensor> {
    let t = source.load_tensor(name, backend)?;
    if t.dtype == target_dtype {
        return Ok(t);
    }
    let mut out = backend.alloc(t.shape, target_dtype)?;
    backend.cast_dtype(&t, &mut out)?;
    Ok(out)
}

fn load_cast_2d_transpose_f32(
    source: &WeightSource,
    name: &str,
    backend: &dyn ComputeBackend,
) -> Result<Tensor> {
    let t = source.load_tensor(name, backend)?;
    let rows = t.shape.dim(0)?;
    let cols = t.shape.dim(1)?;
    let raw = backend.copy_to_host(&t)?;
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = read_f32_elem(&raw, r * cols + c, t.dtype);
        }
    }
    backend.from_host_bytes(bytemuck::cast_slice(&dst), Shape::new(&[cols, rows])?, DType::F32)
}

fn load_squeezed_conv1d_weight(
    source: &WeightSource,
    name: &str,
    channels: usize,
    kernel: usize,
    backend: &dyn ComputeBackend,
) -> Result<Tensor> {
    let t = source.load_tensor(name, backend)?;
    let reshaped = if t.shape.rank() == 3 {
        t.view_reshape(&[channels, kernel])?
    } else {
        t
    };
    if reshaped.dtype == DType::F32 {
        return Ok(reshaped);
    }
    let mut out = backend.alloc(Shape::new(&[channels, kernel])?, DType::F32)?;
    backend.cast_dtype(&reshaped, &mut out)?;
    Ok(out)
}

pub enum Inkling2ExpertsWeights {
    NvFp4 {
        w13_qdata: Tensor,
        w13_scales: Tensor,
        w13_expert_scales: Tensor,
        w2_qdata: Tensor,
        w2_scales: Tensor,
        w2_expert_scales: Tensor,
        marlin_packed: bool,
    },
    MxFp8 {
        w13_fp8: Tensor,
        w13_scales: Tensor,
        w2_fp8: Tensor,
        w2_scales: Tensor,
    },
}

fn concat_rows(backend: &dyn ComputeBackend, tensors: &[Tensor], cols: usize) -> Result<Tensor> {
    let dt = tensors[0].dtype;
    let mut total_rows = 0usize;
    for t in tensors {
        total_rows += t.shape.dim(0)?;
    }
    let mut bytes = Vec::with_capacity(total_rows * cols * dt.size_bytes());
    for t in tensors {
        bytes.extend_from_slice(&backend.copy_to_host(t)?);
    }
    backend.from_host_bytes(&bytes, Shape::new(&[total_rows, cols])?, dt)
}

fn build_nvfp4_experts(
    backend: &dyn ComputeBackend,
    w13_qdata: Tensor,
    w13_scales: Tensor,
    w13_expert_scales: Tensor,
    w2_qdata: Tensor,
    w2_scales: Tensor,
    w2_expert_scales: Tensor,
) -> Result<Inkling2ExpertsWeights> {
    if let (Some((p13, s13)), Some((p2, s2))) = (
        backend.inkling2_repack_nvfp4(&w13_qdata, &w13_scales)?,
        backend.inkling2_repack_nvfp4(&w2_qdata, &w2_scales)?,
    ) {
        return Ok(Inkling2ExpertsWeights::NvFp4 {
            w13_qdata: p13,
            w13_scales: s13,
            w13_expert_scales,
            w2_qdata: p2,
            w2_scales: s2,
            w2_expert_scales,
            marlin_packed: true,
        });
    }
    Ok(Inkling2ExpertsWeights::NvFp4 {
        w13_qdata,
        w13_scales,
        w13_expert_scales,
        w2_qdata,
        w2_scales,
        w2_expert_scales,
        marlin_packed: false,
    })
}

pub struct Inkling2MessageGateWeights {
    pub down_weight: Tensor,   // [gate_rank, 2 * hidden] dt
    pub forget_weight: Tensor, // [hidden, gate_rank] dt
    pub gain_weight: Tensor,   // [hidden, gate_rank] dt
}

pub enum Inkling2ShortConvWeights {
    Static {
        weight: Tensor, // [C, K] F32
    },
    Dynamic {
        static_w: Tensor,    // [K, C] F32
        weight_proj: Tensor, // [H_kv * K, H] dt
    },
}

pub enum Inkling2AttnNormWeights {
    Sliding(Tensor),
    Full {
        q_norm: Tensor,
        k_norm: Tensor,
        v_norm: Tensor,
    },
}

pub struct Inkling2LayerControllers {
    pub q_gate: Inkling2MessageGateWeights,
    pub k_gate: Inkling2MessageGateWeights,
    pub v_gate: Inkling2MessageGateWeights,
    pub mlp_gate: Inkling2MessageGateWeights,
}

pub struct Inkling2LayerWeights {
    pub layer_idx: usize,
    pub is_sliding: bool,
    pub is_block_boundary: bool,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub attn_res_query: Option<Tensor>, // [1, H] or [3, H] F32
    pub mlp_res_query: Tensor,          // [1, H] F32
    pub attn_norm: Inkling2AttnNormWeights,
    pub mlp_norm: Tensor,
    pub wqgrs: Tensor, // fused [2*q_dim + h_q*d_rel + h_q, H]
    pub wkv: Tensor,   // fused [2*kv_dim, H]
    pub wo_ud: Tensor,
    pub rel_logits_proj_t: Tensor, // [rel_extent, d_rel] F32
    pub q_l2_clip_scale: Tensor,   // [H_q, D]
    pub rel_l2_clip_scale: Tensor, // [H_q, d_rel]
    pub k_sconv: Inkling2ShortConvWeights,
    pub v_sconv: Inkling2ShortConvWeights,
    pub attn_sconv: Tensor, // [H, K] F32
    pub mlp_sconv: Tensor,  // [H, K] F32
    pub gate_weight: Tensor, // [E, H] F32
    pub gate_bias: Tensor,   // [E] F32
    pub experts: Inkling2ExpertsWeights,
    pub controllers: Option<Inkling2LayerControllers>,
}

struct Inkling2ConvPool {
    max_slots: usize,
    seq_to_slot: HashMap<u64, u32>,
    free_slots: Vec<u32>,
    k_pools: Vec<Tensor>,
    v_pools: Vec<Tensor>,
    attn_pools: Vec<Tensor>,
    mlp_pools: Vec<Tensor>,
}

impl Inkling2ConvPool {
    fn new(
        config: &ModelConfig,
        ic: &Inkling2LoopConfig,
        max_slots: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<Self> {
        let total_layers = config.logical_num_layers();
        let hist = ic.sconv_kernel_size.saturating_sub(1).max(1);
        let h = config.hidden_size;
        let kv_dim = ic.swa_num_key_value_heads * ic.swa_head_dim;

        let mut k_pools = Vec::with_capacity(total_layers);
        let mut v_pools = Vec::with_capacity(total_layers);
        let mut attn_pools = Vec::with_capacity(total_layers);
        let mut mlp_pools = Vec::with_capacity(total_layers);
        for _ in 0..total_layers {
            k_pools.push(backend.alloc_zeros(Shape::new(&[max_slots, kv_dim, hist])?, DType::F32)?);
            v_pools.push(backend.alloc_zeros(Shape::new(&[max_slots, kv_dim, hist])?, DType::F32)?);
            attn_pools.push(backend.alloc_zeros(Shape::new(&[max_slots, h, hist])?, DType::F32)?);
            mlp_pools.push(backend.alloc_zeros(Shape::new(&[max_slots, h, hist])?, DType::F32)?);
        }
        let free_slots = (0..max_slots as u32).rev().collect();
        Ok(Self {
            max_slots,
            seq_to_slot: HashMap::new(),
            free_slots,
            k_pools,
            v_pools,
            attn_pools,
            mlp_pools,
        })
    }

    fn alloc_or_get_slot(&mut self, seq_id: u64, backend: &dyn ComputeBackend) -> Result<u32> {
        if let Some(&s) = self.seq_to_slot.get(&seq_id) {
            return Ok(s);
        }
        let slot = self.free_slots.pop().ok_or_else(|| {
            RinferError::OutOfMemory(format!(
                "Inkling2ConvPool exhausted ({} concurrent seqs max)",
                self.max_slots
            ))
        })?;
        let su = slot as usize;
        for pool in self
            .k_pools
            .iter_mut()
            .chain(self.v_pools.iter_mut())
            .chain(self.attn_pools.iter_mut())
            .chain(self.mlp_pools.iter_mut())
        {
            let mut row = pool.slice_outer(su, su + 1)?;
            backend.zero_fill(&mut row)?;
        }
        self.seq_to_slot.insert(seq_id, slot);
        Ok(slot)
    }

    fn free_slot(&mut self, seq_id: u64) {
        if let Some(slot) = self.seq_to_slot.remove(&seq_id) {
            self.free_slots.push(slot);
        }
    }
}

struct Inkling2Scratchpad {
    cap_t: usize,
    cap_out: usize,
    cap_seqs: usize,
    cap_blocks: usize,

    token_ids: Tensor,
    positions: Tensor,
    slot_mapping: Tensor,
    prefill_qsl: Tensor,
    prefill_seq_lens: Tensor,
    prefill_bt: Tensor,
    prefill_conv_slots: Tensor,
    decode_bt: Tensor,
    decode_ctx: Tensor,
    decode_conv_slots: Tensor,
    last_idx: Tensor,

    hidden: Tensor,
    block_residual: Tensor,
    block_states: Vec<Tensor>,
    pre_loop_hidden: Tensor,
    pre_loop_blocks: Vec<Tensor>,
    prev_hidden: Tensor,
    prev_blocks: Vec<Tensor>,
    residual_f32: Tensor,

    attn_res_1: Tensor,
    msg_out_4: Tensor,

    q_gate_f32: Tensor,
    q_res_dt: Tensor,
    k_res_dt: Tensor,
    v_res_dt: Tensor,

    q_in: Tensor,
    k_in: Tensor,
    v_in: Tensor,
    q_proj: Tensor,
    k_proj: Tensor,
    v_proj: Tensor,
    qgrs_out: Tensor,
    kv_out: Tensor,
    gate_proj: Tensor,
    k_conv: Tensor,
    v_conv: Tensor,
    dyn_k_w: Tensor,
    dyn_v_w: Tensor,
    rel_states: Tensor,
    sinks: Tensor,
    attn_out: Tensor,
    o_proj: Tensor,

    mlp_in: Tensor,
    router_in_f32: Tensor,
    router_logits: Tensor,
    expert_ids: Tensor,
    expert_weights: Tensor,
    moe_inter: Tensor,
    moe_out_f32: Tensor,

    last_hidden: Tensor,
    logits_buf: Tensor,
    greedy_ids_buf: Tensor,
    sample_temps_buf: Tensor,
    sample_top_ks_buf: Tensor,
    sample_top_ps_buf: Tensor,
    sample_min_ps_buf: Tensor,
    sample_seeds_buf: Tensor,
}

impl Inkling2Scratchpad {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        backend: &dyn ComputeBackend,
        config: &ModelConfig,
        ic: &Inkling2LoopConfig,
        cap_t: usize,
        cap_out: usize,
        cap_seqs: usize,
        cap_blocks: usize,
    ) -> Result<Self> {
        let dt = config.compute_dtype;
        let h = config.hidden_size;
        let h_q = config.num_attention_heads;
        let h_kv = config.num_key_value_heads;
        let d = config.head_dim;
        let q_dim = (h_q * d).max(ic.swa_num_attention_heads * ic.swa_head_dim);
        let kv_dim = (h_kv * d).max(ic.swa_num_key_value_heads * ic.swa_head_dim);
        let h_q_max = h_q.max(ic.swa_num_attention_heads);
        let h_kv_max = h_kv.max(ic.swa_num_key_value_heads);
        let qgrs_dim = 2 * q_dim + h_q_max * ic.d_rel + h_q_max;
        let n_e = config.num_experts;
        let top_k = config.num_experts_per_tok;
        let inter = config.moe_intermediate_size.unwrap_or(config.intermediate_size);
        let k_conv = ic.sconv_kernel_size;
        let max_blocks_slots = config
            .num_hidden_layers
            .div_ceil(ic.n_layers_per_attn_res_block.max(1))
            .max(4)
            + 2;

        let mut block_states = Vec::with_capacity(max_blocks_slots);
        let mut pre_loop_blocks = Vec::with_capacity(max_blocks_slots);
        let mut prev_blocks = Vec::with_capacity(max_blocks_slots);
        for _ in 0..max_blocks_slots {
            block_states.push(backend.alloc(Shape::new(&[cap_t, h])?, dt)?);
            pre_loop_blocks.push(backend.alloc(Shape::new(&[cap_t, h])?, dt)?);
            prev_blocks.push(backend.alloc(Shape::new(&[cap_t, h])?, dt)?);
        }

        Ok(Self {
            cap_t,
            cap_out,
            cap_seqs,
            cap_blocks,
            token_ids: backend.alloc(Shape::new(&[cap_t])?, DType::U32)?,
            positions: backend.alloc(Shape::new(&[cap_t])?, DType::I32)?,
            slot_mapping: backend.alloc(Shape::new(&[cap_t])?, DType::I32)?,
            prefill_qsl: backend.alloc(Shape::new(&[cap_seqs + 1])?, DType::I32)?,
            prefill_seq_lens: backend.alloc(Shape::new(&[cap_seqs])?, DType::I32)?,
            prefill_bt: backend.alloc(Shape::new(&[cap_seqs, cap_blocks])?, DType::I32)?,
            prefill_conv_slots: backend.alloc(Shape::new(&[cap_seqs])?, DType::U32)?,
            decode_bt: backend.alloc(Shape::new(&[cap_seqs, cap_blocks])?, DType::I32)?,
            decode_ctx: backend.alloc(Shape::new(&[cap_seqs])?, DType::I32)?,
            decode_conv_slots: backend.alloc(Shape::new(&[cap_seqs])?, DType::U32)?,
            last_idx: backend.alloc(Shape::new(&[cap_out])?, DType::U32)?,
            hidden: backend.alloc(Shape::new(&[cap_t, h])?, dt)?,
            block_residual: backend.alloc(Shape::new(&[cap_t, h])?, dt)?,
            block_states,
            pre_loop_hidden: backend.alloc(Shape::new(&[cap_t, h])?, dt)?,
            pre_loop_blocks,
            prev_hidden: backend.alloc(Shape::new(&[cap_t, h])?, dt)?,
            prev_blocks,
            residual_f32: backend.alloc(Shape::new(&[cap_t, h])?, DType::F32)?,
            attn_res_1: backend.alloc(Shape::new(&[cap_t, h])?, DType::F32)?,
            msg_out_4: backend.alloc(Shape::new(&[4 * cap_t, h])?, DType::F32)?,
            q_gate_f32: backend.alloc(Shape::new(&[cap_t, h])?, DType::F32)?,
            q_res_dt: backend.alloc(Shape::new(&[cap_t, h])?, dt)?,
            k_res_dt: backend.alloc(Shape::new(&[cap_t, h])?, dt)?,
            v_res_dt: backend.alloc(Shape::new(&[cap_t, h])?, dt)?,
            q_in: backend.alloc(Shape::new(&[cap_t, h])?, dt)?,
            k_in: backend.alloc(Shape::new(&[cap_t, h])?, dt)?,
            v_in: backend.alloc(Shape::new(&[cap_t, h])?, dt)?,
            q_proj: backend.alloc(Shape::new(&[cap_t, q_dim])?, dt)?,
            k_proj: backend.alloc(Shape::new(&[cap_t, kv_dim])?, dt)?,
            v_proj: backend.alloc(Shape::new(&[cap_t, kv_dim])?, dt)?,
            qgrs_out: backend.alloc(Shape::new(&[cap_t, qgrs_dim])?, dt)?,
            kv_out: backend.alloc(Shape::new(&[cap_t, 2 * kv_dim])?, dt)?,
            gate_proj: backend.alloc(Shape::new(&[cap_t, q_dim])?, dt)?,
            k_conv: backend.alloc(Shape::new(&[cap_t, kv_dim])?, dt)?,
            v_conv: backend.alloc(Shape::new(&[cap_t, kv_dim])?, dt)?,
            dyn_k_w: backend.alloc(Shape::new(&[cap_t, h_kv_max * k_conv])?, dt)?,
            dyn_v_w: backend.alloc(Shape::new(&[cap_t, h_kv_max * k_conv])?, dt)?,
            rel_states: backend.alloc(Shape::new(&[cap_t, h_q_max * ic.d_rel])?, dt)?,
            sinks: backend.alloc(Shape::new(&[cap_t, h_q_max])?, dt)?,
            attn_out: backend.alloc(Shape::new(&[cap_t, q_dim])?, dt)?,
            o_proj: backend.alloc(Shape::new(&[cap_t, h])?, dt)?,
            mlp_in: backend.alloc(Shape::new(&[cap_t, h])?, dt)?,
            router_in_f32: backend.alloc(Shape::new(&[cap_t, h])?, DType::F32)?,
            router_logits: backend.alloc(Shape::new(&[cap_t, n_e])?, DType::F32)?,
            expert_ids: backend.alloc(Shape::new(&[cap_t, top_k])?, DType::U32)?,
            expert_weights: backend.alloc(Shape::new(&[cap_t, top_k])?, DType::F32)?,
            moe_inter: backend.alloc(Shape::new(&[cap_t * top_k, inter])?, DType::F16)?,
            moe_out_f32: backend.alloc_zeros(Shape::new(&[cap_t, h])?, DType::F32)?,
            last_hidden: backend.alloc(Shape::new(&[cap_out, h])?, dt)?,
            logits_buf: backend.alloc(Shape::new(&[cap_out, config.vocab_size])?, dt)?,
            greedy_ids_buf: backend.alloc(Shape::new(&[cap_out])?, DType::U32)?,
            sample_temps_buf: backend.alloc(Shape::new(&[cap_out])?, DType::F32)?,
            sample_top_ks_buf: backend.alloc(Shape::new(&[cap_out])?, DType::U32)?,
            sample_top_ps_buf: backend.alloc(Shape::new(&[cap_out])?, DType::F32)?,
            sample_min_ps_buf: backend.alloc(Shape::new(&[cap_out])?, DType::F32)?,
            sample_seeds_buf: backend.alloc(Shape::new(&[cap_out])?, DType::I64)?,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Inkling2OutMode {
    Logits,
    GreedyIds,
    AllHiddenF32,
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum Ink2Stage {
    Embed = 0,
    AttnRes = 1,
    WqgrsWkv = 2,
    Sconv = 3,
    KvCache = 4,
    Attn = 5,
    WoUd = 6,
    Router = 7,
    Nvfp4Moe = 8,
    Mxfp8Moe = 9,
    LmHead = 10,
}

const INK2_NUM_STAGES: usize = 11;

#[inline]
fn ink2_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("RINFER_INK2_PROFILE").as_deref() == Ok("1"))
}

struct Ink2Profiler {
    events: Vec<(Option<Ink2Stage>, Box<dyn std::any::Any + Send + Sync>)>,
}

impl Ink2Profiler {
    fn new(backend: &dyn ComputeBackend) -> Result<Option<Self>> {
        let Some(ev) = backend.inkling2_record_event()? else {
            return Ok(None);
        };
        let mut events = Vec::with_capacity(640);
        events.push((None, ev));
        Ok(Some(Self { events }))
    }

    fn mark(&mut self, backend: &dyn ComputeBackend, stage: Ink2Stage) -> Result<()> {
        if let Some(ev) = backend.inkling2_record_event()? {
            self.events.push((Some(stage), ev));
        }
        Ok(())
    }

    fn finish_and_print(
        self,
        backend: &dyn ComputeBackend,
        t: usize,
        p_toks: usize,
        d_seqs: usize,
    ) -> Result<()> {
        let mut ms = [0.0f64; INK2_NUM_STAGES];
        for w in self.events.windows(2) {
            if let Some(st) = w[1].0 {
                if let Some(dt) = backend.inkling2_elapsed_ms(&*w[0].1, &*w[1].1)? {
                    ms[st as usize] += dt as f64;
                }
            }
        }
        let total: f64 = ms.iter().sum();
        let inv_t = 1.0 / (t.max(1) as f64);
        eprintln!(
            "[ink2_profile] t={t} prefill={p_toks} decode={d_seqs} total={total:.3}ms ({:.4}ms/tok) | \
             attn_res={:.3}ms wqgrs/wkv={:.3}ms sconv={:.3}ms kv_cache={:.3}ms attn={:.3}ms \
             wo_ud={:.3}ms router={:.3}ms nvfp4_moe={:.3}ms mxfp8_moe={:.3}ms lm_head={:.3}ms embed={:.3}ms",
            total * inv_t,
            ms[Ink2Stage::AttnRes as usize],
            ms[Ink2Stage::WqgrsWkv as usize],
            ms[Ink2Stage::Sconv as usize],
            ms[Ink2Stage::KvCache as usize],
            ms[Ink2Stage::Attn as usize],
            ms[Ink2Stage::WoUd as usize],
            ms[Ink2Stage::Router as usize],
            ms[Ink2Stage::Nvfp4Moe as usize],
            ms[Ink2Stage::Mxfp8Moe as usize],
            ms[Ink2Stage::LmHead as usize],
            ms[Ink2Stage::Embed as usize],
        );
        Ok(())
    }
}

pub struct Inkling2LoopModel {
    pub config: ModelConfig,
    pub icfg: Inkling2LoopConfig,
    pub backend: Arc<dyn ComputeBackend>,
    pub embed_tokens: Tensor,
    pub embed_norm: Tensor,
    pub layers: Vec<Inkling2LayerWeights>,
    pub message_queries: Vec<Tensor>, // [num_loop_layers] each [4, H] F32
    pub final_res_query: Tensor,      // [1, H] F32
    pub final_norm: Tensor,
    pub lm_head: Tensor, // [unpadded_vocab_size, H] dt
    conv_pool: Mutex<Inkling2ConvPool>,
    scratch: Mutex<Option<Inkling2Scratchpad>>,
}

impl Inkling2LoopModel {
    pub fn load(
        config: ModelConfig,
        source: &WeightSource,
        backend: Arc<dyn ComputeBackend>,
    ) -> Result<Self> {
        let icfg = config
            .inkling2
            .clone()
            .ok_or_else(|| RinferError::ConfigError("missing Inkling2LoopConfig".into()))?;
        let dt = config.compute_dtype;
        let h = config.hidden_size;
        let k_sz = icfg.sconv_kernel_size;

        let embed_tokens = load_cast_tensor(source, "model.llm.embed.weight", dt, backend.as_ref())?;
        let embed_norm =
            load_cast_tensor(source, "model.llm.embed_norm.weight", dt, backend.as_ref())?;
        let final_norm = load_cast_tensor(source, "model.llm.norm.weight", dt, backend.as_ref())?;
        let lm_head_raw = source.load_tensor_slice(
            "model.llm.unembed.weight",
            0,
            0,
            icfg.unpadded_vocab_size,
            backend.as_ref(),
        )?;
        let lm_head = if lm_head_raw.dtype == dt {
            lm_head_raw
        } else {
            let mut out = backend.alloc(lm_head_raw.shape, dt)?;
            backend.cast_dtype(&lm_head_raw, &mut out)?;
            out
        };

        let out_q = load_cast_tensor(
            source,
            "model.llm.attn_res.output_query",
            DType::F32,
            backend.as_ref(),
        )?;
        let final_res_query = out_q.view_reshape(&[1, h])?;

        let num_loop_layers = icfg.loop_end.saturating_sub(icfg.loop_start);
        let mut message_queries = Vec::with_capacity(num_loop_layers);
        if num_loop_layers > 0 {
            let mq = load_cast_tensor(
                source,
                "model.llm.middle_cycle_cross_pass_queries",
                DType::F32,
                backend.as_ref(),
            )?;
            let mkv = load_cast_tensor(
                source,
                "model.llm.middle_cycle_cross_pass_kv_queries",
                DType::F32,
                backend.as_ref(),
            )?;
            let mq_bytes = backend.copy_to_host(&mq)?;
            let mkv_bytes = backend.copy_to_host(&mkv)?;
            let mq_f: &[f32] = bytemuck::cast_slice(&mq_bytes);
            let mkv_f: &[f32] = bytemuck::cast_slice(&mkv_bytes);
            for ll in 0..num_loop_layers {
                let mut merged = Vec::with_capacity(4 * h);
                merged.extend_from_slice(&mq_f[(2 * ll) * h..(2 * ll + 1) * h]); // q
                merged.extend_from_slice(&mkv_f[(2 * ll) * h..(2 * ll + 1) * h]); // k
                merged.extend_from_slice(&mkv_f[(2 * ll + 1) * h..(2 * ll + 2) * h]); // v
                merged.extend_from_slice(&mq_f[(2 * ll + 1) * h..(2 * ll + 2) * h]); // mlp
                message_queries.push(backend.from_host_bytes(
                    bytemuck::cast_slice(&merged),
                    Shape::new(&[4, h])?,
                    DType::F32,
                )?);
            }
        }

        let is_local: Vec<bool> = (0..config.num_hidden_layers)
            .map(|l| icfg.local_layer_ids.contains(&l))
            .collect();

        let load_gate = |lp: &str, ctrl: &str| -> Result<Inkling2MessageGateWeights> {
            Ok(Inkling2MessageGateWeights {
                down_weight: load_cast_tensor(
                    source,
                    &format!("{lp}.controllers.{ctrl}.down_weight"),
                    dt,
                    backend.as_ref(),
                )?,
                forget_weight: load_cast_tensor(
                    source,
                    &format!("{lp}.controllers.{ctrl}.forget_weight"),
                    dt,
                    backend.as_ref(),
                )?,
                gain_weight: load_cast_tensor(
                    source,
                    &format!("{lp}.controllers.{ctrl}.gain_weight"),
                    dt,
                    backend.as_ref(),
                )?,
            })
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            let lp = format!("model.llm.layers.{l}");
            let is_sliding = is_local[l];
            let num_heads = if is_sliding {
                icfg.swa_num_attention_heads
            } else {
                config.num_attention_heads
            };
            let num_kv_heads = if is_sliding {
                icfg.swa_num_key_value_heads
            } else {
                config.num_key_value_heads
            };
            let head_dim = if is_sliding {
                icfg.swa_head_dim
            } else {
                config.head_dim
            };
            let kv_dim = num_kv_heads * head_dim;

            let attn_res_query = if l == 0 {
                None
            } else {
                let q = load_cast_tensor(
                    source,
                    &format!("model.llm.attn_res.attn_queries.{}", l - 1),
                    DType::F32,
                    backend.as_ref(),
                )?;
                Some(if q.shape.rank() == 1 {
                    q.view_reshape(&[1, h])?
                } else {
                    q
                })
            };
            let mlp_q = load_cast_tensor(
                source,
                &format!("model.llm.attn_res.mlp_queries.{l}"),
                DType::F32,
                backend.as_ref(),
            )?;
            let mlp_res_query = if mlp_q.shape.rank() == 1 {
                mlp_q.view_reshape(&[1, h])?
            } else {
                mlp_q
            };

            let attn_norm = if is_sliding {
                Inkling2AttnNormWeights::Sliding(load_cast_tensor(
                    source,
                    &format!("{lp}.attn_norm.weight"),
                    dt,
                    backend.as_ref(),
                )?)
            } else {
                Inkling2AttnNormWeights::Full {
                    q_norm: load_cast_tensor(
                        source,
                        &format!("{lp}.q_input_norm.weight"),
                        dt,
                        backend.as_ref(),
                    )?,
                    k_norm: load_cast_tensor(
                        source,
                        &format!("{lp}.k_input_norm.weight"),
                        dt,
                        backend.as_ref(),
                    )?,
                    v_norm: load_cast_tensor(
                        source,
                        &format!("{lp}.v_input_norm.weight"),
                        dt,
                        backend.as_ref(),
                    )?,
                }
            };
            let mlp_norm = load_cast_tensor(source, &format!("{lp}.mlp_norm.weight"), dt, backend.as_ref())?;

            let wq_du = load_cast_tensor(source, &format!("{lp}.attn.wq_du.weight"), dt, backend.as_ref())?;
            let wk_dv = load_cast_tensor(source, &format!("{lp}.attn.wk_dv.weight"), dt, backend.as_ref())?;
            let wv_dv = load_cast_tensor(source, &format!("{lp}.attn.wv_dv.weight"), dt, backend.as_ref())?;
            let wo_ud = load_cast_tensor(source, &format!("{lp}.attn.wo_ud.weight"), dt, backend.as_ref())?;
            let gate_attn = load_cast_tensor(source, &format!("{lp}.attn.gate_attn.weight"), dt, backend.as_ref())?;
            let attn_sink_proj = load_cast_tensor(source, &format!("{lp}.attn.attn_sink_proj.weight"), dt, backend.as_ref())?;
            let wr_du = load_cast_tensor(source, &format!("{lp}.attn.wr_du.weight"), dt, backend.as_ref())?;
            let wqgrs = concat_rows(backend.as_ref(), &[wq_du, gate_attn, wr_du, attn_sink_proj], h)?;
            let wkv = concat_rows(backend.as_ref(), &[wk_dv, wv_dv], h)?;
            let rel_logits_proj_t = load_cast_2d_transpose_f32(
                source,
                &format!("{lp}.attn.rel_logits_proj.proj"),
                backend.as_ref(),
            )?;
            let q_l2_clip_scale = source.load_tensor(&format!("{lp}.attn.q_l2_clip.scale"), backend.as_ref())?;
            let rel_l2_clip_scale = source.load_tensor(&format!("{lp}.attn.rel_l2_clip.scale"), backend.as_ref())?;

            let (k_sconv, v_sconv) = if is_sliding {
                (
                    Inkling2ShortConvWeights::Static {
                        weight: load_squeezed_conv1d_weight(
                            source,
                            &format!("{lp}.attn.k_sconv.weight"),
                            kv_dim,
                            k_sz,
                            backend.as_ref(),
                        )?,
                    },
                    Inkling2ShortConvWeights::Static {
                        weight: load_squeezed_conv1d_weight(
                            source,
                            &format!("{lp}.attn.v_sconv.weight"),
                            kv_dim,
                            k_sz,
                            backend.as_ref(),
                        )?,
                    },
                )
            } else {
                (
                    Inkling2ShortConvWeights::Dynamic {
                        static_w: load_cast_tensor(
                            source,
                            &format!("{lp}.attn.k_sconv.static_w"),
                            DType::F32,
                            backend.as_ref(),
                        )?,
                        weight_proj: load_cast_tensor(
                            source,
                            &format!("{lp}.attn.k_sconv.weight_proj"),
                            dt,
                            backend.as_ref(),
                        )?,
                    },
                    Inkling2ShortConvWeights::Dynamic {
                        static_w: load_cast_tensor(
                            source,
                            &format!("{lp}.attn.v_sconv.static_w"),
                            DType::F32,
                            backend.as_ref(),
                        )?,
                        weight_proj: load_cast_tensor(
                            source,
                            &format!("{lp}.attn.v_sconv.weight_proj"),
                            dt,
                            backend.as_ref(),
                        )?,
                    },
                )
            };
            let attn_sconv = load_squeezed_conv1d_weight(
                source,
                &format!("{lp}.attn_sconv.weight"),
                h,
                k_sz,
                backend.as_ref(),
            )?;
            let mlp_sconv = load_squeezed_conv1d_weight(
                source,
                &format!("{lp}.mlp_sconv.weight"),
                h,
                k_sz,
                backend.as_ref(),
            )?;

            let gate_weight =
                load_cast_tensor(source, &format!("{lp}.mlp.gate.weight"), DType::F32, backend.as_ref())?;
            let gate_bias =
                load_cast_tensor(source, &format!("{lp}.mlp.gate.bias"), DType::F32, backend.as_ref())?;

            let experts = if source.contains(&format!("{lp}.mlp.experts.w13_weight_amax")) {
                let w13_qdata = source.load_tensor(&format!("{lp}.mlp.experts.w13_weight"), backend.as_ref())?;
                let w13_scales = source.load_tensor(&format!("{lp}.mlp.experts.w13_weight_scale"), backend.as_ref())?;
                let w13_amax = load_cast_tensor(source, &format!("{lp}.mlp.experts.w13_weight_amax"), DType::F32, backend.as_ref())?;
                let w13_den = load_cast_tensor(source, &format!("{lp}.mlp.experts.w13_weight_outer_scale_denominator"), DType::F32, backend.as_ref())?;
                let w13_amax_b = backend.copy_to_host(&w13_amax)?;
                let w13_den_b = backend.copy_to_host(&w13_den)?;
                let den13 = bytemuck::cast_slice::<u8, f32>(&w13_den_b)[0];
                let es13: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&w13_amax_b)
                    .iter()
                    .map(|&a| a / den13)
                    .collect();
                let w13_expert_scales = backend.from_host_bytes(
                    bytemuck::cast_slice(&es13),
                    Shape::new(&[es13.len()])?,
                    DType::F32,
                )?;

                let w2_qdata = source.load_tensor(&format!("{lp}.mlp.experts.w2_weight"), backend.as_ref())?;
                let w2_scales = source.load_tensor(&format!("{lp}.mlp.experts.w2_weight_scale"), backend.as_ref())?;
                let w2_amax = load_cast_tensor(source, &format!("{lp}.mlp.experts.w2_weight_amax"), DType::F32, backend.as_ref())?;
                let w2_den = load_cast_tensor(source, &format!("{lp}.mlp.experts.w2_weight_outer_scale_denominator"), DType::F32, backend.as_ref())?;
                let w2_amax_b = backend.copy_to_host(&w2_amax)?;
                let w2_den_b = backend.copy_to_host(&w2_den)?;
                let den2 = bytemuck::cast_slice::<u8, f32>(&w2_den_b)[0];
                let es2: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&w2_amax_b)
                    .iter()
                    .map(|&a| a / den2)
                    .collect();
                let w2_expert_scales = backend.from_host_bytes(
                    bytemuck::cast_slice(&es2),
                    Shape::new(&[es2.len()])?,
                    DType::F32,
                )?;

                build_nvfp4_experts(
                    backend.as_ref(),
                    w13_qdata,
                    w13_scales,
                    w13_expert_scales,
                    w2_qdata,
                    w2_scales,
                    w2_expert_scales,
                )?
            } else {
                Inkling2ExpertsWeights::MxFp8 {
                    w13_fp8: source.load_tensor(&format!("{lp}.mlp.experts.w13_weight"), backend.as_ref())?,
                    w13_scales: source.load_tensor(&format!("{lp}.mlp.experts.w13_weight_scale"), backend.as_ref())?,
                    w2_fp8: source.load_tensor(&format!("{lp}.mlp.experts.w2_weight"), backend.as_ref())?,
                    w2_scales: source.load_tensor(&format!("{lp}.mlp.experts.w2_weight_scale"), backend.as_ref())?,
                }
            };

            let controllers = if l >= icfg.loop_start && l < icfg.loop_end {
                Some(Inkling2LayerControllers {
                    q_gate: load_gate(&lp, "attn")?,
                    k_gate: load_gate(&lp, "k")?,
                    v_gate: load_gate(&lp, "v")?,
                    mlp_gate: load_gate(&lp, "mlp")?,
                })
            } else {
                None
            };

            layers.push(Inkling2LayerWeights {
                layer_idx: l,
                is_sliding,
                is_block_boundary: l % icfg.n_layers_per_attn_res_block.max(1) == 0,
                num_heads,
                num_kv_heads,
                head_dim,
                attn_res_query,
                mlp_res_query,
                attn_norm,
                mlp_norm,
                wqgrs,
                wkv,
                wo_ud,
                rel_logits_proj_t,
                q_l2_clip_scale,
                rel_l2_clip_scale,
                k_sconv,
                v_sconv,
                attn_sconv,
                mlp_sconv,
                gate_weight,
                gate_bias,
                experts,
                controllers,
            });
            backend.end_step_and_sync()?;
        }

        let conv_pool = Mutex::new(Inkling2ConvPool::new(
            &config,
            &icfg,
            DEFAULT_CONV_MAX_SLOTS,
            backend.as_ref(),
        )?);

        Ok(Self {
            config,
            icfg,
            backend,
            embed_tokens,
            embed_norm,
            layers,
            message_queries,
            final_res_query,
            final_norm,
            lm_head,
            conv_pool,
            scratch: Mutex::new(None),
        })
    }

    pub fn from_synthetic(
        config: ModelConfig,
        backend: Arc<dyn ComputeBackend>,
        seed: u64,
    ) -> Result<Self> {
        let icfg = config
            .inkling2
            .clone()
            .ok_or_else(|| RinferError::ConfigError("missing Inkling2LoopConfig".into()))?;
        let dt = config.compute_dtype;
        let h = config.hidden_size;
        let k_sz = icfg.sconv_kernel_size;
        let n_e = config.num_experts;
        let inter = config.moe_intermediate_size.unwrap_or(config.intermediate_size);

        let mut rng_state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_f32 = |scale: f32| -> f32 {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            let u = ((rng_state >> 40) as f32) / 16777216.0;
            (u * 2.0 - 1.0) * scale
        };

        let make_tensor = |dims: &[usize], target_dt: DType, scale: f32, rng: &mut dyn FnMut(f32) -> f32| -> Result<Tensor> {
            let n: usize = dims.iter().product();
            let mut bytes = vec![0u8; n * target_dt.size_bytes()];
            for i in 0..n {
                write_f32_elem(&mut bytes, i, target_dt, rng(scale));
            }
            backend.from_host_bytes(&bytes, Shape::new(dims)?, target_dt)
        };
        let make_norm = |len: usize, target_dt: DType| -> Result<Tensor> {
            let mut bytes = vec![0u8; len * target_dt.size_bytes()];
            for i in 0..len {
                write_f32_elem(&mut bytes, i, target_dt, 1.0);
            }
            backend.from_host_bytes(&bytes, Shape::new(&[len])?, target_dt)
        };
        let make_u8_nibble = |dims: &[usize], rng: &mut dyn FnMut(f32) -> f32| -> Result<Tensor> {
            let n: usize = dims.iter().product();
            let mut v = vec![0u8; n];
            for item in &mut v {
                let lo = ((rng(1.0) * 7.5 + 8.0) as u8) & 0x0F;
                let hi = ((rng(1.0) * 7.5 + 8.0) as u8) & 0x0F;
                *item = lo | (hi << 4);
            }
            backend.from_host_bytes(&v, Shape::new(dims)?, DType::U8)
        };
        let make_f8_scales = |dims: &[usize], rng: &mut dyn FnMut(f32) -> f32| -> Result<Tensor> {
            let n: usize = dims.iter().product();
            let mut bytes = vec![0u8; n];
            for i in 0..n {
                let val = 0.05 + rng(0.04).abs();
                write_f32_elem(&mut bytes, i, DType::F8E4M3, val);
            }
            backend.from_host_bytes(&bytes, Shape::new(dims)?, DType::F8E4M3)
        };
        let make_mxfp8 = |dims: &[usize], rng: &mut dyn FnMut(f32) -> f32| -> Result<Tensor> {
            let n: usize = dims.iter().product();
            let mut bytes = vec![0u8; n];
            for i in 0..n {
                write_f32_elem(&mut bytes, i, DType::F8E4M3, rng(0.5));
            }
            backend.from_host_bytes(&bytes, Shape::new(dims)?, DType::F8E4M3)
        };
        let make_e8m0 = |dims: &[usize]| -> Result<Tensor> {
            let n: usize = dims.iter().product();
            backend.from_host_bytes(&vec![125u8; n], Shape::new(dims)?, DType::U8)
        };

        let embed_tokens = make_tensor(&[icfg.padded_vocab_size, h], dt, 0.25, &mut next_f32)?;
        let embed_norm = make_norm(h, dt)?;
        let final_norm = make_norm(h, dt)?;
        let lm_head = make_tensor(&[icfg.unpadded_vocab_size, h], dt, 0.2, &mut next_f32)?;
        let final_res_query = make_tensor(&[1, h], DType::F32, 0.1, &mut next_f32)?;

        let num_loop_layers = icfg.loop_end.saturating_sub(icfg.loop_start);
        let mut message_queries = Vec::with_capacity(num_loop_layers);
        for _ in 0..num_loop_layers {
            message_queries.push(make_tensor(&[4, h], DType::F32, 0.1, &mut next_f32)?);
        }

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let switch_mxfp8_at = (config.num_hidden_layers * 2) / 3;
        for l in 0..config.num_hidden_layers {
            let is_sliding = icfg.local_layer_ids.contains(&l);
            let num_heads = if is_sliding {
                icfg.swa_num_attention_heads
            } else {
                config.num_attention_heads
            };
            let num_kv_heads = if is_sliding {
                icfg.swa_num_key_value_heads
            } else {
                config.num_key_value_heads
            };
            let head_dim = if is_sliding {
                icfg.swa_head_dim
            } else {
                config.head_dim
            };
            let q_dim = num_heads * head_dim;
            let kv_dim = num_kv_heads * head_dim;

            let attn_res_query = if l == 0 {
                None
            } else if is_sliding {
                Some(make_tensor(&[1, h], DType::F32, 0.1, &mut next_f32)?)
            } else {
                Some(make_tensor(&[3, h], DType::F32, 0.1, &mut next_f32)?)
            };
            let mlp_res_query = make_tensor(&[1, h], DType::F32, 0.1, &mut next_f32)?;
            let attn_norm = if is_sliding {
                Inkling2AttnNormWeights::Sliding(make_norm(h, dt)?)
            } else {
                Inkling2AttnNormWeights::Full {
                    q_norm: make_norm(h, dt)?,
                    k_norm: make_norm(h, dt)?,
                    v_norm: make_norm(h, dt)?,
                }
            };
            let mlp_norm = make_norm(h, dt)?;
            let wq_du = make_tensor(&[q_dim, h], dt, 0.12, &mut next_f32)?;
            let wk_dv = make_tensor(&[kv_dim, h], dt, 0.12, &mut next_f32)?;
            let wv_dv = make_tensor(&[kv_dim, h], dt, 0.12, &mut next_f32)?;
            let wo_ud = make_tensor(&[h, q_dim], dt, 0.12, &mut next_f32)?;
            let gate_attn = make_tensor(&[q_dim, h], dt, 0.1, &mut next_f32)?;
            let attn_sink_proj = make_tensor(&[num_heads, h], dt, 0.1, &mut next_f32)?;
            let wr_du = make_tensor(&[num_heads * icfg.d_rel, h], dt, 0.1, &mut next_f32)?;
            let wqgrs = concat_rows(backend.as_ref(), &[wq_du, gate_attn, wr_du, attn_sink_proj], h)?;
            let wkv = concat_rows(backend.as_ref(), &[wk_dv, wv_dv], h)?;
            let rel_logits_proj_t =
                make_tensor(&[icfg.rel_extent, icfg.d_rel], DType::F32, 0.1, &mut next_f32)?;
            let q_l2_clip_scale = make_tensor(&[num_heads, head_dim], dt, 0.5, &mut next_f32)?;
            let rel_l2_clip_scale = make_tensor(&[num_heads, icfg.d_rel], dt, 0.5, &mut next_f32)?;

            let (k_sconv, v_sconv) = if is_sliding {
                (
                    Inkling2ShortConvWeights::Static {
                        weight: make_tensor(&[kv_dim, k_sz], DType::F32, 0.2, &mut next_f32)?,
                    },
                    Inkling2ShortConvWeights::Static {
                        weight: make_tensor(&[kv_dim, k_sz], DType::F32, 0.2, &mut next_f32)?,
                    },
                )
            } else {
                (
                    Inkling2ShortConvWeights::Dynamic {
                        static_w: make_tensor(&[k_sz, kv_dim], DType::F32, 0.2, &mut next_f32)?,
                        weight_proj: make_tensor(&[num_kv_heads * k_sz, h], dt, 0.1, &mut next_f32)?,
                    },
                    Inkling2ShortConvWeights::Dynamic {
                        static_w: make_tensor(&[k_sz, kv_dim], DType::F32, 0.2, &mut next_f32)?,
                        weight_proj: make_tensor(&[num_kv_heads * k_sz, h], dt, 0.1, &mut next_f32)?,
                    },
                )
            };
            let attn_sconv = make_tensor(&[h, k_sz], DType::F32, 0.2, &mut next_f32)?;
            let mlp_sconv = make_tensor(&[h, k_sz], DType::F32, 0.2, &mut next_f32)?;
            let gate_weight = make_tensor(&[n_e, h], DType::F32, 0.15, &mut next_f32)?;
            let gate_bias = make_tensor(&[n_e], DType::F32, 0.05, &mut next_f32)?;

            let experts = if l < switch_mxfp8_at {
                build_nvfp4_experts(
                    backend.as_ref(),
                    make_u8_nibble(&[n_e, 2 * inter, h / 2], &mut next_f32)?,
                    make_f8_scales(&[n_e, 2 * inter, h / 16], &mut next_f32)?,
                    make_tensor(&[n_e], DType::F32, 0.25, &mut next_f32)?,
                    make_u8_nibble(&[n_e, h, inter / 2], &mut next_f32)?,
                    make_f8_scales(&[n_e, h, inter / 16], &mut next_f32)?,
                    make_tensor(&[n_e], DType::F32, 0.25, &mut next_f32)?,
                )?
            } else {
                Inkling2ExpertsWeights::MxFp8 {
                    w13_fp8: make_mxfp8(&[n_e, 2 * inter, h], &mut next_f32)?,
                    w13_scales: make_e8m0(&[n_e, 2 * inter, h / 32])?,
                    w2_fp8: make_mxfp8(&[n_e, h, inter], &mut next_f32)?,
                    w2_scales: make_e8m0(&[n_e, h, inter / 32])?,
                }
            };

            let controllers = if l >= icfg.loop_start && l < icfg.loop_end {
                let mut make_gate = || -> Result<Inkling2MessageGateWeights> {
                    Ok(Inkling2MessageGateWeights {
                        down_weight: make_tensor(&[icfg.loop_gate_rank, 2 * h], dt, 0.08, &mut next_f32)?,
                        forget_weight: make_tensor(&[h, icfg.loop_gate_rank], dt, 0.08, &mut next_f32)?,
                        gain_weight: make_tensor(&[h, icfg.loop_gate_rank], dt, 0.08, &mut next_f32)?,
                    })
                };
                Some(Inkling2LayerControllers {
                    q_gate: make_gate()?,
                    k_gate: make_gate()?,
                    v_gate: make_gate()?,
                    mlp_gate: make_gate()?,
                })
            } else {
                None
            };

            layers.push(Inkling2LayerWeights {
                layer_idx: l,
                is_sliding,
                is_block_boundary: l % icfg.n_layers_per_attn_res_block.max(1) == 0,
                num_heads,
                num_kv_heads,
                head_dim,
                attn_res_query,
                mlp_res_query,
                attn_norm,
                mlp_norm,
                wqgrs,
                wkv,
                wo_ud,
                rel_logits_proj_t,
                q_l2_clip_scale,
                rel_l2_clip_scale,
                k_sconv,
                v_sconv,
                attn_sconv,
                mlp_sconv,
                gate_weight,
                gate_bias,
                experts,
                controllers,
            });
            backend.end_step_and_sync()?;
        }

        let conv_pool = Mutex::new(Inkling2ConvPool::new(
            &config,
            &icfg,
            16,
            backend.as_ref(),
        )?);

        Ok(Self {
            config,
            icfg,
            backend,
            embed_tokens,
            embed_norm,
            layers,
            message_queries,
            final_res_query,
            final_norm,
            lm_head,
            conv_pool,
            scratch: Mutex::new(None),
        })
    }

    pub fn kv_layer_specs_with_mode(&self, _kv_mode: rinfer_core::KvCacheMode) -> Vec<KvLayerSpec> {
        let total = self.config.logical_num_layers();
        let num_kv_heads = self.icfg.swa_num_key_value_heads;
        let head_dim = self.icfg.swa_head_dim;
        vec![
            KvLayerSpec::Standard {
                num_kv_heads,
                head_dim,
            };
            total
        ]
    }

    pub fn free_conv_slot(&self, seq_id: u64) {
        if let Ok(mut pool) = self.conv_pool.lock() {
            pool.free_slot(seq_id);
        }
    }

    fn view_prefix_2d(buf: &Tensor, rows: usize, cols: usize) -> Result<Tensor> {
        let total = rows * cols;
        buf.view_reshape(&[buf.numel()])?
            .slice_outer(0, total)?
            .view_reshape(&[rows, cols])
    }

    #[inline]
    fn log_graph_capture_once(phase: &str, d_seqs: usize, cap_t: usize, gk: u64) {
        static LOGGED_BEGIN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        static LOGGED_END: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let flag = if phase == "begin" { &LOGGED_BEGIN } else { &LOGGED_END };
        if !flag.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[ink2] CUDA graph {phase} (d_seqs={d_seqs}, cap_t={cap_t}, key=0x{gk:016x})");
        }
    }

    #[inline]
    fn prof_mark(
        prof: &mut Option<Ink2Profiler>,
        b: &dyn ComputeBackend,
        stage: Ink2Stage,
    ) -> Result<()> {
        if let Some(p) = prof.as_mut() {
            p.mark(b, stage)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        layer: &Inkling2LayerWeights,
        cache_layer_idx: usize,
        sp: &mut Inkling2Scratchpad,
        conv_pool: &mut Inkling2ConvPool,
        kv_pool: &mut KvBlockPool,
        t: usize,
        p_toks: usize,
        p_seqs: usize,
        d_seqs: usize,
        num_blocks: usize,
        block_count: usize,
        has_msg: bool,
        positions_t: &Tensor,
        slot_mapping_t: &Tensor,
        p_qsl_t: Option<&Tensor>,
        p_sl_t: Option<&Tensor>,
        p_bt_t: Option<&Tensor>,
        p_cslots_t: Option<&Tensor>,
        d_bt_t: Option<&Tensor>,
        d_ctx_t: Option<&Tensor>,
        d_cslots_t: Option<&Tensor>,
        prof: &mut Option<Ink2Profiler>,
    ) -> Result<()> {
        let b = self.backend.as_ref();
        let h = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let k_sz = self.icfg.sconv_kernel_size;
        let n_e = self.config.num_experts;
        let top_k = self.config.num_experts_per_tok;

        let hidden_t = sp.hidden.slice_outer(0, t)?;
        let mut block_res_t = sp.block_residual.slice_outer(0, t)?;
        b.copy_tensor(&hidden_t, &mut block_res_t)?;

        let mut block_slices: Vec<Tensor> = Vec::with_capacity(block_count + 2);
        for bi in 0..block_count {
            block_slices.push(sp.block_states[bi].slice_outer(0, t)?);
        }

        let msg_4_t = sp.msg_out_4.slice_outer(0, 4 * t)?.view_reshape(&[4, t, h])?;
        let msg_q = if has_msg { Some(msg_4_t.slice_outer(0, 1)?.view_reshape(&[t, h])?) } else { None };
        let msg_k = if has_msg { Some(msg_4_t.slice_outer(1, 2)?.view_reshape(&[t, h])?) } else { None };
        let msg_v = if has_msg { Some(msg_4_t.slice_outer(2, 3)?.view_reshape(&[t, h])?) } else { None };
        let msg_m = if has_msg { Some(msg_4_t.slice_outer(3, 4)?.view_reshape(&[t, h])?) } else { None };

        let mut q_in_t = sp.q_in.slice_outer(0, t)?;
        let mut k_in_t = sp.k_in.slice_outer(0, t)?;
        let mut v_in_t = sp.v_in.slice_outer(0, t)?;

        if layer.is_sliding {
            let norm_w = match &layer.attn_norm {
                Inkling2AttnNormWeights::Sliding(w) => w,
                _ => unreachable!(),
            };
            let ctrls_opt = layer.controllers.as_ref().filter(|_| has_msg);
            if let Some(ctrls) = ctrls_opt {
                let mut states: Vec<&Tensor> = block_slices.iter().collect();
                states.push(&hidden_t);
                let q_opt = layer.attn_res_query.as_ref();
                let in_states: &[&Tensor] = if q_opt.is_some() { &states } else { &[&hidden_t] };
                b.inkling2_attn_res_msg_gate_rmsnorm(
                    in_states,
                    q_opt,
                    q_opt.is_some(),
                    &[msg_q.as_ref().unwrap(), msg_k.as_ref().unwrap(), msg_v.as_ref().unwrap()],
                    &[&ctrls.q_gate.down_weight, &ctrls.k_gate.down_weight, &ctrls.v_gate.down_weight],
                    &[&ctrls.q_gate.forget_weight, &ctrls.k_gate.forget_weight, &ctrls.v_gate.forget_weight],
                    &[&ctrls.q_gate.gain_weight, &ctrls.k_gate.gain_weight, &ctrls.v_gate.gain_weight],
                    &[norm_w, norm_w, norm_w],
                    eps,
                    &mut [&mut q_in_t, &mut k_in_t, &mut v_in_t],
                )?;
            } else if let Some(ref aq) = layer.attn_res_query {
                let mut states: Vec<&Tensor> = block_slices.iter().collect();
                states.push(&hidden_t);
                b.inkling2_attn_res_mix_rmsnorm(
                    &states,
                    aq,
                    &[norm_w],
                    eps,
                    &mut [&mut q_in_t],
                )?;
            } else {
                let mut res_view = sp.q_gate_f32.slice_outer(0, t)?;
                b.cast_dtype(&hidden_t, &mut res_view)?;
                b.rmsnorm(&res_view, norm_w, eps, 0.0, &mut q_in_t)?;
            }
        } else {
            let (qn, kn, vn) = match &layer.attn_norm {
                Inkling2AttnNormWeights::Full { q_norm, k_norm, v_norm } => (q_norm, k_norm, v_norm),
                _ => unreachable!(),
            };
            let ctrls_opt = layer.controllers.as_ref().filter(|_| has_msg);
            if let Some(ctrls) = ctrls_opt {
                let mut states: Vec<&Tensor> = block_slices.iter().collect();
                states.push(&hidden_t);
                let q_opt = layer.attn_res_query.as_ref();
                let in_states: &[&Tensor] = if q_opt.is_some() { &states } else { &[&hidden_t] };
                b.inkling2_attn_res_msg_gate_rmsnorm(
                    in_states,
                    q_opt,
                    false,
                    &[msg_q.as_ref().unwrap(), msg_k.as_ref().unwrap(), msg_v.as_ref().unwrap()],
                    &[&ctrls.q_gate.down_weight, &ctrls.k_gate.down_weight, &ctrls.v_gate.down_weight],
                    &[&ctrls.q_gate.forget_weight, &ctrls.k_gate.forget_weight, &ctrls.v_gate.forget_weight],
                    &[&ctrls.q_gate.gain_weight, &ctrls.k_gate.gain_weight, &ctrls.v_gate.gain_weight],
                    &[qn, kn, vn],
                    eps,
                    &mut [&mut q_in_t, &mut k_in_t, &mut v_in_t],
                )?;
            } else if let Some(ref aq) = layer.attn_res_query {
                let mut states: Vec<&Tensor> = block_slices.iter().collect();
                states.push(&hidden_t);
                b.inkling2_attn_res_mix_rmsnorm(
                    &states,
                    aq,
                    &[qn, kn, vn],
                    eps,
                    &mut [&mut q_in_t, &mut k_in_t, &mut v_in_t],
                )?;
            } else {
                let mut f0 = sp.q_res_dt.slice_outer(0, t)?;
                let mut f1 = sp.k_res_dt.slice_outer(0, t)?;
                let mut f2 = sp.v_res_dt.slice_outer(0, t)?;
                b.copy_tensor(&hidden_t, &mut f0)?;
                b.copy_tensor(&hidden_t, &mut f1)?;
                b.copy_tensor(&hidden_t, &mut f2)?;
                b.rmsnorm(&f0, qn, eps, 0.0, &mut q_in_t)?;
                b.rmsnorm(&f1, kn, eps, 0.0, &mut k_in_t)?;
                b.rmsnorm(&f2, vn, eps, 0.0, &mut v_in_t)?;
            }
        }
        Self::prof_mark(prof, b, Ink2Stage::AttnRes)?;

        // Fused Q + gate_attn + rel_states + sinks projection, split + L2 clip
        let q_dim = layer.num_heads * layer.head_dim;
        let kv_dim = layer.num_kv_heads * layer.head_dim;
        let qgrs_dim = 2 * q_dim + layer.num_heads * self.icfg.d_rel + layer.num_heads;
        let mut qgrs_t = Self::view_prefix_2d(&sp.qgrs_out, t, qgrs_dim)?;
        b.matmul(&q_in_t, &layer.wqgrs, &mut qgrs_t)?;
        let mut q_proj_t = Self::view_prefix_2d(&sp.q_proj, t, q_dim)?;
        let mut gate_proj_t = Self::view_prefix_2d(&sp.gate_proj, t, q_dim)?;
        let mut rel_t = Self::view_prefix_2d(&sp.rel_states, t, layer.num_heads * self.icfg.d_rel)?;
        let mut sinks_t = Self::view_prefix_2d(&sp.sinks, t, layer.num_heads)?;
        b.inkling2_split_qgrs_l2_clip(
            &qgrs_t,
            &layer.q_l2_clip_scale,
            &layer.rel_l2_clip_scale,
            if !layer.is_sliding { Some(positions_t) } else { None },
            layer.num_heads,
            layer.head_dim,
            self.icfg.d_rel,
            self.icfg.qk_l2_clip_threshold,
            self.icfg.rel_l2_clip_threshold,
            self.icfg.log_scaling_alpha,
            self.icfg.log_scaling_n_floor,
            &mut q_proj_t,
            &mut gate_proj_t,
            &mut rel_t,
            &mut sinks_t,
        )?;
        let q_heads_t = q_proj_t.view_reshape(&[t, layer.num_heads, layer.head_dim])?;
        let rel_heads = rel_t.view_reshape(&[t, layer.num_heads, self.icfg.d_rel])?;

        // K & V projections (fused matmul + split on sliding non-message; separate sliced weights on full/message)
        let mut k_proj_t = Self::view_prefix_2d(&sp.k_proj, t, kv_dim)?;
        let mut v_proj_t = Self::view_prefix_2d(&sp.v_proj, t, kv_dim)?;
        let (k_in_eff, v_in_eff) = if layer.is_sliding && !has_msg {
            let mut kv_out_t = Self::view_prefix_2d(&sp.kv_out, t, 2 * kv_dim)?;
            b.matmul(&q_in_t, &layer.wkv, &mut kv_out_t)?;
            b.split_qgate_kv(
                &kv_out_t,
                0,
                1,
                kv_dim,
                &mut sp.attn_out,
                &mut sp.o_proj,
                Some(&mut k_proj_t),
                Some(&mut v_proj_t),
            )?;
            (&q_in_t, &q_in_t)
        } else {
            let wk = layer.wkv.slice_outer(0, kv_dim)?;
            let wv = layer.wkv.slice_outer(kv_dim, 2 * kv_dim)?;
            b.matmul(&k_in_t, &wk, &mut k_proj_t)?;
            b.matmul(&v_in_t, &wv, &mut v_proj_t)?;
            (&k_in_t, &v_in_t)
        };
        Self::prof_mark(prof, b, Ink2Stage::WqgrsWkv)?;
        let (k_dw_full, k_sw_ref) = match &layer.k_sconv {
            Inkling2ShortConvWeights::Static { weight } => (None, weight),
            Inkling2ShortConvWeights::Dynamic { static_w, weight_proj } => {
                let mut dw = Self::view_prefix_2d(&sp.dyn_k_w, t, layer.num_kv_heads * k_sz)?;
                b.matmul(k_in_eff, weight_proj, &mut dw)?;
                (Some(dw.view_reshape(&[t, layer.num_kv_heads, k_sz])?), static_w)
            }
        };
        let (v_dw_full, v_sw_ref) = match &layer.v_sconv {
            Inkling2ShortConvWeights::Static { weight } => (None, weight),
            Inkling2ShortConvWeights::Dynamic { static_w, weight_proj } => {
                let mut dw = Self::view_prefix_2d(&sp.dyn_v_w, t, layer.num_kv_heads * k_sz)?;
                b.matmul(v_in_eff, weight_proj, &mut dw)?;
                (Some(dw.view_reshape(&[t, layer.num_kv_heads, k_sz])?), static_w)
            }
        };
        if p_toks > 0 {
            let px_k = k_proj_t.slice_outer(0, p_toks)?;
            let px_v = v_proj_t.slice_outer(0, p_toks)?;
            let mut k_conv_p = Self::view_prefix_2d(&sp.k_conv, p_toks, kv_dim)?;
            let mut v_conv_p = Self::view_prefix_2d(&sp.v_conv, p_toks, kv_dim)?;
            if let Some(ref kdw) = k_dw_full {
                let pkdw = kdw.slice_outer(0, p_toks)?;
                b.inkling2_sconv_dynamic(
                    &px_k,
                    k_sw_ref,
                    &pkdw,
                    &mut conv_pool.k_pools[cache_layer_idx],
                    p_cslots_t.unwrap(),
                    Some(p_qsl_t.unwrap()),
                    p_seqs,
                    layer.num_kv_heads,
                    k_sz,
                    &mut k_conv_p,
                )?;
            } else {
                b.inkling2_sconv_static(
                    &px_k,
                    k_sw_ref,
                    &mut conv_pool.k_pools[cache_layer_idx],
                    p_cslots_t.unwrap(),
                    Some(p_qsl_t.unwrap()),
                    p_seqs,
                    k_sz,
                    &mut k_conv_p,
                )?;
            }
            if let Some(ref vdw) = v_dw_full {
                let pvdw = vdw.slice_outer(0, p_toks)?;
                b.inkling2_sconv_dynamic(
                    &px_v,
                    v_sw_ref,
                    &pvdw,
                    &mut conv_pool.v_pools[cache_layer_idx],
                    p_cslots_t.unwrap(),
                    Some(p_qsl_t.unwrap()),
                    p_seqs,
                    layer.num_kv_heads,
                    k_sz,
                    &mut v_conv_p,
                )?;
            } else {
                b.inkling2_sconv_static(
                    &px_v,
                    v_sw_ref,
                    &mut conv_pool.v_pools[cache_layer_idx],
                    p_cslots_t.unwrap(),
                    Some(p_qsl_t.unwrap()),
                    p_seqs,
                    k_sz,
                    &mut v_conv_p,
                )?;
            }
            let pk_h = k_conv_p.view_reshape(&[p_toks, layer.num_kv_heads, layer.head_dim])?;
            let pv_h = v_conv_p.view_reshape(&[p_toks, layer.num_kv_heads, layer.head_dim])?;
            let p_slot_map = slot_mapping_t.slice_outer(0, p_toks)?;
            b.inkling2_kv_norm_and_cache(
                &pk_h,
                &pv_h,
                &mut kv_pool.k_caches[cache_layer_idx],
                &mut kv_pool.v_caches[cache_layer_idx],
                &p_slot_map,
                self.icfg.qk_l2_clip_threshold,
                eps,
                None,
            )?;
        }
        if d_seqs > 0 {
            let dk_proj = k_proj_t.slice_outer(p_toks, t)?;
            let dv_proj = v_proj_t.slice_outer(p_toks, t)?;
            let k_dw_dec = match k_dw_full {
                Some(ref dw) => Some(dw.slice_outer(p_toks, t)?),
                None => None,
            };
            let v_dw_dec = match v_dw_full {
                Some(ref dw) => Some(dw.slice_outer(p_toks, t)?),
                None => None,
            };
            let d_slot_map = slot_mapping_t.slice_outer(p_toks, t)?;
            b.inkling2_kv_sconv_norm_cache(
                &dk_proj,
                &dv_proj,
                k_sw_ref,
                k_dw_dec.as_ref(),
                v_sw_ref,
                v_dw_dec.as_ref(),
                &mut conv_pool.k_pools[cache_layer_idx],
                &mut conv_pool.v_pools[cache_layer_idx],
                d_cslots_t.unwrap(),
                &mut kv_pool.k_caches[cache_layer_idx],
                &mut kv_pool.v_caches[cache_layer_idx],
                &d_slot_map,
                layer.num_kv_heads,
                layer.head_dim,
                k_sz,
                self.icfg.qk_l2_clip_threshold,
                eps,
                None,
            )?;
        }
        Self::prof_mark(prof, b, Ink2Stage::KvCache)?;

        // Attention
        let attn_out_t = Self::view_prefix_2d(&sp.attn_out, t, q_dim)?;
        let attn_heads_t = attn_out_t.view_reshape(&[t, layer.num_heads, layer.head_dim])?;
        let sw = if layer.is_sliding {
            Some(self.icfg.sliding_window_size)
        } else {
            None
        };
        let scale = (layer.head_dim as f32).sqrt().recip();
        if p_toks > 0 {
            let pq = q_heads_t.slice_outer(0, p_toks)?;
            let pr = rel_heads.slice_outer(0, p_toks)?;
            let ps = sinks_t.slice_outer(0, p_toks)?;
            let p_gate = gate_proj_t.slice_outer(0, p_toks)?;
            let mut po = attn_heads_t.slice_outer(0, p_toks)?;
            b.inkling2_paged_attention_prefill(
                &pq,
                &kv_pool.k_caches[cache_layer_idx],
                &kv_pool.v_caches[cache_layer_idx],
                p_bt_t.unwrap(),
                p_qsl_t.unwrap(),
                p_sl_t.unwrap(),
                &pr,
                &layer.rel_logits_proj_t,
                &ps,
                scale,
                sw,
                None,
                Some(&p_gate),
                &mut po,
            )?;
        }
        if d_seqs > 0 {
            let dq = q_heads_t.slice_outer(p_toks, t)?;
            let dr = rel_heads.slice_outer(p_toks, t)?;
            let ds = sinks_t.slice_outer(p_toks, t)?;
            let d_gate = gate_proj_t.slice_outer(p_toks, t)?;
            let mut do_t = attn_heads_t.slice_outer(p_toks, t)?;
            b.inkling2_paged_attention_decode(
                &dq,
                &kv_pool.k_caches[cache_layer_idx],
                &kv_pool.v_caches[cache_layer_idx],
                d_bt_t.unwrap(),
                d_ctx_t.unwrap(),
                &dr,
                &layer.rel_logits_proj_t,
                &ds,
                scale,
                sw,
                None,
                Some(&d_gate),
                &mut do_t,
            )?;
        }
        Self::prof_mark(prof, b, Ink2Stage::Attn)?;

        // Output projection (sigmoid(gate) fused inside paged attention)
        let mut o_proj_t = sp.o_proj.slice_outer(0, t)?;
        b.matmul(&attn_out_t, &layer.wo_ud, &mut o_proj_t)?;
        Self::prof_mark(prof, b, Ink2Stage::WoUd)?;

        // Post-attention sconv + residual / block boundary before MLP
        let res_f32 = sp.residual_f32.slice_outer(0, t)?;
        if layer.is_block_boundary {
            if p_toks > 0 {
                let px = o_proj_t.slice_outer(0, p_toks)?;
                let mut pr = res_f32.slice_outer(0, p_toks)?;
                b.inkling2_sconv_static(
                    &px,
                    &layer.attn_sconv,
                    &mut conv_pool.attn_pools[cache_layer_idx],
                    p_cslots_t.unwrap(),
                    Some(p_qsl_t.unwrap()),
                    p_seqs,
                    k_sz,
                    &mut pr,
                )?;
            }
            if d_seqs > 0 {
                let dx = o_proj_t.slice_outer(p_toks, t)?;
                let mut dr = res_f32.slice_outer(p_toks, t)?;
                b.inkling2_sconv_static(
                    &dx,
                    &layer.attn_sconv,
                    &mut conv_pool.attn_pools[cache_layer_idx],
                    d_cslots_t.unwrap(),
                    None,
                    d_seqs,
                    k_sz,
                    &mut dr,
                )?;
            }
            block_slices.push(block_res_t);
        } else {
            if p_toks > 0 {
                let mut px = o_proj_t.slice_outer(0, p_toks)?;
                let p_br = block_res_t.slice_outer(0, p_toks)?;
                let mut pr = res_f32.slice_outer(0, p_toks)?;
                b.inkling2_sconv_static_add_residual(
                    &mut px,
                    &layer.attn_sconv,
                    &mut conv_pool.attn_pools[cache_layer_idx],
                    p_cslots_t.unwrap(),
                    Some(p_qsl_t.unwrap()),
                    p_seqs,
                    k_sz,
                    Some(&p_br),
                    &mut pr,
                    None,
                    false,
                )?;
            }
            if d_seqs > 0 {
                let mut dx = o_proj_t.slice_outer(p_toks, t)?;
                let d_br = block_res_t.slice_outer(p_toks, t)?;
                let mut dr = res_f32.slice_outer(p_toks, t)?;
                b.inkling2_sconv_static_add_residual(
                    &mut dx,
                    &layer.attn_sconv,
                    &mut conv_pool.attn_pools[cache_layer_idx],
                    d_cslots_t.unwrap(),
                    None,
                    d_seqs,
                    k_sz,
                    Some(&d_br),
                    &mut dr,
                    None,
                    false,
                )?;
            }
        }
        Self::prof_mark(prof, b, Ink2Stage::Sconv)?;

        // MLP input attention residual + optional mlp message gate
        let mut mlp_in_t = sp.mlp_in.slice_outer(0, t)?;
        {
            let mut states: Vec<&Tensor> = block_slices.iter().collect();
            states.push(&res_f32);
            if let Some(ref ctrls) = layer.controllers.as_ref().filter(|_| has_msg) {
                b.inkling2_attn_res_msg_gate_rmsnorm(
                    &states,
                    Some(&layer.mlp_res_query),
                    false,
                    &[msg_m.as_ref().unwrap()],
                    &[&ctrls.mlp_gate.down_weight],
                    &[&ctrls.mlp_gate.forget_weight],
                    &[&ctrls.mlp_gate.gain_weight],
                    &[&layer.mlp_norm],
                    eps,
                    &mut [&mut mlp_in_t],
                )?;
            } else {
                b.inkling2_attn_res_mix_rmsnorm(
                    &states,
                    &layer.mlp_res_query,
                    &[&layer.mlp_norm],
                    eps,
                    &mut [&mut mlp_in_t],
                )?;
            }
        }
        Self::prof_mark(prof, b, Ink2Stage::AttnRes)?;

        // Router (F32) + MoE (NVFP4 or MXFP8)
        let mut eids_t = sp.expert_ids.slice_outer(0, t)?;
        let mut ewts_t = sp.expert_weights.slice_outer(0, t)?;
        if t <= 16 && n_e <= 256 {
            b.inkling2_router_topk_fused(
                &mlp_in_t,
                &layer.gate_weight,
                Some(&layer.gate_bias),
                top_k,
                true,
                true,
                self.icfg.route_scale,
                &mut eids_t,
                &mut ewts_t,
            )?;
        } else {
            let mut r_in = sp.router_in_f32.slice_outer(0, t)?;
            b.cast_dtype(&mlp_in_t, &mut r_in)?;
            let mut r_log = sp.router_logits.slice_outer(0, t)?;
            b.matmul(&r_in, &layer.gate_weight, &mut r_log)?;
            b.moe_topk_route(
                &r_log,
                Some(&layer.gate_bias),
                top_k,
                true,
                true,
                self.icfg.route_scale,
                &mut eids_t,
                &mut ewts_t,
            )?;
        }
        Self::prof_mark(prof, b, Ink2Stage::Router)?;
        let _ = num_blocks;
        let mut moe_inter_t = sp.moe_inter.slice_outer(0, t * top_k)?;
        let mut moe_out_t = sp.moe_out_f32.slice_outer(0, t)?;
        match &layer.experts {
            Inkling2ExpertsWeights::NvFp4 {
                w13_qdata,
                w13_scales,
                w13_expert_scales,
                w2_qdata,
                w2_scales,
                w2_expert_scales,
                marlin_packed,
            } => {
                if *marlin_packed {
                    b.inkling2_moe_nvfp4_marlin(
                        &mlp_in_t,
                        w13_qdata,
                        w13_scales,
                        w13_expert_scales,
                        w2_qdata,
                        w2_scales,
                        w2_expert_scales,
                        &eids_t,
                        &ewts_t,
                        self.icfg.mlp_gate_softcap,
                        self.icfg.mlp_up_softcap,
                        &mut moe_inter_t,
                        &mut moe_out_t,
                        true,
                    )?;
                } else {
                    b.inkling2_moe_nvfp4(
                        &mlp_in_t,
                        w13_qdata,
                        w13_scales,
                        w13_expert_scales,
                        w2_qdata,
                        w2_scales,
                        w2_expert_scales,
                        &eids_t,
                        &ewts_t,
                        self.icfg.mlp_gate_softcap,
                        self.icfg.mlp_up_softcap,
                        &mut moe_inter_t,
                        &mut moe_out_t,
                        true,
                    )?;
                }
                Self::prof_mark(prof, b, Ink2Stage::Nvfp4Moe)?;
            }
            Inkling2ExpertsWeights::MxFp8 {
                w13_fp8,
                w13_scales,
                w2_fp8,
                w2_scales,
            } => {
                b.inkling2_moe_mxfp8(
                    &mlp_in_t,
                    w13_fp8,
                    w13_scales,
                    w2_fp8,
                    w2_scales,
                    &eids_t,
                    &ewts_t,
                    self.icfg.mlp_gate_softcap,
                    self.icfg.mlp_up_softcap,
                    &mut moe_inter_t,
                    &mut moe_out_t,
                    true,
                )?;
                Self::prof_mark(prof, b, Ink2Stage::Mxfp8Moe)?;
            }
        }

        // Post MLP convolution + add to residual_f32 -> hidden (dt) and clear moe_out_f32 in ONE kernel
        let next_hidden_t = sp.hidden.slice_outer(0, t)?;
        if p_toks > 0 {
            let mut px = moe_out_t.slice_outer(0, p_toks)?;
            let mut pr = res_f32.slice_outer(0, p_toks)?;
            let mut ph = next_hidden_t.slice_outer(0, p_toks)?;
            b.inkling2_sconv_static_add_residual(
                &mut px,
                &layer.mlp_sconv,
                &mut conv_pool.mlp_pools[cache_layer_idx],
                p_cslots_t.unwrap(),
                Some(p_qsl_t.unwrap()),
                p_seqs,
                k_sz,
                None,
                &mut pr,
                Some(&mut ph),
                true,
            )?;
        }
        if d_seqs > 0 {
            let mut dx = moe_out_t.slice_outer(p_toks, t)?;
            let mut dr = res_f32.slice_outer(p_toks, t)?;
            let mut dh = next_hidden_t.slice_outer(p_toks, t)?;
            b.inkling2_sconv_static_add_residual(
                &mut dx,
                &layer.mlp_sconv,
                &mut conv_pool.mlp_pools[cache_layer_idx],
                d_cslots_t.unwrap(),
                None,
                d_seqs,
                k_sz,
                None,
                &mut dr,
                Some(&mut dh),
                true,
            )?;
        }
        Self::prof_mark(prof, b, Ink2Stage::Sconv)?;
        Ok(())
    }

    fn forward_core_dt(
        &self,
        batch: &ForwardBatch,
        kv_pool: &mut KvBlockPool,
        mode: Inkling2OutMode,
    ) -> Result<Option<Tensor>> {
        let t = batch.total_tokens;
        if t == 0 {
            return Ok(None);
        }
        let b = self.backend.as_ref();
        let h = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let p_toks = batch.num_prefill_tokens;
        let p_seqs = batch.prefill_seq_lens.len();
        let d_seqs = batch.num_decode_seqs;
        let total_seqs = p_seqs + d_seqs;
        let num_out = batch.last_token_indices.len();

        let p_max_blocks = batch.prefill_max_blocks;
        let d_max_blocks = batch.decode_max_blocks;
        let max_blocks = p_max_blocks.max(d_max_blocks).max(1);

        let mut conv_pool = self
            .conv_pool
            .lock()
            .map_err(|_| RinferError::BackendError("conv pool poisoned".into()))?;
        let mut p_cslots = Vec::with_capacity(p_seqs);
        for &sid in &batch.prefill_seq_ids {
            p_cslots.push(conv_pool.alloc_or_get_slot(sid, b)?);
        }
        let mut d_cslots = Vec::with_capacity(d_seqs);
        for &sid in &batch.decode_seq_ids {
            d_cslots.push(conv_pool.alloc_or_get_slot(sid, b)?);
        }

        let mut scratch_guard = self
            .scratch
            .lock()
            .map_err(|_| RinferError::BackendError("scratchpad poisoned".into()))?;
        let need_alloc = match scratch_guard.as_ref() {
            Some(sp) => {
                sp.cap_t < t
                    || sp.cap_out < num_out.max(1)
                    || sp.cap_seqs < total_seqs.max(1)
                    || sp.cap_blocks < max_blocks
            }
            None => true,
        };
        if need_alloc {
            b.clear_captured_graphs();
            let cap_t = t.max(128).next_power_of_two();
            let cap_out = num_out.max(32).next_power_of_two();
            let cap_seqs = total_seqs.max(32).next_power_of_two();
            let cap_blocks = max_blocks.max(16).next_power_of_two();
            *scratch_guard = Some(Inkling2Scratchpad::allocate(
                b,
                &self.config,
                &self.icfg,
                cap_t,
                cap_out,
                cap_seqs,
                cap_blocks,
            )?);
        }
        let sp = scratch_guard.as_mut().unwrap();

        let decode_max_ctx = batch.decode_context_lens.iter().copied().max().unwrap_or(0).max(0) as usize;
        let prefill_max_q = if batch.prefill_query_start_loc.len() >= 2 {
            batch
                .prefill_query_start_loc
                .windows(2)
                .map(|w| (w[1] - w[0]).max(0) as usize)
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        b.set_step_attention_hints(StepAttentionHints {
            decode_max_ctx: (d_seqs > 0).then_some(decode_max_ctx),
            prefill_max_q_len: (p_toks > 0).then_some(prefill_max_q),
            prefill_num_seqs: (p_toks > 0).then_some(p_seqs),
        });

        let mut token_ids_t = sp.token_ids.slice_outer(0, t)?;
        if let Some(dev_ids) = &batch.device_input_ids {
            b.copy_tensor(dev_ids, &mut token_ids_t)?;
        } else {
            b.write_host_bytes_unsynced(&mut token_ids_t, bytemuck::cast_slice(&batch.input_ids))?;
        }
        let mut positions_t = sp.positions.slice_outer(0, t)?;
        b.write_host_bytes_unsynced(&mut positions_t, bytemuck::cast_slice(&batch.positions))?;
        let mut slot_mapping_t = sp.slot_mapping.slice_outer(0, t)?;
        b.write_host_bytes_unsynced(&mut slot_mapping_t, bytemuck::cast_slice(&batch.slot_mapping))?;

        let (p_qsl_t, p_sl_t, p_bt_t, p_cslots_t) = if p_toks > 0 {
            let mut qsl = sp.prefill_qsl.slice_outer(0, p_seqs + 1)?;
            b.write_host_bytes_unsynced(&mut qsl, bytemuck::cast_slice(&batch.prefill_query_start_loc))?;
            let mut sl = sp.prefill_seq_lens.slice_outer(0, p_seqs)?;
            b.write_host_bytes_unsynced(&mut sl, bytemuck::cast_slice(&batch.prefill_seq_lens))?;
            let mut bt_flat = sp.prefill_bt.slice_outer(0, p_seqs)?.view_reshape(&[p_seqs, sp.cap_blocks])?;
            let mut bt_rows = Vec::with_capacity(p_seqs * sp.cap_blocks);
            for s in 0..p_seqs {
                let row = &batch.prefill_block_tables[s * p_max_blocks..(s + 1) * p_max_blocks];
                bt_rows.extend_from_slice(row);
                bt_rows.extend(std::iter::repeat_n(0, sp.cap_blocks - p_max_blocks));
            }
            b.write_host_bytes_unsynced(&mut bt_flat, bytemuck::cast_slice(&bt_rows))?;
            let mut cs = sp.prefill_conv_slots.slice_outer(0, p_seqs)?;
            b.write_host_bytes_unsynced(&mut cs, bytemuck::cast_slice(&p_cslots))?;
            (Some(qsl), Some(sl), Some(bt_flat), Some(cs))
        } else {
            (None, None, None, None)
        };

        let (d_bt_t, d_ctx_t, d_cslots_t) = if d_seqs > 0 {
            let mut ctx = sp.decode_ctx.slice_outer(0, d_seqs)?;
            b.write_host_bytes_unsynced(&mut ctx, bytemuck::cast_slice(&batch.decode_context_lens))?;
            let mut bt_flat = sp.decode_bt.slice_outer(0, d_seqs)?.view_reshape(&[d_seqs, sp.cap_blocks])?;
            let mut bt_rows = Vec::with_capacity(d_seqs * sp.cap_blocks);
            for s in 0..d_seqs {
                let row = &batch.decode_block_tables[s * d_max_blocks..(s + 1) * d_max_blocks];
                bt_rows.extend_from_slice(row);
                bt_rows.extend(std::iter::repeat_n(0, sp.cap_blocks - d_max_blocks));
            }
            b.write_host_bytes_unsynced(&mut bt_flat, bytemuck::cast_slice(&bt_rows))?;
            let mut cs = sp.decode_conv_slots.slice_outer(0, d_seqs)?;
            b.write_host_bytes_unsynced(&mut cs, bytemuck::cast_slice(&d_cslots))?;
            (Some(bt_flat), Some(ctx), Some(cs))
        } else {
            (None, None, None)
        };

        let is_identity_last = num_out == t && batch.last_token_indices.iter().enumerate().all(|(i, &idx)| i == idx);
        let sel_idx_opt = if num_out > 0 && !is_identity_last && mode != Inkling2OutMode::AllHiddenF32 {
            let idx_u32: Vec<u32> = batch.last_token_indices.iter().map(|&i| i as u32).collect();
            let mut idx_t = sp.last_idx.slice_outer(0, num_out)?;
            b.write_host_bytes_unsynced(&mut idx_t, bytemuck::cast_slice(&idx_u32))?;
            Some(idx_t)
        } else {
            None
        };

        let profile_enabled = ink2_profile_enabled();
        let graph_eligible = !profile_enabled
            && b.supports_cuda_graphs()
            && p_toks == 0
            && d_seqs > 0
            && d_seqs == t
            && batch.cow_copies.is_empty()
            && batch.input_embeds_f32.is_none()
            && matches!(mode, Inkling2OutMode::Logits | Inkling2OutMode::GreedyIds);
        let graph_key = if graph_eligible {
            let mut k = 0x494E_4B4C_u64.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            k ^= (d_seqs as u64) << 8;
            k ^= (sp.cap_blocks as u64) << 20;
            k ^= (sp.cap_t as u64) << 32;
            k ^= (sp.cap_out as u64) << 44;
            k ^= (kv_pool.dtype as u64) << 56;
            if mode == Inkling2OutMode::GreedyIds {
                k ^= 1u64 << 63;
            }
            Some(k)
        } else {
            None
        };

        if let Some(gk) = graph_key {
            if b.has_captured_graph(gk) {
                b.replay_graph(gk)?;
                if num_out == 0 {
                    return Ok(None);
                }
                let out_t = if mode == Inkling2OutMode::GreedyIds {
                    sp.greedy_ids_buf.slice_outer(0, num_out)?
                } else {
                    sp.logits_buf.slice_outer(0, num_out)?
                };
                return Ok(Some(out_t));
            }
            b.begin_graph_capture()?;
            Self::log_graph_capture_once("begin", d_seqs, sp.cap_t, gk);
        }

        let mut prof = if profile_enabled {
            Ink2Profiler::new(b)?
        } else {
            None
        };

        if !batch.cow_copies.is_empty() {
            b.copy_blocks(&mut kv_pool.k_caches, &mut kv_pool.v_caches, &batch.cow_copies)?;
        }

        // Embed + embed_norm
        if let Some(embeds_f32) = &batch.input_embeds_f32 {
            let emb_f = b.from_host_bytes(bytemuck::cast_slice(embeds_f32), Shape::new(&[t, h])?, DType::F32)?;
            let mut emb_dt = sp.mlp_in.slice_outer(0, t)?;
            b.cast_dtype(&emb_f, &mut emb_dt)?;
            let mut hidden_t = sp.hidden.slice_outer(0, t)?;
            b.rmsnorm(&emb_dt, &self.embed_norm, eps, 0.0, &mut hidden_t)?;
        } else {
            let mut raw_emb = sp.mlp_in.slice_outer(0, t)?;
            b.embedding_gather(&self.embed_tokens, &token_ids_t, &mut raw_emb)?;
            let mut hidden_t = sp.hidden.slice_outer(0, t)?;
            b.rmsnorm(&raw_emb, &self.embed_norm, eps, 0.0, &mut hidden_t)?;
        }
        Self::prof_mark(&mut prof, b, Ink2Stage::Embed)?;

        let loop_start = self.icfg.loop_start.min(self.layers.len());
        let loop_end = self.icfg.loop_end.min(self.layers.len());
        let num_loop_layers = loop_end.saturating_sub(loop_start);
        let mut block_count = 0usize;

        // Pre-loop layers
        for l in 0..loop_start {
            let is_bound = self.layers[l].is_block_boundary;
            if is_bound {
                let mut pre_h = sp.block_states[block_count].slice_outer(0, t)?;
                let cur_h = sp.hidden.slice_outer(0, t)?;
                b.copy_tensor(&cur_h, &mut pre_h)?;
            }
            self.run_layer(
                &self.layers[l], l, sp, &mut conv_pool, kv_pool,
                t, p_toks, p_seqs, d_seqs, kv_pool.num_blocks, block_count, false,
                &positions_t, &slot_mapping_t,
                p_qsl_t.as_ref(), p_sl_t.as_ref(), p_bt_t.as_ref(), p_cslots_t.as_ref(),
                d_bt_t.as_ref(), d_ctx_t.as_ref(), d_cslots_t.as_ref(),
                &mut prof,
            )?;
            if is_bound {
                block_count += 1;
            }
        }

        // Save pre-loop states
        let num_pre_loop_blocks = block_count;
        {
            let cur_h = sp.hidden.slice_outer(0, t)?;
            let mut pl_h = sp.pre_loop_hidden.slice_outer(0, t)?;
            b.copy_tensor(&cur_h, &mut pl_h)?;
            for bi in 0..num_pre_loop_blocks {
                let src = sp.block_states[bi].slice_outer(0, t)?;
                let mut dst = sp.pre_loop_blocks[bi].slice_outer(0, t)?;
                b.copy_tensor(&src, &mut dst)?;
            }
        }

        // Pass 0 over loop layers
        for l in loop_start..loop_end {
            let is_bound = self.layers[l].is_block_boundary;
            if is_bound {
                let mut dst = sp.block_states[block_count].slice_outer(0, t)?;
                let src = sp.hidden.slice_outer(0, t)?;
                b.copy_tensor(&src, &mut dst)?;
            }
            self.run_layer(
                &self.layers[l], l, sp, &mut conv_pool, kv_pool,
                t, p_toks, p_seqs, d_seqs, kv_pool.num_blocks, block_count, false,
                &positions_t, &slot_mapping_t,
                p_qsl_t.as_ref(), p_sl_t.as_ref(), p_bt_t.as_ref(), p_cslots_t.as_ref(),
                d_bt_t.as_ref(), d_ctx_t.as_ref(), d_cslots_t.as_ref(),
                &mut prof,
            )?;
            if is_bound {
                block_count += 1;
            }
        }

        // Passes 1..loop_num_passes over loop layers
        for loop_idx in 1..self.icfg.loop_num_passes {
            let prev_start = (num_pre_loop_blocks + 1).min(block_count);
            let prev_block_cnt = block_count - prev_start;
            for pi in 0..prev_block_cnt {
                let src = sp.block_states[prev_start + pi].slice_outer(0, t)?;
                let mut dst = sp.prev_blocks[pi].slice_outer(0, t)?;
                b.copy_tensor(&src, &mut dst)?;
            }
            {
                let src = sp.hidden.slice_outer(0, t)?;
                let mut dst = sp.prev_hidden.slice_outer(0, t)?;
                b.copy_tensor(&src, &mut dst)?;
            }
            // Restore pre-loop state
            {
                let src = sp.pre_loop_hidden.slice_outer(0, t)?;
                let mut dst = sp.hidden.slice_outer(0, t)?;
                b.copy_tensor(&src, &mut dst)?;
                for bi in 0..num_pre_loop_blocks {
                    let src = sp.pre_loop_blocks[bi].slice_outer(0, t)?;
                    let mut dst = sp.block_states[bi].slice_outer(0, t)?;
                    b.copy_tensor(&src, &mut dst)?;
                }
            }
            block_count = num_pre_loop_blocks;

            let cache_offset = self.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start;
            for (ll, l) in (loop_start..loop_end).enumerate() {
                // Compute cross-pass messages from previous pass states
                {
                    let mut msg_states: Vec<Tensor> = Vec::with_capacity(prev_block_cnt + 1);
                    for pi in 0..prev_block_cnt {
                        msg_states.push(sp.prev_blocks[pi].slice_outer(0, t)?);
                    }
                    msg_states.push(sp.prev_hidden.slice_outer(0, t)?);
                    let refs: Vec<&Tensor> = msg_states.iter().collect();
                    let mut mo4 = sp.msg_out_4.slice_outer(0, 4 * t)?.view_reshape(&[4, t, h])?;
                    b.inkling2_attn_res_mix(&refs, &self.message_queries[ll], eps, &mut mo4)?;
                }
                Self::prof_mark(&mut prof, b, Ink2Stage::AttnRes)?;
                let is_bound = self.layers[l].is_block_boundary;
                if is_bound {
                    let mut dst = sp.block_states[block_count].slice_outer(0, t)?;
                    let src = sp.hidden.slice_outer(0, t)?;
                    b.copy_tensor(&src, &mut dst)?;
                }
                self.run_layer(
                    &self.layers[l], l + cache_offset, sp, &mut conv_pool, kv_pool,
                    t, p_toks, p_seqs, d_seqs, kv_pool.num_blocks, block_count, true,
                    &positions_t, &slot_mapping_t,
                    p_qsl_t.as_ref(), p_sl_t.as_ref(), p_bt_t.as_ref(), p_cslots_t.as_ref(),
                    d_bt_t.as_ref(), d_ctx_t.as_ref(), d_cslots_t.as_ref(),
                    &mut prof,
                )?;
                if is_bound {
                    block_count += 1;
                }
            }
        }

        // Post-loop layers
        for l in loop_end..self.layers.len() {
            let is_bound = self.layers[l].is_block_boundary;
            if is_bound {
                let mut dst = sp.block_states[block_count].slice_outer(0, t)?;
                let src = sp.hidden.slice_outer(0, t)?;
                b.copy_tensor(&src, &mut dst)?;
            }
            self.run_layer(
                &self.layers[l], l, sp, &mut conv_pool, kv_pool,
                t, p_toks, p_seqs, d_seqs, kv_pool.num_blocks, block_count, false,
                &positions_t, &slot_mapping_t,
                p_qsl_t.as_ref(), p_sl_t.as_ref(), p_bt_t.as_ref(), p_cslots_t.as_ref(),
                d_bt_t.as_ref(), d_ctx_t.as_ref(), d_cslots_t.as_ref(),
                &mut prof,
            )?;
            if is_bound {
                block_count += 1;
            }
        }

        // Final attention residual + RMSNorm
        let final_res = {
            let mut states: Vec<Tensor> = Vec::with_capacity(block_count + 1);
            for bi in 0..block_count {
                states.push(sp.block_states[bi].slice_outer(0, t)?);
            }
            states.push(sp.hidden.slice_outer(0, t)?);
            let refs: Vec<&Tensor> = states.iter().collect();
            let mut ar1 = sp.attn_res_1.slice_outer(0, t)?.view_reshape(&[1, t, h])?;
            b.inkling2_attn_res_mix(&refs, &self.final_res_query, eps, &mut ar1)?;
            ar1.slice_outer(0, 1)?.view_reshape(&[t, h])?
        };
        let mut final_hidden = sp.hidden.slice_outer(0, t)?;
        b.rmsnorm(&final_res, &self.final_norm, eps, 0.0, &mut final_hidden)?;
        Self::prof_mark(&mut prof, b, Ink2Stage::AttnRes)?;

        if mode == Inkling2OutMode::AllHiddenF32 {
            let mut out_f32 = b.alloc(Shape::new(&[t, h])?, DType::F32)?;
            b.cast_dtype(&final_hidden, &mut out_f32)?;
            if let Some(p) = prof {
                p.finish_and_print(b, t, p_toks, d_seqs)?;
            }
            return Ok(Some(out_f32));
        }
        if num_out == 0 {
            if let Some(gk) = graph_key {
                if b.end_graph_capture(gk)? {
                    Self::log_graph_capture_once("captured", d_seqs, sp.cap_t, gk);
                    b.replay_graph(gk)?;
                }
            }
            if let Some(p) = prof {
                p.finish_and_print(b, t, p_toks, d_seqs)?;
            }
            return Ok(None);
        }

        let last_view = if let Some(ref idx_t) = sel_idx_opt {
            let mut lh = sp.last_hidden.slice_outer(0, num_out)?;
            b.select_rows(&final_hidden, idx_t, &mut lh)?;
            lh
        } else {
            final_hidden
        };
        let mut logits_dt = sp.logits_buf.slice_outer(0, num_out)?;
        b.matmul(&last_view, &self.lm_head, &mut logits_dt)?;

        let res_t = if mode == Inkling2OutMode::GreedyIds {
            let mut out_ids = sp.greedy_ids_buf.slice_outer(0, num_out)?;
            b.argmax_rows(&logits_dt, &mut out_ids)?;
            out_ids
        } else {
            if let Some(cap) = self.config.logit_softcap.filter(|&c| c > 0.0) {
                b.softcap_inplace(&mut logits_dt, cap)?;
            }
            logits_dt
        };
        Self::prof_mark(&mut prof, b, Ink2Stage::LmHead)?;

        if let Some(gk) = graph_key {
            if b.end_graph_capture(gk)? {
                Self::log_graph_capture_once("captured", d_seqs, sp.cap_t, gk);
                b.replay_graph(gk)?;
            }
        }
        if let Some(p) = prof {
            p.finish_and_print(b, t, p_toks, d_seqs)?;
        }
        Ok(Some(res_t))
    }

    pub fn forward_greedy(&self, batch: &ForwardBatch, kv_pool: &mut KvBlockPool) -> Result<Vec<u32>> {
        let b = self.backend.as_ref();
        b.begin_step()?;
        let res = self.forward_core_dt(batch, kv_pool, Inkling2OutMode::GreedyIds);
        let Some(ids_t) = res? else {
            b.end_step_and_sync()?;
            return Ok(Vec::new());
        };
        b.end_step_and_sync()?;
        let bytes = b.copy_to_host(&ids_t)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }

    pub fn forward_sampled_async(
        &self,
        batch: &ForwardBatch,
        kv_pool: &mut KvBlockPool,
        sample_req: &GpuSampleRequest,
    ) -> Result<(Option<Tensor>, Box<dyn StepHandle>)> {
        let b = self.backend.as_ref();
        b.begin_step()?;
        let is_pure_greedy = !sample_req.apply_penalties
            && sample_req.bitmask.is_none()
            && sample_req.temperatures.iter().all(|&t| t <= 0.0);
        if is_pure_greedy {
            let ids_opt = self.forward_core_dt(batch, kv_pool, Inkling2OutMode::GreedyIds)?;
            let h = b.commit_step_async()?;
            return Ok((ids_opt, h));
        }

        let logits_opt = self.forward_core_dt(batch, kv_pool, Inkling2OutMode::Logits)?;
        let Some(mut logits_dt) = logits_opt else {
            let h = b.commit_step_async()?;
            return Ok((None, h));
        };
        let num_out = logits_dt.shape.dim(0)?;

        if sample_req.apply_penalties && sample_req.hist_stride > 0 {
            let ht = b.from_host_bytes(
                bytemuck::cast_slice(&sample_req.history_tokens),
                Shape::new(&[num_out, sample_req.hist_stride])?,
                DType::U32,
            )?;
            let hc = b.from_host_bytes(
                bytemuck::cast_slice(&sample_req.history_counts),
                Shape::new(&[num_out, sample_req.hist_stride])?,
                DType::U32,
            )?;
            let rep = b.from_host_bytes(bytemuck::cast_slice(&sample_req.rep_penalties), Shape::new(&[num_out])?, DType::F32)?;
            let freq = b.from_host_bytes(bytemuck::cast_slice(&sample_req.freq_penalties), Shape::new(&[num_out])?, DType::F32)?;
            let pres = b.from_host_bytes(bytemuck::cast_slice(&sample_req.pres_penalties), Shape::new(&[num_out])?, DType::F32)?;
            b.apply_sampling_penalties(&mut logits_dt, &ht, &hc, &rep, &freq, &pres)?;
        }
        if let Some(mask) = &sample_req.bitmask {
            let mask_t = b.from_host_bytes(
                bytemuck::cast_slice(mask),
                Shape::new(&[num_out, sample_req.mask_words])?,
                DType::U32,
            )?;
            b.apply_token_bitmask(&mut logits_dt, &mask_t)?;
        }

        let (mut temps_t, mut tks_t, mut tps_t, mut mps_t, mut seeds_t, mut out_ids) = {
            let guard = self.scratch.lock().map_err(|_| RinferError::BackendError("scratchpad poisoned".into()))?;
            let sp = guard.as_ref().unwrap();
            (
                sp.sample_temps_buf.slice_outer(0, num_out)?,
                sp.sample_top_ks_buf.slice_outer(0, num_out)?,
                sp.sample_top_ps_buf.slice_outer(0, num_out)?,
                sp.sample_min_ps_buf.slice_outer(0, num_out)?,
                sp.sample_seeds_buf.slice_outer(0, num_out)?,
                sp.greedy_ids_buf.slice_outer(0, num_out)?,
            )
        };
        b.write_host_bytes_unsynced(&mut temps_t, bytemuck::cast_slice(&sample_req.temperatures))?;
        b.write_host_bytes_unsynced(&mut tks_t, bytemuck::cast_slice(&sample_req.top_ks))?;
        b.write_host_bytes_unsynced(&mut tps_t, bytemuck::cast_slice(&sample_req.top_ps))?;
        b.write_host_bytes_unsynced(&mut mps_t, bytemuck::cast_slice(&sample_req.min_ps))?;
        b.write_host_bytes_unsynced(&mut seeds_t, bytemuck::cast_slice(&sample_req.seeds))?;
        b.sample_logits(&logits_dt, &temps_t, &tks_t, &tps_t, &mps_t, &seeds_t, &mut out_ids)?;
        let handle = b.commit_step_async()?;
        Ok((Some(out_ids), handle))
    }

    pub fn forward_sampled(
        &self,
        batch: &ForwardBatch,
        kv_pool: &mut KvBlockPool,
        sample_req: &GpuSampleRequest,
    ) -> Result<Vec<u32>> {
        let (out_opt, handle) = self.forward_sampled_async(batch, kv_pool, sample_req)?;
        handle.wait()?;
        let Some(out_ids) = out_opt else {
            return Ok(Vec::new());
        };
        let bytes = self.backend.copy_to_host_unsynced(&out_ids)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }
}

impl TextModel for Inkling2LoopModel {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn num_local_layers(&self) -> usize {
        self.config.logical_num_layers()
    }

    fn num_local_kv_heads(&self) -> usize {
        self.icfg.swa_num_key_value_heads
    }

    fn forward(&self, batch: &ForwardBatch, kv_pool: &mut KvBlockPool) -> Result<Tensor> {
        let b = self.backend.as_ref();
        b.begin_step()?;
        let res = self.forward_core_dt(batch, kv_pool, Inkling2OutMode::Logits)?;
        let num_out = batch.last_token_indices.len();
        let logits_dt = match res {
            Some(t) => t,
            None => {
                b.end_step_and_sync()?;
                return b.alloc(Shape::new(&[0, self.config.vocab_size])?, DType::F32);
            }
        };
        let out_f32 = if logits_dt.dtype == DType::F32 {
            logits_dt
        } else {
            let mut f = b.alloc(Shape::new(&[num_out, self.config.vocab_size])?, DType::F32)?;
            b.cast_dtype(&logits_dt, &mut f)?;
            f
        };
        b.end_step_and_sync()?;
        Ok(out_f32)
    }

    fn embed_tokens_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let t = token_ids.len();
        if t == 0 {
            return Ok(Vec::new());
        }
        let h = self.config.hidden_size;
        let ids_t = self.backend.from_host_bytes(
            bytemuck::cast_slice(token_ids),
            Shape::new(&[t])?,
            DType::U32,
        )?;
        let mut raw = self.backend.alloc(Shape::new(&[t, h])?, self.embed_tokens.dtype)?;
        self.backend.embedding_gather(&self.embed_tokens, &ids_t, &mut raw)?;
        let mut normed = self.backend.alloc(Shape::new(&[t, h])?, DType::F32)?;
        self.backend.rmsnorm(&raw, &self.embed_norm, self.config.rms_norm_eps, 0.0, &mut normed)?;
        self.backend.end_step_and_sync()?;
        let bytes = self.backend.copy_to_host(&normed)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }

    fn release_scratchpad(&self) {
        if let Ok(mut g) = self.scratch.lock() {
            *g = None;
        }
        self.backend.clear_captured_graphs();
    }

    fn forward_hidden_states(&self, batch: &ForwardBatch, kv_pool: &mut KvBlockPool) -> Result<Vec<f32>> {
        let b = self.backend.as_ref();
        b.begin_step()?;
        let Some(ht) = self.forward_core_dt(batch, kv_pool, Inkling2OutMode::AllHiddenF32)? else {
            b.end_step_and_sync()?;
            return Ok(Vec::new());
        };
        b.end_step_and_sync()?;
        let bytes = b.copy_to_host(&ht)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }
}

/// Suppresses unused import warnings when tests are disabled.
#[allow(dead_code)]
fn _keep_imports_used(_: bf16) -> f32 {
    e4m3_to_f32(0)
}

#[cfg(test)]
pub(crate) fn synthetic_inkling2_config() -> ModelConfig {
    use crate::config::{HiddenAct, LayerKind, RouterKind};
    ModelConfig {
        model_type: "inkling2_loop".into(),
        architectures: vec!["Inkling2LoopForConditionalGeneration".into()],
        vocab_size: 96,
        hidden_size: 64,
        intermediate_size: 32,
        num_hidden_layers: 6,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        rms_norm_eps: 1e-6,
        rms_norm_offset: 0.0,
        use_qk_norm: false,
        attention_bias: false,
        hidden_act: HiddenAct::Silu,
        tie_word_embeddings: false,
        max_position_embeddings: 2048,
        sliding_window: Some(32),
        logit_softcap: Some(30.0),
        compute_dtype: DType::BF16,
        layer_types: vec![
            LayerKind::SlidingAttention,
            LayerKind::SlidingAttention,
            LayerKind::FullAttention,
            LayerKind::SlidingAttention,
            LayerKind::SlidingAttention,
            LayerKind::FullAttention,
        ],
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: Some(32),
        moe_router_kind: RouterKind::Sigmoid,
        moe_has_e_score_correction_bias: true,
        moe_norm_topk_prob: true,
        moe_routed_scaling_factor: 8.0,
        inkling2: Some(Inkling2LoopConfig {
            padded_vocab_size: 112,
            unpadded_vocab_size: 96,
            local_layer_ids: vec![0, 1, 3, 4],
            swa_num_attention_heads: 4,
            swa_num_key_value_heads: 2,
            swa_head_dim: 16,
            sliding_window_size: 32,
            d_rel: 16,
            rel_extent: 32,
            log_scaling_n_floor: 4.0,
            log_scaling_alpha: 0.1,
            qk_l2_clip_threshold: 22.627417,
            rel_l2_clip_threshold: 8.0,
            sconv_kernel_size: 4,
            n_layers_per_attn_res_block: 2,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            loop_start: 2,
            loop_end: 4,
            loop_num_passes: 2,
            loop_gate_rank: 16,
            route_scale: 8.0,
        }),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rinfer_cpu::CpuBackend;

    #[test]
    fn test_inkling2_loop_cpu_step_consistency() {
        let cfg = synthetic_inkling2_config();
        let cpu: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
        let model = Inkling2LoopModel::from_synthetic(cfg.clone(), Arc::clone(&cpu), 42).unwrap();
        let specs = model.kv_layer_specs_with_mode(rinfer_core::KvCacheMode::Standard);
        assert_eq!(specs.len(), 8); // 6 base + 1 extra pass over 2 loop layers

        // Full 5-token prefill
        let mut kv_full = KvBlockPool::allocate_per_layer(cpu.as_ref(), &specs, 4, 16, DType::BF16).unwrap();
        let batch_full = ForwardBatch {
            total_tokens: 5,
            input_ids: vec![1, 5, 11, 23, 37],
            positions: vec![0, 1, 2, 3, 4],
            slot_mapping: vec![0, 1, 2, 3, 4],
            num_prefill_tokens: 5,
            prefill_seq_ids: vec![101],
            prefill_query_start_loc: vec![0, 5],
            prefill_seq_lens: vec![5],
            prefill_block_tables: vec![0],
            prefill_max_blocks: 1,
            last_token_indices: vec![4],
            ..Default::default()
        };
        let logits_full_t = model.forward(&batch_full, &mut kv_full).unwrap();
        let logits_full: Vec<f32> = bytemuck::cast_slice(&cpu.copy_to_host(&logits_full_t).unwrap()).to_vec();

        // Split prefill(3) + decode(1) + decode(1)
        let mut kv_step = KvBlockPool::allocate_per_layer(cpu.as_ref(), &specs, 4, 16, DType::BF16).unwrap();
        let b_pre = ForwardBatch {
            total_tokens: 3,
            input_ids: vec![1, 5, 11],
            positions: vec![0, 1, 2],
            slot_mapping: vec![0, 1, 2],
            num_prefill_tokens: 3,
            prefill_seq_ids: vec![202],
            prefill_query_start_loc: vec![0, 3],
            prefill_seq_lens: vec![3],
            prefill_block_tables: vec![0],
            prefill_max_blocks: 1,
            last_token_indices: vec![2],
            ..Default::default()
        };
        let _ = model.forward(&b_pre, &mut kv_step).unwrap();

        let b_d1 = ForwardBatch {
            total_tokens: 1,
            input_ids: vec![23],
            positions: vec![3],
            slot_mapping: vec![3],
            num_decode_seqs: 1,
            decode_seq_ids: vec![202],
            decode_context_lens: vec![4],
            decode_block_tables: vec![0],
            decode_max_blocks: 1,
            last_token_indices: vec![0],
            ..Default::default()
        };
        let _ = model.forward(&b_d1, &mut kv_step).unwrap();

        let b_d2 = ForwardBatch {
            total_tokens: 1,
            input_ids: vec![37],
            positions: vec![4],
            slot_mapping: vec![4],
            num_decode_seqs: 1,
            decode_seq_ids: vec![202],
            decode_context_lens: vec![5],
            decode_block_tables: vec![0],
            decode_max_blocks: 1,
            last_token_indices: vec![0],
            ..Default::default()
        };
        let logits_step_t = model.forward(&b_d2, &mut kv_step).unwrap();
        let logits_step: Vec<f32> = bytemuck::cast_slice(&cpu.copy_to_host(&logits_step_t).unwrap()).to_vec();

        let max_diff = logits_full
            .iter()
            .zip(logits_step.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(logits_step.iter().all(|v| v.is_finite()));
        assert!(max_diff < 1e-3, "prefill vs step decode max_diff={max_diff}");
    }

    #[cfg(any(feature = "cuda", feature = "cuda13"))]
    #[test]
    fn test_inkling2_loop_cuda_parity() {
        let Ok(gpu_raw) = rinfer_cuda::CudaBackend::new(0) else {
            return;
        };
        let gpu: Arc<dyn ComputeBackend> = Arc::new(gpu_raw);
        let cpu: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
        let cfg = synthetic_inkling2_config();
        let m_cpu = Inkling2LoopModel::from_synthetic(cfg.clone(), Arc::clone(&cpu), 77).unwrap();
        let m_gpu = Inkling2LoopModel::from_synthetic(cfg.clone(), Arc::clone(&gpu), 77).unwrap();
        let specs = m_cpu.kv_layer_specs_with_mode(rinfer_core::KvCacheMode::Standard);
        let mut kv_cpu = KvBlockPool::allocate_per_layer(cpu.as_ref(), &specs, 8, 16, DType::BF16).unwrap();
        let mut kv_gpu = KvBlockPool::allocate_per_layer(gpu.as_ref(), &specs, 8, 16, DType::BF16).unwrap();

        let assert_step_parity = |batch: &ForwardBatch, kc: &mut KvBlockPool, kg: &mut KvBlockPool| {
            let lc_t = m_cpu.forward(batch, kc).unwrap();
            let lg_t = m_gpu.forward(batch, kg).unwrap();
            let lc: Vec<f32> = bytemuck::cast_slice(&cpu.copy_to_host(&lc_t).unwrap()).to_vec();
            let lg: Vec<f32> = bytemuck::cast_slice(&gpu.copy_to_host(&lg_t).unwrap()).to_vec();
            let diff = lc
                .iter()
                .zip(lg.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 3e-2, "CUDA vs CPU Inkling2Loop max_diff={diff}");
            let cols = cfg.vocab_size;
            for r in 0..batch.last_token_indices.len() {
                let cpu_id = lc[r * cols..(r + 1) * cols]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                let gpu_id = lg[r * cols..(r + 1) * cols]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                assert_eq!(cpu_id, gpu_id, "greedy token mismatch on row {r}");
            }
        };

        // Batched prefill (2 sequences)
        let b_pre = ForwardBatch {
            total_tokens: 7,
            input_ids: vec![2, 9, 14, 30, 3, 19, 41],
            positions: vec![0, 1, 2, 3, 0, 1, 2],
            slot_mapping: vec![0, 1, 2, 3, 16, 17, 18],
            num_prefill_tokens: 7,
            prefill_seq_ids: vec![1, 2],
            prefill_query_start_loc: vec![0, 4, 7],
            prefill_seq_lens: vec![4, 3],
            prefill_block_tables: vec![0, 1],
            prefill_max_blocks: 1,
            last_token_indices: vec![3, 6],
            ..Default::default()
        };
        assert_step_parity(&b_pre, &mut kv_cpu, &mut kv_gpu);

        // 4 decode steps (exercises CUDA Graph capture + replay for both Logits & GreedyIds)
        for step in 0..4i32 {
            let b_dec = ForwardBatch {
                total_tokens: 2,
                input_ids: vec![10 + step as u32, 20 + step as u32],
                positions: vec![4 + step, 3 + step],
                slot_mapping: vec![4 + step, 19 + step],
                num_decode_seqs: 2,
                decode_seq_ids: vec![1, 2],
                decode_context_lens: vec![5 + step, 4 + step],
                decode_block_tables: vec![0, 1],
                decode_max_blocks: 1,
                last_token_indices: vec![0, 1],
                ..Default::default()
            };
            assert_step_parity(&b_dec, &mut kv_cpu, &mut kv_gpu);
        }

        // Verify GreedyIds graph capture matches CPU greedy on same step
        let m_cpu2 = Inkling2LoopModel::from_synthetic(cfg.clone(), Arc::clone(&cpu), 77).unwrap();
        let m_gpu2 = Inkling2LoopModel::from_synthetic(cfg, Arc::clone(&gpu), 77).unwrap();
        let mut kc2 = KvBlockPool::allocate_per_layer(cpu.as_ref(), &specs, 8, 16, DType::BF16).unwrap();
        let mut kg2 = KvBlockPool::allocate_per_layer(gpu.as_ref(), &specs, 8, 16, DType::BF16).unwrap();
        let _ = m_cpu2.forward(&b_pre, &mut kc2).unwrap();
        let _ = m_gpu2.forward(&b_pre, &mut kg2).unwrap();
        for step in 0..2i32 {
            let b_dec = ForwardBatch {
                total_tokens: 2,
                input_ids: vec![10 + step as u32, 20 + step as u32],
                positions: vec![4 + step, 3 + step],
                slot_mapping: vec![4 + step, 19 + step],
                num_decode_seqs: 2,
                decode_seq_ids: vec![1, 2],
                decode_context_lens: vec![5 + step, 4 + step],
                decode_block_tables: vec![0, 1],
                decode_max_blocks: 1,
                last_token_indices: vec![0, 1],
                ..Default::default()
            };
            let g_cpu = m_cpu2.forward_greedy(&b_dec, &mut kc2).unwrap();
            let g_gpu = m_gpu2.forward_greedy(&b_dec, &mut kg2).unwrap();
            assert_eq!(g_cpu, g_gpu, "forward_greedy step {step} mismatch");
        }
    }

    #[test]
    fn test_inkling2_fused_sconv_add_residual_and_kv_norm_cache_cpu() {
        let cpu = CpuBackend::new();
        let t = 5usize;
        let c = 32usize;
        let k_sz = 4usize;
        let max_slots = 4usize;
        let qsl = vec![0i32, 3, 5];
        let slots = vec![2u32, 0u32];

        let x_v: Vec<f32> = (0..t * c).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let w_v: Vec<f32> = (0..c * k_sz).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
        let r_v: Vec<f32> = (0..t * c).map(|i| ((i % 13) as f32 - 6.0) * 0.15).collect();

        let to_bf16_tensor = |vals: &[f32], dims: &[usize]| -> Tensor {
            let b: Vec<u8> = vals
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
                .collect();
            cpu.from_host_bytes(&b, Shape::new(dims).unwrap(), DType::BF16).unwrap()
        };

        let mut x = to_bf16_tensor(&x_v, &[t, c]);
        let w = cpu.from_host_bytes(bytemuck::cast_slice(&w_v), Shape::new(&[c, k_sz]).unwrap(), DType::F32).unwrap();
        let res_in_bf16 = to_bf16_tensor(&r_v, &[t, c]);
        let qsl_t = cpu.from_host_bytes(bytemuck::cast_slice(&qsl), Shape::new(&[3]).unwrap(), DType::I32).unwrap();
        let sl_t = cpu.from_host_bytes(bytemuck::cast_slice(&slots), Shape::new(&[2]).unwrap(), DType::U32).unwrap();

        // Compare fused prefill (residual_in = Some, out_dt = None) against unfused sconv_static + add
        let mut pool_ref = cpu.alloc_zeros(Shape::new(&[max_slots, c, k_sz - 1]).unwrap(), DType::F32).unwrap();
        let mut conv_ref = cpu.alloc_zeros(Shape::new(&[t, c]).unwrap(), DType::F32).unwrap();
        cpu.inkling2_sconv_static(&x, &w, &mut pool_ref, &sl_t, Some(&qsl_t), 2, k_sz, &mut conv_ref).unwrap();

        let mut pool_fused = cpu.alloc_zeros(Shape::new(&[max_slots, c, k_sz - 1]).unwrap(), DType::F32).unwrap();
        let mut res_fused = cpu.alloc_zeros(Shape::new(&[t, c]).unwrap(), DType::F32).unwrap();
        cpu.inkling2_sconv_static_add_residual(
            &mut x, &w, &mut pool_fused, &sl_t, Some(&qsl_t), 2, k_sz, Some(&res_in_bf16), &mut res_fused, None, false,
        ).unwrap();

        let conv_ref_bytes = cpu.copy_to_host(&conv_ref).unwrap();
        let conv_ref_f: &[f32] = bytemuck::cast_slice(&conv_ref_bytes);
        let res_in_bytes = cpu.copy_to_host(&res_in_bf16).unwrap();
        let res_fused_bytes = cpu.copy_to_host(&res_fused).unwrap();
        let res_fused_f: &[f32] = bytemuck::cast_slice(&res_fused_bytes);
        for i in 0..t * c {
            let exp = read_f32_elem(&res_in_bytes, i, DType::BF16) + conv_ref_f[i];
            assert!((res_fused_f[i] - exp).abs() < 1e-5, "sconv prefill mismatch at {i}");
        }

        // Now decode step (residual_in = None, out_dt = Some)
        let mut x_d = to_bf16_tensor(&x_v[0..2 * c], &[2, c]);
        let mut conv_d_ref = cpu.alloc_zeros(Shape::new(&[2, c]).unwrap(), DType::F32).unwrap();
        cpu.inkling2_sconv_static(&x_d, &w, &mut pool_ref, &sl_t, None, 2, k_sz, &mut conv_d_ref).unwrap();
        let mut res_d_fused = cpu.from_host_bytes(bytemuck::cast_slice(&r_v[0..2 * c]), Shape::new(&[2, c]).unwrap(), DType::F32).unwrap();
        let mut out_d_fused = cpu.alloc_zeros(Shape::new(&[2, c]).unwrap(), DType::BF16).unwrap();
        cpu.inkling2_sconv_static_add_residual(
            &mut x_d, &w, &mut pool_fused, &sl_t, None, 2, k_sz, None, &mut res_d_fused, Some(&mut out_d_fused), false,
        ).unwrap();

        let conv_d_bytes = cpu.copy_to_host(&conv_d_ref).unwrap();
        let conv_d_f: &[f32] = bytemuck::cast_slice(&conv_d_bytes);
        let res_d_bytes = cpu.copy_to_host(&res_d_fused).unwrap();
        let res_d_f: &[f32] = bytemuck::cast_slice(&res_d_bytes);
        let out_d_bytes = cpu.copy_to_host(&out_d_fused).unwrap();
        for i in 0..2 * c {
            let exp = r_v[i] + conv_d_f[i];
            assert!((res_d_f[i] - exp).abs() < 1e-5);
            let out_val = read_f32_elem(&out_d_bytes, i, DType::BF16);
            assert!((out_val - bf16::from_f32(exp).to_f32()).abs() < 1e-5);
        }

        // KV norm and cache: compare against unfused l2_clip_scale + unweighted_rmsnorm + reshape_and_cache
        let kv_t = 3usize;
        let h_kv = 2usize;
        let d = 16usize;
        let bs = 4usize;
        let num_blks = 3usize;
        let k_vals: Vec<f32> = (0..kv_t * h_kv * d).map(|i| ((i % 23) as f32 - 11.0) * 0.4).collect();
        let v_vals: Vec<f32> = (0..kv_t * h_kv * d).map(|i| ((i % 19) as f32 - 9.0) * 0.25).collect();
        let slots_kv = vec![1i32, -1i32, 9i32];

        let mut k_ref = to_bf16_tensor(&k_vals, &[kv_t, h_kv, d]);
        let v_in = to_bf16_tensor(&v_vals, &[kv_t, h_kv, d]);
        let mut v_ref = cpu.alloc_zeros(Shape::new(&[kv_t, h_kv, d]).unwrap(), DType::BF16).unwrap();
        let sm_t = cpu.from_host_bytes(bytemuck::cast_slice(&slots_kv), Shape::new(&[kv_t]).unwrap(), DType::I32).unwrap();
        cpu.inkling2_l2_clip_scale(&mut k_ref, None, None, 5.0, 0.0, 1.0).unwrap();
        cpu.inkling2_unweighted_rmsnorm(&v_in, 1e-6, &mut v_ref).unwrap();
        let mut kc_ref = cpu.alloc_zeros(Shape::new(&[num_blks, h_kv, bs, d]).unwrap(), DType::BF16).unwrap();
        let mut vc_ref = cpu.alloc_zeros(Shape::new(&[num_blks, h_kv, bs, d]).unwrap(), DType::BF16).unwrap();
        cpu.reshape_and_cache(&k_ref, &v_ref, &mut kc_ref, &mut vc_ref, &sm_t, None).unwrap();

        let k_in = to_bf16_tensor(&k_vals, &[kv_t, h_kv, d]);
        let mut kc_fused = cpu.alloc_zeros(Shape::new(&[num_blks, h_kv, bs, d]).unwrap(), DType::BF16).unwrap();
        let mut vc_fused = cpu.alloc_zeros(Shape::new(&[num_blks, h_kv, bs, d]).unwrap(), DType::BF16).unwrap();
        cpu.inkling2_kv_norm_and_cache(&k_in, &v_in, &mut kc_fused, &mut vc_fused, &sm_t, 5.0, 1e-6, None).unwrap();

        let kc_r_b = cpu.copy_to_host(&kc_ref).unwrap();
        let kc_f_b = cpu.copy_to_host(&kc_fused).unwrap();
        let vc_r_b = cpu.copy_to_host(&vc_ref).unwrap();
        let vc_f_b = cpu.copy_to_host(&vc_fused).unwrap();
        for i in 0..kc_ref.numel() {
            let dk = (read_f32_elem(&kc_r_b, i, DType::BF16) - read_f32_elem(&kc_f_b, i, DType::BF16)).abs();
            let dv = (read_f32_elem(&vc_r_b, i, DType::BF16) - read_f32_elem(&vc_f_b, i, DType::BF16)).abs();
            assert!(dk < 2e-2, "k_cache mismatch at {i}: {dk}");
            assert!(dv < 2e-2, "v_cache mismatch at {i}: {dv}");
        }
    }

    #[test]
    fn test_inkling2_new_fusions_cpu() {
        let cpu = CpuBackend::new();

        // 1. router_topk_fused vs unfused cast_dtype + matmul + moe_topk_route
        let (t, h, e, top_k) = (3usize, 32usize, 16usize, 4usize);
        let x_v: Vec<f32> = (0..t * h).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let gw_v: Vec<f32> = (0..e * h).map(|i| ((i % 23) as f32 - 11.0) * 0.08).collect();
        let gb_v: Vec<f32> = (0..e).map(|i| (i as f32) * 0.02 - 0.15).collect();
        let x_b: Vec<u8> = x_v.iter().flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes()).collect();
        let x_t = cpu.from_host_bytes(&x_b, Shape::new(&[t, h]).unwrap(), DType::BF16).unwrap();
        let gw_t = cpu.from_host_bytes(bytemuck::cast_slice(&gw_v), Shape::new(&[e, h]).unwrap(), DType::F32).unwrap();
        let gb_t = cpu.from_host_bytes(bytemuck::cast_slice(&gb_v), Shape::new(&[e]).unwrap(), DType::F32).unwrap();

        let mut x_f32 = cpu.alloc_zeros(Shape::new(&[t, h]).unwrap(), DType::F32).unwrap();
        cpu.cast_dtype(&x_t, &mut x_f32).unwrap();
        let mut rlog = cpu.alloc_zeros(Shape::new(&[t, e]).unwrap(), DType::F32).unwrap();
        cpu.matmul(&x_f32, &gw_t, &mut rlog).unwrap();
        let mut ref_ids = cpu.alloc_zeros(Shape::new(&[t, top_k]).unwrap(), DType::U32).unwrap();
        let mut ref_wts = cpu.alloc_zeros(Shape::new(&[t, top_k]).unwrap(), DType::F32).unwrap();
        cpu.moe_topk_route(&rlog, Some(&gb_t), top_k, true, true, 2.5, &mut ref_ids, &mut ref_wts).unwrap();

        let mut f_ids = cpu.alloc_zeros(Shape::new(&[t, top_k]).unwrap(), DType::U32).unwrap();
        let mut f_wts = cpu.alloc_zeros(Shape::new(&[t, top_k]).unwrap(), DType::F32).unwrap();
        cpu.inkling2_router_topk_fused(&x_t, &gw_t, Some(&gb_t), top_k, true, true, 2.5, &mut f_ids, &mut f_wts).unwrap();
        assert_eq!(cpu.copy_to_host(&ref_ids).unwrap(), cpu.copy_to_host(&f_ids).unwrap());
        let rw_b = cpu.copy_to_host(&ref_wts).unwrap();
        let fw_b = cpu.copy_to_host(&f_wts).unwrap();
        for (a, b) in bytemuck::cast_slice::<u8, f32>(&rw_b).iter().zip(bytemuck::cast_slice::<u8, f32>(&fw_b)) {
            assert!((a - b).abs() < 1e-5, "router weight mismatch {a} vs {b}");
        }

        // 2. message_gate_fused vs unfused dual_rmsnorm_concat + matmul + fused_fg_message_gate
        let rank = 16usize;
        let hv: Vec<f32> = (0..t * h).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let mv: Vec<f32> = (0..t * h).map(|i| ((i % 13) as f32 - 6.0) * 0.12).collect();
        let dw_v: Vec<f32> = (0..rank * 2 * h).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
        let fw_v: Vec<f32> = (0..h * rank).map(|i| ((i % 9) as f32 - 4.0) * 0.06).collect();
        let gnw_v: Vec<f32> = (0..h * rank).map(|i| ((i % 7) as f32 - 3.0) * 0.07).collect();
        let ht = cpu.from_host_bytes(bytemuck::cast_slice(&hv), Shape::new(&[t, h]).unwrap(), DType::F32).unwrap();
        let mt = cpu.from_host_bytes(bytemuck::cast_slice(&mv), Shape::new(&[t, h]).unwrap(), DType::F32).unwrap();
        let dwt = cpu.from_host_bytes(bytemuck::cast_slice(&dw_v), Shape::new(&[rank, 2 * h]).unwrap(), DType::F32).unwrap();
        let fwt = cpu.from_host_bytes(bytemuck::cast_slice(&fw_v), Shape::new(&[h, rank]).unwrap(), DType::F32).unwrap();
        let gnwt = cpu.from_host_bytes(bytemuck::cast_slice(&gnw_v), Shape::new(&[h, rank]).unwrap(), DType::F32).unwrap();
        let mut cat = cpu.alloc_zeros(Shape::new(&[t, 2 * h]).unwrap(), DType::F32).unwrap();
        let mut down = cpu.alloc_zeros(Shape::new(&[t, rank]).unwrap(), DType::F32).unwrap();
        let mut mg_ref = cpu.alloc_zeros(Shape::new(&[t, h]).unwrap(), DType::F32).unwrap();
        let mut mg_fused = cpu.alloc_zeros(Shape::new(&[t, h]).unwrap(), DType::F32).unwrap();
        cpu.inkling2_dual_rmsnorm_concat(&ht, &mt, 1e-6, &mut cat).unwrap();
        cpu.matmul(&cat, &dwt, &mut down).unwrap();
        cpu.inkling2_fused_fg_message_gate(&ht, &mt, &down, &fwt, &gnwt, &mut mg_ref).unwrap();
        cpu.inkling2_message_gate_fused(&ht, &mt, &dwt, &fwt, &gnwt, 1e-6, &mut mg_fused).unwrap();
        let mgr_b = cpu.copy_to_host(&mg_ref).unwrap();
        let mgf_b = cpu.copy_to_host(&mg_fused).unwrap();
        for (a, b) in bytemuck::cast_slice::<u8, f32>(&mgr_b).iter().zip(bytemuck::cast_slice::<u8, f32>(&mgf_b)) {
            assert!((a - b).abs() < 1e-5, "message_gate mismatch {a} vs {b}");
        }

        // 3. attn_res_mix_rmsnorm vs unfused attn_res_mix + rmsnorm
        let qv: Vec<f32> = (0..3 * h).map(|i| ((i % 15) as f32 - 7.0) * 0.08).collect();
        let nwv: Vec<f32> = (0..h).map(|i| 0.75 + (i % 5) as f32 * 0.1).collect();
        let qt = cpu.from_host_bytes(bytemuck::cast_slice(&qv), Shape::new(&[3, h]).unwrap(), DType::F32).unwrap();
        let nwt = cpu.from_host_bytes(bytemuck::cast_slice(&nwv), Shape::new(&[h]).unwrap(), DType::F32).unwrap();
        let mut ar3 = cpu.alloc_zeros(Shape::new(&[3, t, h]).unwrap(), DType::F32).unwrap();
        cpu.inkling2_attn_res_mix(&[&ht, &mt], &qt, 1e-6, &mut ar3).unwrap();
        let mut r0 = cpu.alloc_zeros(Shape::new(&[t, h]).unwrap(), DType::BF16).unwrap();
        let mut r1 = cpu.alloc_zeros(Shape::new(&[t, h]).unwrap(), DType::BF16).unwrap();
        let mut r2 = cpu.alloc_zeros(Shape::new(&[t, h]).unwrap(), DType::BF16).unwrap();
        cpu.rmsnorm(&ar3.slice_outer(0, 1).unwrap().view_reshape(&[t, h]).unwrap(), &nwt, 1e-6, 0.0, &mut r0).unwrap();
        cpu.rmsnorm(&ar3.slice_outer(1, 2).unwrap().view_reshape(&[t, h]).unwrap(), &nwt, 1e-6, 0.0, &mut r1).unwrap();
        cpu.rmsnorm(&ar3.slice_outer(2, 3).unwrap().view_reshape(&[t, h]).unwrap(), &nwt, 1e-6, 0.0, &mut r2).unwrap();
        let mut f0 = cpu.alloc_zeros(Shape::new(&[t, h]).unwrap(), DType::BF16).unwrap();
        let mut f1 = cpu.alloc_zeros(Shape::new(&[t, h]).unwrap(), DType::BF16).unwrap();
        let mut f2 = cpu.alloc_zeros(Shape::new(&[t, h]).unwrap(), DType::BF16).unwrap();
        cpu.inkling2_attn_res_mix_rmsnorm(&[&ht, &mt], &qt, &[&nwt, &nwt, &nwt], 1e-6, &mut [&mut f0, &mut f1, &mut f2]).unwrap();
        for (ra, fa) in [(&r0, &f0), (&r1, &f1), (&r2, &f2)] {
            let rb = cpu.copy_to_host(ra).unwrap();
            let fb = cpu.copy_to_host(fa).unwrap();
            for i in 0..t * h {
                let d = (read_f32_elem(&rb, i, DType::BF16) - read_f32_elem(&fb, i, DType::BF16)).abs();
                assert!(d < 1e-4, "attn_res_mix_rmsnorm mismatch at {i}: {d}");
            }
        }

        // 4. inkling2_attn_res_msg_gate_rmsnorm (Q=3 full, shared_res_q=true, and queries=None)
        let mut amg_0 = cpu.alloc_zeros(Shape::new(&[t, h]).unwrap(), DType::BF16).unwrap();
        let mut amg_1 = cpu.alloc_zeros(Shape::new(&[t, h]).unwrap(), DType::BF16).unwrap();
        let mut amg_2 = cpu.alloc_zeros(Shape::new(&[t, h]).unwrap(), DType::BF16).unwrap();
        cpu.inkling2_attn_res_msg_gate_rmsnorm(
            &[&ht, &mt],
            Some(&qt),
            false,
            &[&mt, &mt, &mt],
            &[&dwt, &dwt, &dwt],
            &[&fwt, &fwt, &fwt],
            &[&gnwt, &gnwt, &gnwt],
            &[&nwt, &nwt, &nwt],
            1e-6,
            &mut [&mut amg_0, &mut amg_1, &mut amg_2],
        ).unwrap();
        let mut ref_0 = cpu.alloc_zeros(Shape::new(&[t, h]).unwrap(), DType::BF16).unwrap();
        let h_ar0 = ar3.slice_outer(0, 1).unwrap().view_reshape(&[t, h]).unwrap();
        cpu.inkling2_message_gate_fused(&h_ar0, &mt, &dwt, &fwt, &gnwt, 1e-6, &mut mg_ref).unwrap();
        cpu.rmsnorm(&mg_ref, &nwt, 1e-6, 0.0, &mut ref_0).unwrap();
        let ab = cpu.copy_to_host(&amg_0).unwrap();
        let rb = cpu.copy_to_host(&ref_0).unwrap();
        for i in 0..t * h {
            let d = (read_f32_elem(&ab, i, DType::BF16) - read_f32_elem(&rb, i, DType::BF16)).abs();
            assert!(d < 1e-4, "attn_res_msg_gate_rmsnorm q=0 mismatch at {i}: {d}");
        }

        cpu.inkling2_attn_res_msg_gate_rmsnorm(
            &[&ht],
            None,
            false,
            &[&mt],
            &[&dwt],
            &[&fwt],
            &[&gnwt],
            &[&nwt],
            1e-6,
            &mut [&mut amg_0],
        ).unwrap();
        cpu.inkling2_message_gate_fused(&ht, &mt, &dwt, &fwt, &gnwt, 1e-6, &mut mg_ref).unwrap();
        cpu.rmsnorm(&mg_ref, &nwt, 1e-6, 0.0, &mut ref_0).unwrap();
        let ab = cpu.copy_to_host(&amg_0).unwrap();
        let rb = cpu.copy_to_host(&ref_0).unwrap();
        for i in 0..t * h {
            let d = (read_f32_elem(&ab, i, DType::BF16) - read_f32_elem(&rb, i, DType::BF16)).abs();
            assert!(d < 1e-4, "attn_res_msg_gate_rmsnorm queries=None mismatch at {i}: {d}");
        }

        // 5. inkling2_kv_sconv_norm_cache CPU fallback test
        let kv_heads = 2usize;
        let hd = 16usize;
        let kv_dim = kv_heads * hd;
        let k_sz = 4usize;
        let hist = k_sz - 1;
        let b_sz = 8usize;
        let kp_v: Vec<f32> = (0..t * kv_dim).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
        let vp_v: Vec<f32> = (0..t * kv_dim).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
        let kw_v: Vec<f32> = (0..kv_dim * k_sz).map(|i| 0.1 + (i % 5) as f32 * 0.05).collect();
        let kp_t = cpu.from_host_bytes(bytemuck::cast_slice(&kp_v), Shape::new(&[t, kv_dim]).unwrap(), DType::F32).unwrap();
        let vp_t = cpu.from_host_bytes(bytemuck::cast_slice(&vp_v), Shape::new(&[t, kv_dim]).unwrap(), DType::F32).unwrap();
        let kwt = cpu.from_host_bytes(bytemuck::cast_slice(&kw_v), Shape::new(&[kv_dim, k_sz]).unwrap(), DType::F32).unwrap();
        let mut pool_k0 = cpu.alloc_zeros(Shape::new(&[t, kv_dim, hist]).unwrap(), DType::F32).unwrap();
        let mut pool_v0 = cpu.alloc_zeros(Shape::new(&[t, kv_dim, hist]).unwrap(), DType::F32).unwrap();
        let mut pool_k1 = cpu.alloc_zeros(Shape::new(&[t, kv_dim, hist]).unwrap(), DType::F32).unwrap();
        let mut pool_v1 = cpu.alloc_zeros(Shape::new(&[t, kv_dim, hist]).unwrap(), DType::F32).unwrap();
        let mut kc0 = cpu.alloc_zeros(Shape::new(&[2, kv_heads, b_sz, hd]).unwrap(), DType::BF16).unwrap();
        let mut vc0 = cpu.alloc_zeros(Shape::new(&[2, kv_heads, b_sz, hd]).unwrap(), DType::BF16).unwrap();
        let mut kc1 = cpu.alloc_zeros(Shape::new(&[2, kv_heads, b_sz, hd]).unwrap(), DType::BF16).unwrap();
        let mut vc1 = cpu.alloc_zeros(Shape::new(&[2, kv_heads, b_sz, hd]).unwrap(), DType::BF16).unwrap();
        let cslots = cpu.from_host_bytes(bytemuck::cast_slice(&[0u32, 1u32, 2u32]), Shape::new(&[t]).unwrap(), DType::U32).unwrap();
        let smap = cpu.from_host_bytes(bytemuck::cast_slice(&[2i32, 10i32, 15i32]), Shape::new(&[t]).unwrap(), DType::I32).unwrap();

        let mut kc_tmp = cpu.alloc_zeros(Shape::new(&[t, kv_dim]).unwrap(), DType::F32).unwrap();
        let mut vc_tmp = cpu.alloc_zeros(Shape::new(&[t, kv_dim]).unwrap(), DType::F32).unwrap();
        cpu.inkling2_sconv_static(&kp_t, &kwt, &mut pool_k0, &cslots, None, t, k_sz, &mut kc_tmp).unwrap();
        cpu.inkling2_sconv_static(&vp_t, &kwt, &mut pool_v0, &cslots, None, t, k_sz, &mut vc_tmp).unwrap();
        cpu.inkling2_kv_norm_and_cache(
            &kc_tmp.view_reshape(&[t, kv_heads, hd]).unwrap(),
            &vc_tmp.view_reshape(&[t, kv_heads, hd]).unwrap(),
            &mut kc0, &mut vc0, &smap, 2.0, 1e-6, None,
        ).unwrap();
        cpu.inkling2_kv_sconv_norm_cache(
            &kp_t, &vp_t, &kwt, None, &kwt, None,
            &mut pool_k1, &mut pool_v1, &cslots,
            &mut kc1, &mut vc1, &smap,
            kv_heads, hd, k_sz, 2.0, 1e-6, None,
        ).unwrap();
        assert_eq!(cpu.copy_to_host(&kc0).unwrap(), cpu.copy_to_host(&kc1).unwrap());
        assert_eq!(cpu.copy_to_host(&vc0).unwrap(), cpu.copy_to_host(&vc1).unwrap());
    }
}
