use crate::config::{HiddenAct, LayerKind, ModelConfig};
use crate::linear::{load_linear, try_fuse_linears, Linear, ParallelMode, WeightKind};
use crate::linear_attn::{GatedDeltaNetLayer, GdnStatePool, LightningLinearAttnLayer};
use crate::lora::{apply_lora_sgmv, LoraRegistry};
use crate::mamba2::Mamba2SsmLayer;
use crate::mla::MultiHeadLatentAttn;
use crate::moe::SparseMoE;
use crate::traits::{ForwardBatch, TextModel};
use rinfer_core::{
    read_f32_elem, write_f32_elem, Communicator, ComputeBackend, DType, KvCacheMode, Result,
    RinferError, RopeConfig, Shape, SingleDeviceComm, StepHandle, Tensor,
};
use rinfer_formats::{EitherWeight, LoraTarget, WeightSource};
use rinfer_kv::{KvBlockPool, KvLayerSpec};
use std::sync::{Arc, Mutex, RwLock};

/// Batched device-side sampling parameters passed to `DecoderTransformer::forward_sampled*`.
#[derive(Debug, Clone)]
pub struct GpuSampleRequest {
    pub history_tokens: Vec<u32>,
    pub history_counts: Vec<u32>,
    pub hist_stride: usize,
    pub rep_penalties: Vec<f32>,
    pub freq_penalties: Vec<f32>,
    pub pres_penalties: Vec<f32>,
    pub apply_penalties: bool,
    pub bitmask: Option<Vec<u32>>,
    pub mask_words: usize,
    pub temperatures: Vec<f32>,
    pub top_ks: Vec<u32>,
    pub top_ps: Vec<f32>,
    pub min_ps: Vec<f32>,
    pub seeds: Vec<u64>,
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum QwenStage {
    Embed = 0,
    PreNorm = 1,
    Gdn = 2,
    Attn = 3,
    PostAttnNorm = 4,
    Mlp = 5,
    Moe = 6,
    PostFfn = 7,
    LmHead = 8,
}

const QWEN_NUM_STAGES: usize = 9;

#[inline]
fn qwen_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("RINFER_QWEN_PROFILE").as_deref() == Ok("1"))
}

struct QwenProfiler {
    events: Vec<(Option<QwenStage>, Box<dyn std::any::Any + Send + Sync>)>,
}

impl QwenProfiler {
    fn new(backend: &dyn ComputeBackend) -> Result<Option<Self>> {
        let Some(ev) = backend.inkling2_record_event()? else {
            return Ok(None);
        };
        let mut events = Vec::with_capacity(512);
        events.push((None, ev));
        Ok(Some(Self { events }))
    }

    fn mark(&mut self, backend: &dyn ComputeBackend, stage: QwenStage) -> Result<()> {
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
        backend.end_step_and_sync()?;
        let mut ms = [0.0f64; QWEN_NUM_STAGES];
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
            "[qwen_profile] t={t} prefill={p_toks} decode={d_seqs} total={total:.3}ms ({:.4}ms/tok) | \
             embed={:.3}ms pre_norm={:.3}ms gdn={:.3}ms attn={:.3}ms post_attn={:.3}ms \
             mlp={:.3}ms moe={:.3}ms post_ffn={:.3}ms lm_head={:.3}ms",
            total * inv_t,
            ms[QwenStage::Embed as usize],
            ms[QwenStage::PreNorm as usize],
            ms[QwenStage::Gdn as usize],
            ms[QwenStage::Attn as usize],
            ms[QwenStage::PostAttnNorm as usize],
            ms[QwenStage::Mlp as usize],
            ms[QwenStage::Moe as usize],
            ms[QwenStage::PostFfn as usize],
            ms[QwenStage::LmHead as usize],
        );
        Ok(())
    }
}

struct ScratchPool {
    slots: [Option<StepScratchpad>; 2],
    next_slot: usize,
}

impl ScratchPool {
    fn new() -> Self {
        Self {
            slots: [None, None],
            next_slot: 0,
        }
    }
}

struct StepScratchpad {
    cap_t: usize,
    cap_out: usize,
    max_blocks_cap: usize,
    h: usize,
    q_dim: usize,
    kv_dim: usize,
    inter_local: usize,
    vocab_size: usize,
    gdn_conv_dim: usize,
    gdn_val_dim: usize,
    gdn_v_heads: usize,
    dt: DType,
    hidden_buf: Tensor,
    ids_buf: Tensor,
    pos_buf: Tensor,
    slot_buf: Tensor,
    prefill_q_starts_buf: Tensor,
    prefill_seq_lens_buf: Tensor,
    prefill_bt_buf: Tensor,
    decode_ctx_lens_buf: Tensor,
    decode_bt_buf: Tensor,
    gdn_p_slots_buf: Tensor,
    gdn_d_slots_buf: Tensor,
    gdn_qkvz_buf: Tensor,
    gdn_ab_buf: Tensor,
    gdn_conv_out_buf: Tensor,
    gdn_val_buf: Tensor,
    select_idx_buf: Tensor,
    argmax_ids_buf: Tensor,
    sample_temps_buf: Tensor,
    sample_top_ks_buf: Tensor,
    sample_top_ps_buf: Tensor,
    sample_min_ps_buf: Tensor,
    sample_seeds_buf: Tensor,
    norm_buf: Tensor,
    qkv_buf: Tensor,
    q_buf: Tensor,
    k_buf: Tensor,
    v_buf: Tensor,
    q_gate_buf: Tensor,
    attn_out: Tensor,
    attn_gated: Tensor,
    proj_out: Tensor,
    gate_up_buf: Tensor,
    gate_tmp: Tensor,
    up_tmp: Tensor,
    mlp_act: Tensor,
    final_norm_buf: Tensor,
    logits_buf: Tensor,
}

impl StepScratchpad {
    #[allow(clippy::too_many_arguments)]
    fn new(
        b: &dyn ComputeBackend,
        cap_t: usize,
        cap_out: usize,
        max_blocks_cap: usize,
        h: usize,
        q_dim: usize,
        kv_dim: usize,
        inter_local: usize,
        vocab_size: usize,
        gdn_dims: (usize, usize, usize),
        dt: DType,
    ) -> Result<Self> {
        let qd = q_dim.max(1);
        let kvd = kv_dim.max(1);
        let il = inter_local.max(1);
        let mb = max_blocks_cap.max(1);
        let vs = vocab_size.max(1);
        let co = cap_out.max(1);
        let (gdn_conv_dim, gdn_val_dim, gdn_v_heads) = gdn_dims;
        let gqkvz = (gdn_conv_dim + gdn_val_dim).max(1);
        let gab = (2 * gdn_v_heads).max(1);
        let gconv = gdn_conv_dim.max(1);
        let gval = gdn_val_dim.max(1);
        Ok(Self {
            cap_t,
            cap_out: co,
            max_blocks_cap: mb,
            h,
            q_dim,
            kv_dim,
            inter_local,
            vocab_size: vs,
            gdn_conv_dim,
            gdn_val_dim,
            gdn_v_heads,
            dt,
            hidden_buf: b.alloc(Shape::new(&[cap_t, h])?, dt)?,
            ids_buf: b.alloc(Shape::new(&[cap_t])?, DType::U32)?,
            pos_buf: b.alloc(Shape::new(&[cap_t])?, DType::I32)?,
            slot_buf: b.alloc(Shape::new(&[cap_t])?, DType::I32)?,
            prefill_q_starts_buf: b.alloc(Shape::new(&[cap_t + 1])?, DType::I32)?,
            prefill_seq_lens_buf: b.alloc(Shape::new(&[cap_t])?, DType::I32)?,
            prefill_bt_buf: b.alloc(Shape::new(&[cap_t * mb])?, DType::I32)?,
            decode_ctx_lens_buf: b.alloc(Shape::new(&[cap_t])?, DType::I32)?,
            decode_bt_buf: b.alloc(Shape::new(&[cap_t * mb])?, DType::I32)?,
            gdn_p_slots_buf: b.alloc(Shape::new(&[cap_t])?, DType::U32)?,
            gdn_d_slots_buf: b.alloc(Shape::new(&[cap_t])?, DType::U32)?,
            gdn_qkvz_buf: b.alloc(Shape::new(&[cap_t, gqkvz])?, dt)?,
            gdn_ab_buf: b.alloc(Shape::new(&[cap_t, gab])?, dt)?,
            gdn_conv_out_buf: b.alloc(Shape::new(&[cap_t, gconv])?, DType::F32)?,
            gdn_val_buf: b.alloc(Shape::new(&[cap_t, gval])?, dt)?,
            select_idx_buf: b.alloc(Shape::new(&[co])?, DType::U32)?,
            argmax_ids_buf: b.alloc(Shape::new(&[co])?, DType::U32)?,
            sample_temps_buf: b.alloc(Shape::new(&[co])?, DType::F32)?,
            sample_top_ks_buf: b.alloc(Shape::new(&[co])?, DType::U32)?,
            sample_top_ps_buf: b.alloc(Shape::new(&[co])?, DType::F32)?,
            sample_min_ps_buf: b.alloc(Shape::new(&[co])?, DType::F32)?,
            sample_seeds_buf: b.alloc(Shape::new(&[co])?, DType::I64)?,
            norm_buf: b.alloc(Shape::new(&[cap_t, h])?, dt)?,
            qkv_buf: b.alloc(Shape::new(&[cap_t, 2 * qd + 2 * kvd])?, dt)?,
            q_buf: b.alloc(Shape::new(&[cap_t, qd])?, dt)?,
            k_buf: b.alloc(Shape::new(&[cap_t, kvd])?, dt)?,
            v_buf: b.alloc(Shape::new(&[cap_t, kvd])?, dt)?,
            q_gate_buf: b.alloc(Shape::new(&[cap_t, qd])?, dt)?,
            attn_out: b.alloc(Shape::new(&[cap_t, qd])?, dt)?,
            attn_gated: b.alloc(Shape::new(&[cap_t, qd])?, dt)?,
            proj_out: b.alloc(Shape::new(&[cap_t, h])?, dt)?,
            gate_up_buf: b.alloc(Shape::new(&[cap_t, 2 * il])?, dt)?,
            gate_tmp: b.alloc(Shape::new(&[cap_t, il])?, dt)?,
            up_tmp: b.alloc(Shape::new(&[cap_t, il])?, dt)?,
            mlp_act: b.alloc(Shape::new(&[cap_t, il])?, dt)?,
            final_norm_buf: b.alloc(Shape::new(&[co, h])?, dt)?,
            logits_buf: b.alloc(Shape::new(&[co, vs])?, dt)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn matches(
        &self,
        t: usize,
        req_out: usize,
        req_blocks: usize,
        h: usize,
        q_dim: usize,
        kv_dim: usize,
        inter_local: usize,
        vocab_size: usize,
        gdn_dims: (usize, usize, usize),
        dt: DType,
    ) -> bool {
        self.cap_t >= t
            && self.cap_out >= req_out
            && self.max_blocks_cap >= req_blocks
            && self.h == h
            && self.q_dim >= q_dim
            && self.kv_dim >= kv_dim
            && self.inter_local >= inter_local
            && self.vocab_size == vocab_size.max(1)
            && self.gdn_conv_dim >= gdn_dims.0
            && self.gdn_val_dim >= gdn_dims.1
            && self.gdn_v_heads >= gdn_dims.2
            && self.dt == dt
    }
}

enum QkvProj {
    Fused(Linear),
    FusedQkSeparateV { qk: Linear, v: Linear },
    Unfused { q: Linear, k: Linear, v: Linear },
    KEqV { q: Linear, k: Linear },
    QOnlySharedKv(Linear),
}

enum MlpProj {
    Fused(Linear),
    Unfused { gate: Linear, up: Linear },
}

struct DenseMlpLayer {
    gate_up: MlpProj,
    down_proj: Linear,
    inter_local: usize,
}

struct StandardGqaLayer {
    local_q_heads: usize,
    local_kv_heads: usize,
    head_dim: usize,
    qkv: QkvProj,
    q_has_interleaved_gate: bool,
    q_gate_proj: Option<Linear>,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    o_proj: Linear,
    rope_cfg: RopeConfig,
    is_nope: bool,
    kv_shared: bool,
    sliding_window: Option<usize>,
    attn_scale: f32,
    attn_temp_tuning: Option<(f32, f32)>,
    attention_sinks: Option<Vec<f32>>,
}

enum TokenMixer {
    StandardGqa(Box<StandardGqaLayer>),
    Mla(Box<MultiHeadLatentAttn>),
    GatedDeltaNet(Box<GatedDeltaNetLayer>),
    LightningLinear(Box<LightningLinearAttnLayer>),
    Mamba2(Box<Mamba2SsmLayer>),
}

enum ChannelMixer {
    DenseMlp(DenseMlpLayer),
    SparseMoE(Box<SparseMoE>),
    ParallelDenseAndMoE {
        dense: DenseMlpLayer,
        moe: Box<SparseMoE>,
        pre_ffn_norm: Option<Tensor>,
        post_ffn_norm_1: Option<Tensor>,
        post_ffn_norm_2: Option<Tensor>,
    },
}

struct TransformerLayer {
    input_layernorm: Tensor,
    token_mixer: TokenMixer,
    post_attention_layernorm: Tensor,
    pre_feedforward_layernorm: Option<Tensor>,
    post_feedforward_layernorm: Option<Tensor>,
    channel_mixer: ChannelMixer,
    layer_scalar: Option<f32>,
}

/// Composable 2026 Transformer Decoder supporting Llama 3/4, Qwen 2/3/3.5/3.6/3.8/Next,
/// Gemma 2/3/4, DeepSeek-V3/V4, GLM-5, Kimi K2/K3, GPT-OSS, Mistral-3, Nemotron-3, Granite-4,
/// MiniMax-M2/M3, ERNIE-4.5/5, SmolLM3, Cohere2, and Jamba with TP & PP.
pub struct DecoderTransformer {
    pub config: ModelConfig,
    pub backend: Arc<dyn ComputeBackend>,
    pub tp_comm: Arc<dyn Communicator>,
    pub pp_comm: Arc<dyn Communicator>,
    pub ep_comm: Arc<dyn Communicator>,
    pub start_layer: usize,
    pub end_layer: usize,
    pub local_q_heads: usize,
    pub local_kv_heads: usize,
    pub max_q_dim: usize,
    pub max_kv_dim: usize,
    embed_tokens: Option<WeightKind>,
    layers: Vec<TransformerLayer>,
    final_norm: Option<Tensor>,
    lm_head: Option<Linear>,
    score_head: Option<Linear>,
    scratch: Mutex<ScratchPool>,
    gdn_pool: Option<Mutex<GdnStatePool>>,
    gdn_layer_indices: Vec<Option<usize>>,
    gdn_dims: (usize, usize, usize),
    pub lora_registry: RwLock<LoraRegistry>,
}

fn build_gdn_pool(
    layers: &[TransformerLayer],
    backend: &dyn ComputeBackend,
) -> Result<(Option<Mutex<GdnStatePool>>, Vec<Option<usize>>, (usize, usize, usize))> {
    let mut indices = vec![None; layers.len()];
    let mut gdn_count = 0usize;
    let mut first: Option<(usize, usize, usize, usize, usize, usize)> = None;
    for (i, l) in layers.iter().enumerate() {
        if let TokenMixer::GatedDeltaNet(gdn) = &l.token_mixer {
            indices[i] = Some(gdn_count);
            gdn_count += 1;
            if first.is_none() {
                first = Some((
                    gdn.conv_dim(),
                    gdn.val_dim(),
                    gdn.conv_kernel_size,
                    gdn.num_v_heads,
                    gdn.k_head_dim,
                    gdn.v_head_dim,
                ));
            }
        }
    }
    if let Some((cd, vd, ck, vh, khd, vhd)) = first {
        let default_slots = if gdn_count >= 32 { 20 } else { 64 };
        let max_slots = std::env::var("RINFER_GDN_MAX_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(default_slots);
        let pool = GdnStatePool::new(gdn_count, cd, ck, vh, khd, vhd, max_slots, backend)?;
        Ok((Some(Mutex::new(pool)), indices, (cd, vd, vh)))
    } else {
        Ok((None, indices, (0, 0, 0)))
    }
}

fn make_synth_tensor(
    b: &dyn ComputeBackend,
    rows: usize,
    cols: usize,
    salt: u64,
    dt: DType,
) -> Result<Tensor> {
    make_synth_tensor_pub(b, rows, cols, salt, dt)
}

pub(crate) fn make_synth_tensor_pub(
    b: &dyn ComputeBackend,
    rows: usize,
    cols: usize,
    salt: u64,
    dt: DType,
) -> Result<Tensor> {
    let n = rows * cols;
    let mut vals = Vec::with_capacity(n);
    let mut st = salt.wrapping_mul(6364136223846793005).wrapping_add(1) | 1;
    let scale = 1.0f32 / (cols as f32).sqrt().max(1.0);
    for _ in 0..n {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (((st >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        vals.push(u * scale * 0.5);
    }
    let f = b.from_host_bytes(bytemuck::cast_slice(&vals), Shape::new(&[rows, cols])?, DType::F32)?;
    if dt == DType::F32 {
        Ok(f)
    } else {
        let mut o = b.alloc(Shape::new(&[rows, cols])?, dt)?;
        b.cast_dtype(&f, &mut o)?;
        Ok(o)
    }
}

fn make_synth_ones(b: &dyn ComputeBackend, len: usize, dt: DType) -> Result<Tensor> {
    let f = b.from_host_bytes(
        bytemuck::cast_slice(&vec![1.0f32; len]),
        Shape::new(&[len])?,
        DType::F32,
    )?;
    if dt == DType::F32 {
        Ok(f)
    } else {
        let mut o = b.alloc(Shape::new(&[len])?, dt)?;
        b.cast_dtype(&f, &mut o)?;
        Ok(o)
    }
}

fn load_qk_norm(
    source: &WeightSource,
    key: &str,
    offset: f32,
    backend: &dyn ComputeBackend,
) -> Result<Option<Tensor>> {
    if !source.contains(key) {
        return Ok(None);
    }
    let t = source.load_tensor(key, backend)?;
    if offset == 0.0 {
        return Ok(Some(t));
    }
    let dt = t.dtype;
    let n = t.numel();
    let raw = backend.copy_to_host(&t)?;
    let mut shifted = vec![0u8; raw.len()];
    for i in 0..n {
        write_f32_elem(&mut shifted, i, dt, read_f32_elem(&raw, i, dt) + offset);
    }
    Ok(Some(backend.from_host_bytes(&shifted, t.shape, dt)?))
}

fn layer_rope_cfg(config: &ModelConfig, kind: LayerKind, head_dim: usize) -> RopeConfig {
    let is_global = kind.is_global_attention();
    let theta = if is_global {
        config.global_rope_theta.unwrap_or(config.rope_theta)
    } else {
        config.rope_theta
    };
    let partial = if is_global {
        config
            .global_partial_rotary_factor
            .unwrap_or(config.partial_rotary_factor)
    } else {
        config.partial_rotary_factor
    };
    let mut rot_dim = ((head_dim as f32) * partial.clamp(0.05, 1.0)).round() as usize;
    rot_dim = (rot_dim & !1usize).max(2).min(head_dim);
    RopeConfig {
        theta,
        rotary_dim: rot_dim,
        style: config.rope_style,
        scaling: config.rope_scaling.clone(),
    }
}

impl DecoderTransformer {
    pub fn kv_layer_specs(&self) -> Vec<KvLayerSpec> {
        self.kv_layer_specs_with_mode(KvCacheMode::Standard)
    }

    pub fn kv_layer_specs_with_mode(&self, kv_mode: KvCacheMode) -> Vec<KvLayerSpec> {
        self.config.kv_layer_specs_with_mode(
            self.start_layer,
            self.end_layer,
            self.tp_comm.world_size(),
            kv_mode,
        )
    }

    pub fn load(
        config: ModelConfig,
        source: &WeightSource,
        backend: Arc<dyn ComputeBackend>,
        tp_comm: Arc<dyn Communicator>,
        pp_comm: Arc<dyn Communicator>,
    ) -> Result<Self> {
        Self::load_with_ep(
            config,
            source,
            backend,
            tp_comm,
            pp_comm,
            Arc::new(SingleDeviceComm),
        )
    }

    pub fn load_with_ep(
        config: ModelConfig,
        source: &WeightSource,
        backend: Arc<dyn ComputeBackend>,
        tp_comm: Arc<dyn Communicator>,
        pp_comm: Arc<dyn Communicator>,
        ep_comm: Arc<dyn Communicator>,
    ) -> Result<Self> {
        let tp_rank = tp_comm.rank();
        let tp_size = tp_comm.world_size();
        let pp_rank = pp_comm.rank();
        let pp_size = pp_comm.world_size();
        let ep_rank = ep_comm.rank();
        let ep_size = ep_comm.world_size();

        if config.num_attention_heads % tp_size != 0 {
            return Err(RinferError::ConfigError(format!(
                "q_heads {} not divisible by tp_size={tp_size}",
                config.num_attention_heads
            )));
        }

        let layers_per_stage = config.num_hidden_layers.div_ceil(pp_size);
        let start_layer = (pp_rank * layers_per_stage).min(config.num_hidden_layers);
        let end_layer = ((pp_rank + 1) * layers_per_stage).min(config.num_hidden_layers);
        let num_local = end_layer - start_layer;

        let local_q_heads = config.num_attention_heads / tp_size;
        let local_kv_heads = config.layer_kv_heads(0, tp_size);

        let embed_tokens = if pp_rank == 0 {
            let emb_key = if source.contains("model.embed_tokens.weight") {
                "model.embed_tokens.weight"
            } else {
                "model.language_model.embed_tokens.weight"
            };
            Some(match source.load_dense_or_quant(emb_key, backend.as_ref())? {
                EitherWeight::Dense(t) => WeightKind::Dense(t),
                EitherWeight::Quantized(q) => WeightKind::Quantized(q),
            })
        } else {
            None
        };

        let prefix_root = if source.contains("model.layers.0.input_layernorm.weight") {
            "model"
        } else {
            "model.language_model"
        };

        let mut max_q_dim = 1usize;
        let mut max_kv_dim = 1usize;
        let mut layers = Vec::with_capacity(num_local);

        for l in start_layer..end_layer {
            let p = format!("{prefix_root}.layers.{l}");
            let input_layernorm =
                source.load_tensor(&format!("{p}.input_layernorm.weight"), backend.as_ref())?;
            let kind = config.effective_layer_kind(l);

            let token_mixer = match kind {
                LayerKind::MultiHeadLatentAttn => TokenMixer::Mla(Box::new(
                    MultiHeadLatentAttn::load(
                        source,
                        &p,
                        local_q_heads,
                        config.q_lora_rank,
                        config.kv_lora_rank.unwrap_or(512),
                        config.qk_nope_head_dim,
                        config.qk_rope_head_dim,
                        config.v_head_dim,
                        layer_rope_cfg(&config, kind, config.qk_rope_head_dim.max(2)),
                        config.rms_norm_eps,
                        tp_rank,
                        tp_size,
                        backend.as_ref(),
                    )?,
                )),
                LayerKind::GatedDeltaNet => TokenMixer::GatedDeltaNet(Box::new(
                    GatedDeltaNetLayer::load(
                        source,
                        &p,
                        config.linear_num_key_heads.max(1),
                        config.linear_num_value_heads.max(1),
                        config.linear_key_head_dim.max(1),
                        config.linear_value_head_dim.max(1),
                        config.linear_conv_kernel_dim,
                        num_local,
                        tp_rank,
                        tp_size,
                        backend.as_ref(),
                    )?,
                )),
                LayerKind::Mamba2 => TokenMixer::Mamba2(Box::new(Mamba2SsmLayer::load(
                    source,
                    &p,
                    config.mamba_num_heads.max(1),
                    config.mamba_head_dim.max(1),
                    config.ssm_state_size,
                    config.mamba_d_conv,
                    config.mamba_n_groups,
                    num_local,
                    tp_rank,
                    tp_size,
                    backend.as_ref(),
                )?)),
                LayerKind::LightningLinearAttn => {
                    return Err(RinferError::Unsupported(
                        "LightningLinearAttn real checkpoint loading requires checkpoint inspection".into(),
                    ));
                }
                _ => {
                    let hd = config.layer_head_dim(l);
                    let kv_h = config.layer_kv_heads(l, tp_size);
                    max_q_dim = max_q_dim.max(local_q_heads * hd);
                    max_kv_dim = max_kv_dim.max(kv_h * hd);

                    let q_lin = load_linear(
                        source,
                        &format!("{p}.self_attn.q_proj"),
                        config.attention_bias,
                        ParallelMode::ColumnParallel,
                        tp_rank,
                        tp_size,
                        backend.as_ref(),
                    )?;
                    let q_has_interleaved_gate =
                        config.attn_output_gate && q_lin.out_features == 2 * (local_q_heads * hd);

                    let is_shared = config
                        .kv_shared_source_global(l)
                        .is_some_and(|sg| sg >= start_layer && sg < l);
                    let qkv = if is_shared && !source.contains(&format!("{p}.self_attn.k_proj.weight")) {
                        QkvProj::QOnlySharedKv(q_lin)
                    } else if config.attention_k_eq_v && !source.contains(&format!("{p}.self_attn.v_proj.weight")) {
                        let k_lin = load_linear(
                            source,
                            &format!("{p}.self_attn.k_proj"),
                            config.attention_bias,
                            ParallelMode::ColumnParallel,
                            tp_rank,
                            tp_size,
                            backend.as_ref(),
                        )?;
                        QkvProj::KEqV { q: q_lin, k: k_lin }
                    } else {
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
                        match try_fuse_linears(vec![q_lin, k_lin, v_lin], backend.as_ref())? {
                            Ok(fused) => QkvProj::Fused(fused),
                            Err(mut v) => {
                                let vp = v.pop().unwrap();
                                let kp = v.pop().unwrap();
                                let qp = v.pop().unwrap();
                                if !q_has_interleaved_gate {
                                    match try_fuse_linears(vec![qp, kp], backend.as_ref())? {
                                        Ok(qk) => QkvProj::FusedQkSeparateV { qk, v: vp },
                                        Err(mut v2) => {
                                            let kp2 = v2.pop().unwrap();
                                            let qp2 = v2.pop().unwrap();
                                            QkvProj::Unfused { q: qp2, k: kp2, v: vp }
                                        }
                                    }
                                } else {
                                    QkvProj::Unfused { q: qp, k: kp, v: vp }
                                }
                            }
                        }
                    };

                    let q_gate_proj = if config.attn_output_gate
                        && !q_has_interleaved_gate
                        && source.contains(&format!("{p}.self_attn.q_gate_proj.weight"))
                    {
                        Some(load_linear(
                            source,
                            &format!("{p}.self_attn.q_gate_proj"),
                            config.attention_bias,
                            ParallelMode::ColumnParallel,
                            tp_rank,
                            tp_size,
                            backend.as_ref(),
                        )?)
                    } else {
                        None
                    };

                    let q_norm = load_qk_norm(
                        source,
                        &format!("{p}.self_attn.q_norm.weight"),
                        config.rms_norm_offset,
                        backend.as_ref(),
                    )?;
                    let k_norm = if !is_shared {
                        load_qk_norm(
                            source,
                            &format!("{p}.self_attn.k_norm.weight"),
                            config.rms_norm_offset,
                            backend.as_ref(),
                        )?
                    } else {
                        None
                    };
                    let o_proj = load_linear(
                        source,
                        &format!("{p}.self_attn.o_proj"),
                        config.attention_bias,
                        ParallelMode::RowParallel,
                        tp_rank,
                        tp_size,
                        backend.as_ref(),
                    )?;
                    let attention_sinks = if config.attention_sinks
                        && source.contains(&format!("{p}.self_attn.sinks"))
                    {
                        let st = source.load_tensor(&format!("{p}.self_attn.sinks"), backend.as_ref())?;
                        let raw = backend.copy_to_host(&st)?;
                        Some((0..st.numel()).map(|i| read_f32_elem(&raw, i, st.dtype)).collect())
                    } else {
                        None
                    };

                    let attn_scale = if let Some(sc) = config.query_pre_attn_scalar {
                        1.0 / sc.sqrt()
                    } else {
                        1.0 / (hd as f32).sqrt()
                    };
                    let layer_swa = match kind {
                        LayerKind::SlidingAttention => config.sliding_window,
                        LayerKind::ChunkedAttention => config.attention_chunk_size,
                        _ => None,
                    };
                    let attn_temp_tuning = if config.attn_temperature_tuning && kind == LayerKind::NoPeAttention {
                        Some((config.attn_scale_factor, config.floor_scale))
                    } else {
                        None
                    };

                    TokenMixer::StandardGqa(Box::new(StandardGqaLayer {
                        local_q_heads,
                        local_kv_heads: kv_h,
                        head_dim: hd,
                        qkv,
                        q_has_interleaved_gate,
                        q_gate_proj,
                        q_norm,
                        k_norm,
                        o_proj,
                        rope_cfg: layer_rope_cfg(&config, kind, hd),
                        is_nope: kind == LayerKind::NoPeAttention,
                        kv_shared: is_shared,
                        sliding_window: layer_swa,
                        attn_scale,
                        attn_temp_tuning,
                        attention_sinks,
                    }))
                }
            };

            let post_attention_layernorm = source
                .load_tensor(&format!("{p}.post_attention_layernorm.weight"), backend.as_ref())?;
            let pre_feedforward_layernorm = if source.contains(&format!("{p}.pre_feedforward_layernorm.weight")) {
                Some(source.load_tensor(&format!("{p}.pre_feedforward_layernorm.weight"), backend.as_ref())?)
            } else {
                None
            };
            let post_feedforward_layernorm = if source.contains(&format!("{p}.post_feedforward_layernorm.weight")) {
                Some(source.load_tensor(&format!("{p}.post_feedforward_layernorm.weight"), backend.as_ref())?)
            } else {
                None
            };

            let load_dense = || -> Result<DenseMlpLayer> {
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
                let inter_local = gate_lin.out_features;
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
                Ok(DenseMlpLayer {
                    gate_up,
                    down_proj,
                    inter_local,
                })
            };

            let channel_mixer = if config.is_moe_layer(l) && config.parallel_dense_and_moe {
                let dense = load_dense()?;
                let moe = SparseMoE::load_ep(
                    source,
                    &p,
                    config.hidden_size,
                    config.moe_intermediate_size.unwrap_or(config.intermediate_size),
                    config.shared_expert_intermediate_size,
                    config.num_experts,
                    config.num_experts_per_tok,
                    config.moe_router_kind,
                    config.moe_has_e_score_correction_bias,
                    config.moe_norm_topk_prob,
                    config.moe_routed_scaling_factor,
                    config.moe_swiglu_limit,
                    config.hidden_act,
                    tp_rank,
                    tp_size,
                    ep_rank,
                    ep_size,
                    backend.as_ref(),
                )?;
                ChannelMixer::ParallelDenseAndMoE {
                    dense,
                    moe: Box::new(moe),
                    pre_ffn_norm: None,
                    post_ffn_norm_1: None,
                    post_ffn_norm_2: None,
                }
            } else if config.is_moe_layer(l) {
                ChannelMixer::SparseMoE(Box::new(SparseMoE::load_ep(
                    source,
                    &p,
                    config.hidden_size,
                    config.moe_intermediate_size.unwrap_or(config.intermediate_size),
                    config.shared_expert_intermediate_size,
                    config.num_experts,
                    config.num_experts_per_tok,
                    config.moe_router_kind,
                    config.moe_has_e_score_correction_bias,
                    config.moe_norm_topk_prob,
                    config.moe_routed_scaling_factor,
                    config.moe_swiglu_limit,
                    config.hidden_act,
                    tp_rank,
                    tp_size,
                    ep_rank,
                    ep_size,
                    backend.as_ref(),
                )?))
            } else {
                ChannelMixer::DenseMlp(load_dense()?)
            };

            layers.push(TransformerLayer {
                input_layernorm,
                token_mixer,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                post_feedforward_layernorm,
                channel_mixer,
                layer_scalar: None,
            });
            backend.end_step_and_sync()?;
        }

        let (final_norm, lm_head, score_head) = if pp_rank == pp_size - 1 {
            let norm_key = if source.contains(&format!("{prefix_root}.norm.weight")) {
                format!("{prefix_root}.norm.weight")
            } else {
                "model.norm.weight".into()
            };
            let norm = source.load_tensor(&norm_key, backend.as_ref())?;
            let score = if source.contains("score.weight") {
                Some(load_linear(
                    source,
                    "score",
                    false,
                    ParallelMode::Replicated,
                    tp_rank,
                    tp_size,
                    backend.as_ref(),
                )?)
            } else if source.contains("classifier.weight") {
                Some(load_linear(
                    source,
                    "classifier",
                    false,
                    ParallelMode::Replicated,
                    tp_rank,
                    tp_size,
                    backend.as_ref(),
                )?)
            } else {
                None
            };
            let head = if source.contains("lm_head.weight") {
                Some(load_linear(
                    source,
                    "lm_head",
                    false,
                    ParallelMode::Replicated,
                    tp_rank,
                    tp_size,
                    backend.as_ref(),
                )?)
            } else if config.tie_word_embeddings {
                let emb_w = match &embed_tokens {
                    Some(WeightKind::Dense(t)) => EitherWeight::Dense(t.clone()),
                    Some(WeightKind::Quantized(q)) => EitherWeight::Quantized(q.clone()),
                    None => source.load_dense_or_quant(
                        &format!("{prefix_root}.embed_tokens.weight"),
                        backend.as_ref(),
                    )?,
                };
                Some(match emb_w {
                    EitherWeight::Dense(t) => Linear::from_dense(t, None, ParallelMode::Replicated)?,
                    EitherWeight::Quantized(q) => Linear::from_quantized(q, None, ParallelMode::Replicated),
                })
            } else if score.is_some() {
                None
            } else {
                return Err(RinferError::FormatError(
                    "missing lm_head.weight and tie_word_embeddings is false".into(),
                ));
            };
            (Some(norm), head, score)
        } else {
            (None, None, None)
        };

        let (gdn_pool, gdn_layer_indices, gdn_dims) = build_gdn_pool(&layers, backend.as_ref())?;

        Ok(Self {
            config,
            backend,
            tp_comm,
            pp_comm,
            ep_comm,
            start_layer,
            end_layer,
            local_q_heads,
            local_kv_heads,
            max_q_dim,
            max_kv_dim,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            score_head,
            scratch: Mutex::new(ScratchPool::new()),
            gdn_pool,
            gdn_layer_indices,
            gdn_dims,
            lora_registry: RwLock::new(LoraRegistry::new()),
        })
    }

    /// Builds a deterministic synthetic transformer (or TP/EP/PP shard) supporting ALL 2026
    /// layer types (`GatedDeltaNet`, `Mamba2`, `LightningLinearAttn`, `MLA`, `Gemma 4`, `Llama 4`, `GPT-OSS`, `SparseMoE`).
    pub fn from_synthetic(
        config: ModelConfig,
        backend: Arc<dyn ComputeBackend>,
        tp_comm: Arc<dyn Communicator>,
        pp_comm: Arc<dyn Communicator>,
        seed: u64,
    ) -> Result<Self> {
        Self::from_synthetic_with_ep(
            config,
            backend,
            tp_comm,
            pp_comm,
            Arc::new(SingleDeviceComm),
            seed,
        )
    }

    pub fn from_synthetic_with_ep(
        config: ModelConfig,
        backend: Arc<dyn ComputeBackend>,
        tp_comm: Arc<dyn Communicator>,
        pp_comm: Arc<dyn Communicator>,
        ep_comm: Arc<dyn Communicator>,
        seed: u64,
    ) -> Result<Self> {
        let tp_rank = tp_comm.rank();
        let tp_size = tp_comm.world_size();
        let pp_rank = pp_comm.rank();
        let pp_size = pp_comm.world_size();
        let ep_rank = ep_comm.rank();
        let ep_size = ep_comm.world_size();
        let dt = config.compute_dtype;

        let layers_per_stage = config.num_hidden_layers.div_ceil(pp_size);
        let start_layer = (pp_rank * layers_per_stage).min(config.num_hidden_layers);
        let end_layer = ((pp_rank + 1) * layers_per_stage).min(config.num_hidden_layers);
        let num_local = end_layer - start_layer;

        let local_q_heads = config.num_attention_heads / tp_size;
        let local_kv_heads = config.layer_kv_heads(0, tp_size);
        let h = config.hidden_size;
        let inter_full = config.intermediate_size;
        let inter_local = inter_full / tp_size;

        let make_col = |full_out: usize, in_f: usize, salt: u64| -> Result<Linear> {
            let full = make_synth_tensor(backend.as_ref(), full_out, in_f, salt, dt)?;
            if tp_size == 1 {
                Linear::from_dense(full, None, ParallelMode::ColumnParallel)
            } else {
                let s = full_out / tp_size;
                let sub = full.slice_outer(tp_rank * s, (tp_rank + 1) * s)?;
                let mut cp = backend.alloc(Shape::new(&[s, in_f])?, dt)?;
                backend.copy_tensor(&sub, &mut cp)?;
                Linear::from_dense(cp, None, ParallelMode::ColumnParallel)
            }
        };
        let make_row = |out_f: usize, full_in: usize, salt: u64| -> Result<Linear> {
            let mut st = salt.wrapping_mul(6364136223846793005).wrapping_add(1) | 1;
            let scale = 1.0f32 / (full_in as f32).sqrt().max(1.0);
            let s_in = full_in / tp_size;
            let c0 = tp_rank * s_in;
            let mut vals = vec![0.0f32; out_f * s_in];
            for r in 0..out_f {
                for c in 0..full_in {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = (((st >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
                    if c >= c0 && c < c0 + s_in {
                        vals[r * s_in + (c - c0)] = u * scale * 0.5;
                    }
                }
            }
            let f = backend.from_host_bytes(bytemuck::cast_slice(&vals), Shape::new(&[out_f, s_in])?, DType::F32)?;
            let t = if dt == DType::F32 { f } else {
                let mut o = backend.alloc(Shape::new(&[out_f, s_in])?, dt)?;
                backend.cast_dtype(&f, &mut o)?;
                o
            };
            Linear::from_dense(t, None, ParallelMode::RowParallel)
        };

        let embed_tokens = if pp_rank == 0 {
            Some(WeightKind::Dense(make_synth_tensor(
                backend.as_ref(),
                config.vocab_size,
                h,
                seed + 1,
                dt,
            )?))
        } else {
            None
        };

        let mut max_q_dim = 1usize;
        let mut max_kv_dim = 1usize;
        let mut layers = Vec::with_capacity(num_local);

        for l in start_layer..end_layer {
            let ls = seed + (l as u64 + 1) * 100;
            let kind = config.effective_layer_kind(l);

            let token_mixer = match kind {
                LayerKind::MultiHeadLatentAttn => TokenMixer::Mla(Box::new(
                    MultiHeadLatentAttn::from_synthetic(
                        h,
                        local_q_heads,
                        config.q_lora_rank,
                        config.kv_lora_rank.unwrap_or(16),
                        config.qk_nope_head_dim.max(8),
                        config.qk_rope_head_dim.max(8),
                        config.v_head_dim.max(8),
                        layer_rope_cfg(&config, kind, config.qk_rope_head_dim.max(8)),
                        config.rms_norm_eps,
                        tp_rank,
                        tp_size,
                        backend.as_ref(),
                        dt,
                        ls,
                    )?,
                )),
                LayerKind::GatedDeltaNet => TokenMixer::GatedDeltaNet(Box::new(
                    GatedDeltaNetLayer::from_synthetic(
                        h,
                        config.linear_num_key_heads.max(2),
                        config.linear_num_value_heads.max(4),
                        config.linear_key_head_dim.max(8),
                        config.linear_value_head_dim.max(8),
                        config.linear_conv_kernel_dim.max(2),
                        num_local,
                        backend.as_ref(),
                        dt,
                        ls,
                    )?,
                )),
                LayerKind::LightningLinearAttn => TokenMixer::LightningLinear(Box::new(
                    LightningLinearAttnLayer::from_synthetic(
                        h,
                        config.num_attention_heads.max(2),
                        config.head_dim.max(8),
                        num_local,
                        backend.as_ref(),
                        dt,
                        ls,
                    )?,
                )),
                LayerKind::Mamba2 => TokenMixer::Mamba2(Box::new(
                    Mamba2SsmLayer::from_synthetic(
                        h,
                        config.mamba_num_heads.max(4),
                        config.mamba_head_dim.max(8),
                        config.ssm_state_size.max(8),
                        config.mamba_d_conv.max(2),
                        config.mamba_n_groups.max(1),
                        num_local,
                        backend.as_ref(),
                        dt,
                        ls,
                    )?,
                )),
                _ => {
                    let hd = config.layer_head_dim(l);
                    let full_kv_h = if kind.is_global_attention() {
                        config.num_global_key_value_heads.unwrap_or(config.num_key_value_heads)
                    } else {
                        config.num_key_value_heads
                    };
                    let kv_h = config.layer_kv_heads(l, tp_size);
                    max_q_dim = max_q_dim.max(local_q_heads * hd);
                    max_kv_dim = max_kv_dim.max(kv_h * hd);

                    let q = make_col(config.num_attention_heads * hd, h, ls + 1)?;
                    let is_shared = config
                        .kv_shared_source_global(l)
                        .is_some_and(|sg| sg >= start_layer && sg < l);
                    let qkv = if is_shared {
                        QkvProj::QOnlySharedKv(q)
                    } else if config.attention_k_eq_v {
                        let k = make_col(full_kv_h * hd, h, ls + 2)?;
                        QkvProj::KEqV { q, k }
                    } else {
                        let k = make_col(full_kv_h * hd, h, ls + 2)?;
                        let v = make_col(full_kv_h * hd, h, ls + 3)?;
                        match try_fuse_linears(vec![q, k, v], backend.as_ref())? {
                            Ok(f) => QkvProj::Fused(f),
                            Err(mut vec) => {
                                let vp = vec.pop().unwrap();
                                let kp = vec.pop().unwrap();
                                let qp = vec.pop().unwrap();
                                QkvProj::Unfused { q: qp, k: kp, v: vp }
                            }
                        }
                    };
                    let q_gate_proj = if config.attn_output_gate {
                        Some(make_col(config.num_attention_heads * hd, h, ls + 15)?)
                    } else {
                        None
                    };
                    let o_proj = make_row(h, config.num_attention_heads * hd, ls + 4)?;
                    let layer_swa = match kind {
                        LayerKind::SlidingAttention => config.sliding_window,
                        LayerKind::ChunkedAttention => config.attention_chunk_size,
                        _ => None,
                    };
                    let attention_sinks = if config.attention_sinks {
                        Some((0..local_q_heads).map(|qh| 0.2 * (qh as f32 + 1.0)).collect())
                    } else {
                        None
                    };
                    TokenMixer::StandardGqa(Box::new(StandardGqaLayer {
                        local_q_heads,
                        local_kv_heads: kv_h,
                        head_dim: hd,
                        qkv,
                        q_has_interleaved_gate: false,
                        q_gate_proj,
                        q_norm: if config.use_qk_norm {
                            Some(make_synth_ones(backend.as_ref(), hd, dt)?)
                        } else {
                            None
                        },
                        k_norm: if config.use_qk_norm && !is_shared {
                            Some(make_synth_ones(backend.as_ref(), hd, dt)?)
                        } else {
                            None
                        },
                        o_proj,
                        rope_cfg: layer_rope_cfg(&config, kind, hd),
                        is_nope: kind == LayerKind::NoPeAttention,
                        kv_shared: is_shared,
                        sliding_window: layer_swa,
                        attn_scale: 1.0 / (hd as f32).sqrt(),
                        attn_temp_tuning: if config.attn_temperature_tuning && kind == LayerKind::NoPeAttention {
                            Some((config.attn_scale_factor, config.floor_scale))
                        } else {
                            None
                        },
                        attention_sinks,
                    }))
                }
            };

            let mk_dense = || -> Result<DenseMlpLayer> {
                let gate = make_col(inter_full, h, ls + 5)?;
                let up = make_col(inter_full, h, ls + 6)?;
                let gate_up = match try_fuse_linears(vec![gate, up], backend.as_ref())? {
                    Ok(f) => MlpProj::Fused(f),
                    Err(mut vec) => {
                        let u = vec.pop().unwrap();
                        let g = vec.pop().unwrap();
                        MlpProj::Unfused { gate: g, up: u }
                    }
                };
                Ok(DenseMlpLayer {
                    gate_up,
                    down_proj: make_row(h, inter_full, ls + 7)?,
                    inter_local,
                })
            };

            let channel_mixer = if config.is_moe_layer(l) && config.parallel_dense_and_moe {
                let dense = mk_dense()?;
                let moe = SparseMoE::from_synthetic_ep(
                    h,
                    config.moe_intermediate_size.unwrap_or(inter_full),
                    config.shared_expert_intermediate_size,
                    config.num_experts,
                    config.num_experts_per_tok,
                    config.moe_router_kind,
                    config.moe_has_e_score_correction_bias,
                    config.moe_norm_topk_prob,
                    config.moe_routed_scaling_factor,
                    config.moe_swiglu_limit,
                    config.hidden_act,
                    tp_rank,
                    tp_size,
                    ep_rank,
                    ep_size,
                    backend.as_ref(),
                    dt,
                    ls + 50,
                )?;
                ChannelMixer::ParallelDenseAndMoE {
                    dense,
                    moe: Box::new(moe),
                    pre_ffn_norm: Some(make_synth_ones(backend.as_ref(), h, dt)?),
                    post_ffn_norm_1: Some(make_synth_ones(backend.as_ref(), h, dt)?),
                    post_ffn_norm_2: Some(make_synth_ones(backend.as_ref(), h, dt)?),
                }
            } else if config.is_moe_layer(l) {
                ChannelMixer::SparseMoE(Box::new(SparseMoE::from_synthetic_ep(
                    h,
                    config.moe_intermediate_size.unwrap_or(inter_full),
                    config.shared_expert_intermediate_size,
                    config.num_experts,
                    config.num_experts_per_tok,
                    config.moe_router_kind,
                    config.moe_has_e_score_correction_bias,
                    config.moe_norm_topk_prob,
                    config.moe_routed_scaling_factor,
                    config.moe_swiglu_limit,
                    config.hidden_act,
                    tp_rank,
                    tp_size,
                    ep_rank,
                    ep_size,
                    backend.as_ref(),
                    dt,
                    ls + 50,
                )?))
            } else {
                ChannelMixer::DenseMlp(mk_dense()?)
            };

            layers.push(TransformerLayer {
                input_layernorm: make_synth_ones(backend.as_ref(), h, dt)?,
                token_mixer,
                post_attention_layernorm: make_synth_ones(backend.as_ref(), h, dt)?,
                pre_feedforward_layernorm: None,
                post_feedforward_layernorm: None,
                channel_mixer,
                layer_scalar: if config.use_gemma4_norms { Some(1.0) } else { None },
            });
        }

        let (final_norm, lm_head) = if pp_rank == pp_size - 1 {
            (
                Some(make_synth_ones(backend.as_ref(), h, dt)?),
                Some(Linear::from_dense(
                    make_synth_tensor(backend.as_ref(), config.vocab_size, h, seed + 999, dt)?,
                    None,
                    ParallelMode::Replicated,
                )?),
            )
        } else {
            (None, None)
        };

        let (gdn_pool, gdn_layer_indices, gdn_dims) = build_gdn_pool(&layers, backend.as_ref())?;

        Ok(Self {
            config,
            backend,
            tp_comm,
            pp_comm,
            ep_comm,
            start_layer,
            end_layer,
            local_q_heads,
            local_kv_heads,
            max_q_dim,
            max_kv_dim,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            score_head: None,
            scratch: Mutex::new(ScratchPool::new()),
            gdn_pool,
            gdn_layer_indices,
            gdn_dims,
            lora_registry: RwLock::new(LoraRegistry::new()),
        })
    }

    pub fn with_synthetic_score_head(mut self, num_labels: usize) -> Result<Self> {
        let w = make_synth_tensor(
            self.backend.as_ref(),
            num_labels.max(1),
            self.config.hidden_size,
            9991,
            self.config.compute_dtype,
        )?;
        self.score_head = Some(Linear::from_dense(w, None, ParallelMode::Replicated)?);
        Ok(self)
    }

    pub fn has_score_head(&self) -> bool {
        self.score_head.is_some()
    }

    pub fn free_gdn_slot(&self, seq_id: u64) {
        if let Some(ref pool_mx) = self.gdn_pool {
            if let Ok(mut pool) = pool_mx.lock() {
                pool.free_slot(seq_id);
            }
        }
    }

    pub fn active_gdn_slots(&self) -> usize {
        self.gdn_pool
            .as_ref()
            .and_then(|mx| mx.lock().ok())
            .map_or(0, |pool| pool.active_count())
    }
}

impl StandardGqaLayer {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        b: &dyn ComputeBackend,
        tp_comm: &dyn Communicator,
        norm_buf: &Tensor,
        pos_t: &Tensor,
        slot_t: &Tensor,
        batch: &ForwardBatch,
        global_l: usize,
        local_l: usize,
        rms_eps: f32,
        prefill_meta: Option<&(Tensor, Tensor, Tensor)>,
        decode_meta: Option<&(Tensor, Tensor)>,
        kv_pool: &mut KvBlockPool,
        qkv_scratch: &mut Tensor,
        q_scratch: &mut Tensor,
        k_scratch: &mut Tensor,
        v_scratch: &mut Tensor,
        q_gate_scratch: &mut Tensor,
        attn_scratch: &mut Tensor,
        attn_gated_scratch: &mut Tensor,
        proj_out: &mut Tensor,
        lora_reg: &LoraRegistry,
    ) -> Result<()> {
        let t = norm_buf.shape.dim(0)?;
        let dt = norm_buf.dtype;
        let hd = self.head_dim;
        let q_dim = self.local_q_heads * hd;
        let kv_dim = self.local_kv_heads * hd;
        let p_toks = batch.num_prefill_tokens;

        let has_lora = batch.lora_ids.is_some() && !lora_reg.is_empty();
        let is_tq3 = kv_pool.is_turboquant3(local_l);
        let can_fuse_qkv_cache = matches!(self.qkv, QkvProj::Fused(_))
            && !self.q_has_interleaved_gate
            && !has_lora
            && !self.kv_shared
            && batch.positions_3d.is_none()
            && hd <= 256
            && !is_tq3;
        let mut did_fused_cache = false;
        let mut q_buf;
        let mut k_buf;
        let mut v_buf;
        let mut gate_buf = q_gate_scratch
            .view_reshape(&[t * q_gate_scratch.shape.dim(1)?])?
            .slice_outer(0, t * q_dim)?
            .view_reshape(&[t, q_dim])?;
        let attn_out = attn_scratch
            .view_reshape(&[t * attn_scratch.shape.dim(1)?])?
            .slice_outer(0, t * q_dim)?
            .view_reshape(&[t, q_dim])?;

        match &self.qkv {
            QkvProj::Fused(lin) => {
                if self.q_has_interleaved_gate {
                    let total_qkv = 2 * q_dim + 2 * kv_dim;
                    let mut qkv_buf = qkv_scratch
                        .view_reshape(&[t * qkv_scratch.shape.dim(1)?])?
                        .slice_outer(0, t * total_qkv)?
                        .view_reshape(&[t, total_qkv])?;
                    lin.forward(b, tp_comm, norm_buf, &mut qkv_buf)?;
                    q_buf = q_scratch.view_reshape(&[t * q_scratch.shape.dim(1)?])?.slice_outer(0, t * q_dim)?.view_reshape(&[t, q_dim])?;
                    k_buf = k_scratch.view_reshape(&[t * k_scratch.shape.dim(1)?])?.slice_outer(0, t * kv_dim)?.view_reshape(&[t, kv_dim])?;
                    v_buf = v_scratch.view_reshape(&[t * v_scratch.shape.dim(1)?])?.slice_outer(0, t * kv_dim)?.view_reshape(&[t, kv_dim])?;
                    b.split_qgate_kv(
                        &qkv_buf,
                        q_dim,
                        hd,
                        kv_dim,
                        &mut q_buf,
                        &mut gate_buf,
                        Some(&mut k_buf),
                        Some(&mut v_buf),
                    )?;
                } else {
                    let total_qkv = q_dim + 2 * kv_dim;
                    let mut qkv_buf = qkv_scratch
                        .view_reshape(&[t * qkv_scratch.shape.dim(1)?])?
                        .slice_outer(0, t * total_qkv)?
                        .view_reshape(&[t, total_qkv])?;
                    lin.forward(b, tp_comm, norm_buf, &mut qkv_buf)?;
                    if can_fuse_qkv_cache {
                        q_buf = q_scratch.view_reshape(&[t * q_scratch.shape.dim(1)?])?.slice_outer(0, t * q_dim)?.view_reshape(&[t, q_dim])?;
                        k_buf = k_scratch.view_reshape(&[t * k_scratch.shape.dim(1)?])?.slice_outer(0, t * kv_dim)?.view_reshape(&[t, kv_dim])?;
                        v_buf = v_scratch.view_reshape(&[t * v_scratch.shape.dim(1)?])?.slice_outer(0, t * kv_dim)?.view_reshape(&[t, kv_dim])?;
                        let mut q_3d_fused = q_buf.view_reshape(&[t, self.local_q_heads, hd])?;
                        let eff_rope = if self.is_nope {
                            let mut rc = self.rope_cfg.clone();
                            rc.rotary_dim = 0;
                            rc
                        } else {
                            self.rope_cfg.clone()
                        };
                        b.fused_qkv_norm_rope_cache(
                            &qkv_buf,
                            self.q_norm.as_ref(),
                            self.k_norm.as_ref(),
                            pos_t,
                            slot_t,
                            &eff_rope,
                            rms_eps,
                            self.attn_temp_tuning,
                            kv_pool.kv_scale,
                            self.local_q_heads,
                            self.local_kv_heads,
                            hd,
                            &mut q_3d_fused,
                            &mut kv_pool.k_caches[local_l],
                            &mut kv_pool.v_caches[local_l],
                        )?;
                        did_fused_cache = true;
                    } else {
                        let elem_b = dt.size_bytes();
                        let zero_copy_views = t == 1
                            && !has_lora
                            && ((q_dim * elem_b) & 15) == 0
                            && ((kv_dim * elem_b) & 15) == 0;
                        if zero_copy_views {
                            let qkv_1d = qkv_buf.view_reshape(&[total_qkv])?;
                            q_buf = qkv_1d.slice_outer(0, q_dim)?.view_reshape(&[1, q_dim])?;
                            k_buf = qkv_1d.slice_outer(q_dim, q_dim + kv_dim)?.view_reshape(&[1, kv_dim])?;
                            v_buf = qkv_1d.slice_outer(q_dim + kv_dim, total_qkv)?.view_reshape(&[1, kv_dim])?;
                        } else {
                            q_buf = q_scratch.view_reshape(&[t * q_scratch.shape.dim(1)?])?.slice_outer(0, t * q_dim)?.view_reshape(&[t, q_dim])?;
                            k_buf = k_scratch.view_reshape(&[t * k_scratch.shape.dim(1)?])?.slice_outer(0, t * kv_dim)?.view_reshape(&[t, kv_dim])?;
                            v_buf = v_scratch.view_reshape(&[t * v_scratch.shape.dim(1)?])?.slice_outer(0, t * kv_dim)?.view_reshape(&[t, kv_dim])?;
                            b.split_qkv(&qkv_buf, q_dim, kv_dim, kv_dim, &mut q_buf, &mut k_buf, &mut v_buf)?;
                        }
                    }
                }
            }
            QkvProj::FusedQkSeparateV { qk, v } => {
                let total_qk = q_dim + kv_dim;
                let mut qk_buf = qkv_scratch
                    .view_reshape(&[t * qkv_scratch.shape.dim(1)?])?
                    .slice_outer(0, t * total_qk)?
                    .view_reshape(&[t, total_qk])?;
                qk.forward(b, tp_comm, norm_buf, &mut qk_buf)?;
                v_buf = v_scratch
                    .view_reshape(&[t * v_scratch.shape.dim(1)?])?
                    .slice_outer(0, t * kv_dim)?
                    .view_reshape(&[t, kv_dim])?;
                v.forward(b, tp_comm, norm_buf, &mut v_buf)?;
                let elem_b = dt.size_bytes();
                let zero_copy_views = t == 1
                    && !has_lora
                    && ((q_dim * elem_b) & 15) == 0
                    && ((kv_dim * elem_b) & 15) == 0;
                if zero_copy_views {
                    let qk_1d = qk_buf.view_reshape(&[total_qk])?;
                    q_buf = qk_1d.slice_outer(0, q_dim)?.view_reshape(&[1, q_dim])?;
                    k_buf = qk_1d.slice_outer(q_dim, total_qk)?.view_reshape(&[1, kv_dim])?;
                } else {
                    q_buf = q_scratch
                        .view_reshape(&[t * q_scratch.shape.dim(1)?])?
                        .slice_outer(0, t * q_dim)?
                        .view_reshape(&[t, q_dim])?;
                    k_buf = k_scratch
                        .view_reshape(&[t * k_scratch.shape.dim(1)?])?
                        .slice_outer(0, t * kv_dim)?
                        .view_reshape(&[t, kv_dim])?;
                    b.split_qkv(&qk_buf, q_dim, kv_dim, 0, &mut q_buf, &mut k_buf, &mut v_buf)?;
                }
            }
            QkvProj::Unfused { q, k, v } => {
                q_buf = q_scratch.view_reshape(&[t * q_scratch.shape.dim(1)?])?.slice_outer(0, t * q_dim)?.view_reshape(&[t, q_dim])?;
                k_buf = k_scratch.view_reshape(&[t * k_scratch.shape.dim(1)?])?.slice_outer(0, t * kv_dim)?.view_reshape(&[t, kv_dim])?;
                v_buf = v_scratch.view_reshape(&[t * v_scratch.shape.dim(1)?])?.slice_outer(0, t * kv_dim)?.view_reshape(&[t, kv_dim])?;
                if self.q_has_interleaved_gate {
                    let mut q2_buf = qkv_scratch
                        .view_reshape(&[t * qkv_scratch.shape.dim(1)?])?
                        .slice_outer(0, t * 2 * q_dim)?
                        .view_reshape(&[t, 2 * q_dim])?;
                    q.forward(b, tp_comm, norm_buf, &mut q2_buf)?;
                    b.split_qgate_kv(&q2_buf, q_dim, hd, 0, &mut q_buf, &mut gate_buf, None, None)?;
                } else {
                    q.forward(b, tp_comm, norm_buf, &mut q_buf)?;
                }
                k.forward(b, tp_comm, norm_buf, &mut k_buf)?;
                v.forward(b, tp_comm, norm_buf, &mut v_buf)?;
            }
            QkvProj::KEqV { q, k } => {
                q_buf = q_scratch.view_reshape(&[t * q_scratch.shape.dim(1)?])?.slice_outer(0, t * q_dim)?.view_reshape(&[t, q_dim])?;
                k_buf = k_scratch.view_reshape(&[t * k_scratch.shape.dim(1)?])?.slice_outer(0, t * kv_dim)?.view_reshape(&[t, kv_dim])?;
                v_buf = v_scratch.view_reshape(&[t * v_scratch.shape.dim(1)?])?.slice_outer(0, t * kv_dim)?.view_reshape(&[t, kv_dim])?;
                if self.q_has_interleaved_gate {
                    let mut q2_buf = qkv_scratch
                        .view_reshape(&[t * qkv_scratch.shape.dim(1)?])?
                        .slice_outer(0, t * 2 * q_dim)?
                        .view_reshape(&[t, 2 * q_dim])?;
                    q.forward(b, tp_comm, norm_buf, &mut q2_buf)?;
                    b.split_qgate_kv(&q2_buf, q_dim, hd, 0, &mut q_buf, &mut gate_buf, None, None)?;
                } else {
                    q.forward(b, tp_comm, norm_buf, &mut q_buf)?;
                }
                k.forward(b, tp_comm, norm_buf, &mut k_buf)?;
                b.copy_tensor(&k_buf, &mut v_buf)?;
            }
            QkvProj::QOnlySharedKv(q) => {
                q_buf = q_scratch.view_reshape(&[t * q_scratch.shape.dim(1)?])?.slice_outer(0, t * q_dim)?.view_reshape(&[t, q_dim])?;
                k_buf = k_scratch.view_reshape(&[t * k_scratch.shape.dim(1)?])?.slice_outer(0, t * kv_dim)?.view_reshape(&[t, kv_dim])?;
                v_buf = v_scratch.view_reshape(&[t * v_scratch.shape.dim(1)?])?.slice_outer(0, t * kv_dim)?.view_reshape(&[t, kv_dim])?;
                if self.q_has_interleaved_gate {
                    let mut q2_buf = qkv_scratch
                        .view_reshape(&[t * qkv_scratch.shape.dim(1)?])?
                        .slice_outer(0, t * 2 * q_dim)?
                        .view_reshape(&[t, 2 * q_dim])?;
                    q.forward(b, tp_comm, norm_buf, &mut q2_buf)?;
                    b.split_qgate_kv(&q2_buf, q_dim, hd, 0, &mut q_buf, &mut gate_buf, None, None)?;
                } else {
                    q.forward(b, tp_comm, norm_buf, &mut q_buf)?;
                }
            }
        }

        if let Some(lids) = batch.lora_ids.as_deref() {
            if !lora_reg.is_empty() {
                apply_lora_sgmv(
                    b,
                    tp_comm,
                    Some(lids),
                    lora_reg,
                    global_l,
                    LoraTarget::QProj,
                    norm_buf,
                    &mut q_buf,
                    false,
                )?;
                if !matches!(self.qkv, QkvProj::QOnlySharedKv(_)) {
                    apply_lora_sgmv(
                        b,
                        tp_comm,
                        Some(lids),
                        lora_reg,
                        global_l,
                        LoraTarget::KProj,
                        norm_buf,
                        &mut k_buf,
                        false,
                    )?;
                    if matches!(
                        self.qkv,
                        QkvProj::Fused(_) | QkvProj::FusedQkSeparateV { .. } | QkvProj::Unfused { .. }
                    ) {
                        apply_lora_sgmv(
                            b,
                            tp_comm,
                            Some(lids),
                            lora_reg,
                            global_l,
                            LoraTarget::VProj,
                            norm_buf,
                            &mut v_buf,
                            false,
                        )?;
                    }
                }
            }
        }

        let mut q_3d = q_buf.view_reshape(&[t, self.local_q_heads, hd])?;
        let mut k_3d = k_buf.view_reshape(&[t, self.local_kv_heads, hd])?;
        let v_3d = v_buf.view_reshape(&[t, self.local_kv_heads, hd])?;

        if !did_fused_cache {
            if !self.is_nope {
                if batch.positions_3d.is_some() {
                    b.mrope(
                        &mut q_3d,
                        &mut k_3d,
                        self.q_norm.as_ref(),
                        if self.kv_shared { None } else { self.k_norm.as_ref() },
                        pos_t,
                        &self.rope_cfg,
                        rms_eps,
                    )?;
                } else {
                    b.qk_norm_rope(
                        &mut q_3d,
                        &mut k_3d,
                        self.q_norm.as_ref(),
                        if self.kv_shared { None } else { self.k_norm.as_ref() },
                        pos_t,
                        &self.rope_cfg,
                        rms_eps,
                    )?;
                }
            } else if let (Some(qn), Some(kn)) = (&self.q_norm, &self.k_norm) {
                let mut q2 = q_3d.view_reshape(&[t * self.local_q_heads, hd])?;
                let q_in = q2.clone();
                b.rmsnorm(&q_in, qn, rms_eps, 0.0, &mut q2)?;
                if !self.kv_shared {
                    let mut k2 = k_3d.view_reshape(&[t * self.local_kv_heads, hd])?;
                    let k_in = k2.clone();
                    b.rmsnorm(&k_in, kn, rms_eps, 0.0, &mut k2)?;
                }
            }

            // Llama 4 iRoPE position-dependent query temperature tuning
            if let Some((sf, fl)) = self.attn_temp_tuning {
                let qb = b.copy_to_host(&q_3d)?;
                let mut scaled = vec![0u8; qb.len()];
                for ti in 0..t {
                    let p = batch.positions[ti] as f32;
                    let mult = 1.0 + sf * (((p + 1.0) / fl).floor().max(1.0)).ln().max(0.0);
                    for elem in 0..(self.local_q_heads * hd) {
                        let idx = ti * self.local_q_heads * hd + elem;
                        write_f32_elem(&mut scaled, idx, dt, read_f32_elem(&qb, idx, dt) * mult);
                    }
                }
                let st = b.from_host_bytes(&scaled, q_3d.shape, dt)?;
                b.copy_tensor(&st, &mut q_3d)?;
            }

            if !self.kv_shared {
                if is_tq3 {
                    b.reshape_and_cache_tq3(
                        &k_3d,
                        &v_3d,
                        &mut kv_pool.k_caches[local_l],
                        &mut kv_pool.v_caches[local_l],
                        slot_t,
                        hd,
                    )?;
                } else {
                    b.reshape_and_cache(
                        &k_3d,
                        &v_3d,
                        &mut kv_pool.k_caches[local_l],
                        &mut kv_pool.v_caches[local_l],
                        slot_t,
                        kv_pool.kv_scale,
                    )?;
                }
            }
        }

        let mut attn_3d = attn_out.view_reshape(&[t, self.local_q_heads, hd])?;
        if let Some(sinks) = &self.attention_sinks {
            self.forward_with_sinks(b, &q_3d, batch, local_l, kv_pool, sinks, &mut attn_3d)?;
        } else {
            if let Some((q_starts, seq_lens, p_bt)) = prefill_meta {
                let qp = q_3d.slice_outer(0, p_toks)?;
                let mut op = attn_3d.slice_outer(0, p_toks)?;
                if let Some(ref tree_mask) = batch.tree_attn_mask {
                    let mw = batch.tree_mask_words.max(1);
                    let mask_t = b.from_host_bytes(
                        bytemuck::cast_slice(tree_mask),
                        Shape::new(&[p_toks, mw])?,
                        DType::U32,
                    )?;
                    let prefix_len = batch
                        .prefill_seq_lens
                        .first()
                        .copied()
                        .unwrap_or(p_toks as i32)
                        .max(0) as usize;
                    let prefix_len = prefix_len.saturating_sub(p_toks);
                    b.paged_attention_tree(
                        &qp,
                        &kv_pool.k_caches[local_l],
                        &kv_pool.v_caches[local_l],
                        p_bt,
                        prefix_len,
                        &mask_t,
                        self.attn_scale,
                        self.sliding_window,
                        None,
                        kv_pool.kv_scale,
                        &mut op,
                    )?;
                } else if is_tq3 {
                    b.paged_attention_tq3_prefill(
                        &qp,
                        &kv_pool.k_caches[local_l],
                        &kv_pool.v_caches[local_l],
                        p_bt,
                        q_starts,
                        seq_lens,
                        hd,
                        self.attn_scale,
                        self.sliding_window,
                        None,
                        &mut op,
                    )?;
                } else {
                    b.paged_attention_prefill(
                        &qp,
                        &kv_pool.k_caches[local_l],
                        &kv_pool.v_caches[local_l],
                        p_bt,
                        q_starts,
                        seq_lens,
                        self.attn_scale,
                        self.sliding_window,
                        None,
                        kv_pool.kv_scale,
                        &mut op,
                    )?;
                }
            }
            if let Some((ctx_lens, d_bt)) = decode_meta {
                let qd = q_3d.slice_outer(p_toks, t)?;
                let mut od = attn_3d.slice_outer(p_toks, t)?;
                let d_seqs = batch.num_decode_seqs;
                let prefix_blocks = if !is_tq3 && kv_pool.block_size > 0 {
                    batch.decode_shared_prefix_len / kv_pool.block_size
                } else {
                    0
                };
                let max_blks = d_bt.shape.dim(1)?;
                if is_tq3 {
                    b.paged_attention_tq3_decode(
                        &qd,
                        &kv_pool.k_caches[local_l],
                        &kv_pool.v_caches[local_l],
                        d_bt,
                        ctx_lens,
                        hd,
                        self.attn_scale,
                        self.sliding_window,
                        None,
                        &mut od,
                    )?;
                } else if d_seqs >= 2
                    && prefix_blocks > 0
                    && prefix_blocks <= max_blks
                    && batch.decode_shared_prefix_len >= kv_pool.block_size
                    && self.sliding_window.is_none()
                    && hd <= 128
                {
                    let shared_bt = d_bt
                        .slice_outer(0, 1)?
                        .view_reshape(&[max_blks])?
                        .slice_outer(0, prefix_blocks)?;
                    let mut prefix_out =
                        b.alloc(Shape::new(&[d_seqs, self.local_q_heads, hd])?, DType::F32)?;
                    let mut prefix_lse =
                        b.alloc(Shape::new(&[d_seqs, self.local_q_heads])?, DType::F32)?;
                    b.paged_attention_cascade_prefix(
                        &qd,
                        &kv_pool.k_caches[local_l],
                        &kv_pool.v_caches[local_l],
                        &shared_bt,
                        batch.decode_shared_prefix_len,
                        self.attn_scale,
                        None,
                        kv_pool.kv_scale,
                        &mut prefix_out,
                        &mut prefix_lse,
                    )?;
                    b.paged_attention_cascade_suffix_merge(
                        &qd,
                        &kv_pool.k_caches[local_l],
                        &kv_pool.v_caches[local_l],
                        d_bt,
                        ctx_lens,
                        batch.decode_shared_prefix_len,
                        &prefix_out,
                        &prefix_lse,
                        self.attn_scale,
                        None,
                        kv_pool.kv_scale,
                        &mut od,
                    )?;
                } else {
                    b.paged_attention_decode(
                        &qd,
                        &kv_pool.k_caches[local_l],
                        &kv_pool.v_caches[local_l],
                        d_bt,
                        ctx_lens,
                        self.attn_scale,
                        self.sliding_window,
                        None,
                        kv_pool.kv_scale,
                        &mut od,
                    )?;
                }
            }
        }

        // Qwen3.5/3.6/3.8 optional output sigmoid gate: out *= sigmoid(gate)
        let apply_sigmoid_mul = |attn: &Tensor, gate: &Tensor| -> Result<Tensor> {
            let mut gated_t = attn_gated_scratch
                .view_reshape(&[t * attn_gated_scratch.shape.dim(1)?])?
                .slice_outer(0, t * q_dim)?
                .view_reshape(&[t, q_dim])?;
            match b.inkling2_sigmoid_mul(attn, gate, &mut gated_t) {
                Ok(()) => Ok(gated_t),
                Err(RinferError::Unsupported(_)) => {
                    let ab = b.copy_to_host(attn)?;
                    let gb = b.copy_to_host(gate)?;
                    let mut gated = vec![0u8; ab.len()];
                    for i in 0..t * q_dim {
                        let av = read_f32_elem(&ab, i, dt);
                        let gv = read_f32_elem(&gb, i, dt);
                        let sig = 1.0 / (1.0 + (-gv).exp());
                        write_f32_elem(&mut gated, i, dt, av * sig);
                    }
                    b.from_host_bytes(&gated, Shape::new(&[t, q_dim])?, dt)
                }
                Err(e) => Err(e),
            }
        };
        let o_in = if self.q_has_interleaved_gate {
            apply_sigmoid_mul(&attn_out, &gate_buf)?
        } else if let Some(glin) = &self.q_gate_proj {
            glin.forward(b, tp_comm, norm_buf, &mut gate_buf)?;
            apply_sigmoid_mul(&attn_out, &gate_buf)?
        } else {
            attn_out
        };

        self.o_proj.forward(b, tp_comm, &o_in, proj_out)?;
        if let Some(lids) = batch.lora_ids.as_deref() {
            apply_lora_sgmv(
                b,
                tp_comm,
                Some(lids),
                lora_reg,
                global_l,
                LoraTarget::OProj,
                &o_in,
                proj_out,
                true,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_sinks(
        &self,
        b: &dyn ComputeBackend,
        q_3d: &Tensor,
        batch: &ForwardBatch,
        local_l: usize,
        kv_pool: &KvBlockPool,
        sinks: &[f32],
        out_3d: &mut Tensor,
    ) -> Result<()> {
        let t = batch.total_tokens;
        let dt = q_3d.dtype;
        let kdt = kv_pool.dtype;
        let hd = self.head_dim;
        let bs = kv_pool.block_size;
        let gqa = self.local_q_heads / self.local_kv_heads.max(1);

        let qb = b.copy_to_host(q_3d)?;
        let kc = b.copy_to_host(&kv_pool.k_caches[local_l])?;
        let vc = b.copy_to_host(&kv_pool.v_caches[local_l])?;
        let mut out_bytes = vec![0u8; t * self.local_q_heads * hd * dt.size_bytes()];

        let attend_one = |ti: usize, kv_start: usize, kv_end: usize, bt_row: &[i32], dst: &mut [u8]| {
            for qh in 0..self.local_q_heads {
                let kvh = qh / gqa;
                let q_off = (ti * self.local_q_heads + qh) * hd;
                let sink_l = *sinks.get(qh).unwrap_or(&0.0);
                let mut logits = Vec::with_capacity(kv_end.saturating_sub(kv_start));
                let mut max_l = sink_l;
                for pos in kv_start..kv_end {
                    let blk = bt_row[pos / bs] as usize;
                    let off = pos % bs;
                    let kv_base = ((blk * self.local_kv_heads + kvh) * bs + off) * hd;
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += read_f32_elem(&qb, q_off + d, dt) * read_f32_elem(&kc, kv_base + d, kdt);
                    }
                    let l = dot * self.attn_scale;
                    if l > max_l { max_l = l; }
                    logits.push(l);
                }
                let mut denom = (sink_l - max_l).exp();
                let mut acc = vec![0.0f32; hd];
                for (i, pos) in (kv_start..kv_end).enumerate() {
                    let p = (logits[i] - max_l).exp();
                    denom += p;
                    let blk = bt_row[pos / bs] as usize;
                    let off = pos % bs;
                    let kv_base = ((blk * self.local_kv_heads + kvh) * bs + off) * hd;
                    for d in 0..hd {
                        acc[d] += p * read_f32_elem(&vc, kv_base + d, kdt);
                    }
                }
                let inv = 1.0 / denom.max(1e-12);
                for d in 0..hd {
                    write_f32_elem(dst, q_off + d, dt, acc[d] * inv);
                }
            }
        };

        // Prefill
        let num_p = batch.prefill_seq_lens.len();
        for s in 0..num_p {
            let qs = batch.prefill_query_start_loc[s] as usize;
            let qe = batch.prefill_query_start_loc[s + 1] as usize;
            let sl = batch.prefill_seq_lens[s] as usize;
            let chunk = qe - qs;
            let ctx0 = sl - chunk;
            let bt = &batch.prefill_block_tables[s * batch.prefill_max_blocks..(s + 1) * batch.prefill_max_blocks];
            for ci in 0..chunk {
                let ti = qs + ci;
                let kv_end = ctx0 + ci + 1;
                let kv_start = self.sliding_window.map_or(0, |sw| kv_end.saturating_sub(sw));
                attend_one(ti, kv_start, kv_end, bt, &mut out_bytes);
            }
        }
        // Decode
        for d in 0..batch.num_decode_seqs {
            let ti = batch.num_prefill_tokens + d;
            let kv_end = batch.decode_context_lens[d] as usize;
            let kv_start = self.sliding_window.map_or(0, |sw| kv_end.saturating_sub(sw));
            let bt = &batch.decode_block_tables[d * batch.decode_max_blocks..(d + 1) * batch.decode_max_blocks];
            attend_one(ti, kv_start, kv_end, bt, &mut out_bytes);
        }

        let res = b.from_host_bytes(&out_bytes, out_3d.shape, dt)?;
        b.copy_tensor(&res, out_3d)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_dense_mlp(
    mlp: &DenseMlpLayer,
    b: &dyn ComputeBackend,
    tp_comm: &dyn Communicator,
    hidden_act: HiddenAct,
    norm_buf: &Tensor,
    gate_up_scratch: &mut Tensor,
    gate_scratch: &mut Tensor,
    up_scratch: &mut Tensor,
    act_scratch: &mut Tensor,
    proj_out: &mut Tensor,
    lora_ids: Option<&[Option<u32>]>,
    lora_reg: &LoraRegistry,
    global_l: usize,
) -> Result<()> {
    let t = norm_buf.shape.dim(0)?;
    let il = mlp.inter_local;
    let mut gate_up_buf = gate_up_scratch
        .view_reshape(&[t * gate_up_scratch.shape.dim(1)?])?
        .slice_outer(0, t * 2 * il)?
        .view_reshape(&[t, 2 * il])?;
    let mut gate_tmp = gate_scratch
        .view_reshape(&[t * gate_scratch.shape.dim(1)?])?
        .slice_outer(0, t * il)?
        .view_reshape(&[t, il])?;
    let mut up_tmp = up_scratch
        .view_reshape(&[t * up_scratch.shape.dim(1)?])?
        .slice_outer(0, t * il)?
        .view_reshape(&[t, il])?;
    let mut mlp_act = act_scratch
        .view_reshape(&[t * act_scratch.shape.dim(1)?])?
        .slice_outer(0, t * il)?
        .view_reshape(&[t, il])?;

    let has_lora = lora_ids.is_some() && !lora_reg.is_empty();
    match &mlp.gate_up {
        MlpProj::Fused(lin) => {
            lin.forward(b, tp_comm, norm_buf, &mut gate_up_buf)?;
            if has_lora {
                let mut empty_v = b.alloc(Shape::new(&[t, 0])?, norm_buf.dtype)?;
                b.split_qkv(&gate_up_buf, il, il, 0, &mut gate_tmp, &mut up_tmp, &mut empty_v)?;
                apply_lora_sgmv(
                    b,
                    tp_comm,
                    lora_ids,
                    lora_reg,
                    global_l,
                    LoraTarget::GateProj,
                    norm_buf,
                    &mut gate_tmp,
                    false,
                )?;
                apply_lora_sgmv(
                    b,
                    tp_comm,
                    lora_ids,
                    lora_reg,
                    global_l,
                    LoraTarget::UpProj,
                    norm_buf,
                    &mut up_tmp,
                    false,
                )?;
                b.concat_last_dim(&gate_tmp, &up_tmp, &mut gate_up_buf)?;
            }
        }
        MlpProj::Unfused { gate, up } => {
            gate.forward(b, tp_comm, norm_buf, &mut gate_tmp)?;
            up.forward(b, tp_comm, norm_buf, &mut up_tmp)?;
            if has_lora {
                apply_lora_sgmv(
                    b,
                    tp_comm,
                    lora_ids,
                    lora_reg,
                    global_l,
                    LoraTarget::GateProj,
                    norm_buf,
                    &mut gate_tmp,
                    false,
                )?;
                apply_lora_sgmv(
                    b,
                    tp_comm,
                    lora_ids,
                    lora_reg,
                    global_l,
                    LoraTarget::UpProj,
                    norm_buf,
                    &mut up_tmp,
                    false,
                )?;
            }
            b.concat_last_dim(&gate_tmp, &up_tmp, &mut gate_up_buf)?;
        }
    }
    match hidden_act {
        HiddenAct::Silu => b.silu_mul(&gate_up_buf, &mut mlp_act)?,
        HiddenAct::GeluTanh => b.gelu_mul(&gate_up_buf, &mut mlp_act)?,
    }
    mlp.down_proj.forward(b, tp_comm, &mlp_act, proj_out)?;
    if has_lora {
        apply_lora_sgmv(
            b,
            tp_comm,
            lora_ids,
            lora_reg,
            global_l,
            LoraTarget::DownProj,
            &mlp_act,
            proj_out,
            true,
        )?;
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ForwardOutMode {
    Logits,
    GreedyIds,
    LogitsAndHidden,
    LogitsAndTapHidden { tap_layers: [usize; 3] },
    AllHiddenF32,
    ScoreF32,
}

impl DecoderTransformer {
    fn is_cuda_graph_eligible(&self, batch: &ForwardBatch) -> bool {
        self.backend.supports_cuda_graphs()
            && self.pp_comm.world_size() == 1
            && self.lm_head.is_some()
            && batch.num_prefill_tokens == 0
            && batch.num_decode_seqs > 0
            && batch.cow_copies.is_empty()
            && batch.positions_3d.is_none()
            && batch.input_embeds_f32.is_none()
            && batch.lora_ids.is_none()
            && batch.decode_shared_prefix_len == 0
            && batch.last_token_indices.len() == batch.total_tokens
            && batch.last_token_indices.iter().enumerate().all(|(i, &x)| i == x)
            && self.config.logit_softcap.is_none_or(|c| c <= 0.0)
            && self.layers.iter().all(|l| {
                let tok_ok = match &l.token_mixer {
                    TokenMixer::StandardGqa(g) => {
                        (g.attn_temp_tuning.is_none()
                            || (!g.kv_shared && g.head_dim <= 256 && matches!(g.qkv, QkvProj::Fused(_))))
                            && g.attention_sinks.is_none()
                    }
                    TokenMixer::Mla(_) | TokenMixer::GatedDeltaNet(_) => true,
                    _ => false,
                };
                let ch_ok = match &l.channel_mixer {
                    ChannelMixer::DenseMlp(_) => true,
                    ChannelMixer::SparseMoE(m) => m.is_fully_device_resident(),
                    _ => false,
                };
                tok_ok && ch_ok
            })
    }

    fn forward_logits_dt(
        &self,
        batch: &ForwardBatch,
        kv_pool: &mut KvBlockPool,
    ) -> Result<(Option<Tensor>, usize)> {
        let (logits_opt, _, slot) = self.forward_core_dt(batch, kv_pool, ForwardOutMode::Logits)?;
        Ok((logits_opt, slot))
    }

    fn forward_core_dt(
        &self,
        batch: &ForwardBatch,
        kv_pool: &mut KvBlockPool,
        mode: ForwardOutMode,
    ) -> Result<(Option<Tensor>, Option<Vec<f32>>, usize)> {
        let t = batch.total_tokens;
        let h = self.config.hidden_size;
        let dt = self.config.compute_dtype;
        let b = self.backend.as_ref();

        if t == 0 {
            return Ok((None, None, 0));
        }

        let p_toks = batch.num_prefill_tokens;
        let d_seqs = batch.num_decode_seqs;
        let d_max_blocks = batch.decode_max_blocks.max(1);
        let req_blocks = d_max_blocks.max(batch.prefill_max_blocks).max(1);
        let req_out = batch.last_token_indices.len().max(d_seqs).max(1);
        let inter_local = (self.config.intermediate_size / self.tp_comm.world_size()).max(1);

        let mut scratch_guard = self.scratch.lock().map_err(|_| {
            RinferError::BackendError("transformer scratchpad mutex poisoned".into())
        })?;
        let slot = scratch_guard.next_slot & 1;
        scratch_guard.next_slot = slot ^ 1;
        let need_realloc = match scratch_guard.slots[slot].as_ref() {
            Some(s) => !s.matches(
                t,
                req_out,
                req_blocks,
                h,
                self.max_q_dim,
                self.max_kv_dim,
                inter_local,
                self.config.vocab_size,
                self.gdn_dims,
                dt,
            ),
            None => true,
        };
        if need_realloc {
            if scratch_guard.slots[slot].is_some() {
                b.clear_captured_graphs();
            }
            let cap_t = t.max(16);
            let cap_out = req_out.max(16);
            let mb_cap = req_blocks.max(16);
            scratch_guard.slots[slot] = Some(StepScratchpad::new(
                b,
                cap_t,
                cap_out,
                mb_cap,
                h,
                self.max_q_dim,
                self.max_kv_dim,
                inter_local,
                self.config.vocab_size,
                self.gdn_dims,
                dt,
            )?);
        }
        let sp = scratch_guard.slots[slot].as_ref().unwrap();

        b.begin_step()?;
        let decode_max_ctx = if d_seqs > 0 {
            Some(
                batch
                    .decode_context_lens
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .max(0) as usize,
            )
        } else {
            None
        };
        let (prefill_max_q_len, prefill_num_seqs) = if p_toks > 0 {
            let max_q = batch
                .prefill_query_start_loc
                .windows(2)
                .map(|w| (w[1] - w[0]).max(0) as usize)
                .max()
                .unwrap_or(0);
            (Some(max_q), Some(batch.prefill_seq_lens.len()))
        } else {
            (None, None)
        };
        b.set_step_attention_hints(rinfer_core::StepAttentionHints {
            decode_max_ctx,
            prefill_max_q_len,
            prefill_num_seqs,
        });

        // Prepare reusable host->device buffers BEFORE graph capture/replay
        let mut hidden = sp.hidden_buf.slice_outer(0, t)?;
        let mut ids_t_pre = None;
        if self.pp_comm.rank() == 0 && batch.input_embeds_f32.is_none() {
            let mut ids_t = sp.ids_buf.slice_outer(0, t)?;
            if let Some(ref dev_ids) = batch.device_input_ids {
                b.copy_tensor(dev_ids, &mut ids_t)?;
            } else {
                b.write_host_bytes_unsynced(&mut ids_t, bytemuck::cast_slice(&batch.input_ids))?;
            }
            ids_t_pre = Some(ids_t);
        }

        let pos_t = if let Some(p3d) = &batch.positions_3d {
            b.from_host_bytes(bytemuck::cast_slice(p3d), Shape::new(&[3, t])?, DType::I32)?
        } else {
            let mut pt = sp.pos_buf.slice_outer(0, t)?;
            b.write_host_bytes_unsynced(&mut pt, bytemuck::cast_slice(&batch.positions))?;
            pt
        };
        let mut slot_t = sp.slot_buf.slice_outer(0, t)?;
        b.write_host_bytes_unsynced(&mut slot_t, bytemuck::cast_slice(&batch.slot_mapping))?;

        let prefill_meta = if p_toks > 0 {
            let num_p_seqs = batch.prefill_seq_lens.len();
            let p_mb = batch.prefill_max_blocks.max(1);
            let mut qs_t = sp.prefill_q_starts_buf.slice_outer(0, num_p_seqs + 1)?;
            b.write_host_bytes_unsynced(&mut qs_t, bytemuck::cast_slice(&batch.prefill_query_start_loc))?;
            let mut sl_t = sp.prefill_seq_lens_buf.slice_outer(0, num_p_seqs)?;
            b.write_host_bytes_unsynced(&mut sl_t, bytemuck::cast_slice(&batch.prefill_seq_lens))?;
            let bt_needed = num_p_seqs * p_mb;
            let mut p_bt_flat = sp.prefill_bt_buf.slice_outer(0, bt_needed)?;
            if !batch.prefill_block_tables.is_empty() {
                b.write_host_bytes_unsynced(&mut p_bt_flat, bytemuck::cast_slice(&batch.prefill_block_tables))?;
            }
            let p_bt_2d = p_bt_flat.view_reshape(&[num_p_seqs, p_mb])?;
            Some((qs_t, sl_t, p_bt_2d))
        } else {
            None
        };

        let decode_meta = if d_seqs > 0 {
            let mut ctx_t = sp.decode_ctx_lens_buf.slice_outer(0, d_seqs)?;
            b.write_host_bytes_unsynced(&mut ctx_t, bytemuck::cast_slice(&batch.decode_context_lens))?;
            let bt_needed = d_seqs * d_max_blocks;
            let mut bt_flat = sp.decode_bt_buf.slice_outer(0, bt_needed)?;
            if !batch.decode_block_tables.is_empty() {
                b.write_host_bytes_unsynced(&mut bt_flat, bytemuck::cast_slice(&batch.decode_block_tables))?;
            }
            let bt_2d = bt_flat.view_reshape(&[d_seqs, d_max_blocks])?;
            Some((ctx_t, bt_2d))
        } else {
            None
        };

        let mut gdn_guard = if let Some(ref pool_mx) = self.gdn_pool {
            Some(pool_mx.lock().map_err(|_| {
                RinferError::BackendError("GdnStatePool mutex poisoned".into())
            })?)
        } else {
            None
        };
        let (gdn_p_slots_t, gdn_d_slots_t) = if let Some(ref mut gdn_pool) = gdn_guard {
            let ps_t = if p_toks > 0 && !batch.prefill_seq_ids.is_empty() {
                let mut slots = Vec::with_capacity(batch.prefill_seq_ids.len());
                for &sid in &batch.prefill_seq_ids {
                    slots.push(gdn_pool.alloc_or_get_slot(sid, b)?);
                }
                let mut st = sp.gdn_p_slots_buf.slice_outer(0, slots.len())?;
                b.write_host_bytes_unsynced(&mut st, bytemuck::cast_slice(&slots))?;
                Some(st)
            } else {
                None
            };
            let ds_t = if d_seqs > 0 && batch.decode_seq_ids.len() == d_seqs {
                let mut slots = Vec::with_capacity(d_seqs);
                for &sid in &batch.decode_seq_ids {
                    slots.push(gdn_pool.alloc_or_get_slot(sid, b)?);
                }
                let mut st = sp.gdn_d_slots_buf.slice_outer(0, slots.len())?;
                b.write_host_bytes_unsynced(&mut st, bytemuck::cast_slice(&slots))?;
                Some(st)
            } else {
                None
            };
            (ps_t, ds_t)
        } else {
            (None, None)
        };

        let prof_enabled = qwen_profile_enabled();
        let use_graph = !prof_enabled
            && matches!(mode, ForwardOutMode::Logits | ForwardOutMode::GreedyIds)
            && self.is_cuda_graph_eligible(batch);
        let graph_key = if use_graph {
            let mut k = (d_seqs as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            k ^= (d_max_blocks as u64).wrapping_shl(16);
            k ^= (sp.cap_out as u64).wrapping_shl(32);
            k ^= (kv_pool.dtype as u64).wrapping_shl(40);
            k ^= (sp.cap_t as u64).wrapping_shl(48);
            k ^= (slot as u64).wrapping_shl(56);
            if mode == ForwardOutMode::GreedyIds {
                k ^= 1u64 << 63;
            }
            Some(k)
        } else {
            None
        };

        if let Some(gk) = graph_key {
            if b.has_captured_graph(gk) {
                b.replay_graph(gk)?;
                let out_t = if mode == ForwardOutMode::GreedyIds {
                    sp.argmax_ids_buf.slice_outer(0, d_seqs)?
                } else {
                    sp.logits_buf.slice_outer(0, d_seqs)?
                };
                return Ok((Some(out_t), None, slot));
            }
            b.begin_graph_capture()?;
        }
        let mut prof = if prof_enabled {
            QwenProfiler::new(b)?
        } else {
            None
        };

        if !batch.cow_copies.is_empty() {
            b.copy_blocks(&mut kv_pool.k_caches, &mut kv_pool.v_caches, &batch.cow_copies)?;
        }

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
                match emb_tbl {
                    WeightKind::Dense(t) => {
                        b.embedding_gather(t, ids_t_pre.as_ref().unwrap(), &mut hidden)?;
                    }
                    WeightKind::Quantized(qt) => {
                        b.quant_embedding_gather(qt, ids_t_pre.as_ref().unwrap(), &mut hidden)?;
                    }
                }
            }
        } else {
            self.pp_comm.recv(b, &mut hidden, self.pp_comm.rank() - 1)?;
        }
        if let Some(ref mut p) = prof {
            p.mark(b, QwenStage::Embed)?;
        }

        let lora_reg = self
            .lora_registry
            .read()
            .map_err(|_| RinferError::BackendError("lora registry poisoned".into()))?;
        let mut norm_buf = sp.norm_buf.slice_outer(0, t)?;
        let mut qkv_buf = sp.qkv_buf.slice_outer(0, t)?;
        let mut q_buf = sp.q_buf.slice_outer(0, t)?;
        let mut k_buf = sp.k_buf.slice_outer(0, t)?;
        let mut v_buf = sp.v_buf.slice_outer(0, t)?;
        let mut q_gate_buf = sp.q_gate_buf.slice_outer(0, t)?;
        let mut attn_out = sp.attn_out.slice_outer(0, t)?;
        let mut attn_gated = sp.attn_gated.slice_outer(0, t)?;
        let mut proj_out = sp.proj_out.slice_outer(0, t)?;
        let mut gdn_qkvz_buf = sp.gdn_qkvz_buf.slice_outer(0, t)?;
        let mut gdn_ab_buf = sp.gdn_ab_buf.slice_outer(0, t)?;
        let mut gdn_conv_out_buf = sp.gdn_conv_out_buf.slice_outer(0, t)?;
        let mut gdn_val_buf = sp.gdn_val_buf.slice_outer(0, t)?;
        let mut gate_up_buf = sp.gate_up_buf.slice_outer(0, t)?;
        let mut gate_tmp = sp.gate_tmp.slice_outer(0, t)?;
        let mut up_tmp = sp.up_tmp.slice_outer(0, t)?;
        let mut mlp_act = sp.mlp_act.slice_outer(0, t)?;

        let mut tap_bufs: Vec<(usize, Tensor)> = match mode {
            ForwardOutMode::LogitsAndTapHidden { tap_layers } => {
                let max_l = self.layers.len().saturating_sub(1);
                let mut v = Vec::with_capacity(3);
                for &tl in &tap_layers {
                    v.push((tl.min(max_l), b.alloc(Shape::new(&[t, h])?, dt)?));
                }
                v
            }
            _ => Vec::new(),
        };
        let mut pending_residual = false;
        for (local_l, layer) in self.layers.iter().enumerate() {
            let global_l = self.start_layer + local_l;
            if pending_residual {
                b.add_rmsnorm(
                    &mut hidden,
                    &proj_out,
                    &layer.input_layernorm,
                    self.config.rms_norm_eps,
                    self.config.rms_norm_offset,
                    &mut norm_buf,
                )?;
            } else {
                b.rmsnorm(
                    &hidden,
                    &layer.input_layernorm,
                    self.config.rms_norm_eps,
                    self.config.rms_norm_offset,
                    &mut norm_buf,
                )?;
            }
            if let Some(ref mut p) = prof {
                p.mark(b, QwenStage::PreNorm)?;
            }

            match &layer.token_mixer {
                TokenMixer::StandardGqa(gqa) => gqa.forward(
                    b,
                    self.tp_comm.as_ref(),
                    &norm_buf,
                    &pos_t,
                    &slot_t,
                    batch,
                    global_l,
                    local_l,
                    self.config.rms_norm_eps,
                    prefill_meta.as_ref(),
                    decode_meta.as_ref(),
                    kv_pool,
                    &mut qkv_buf,
                    &mut q_buf,
                    &mut k_buf,
                    &mut v_buf,
                    &mut q_gate_buf,
                    &mut attn_out,
                    &mut attn_gated,
                    &mut proj_out,
                    &lora_reg,
                )?,
                TokenMixer::Mla(mla) => mla.forward(
                    b,
                    self.tp_comm.as_ref(),
                    &norm_buf,
                    &pos_t,
                    &slot_t,
                    local_l,
                    p_toks,
                    prefill_meta.as_ref(),
                    decode_meta.as_ref(),
                    kv_pool,
                    &mut proj_out,
                )?,
                TokenMixer::GatedDeltaNet(gdn) => gdn.forward(
                    b,
                    self.tp_comm.as_ref(),
                    &norm_buf,
                    batch,
                    local_l,
                    self.gdn_layer_indices[local_l].unwrap(),
                    gdn_guard.as_mut().unwrap(),
                    kv_pool,
                    &mut gdn_qkvz_buf,
                    &mut gdn_ab_buf,
                    &mut gdn_conv_out_buf,
                    &mut gdn_val_buf,
                    gdn_p_slots_t.as_ref(),
                    prefill_meta.as_ref().map(|(qsl, _, _)| qsl),
                    gdn_d_slots_t.as_ref(),
                    &mut proj_out,
                )?,
                TokenMixer::LightningLinear(light) => light.forward(
                    b,
                    self.tp_comm.as_ref(),
                    &norm_buf,
                    batch,
                    local_l,
                    kv_pool,
                    &mut proj_out,
                )?,
                TokenMixer::Mamba2(m2) => m2.forward(
                    b,
                    self.tp_comm.as_ref(),
                    &norm_buf,
                    batch,
                    local_l,
                    kv_pool,
                    &mut proj_out,
                )?,
            }
            if let Some(ref mut p) = prof {
                let st = if matches!(&layer.token_mixer, TokenMixer::GatedDeltaNet(_)) {
                    QwenStage::Gdn
                } else {
                    QwenStage::Attn
                };
                p.mark(b, st)?;
            }

            b.add_rmsnorm(
                &mut hidden,
                &proj_out,
                &layer.post_attention_layernorm,
                self.config.rms_norm_eps,
                self.config.rms_norm_offset,
                &mut norm_buf,
            )?;

            if let Some(pre_ffn) = &layer.pre_feedforward_layernorm {
                let src_n = norm_buf.clone();
                b.rmsnorm(
                    &src_n,
                    pre_ffn,
                    self.config.rms_norm_eps,
                    self.config.rms_norm_offset,
                    &mut norm_buf,
                )?;
            }
            if let Some(ref mut p) = prof {
                p.mark(b, QwenStage::PostAttnNorm)?;
            }

            match &layer.channel_mixer {
                ChannelMixer::DenseMlp(mlp) => {
                    run_dense_mlp(
                        mlp,
                        b,
                        self.tp_comm.as_ref(),
                        self.config.hidden_act,
                        &norm_buf,
                        &mut gate_up_buf,
                        &mut gate_tmp,
                        &mut up_tmp,
                        &mut mlp_act,
                        &mut proj_out,
                        batch.lora_ids.as_deref(),
                        &lora_reg,
                        global_l,
                    )?;
                }
                ChannelMixer::SparseMoE(moe) => {
                    moe.forward_with_ep(
                        b,
                        self.tp_comm.as_ref(),
                        self.ep_comm.as_ref(),
                        &norm_buf,
                        &mut proj_out,
                    )?;
                }
                ChannelMixer::ParallelDenseAndMoE {
                    dense,
                    moe,
                    pre_ffn_norm,
                    post_ffn_norm_1,
                    post_ffn_norm_2,
                } => {
                    let mut dense_out = b.alloc(Shape::new(&[t, h])?, dt)?;
                    let mut moe_out = b.alloc(Shape::new(&[t, h])?, dt)?;
                    run_dense_mlp(
                        dense,
                        b,
                        self.tp_comm.as_ref(),
                        self.config.hidden_act,
                        &norm_buf,
                        &mut gate_up_buf,
                        &mut gate_tmp,
                        &mut up_tmp,
                        &mut mlp_act,
                        &mut dense_out,
                        batch.lora_ids.as_deref(),
                        &lora_reg,
                        global_l,
                    )?;
                    if let Some(pn) = post_ffn_norm_1 {
                        let tmp = dense_out.clone();
                        b.rmsnorm(&tmp, pn, self.config.rms_norm_eps, self.config.rms_norm_offset, &mut dense_out)?;
                    }
                    let mut moe_in = norm_buf.clone();
                    if let Some(pfn) = pre_ffn_norm {
                        b.rmsnorm(&norm_buf, pfn, self.config.rms_norm_eps, self.config.rms_norm_offset, &mut moe_in)?;
                    }
                    moe.forward_with_ep(
                        b,
                        self.tp_comm.as_ref(),
                        self.ep_comm.as_ref(),
                        &moe_in,
                        &mut moe_out,
                    )?;
                    if let Some(pn2) = post_ffn_norm_2 {
                        let tmp = moe_out.clone();
                        b.rmsnorm(&tmp, pn2, self.config.rms_norm_eps, self.config.rms_norm_offset, &mut moe_out)?;
                    }
                    b.copy_tensor(&dense_out, &mut proj_out)?;
                    b.add_inplace(&mut proj_out, &moe_out)?;
                }
            }
            if let Some(ref mut p) = prof {
                let st = if matches!(&layer.channel_mixer, ChannelMixer::DenseMlp(_)) {
                    QwenStage::Mlp
                } else {
                    QwenStage::Moe
                };
                p.mark(b, st)?;
            }

            let has_post = layer.post_feedforward_layernorm.is_some();
            let has_scale = layer
                .layer_scalar
                .is_some_and(|ls| (ls - 1.0).abs() > 1e-6);
            if has_post {
                let post_ffn = layer.post_feedforward_layernorm.as_ref().unwrap();
                let tmp = proj_out.clone();
                b.rmsnorm(
                    &tmp,
                    post_ffn,
                    self.config.rms_norm_eps,
                    self.config.rms_norm_offset,
                    &mut proj_out,
                )?;
            }
            if has_post || has_scale {
                b.add_inplace(&mut hidden, &proj_out)?;
                if let Some(ls) = layer.layer_scalar {
                    if (ls - 1.0).abs() > 1e-6 {
                        b.scale_inplace(&mut hidden, ls)?;
                    }
                }
                pending_residual = false;
            } else {
                pending_residual = true;
            }
            if !tap_bufs.is_empty() && tap_bufs.iter().any(|(idx, _)| *idx == local_l) {
                if pending_residual {
                    b.add_inplace(&mut hidden, &proj_out)?;
                    pending_residual = false;
                }
                for (idx, dst) in &mut tap_bufs {
                    if *idx == local_l {
                        b.copy_tensor(&hidden, dst)?;
                    }
                }
            }
            if let Some(ref mut p) = prof {
                p.mark(b, QwenStage::PostFfn)?;
            }
        }

        if self.pp_comm.rank() + 1 < self.pp_comm.world_size() {
            if pending_residual {
                b.add_inplace(&mut hidden, &proj_out)?;
            }
            self.pp_comm.send(b, &hidden, self.pp_comm.rank() + 1)?;
            b.end_step_and_sync()?;
            return Ok((None, None, slot));
        }

        let norm = self.final_norm.as_ref().unwrap();
        if mode == ForwardOutMode::AllHiddenF32 {
            if pending_residual {
                b.add_inplace(&mut hidden, &proj_out)?;
            }
            let mut normed_all = b.alloc(Shape::new(&[t, h])?, dt)?;
            b.rmsnorm(
                &hidden,
                norm,
                self.config.rms_norm_eps,
                self.config.rms_norm_offset,
                &mut normed_all,
            )?;
            let out_f32 = if dt == DType::F32 {
                normed_all
            } else {
                let mut f = b.alloc(Shape::new(&[t, h])?, DType::F32)?;
                b.cast_dtype(&normed_all, &mut f)?;
                f
            };
            b.end_step_and_sync()?;
            let bytes = b.copy_to_host(&out_f32)?;
            return Ok((None, Some(bytemuck::cast_slice(&bytes).to_vec()), slot));
        }

        let num_out = batch.last_token_indices.len();
        if num_out == 0 {
            if pending_residual {
                b.add_inplace(&mut hidden, &proj_out)?;
            }
            b.end_step_and_sync()?;
            return Ok((None, None, slot));
        }

        let is_identity_all = num_out == t
            && batch.last_token_indices.iter().enumerate().all(|(i, &idx)| i == idx);
        let mut normed_last = sp.final_norm_buf.slice_outer(0, num_out)?;
        if is_identity_all {
            if pending_residual {
                b.add_rmsnorm(
                    &mut hidden,
                    &proj_out,
                    norm,
                    self.config.rms_norm_eps,
                    self.config.rms_norm_offset,
                    &mut normed_last,
                )?;
            } else {
                b.rmsnorm(
                    &hidden,
                    norm,
                    self.config.rms_norm_eps,
                    self.config.rms_norm_offset,
                    &mut normed_last,
                )?;
            }
        } else {
            if pending_residual {
                b.add_inplace(&mut hidden, &proj_out)?;
            }
            let idx_u32: Vec<u32> = batch.last_token_indices.iter().map(|&i| i as u32).collect();
            let mut idx_t = sp.select_idx_buf.slice_outer(0, num_out)?;
            b.write_host_bytes_unsynced(&mut idx_t, bytemuck::cast_slice(&idx_u32))?;
            let mut sel = sp.norm_buf.slice_outer(0, num_out)?;
            b.select_rows(&hidden, &idx_t, &mut sel)?;
            b.rmsnorm(
                &sel,
                norm,
                self.config.rms_norm_eps,
                self.config.rms_norm_offset,
                &mut normed_last,
            )?;
        }

        if mode == ForwardOutMode::ScoreF32 {
            let Some(score_head) = &self.score_head else {
                b.end_step_and_sync()?;
                return Ok((None, None, slot));
            };
            let out_dim = score_head.out_features;
            let mut score_dt = b.alloc(Shape::new(&[num_out, out_dim])?, dt)?;
            score_head.forward(b, self.tp_comm.as_ref(), &normed_last, &mut score_dt)?;
            let out_f32 = if dt == DType::F32 {
                score_dt
            } else {
                let mut f = b.alloc(Shape::new(&[num_out, out_dim])?, DType::F32)?;
                b.cast_dtype(&score_dt, &mut f)?;
                f
            };
            b.end_step_and_sync()?;
            let bytes = b.copy_to_host(&out_f32)?;
            return Ok((None, Some(bytemuck::cast_slice(&bytes).to_vec()), slot));
        }

        let lm_head = self
            .lm_head
            .as_ref()
            .ok_or_else(|| RinferError::Unsupported("model loaded without lm_head".into()))?;
        let mut logits_dt = sp.logits_buf.slice_outer(0, num_out)?;
        lm_head.forward(b, self.tp_comm.as_ref(), &normed_last, &mut logits_dt)?;

        if mode == ForwardOutMode::GreedyIds {
            let mut out_ids = sp.argmax_ids_buf.slice_outer(0, num_out)?;
            b.argmax_rows(&logits_dt, &mut out_ids)?;
            if let Some(gk) = graph_key {
                if b.end_graph_capture(gk)? {
                    b.replay_graph(gk)?;
                }
            }
            if let Some(mut p) = prof.take() {
                p.mark(b, QwenStage::LmHead)?;
                p.finish_and_print(b, t, p_toks, d_seqs)?;
            }
            return Ok((Some(out_ids), None, slot));
        }

        if let Some(gk) = graph_key {
            if b.end_graph_capture(gk)? {
                b.replay_graph(gk)?;
            }
        }

        if let Some(cap) = self.config.logit_softcap {
            if cap > 0.0 {
                let raw = b.copy_to_host(&logits_dt)?;
                let mut out_b = vec![0u8; raw.len()];
                for i in 0..num_out * self.config.vocab_size {
                    let v = read_f32_elem(&raw, i, dt);
                    write_f32_elem(&mut out_b, i, dt, cap * (v / cap).tanh());
                }
                let capped = b.from_host_bytes(&out_b, logits_dt.shape, dt)?;
                b.copy_tensor(&capped, &mut logits_dt)?;
            }
        }
        if mode == ForwardOutMode::LogitsAndHidden {
            let hidden_f32_t = if dt == DType::F32 {
                normed_last
            } else {
                let mut f = b.alloc(Shape::new(&[num_out, h])?, DType::F32)?;
                b.cast_dtype(&normed_last, &mut f)?;
                f
            };
            b.end_step_and_sync()?;
            let h_bytes = b.copy_to_host(&hidden_f32_t)?;
            return Ok((Some(logits_dt), Some(bytemuck::cast_slice(&h_bytes).to_vec()), slot));
        }
        if matches!(mode, ForwardOutMode::LogitsAndTapHidden { .. }) {
            let mut tap_vecs: Vec<Vec<f32>> = Vec::with_capacity(tap_bufs.len());
            let mut sel_idx_t = None;
            if !is_identity_all {
                let idx_u32: Vec<u32> = batch.last_token_indices.iter().map(|&i| i as u32).collect();
                let mut t_idx = sp.select_idx_buf.slice_outer(0, num_out)?;
                b.write_host_bytes_unsynced(&mut t_idx, bytemuck::cast_slice(&idx_u32))?;
                sel_idx_t = Some(t_idx);
            }
            let mut tap_f32_ts = Vec::with_capacity(tap_bufs.len());
            for (_, tb) in &tap_bufs {
                let sub = if let Some(ref idx_t) = sel_idx_t {
                    let mut sel = b.alloc(Shape::new(&[num_out, h])?, dt)?;
                    b.select_rows(tb, idx_t, &mut sel)?;
                    sel
                } else {
                    tb.slice_outer(0, num_out)?
                };
                let f32_t = if dt == DType::F32 {
                    sub
                } else {
                    let mut f = b.alloc(Shape::new(&[num_out, h])?, DType::F32)?;
                    b.cast_dtype(&sub, &mut f)?;
                    f
                };
                tap_f32_ts.push(f32_t);
            }
            b.end_step_and_sync()?;
            for f32_t in &tap_f32_ts {
                let bytes = b.copy_to_host(f32_t)?;
                tap_vecs.push(bytemuck::cast_slice(&bytes).to_vec());
            }
            let n_taps = tap_vecs.len().max(1);
            let mut fused = Vec::with_capacity(num_out * n_taps * h);
            for r in 0..num_out {
                for tv in &tap_vecs {
                    fused.extend_from_slice(&tv[r * h..(r + 1) * h]);
                }
            }
            return Ok((Some(logits_dt), Some(fused), slot));
        }
        if let Some(mut p) = prof.take() {
            p.mark(b, QwenStage::LmHead)?;
            p.finish_and_print(b, t, p_toks, d_seqs)?;
        }
        Ok((Some(logits_dt), None, slot))
    }

    pub fn release_scratchpad_buffers(&self) {
        if let Ok(mut g) = self.scratch.lock() {
            g.slots = [None, None];
            g.next_slot = 0;
        }
        self.backend.clear_captured_graphs();
    }

    /// Forward pass returning BOTH `[num_out * vocab_size]` logits and `[num_out * hidden_size]` F32 hidden states.
    pub fn forward_logits_and_hidden(
        &self,
        batch: &ForwardBatch,
        kv_pool: &mut KvBlockPool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let (logits_opt, hidden_opt, _) =
            self.forward_core_dt(batch, kv_pool, ForwardOutMode::LogitsAndHidden)?;
        let Some(logits_dt) = logits_opt else {
            return Ok((Vec::new(), Vec::new()));
        };
        let b = self.backend.as_ref();
        let dt = self.config.compute_dtype;
        let num_out = logits_dt.shape.dim(0)?;
        let logits_f32 = if dt == DType::F32 {
            logits_dt
        } else {
            b.begin_step()?;
            let mut f = b.alloc(Shape::new(&[num_out, self.config.vocab_size])?, DType::F32)?;
            b.cast_dtype(&logits_dt, &mut f)?;
            b.end_step_and_sync()?;
            f
        };
        let l_bytes = b.copy_to_host(&logits_f32)?;
        Ok((
            bytemuck::cast_slice(&l_bytes).to_vec(),
            hidden_opt.unwrap_or_default(),
        ))
    }

    /// Forward pass returning `[num_out * vocab_size]` logits and 3-layer tapped hidden states `[num_out * 3 * hidden_size]` F32.
    pub fn forward_logits_and_tap_hidden(
        &self,
        batch: &ForwardBatch,
        kv_pool: &mut KvBlockPool,
        tap_layers: [usize; 3],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let (logits_opt, hidden_opt, _) = self.forward_core_dt(
            batch,
            kv_pool,
            ForwardOutMode::LogitsAndTapHidden { tap_layers },
        )?;
        let Some(logits_dt) = logits_opt else {
            return Ok((Vec::new(), Vec::new()));
        };
        let b = self.backend.as_ref();
        let dt = self.config.compute_dtype;
        let num_out = logits_dt.shape.dim(0)?;
        let logits_f32 = if dt == DType::F32 {
            logits_dt
        } else {
            b.begin_step()?;
            let mut f = b.alloc(Shape::new(&[num_out, self.config.vocab_size])?, DType::F32)?;
            b.cast_dtype(&logits_dt, &mut f)?;
            b.end_step_and_sync()?;
            f
        };
        let l_bytes = b.copy_to_host(&logits_f32)?;
        Ok((
            bytemuck::cast_slice(&l_bytes).to_vec(),
            hidden_opt.unwrap_or_default(),
        ))
    }

    /// Greedy-fast forward pass computing on-device `argmax_rows` without F32 cast or full-vocab host transfer.
    pub fn forward_greedy(&self, batch: &ForwardBatch, kv_pool: &mut KvBlockPool) -> Result<Vec<u32>> {
        let b = self.backend.as_ref();
        if self.config.logit_softcap.is_none_or(|c| c <= 0.0) {
            let (Some(out_ids), _, _) = self.forward_core_dt(batch, kv_pool, ForwardOutMode::GreedyIds)? else {
                return Ok(Vec::new());
            };
            b.end_step_and_sync()?;
            let bytes = b.copy_to_host(&out_ids)?;
            return Ok(bytemuck::cast_slice(&bytes).to_vec());
        }
        let (Some(logits_dt), slot) = self.forward_logits_dt(batch, kv_pool)? else {
            return Ok(Vec::new());
        };
        let num_out = logits_dt.shape.dim(0)?;
        let mut out_ids = {
            let guard = self.scratch.lock().map_err(|_| {
                RinferError::BackendError("transformer scratchpad mutex poisoned".into())
            })?;
            match guard.slots[slot].as_ref() {
                Some(sp) if sp.cap_out >= num_out => sp.argmax_ids_buf.slice_outer(0, num_out)?,
                _ => b.alloc(Shape::new(&[num_out])?, DType::U32)?,
            }
        };
        b.argmax_rows(&logits_dt, &mut out_ids)?;
        b.end_step_and_sync()?;
        let bytes = b.copy_to_host(&out_ids)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }

    /// Runs a forward pass followed by GPU-side sampling in the same step and commits asynchronously.
    pub fn forward_sampled_async(
        &self,
        batch: &ForwardBatch,
        kv_pool: &mut KvBlockPool,
        sample_req: &GpuSampleRequest,
    ) -> Result<(Option<Tensor>, Box<dyn StepHandle>)> {
        let b = self.backend.as_ref();
        let is_pure_greedy = !sample_req.apply_penalties
            && sample_req.bitmask.is_none()
            && sample_req.temperatures.iter().all(|&t| t <= 0.0)
            && self.config.logit_softcap.is_none_or(|c| c <= 0.0);
        if is_pure_greedy {
            let (ids_opt, _, _) = self.forward_core_dt(batch, kv_pool, ForwardOutMode::GreedyIds)?;
            let h = b.commit_step_async()?;
            return Ok((ids_opt, h));
        }
        let (logits_opt, slot) = self.forward_logits_dt(batch, kv_pool)?;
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
            let rep = b.from_host_bytes(
                bytemuck::cast_slice(&sample_req.rep_penalties),
                Shape::new(&[num_out])?,
                DType::F32,
            )?;
            let freq = b.from_host_bytes(
                bytemuck::cast_slice(&sample_req.freq_penalties),
                Shape::new(&[num_out])?,
                DType::F32,
            )?;
            let pres = b.from_host_bytes(
                bytemuck::cast_slice(&sample_req.pres_penalties),
                Shape::new(&[num_out])?,
                DType::F32,
            )?;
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
            let guard = self.scratch.lock().map_err(|_| {
                RinferError::BackendError("transformer scratchpad mutex poisoned".into())
            })?;
            match guard.slots[slot].as_ref() {
                Some(sp) if sp.cap_out >= num_out => (
                    sp.sample_temps_buf.slice_outer(0, num_out)?,
                    sp.sample_top_ks_buf.slice_outer(0, num_out)?,
                    sp.sample_top_ps_buf.slice_outer(0, num_out)?,
                    sp.sample_min_ps_buf.slice_outer(0, num_out)?,
                    sp.sample_seeds_buf.slice_outer(0, num_out)?,
                    sp.argmax_ids_buf.slice_outer(0, num_out)?,
                ),
                _ => (
                    b.alloc(Shape::new(&[num_out])?, DType::F32)?,
                    b.alloc(Shape::new(&[num_out])?, DType::U32)?,
                    b.alloc(Shape::new(&[num_out])?, DType::F32)?,
                    b.alloc(Shape::new(&[num_out])?, DType::F32)?,
                    b.alloc(Shape::new(&[num_out])?, DType::I64)?,
                    b.alloc(Shape::new(&[num_out])?, DType::U32)?,
                ),
            }
        };

        b.write_host_bytes_unsynced(&mut temps_t, bytemuck::cast_slice(&sample_req.temperatures))?;
        b.write_host_bytes_unsynced(&mut tks_t, bytemuck::cast_slice(&sample_req.top_ks))?;
        b.write_host_bytes_unsynced(&mut tps_t, bytemuck::cast_slice(&sample_req.top_ps))?;
        b.write_host_bytes_unsynced(&mut mps_t, bytemuck::cast_slice(&sample_req.min_ps))?;
        b.write_host_bytes_unsynced(&mut seeds_t, bytemuck::cast_slice(&sample_req.seeds))?;

        b.sample_logits(
            &logits_dt,
            &temps_t,
            &tks_t,
            &tps_t,
            &mps_t,
            &seeds_t,
            &mut out_ids,
        )?;
        let handle = b.commit_step_async()?;
        Ok((Some(out_ids), handle))
    }

    /// Runs a synchronous GPU-sampled forward pass and returns sampled token IDs.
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
        let (Some(logits_dt), _) = self.forward_logits_dt(batch, kv_pool)? else {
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
        match emb {
            WeightKind::Dense(tbl) => b.embedding_gather(tbl, &ids_t, &mut out)?,
            WeightKind::Quantized(qt) => b.quant_embedding_gather(qt, &ids_t, &mut out)?,
        }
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

    fn release_scratchpad(&self) {
        self.release_scratchpad_buffers();
    }

    fn forward_logits_and_tap_hidden(
        &self,
        batch: &ForwardBatch,
        kv_pool: &mut KvBlockPool,
        tap_layers: [usize; 3],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        DecoderTransformer::forward_logits_and_tap_hidden(self, batch, kv_pool, tap_layers)
    }

    fn load_lora_adapter(&self, name: String, path: &std::path::Path) -> Result<u32> {
        let mut reg = self
            .lora_registry
            .write()
            .map_err(|_| RinferError::BackendError("lora registry poisoned".into()))?;
        reg.load_from_dir(
            name,
            path,
            self.backend.as_ref(),
            self.config.compute_dtype,
            self.start_layer,
            self.end_layer,
            self.tp_comm.rank(),
            self.tp_comm.world_size(),
        )
    }

    fn unload_lora_adapter(&self, name: &str) -> Result<bool> {
        let mut reg = self
            .lora_registry
            .write()
            .map_err(|_| RinferError::BackendError("lora registry poisoned".into()))?;
        Ok(reg.unload(name))
    }

    fn list_lora_adapters(&self) -> Vec<String> {
        self.lora_registry
            .read()
            .map(|r| r.list())
            .unwrap_or_default()
    }

    fn resolve_lora_id(&self, name: &str) -> Option<u32> {
        self.lora_registry
            .read()
            .ok()
            .and_then(|r| r.resolve_id(name))
    }

    fn forward_hidden_states(&self, batch: &ForwardBatch, kv_pool: &mut KvBlockPool) -> Result<Vec<f32>> {
        let (_, hidden_opt, _) = self.forward_core_dt(batch, kv_pool, ForwardOutMode::AllHiddenF32)?;
        Ok(hidden_opt.unwrap_or_default())
    }

    fn forward_score(&self, batch: &ForwardBatch, kv_pool: &mut KvBlockPool) -> Result<Option<Vec<f32>>> {
        if self.score_head.is_none() {
            return Ok(None);
        }
        let (_, score_opt, _) = self.forward_core_dt(batch, kv_pool, ForwardOutMode::ScoreF32)?;
        Ok(score_opt)
    }
}
