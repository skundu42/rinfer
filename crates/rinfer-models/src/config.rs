use crate::registry::{classify_model, ArchitectureFamily};
use rinfer_core::{
    tq3_supported_head_dim, DType, KvCacheMode, Result, RinferError, RopeScaling, RopeStyle,
};
use rinfer_formats::{GgufArchive, QuantizationConfig, WeightSource};
use rinfer_kv::KvLayerSpec;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HiddenAct {
    Silu,
    GeluTanh,
}

/// Per-layer token-mixer kind covering all 2026 dense, hybrid, linear-attention, MLA, and SSM models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerKind {
    FullAttention,
    SlidingAttention,
    ChunkedAttention,
    NoPeAttention,
    GatedDeltaNet,
    Mamba2,
    LightningLinearAttn,
    MultiHeadLatentAttn,
}

impl LayerKind {
    pub fn is_attention(self) -> bool {
        matches!(
            self,
            LayerKind::FullAttention
                | LayerKind::SlidingAttention
                | LayerKind::ChunkedAttention
                | LayerKind::NoPeAttention
        )
    }

    pub fn is_global_attention(self) -> bool {
        matches!(
            self,
            LayerKind::FullAttention | LayerKind::NoPeAttention
        )
    }
}

/// Sparse MoE gating function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RouterKind {
    Softmax,
    Sigmoid,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EosTokenIds {
    One(u32),
    Many(Vec<u32>),
}

impl EosTokenIds {
    pub fn into_vec(self) -> Vec<u32> {
        match self {
            EosTokenIds::One(id) => vec![id],
            EosTokenIds::Many(v) => v,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawGenConfig {
    eos_token_id: Option<EosTokenIds>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
}

/// Architecture parameters specific to Thinking Machines Inkling-2 Loop models.
#[derive(Debug, Clone)]
pub struct Inkling2LoopConfig {
    pub padded_vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub local_layer_ids: Vec<usize>,
    pub swa_num_attention_heads: usize,
    pub swa_num_key_value_heads: usize,
    pub swa_head_dim: usize,
    pub sliding_window_size: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub log_scaling_n_floor: f32,
    pub log_scaling_alpha: f32,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub sconv_kernel_size: usize,
    pub n_layers_per_attn_res_block: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_num_passes: usize,
    pub loop_gate_rank: usize,
    pub route_scale: f32,
}

/// Unified LLM architecture configuration parsed from HF `config.json` or GGUF metadata,
/// supporting all 2026 vLLM families (Qwen3.5/3.6/3.8, Gemma 4, DeepSeek-V3/V4, GLM-5, Kimi K2/K3,
/// Llama 4, GPT-OSS, Nemotron-3/H, Granite 4, MiniMax-M2/M3, Mistral-3, ERNIE-4.5/5, Cohere2).
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rms_norm_offset: f32,
    pub use_qk_norm: bool,
    pub attention_bias: bool,
    pub hidden_act: HiddenAct,
    pub tie_word_embeddings: bool,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    pub rope_style: RopeStyle,
    pub rope_scaling: RopeScaling,
    pub sliding_window: Option<usize>,
    pub logit_softcap: Option<f32>,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub compute_dtype: DType,
    pub default_temperature: f32,
    pub default_top_p: f32,
    pub default_top_k: usize,
    pub quant_cfg: QuantizationConfig,
    /// Optional VLM vision special token IDs.
    pub image_token_id: Option<u32>,
    pub vision_start_token_id: Option<u32>,
    pub vision_end_token_id: Option<u32>,

    // ---- 2026 hybrid, attention, SSM, MLA & MoE fields ----
    pub layer_types: Vec<LayerKind>,
    pub global_head_dim: Option<usize>,
    pub num_global_key_value_heads: Option<usize>,
    pub attention_k_eq_v: bool,
    pub num_kv_shared_layers: usize,
    pub attn_output_gate: bool,
    pub attention_sinks: bool,
    pub attention_chunk_size: Option<usize>,
    pub no_rope_layer_interval: Option<usize>,
    pub attn_temperature_tuning: bool,
    pub attn_scale_factor: f32,
    pub floor_scale: f32,
    pub partial_rotary_factor: f32,
    pub global_rope_theta: Option<f32>,
    pub global_partial_rotary_factor: Option<f32>,
    pub attn_logit_softcapping: Option<f32>,
    pub query_pre_attn_scalar: Option<f32>,
    pub hidden_size_per_layer_input: Option<usize>,
    pub use_gemma4_norms: bool,

    // Gated DeltaNet / Linear attention
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,

    // Mamba-2 SSM
    pub mamba_num_heads: usize,
    pub mamba_head_dim: usize,
    pub ssm_state_size: usize,
    pub mamba_d_conv: usize,
    pub mamba_n_groups: usize,

    // Multi-Head Latent Attention (MLA: DeepSeek-V3/V4, GLM-5, Kimi K2/K3)
    pub kv_lora_rank: Option<usize>,
    pub q_lora_rank: Option<usize>,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub mla_mscale: f32,

    // Sparse MoE
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: Option<usize>,
    pub shared_expert_intermediate_size: Option<usize>,
    pub num_shared_experts: usize,
    pub moe_router_kind: RouterKind,
    pub moe_has_e_score_correction_bias: bool,
    pub moe_norm_topk_prob: bool,
    pub moe_routed_scaling_factor: f32,
    pub moe_swiglu_limit: Option<f32>,
    pub moe_layer_freq: usize,
    pub first_k_dense_replace: usize,
    pub parallel_dense_and_moe: bool,

    // Inkling-2 Loop
    pub inkling2: Option<Inkling2LoopConfig>,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            model_type: "llama".into(),
            architectures: vec!["LlamaForCausalLM".into()],
            vocab_size: 32000,
            hidden_size: 4096,
            intermediate_size: 11008,
            num_hidden_layers: 32,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rms_norm_offset: 0.0,
            use_qk_norm: false,
            attention_bias: false,
            hidden_act: HiddenAct::Silu,
            tie_word_embeddings: false,
            max_position_embeddings: 32768,
            rope_theta: 10000.0,
            rope_style: RopeStyle::NeoX,
            rope_scaling: RopeScaling::None,
            sliding_window: None,
            logit_softcap: None,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            compute_dtype: DType::BF16,
            default_temperature: 0.7,
            default_top_p: 0.95,
            default_top_k: 20,
            quant_cfg: QuantizationConfig::default(),
            image_token_id: None,
            vision_start_token_id: None,
            vision_end_token_id: None,
            layer_types: Vec::new(),
            global_head_dim: None,
            num_global_key_value_heads: None,
            attention_k_eq_v: false,
            num_kv_shared_layers: 0,
            attn_output_gate: false,
            attention_sinks: false,
            attention_chunk_size: None,
            no_rope_layer_interval: None,
            attn_temperature_tuning: false,
            attn_scale_factor: 0.1,
            floor_scale: 8192.0,
            partial_rotary_factor: 1.0,
            global_rope_theta: None,
            global_partial_rotary_factor: None,
            attn_logit_softcapping: None,
            query_pre_attn_scalar: None,
            hidden_size_per_layer_input: None,
            use_gemma4_norms: false,
            linear_num_key_heads: 0,
            linear_num_value_heads: 0,
            linear_key_head_dim: 0,
            linear_value_head_dim: 0,
            linear_conv_kernel_dim: 4,
            mamba_num_heads: 0,
            mamba_head_dim: 0,
            ssm_state_size: 64,
            mamba_d_conv: 4,
            mamba_n_groups: 1,
            kv_lora_rank: None,
            q_lora_rank: None,
            qk_nope_head_dim: 0,
            qk_rope_head_dim: 0,
            v_head_dim: 0,
            mla_mscale: 1.0,
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: None,
            shared_expert_intermediate_size: None,
            num_shared_experts: 0,
            moe_router_kind: RouterKind::Softmax,
            moe_has_e_score_correction_bias: false,
            moe_norm_topk_prob: true,
            moe_routed_scaling_factor: 1.0,
            moe_swiglu_limit: None,
            moe_layer_freq: 1,
            first_k_dense_replace: 0,
            parallel_dense_and_moe: false,
            inkling2: None,
        }
    }
}

impl ModelConfig {
    pub fn family(&self) -> ArchitectureFamily {
        classify_model(&self.model_type, &self.architectures)
    }

    pub fn is_inkling2_loop(&self) -> bool {
        self.inkling2.is_some()
    }

    /// Logical number of KV/conv layers executed per forward pass (unrolling middle-cycle loops).
    pub fn logical_num_layers(&self) -> usize {
        if let Some(ref ic) = self.inkling2 {
            let extra = ic.loop_num_passes.saturating_sub(1) * ic.loop_end.saturating_sub(ic.loop_start);
            self.num_hidden_layers + extra
        } else {
            self.num_hidden_layers
        }
    }

    pub fn effective_layer_kind(&self, global_layer: usize) -> LayerKind {
        self.layer_types
            .get(global_layer)
            .copied()
            .unwrap_or(LayerKind::FullAttention)
    }

    /// Resolves source layer index (< global_layer) for Gemma 4 KV-shared layers (`num_kv_shared_layers > 0`).
    pub fn kv_shared_source_global(&self, global_layer: usize) -> Option<usize> {
        if self.num_kv_shared_layers == 0 || self.num_kv_shared_layers >= self.num_hidden_layers {
            return None;
        }
        let first_shared = self.num_hidden_layers - self.num_kv_shared_layers;
        if global_layer < first_shared {
            return None;
        }
        let target_kind = self.effective_layer_kind(global_layer);
        (0..first_shared)
            .rev()
            .find(|&l| self.effective_layer_kind(l) == target_kind)
    }

    pub fn layer_head_dim(&self, global_layer: usize) -> usize {
        let kind = self.effective_layer_kind(global_layer);
        match kind {
            LayerKind::MultiHeadLatentAttn => {
                (self.qk_nope_head_dim + self.qk_rope_head_dim).max(self.v_head_dim).max(1)
            }
            _ if kind.is_global_attention() => self.global_head_dim.unwrap_or(self.head_dim),
            _ => self.head_dim,
        }
    }

    pub fn layer_kv_heads(&self, global_layer: usize, tp_size: usize) -> usize {
        let tp = tp_size.max(1);
        let kind = self.effective_layer_kind(global_layer);
        let full = match kind {
            LayerKind::MultiHeadLatentAttn => self.num_attention_heads,
            _ if kind.is_global_attention() => {
                self.num_global_key_value_heads.unwrap_or(self.num_key_value_heads)
            }
            _ => self.num_key_value_heads,
        };
        if full >= tp {
            full / tp
        } else {
            1
        }
    }

    /// Computes per-layer KV cache specs for `[start_layer..end_layer)` under TP=`tp_size`.
    pub fn kv_layer_specs(
        &self,
        start_layer: usize,
        end_layer: usize,
        tp_size: usize,
    ) -> Vec<KvLayerSpec> {
        self.kv_layer_specs_with_mode(start_layer, end_layer, tp_size, KvCacheMode::Standard)
    }

    /// Computes per-layer KV cache specs for `[start_layer..end_layer)` under TP=`tp_size` and `kv_mode`.
    pub fn kv_layer_specs_with_mode(
        &self,
        start_layer: usize,
        end_layer: usize,
        tp_size: usize,
        kv_mode: KvCacheMode,
    ) -> Vec<KvLayerSpec> {
        let mut specs = Vec::with_capacity(end_layer.saturating_sub(start_layer));
        for g in start_layer..end_layer {
            let kind = self.effective_layer_kind(g);
            if kind == LayerKind::MultiHeadLatentAttn {
                specs.push(KvLayerSpec::MlaLatent {
                    kv_lora_rank: self.kv_lora_rank.unwrap_or(512),
                    qk_rope_head_dim: self.qk_rope_head_dim,
                });
                continue;
            }
            if !kind.is_attention() {
                specs.push(KvLayerSpec::None);
                continue;
            }
            if let Some(src_global) = self.kv_shared_source_global(g) {
                if src_global >= start_layer && src_global < g {
                    specs.push(KvLayerSpec::SharedFrom(src_global - start_layer));
                    continue;
                }
            }
            let num_kv_heads = self.layer_kv_heads(g, tp_size);
            let head_dim = self.layer_head_dim(g);
            if kv_mode == KvCacheMode::TurboQuant3 && tq3_supported_head_dim(head_dim) {
                specs.push(KvLayerSpec::TurboQuant3 {
                    num_kv_heads,
                    head_dim,
                });
            } else {
                specs.push(KvLayerSpec::Standard {
                    num_kv_heads,
                    head_dim,
                });
            }
        }
        specs
    }

    pub fn is_moe_layer(&self, global_layer: usize) -> bool {
        self.num_experts > 0
            && global_layer >= self.first_k_dense_replace
            && (self.moe_layer_freq <= 1 || global_layer % self.moe_layer_freq == 0)
    }

    pub fn summary(&self) -> String {
        let (mut full, mut swa, mut chunked, mut nope, mut gdn, mut mamba, mut light, mut mla) =
            (0usize, 0, 0, 0, 0, 0, 0, 0);
        for l in 0..self.num_hidden_layers {
            match self.effective_layer_kind(l) {
                LayerKind::FullAttention => full += 1,
                LayerKind::SlidingAttention => swa += 1,
                LayerKind::ChunkedAttention => chunked += 1,
                LayerKind::NoPeAttention => nope += 1,
                LayerKind::GatedDeltaNet => gdn += 1,
                LayerKind::Mamba2 => mamba += 1,
                LayerKind::LightningLinearAttn => light += 1,
                LayerKind::MultiHeadLatentAttn => mla += 1,
            }
        }
        let mut parts = Vec::new();
        if full > 0 { parts.push(format!("{full}x FullAttn")); }
        if swa > 0 { parts.push(format!("{swa}x SlidingAttn")); }
        if chunked > 0 { parts.push(format!("{chunked}x ChunkedAttn")); }
        if nope > 0 { parts.push(format!("{nope}x NoPE")); }
        if gdn > 0 { parts.push(format!("{gdn}x GatedDeltaNet")); }
        if mamba > 0 { parts.push(format!("{mamba}x Mamba2")); }
        if light > 0 { parts.push(format!("{light}x LightningAttn")); }
        if mla > 0 { parts.push(format!("{mla}x MLA")); }
        if self.num_kv_shared_layers > 0 {
            parts.push(format!("kv_shared={}", self.num_kv_shared_layers));
        }
        if self.num_experts > 0 {
            parts.push(format!(
                "MoE({}x top-k={}, d_ff={}{})",
                self.num_experts,
                self.num_experts_per_tok,
                self.moe_intermediate_size.unwrap_or(self.intermediate_size),
                if self.parallel_dense_and_moe { ", +parallel_dense" } else { "" }
            ));
        }
        parts.join(", ")
    }

    pub fn from_hf_dir(dir: &Path, weights: Option<&WeightSource>) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let txt = std::fs::read_to_string(&cfg_path).map_err(|e| {
            RinferError::ConfigError(format!("cannot read {}: {e}", cfg_path.display()))
        })?;
        let root: serde_json::Value = serde_json::from_str(&txt)
            .map_err(|e| RinferError::ConfigError(format!("invalid config.json: {e}")))?;

        // VLMs / multimodal models place text model fields under `text_config`
        let text_val = root.get("text_config").unwrap_or(&root);

        let root_mt = root.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
        let text_mt = text_val.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
        let model_type = if !root_mt.is_empty() {
            root_mt.to_string()
        } else if !text_mt.is_empty() {
            text_mt.to_string()
        } else {
            "llama".to_string()
        };

        let architectures: Vec<String> = root
            .get("architectures")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();

        let raw_vocab_size = get_usize(text_val, &root, "vocab_size")?;
        let unpadded_vocab_size = get_opt_usize(text_val, &root, "unpadded_vocab_size")
            .unwrap_or(raw_vocab_size);
        let hidden_size = get_usize(text_val, &root, "hidden_size")?;
        let num_hidden_layers = get_usize(text_val, &root, "num_hidden_layers")?;
        let num_attention_heads = get_usize(text_val, &root, "num_attention_heads")?;

        let moe_intermediate_size = get_opt_usize(text_val, &root, "moe_intermediate_size");
        let intermediate_size = get_opt_usize(text_val, &root, "intermediate_size")
            .unwrap_or_else(|| moe_intermediate_size.unwrap_or(hidden_size * 4));

        let num_key_value_heads = get_opt_usize(text_val, &root, "num_key_value_heads")
            .unwrap_or(num_attention_heads);

        let head_dim = get_opt_usize(text_val, &root, "head_dim")
            .unwrap_or(hidden_size / num_attention_heads.max(1));
        let global_head_dim = get_opt_usize(text_val, &root, "global_head_dim");
        let num_global_key_value_heads = get_opt_usize(text_val, &root, "num_global_key_value_heads");

        let rms_norm_eps = get_opt_f32(text_val, &root, "rms_norm_eps").unwrap_or(1e-6);

        let family = classify_model(
            if !text_mt.is_empty() && root_mt.is_empty() { text_mt } else { &model_type },
            &architectures,
        );
        let vocab_size = if family == ArchitectureFamily::Inkling2Loop {
            unpadded_vocab_size
        } else {
            raw_vocab_size
        };
        let is_gemma2_or_3 = matches!(family, ArchitectureFamily::Gemma2 | ArchitectureFamily::Gemma3);
        let use_gemma4_norms = family == ArchitectureFamily::Gemma4;
        // Gemma 2, Gemma 3, and Qwen3.5/3.8/Next center RMSNorm weights at 0 (+1.0 offset);
        // Gemma 4 uses standard weight scale 1.0 (offset 0.0).
        let rms_norm_offset = if is_gemma2_or_3 || family == ArchitectureFamily::Qwen3Next {
            1.0
        } else {
            0.0
        };

        let use_qk_norm = matches!(
            family,
            ArchitectureFamily::Qwen3
                | ArchitectureFamily::Qwen3Next
                | ArchitectureFamily::Gemma3
                | ArchitectureFamily::Gemma4
                | ArchitectureFamily::Llama4
        ) || get_opt_bool(text_val, &root, "use_qk_norm").unwrap_or(false)
            || weights
                .map(|w| w.contains("model.layers.0.self_attn.q_norm.weight"))
                .unwrap_or(false);

        let attention_bias = get_opt_bool(text_val, &root, "attention_bias")
            .unwrap_or_else(|| matches!(family, ArchitectureFamily::Qwen2 | ArchitectureFamily::GptOss));

        let act_str = text_val
            .get("hidden_act")
            .or_else(|| root.get("hidden_act"))
            .or_else(|| text_val.get("hidden_activation"))
            .and_then(|v| v.as_str())
            .unwrap_or(if is_gemma2_or_3 || use_gemma4_norms { "gelu_pytorch_tanh" } else { "silu" });
        let hidden_act = if act_str.contains("gelu") {
            HiddenAct::GeluTanh
        } else {
            HiddenAct::Silu
        };

        let tie_word_embeddings = get_opt_bool(text_val, &root, "tie_word_embeddings").unwrap_or(false);
        let max_position_embeddings = get_opt_usize(text_val, &root, "max_position_embeddings")
            .or_else(|| get_opt_usize(text_val, &root, "model_max_length"))
            .unwrap_or(32768);

        // Support flat rope_theta, flat rope_parameters, AND nested rope_parameters.{sliding_attention,full_attention}
        let rope_params_obj = text_val
            .get("rope_parameters")
            .or_else(|| root.get("rope_parameters"));
        let rope_sliding_obj = rope_params_obj.and_then(|o| o.get("sliding_attention"));
        let rope_full_obj = rope_params_obj.and_then(|o| o.get("full_attention"));

        let rope_theta = rope_sliding_obj
            .and_then(|o| o.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .or_else(|| {
                rope_params_obj
                    .and_then(|o| o.get("rope_theta"))
                    .and_then(|v| v.as_f64())
            })
            .or_else(|| {
                text_val
                    .get("rope_theta")
                    .or_else(|| root.get("rope_theta"))
                    .and_then(|v| v.as_f64())
            })
            .unwrap_or(10000.0) as f32;

        let global_rope_theta = rope_full_obj
            .and_then(|o| o.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .map(|x| x as f32);

        let partial_rotary_factor = rope_sliding_obj
            .and_then(|o| o.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .or_else(|| {
                rope_params_obj
                    .and_then(|o| o.get("partial_rotary_factor"))
                    .and_then(|v| v.as_f64())
            })
            .or_else(|| text_val.get("partial_rotary_factor").and_then(|v| v.as_f64()))
            .unwrap_or(1.0) as f32;

        let global_partial_rotary_factor = rope_full_obj
            .and_then(|o| o.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .map(|x| x as f32);

        let rope_scaling = parse_rope_scaling(
            text_val
                .get("rope_scaling")
                .or_else(|| root.get("rope_scaling"))
                .or(rope_params_obj),
        );

        let use_sliding = get_opt_bool(text_val, &root, "use_sliding_window").unwrap_or(false);
        let sliding_window = if use_sliding
            || matches!(
                family,
                ArchitectureFamily::Gemma2
                    | ArchitectureFamily::Gemma3
                    | ArchitectureFamily::Gemma4
                    | ArchitectureFamily::Mistral
                    | ArchitectureFamily::GptOss
                    | ArchitectureFamily::Cohere2
                    | ArchitectureFamily::Inkling2Loop
            )
            || text_val.get("sliding_window").is_some()
            || text_val.get("sliding_window_size").is_some()
        {
            get_opt_usize(text_val, &root, "sliding_window")
                .or_else(|| get_opt_usize(text_val, &root, "sliding_window_size"))
        } else {
            None
        };

        let logit_softcap = get_opt_f32(text_val, &root, "final_logit_softcapping");
        let attn_logit_softcapping = get_opt_f32(text_val, &root, "attn_logit_softcapping");
        let query_pre_attn_scalar = get_opt_f32(text_val, &root, "query_pre_attn_scalar");

        let bos_token_id = get_opt_usize(text_val, &root, "bos_token_id").map(|v| v as u32);
        let mut eos_token_ids = text_val
            .get("eos_token_id")
            .or_else(|| root.get("eos_token_id"))
            .and_then(|v| serde_json::from_value::<EosTokenIds>(v.clone()).ok())
            .map(|e| e.into_vec())
            .unwrap_or_else(|| vec![2]);

        let dtype_str = text_val
            .get("torch_dtype")
            .or_else(|| text_val.get("dtype"))
            .or_else(|| root.get("torch_dtype"))
            .and_then(|v| v.as_str())
            .unwrap_or("bfloat16");
        let compute_dtype = match dtype_str {
            "float16" | "f16" => DType::F16,
            "float32" | "f32" => DType::F32,
            _ => DType::BF16,
        };

        let quant_cfg: QuantizationConfig = root
            .get("quantization_config")
            .or_else(|| root.get("quantization"))
            .and_then(|q| serde_json::from_value(q.clone()).ok())
            .unwrap_or_default();

        // Hybrid / 2026 layer types
        let attention_k_eq_v = get_opt_bool(text_val, &root, "attention_k_eq_v").unwrap_or(false);
        let num_kv_shared_layers =
            get_opt_usize(text_val, &root, "num_kv_shared_layers").unwrap_or(0);
        let attn_output_gate = get_opt_bool(text_val, &root, "attn_output_gate")
            .unwrap_or(family == ArchitectureFamily::Qwen3Next);
        let attention_sinks = get_opt_bool(text_val, &root, "attention_sinks")
            .unwrap_or(family == ArchitectureFamily::GptOss);
        let attention_chunk_size = get_opt_usize(text_val, &root, "attention_chunk_size");
        let no_rope_layer_interval = get_opt_usize(text_val, &root, "no_rope_layer_interval")
            .or_else(|| if family == ArchitectureFamily::Llama4 { Some(4) } else { None });
        let attn_temperature_tuning =
            get_opt_bool(text_val, &root, "attn_temperature_tuning")
                .unwrap_or(family == ArchitectureFamily::Llama4);
        let attn_scale_factor = get_opt_f32(text_val, &root, "attn_scale").unwrap_or(0.1);
        let floor_scale = get_opt_f32(text_val, &root, "floor_scale").unwrap_or(8192.0);
        let hidden_size_per_layer_input =
            get_opt_usize(text_val, &root, "hidden_size_per_layer_input").filter(|&x| x > 0);

        let linear_num_key_heads =
            get_opt_usize(text_val, &root, "linear_num_key_heads").unwrap_or(0);
        let linear_num_value_heads =
            get_opt_usize(text_val, &root, "linear_num_value_heads").unwrap_or(0);
        let linear_key_head_dim =
            get_opt_usize(text_val, &root, "linear_key_head_dim").unwrap_or(0);
        let linear_value_head_dim =
            get_opt_usize(text_val, &root, "linear_value_head_dim").unwrap_or(0);
        let linear_conv_kernel_dim =
            get_opt_usize(text_val, &root, "linear_conv_kernel_dim").unwrap_or(4);

        let mamba_num_heads = get_opt_usize(text_val, &root, "mamba_num_heads")
            .or_else(|| get_opt_usize(text_val, &root, "n_mamba_heads"))
            .unwrap_or(0);
        let mamba_head_dim = get_opt_usize(text_val, &root, "mamba_head_dim").unwrap_or(64);
        let ssm_state_size = get_opt_usize(text_val, &root, "ssm_state_size").unwrap_or(128);
        let mamba_d_conv = get_opt_usize(text_val, &root, "conv_kernel")
            .or_else(|| get_opt_usize(text_val, &root, "mamba_d_conv"))
            .unwrap_or(4);
        let mamba_n_groups = get_opt_usize(text_val, &root, "n_groups").unwrap_or(1);

        let kv_lora_rank = get_opt_usize(text_val, &root, "kv_lora_rank");
        let q_lora_rank = get_opt_usize(text_val, &root, "q_lora_rank");
        let qk_nope_head_dim = get_opt_usize(text_val, &root, "qk_nope_head_dim").unwrap_or(0);
        let qk_rope_head_dim = get_opt_usize(text_val, &root, "qk_rope_head_dim").unwrap_or(0);
        let v_head_dim = get_opt_usize(text_val, &root, "v_head_dim").unwrap_or(head_dim);

        // MoE config
        let enable_moe_flag = get_opt_bool(text_val, &root, "enable_moe_block");
        let raw_num_experts = get_opt_usize(text_val, &root, "num_experts")
            .or_else(|| get_opt_usize(text_val, &root, "n_routed_experts"))
            .or_else(|| get_opt_usize(text_val, &root, "num_local_experts"))
            .unwrap_or(0);
        let num_experts = if enable_moe_flag == Some(false) {
            0
        } else {
            raw_num_experts
        };
        let num_experts_per_tok = get_opt_usize(text_val, &root, "num_experts_per_tok")
            .or_else(|| get_opt_usize(text_val, &root, "top_k_experts"))
            .unwrap_or(if num_experts > 0 { 2 } else { 0 });
        let shared_expert_intermediate_size =
            get_opt_usize(text_val, &root, "shared_expert_intermediate_size");
        let num_shared_experts = get_opt_usize(text_val, &root, "n_shared_experts")
            .unwrap_or(if shared_expert_intermediate_size.is_some() { 1 } else { 0 });
        let scoring_func = text_val
            .get("scoring_func")
            .or_else(|| root.get("scoring_func"))
            .and_then(|v| v.as_str())
            .unwrap_or(if family == ArchitectureFamily::Inkling2Loop { "sigmoid" } else { "softmax" });
        let moe_router_kind = if scoring_func.eq_ignore_ascii_case("sigmoid") {
            RouterKind::Sigmoid
        } else {
            RouterKind::Softmax
        };
        let moe_has_e_score_correction_bias = matches!(
            family,
            ArchitectureFamily::DeepSeekV3
                | ArchitectureFamily::GlmMoeDsa
                | ArchitectureFamily::Kimi
                | ArchitectureFamily::Inkling2Loop
        ) || get_opt_bool(text_val, &root, "use_e_score_correction_bias").unwrap_or(false)
            || get_opt_bool(text_val, &root, "use_gate_bias").unwrap_or(false);
        let moe_norm_topk_prob =
            get_opt_bool(text_val, &root, "norm_topk_prob").unwrap_or(true);
        let moe_routed_scaling_factor = get_opt_f32(text_val, &root, "routed_scaling_factor")
            .or_else(|| get_opt_f32(text_val, &root, "route_scale"))
            .unwrap_or(1.0);
        let moe_swiglu_limit = get_opt_f32(text_val, &root, "swiglu_limit");
        let moe_layer_freq = get_opt_usize(text_val, &root, "moe_layer_freq")
            .or_else(|| get_opt_usize(text_val, &root, "interleave_moe_layer_step"))
            .unwrap_or(1);
        let first_k_dense_replace =
            get_opt_usize(text_val, &root, "first_k_dense_replace").unwrap_or(0);
        let parallel_dense_and_moe = family == ArchitectureFamily::Gemma4 && num_experts > 0;

        // Parse or synthesize layer_types [0..num_hidden_layers]
        let layer_types = parse_layer_types(
            text_val,
            &root,
            family,
            num_hidden_layers,
            sliding_window,
            attention_chunk_size,
            no_rope_layer_interval,
            kv_lora_rank.is_some(),
        );

        let mut default_temperature = 0.7f32;
        let mut default_top_p = 0.95f32;
        let mut default_top_k = 20usize;
        let gen_path = dir.join("generation_config.json");
        if gen_path.exists() {
            if let Ok(gtxt) = std::fs::read_to_string(&gen_path) {
                if let Ok(gc) = serde_json::from_str::<RawGenConfig>(&gtxt) {
                    if let Some(eos) = gc.eos_token_id {
                        for id in eos.into_vec() {
                            if !eos_token_ids.contains(&id) {
                                eos_token_ids.push(id);
                            }
                        }
                    }
                    if let Some(t) = gc.temperature {
                        default_temperature = t;
                    }
                    if let Some(tp) = gc.top_p {
                        default_top_p = tp;
                    }
                    if let Some(tk) = gc.top_k {
                        default_top_k = tk;
                    }
                }
            }
        }

        let image_token_id = get_opt_usize(&root, text_val, "image_token_id").map(|v| v as u32);
        let vision_start_token_id =
            get_opt_usize(&root, text_val, "vision_start_token_id").map(|v| v as u32);
        let vision_end_token_id =
            get_opt_usize(&root, text_val, "vision_end_token_id").map(|v| v as u32);

        let inkling2 = if family == ArchitectureFamily::Inkling2Loop {
            let local_layer_ids: Vec<usize> = text_val
                .get("local_layer_ids")
                .or_else(|| root.get("local_layer_ids"))
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default();
            let lc = text_val.get("loop_config").or_else(|| root.get("loop_config"));
            let loop_start = lc.and_then(|v| v.get("core_start")).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let loop_end = lc.and_then(|v| v.get("core_end")).and_then(|v| v.as_u64()).unwrap_or(num_hidden_layers as u64) as usize;
            let loop_num_passes = lc.and_then(|v| v.get("num_passes")).and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            let loop_gate_rank = lc.and_then(|v| v.get("gate_rank")).and_then(|v| v.as_u64()).unwrap_or(64) as usize;
            Some(Inkling2LoopConfig {
                padded_vocab_size: raw_vocab_size,
                unpadded_vocab_size,
                local_layer_ids,
                swa_num_attention_heads: get_opt_usize(text_val, &root, "swa_num_attention_heads").unwrap_or(num_attention_heads),
                swa_num_key_value_heads: get_opt_usize(text_val, &root, "swa_num_key_value_heads").unwrap_or(num_key_value_heads),
                swa_head_dim: get_opt_usize(text_val, &root, "swa_head_dim").unwrap_or(head_dim),
                sliding_window_size: get_opt_usize(text_val, &root, "sliding_window_size").unwrap_or(1024),
                d_rel: get_opt_usize(text_val, &root, "d_rel").unwrap_or(16),
                rel_extent: get_opt_usize(text_val, &root, "rel_extent").unwrap_or(1024),
                log_scaling_n_floor: get_opt_f32(text_val, &root, "log_scaling_n_floor").unwrap_or(8192.0),
                log_scaling_alpha: get_opt_f32(text_val, &root, "log_scaling_alpha").unwrap_or(0.1),
                qk_l2_clip_threshold: get_opt_f32(text_val, &root, "qk_l2_clip_threshold").unwrap_or(22.627417),
                rel_l2_clip_threshold: get_opt_f32(text_val, &root, "rel_l2_clip_threshold").unwrap_or(8.0),
                sconv_kernel_size: get_opt_usize(text_val, &root, "sconv_kernel_size").unwrap_or(4),
                n_layers_per_attn_res_block: get_opt_usize(text_val, &root, "n_layers_per_attn_res_block").unwrap_or(6),
                mlp_gate_softcap: get_opt_f32(text_val, &root, "mlp_gate_softcap").unwrap_or(4.0),
                mlp_up_softcap: get_opt_f32(text_val, &root, "mlp_up_softcap").unwrap_or(25.0),
                loop_start,
                loop_end,
                loop_num_passes,
                loop_gate_rank,
                route_scale: moe_routed_scaling_factor,
            })
        } else {
            None
        };

        Ok(Self {
            model_type,
            architectures,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rms_norm_offset,
            use_qk_norm,
            attention_bias,
            hidden_act,
            tie_word_embeddings,
            max_position_embeddings,
            rope_theta,
            rope_style: RopeStyle::NeoX,
            rope_scaling,
            sliding_window,
            logit_softcap,
            bos_token_id,
            eos_token_ids,
            compute_dtype,
            default_temperature,
            default_top_p,
            default_top_k,
            quant_cfg,
            image_token_id,
            vision_start_token_id,
            vision_end_token_id,
            layer_types,
            global_head_dim,
            num_global_key_value_heads,
            attention_k_eq_v,
            num_kv_shared_layers,
            attn_output_gate,
            attention_sinks,
            attention_chunk_size,
            no_rope_layer_interval,
            attn_temperature_tuning,
            attn_scale_factor,
            floor_scale,
            partial_rotary_factor,
            global_rope_theta,
            global_partial_rotary_factor,
            attn_logit_softcapping,
            query_pre_attn_scalar,
            hidden_size_per_layer_input,
            use_gemma4_norms,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            mamba_num_heads,
            mamba_head_dim,
            ssm_state_size,
            mamba_d_conv,
            mamba_n_groups,
            kv_lora_rank,
            q_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            mla_mscale: 1.0,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            num_shared_experts,
            moe_router_kind,
            moe_has_e_score_correction_bias,
            moe_norm_topk_prob,
            moe_routed_scaling_factor,
            moe_swiglu_limit,
            moe_layer_freq,
            first_k_dense_replace,
            parallel_dense_and_moe,
            inkling2,
        })
    }

    pub fn from_gguf(gguf: &GgufArchive) -> Result<Self> {
        let arch = gguf.arch().to_string();
        let get_u = |suffix: &str| -> Option<usize> {
            gguf.metadata
                .get(&format!("{arch}.{suffix}"))
                .and_then(|v| v.as_u64())
                .map(|x| x as usize)
        };
        let get_f = |suffix: &str| -> Option<f32> {
            gguf.metadata
                .get(&format!("{arch}.{suffix}"))
                .and_then(|v| v.as_f32())
        };

        let hidden_size = get_u("embedding_length")
            .ok_or_else(|| RinferError::ConfigError("missing embedding_length in GGUF".into()))?;
        let intermediate_size = get_u("feed_forward_length").unwrap_or(hidden_size * 4);
        let num_hidden_layers = get_u("block_count")
            .ok_or_else(|| RinferError::ConfigError("missing block_count in GGUF".into()))?;
        let num_attention_heads = get_u("attention.head_count")
            .ok_or_else(|| RinferError::ConfigError("missing head_count in GGUF".into()))?;
        let num_key_value_heads = get_u("attention.head_count_kv").unwrap_or(num_attention_heads);
        let head_dim =
            get_u("attention.key_length").unwrap_or(hidden_size / num_attention_heads);
        let vocab_size = gguf
            .tensors
            .get("output.weight")
            .or_else(|| gguf.tensors.get("token_embd.weight"))
            .and_then(|t| t.shape.first().copied())
            .or_else(|| {
                gguf.metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(|v| v.as_array())
                    .map(|a| a.len())
            })
            .unwrap_or(32000);
        let rms_norm_eps = get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let rope_theta = get_f("rope.freq_base").unwrap_or(10000.0);
        let max_position_embeddings = get_u("context_length").unwrap_or(32768);
        let eos_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(2);
        let bos_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let use_qk_norm = gguf.resolve_name("model.layers.0.self_attn.q_norm.weight").is_some();
        let attention_bias = gguf.resolve_name("model.layers.0.self_attn.q_proj.bias").is_some();
        let tie_word_embeddings = gguf.resolve_name("lm_head.weight").is_none();
        let num_experts = get_u("expert_count").unwrap_or(0);
        let num_experts_per_tok = get_u("expert_used_count").unwrap_or(0);
        let moe_intermediate_size = get_u("expert_feed_forward_length");

        Ok(Self {
            model_type: arch.clone(),
            architectures: vec![format!("{arch}ForCausalLM")],
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rms_norm_offset: if arch.starts_with("gemma") && !arch.starts_with("gemma4") {
                1.0
            } else {
                0.0
            },
            use_qk_norm,
            attention_bias,
            hidden_act: if arch.starts_with("gemma") {
                HiddenAct::GeluTanh
            } else {
                HiddenAct::Silu
            },
            tie_word_embeddings,
            max_position_embeddings,
            rope_theta,
            rope_style: RopeStyle::NeoX,
            rope_scaling: RopeScaling::None,
            sliding_window: get_u("attention.sliding_window"),
            logit_softcap: get_f("final_logit_softcapping"),
            bos_token_id: bos_id,
            eos_token_ids: vec![eos_id],
            compute_dtype: DType::F16,
            quant_cfg: QuantizationConfig::default(),
            layer_types: vec![LayerKind::FullAttention; num_hidden_layers],
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            ..Default::default()
        })
    }
}

fn get_opt_usize(a: &serde_json::Value, b: &serde_json::Value, key: &str) -> Option<usize> {
    a.get(key)
        .or_else(|| b.get(key))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
}

fn get_opt_f32(a: &serde_json::Value, b: &serde_json::Value, key: &str) -> Option<f32> {
    a.get(key)
        .or_else(|| b.get(key))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
}

fn get_opt_bool(a: &serde_json::Value, b: &serde_json::Value, key: &str) -> Option<bool> {
    a.get(key)
        .or_else(|| b.get(key))
        .and_then(|v| v.as_bool())
}

fn get_usize(a: &serde_json::Value, b: &serde_json::Value, key: &str) -> Result<usize> {
    get_opt_usize(a, b, key)
        .ok_or_else(|| RinferError::ConfigError(format!("missing '{key}' in config.json")))
}

#[allow(clippy::too_many_arguments)]
fn parse_layer_types(
    text_val: &serde_json::Value,
    root: &serde_json::Value,
    family: ArchitectureFamily,
    num_layers: usize,
    sliding_window: Option<usize>,
    chunk_size: Option<usize>,
    no_rope_interval: Option<usize>,
    has_mla: bool,
) -> Vec<LayerKind> {
    if let Some(arr) = text_val
        .get("local_layer_ids")
        .or_else(|| root.get("local_layer_ids"))
        .and_then(|v| v.as_array())
    {
        if family == ArchitectureFamily::Inkling2Loop {
            let mut is_local = vec![false; num_layers];
            for item in arr {
                if let Some(idx) = item.as_u64() {
                    let i = idx as usize;
                    if i < num_layers {
                        is_local[i] = true;
                    }
                }
            }
            return is_local
                .into_iter()
                .map(|loc| {
                    if loc {
                        LayerKind::SlidingAttention
                    } else {
                        LayerKind::FullAttention
                    }
                })
                .collect();
        }
    }

    if let Some(arr) = text_val
        .get("layer_types")
        .or_else(|| root.get("layer_types"))
        .and_then(|v| v.as_array())
    {
        if arr.len() == num_layers {
            return arr
                .iter()
                .map(|x| match x.as_str().unwrap_or("full_attention") {
                    "linear_attention" => {
                        if family == ArchitectureFamily::MiniMax {
                            LayerKind::LightningLinearAttn
                        } else {
                            LayerKind::GatedDeltaNet
                        }
                    }
                    "mamba" | "mamba2" => LayerKind::Mamba2,
                    "sliding_attention" => LayerKind::SlidingAttention,
                    "chunked_attention" => LayerKind::ChunkedAttention,
                    "nope" | "no_rope" => LayerKind::NoPeAttention,
                    "mla" => LayerKind::MultiHeadLatentAttn,
                    _ => {
                        if has_mla {
                            LayerKind::MultiHeadLatentAttn
                        } else {
                            LayerKind::FullAttention
                        }
                    }
                })
                .collect();
        }
    }

    if let Some(pattern) = text_val
        .get("hybrid_override_pattern")
        .or_else(|| root.get("hybrid_override_pattern"))
        .and_then(|v| v.as_str())
    {
        if pattern.len() == num_layers {
            return pattern
                .chars()
                .map(|c| match c {
                    'M' => LayerKind::Mamba2,
                    '*' => LayerKind::FullAttention,
                    'L' => LayerKind::GatedDeltaNet,
                    _ => LayerKind::FullAttention,
                })
                .collect();
        }
    }

    // Synthesize schedule when explicit `layer_types` is absent
    (0..num_layers)
        .map(|l| {
            if has_mla {
                LayerKind::MultiHeadLatentAttn
            } else if family == ArchitectureFamily::GptOss {
                if l % 2 == 0 && sliding_window.is_some() {
                    LayerKind::SlidingAttention
                } else {
                    LayerKind::FullAttention
                }
            } else if family == ArchitectureFamily::Llama4 {
                if no_rope_interval.is_some_and(|iv| (l + 1) % iv == 0) {
                    LayerKind::NoPeAttention
                } else if chunk_size.is_some() {
                    LayerKind::ChunkedAttention
                } else {
                    LayerKind::FullAttention
                }
            } else if matches!(
                family,
                ArchitectureFamily::Gemma2 | ArchitectureFamily::Gemma3 | ArchitectureFamily::Cohere2
            ) {
                let pat = get_opt_usize(text_val, root, "sliding_window_pattern").unwrap_or(6);
                if (l + 1) % pat == 0 {
                    LayerKind::FullAttention
                } else if sliding_window.is_some() {
                    LayerKind::SlidingAttention
                } else {
                    LayerKind::FullAttention
                }
            } else if family == ArchitectureFamily::MiniMax {
                let iv = get_opt_usize(text_val, root, "full_attention_interval").unwrap_or(8);
                if (l + 1) % iv == 0 {
                    LayerKind::FullAttention
                } else {
                    LayerKind::LightningLinearAttn
                }
            } else {
                LayerKind::FullAttention
            }
        })
        .collect()
}

fn parse_rope_scaling(val: Option<&serde_json::Value>) -> RopeScaling {
    let Some(v) = val else {
        return RopeScaling::None;
    };
    if v.is_null() {
        return RopeScaling::None;
    }
    if v.get("mrope_section").is_some() {
        let sec: Vec<usize> = v
            .get("mrope_section")
            .and_then(|s| serde_json::from_value(s.clone()).ok())
            .unwrap_or_else(|| vec![16, 24, 24]);
        let interleaved = v
            .get("mrope_interleaved")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        return RopeScaling::MRope {
            sections: [
                sec.first().copied().unwrap_or(16),
                sec.get(1).copied().unwrap_or(24),
                sec.get(2).copied().unwrap_or(24),
            ],
            interleaved,
        };
    }
    let kind = v
        .get("rope_type")
        .or_else(|| v.get("type"))
        .and_then(|s| s.as_str())
        .unwrap_or("default");
    let factor = v.get("factor").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
    match kind {
        "linear" => RopeScaling::Linear { factor },
        "llama3" => RopeScaling::Llama3 {
            factor,
            low_freq_factor: v
                .get("low_freq_factor")
                .and_then(|x| x.as_f64())
                .unwrap_or(1.0) as f32,
            high_freq_factor: v
                .get("high_freq_factor")
                .and_then(|x| x.as_f64())
                .unwrap_or(4.0) as f32,
            original_max_position_embeddings: v
                .get("original_max_position_embeddings")
                .and_then(|x| x.as_u64())
                .unwrap_or(8192) as usize,
        },
        "yarn" => RopeScaling::YaRN {
            factor,
            original_max_position_embeddings: v
                .get("original_max_position_embeddings")
                .and_then(|x| x.as_u64())
                .unwrap_or(32768) as usize,
            beta_fast: v.get("beta_fast").and_then(|x| x.as_f64()).unwrap_or(32.0) as f32,
            beta_slow: v.get("beta_slow").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
            attention_factor: v
                .get("attention_factor")
                .and_then(|x| x.as_f64())
                .unwrap_or(1.0) as f32,
        },
        _ => RopeScaling::None,
    }
}
