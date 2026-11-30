use rinfer_core::{DType, Result, RinferError, RopeScaling, RopeStyle};
use rinfer_formats::{GgufArchive, QuantizationConfig, WeightSource};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HiddenAct {
    Silu,
    GeluTanh,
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

/// Unified LLM architecture configuration parsed from HF `config.json` or GGUF metadata.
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
}

impl ModelConfig {
    pub fn from_hf_dir(dir: &Path, weights: Option<&WeightSource>) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let txt = std::fs::read_to_string(&cfg_path).map_err(|e| {
            RinferError::ConfigError(format!("cannot read {}: {e}", cfg_path.display()))
        })?;
        let root: serde_json::Value = serde_json::from_str(&txt)
            .map_err(|e| RinferError::ConfigError(format!("invalid config.json: {e}")))?;

        // Qwen3-VL places text model fields under `text_config`
        let text_val = root.get("text_config").unwrap_or(&root);

        let model_type = root
            .get("model_type")
            .or_else(|| text_val.get("model_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
            .to_string();

        let architectures: Vec<String> = root
            .get("architectures")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();

        let vocab_size = get_usize(text_val, &root, "vocab_size")?;
        let hidden_size = get_usize(text_val, &root, "hidden_size")?;
        let intermediate_size = get_usize(text_val, &root, "intermediate_size")?;
        let num_hidden_layers = get_usize(text_val, &root, "num_hidden_layers")?;
        let num_attention_heads = get_usize(text_val, &root, "num_attention_heads")?;
        let num_key_value_heads = text_val
            .get("num_key_value_heads")
            .or_else(|| root.get("num_key_value_heads"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(num_attention_heads);

        let head_dim = text_val
            .get("head_dim")
            .or_else(|| root.get("head_dim"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(hidden_size / num_attention_heads);

        let rms_norm_eps = text_val
            .get("rms_norm_eps")
            .or_else(|| root.get("rms_norm_eps"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32;

        let is_gemma = model_type.starts_with("gemma");
        let rms_norm_offset = if is_gemma { 1.0 } else { 0.0 };

        let use_qk_norm = model_type.starts_with("qwen3")
            || weights
                .map(|w| w.contains("model.layers.0.self_attn.q_norm.weight"))
                .unwrap_or(false);

        let attention_bias = text_val
            .get("attention_bias")
            .or_else(|| root.get("attention_bias"))
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| model_type.starts_with("qwen2"));

        let act_str = text_val
            .get("hidden_act")
            .or_else(|| root.get("hidden_act"))
            .and_then(|v| v.as_str())
            .unwrap_or("silu");
        let hidden_act = if act_str.contains("gelu") {
            HiddenAct::GeluTanh
        } else {
            HiddenAct::Silu
        };

        let tie_word_embeddings = text_val
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let max_position_embeddings = text_val
            .get("max_position_embeddings")
            .or_else(|| root.get("max_position_embeddings"))
            .and_then(|v| v.as_u64())
            .unwrap_or(32768) as usize;

        let rope_theta = text_val
            .get("rope_theta")
            .or_else(|| root.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or(10000.0) as f32;

        let rope_scaling = parse_rope_scaling(
            text_val
                .get("rope_scaling")
                .or_else(|| root.get("rope_scaling")),
        );

        let use_sliding = text_val
            .get("use_sliding_window")
            .or_else(|| root.get("use_sliding_window"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let sliding_window = if use_sliding || is_gemma || model_type == "mistral" {
            text_val
                .get("sliding_window")
                .or_else(|| root.get("sliding_window"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        } else {
            None
        };

        let logit_softcap = text_val
            .get("final_logit_softcapping")
            .or_else(|| text_val.get("attn_logit_softcapping"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);

        let bos_token_id = text_val
            .get("bos_token_id")
            .or_else(|| root.get("bos_token_id"))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);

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
            .and_then(|q| serde_json::from_value(q.clone()).ok())
            .unwrap_or_default();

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

        let image_token_id = root
            .get("image_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let vision_start_token_id = root
            .get("vision_start_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let vision_end_token_id = root
            .get("vision_end_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);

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
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .or_else(|| {
                gguf.tensors
                    .get("token_embd.weight")
                    .and_then(|t| t.shape.first().copied())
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
            rms_norm_offset: if arch.starts_with("gemma") { 1.0 } else { 0.0 },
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
            default_temperature: 0.7,
            default_top_p: 0.95,
            default_top_k: 20,
            quant_cfg: QuantizationConfig::default(),
            image_token_id: None,
            vision_start_token_id: None,
            vision_end_token_id: None,
        })
    }
}

fn get_usize(a: &serde_json::Value, b: &serde_json::Value, key: &str) -> Result<usize> {
    a.get(key)
        .or_else(|| b.get(key))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .ok_or_else(|| RinferError::ConfigError(format!("missing '{key}' in config.json")))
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
