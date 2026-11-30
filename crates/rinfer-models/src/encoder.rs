use crate::config::{HiddenAct, LayerKind, ModelConfig};
use rinfer_core::{ComputeBackend, DType, Result, RinferError, Shape, Tensor};
use rinfer_formats::WeightSource;
use serde::Deserialize;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingType {
    Last,
    Mean,
    Cls,
    None,
}

impl PoolingType {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "last" => Ok(Self::Last),
            "mean" | "avg" => Ok(Self::Mean),
            "cls" => Ok(Self::Cls),
            "none" | "all" => Ok(Self::None),
            other => Err(RinferError::InvalidArgument(format!(
                "unsupported pooling_type '{other}' (expected last|mean|cls|none)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Last => "last",
            Self::Mean => "mean",
            Self::Cls => "cls",
            Self::None => "none",
        }
    }

    pub fn default_for_model_type(model_type: &str, architectures: &[String]) -> Self {
        let mt = model_type.to_ascii_lowercase();
        let arch = architectures.join(" ").to_ascii_lowercase();
        if mt.contains("modernbert") || mt.contains("nomic") || mt.contains("mpnet") {
            Self::Mean
        } else if mt.contains("bert") || arch.contains("bert") || mt.contains("roberta") {
            Self::Cls
        } else {
            Self::Last
        }
    }
}

/// Pools `[seq_len, hidden_size]` hidden states into a single vector (or full sequence for `None`),
/// optionally truncates to `matryoshka_dim`, and optionally applies L2 normalization.
pub fn pool_and_normalize(
    hidden: &[f32],
    seq_len: usize,
    hidden_size: usize,
    pooling: PoolingType,
    l2_normalize: bool,
    matryoshka_dim: Option<usize>,
) -> Result<Vec<f32>> {
    if hidden_size == 0 || seq_len == 0 || hidden.len() < seq_len * hidden_size {
        return Err(RinferError::InvalidArgument(format!(
            "invalid hidden states shape for pooling: len={}, seq_len={seq_len}, hidden={hidden_size}",
            hidden.len()
        )));
    }
    let dim = matryoshka_dim
        .map(|d| d.min(hidden_size).max(1))
        .unwrap_or(hidden_size);

    match pooling {
        PoolingType::None => {
            let mut out = Vec::with_capacity(seq_len * dim);
            for t in 0..seq_len {
                let row = &hidden[t * hidden_size..t * hidden_size + dim];
                if l2_normalize {
                    out.extend_from_slice(&l2_norm_vec(row));
                } else {
                    out.extend_from_slice(row);
                }
            }
            Ok(out)
        }
        PoolingType::Cls => {
            let mut out = hidden[..dim].to_vec();
            if l2_normalize {
                out = l2_norm_vec(&out);
            }
            Ok(out)
        }
        PoolingType::Last => {
            let off = (seq_len - 1) * hidden_size;
            let mut out = hidden[off..off + dim].to_vec();
            if l2_normalize {
                out = l2_norm_vec(&out);
            }
            Ok(out)
        }
        PoolingType::Mean => {
            let mut out = vec![0.0f32; dim];
            let inv = 1.0 / (seq_len as f32);
            for t in 0..seq_len {
                let row = &hidden[t * hidden_size..t * hidden_size + dim];
                for (acc, &v) in out.iter_mut().zip(row.iter()) {
                    *acc += v * inv;
                }
            }
            if l2_normalize {
                out = l2_norm_vec(&out);
            }
            Ok(out)
        }
    }
}

pub fn l2_norm_vec(v: &[f32]) -> Vec<f32> {
    let norm: f32 = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm <= 1e-12 {
        return v.to_vec();
    }
    let inv = 1.0 / norm;
    v.iter().map(|&x| x * inv).collect()
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..n {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        dot / denom
    }
}

#[derive(Debug, Clone)]
pub struct BertEncoderConfig {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub type_vocab_size: usize,
    pub layer_norm_eps: f32,
    pub num_labels: usize,
    pub pad_token_id: usize,
    pub position_id_offset: usize,
    pub default_pooling: PoolingType,
    pub compute_dtype: DType,
}

#[derive(Debug, Deserialize)]
struct RawBertJson {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    vocab_size: Option<usize>,
    hidden_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    intermediate_size: Option<usize>,
    max_position_embeddings: Option<usize>,
    type_vocab_size: Option<usize>,
    layer_norm_eps: Option<f32>,
    norm_eps: Option<f32>,
    num_labels: Option<usize>,
    id2label: Option<serde_json::Map<String, serde_json::Value>>,
    pad_token_id: Option<usize>,
}

impl BertEncoderConfig {
    pub fn from_json_str(raw: &str, compute_dtype: DType) -> Result<Self> {
        let j: RawBertJson = serde_json::from_str(raw)
            .map_err(|e| RinferError::ConfigError(format!("parse encoder config.json: {e}")))?;
        let model_type = j.model_type.unwrap_or_else(|| "bert".to_string());
        let architectures = j.architectures.unwrap_or_default();
        let mt_lower = model_type.to_ascii_lowercase();
        let pad_token_id = j.pad_token_id.unwrap_or(if mt_lower.contains("roberta") { 1 } else { 0 });
        let position_id_offset = if mt_lower.contains("roberta") || mt_lower.contains("camembert") {
            pad_token_id + 1
        } else {
            0
        };
        let num_labels = j
            .num_labels
            .or_else(|| j.id2label.as_ref().map(|m| m.len()))
            .unwrap_or(0);
        let default_pooling = PoolingType::default_for_model_type(&model_type, &architectures);
        Ok(Self {
            model_type,
            architectures,
            vocab_size: j.vocab_size.unwrap_or(30522),
            hidden_size: j.hidden_size.unwrap_or(768),
            num_hidden_layers: j.num_hidden_layers.unwrap_or(12),
            num_attention_heads: j.num_attention_heads.unwrap_or(12),
            intermediate_size: j.intermediate_size.unwrap_or(3072),
            max_position_embeddings: j.max_position_embeddings.unwrap_or(512),
            type_vocab_size: j.type_vocab_size.unwrap_or(2),
            layer_norm_eps: j.layer_norm_eps.or(j.norm_eps).unwrap_or(1e-12),
            num_labels,
            pad_token_id,
            position_id_offset,
            default_pooling,
            compute_dtype,
        })
    }

    pub fn from_hf_dir(dir: &Path, compute_dtype: DType) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_path)?;
        Self::from_json_str(&raw, compute_dtype)
    }

    /// Returns true if `config.json` in `dir` describes an encoder-only BERT/RoBERTa/ModernBERT model.
    pub fn is_encoder_config_dir(dir: &Path) -> bool {
        let cfg_path = dir.join("config.json");
        let Ok(raw) = std::fs::read_to_string(cfg_path) else {
            return false;
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return false;
        };
        let mt = v
            .get("model_type")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(
            mt.as_str(),
            "bert"
                | "roberta"
                | "xlm-roberta"
                | "xlm_roberta"
                | "modernbert"
                | "camembert"
                | "electra"
                | "mpnet"
                | "nomic_bert"
        ) {
            return true;
        }
        if let Some(archs) = v.get("architectures").and_then(|a| a.as_array()) {
            for a in archs {
                if let Some(s) = a.as_str() {
                    let sl = s.to_ascii_lowercase();
                    if sl.starts_with("bert")
                        || sl.starts_with("roberta")
                        || sl.starts_with("xlmroberta")
                        || sl.starts_with("modernbert")
                        || sl.starts_with("camembert")
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Converts into a descriptive `ModelConfig` for reporting on `/v1/models` and `rinfer inspect`.
    pub fn to_model_config(&self) -> ModelConfig {
        let head_dim = self.hidden_size / self.num_attention_heads.max(1);
        ModelConfig {
            model_type: self.model_type.clone(),
            architectures: self.architectures.clone(),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_attention_heads,
            head_dim,
            rms_norm_eps: self.layer_norm_eps,
            attention_bias: true,
            hidden_act: HiddenAct::GeluTanh,
            max_position_embeddings: self.max_position_embeddings,
            layer_types: vec![LayerKind::FullAttention; self.num_hidden_layers],
            bos_token_id: None,
            eos_token_ids: Vec::new(),
            compute_dtype: self.compute_dtype,
            ..ModelConfig::default()
        }
    }
}

struct BertDense {
    weight: Tensor,       // [out, in]
    bias: Option<Tensor>, // [out]
}

impl BertDense {
    fn forward(&self, b: &dyn ComputeBackend, x: &Tensor, out: &mut Tensor) -> Result<()> {
        b.matmul(x, &self.weight, out)?;
        if let Some(bias) = &self.bias {
            b.add_bias_inplace(out, bias)?;
        }
        Ok(())
    }
}

struct BertLayer {
    q_proj: BertDense,
    k_proj: BertDense,
    v_proj: BertDense,
    o_proj: BertDense,
    attn_norm_w: Tensor,
    attn_norm_b: Option<Tensor>,
    ffn_up: BertDense,
    ffn_down: BertDense,
    ffn_norm_w: Tensor,
    ffn_norm_b: Option<Tensor>,
    pre_norm: bool,
}

enum ClassifierHead {
    Direct(BertDense),
    RobertaTwoLayer {
        dense: BertDense,
        out_proj: BertDense,
    },
}

/// Bidirectional encoder transformer supporting BERT, RoBERTa, XLM-RoBERTa, ModernBERT, and BGE-Reranker.
pub struct BertEncoderModel {
    pub config: BertEncoderConfig,
    pub model_config: ModelConfig,
    pub backend: Arc<dyn ComputeBackend>,
    word_embeddings: Tensor,
    position_embeddings: Option<Tensor>,
    token_type_embeddings: Option<Tensor>,
    emb_norm_w: Option<Tensor>,
    emb_norm_b: Option<Tensor>,
    layers: Vec<BertLayer>,
    pooler: Option<BertDense>,
    classifier: Option<ClassifierHead>,
}

fn find_prefix(source: &WeightSource) -> &'static str {
    for pfx in [
        "bert.",
        "roberta.",
        "xlm_roberta.",
        "model.",
        "",
    ] {
        if source.contains(&format!("{pfx}embeddings.word_embeddings.weight"))
            || source.contains(&format!("{pfx}embeddings.tok_embeddings.weight"))
        {
            return pfx;
        }
    }
    ""
}

fn load_casted(
    source: &WeightSource,
    name: &str,
    backend: &dyn ComputeBackend,
    dt: DType,
) -> Result<Tensor> {
    let t = source.load_tensor(name, backend)?;
    if t.dtype == dt {
        return Ok(t);
    }
    let mut dst = backend.alloc(t.shape, dt)?;
    backend.cast_dtype(&t, &mut dst)?;
    Ok(dst)
}

fn try_load_casted(
    source: &WeightSource,
    names: &[String],
    backend: &dyn ComputeBackend,
    dt: DType,
) -> Result<Option<Tensor>> {
    for n in names {
        if source.contains(n) {
            return Ok(Some(load_casted(source, n, backend, dt)?));
        }
    }
    Ok(None)
}

fn load_dense(
    source: &WeightSource,
    w_name: &str,
    b_name: Option<&str>,
    backend: &dyn ComputeBackend,
    dt: DType,
) -> Result<BertDense> {
    let weight = load_casted(source, w_name, backend, dt)?;
    let bias = match b_name {
        Some(bn) if source.contains(bn) => Some(load_casted(source, bn, backend, dt)?),
        _ => None,
    };
    Ok(BertDense { weight, bias })
}

fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
        out.push(u * scale);
    }
    out
}

fn make_det_tensor(
    backend: &dyn ComputeBackend,
    seed: u64,
    dims: &[usize],
    scale: f32,
    dt: DType,
) -> Result<Tensor> {
    let n: usize = dims.iter().product();
    let vals = det_vec(seed, n, scale);
    let f32_t = backend.from_host_bytes(
        bytemuck::cast_slice(&vals),
        Shape::new(dims)?,
        DType::F32,
    )?;
    if dt == DType::F32 {
        Ok(f32_t)
    } else {
        let mut out = backend.alloc(Shape::new(dims)?, dt)?;
        backend.cast_dtype(&f32_t, &mut out)?;
        Ok(out)
    }
}

fn make_const_tensor(
    backend: &dyn ComputeBackend,
    val: f32,
    dims: &[usize],
    dt: DType,
) -> Result<Tensor> {
    let n: usize = dims.iter().product();
    let vals = vec![val; n];
    let f32_t = backend.from_host_bytes(
        bytemuck::cast_slice(&vals),
        Shape::new(dims)?,
        DType::F32,
    )?;
    if dt == DType::F32 {
        Ok(f32_t)
    } else {
        let mut out = backend.alloc(Shape::new(dims)?, dt)?;
        backend.cast_dtype(&f32_t, &mut out)?;
        Ok(out)
    }
}

impl BertEncoderModel {
    pub fn load(
        dir: &Path,
        source: &WeightSource,
        backend: Arc<dyn ComputeBackend>,
        dtype: DType,
    ) -> Result<Self> {
        let config = BertEncoderConfig::from_hf_dir(dir, dtype)?;
        let model_config = config.to_model_config();
        let b = backend.as_ref();
        let pfx = find_prefix(source);

        let word_embeddings = try_load_casted(
            source,
            &[
                format!("{pfx}embeddings.word_embeddings.weight"),
                format!("{pfx}embeddings.tok_embeddings.weight"),
            ],
            b,
            dtype,
        )?
        .ok_or_else(|| RinferError::ConfigError("missing encoder word_embeddings.weight".into()))?;

        let position_embeddings = try_load_casted(
            source,
            &[format!("{pfx}embeddings.position_embeddings.weight")],
            b,
            dtype,
        )?;
        let token_type_embeddings = try_load_casted(
            source,
            &[format!("{pfx}embeddings.token_type_embeddings.weight")],
            b,
            dtype,
        )?;
        let emb_norm_w = try_load_casted(
            source,
            &[
                format!("{pfx}embeddings.LayerNorm.weight"),
                format!("{pfx}embeddings.norm.weight"),
            ],
            b,
            dtype,
        )?;
        let emb_norm_b = try_load_casted(
            source,
            &[
                format!("{pfx}embeddings.LayerNorm.bias"),
                format!("{pfx}embeddings.norm.bias"),
            ],
            b,
            dtype,
        )?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let lp = format!("{pfx}encoder.layer.{i}");
            let (q_proj, k_proj, v_proj, o_proj, attn_norm_w, attn_norm_b, ffn_up, ffn_down, ffn_norm_w, ffn_norm_b, pre_norm) =
                if source.contains(&format!("{lp}.attention.self.query.weight")) {
                    let qp = load_dense(
                        source,
                        &format!("{lp}.attention.self.query.weight"),
                        Some(&format!("{lp}.attention.self.query.bias")),
                        b,
                        dtype,
                    )?;
                    let kp = load_dense(
                        source,
                        &format!("{lp}.attention.self.key.weight"),
                        Some(&format!("{lp}.attention.self.key.bias")),
                        b,
                        dtype,
                    )?;
                    let vp = load_dense(
                        source,
                        &format!("{lp}.attention.self.value.weight"),
                        Some(&format!("{lp}.attention.self.value.bias")),
                        b,
                        dtype,
                    )?;
                    let op = load_dense(
                        source,
                        &format!("{lp}.attention.output.dense.weight"),
                        Some(&format!("{lp}.attention.output.dense.bias")),
                        b,
                        dtype,
                    )?;
                    let anw = try_load_casted(
                        source,
                        &[
                            format!("{lp}.attention.output.LayerNorm.weight"),
                            format!("{lp}.attention.output.LayerNorm.gamma"),
                        ],
                        b,
                        dtype,
                    )?
                    .ok_or_else(|| {
                        RinferError::ConfigError(format!("missing {lp}.attention.output.LayerNorm.weight"))
                    })?;
                    let anb = try_load_casted(
                        source,
                        &[
                            format!("{lp}.attention.output.LayerNorm.bias"),
                            format!("{lp}.attention.output.LayerNorm.beta"),
                        ],
                        b,
                        dtype,
                    )?;
                    let fu = load_dense(
                        source,
                        &format!("{lp}.intermediate.dense.weight"),
                        Some(&format!("{lp}.intermediate.dense.bias")),
                        b,
                        dtype,
                    )?;
                    let fd = load_dense(
                        source,
                        &format!("{lp}.output.dense.weight"),
                        Some(&format!("{lp}.output.dense.bias")),
                        b,
                        dtype,
                    )?;
                    let fnw = try_load_casted(
                        source,
                        &[
                            format!("{lp}.output.LayerNorm.weight"),
                            format!("{lp}.output.LayerNorm.gamma"),
                        ],
                        b,
                        dtype,
                    )?
                    .ok_or_else(|| {
                        RinferError::ConfigError(format!("missing {lp}.output.LayerNorm.weight"))
                    })?;
                    let fnb = try_load_casted(
                        source,
                        &[
                            format!("{lp}.output.LayerNorm.bias"),
                            format!("{lp}.output.LayerNorm.beta"),
                        ],
                        b,
                        dtype,
                    )?;
                    (qp, kp, vp, op, anw, anb, fu, fd, fnw, fnb, false)
                } else {
                    // Alternate naming (e.g. ModernBERT/custom pre-norm encoders)
                    let mp = if source.contains(&format!("layers.{i}.attn.Wqkv.weight")) {
                        format!("layers.{i}")
                    } else {
                        format!("model.layers.{i}")
                    };
                    let wqkv = load_casted(source, &format!("{mp}.attn.Wqkv.weight"), b, dtype)?;
                    let h = config.hidden_size;
                    let q_w = wqkv.slice_outer(0, h)?;
                    let k_w = wqkv.slice_outer(h, h)?;
                    let v_w = wqkv.slice_outer(2 * h, h)?;
                    let op = load_dense(
                        source,
                        &format!("{mp}.attn.Wo.weight"),
                        Some(&format!("{mp}.attn.Wo.bias")),
                        b,
                        dtype,
                    )?;
                    let anw = try_load_casted(
                        source,
                        &[format!("{mp}.attn_norm.weight")],
                        b,
                        dtype,
                    )?
                    .unwrap_or(make_const_tensor(b, 1.0, &[h], dtype)?);
                    let fnw = try_load_casted(
                        source,
                        &[format!("{mp}.mlp_norm.weight")],
                        b,
                        dtype,
                    )?
                    .unwrap_or(make_const_tensor(b, 1.0, &[h], dtype)?);
                    let fu = load_dense(
                        source,
                        &format!("{mp}.mlp.Wi.weight"),
                        Some(&format!("{mp}.mlp.Wi.bias")),
                        b,
                        dtype,
                    )?;
                    let fd = load_dense(
                        source,
                        &format!("{mp}.mlp.Wo.weight"),
                        Some(&format!("{mp}.mlp.Wo.bias")),
                        b,
                        dtype,
                    )?;
                    (
                        BertDense { weight: q_w, bias: None },
                        BertDense { weight: k_w, bias: None },
                        BertDense { weight: v_w, bias: None },
                        op,
                        anw,
                        None,
                        fu,
                        fd,
                        fnw,
                        None,
                        true,
                    )
                };

            layers.push(BertLayer {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                attn_norm_w,
                attn_norm_b,
                ffn_up,
                ffn_down,
                ffn_norm_w,
                ffn_norm_b,
                pre_norm,
            });
        }

        let pooler = if source.contains(&format!("{pfx}pooler.dense.weight")) {
            Some(load_dense(
                source,
                &format!("{pfx}pooler.dense.weight"),
                Some(&format!("{pfx}pooler.dense.bias")),
                b,
                dtype,
            )?)
        } else {
            None
        };

        let classifier = if source.contains("classifier.dense.weight")
            && source.contains("classifier.out_proj.weight")
        {
            Some(ClassifierHead::RobertaTwoLayer {
                dense: load_dense(
                    source,
                    "classifier.dense.weight",
                    Some("classifier.dense.bias"),
                    b,
                    dtype,
                )?,
                out_proj: load_dense(
                    source,
                    "classifier.out_proj.weight",
                    Some("classifier.out_proj.bias"),
                    b,
                    dtype,
                )?,
            })
        } else if source.contains("classifier.weight") {
            Some(ClassifierHead::Direct(load_dense(
                source,
                "classifier.weight",
                Some("classifier.bias"),
                b,
                dtype,
            )?))
        } else if source.contains("score.weight") {
            Some(ClassifierHead::Direct(load_dense(
                source,
                "score.weight",
                Some("score.bias"),
                b,
                dtype,
            )?))
        } else {
            None
        };

        Ok(Self {
            config,
            model_config,
            backend,
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            emb_norm_w,
            emb_norm_b,
            layers,
            pooler,
            classifier,
        })
    }

    pub fn from_synthetic(
        config: BertEncoderConfig,
        backend: Arc<dyn ComputeBackend>,
    ) -> Result<Self> {
        let b = backend.as_ref();
        let dt = config.compute_dtype;
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let v = config.vocab_size;
        let model_config = config.to_model_config();

        let word_embeddings = make_det_tensor(b, 101, &[v, h], 0.05, dt)?;
        let position_embeddings =
            Some(make_det_tensor(b, 102, &[config.max_position_embeddings, h], 0.02, dt)?);
        let token_type_embeddings = if config.type_vocab_size > 0 {
            Some(make_det_tensor(b, 103, &[config.type_vocab_size, h], 0.01, dt)?)
        } else {
            None
        };
        let emb_norm_w = Some(make_const_tensor(b, 1.0, &[h], dt)?);
        let emb_norm_b = Some(make_const_tensor(b, 0.0, &[h], dt)?);

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let s = (i as u64 + 1) * 1000;
            let make_d = |off: u64, rows: usize, cols: usize| -> Result<BertDense> {
                Ok(BertDense {
                    weight: make_det_tensor(b, s + off, &[rows, cols], 0.04, dt)?,
                    bias: Some(make_det_tensor(b, s + off + 50, &[rows], 0.005, dt)?),
                })
            };
            layers.push(BertLayer {
                q_proj: make_d(1, h, h)?,
                k_proj: make_d(2, h, h)?,
                v_proj: make_d(3, h, h)?,
                o_proj: make_d(4, h, h)?,
                attn_norm_w: make_const_tensor(b, 1.0, &[h], dt)?,
                attn_norm_b: Some(make_const_tensor(b, 0.0, &[h], dt)?),
                ffn_up: make_d(5, inter, h)?,
                ffn_down: make_d(6, h, inter)?,
                ffn_norm_w: make_const_tensor(b, 1.0, &[h], dt)?,
                ffn_norm_b: Some(make_const_tensor(b, 0.0, &[h], dt)?),
                pre_norm: false,
            });
        }

        let pooler = Some(BertDense {
            weight: make_det_tensor(b, 9001, &[h, h], 0.04, dt)?,
            bias: Some(make_const_tensor(b, 0.0, &[h], dt)?),
        });
        let classifier = if config.num_labels > 0 {
            Some(ClassifierHead::Direct(BertDense {
                weight: make_det_tensor(b, 9501, &[config.num_labels, h], 0.05, dt)?,
                bias: Some(make_const_tensor(b, 0.0, &[config.num_labels], dt)?),
            }))
        } else {
            None
        };

        Ok(Self {
            config,
            model_config,
            backend,
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            emb_norm_w,
            emb_norm_b,
            layers,
            pooler,
            classifier,
        })
    }

    pub fn has_classifier(&self) -> bool {
        self.classifier.is_some()
    }

    fn forward_hidden_tensor(
        &self,
        token_ids: &[u32],
        token_type_ids: Option<&[u32]>,
    ) -> Result<Tensor> {
        let s = token_ids.len();
        if s == 0 {
            return Err(RinferError::InvalidArgument(
                "encoder input token_ids must not be empty".into(),
            ));
        }
        let b = self.backend.as_ref();
        let dt = self.config.compute_dtype;
        let h = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        let head_dim = h / n_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let ids_t = b.from_host_bytes(bytemuck::cast_slice(token_ids), Shape::new(&[s])?, DType::U32)?;
        let mut hidden = b.alloc(Shape::new(&[s, h])?, dt)?;
        b.embedding_gather(&self.word_embeddings, &ids_t, &mut hidden)?;

        if let Some(pos_tbl) = &self.position_embeddings {
            let max_pos = pos_tbl.shape.dim(0)?.saturating_sub(1);
            let pos_ids: Vec<u32> = (0..s)
                .map(|i| ((i + self.config.position_id_offset).min(max_pos)) as u32)
                .collect();
            let pos_t = b.from_host_bytes(bytemuck::cast_slice(&pos_ids), Shape::new(&[s])?, DType::U32)?;
            let mut pos_emb = b.alloc(Shape::new(&[s, h])?, dt)?;
            b.embedding_gather(pos_tbl, &pos_t, &mut pos_emb)?;
            b.add_inplace(&mut hidden, &pos_emb)?;
        }

        if let Some(tt_tbl) = &self.token_type_embeddings {
            let max_tt = tt_tbl.shape.dim(0)?.saturating_sub(1);
            let tt_ids: Vec<u32> = match token_type_ids {
                Some(tids) if tids.len() == s => tids.iter().map(|&t| (t as usize).min(max_tt) as u32).collect(),
                _ => vec![0u32; s],
            };
            let tt_t = b.from_host_bytes(bytemuck::cast_slice(&tt_ids), Shape::new(&[s])?, DType::U32)?;
            let mut tt_emb = b.alloc(Shape::new(&[s, h])?, dt)?;
            b.embedding_gather(tt_tbl, &tt_t, &mut tt_emb)?;
            b.add_inplace(&mut hidden, &tt_emb)?;
        }

        if self.emb_norm_w.is_some() || self.emb_norm_b.is_some() {
            let mut normed = b.alloc(Shape::new(&[s, h])?, dt)?;
            b.layer_norm(
                &hidden,
                self.emb_norm_w.as_ref(),
                self.emb_norm_b.as_ref(),
                self.config.layer_norm_eps,
                &mut normed,
            )?;
            hidden = normed;
        }

        let mut q = b.alloc(Shape::new(&[s, h])?, dt)?;
        let mut k = b.alloc(Shape::new(&[s, h])?, dt)?;
        let mut v = b.alloc(Shape::new(&[s, h])?, dt)?;
        let mut attn_out_4d = b.alloc(Shape::new(&[1, s, n_heads, head_dim])?, dt)?;
        let mut o_out = b.alloc(Shape::new(&[s, h])?, dt)?;
        let mut norm_tmp = b.alloc(Shape::new(&[s, h])?, dt)?;

        for layer in &self.layers {
            let attn_in = if layer.pre_norm {
                b.layer_norm(
                    &hidden,
                    Some(&layer.attn_norm_w),
                    layer.attn_norm_b.as_ref(),
                    self.config.layer_norm_eps,
                    &mut norm_tmp,
                )?;
                &norm_tmp
            } else {
                &hidden
            };

            layer.q_proj.forward(b, attn_in, &mut q)?;
            layer.k_proj.forward(b, attn_in, &mut k)?;
            layer.v_proj.forward(b, attn_in, &mut v)?;

            let q_4d = q.view_reshape(&[1, s, n_heads, head_dim])?;
            let k_4d = k.view_reshape(&[1, s, n_heads, head_dim])?;
            let v_4d = v.view_reshape(&[1, s, n_heads, head_dim])?;
            b.full_attention(&q_4d, &k_4d, &v_4d, scale, false, &mut attn_out_4d)?;

            let attn_2d = attn_out_4d.view_reshape(&[s, h])?;
            layer.o_proj.forward(b, &attn_2d, &mut o_out)?;
            b.add_inplace(&mut hidden, &o_out)?;

            if !layer.pre_norm {
                b.layer_norm(
                    &hidden,
                    Some(&layer.attn_norm_w),
                    layer.attn_norm_b.as_ref(),
                    self.config.layer_norm_eps,
                    &mut norm_tmp,
                )?;
                b.copy_tensor(&norm_tmp, &mut hidden)?;
            }

            let inter = layer.ffn_up.weight.shape.dim(0)?;
            let ffn_in = if layer.pre_norm {
                b.layer_norm(
                    &hidden,
                    Some(&layer.ffn_norm_w),
                    layer.ffn_norm_b.as_ref(),
                    self.config.layer_norm_eps,
                    &mut norm_tmp,
                )?;
                &norm_tmp
            } else {
                &hidden
            };

            let mut up = b.alloc(Shape::new(&[s, inter])?, dt)?;
            layer.ffn_up.forward(b, ffn_in, &mut up)?;
            b.gelu_inplace(&mut up, false)?;
            let mut down = b.alloc(Shape::new(&[s, h])?, dt)?;
            layer.ffn_down.forward(b, &up, &mut down)?;
            b.add_inplace(&mut hidden, &down)?;

            if !layer.pre_norm {
                b.layer_norm(
                    &hidden,
                    Some(&layer.ffn_norm_w),
                    layer.ffn_norm_b.as_ref(),
                    self.config.layer_norm_eps,
                    &mut norm_tmp,
                )?;
                b.copy_tensor(&norm_tmp, &mut hidden)?;
            }
        }

        Ok(hidden)
    }

    pub fn forward_hidden_states(
        &self,
        token_ids: &[u32],
        token_type_ids: Option<&[u32]>,
    ) -> Result<Vec<f32>> {
        let s = token_ids.len();
        let h = self.config.hidden_size;
        let b = self.backend.as_ref();
        b.begin_step()?;
        let hidden = self.forward_hidden_tensor(token_ids, token_type_ids)?;
        let out_f32 = if hidden.dtype == DType::F32 {
            hidden
        } else {
            let mut f = b.alloc(Shape::new(&[s, h])?, DType::F32)?;
            b.cast_dtype(&hidden, &mut f)?;
            f
        };
        b.end_step_and_sync()?;
        let bytes = b.copy_to_host(&out_f32)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }

    pub fn forward_pooled(
        &self,
        token_ids: &[u32],
        token_type_ids: Option<&[u32]>,
        pooling: Option<PoolingType>,
        l2_normalize: bool,
        matryoshka_dim: Option<usize>,
    ) -> Result<Vec<f32>> {
        let hidden = self.forward_hidden_states(token_ids, token_type_ids)?;
        let p = pooling.unwrap_or(self.config.default_pooling);
        pool_and_normalize(
            &hidden,
            token_ids.len(),
            self.config.hidden_size,
            p,
            l2_normalize,
            matryoshka_dim,
        )
    }

    pub fn forward_classify(
        &self,
        token_ids: &[u32],
        token_type_ids: Option<&[u32]>,
    ) -> Result<Vec<f32>> {
        let b = self.backend.as_ref();
        let dt = self.config.compute_dtype;
        let h = self.config.hidden_size;
        b.begin_step()?;
        let hidden = self.forward_hidden_tensor(token_ids, token_type_ids)?;
        let cls = hidden.slice_outer(0, 1)?;

        let logits = match &self.classifier {
            Some(ClassifierHead::Direct(head)) => {
                let mut pooled = cls;
                if let Some(pooler) = &self.pooler {
                    let mut p = b.alloc(Shape::new(&[1, h])?, dt)?;
                    pooler.forward(b, &pooled, &mut p)?;
                    // Apply tanh via host roundtrip for exact BERT pooler semantics on 1 row.
                    let pf32 = if dt == DType::F32 {
                        p.clone()
                    } else {
                        let mut f = b.alloc(Shape::new(&[1, h])?, DType::F32)?;
                        b.cast_dtype(&p, &mut f)?;
                        f
                    };
                    b.end_step_and_sync()?;
                    let raw = b.copy_to_host(&pf32)?;
                    let tanh_vals: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&raw)
                        .iter()
                        .map(|&v| v.tanh())
                        .collect();
                    b.begin_step()?;
                    let tf = b.from_host_bytes(
                        bytemuck::cast_slice(&tanh_vals),
                        Shape::new(&[1, h])?,
                        DType::F32,
                    )?;
                    if dt == DType::F32 {
                        pooled = tf;
                    } else {
                        let mut back = b.alloc(Shape::new(&[1, h])?, dt)?;
                        b.cast_dtype(&tf, &mut back)?;
                        pooled = back;
                    }
                }
                let out_dim = head.weight.shape.dim(0)?;
                let mut out = b.alloc(Shape::new(&[1, out_dim])?, dt)?;
                head.forward(b, &pooled, &mut out)?;
                out
            }
            Some(ClassifierHead::RobertaTwoLayer { dense, out_proj }) => {
                let mut p = b.alloc(Shape::new(&[1, h])?, dt)?;
                dense.forward(b, &cls, &mut p)?;
                let pf32 = if dt == DType::F32 {
                    p
                } else {
                    let mut f = b.alloc(Shape::new(&[1, h])?, DType::F32)?;
                    b.cast_dtype(&p, &mut f)?;
                    f
                };
                b.end_step_and_sync()?;
                let raw = b.copy_to_host(&pf32)?;
                let tanh_vals: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&raw)
                    .iter()
                    .map(|&v| v.tanh())
                    .collect();
                b.begin_step()?;
                let tf = b.from_host_bytes(
                    bytemuck::cast_slice(&tanh_vals),
                    Shape::new(&[1, h])?,
                    DType::F32,
                )?;
                let act = if dt == DType::F32 {
                    tf
                } else {
                    let mut back = b.alloc(Shape::new(&[1, h])?, dt)?;
                    b.cast_dtype(&tf, &mut back)?;
                    back
                };
                let out_dim = out_proj.weight.shape.dim(0)?;
                let mut out = b.alloc(Shape::new(&[1, out_dim])?, dt)?;
                out_proj.forward(b, &act, &mut out)?;
                out
            }
            None => {
                b.end_step_and_sync()?;
                return Err(RinferError::Unsupported(
                    "encoder model has no classification/score head".into(),
                ));
            }
        };

        let out_dim = logits.shape.dim(1)?;
        let out_f32 = if logits.dtype == DType::F32 {
            logits
        } else {
            let mut f = b.alloc(Shape::new(&[1, out_dim])?, DType::F32)?;
            b.cast_dtype(&logits, &mut f)?;
            f
        };
        b.end_step_and_sync()?;
        let bytes = b.copy_to_host(&out_f32)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }
}
