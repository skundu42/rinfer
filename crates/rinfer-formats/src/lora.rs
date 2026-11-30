use crate::safetensors::SafetensorsArchive;
use rinfer_core::{DType, Result, RinferError};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

/// Parsed PEFT `adapter_config.json` metadata.
#[derive(Debug, Clone, Deserialize)]
pub struct LoraAdapterConfig {
    pub r: usize,
    pub lora_alpha: f32,
    #[serde(default)]
    pub target_modules: Vec<String>,
    #[serde(default)]
    pub bias: Option<String>,
    #[serde(default)]
    pub use_rslora: bool,
}

impl LoraAdapterConfig {
    pub fn scaling(&self) -> f32 {
        let r = self.r.max(1) as f32;
        if self.use_rslora {
            self.lora_alpha / r.sqrt()
        } else {
            self.lora_alpha / r
        }
    }
}

/// Supported linear projection targets inside each Transformer layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoraTarget {
    QProj,
    KProj,
    VProj,
    OProj,
    GateProj,
    UpProj,
    DownProj,
}

impl LoraTarget {
    pub fn from_module_name(name: &str) -> Option<Self> {
        match name {
            "q_proj" => Some(Self::QProj),
            "k_proj" => Some(Self::KProj),
            "v_proj" => Some(Self::VProj),
            "o_proj" => Some(Self::OProj),
            "gate_proj" | "w1" => Some(Self::GateProj),
            "up_proj" | "w3" => Some(Self::UpProj),
            "down_proj" | "w2" => Some(Self::DownProj),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RawLoraTensor {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub bytes: Vec<u8>,
}

/// Loaded host-side PEFT LoRA weights (`(layer_idx, target) -> (lora_A, lora_B)`).
#[derive(Debug, Clone)]
pub struct LoraWeights {
    pub config: LoraAdapterConfig,
    pub pairs: HashMap<(usize, LoraTarget), (RawLoraTensor, RawLoraTensor)>,
}

/// Parses PEFT key into `(layer_idx, LoraTarget, is_b)`.
fn parse_peft_lora_key(key: &str) -> Option<(usize, LoraTarget, bool)> {
    let is_b = if key.contains(".lora_B.") {
        true
    } else if key.contains(".lora_A.") {
        false
    } else {
        return None;
    };

    let layers_pos = key.find("layers.")?;
    let after = &key[layers_pos + "layers.".len()..];
    let dot_idx = after.find('.')?;
    let layer_idx: usize = after[..dot_idx].parse().ok()?;
    let rest = &after[dot_idx + 1..];

    let lora_marker = if is_b { ".lora_B." } else { ".lora_A." };
    let before_lora = rest.split(lora_marker).next()?;
    let mod_name = before_lora.rsplit('.').next()?;
    let target = LoraTarget::from_module_name(mod_name)?;
    Some((layer_idx, target, is_b))
}

/// Loads a PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`).
pub fn load_lora_weights(dir: &Path) -> Result<LoraWeights> {
    let cfg_path = dir.join("adapter_config.json");
    let cfg_txt = std::fs::read_to_string(&cfg_path).map_err(|e| {
        RinferError::FormatError(format!("failed reading {}: {e}", cfg_path.display()))
    })?;
    let config: LoraAdapterConfig = serde_json::from_str(&cfg_txt).map_err(|e| {
        RinferError::FormatError(format!("invalid {}: {e}", cfg_path.display()))
    })?;

    let st_path = dir.join("adapter_model.safetensors");
    let open_path = if st_path.exists() { st_path.as_path() } else { dir };
    let archive = SafetensorsArchive::open_dir_or_file(open_path)?;

    let mut partials: HashMap<(usize, LoraTarget), (Option<RawLoraTensor>, Option<RawLoraTensor>)> =
        HashMap::new();
    for (name, info) in &archive.tensors {
        let Some((layer, target, is_b)) = parse_peft_lora_key(name) else {
            continue;
        };
        let raw = archive.raw_bytes(name)?.to_vec();
        let rt = RawLoraTensor {
            shape: info.shape.clone(),
            dtype: info.dtype,
            bytes: raw,
        };
        let entry = partials.entry((layer, target)).or_insert((None, None));
        if is_b {
            entry.1 = Some(rt);
        } else {
            entry.0 = Some(rt);
        }
    }

    let mut pairs = HashMap::new();
    for (key, (a_opt, b_opt)) in partials {
        if let (Some(a), Some(b)) = (a_opt, b_opt) {
            pairs.insert(key, (a, b));
        }
    }
    Ok(LoraWeights { config, pairs })
}
