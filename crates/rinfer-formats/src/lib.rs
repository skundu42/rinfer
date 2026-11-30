pub mod gguf;
pub mod lora;
pub mod resolver;
pub mod safetensors;

pub use gguf::{gguf_to_hf_name, EitherWeight, GgmlType, GgufArchive, GgufTensorInfo, GgufValue};
pub use lora::{load_lora_weights, LoraAdapterConfig, LoraTarget, LoraWeights, RawLoraTensor};
pub use resolver::{resolve_model_path, resolve_model_path_with_download, ResolvedModel};
pub use safetensors::{QuantizationConfig, SafetensorInfo, SafetensorsArchive};

use rinfer_core::{ComputeBackend, Result, RinferError, Tensor};
use std::path::Path;

/// Unified weight reader over HuggingFace Safetensors or GGUF archives.
pub enum WeightSource {
    Safetensors {
        archive: SafetensorsArchive,
        quant_cfg: QuantizationConfig,
    },
    Gguf {
        archive: GgufArchive,
    },
}

impl WeightSource {
    pub fn open(resolved: &ResolvedModel) -> Result<Self> {
        match resolved {
            ResolvedModel::SafetensorsDir(dir) => Self::open_safetensors_dir(dir),
            ResolvedModel::GgufFile(file) => Ok(Self::Gguf {
                archive: GgufArchive::open(file)?,
            }),
        }
    }

    pub fn open_safetensors_dir(dir: &Path) -> Result<Self> {
        let archive = SafetensorsArchive::open_dir_or_file(dir)?;
        let cfg_path = dir.join("config.json");
        let quant_cfg = if cfg_path.exists() {
            let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)
                .unwrap_or_default();
            v.get("quantization_config")
                .or_else(|| v.get("quantization"))
                .and_then(|q| serde_json::from_value(q.clone()).ok())
                .unwrap_or_default()
        } else {
            QuantizationConfig::default()
        };
        Ok(Self::Safetensors { archive, quant_cfg })
    }

    pub fn contains(&self, name: &str) -> bool {
        match self {
            WeightSource::Safetensors { archive, .. } => archive.contains(name),
            WeightSource::Gguf { archive } => archive.resolve_name(name).is_some(),
        }
    }

    pub fn load_dense_or_quant(
        &self,
        name: &str,
        backend: &dyn ComputeBackend,
    ) -> Result<EitherWeight> {
        match self {
            WeightSource::Safetensors { archive, quant_cfg } => {
                if let Some(qt) = archive.try_load_affine_quant_tensor(name, quant_cfg, backend)? {
                    return Ok(EitherWeight::Quantized(qt));
                }
                Ok(EitherWeight::Dense(archive.load_tensor(name, backend)?))
            }
            WeightSource::Gguf { archive } => archive.load_dense_or_quant(name, None, backend),
        }
    }

    pub fn load_tensor(&self, name: &str, backend: &dyn ComputeBackend) -> Result<Tensor> {
        match self {
            WeightSource::Safetensors { archive, .. } => archive.load_tensor(name, backend),
            WeightSource::Gguf { archive } => match archive.load_dense_or_quant(name, None, backend)? {
                EitherWeight::Dense(t) => Ok(t),
                EitherWeight::Quantized(_) => Err(RinferError::FormatError(format!(
                    "expected dense tensor '{name}', found quantized GGUF tensor"
                ))),
            },
        }
    }

    pub fn load_tensor_slice(
        &self,
        name: &str,
        dim: usize,
        start: usize,
        end: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<Tensor> {
        match self {
            WeightSource::Safetensors { archive, .. } => {
                archive.load_tensor_slice(name, dim, start, end, backend)
            }
            WeightSource::Gguf { archive } => {
                if dim != 0 {
                    return Err(RinferError::Unsupported(
                        "GGUF quantized slicing supports dim == 0".into(),
                    ));
                }
                match archive.load_dense_or_quant(name, Some((start, end)), backend)? {
                    EitherWeight::Dense(t) => Ok(t),
                    EitherWeight::Quantized(_) => Err(RinferError::FormatError(format!(
                        "expected dense tensor '{name}' for slice"
                    ))),
                }
            }
        }
    }
}
