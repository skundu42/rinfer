pub mod audio;
pub mod preprocess;
pub mod qwen_vl;
pub mod siglip;

pub use audio::{
    compute_log_mel_spectrogram, decode_audio_source, decode_wav_mono_16k, encode_wav_pcm16,
    WhisperAudioConfig, WhisperAudioEncoder,
};
pub use preprocess::{
    decode_image_source, hash_image_bytes, preprocess_image_patches, preprocess_video_patches,
    smart_resize, PreprocessedImage,
};
pub use qwen_vl::{
    build_2d_vision_positions, build_mrope_positions, QwenVlVisionConfig, QwenVlVisionEncoder,
};
pub use siglip::{SiglipConfig, SiglipVisionEncoder};

use rinfer_core::{ComputeBackend, DType, Result, RinferError};
use rinfer_formats::WeightSource;
use rinfer_models::{EncodedVision, VisionEncoder};
use std::path::Path;

pub enum VisionModel {
    QwenVl(QwenVlVisionEncoder),
    Siglip(SiglipVisionEncoder),
}

impl VisionModel {
    pub fn try_load_from_dir(
        dir: &Path,
        source: &WeightSource,
        backend: &dyn ComputeBackend,
        compute_dtype: DType,
    ) -> Result<Option<Self>> {
        let cfg_path = dir.join("config.json");
        if !cfg_path.exists() {
            return Ok(None);
        }
        let root: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path)?).unwrap_or_default();
        let Some(vis_val) = root.get("vision_config") else {
            return Ok(None);
        };
        let model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if model_type.contains("qwen2_5_vl")
            || model_type.contains("qwen3_vl")
            || model_type.contains("qwen3_5")
            || model_type.contains("qwen4_exp")
        {
            let vcfg: QwenVlVisionConfig = serde_json::from_value(vis_val.clone())
                .map_err(|e| RinferError::ConfigError(format!("vision_config: {e}")))?;
            Ok(Some(Self::QwenVl(QwenVlVisionEncoder::load(
                vcfg,
                source,
                backend,
                compute_dtype,
            )?)))
        } else {
            let mut scfg: SiglipConfig = serde_json::from_value(vis_val.clone())
                .map_err(|e| RinferError::ConfigError(format!("siglip vision_config: {e}")))?;
            if scfg.out_hidden_size == 0 {
                scfg.out_hidden_size = root
                    .get("text_config")
                    .and_then(|t| t.get("hidden_size"))
                    .and_then(|h| h.as_u64())
                    .unwrap_or(scfg.hidden_size as u64) as usize;
            }
            Ok(Some(Self::Siglip(SiglipVisionEncoder::load(
                scfg,
                source,
                backend,
                compute_dtype,
            )?)))
        }
    }
}

impl VisionEncoder for VisionModel {
    fn encode_images(
        &self,
        images_bytes: &[Vec<u8>],
        backend: &dyn ComputeBackend,
    ) -> Result<EncodedVision> {
        match self {
            VisionModel::QwenVl(q) => q.encode_batch_images(images_bytes, backend),
            VisionModel::Siglip(s) => s.encode_batch_images(images_bytes, backend),
        }
    }

    fn encode_video_frames(
        &self,
        frames: &[Vec<u8>],
        backend: &dyn ComputeBackend,
    ) -> Result<EncodedVision> {
        match self {
            VisionModel::QwenVl(q) => q.encode_video_frames(frames, backend),
            VisionModel::Siglip(s) => s.encode_batch_images(frames, backend),
        }
    }
}
