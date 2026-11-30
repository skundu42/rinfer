pub mod config;
pub mod eagle;
pub mod encoder;
pub mod linear;
pub mod linear_attn;
pub mod lora;
pub mod mamba2;
pub mod mla;
pub mod moe;
pub mod registry;
pub mod traits;
pub mod transformer;

pub use config::{HiddenAct, LayerKind, ModelConfig, RouterKind};
pub use eagle::{eagle3_tap_layers, DraftTree, EagleDraftModel};
pub use encoder::{
    cosine_similarity, l2_norm_vec, pool_and_normalize, BertEncoderConfig, BertEncoderModel,
    PoolingType,
};
pub use linear::{load_linear, try_fuse_linears, Linear, ParallelMode, WeightKind};
pub use lora::{apply_lora_sgmv, LoadedLoraAdapter, LoraPair, LoraRegistry};
pub use registry::{classify_model, supported_families, ArchitectureFamily, ModelFamilyInfo};
pub use traits::{
    AudioEncoder, DiffusionPipeline, EncodedAudio, EncodedVision, ForwardBatch, GeneratedImage,
    ImageGenRequest, TextModel, VisionEncoder,
};
pub use transformer::{DecoderTransformer, GpuSampleRequest};
