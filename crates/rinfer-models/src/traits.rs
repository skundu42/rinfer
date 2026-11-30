use crate::config::ModelConfig;
use rinfer_core::{ComputeBackend, Result, Tensor};
use rinfer_kv::KvBlockPool;

/// Ragged batch of prefill chunks + decode tokens executed in a single forward pass.
#[derive(Debug, Clone, Default)]
pub struct ForwardBatch {
    /// Total tokens in this step (`num_prefill_tokens + num_decode_seqs`).
    pub total_tokens: usize,
    pub input_ids: Vec<u32>,
    /// Optional device-resident token IDs `[total_tokens]` U32 (used for 1-step async decode overlap).
    pub device_input_ids: Option<Tensor>,
    /// Optional pre-merged embeddings `[total_tokens, hidden_size]` (for VLM multimodal tokens).
    /// Stored on host as F32 bytes so any device/worker can upload cleanly.
    pub input_embeds_f32: Option<Vec<f32>>,
    pub positions: Vec<i32>,
    /// Optional 3D M-RoPE positions `[3 * total_tokens]` (T, H, W flattened).
    pub positions_3d: Option<Vec<i32>>,
    pub slot_mapping: Vec<i32>,

    pub num_prefill_tokens: usize,
    pub prefill_seq_ids: Vec<u64>,
    pub prefill_query_start_loc: Vec<i32>,
    pub prefill_seq_lens: Vec<i32>,
    pub prefill_block_tables: Vec<i32>,
    pub prefill_max_blocks: usize,

    pub num_decode_seqs: usize,
    pub decode_seq_ids: Vec<u64>,
    pub decode_context_lens: Vec<i32>,
    pub decode_block_tables: Vec<i32>,
    pub decode_max_blocks: usize,

    /// Indices within `[0..total_tokens)` whose final hidden states are projected by `lm_head`.
    pub last_token_indices: Vec<usize>,
    /// Copy-on-Write block copies `(src_blk, dst_blk)` to run before attention.
    pub cow_copies: Vec<(u32, u32)>,
    /// Optional per-token LoRA adapter ID (`None` = base model). Length = `total_tokens`.
    pub lora_ids: Option<Vec<Option<u32>>>,
    /// Optional packed binary tree attention mask `[num_prefill_tokens, tree_mask_words]` U32
    /// where bit `j` of row `i` is 1 iff tree node `j` is an ancestor of (or equals) node `i`.
    pub tree_attn_mask: Option<Vec<u32>>,
    /// Number of U32 words per row in `tree_attn_mask` (`ceil(num_prefill_tokens / 32)`).
    pub tree_mask_words: usize,
    /// Shared decode prefix length (multiple of `block_size`) across all active decode seqs for Cascade Attention.
    pub decode_shared_prefix_len: usize,
}

/// Core text LLM interface.
pub trait TextModel: Send + Sync {
    fn config(&self) -> &ModelConfig;
    fn num_local_layers(&self) -> usize;
    fn num_local_kv_heads(&self) -> usize;

    /// Executes a full forward pass over `batch` and returns logits `[num_outputs, vocab_size]`
    /// (on the final pipeline stage, or an intermediate hidden-state tensor on earlier stages).
    fn forward(&self, batch: &ForwardBatch, kv_pool: &mut KvBlockPool) -> Result<Tensor>;

    /// Gathers raw text token embeddings `[token_ids.len() * hidden_size]` as F32 for VLM merging.
    fn embed_tokens_f32(&self, _token_ids: &[u32]) -> Result<Vec<f32>> {
        Err(rinfer_core::RinferError::Unsupported(
            "embed_tokens_f32 not implemented".into(),
        ))
    }

    /// Releases transient step scratchpad buffers (used during engine sleep level 2).
    fn release_scratchpad(&self) {}

    fn load_lora_adapter(&self, _name: String, _path: &std::path::Path) -> Result<u32> {
        Err(rinfer_core::RinferError::Unsupported(
            "load_lora_adapter not implemented".into(),
        ))
    }

    fn unload_lora_adapter(&self, _name: &str) -> Result<bool> {
        Ok(false)
    }

    fn list_lora_adapters(&self) -> Vec<String> {
        Vec::new()
    }

    fn resolve_lora_id(&self, _name: &str) -> Option<u32> {
        None
    }

    /// Executes layers + final norm over `batch` and returns `[total_tokens * hidden_size]` as F32.
    fn forward_hidden_states(&self, _batch: &ForwardBatch, _kv_pool: &mut KvBlockPool) -> Result<Vec<f32>> {
        Err(rinfer_core::RinferError::Unsupported(
            "forward_hidden_states not implemented".into(),
        ))
    }

    /// Optional sequence-classification / reward score head logits over the final token.
    fn forward_score(&self, _batch: &ForwardBatch, _kv_pool: &mut KvBlockPool) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    /// Returns `[num_out * vocab_size]` logits F32 and 3-layer tapped hidden states `[num_out * 3 * hidden_size]` F32 (EAGLE-3).
    fn forward_logits_and_tap_hidden(
        &self,
        batch: &ForwardBatch,
        kv_pool: &mut KvBlockPool,
        _tap_layers: [usize; 3],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let logits_t = self.forward(batch, kv_pool)?;
        let rows = logits_t.shape.dim(0).unwrap_or(0);
        let h = self.config().hidden_size;
        let _ = logits_t;
        Ok((Vec::new(), vec![0.0f32; rows * 3 * h]))
    }
}

/// Output of encoding images for a Vision-Language Model.
#[derive(Debug, Clone)]
pub struct EncodedVision {
    /// Flattened visual token embeddings `[num_visual_tokens, hidden_size]` (F32).
    pub embeddings_f32: Vec<f32>,
    /// Visual token grid shape `(t, h, w)` per image for M-RoPE.
    pub grid_thw: Vec<[usize; 3]>,
    /// Content hash per image for APC prefix caching.
    pub mm_hashes: Vec<u128>,
}

/// Vision encoder interface (Phase 3A).
pub trait VisionEncoder: Send + Sync {
    fn encode_images(&self, images_bytes: &[Vec<u8>], backend: &dyn ComputeBackend) -> Result<EncodedVision>;

    fn encode_video_frames(
        &self,
        frames: &[Vec<u8>],
        backend: &dyn ComputeBackend,
    ) -> Result<EncodedVision> {
        if frames.is_empty() {
            return Ok(EncodedVision {
                embeddings_f32: Vec::new(),
                grid_thw: Vec::new(),
                mm_hashes: Vec::new(),
            });
        }
        self.encode_images(&[frames[0].clone()], backend)
    }
}

/// Output of encoding audio clips for an Audio-Language or ASR model.
#[derive(Debug, Clone)]
pub struct EncodedAudio {
    /// Flattened audio embeddings `[num_audio_frames, hidden_size]` (F32).
    pub embeddings_f32: Vec<f32>,
    pub num_frames: usize,
    /// Content hash per audio clip for APC prefix caching.
    pub mm_hashes: Vec<u128>,
}

/// Audio encoder interface (Whisper / Qwen2-Audio / multimodal encoders).
pub trait AudioEncoder: Send + Sync {
    fn encode_audio(&self, audios_bytes: &[Vec<u8>], backend: &dyn ComputeBackend) -> Result<EncodedAudio>;
}

/// Diffusion image generation request & result (Phase 3B).
#[derive(Debug, Clone)]
pub struct ImageGenRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub guidance_scale: f32,
    pub seed: Option<u64>,
    pub n: usize,
}

#[derive(Debug, Clone)]
pub struct GeneratedImage {
    pub png_bytes: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

pub trait DiffusionPipeline: Send + Sync {
    fn generate(&self, req: &ImageGenRequest) -> Result<Vec<GeneratedImage>>;
}
