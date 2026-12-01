use crate::disagg::{DisaggKvTransfer, EngineRole};
use crate::distributed::{
    EncoderExecutor, Inkling2LoopExecutor, ModelExecutor, MultiDeviceExecutor, ParallelConfig,
    SingleDeviceExecutor,
};
use crate::guided::GuidedConstraint;
use crate::sampler::{
    sample_next_token_with_logprobs, SamplerState, SamplingParams, StopStringMatcher, TokenLogprob,
};
use crate::scheduler::{ActiveSequence, ContinuousScheduler, MultimodalData, StreamDelta};
use crate::speculative::{
    propose_ngram_tokens, verify_draft_greedy, verify_draft_stochastic, verify_draft_tree_greedy,
    verify_draft_tree_stochastic, SpeculativeConfig, SuffixTreeDrafter,
};
use crate::tokenizer::{ChatMessage, RinferTokenizer, StreamingDecoder};
use parking_lot::RwLock;
use rand::Rng;
use rinfer_core::{
    ComputeBackend, DType, DeviceId, KvCacheMode, Result, RinferError, RopeScaling, StepHandle,
    Tensor,
};
use rinfer_formats::{
    resolve_model_path_with_download, ResolvedModel, WeightSource,
};
use rinfer_kv::{DiskKvOffloader, DiskOffloadStats, KvStats};
use rinfer_models::{
    cosine_similarity, eagle3_tap_layers, pool_and_normalize, AudioEncoder, BertEncoderConfig,
    DiffusionPipeline, EagleDraftModel, ForwardBatch, GpuSampleRequest, ModelConfig, PoolingType,
    VisionEncoder,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngineTask {
    #[default]
    Auto,
    Generate,
    Embed,
    Classify,
    Score,
}

impl EngineTask {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "generate" | "gen" => Ok(Self::Generate),
            "embed" | "embedding" | "embeddings" => Ok(Self::Embed),
            "classify" | "classification" => Ok(Self::Classify),
            "score" | "rerank" => Ok(Self::Score),
            other => Err(RinferError::InvalidArgument(format!(
                "unknown --task '{other}' (expected auto|generate|embed|classify|score)"
            ))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model: String,
    pub device: DeviceId,
    pub kv_dtype: DType,
    pub kv_cache_mode: KvCacheMode,
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub gpu_memory_utilization: f32,
    pub max_kv_blocks: Option<usize>,
    pub enable_prefix_cache: bool,
    pub parallel: ParallelConfig,
    pub speculative: SpeculativeConfig,
    pub auto_download: bool,
    pub task: EngineTask,
    pub kv_offload_dir: Option<std::path::PathBuf>,
    pub kv_offload_max_gb: f64,
    pub role: EngineRole,
    pub disagg_addr: Option<String>,
    pub prefill_peer: Option<String>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model: String::new(),
            device: default_auto_device(),
            kv_dtype: DType::BF16,
            kv_cache_mode: KvCacheMode::Standard,
            max_num_seqs: 64,
            max_num_batched_tokens: 2048,
            gpu_memory_utilization: 0.85,
            max_kv_blocks: None,
            enable_prefix_cache: true,
            parallel: ParallelConfig::default(),
            speculative: SpeculativeConfig::None,
            auto_download: false,
            task: EngineTask::Auto,
            kv_offload_dir: None,
            kv_offload_max_gb: 8.0,
            role: EngineRole::Standalone,
            disagg_addr: None,
            prefill_peer: None,
        }
    }
}

pub fn default_auto_device() -> DeviceId {
    #[cfg(target_os = "macos")]
    {
        DeviceId::Metal(0)
    }
    #[cfg(not(target_os = "macos"))]
    {
        #[cfg(any(feature = "cuda", feature = "cuda13"))]
        {
            DeviceId::Cuda(0)
        }
        #[cfg(not(any(feature = "cuda", feature = "cuda13")))]
        {
            DeviceId::Cpu
        }
    }
}

#[derive(Debug, Clone)]
pub enum PromptInput {
    RawText(String),
    Chat {
        messages: Vec<ChatMessage>,
        enable_thinking: Option<bool>,
    },
    ChatWithTools {
        messages: Vec<ChatMessage>,
        enable_thinking: Option<bool>,
        tools: Option<Vec<serde_json::Value>>,
    },
    Tokens(Vec<u32>),
}

impl Default for PromptInput {
    fn default() -> Self {
        Self::RawText(String::new())
    }
}

#[derive(Debug, Clone, Default)]
pub struct GenerateRequest {
    pub prompt: PromptInput,
    pub images: Vec<Vec<u8>>,
    pub audios: Vec<Vec<u8>>,
    pub videos: Vec<Vec<Vec<u8>>>,
    pub sampling: SamplingParams,
}

#[derive(Default)]
pub struct EngineMetrics {
    pub requests_total: AtomicU64,
    pub requests_active: AtomicU64,
    pub requests_waiting: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub generated_tokens_total: AtomicU64,
    pub ttft_ms_sum_x1000: AtomicU64,
    pub ttft_count: AtomicU64,
    pub kv_stats: RwLock<KvStats>,
}

impl EngineMetrics {
    pub fn render_prometheus(&self) -> String {
        let kv = *self.kv_stats.read();
        let avg_ttft_ms = {
            let c = self.ttft_count.load(Ordering::Relaxed);
            if c == 0 {
                0.0
            } else {
                (self.ttft_ms_sum_x1000.load(Ordering::Relaxed) as f64 / 1000.0) / c as f64
            }
        };
        format!(
            "# TYPE rinfer_requests_total counter\n\
             rinfer_requests_total {}\n\
             # TYPE rinfer_requests_active gauge\n\
             rinfer_requests_active {}\n\
             # TYPE rinfer_requests_waiting gauge\n\
             rinfer_requests_waiting {}\n\
             # TYPE rinfer_prompt_tokens_total counter\n\
             rinfer_prompt_tokens_total {}\n\
             # TYPE rinfer_generated_tokens_total counter\n\
             rinfer_generated_tokens_total {}\n\
             # TYPE rinfer_avg_ttft_ms gauge\n\
             rinfer_avg_ttft_ms {:.3}\n\
             # TYPE rinfer_kv_blocks_total gauge\n\
             rinfer_kv_blocks_total {}\n\
             # TYPE rinfer_kv_blocks_active gauge\n\
             rinfer_kv_blocks_active {}\n\
             # TYPE rinfer_prefix_cache_queries_total counter\n\
             rinfer_prefix_cache_queries_total {}\n\
             # TYPE rinfer_prefix_cache_hits_total counter\n\
             rinfer_prefix_cache_hits_total {}\n",
            self.requests_total.load(Ordering::Relaxed),
            self.requests_active.load(Ordering::Relaxed),
            self.requests_waiting.load(Ordering::Relaxed),
            self.prompt_tokens_total.load(Ordering::Relaxed),
            self.generated_tokens_total.load(Ordering::Relaxed),
            avg_ttft_ms,
            kv.total_blocks,
            kv.active_blocks,
            kv.prefix_queries,
            kv.prefix_hits,
        )
    }
}

enum EngineCmd {
    Submit(ActiveSequence),
    EmbedTokens(Vec<u32>, crossbeam_channel::Sender<Result<Vec<f32>>>),
    EmbedPool {
        token_ids: Vec<u32>,
        pooling: Option<PoolingType>,
        normalize: bool,
        dimensions: Option<usize>,
        reply: crossbeam_channel::Sender<Result<Vec<f32>>>,
    },
    Classify {
        token_ids: Vec<u32>,
        token_type_ids: Option<Vec<u32>>,
        reply: crossbeam_channel::Sender<Result<Vec<f32>>>,
    },
    CancelSeq(u64),
    Sleep {
        level: u8,
        reply: crossbeam_channel::Sender<Result<()>>,
    },
    WakeUp {
        reply: crossbeam_channel::Sender<Result<()>>,
    },
    ReloadWeights {
        model: Option<String>,
        reply: crossbeam_channel::Sender<Result<()>>,
    },
    LoadLora {
        name: String,
        path: std::path::PathBuf,
        reply: crossbeam_channel::Sender<Result<u32>>,
    },
    UnloadLora {
        name: String,
        reply: crossbeam_channel::Sender<Result<bool>>,
    },
    PrefillExport {
        prompt_tokens: Vec<u32>,
        reply: crossbeam_channel::Sender<Result<DisaggKvTransfer>>,
    },
    ImportDecode {
        seq_id: u64,
        transfer: DisaggKvTransfer,
        sampling: SamplingParams,
        tx: mpsc::UnboundedSender<StreamDelta>,
        reply: crossbeam_channel::Sender<Result<()>>,
    },
    GetDiskStats(crossbeam_channel::Sender<DiskOffloadStats>),
    Shutdown,
}

enum OutputMsg {
    Register {
        seq_id: u64,
        stop_words: Vec<String>,
        tx: mpsc::UnboundedSender<StreamDelta>,
    },
    Token {
        seq_id: u64,
        token_id: u32,
        prompt_tokens: usize,
        completion_tokens: usize,
        ttft_ms: Option<f64>,
        logprob: Option<TokenLogprob>,
        finish_reason: Option<String>,
        is_eos: bool,
    },
    Error {
        seq_id: u64,
        prompt_tokens: usize,
        completion_tokens: usize,
        reason: String,
    },
    Remove(u64),
    Shutdown,
}

#[derive(Clone)]
pub struct EngineHandle {
    pub model_name: String,
    pub model_config: Option<ModelConfig>,
    pub backend: Option<Arc<dyn ComputeBackend>>,
    pub tokenizer: Option<Arc<RinferTokenizer>>,
    pub vision: Option<Arc<dyn VisionEncoder>>,
    pub audio: Option<Arc<dyn AudioEncoder>>,
    pub diffusion: Option<Arc<dyn DiffusionPipeline>>,
    pub diffusion_model_name: Option<String>,
    pub metrics: Arc<EngineMetrics>,
    pub is_encoder_only: bool,
    pub has_classifier: bool,
    pub default_pooling: PoolingType,
    pub task: EngineTask,
    sleeping: Arc<AtomicBool>,
    lora_names: Arc<RwLock<Vec<String>>>,
    cmd_tx: Option<mpsc::UnboundedSender<EngineCmd>>,
    next_seq_id: Arc<AtomicU64>,
}

impl EngineHandle {
    pub fn submit(
        &self,
        req: GenerateRequest,
    ) -> Result<mpsc::UnboundedReceiver<StreamDelta>> {
        if self.is_encoder_only {
            return Err(RinferError::Unsupported(
                "text generation is not supported on encoder-only models".into(),
            ));
        }
        if self.sleeping.load(Ordering::Relaxed) {
            return Err(RinferError::InvalidArgument(
                "engine is sleeping; call /wake_up first".into(),
            ));
        }
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| RinferError::Unsupported("text model not loaded".into()))?;
        let tx_cmd = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| RinferError::Unsupported("text engine not running".into()))?;

        let mut prompt_tokens = match &req.prompt {
            PromptInput::RawText(s) => tok.encode(s, true)?,
            PromptInput::Chat {
                messages,
                enable_thinking,
            } => {
                let rendered = tok.render_chat_template(messages, true, *enable_thinking);
                tok.encode(&rendered, false)?
            }
            PromptInput::ChatWithTools {
                messages,
                enable_thinking,
                tools,
            } => {
                let rendered = tok.render_chat_template_with_tools(
                    messages,
                    true,
                    *enable_thinking,
                    tools.as_deref(),
                );
                tok.encode(&rendered, false)?
            }
            PromptInput::Tokens(ids) => ids.clone(),
        };
        if prompt_tokens.is_empty() {
            prompt_tokens.push(
                self.model_config
                    .as_ref()
                    .and_then(|c| c.bos_token_id)
                    .unwrap_or(0),
            );
        }

        // Optional VLM image/video & audio encoding -> replace placeholder spans, merge embeds, & compute M-RoPE
        let mut combined_vis_emb: Vec<f32> = Vec::new();
        let mut combined_vis_grids: Vec<[usize; 3]> = Vec::new();
        let mut combined_vis_hashes: Vec<u128> = Vec::new();
        if !req.images.is_empty() || !req.videos.is_empty() {
            let vision = self.vision.as_ref().ok_or_else(|| {
                RinferError::Unsupported(
                    "images/videos supplied in request, but no VisionEncoder is loaded for this model"
                        .into(),
                )
            })?;
            let vis_backend = self.backend.clone().unwrap_or_else(|| {
                Arc::new(rinfer_cpu::CpuBackend::new()) as Arc<dyn ComputeBackend>
            });
            if !req.images.is_empty() {
                let enc = vision.encode_images(&req.images, vis_backend.as_ref())?;
                combined_vis_emb.extend_from_slice(&enc.embeddings_f32);
                combined_vis_grids.extend_from_slice(&enc.grid_thw);
                combined_vis_hashes.extend_from_slice(&enc.mm_hashes);
            }
            for frames in &req.videos {
                let enc = vision.encode_video_frames(frames, vis_backend.as_ref())?;
                combined_vis_emb.extend_from_slice(&enc.embeddings_f32);
                combined_vis_grids.extend_from_slice(&enc.grid_thw);
                combined_vis_hashes.extend_from_slice(&enc.mm_hashes);
            }
        }

        let audio_enc_opt = if !req.audios.is_empty() {
            let audio_enc = self.audio.as_ref().ok_or_else(|| {
                RinferError::Unsupported(
                    "audio supplied in request, but no AudioEncoder is loaded for this model"
                        .into(),
                )
            })?;
            let aud_backend = self.backend.clone().unwrap_or_else(|| {
                Arc::new(rinfer_cpu::CpuBackend::new()) as Arc<dyn ComputeBackend>
            });
            Some(audio_enc.encode_audio(&req.audios, aud_backend.as_ref())?)
        } else {
            None
        };

        let multimodal = if !combined_vis_grids.is_empty() || audio_enc_opt.is_some() {
            let cfg = self.model_config.as_ref().unwrap();
            let h = cfg.hidden_size;
            let n_vis = combined_vis_emb.len() / h.max(1);
            let image_tok = cfg.image_token_id.unwrap_or(151655);
            let mut spans: Vec<(usize, usize, u128)> = Vec::new();
            let mut positions_3d: Option<Vec<i32>> = None;

            if !combined_vis_grids.is_empty() {
                let total_raw_patches: usize =
                    combined_vis_grids.iter().map(|g| g[0] * g[1] * g[2]).sum();
                let spatial_merge = if n_vis > 0 && total_raw_patches >= n_vis {
                    let ratio = total_raw_patches / n_vis;
                    (ratio as f64).sqrt().round().max(1.0) as usize
                } else {
                    2
                };
                let mut per_img_toks: Vec<usize> = combined_vis_grids
                    .iter()
                    .map(|&[gt, gh, gw]| {
                        gt * (gh / spatial_merge).max(1) * (gw / spatial_merge).max(1)
                    })
                    .collect();
                if per_img_toks.iter().sum::<usize>() != n_vis || per_img_toks.is_empty() {
                    per_img_toks = vec![n_vis];
                }

                let mut expanded = Vec::with_capacity(prompt_tokens.len() + n_vis);
                let mut img_cursor = 0usize;
                for &tok in &prompt_tokens {
                    if tok == image_tok && img_cursor < per_img_toks.len() {
                        let span_start = expanded.len();
                        let cnt = per_img_toks[img_cursor];
                        let hash = *combined_vis_hashes.get(img_cursor).unwrap_or(&0);
                        expanded.extend(std::iter::repeat_n(image_tok, cnt));
                        spans.push((span_start, cnt, hash));
                        img_cursor += 1;
                    } else {
                        expanded.push(tok);
                    }
                }
                if img_cursor < per_img_toks.len() {
                    let mut prefix = Vec::new();
                    let mut prefix_spans = Vec::new();
                    while img_cursor < per_img_toks.len() {
                        let span_start = prefix.len();
                        let cnt = per_img_toks[img_cursor];
                        let hash = *combined_vis_hashes.get(img_cursor).unwrap_or(&0);
                        prefix.extend(std::iter::repeat_n(image_tok, cnt));
                        prefix_spans.push((span_start, cnt, hash));
                        img_cursor += 1;
                    }
                    let shift = prefix.len();
                    prefix.extend_from_slice(&expanded);
                    for (st, _, _) in &mut spans {
                        *st += shift;
                    }
                    prefix_spans.extend(spans);
                    spans = prefix_spans;
                    expanded = prefix;
                }
                prompt_tokens = expanded;

                let use_mrope = matches!(cfg.rope_scaling, RopeScaling::MRope { .. })
                    || cfg.model_type.contains("vl")
                    || cfg.model_type.contains("qwen3_5")
                    || cfg.model_type.contains("qwen4_exp");
                if use_mrope {
                    positions_3d = Some(rinfer_vision::build_mrope_positions(
                        &prompt_tokens,
                        image_tok,
                        &combined_vis_grids,
                        spatial_merge,
                    ));
                }
            }

            // Text token embeddings baseline
            let (emb_tx, emb_rx) = crossbeam_channel::bounded(1);
            tx_cmd
                .send(EngineCmd::EmbedTokens(prompt_tokens.clone(), emb_tx))
                .map_err(|_| RinferError::BackendError("engine worker loop stopped".into()))?;
            let mut merged = match emb_rx
                .recv()
                .map_err(|_| RinferError::BackendError("embed_tokens channel closed".into()))?
            {
                Ok(v) => v,
                Err(_) => vec![0.0f32; prompt_tokens.len() * h],
            };

            let mut vis_off = 0usize;
            for &(span_start, cnt, _) in &spans {
                let end = vis_off + cnt * h;
                if end <= combined_vis_emb.len() && (span_start + cnt) * h <= merged.len() {
                    merged[span_start * h..(span_start + cnt) * h]
                        .copy_from_slice(&combined_vis_emb[vis_off..end]);
                }
                vis_off = end;
            }

            let block_sz = rinfer_kv::DEFAULT_BLOCK_SIZE;
            let mut mm_hashes = vec![None; prompt_tokens.len().div_ceil(block_sz)];
            for &(span_start, cnt, hash) in &spans {
                if cnt == 0 {
                    continue;
                }
                let b0 = span_start / block_sz;
                let b1 = (span_start + cnt - 1) / block_sz;
                for blk in b0..=b1.min(mm_hashes.len().saturating_sub(1)) {
                    mm_hashes[blk] = Some(match mm_hashes[blk] {
                        Some(prev) => prev ^ hash.rotate_left(17),
                        None => hash,
                    });
                }
            }

            if let Some(aenc) = audio_enc_opt {
                // Mix audio clip hashes into prompt prefix blocks for APC separation,
                // and overwrite leading prefix slots when audio_dim matches hidden_size.
                if let Some(&first_hash) = aenc.mm_hashes.first() {
                    if let Some(first_slot) = mm_hashes.first_mut() {
                        *first_slot = Some(match *first_slot {
                            Some(prev) => prev ^ first_hash.rotate_left(13),
                            None => first_hash,
                        });
                    }
                }
                if aenc.num_frames > 0 && aenc.embeddings_f32.len() == aenc.num_frames * h {
                    let copy_elems = merged.len().min(aenc.embeddings_f32.len());
                    merged[..copy_elems].copy_from_slice(&aenc.embeddings_f32[..copy_elems]);
                }
            }

            Some(Arc::new(MultimodalData {
                prompt_embeds_f32: merged,
                positions_3d,
                block_mm_hashes: mm_hashes,
            }))
        } else {
            None
        };

        let guided = if let Some(ref schema) = req.sampling.guided_json {
            let c = GuidedConstraint::from_json_schema(Some(schema))?;
            Some(crate::guided::GuidedState::new(&c))
        } else if let Some(ref re) = req.sampling.guided_regex {
            let c = GuidedConstraint::from_regex(re)?;
            Some(crate::guided::GuidedState::new(&c))
        } else if let Some(ref choices) = req.sampling.guided_choice {
            let c = GuidedConstraint::from_choices(choices.clone())?;
            Some(crate::guided::GuidedState::new(&c))
        } else if let Some(ref gram) = req.sampling.guided_grammar {
            let c = GuidedConstraint::from_grammar(gram)?;
            Some(crate::guided::GuidedState::new(&c))
        } else {
            None
        };

        let (delta_tx, delta_rx) = mpsc::unbounded_channel();
        let seq_id = self.next_seq_id.fetch_add(1, Ordering::Relaxed);
        let sampler = SamplerState::new(req.sampling.seed, &prompt_tokens);
        let stop_matcher = StopStringMatcher::new(req.sampling.stop.clone());
        let seq = ActiveSequence {
            seq_id,
            prompt_tokens,
            generated_tokens: Vec::new(),
            num_computed_tokens: 0,
            multimodal,
            params: req.sampling,
            sampler,
            stop_matcher,
            guided,
            pending_forced_tokens: Vec::new(),
            lora_id: None,
            tx: delta_tx,
            admitted_at: std::time::Instant::now(),
            first_token_at: None,
        };
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        tx_cmd
            .send(EngineCmd::Submit(seq))
            .map_err(|_| RinferError::BackendError("engine worker loop stopped".into()))?;
        Ok(delta_rx)
    }

    pub fn is_sleeping(&self) -> bool {
        self.sleeping.load(Ordering::Relaxed)
    }

    pub fn sleep(&self, level: u8) -> Result<()> {
        let tx_cmd = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| RinferError::Unsupported("text engine not running".into()))?;
        let (tx, rx) = crossbeam_channel::bounded(1);
        tx_cmd
            .send(EngineCmd::Sleep { level, reply: tx })
            .map_err(|_| RinferError::BackendError("engine worker loop stopped".into()))?;
        rx.recv()
            .map_err(|_| RinferError::BackendError("sleep reply channel closed".into()))?
    }

    pub fn wake_up(&self) -> Result<()> {
        let tx_cmd = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| RinferError::Unsupported("text engine not running".into()))?;
        let (tx, rx) = crossbeam_channel::bounded(1);
        tx_cmd
            .send(EngineCmd::WakeUp { reply: tx })
            .map_err(|_| RinferError::BackendError("engine worker loop stopped".into()))?;
        rx.recv()
            .map_err(|_| RinferError::BackendError("wake_up reply channel closed".into()))?
    }

    pub fn reload_weights(&self, model: Option<String>) -> Result<()> {
        let tx_cmd = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| RinferError::Unsupported("text engine not running".into()))?;
        let (tx, rx) = crossbeam_channel::bounded(1);
        tx_cmd
            .send(EngineCmd::ReloadWeights { model, reply: tx })
            .map_err(|_| RinferError::BackendError("engine worker loop stopped".into()))?;
        rx.recv()
            .map_err(|_| RinferError::BackendError("reload reply channel closed".into()))?
    }

    pub fn load_lora_adapter(&self, name: String, path: &std::path::Path) -> Result<u32> {
        let tx_cmd = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| RinferError::Unsupported("text engine not running".into()))?;
        let (tx, rx) = crossbeam_channel::bounded(1);
        tx_cmd
            .send(EngineCmd::LoadLora {
                name,
                path: path.to_path_buf(),
                reply: tx,
            })
            .map_err(|_| RinferError::BackendError("engine worker loop stopped".into()))?;
        rx.recv()
            .map_err(|_| RinferError::BackendError("load_lora reply channel closed".into()))?
    }

    pub fn unload_lora_adapter(&self, name: &str) -> Result<bool> {
        let tx_cmd = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| RinferError::Unsupported("text engine not running".into()))?;
        let (tx, rx) = crossbeam_channel::bounded(1);
        tx_cmd
            .send(EngineCmd::UnloadLora {
                name: name.to_string(),
                reply: tx,
            })
            .map_err(|_| RinferError::BackendError("engine worker loop stopped".into()))?;
        rx.recv()
            .map_err(|_| RinferError::BackendError("unload_lora reply channel closed".into()))?
    }

    pub fn list_lora_adapters(&self) -> Vec<String> {
        self.lora_names.read().clone()
    }

    pub fn prefill_and_export_kv(&self, prompt_tokens: &[u32]) -> Result<DisaggKvTransfer> {
        let tx_cmd = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| RinferError::Unsupported("text engine not running".into()))?;
        let (tx, rx) = crossbeam_channel::bounded(1);
        tx_cmd
            .send(EngineCmd::PrefillExport {
                prompt_tokens: prompt_tokens.to_vec(),
                reply: tx,
            })
            .map_err(|_| RinferError::BackendError("engine worker loop stopped".into()))?;
        rx.recv()
            .map_err(|_| RinferError::BackendError("prefill_export channel closed".into()))?
    }

    pub fn decode_from_imported_kv(
        &self,
        transfer: DisaggKvTransfer,
        sampling: SamplingParams,
    ) -> Result<mpsc::UnboundedReceiver<StreamDelta>> {
        let tx_cmd = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| RinferError::Unsupported("text engine not running".into()))?;
        let seq_id = self.next_seq_id.fetch_add(1, Ordering::Relaxed);
        let (delta_tx, delta_rx) = mpsc::unbounded_channel();
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        tx_cmd
            .send(EngineCmd::ImportDecode {
                seq_id,
                transfer,
                sampling,
                tx: delta_tx,
                reply: reply_tx,
            })
            .map_err(|_| RinferError::BackendError("engine worker loop stopped".into()))?;
        reply_rx
            .recv()
            .map_err(|_| RinferError::BackendError("import_decode channel closed".into()))??;
        Ok(delta_rx)
    }

    pub fn disk_offload_stats(&self) -> DiskOffloadStats {
        let Some(tx_cmd) = self.cmd_tx.as_ref() else {
            return DiskOffloadStats::default();
        };
        let (tx, rx) = crossbeam_channel::bounded(1);
        if tx_cmd.send(EngineCmd::GetDiskStats(tx)).is_err() {
            return DiskOffloadStats::default();
        }
        rx.recv().unwrap_or_default()
    }

    pub fn embed_tokens_raw(
        &self,
        token_ids: &[u32],
        pooling: Option<PoolingType>,
        normalize: bool,
        dimensions: Option<usize>,
    ) -> Result<Vec<f32>> {
        let tx_cmd = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| RinferError::Unsupported("text/encoder engine not running".into()))?;
        let (tx, rx) = crossbeam_channel::bounded(1);
        tx_cmd
            .send(EngineCmd::EmbedPool {
                token_ids: token_ids.to_vec(),
                pooling,
                normalize,
                dimensions,
                reply: tx,
            })
            .map_err(|_| RinferError::BackendError("engine worker loop stopped".into()))?;
        rx.recv()
            .map_err(|_| RinferError::BackendError("embed reply channel closed".into()))?
    }

    pub fn embed_text(
        &self,
        text: &str,
        pooling: Option<PoolingType>,
        normalize: bool,
        dimensions: Option<usize>,
    ) -> Result<(Vec<f32>, usize)> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| RinferError::Unsupported("tokenizer unavailable".into()))?;
        let mut ids = tok.encode(text, true)?;
        if ids.is_empty() {
            ids.push(0);
        }
        let n = ids.len();
        let vec = self.embed_tokens_raw(&ids, pooling, normalize, dimensions)?;
        Ok((vec, n))
    }

    pub fn classify_pair_tokens(
        &self,
        token_ids: &[u32],
        token_type_ids: Option<&[u32]>,
    ) -> Result<Vec<f32>> {
        let tx_cmd = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| RinferError::Unsupported("text/encoder engine not running".into()))?;
        let (tx, rx) = crossbeam_channel::bounded(1);
        tx_cmd
            .send(EngineCmd::Classify {
                token_ids: token_ids.to_vec(),
                token_type_ids: token_type_ids.map(|s| s.to_vec()),
                reply: tx,
            })
            .map_err(|_| RinferError::BackendError("engine worker loop stopped".into()))?;
        rx.recv()
            .map_err(|_| RinferError::BackendError("classify reply channel closed".into()))?
    }

    pub fn classify_pair(&self, text_a: &str, text_b: Option<&str>) -> Result<(Vec<f32>, usize)> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| RinferError::Unsupported("tokenizer unavailable".into()))?;
        let mut ids_a = tok.encode(text_a, true)?;
        if ids_a.is_empty() {
            ids_a.push(0);
        }
        if let Some(b) = text_b {
            let mut ids_b = tok.encode(b, false)?;
            let sep_opt = tok
                .token_to_id("[SEP]")
                .or_else(|| tok.token_to_id("</s>"));
            if let Some(sep) = sep_opt {
                if ids_a.last() != Some(&sep) {
                    ids_a.push(sep);
                }
            }
            let len_a = ids_a.len();
            ids_a.append(&mut ids_b);
            if let Some(sep) = sep_opt {
                if ids_a.last() != Some(&sep) {
                    ids_a.push(sep);
                }
            }
            let mut tt = vec![0u32; len_a];
            tt.resize(ids_a.len(), 1);
            let n = ids_a.len();
            let logits = self.classify_pair_tokens(&ids_a, Some(&tt))?;
            Ok((logits, n))
        } else {
            let n = ids_a.len();
            let tt = vec![0u32; n];
            let logits = self.classify_pair_tokens(&ids_a, Some(&tt))?;
            Ok((logits, n))
        }
    }

    pub fn score_pair(&self, text_a: &str, text_b: &str) -> Result<(f32, usize)> {
        if self.has_classifier {
            let (logits, n) = self.classify_pair(text_a, Some(text_b))?;
            let score = if logits.len() == 1 {
                logits[0]
            } else if logits.len() >= 2 {
                let m = logits[0].max(logits[1]);
                let e0 = (logits[0] - m).exp();
                let e1 = (logits[1] - m).exp();
                e1 / (e0 + e1)
            } else {
                0.0
            };
            Ok((score, n))
        } else {
            let (ea, na) = self.embed_text(text_a, None, true, None)?;
            let (eb, nb) = self.embed_text(text_b, None, true, None)?;
            Ok((cosine_similarity(&ea, &eb), na + nb))
        }
    }

    pub fn rerank_documents(
        &self,
        query: &str,
        documents: &[String],
        top_n: Option<usize>,
    ) -> Result<(Vec<(usize, f32)>, usize)> {
        let mut total_toks = 0usize;
        let mut scored = Vec::with_capacity(documents.len());
        if self.has_classifier {
            for (i, doc) in documents.iter().enumerate() {
                let (s, n) = self.score_pair(query, doc)?;
                total_toks += n;
                scored.push((i, s));
            }
        } else {
            let (q_emb, nq) = self.embed_text(query, None, true, None)?;
            total_toks += nq;
            for (i, doc) in documents.iter().enumerate() {
                let (d_emb, nd) = self.embed_text(doc, None, true, None)?;
                total_toks += nd;
                scored.push((i, cosine_similarity(&q_emb, &d_emb)));
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        if let Some(k) = top_n {
            scored.truncate(k);
        }
        Ok((scored, total_toks))
    }

    pub fn shutdown(&self) {
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.send(EngineCmd::Shutdown);
        }
    }
}

pub struct InferenceEngine {
    pub handle: EngineHandle,
    worker_thread: Option<std::thread::JoinHandle<()>>,
    output_thread: Option<std::thread::JoinHandle<()>>,
}

impl InferenceEngine {
    pub fn load(cfg: EngineConfig) -> Result<Self> {
        let resolved = resolve_model_path_with_download(&cfg.model, cfg.auto_download)?;
        let source = WeightSource::open(&resolved)?;
        let tokenizer = Arc::new(RinferTokenizer::load(&resolved)?);

        if let ResolvedModel::SafetensorsDir(dir) = &resolved {
            if BertEncoderConfig::is_encoder_config_dir(dir) {
                let exec = Box::new(EncoderExecutor::load(
                    dir,
                    &source,
                    cfg.device,
                    DType::F32,
                )?);
                return Self::start_with_executor_and_spec(
                    cfg.model.clone(),
                    exec,
                    tokenizer,
                    cfg,
                    None,
                    None,
                    None,
                );
            }
        }

        let model_cfg = match &resolved {
            ResolvedModel::SafetensorsDir(dir) => ModelConfig::from_hf_dir(dir, Some(&source))?,
            ResolvedModel::GgufFile(_) => match &source {
                WeightSource::Gguf { archive } => ModelConfig::from_gguf(archive)?,
                _ => unreachable!(),
            },
        };

        let world = cfg.parallel.tp_size * cfg.parallel.pp_size * cfg.parallel.ep_size.max(1);
        let executor: Box<dyn ModelExecutor> = if model_cfg.is_inkling2_loop() {
            Box::new(Inkling2LoopExecutor::new_with_mode(
                model_cfg.clone(),
                &source,
                cfg.device,
                cfg.kv_dtype,
                cfg.kv_cache_mode,
                cfg.gpu_memory_utilization,
                cfg.max_kv_blocks,
            )?)
        } else if world <= 1 {
            Box::new(SingleDeviceExecutor::new_with_mode(
                model_cfg.clone(),
                &source,
                cfg.device,
                cfg.kv_dtype,
                cfg.kv_cache_mode,
                cfg.gpu_memory_utilization,
                cfg.max_kv_blocks,
            )?)
        } else {
            let mut par = cfg.parallel.clone();
            if par.devices.is_empty() {
                par.devices = vec![cfg.device];
            }
            Box::new(MultiDeviceExecutor::load_from_source_with_mode(
                model_cfg.clone(),
                &source,
                &par,
                cfg.kv_dtype,
                cfg.kv_cache_mode,
                cfg.gpu_memory_utilization,
                cfg.max_kv_blocks,
            )?)
        };

        let vision: Option<Arc<dyn VisionEncoder>> = if model_cfg.is_inkling2_loop() {
            None
        } else {
            match &resolved {
            ResolvedModel::SafetensorsDir(dir) => {
                match rinfer_vision::VisionModel::try_load_from_dir(
                    dir,
                    &source,
                    executor.primary_backend().as_ref(),
                    model_cfg.compute_dtype,
                ) {
                    Ok(Some(vm)) => Some(Arc::new(vm)),
                    Ok(None) => None,
                    Err(e) => {
                        tracing::warn!("vision encoder auto-load skipped: {e}");
                        None
                    }
                }
            }
            ResolvedModel::GgufFile(_) => None,
            }
        };

        let audio: Option<Arc<dyn AudioEncoder>> = match &resolved {
            ResolvedModel::SafetensorsDir(dir) => {
                match rinfer_vision::WhisperAudioEncoder::try_load_from_dir(
                    dir,
                    &source,
                    executor.primary_backend().as_ref(),
                    model_cfg.compute_dtype,
                ) {
                    Ok(Some(am)) => Some(Arc::new(am)),
                    Ok(None) => None,
                    Err(e) => {
                        tracing::warn!("audio encoder auto-load skipped: {e}");
                        None
                    }
                }
            }
            ResolvedModel::GgufFile(_) => None,
        };

        let draft_executor: Option<Box<dyn ModelExecutor>> = match &cfg.speculative {
            SpeculativeConfig::DraftModel { model, .. } => {
                let d_res = resolve_model_path_with_download(model, cfg.auto_download)?;
                let d_src = WeightSource::open(&d_res)?;
                let d_cfg = match &d_res {
                    ResolvedModel::SafetensorsDir(dir) => ModelConfig::from_hf_dir(dir, Some(&d_src))?,
                    ResolvedModel::GgufFile(_) => match &d_src {
                        WeightSource::Gguf { archive } => ModelConfig::from_gguf(archive)?,
                        _ => unreachable!(),
                    },
                };
                Some(Box::new(SingleDeviceExecutor::new(
                    d_cfg,
                    &d_src,
                    cfg.device,
                    cfg.kv_dtype,
                    0.20,
                    cfg.max_kv_blocks,
                )?))
            }
            _ => None,
        };

        let eagle_draft: Option<EagleDraftModel> = match &cfg.speculative {
            SpeculativeConfig::Eagle { model_path, .. } => {
                let e_res = resolve_model_path_with_download(model_path, cfg.auto_download)?;
                let dir = match &e_res {
                    ResolvedModel::SafetensorsDir(d) => d.clone(),
                    ResolvedModel::GgufFile(_) => {
                        return Err(RinferError::InvalidArgument(
                            "EAGLE draft model requires a safetensors directory".into(),
                        ));
                    }
                };
                Some(EagleDraftModel::load_from_dir(
                    &dir,
                    executor.config(),
                    Arc::clone(executor.primary_backend()),
                )?)
            }
            _ => None,
        };

        let mut eng = Self::start_with_executor_and_eagle(
            cfg.model.clone(),
            executor,
            tokenizer,
            cfg,
            vision,
            None,
            draft_executor,
            eagle_draft,
        )?;
        eng.handle.audio = audio;
        Ok(eng)
    }

    pub fn start_with_executor(
        model_name: String,
        executor: Box<dyn ModelExecutor>,
        tokenizer: Arc<RinferTokenizer>,
        cfg: EngineConfig,
        vision: Option<Arc<dyn VisionEncoder>>,
        diffusion: Option<Arc<dyn DiffusionPipeline>>,
    ) -> Result<Self> {
        Self::start_with_executor_and_eagle(
            model_name,
            executor,
            tokenizer,
            cfg,
            vision,
            diffusion,
            None,
            None,
        )
    }

    pub fn start_with_executor_and_spec(
        model_name: String,
        executor: Box<dyn ModelExecutor>,
        tokenizer: Arc<RinferTokenizer>,
        cfg: EngineConfig,
        vision: Option<Arc<dyn VisionEncoder>>,
        diffusion: Option<Arc<dyn DiffusionPipeline>>,
        draft_executor: Option<Box<dyn ModelExecutor>>,
    ) -> Result<Self> {
        Self::start_with_executor_and_eagle(
            model_name,
            executor,
            tokenizer,
            cfg,
            vision,
            diffusion,
            draft_executor,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_with_executor_and_eagle(
        model_name: String,
        mut executor: Box<dyn ModelExecutor>,
        tokenizer: Arc<RinferTokenizer>,
        cfg: EngineConfig,
        vision: Option<Arc<dyn VisionEncoder>>,
        diffusion: Option<Arc<dyn DiffusionPipeline>>,
        mut draft_executor: Option<Box<dyn ModelExecutor>>,
        eagle_draft: Option<EagleDraftModel>,
    ) -> Result<Self> {
        let model_cfg = executor.config().clone();
        let num_kv_blocks = executor.kv_pool().num_blocks;
        let block_size = executor.kv_pool().block_size;
        let vocab_size = model_cfg.vocab_size;
        let eos_ids = model_cfg.eos_token_ids.clone();
        let is_encoder_only = executor.is_encoder_only();
        let has_classifier = executor.has_classifier();
        let default_pooling = executor.default_pooling();

        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<EngineCmd>();
        let (out_tx, out_rx) = std::sync::mpsc::channel::<OutputMsg>();
        let metrics = Arc::new(EngineMetrics::default());
        let metrics_bg = Arc::clone(&metrics);
        let tok_bg = Arc::clone(&tokenizer);
        let tok_out = Arc::clone(&tokenizer);
        let cmd_tx_out = cmd_tx.clone();
        let sleeping = Arc::new(AtomicBool::new(false));
        let sleeping_bg = Arc::clone(&sleeping);
        let lora_names = Arc::new(RwLock::new(Vec::<String>::new()));
        let lora_names_bg = Arc::clone(&lora_names);

        let output_thread = std::thread::Builder::new()
            .name("rinfer-output-loop".into())
            .spawn(move || {
                struct ActiveOut<'t> {
                    dec: StreamingDecoder<'t>,
                    stop: StopStringMatcher,
                    tx: mpsc::UnboundedSender<StreamDelta>,
                }
                let mut entries: HashMap<u64, ActiveOut<'_>> = HashMap::new();
                while let Ok(msg) = out_rx.recv() {
                    match msg {
                        OutputMsg::Register {
                            seq_id,
                            stop_words,
                            tx,
                        } => {
                            entries.insert(
                                seq_id,
                                ActiveOut {
                                    dec: StreamingDecoder::new(&tok_out),
                                    stop: StopStringMatcher::new(stop_words),
                                    tx,
                                },
                            );
                        }
                        OutputMsg::Token {
                            seq_id,
                            token_id,
                            prompt_tokens,
                            completion_tokens,
                            ttft_ms,
                            logprob,
                            finish_reason,
                            is_eos,
                        } => {
                            let Some(entry) = entries.get_mut(&seq_id) else {
                                continue;
                            };
                            if is_eos {
                                let tail = entry.stop.flush();
                                let _ = entry.tx.send(StreamDelta {
                                    text: tail,
                                    token_id: Some(token_id),
                                    finish_reason: Some("stop".into()),
                                    prompt_tokens,
                                    completion_tokens,
                                    ttft_ms,
                                    logprob,
                                });
                                entries.remove(&seq_id);
                                continue;
                            }
                            let raw_piece = entry.dec.push(token_id).ok().unwrap_or_default();
                            let safe_piece = entry.stop.push(&raw_piece);
                            let hit_stop_str = entry.stop.hit_stop.is_some();
                            let eff_finish = if hit_stop_str {
                                Some("stop".into())
                            } else {
                                finish_reason
                            };
                            let emit_text = if eff_finish.is_some() && !hit_stop_str {
                                let mut s = safe_piece;
                                s.push_str(&entry.stop.flush());
                                s
                            } else {
                                safe_piece
                            };
                            let send_ok = entry
                                .tx
                                .send(StreamDelta {
                                    text: emit_text,
                                    token_id: Some(token_id),
                                    finish_reason: eff_finish.clone(),
                                    prompt_tokens,
                                    completion_tokens,
                                    ttft_ms,
                                    logprob,
                                })
                                .is_ok();
                            if hit_stop_str || !send_ok {
                                if hit_stop_str && eff_finish.is_some() {
                                    // Notify engine to cancel & free KV if max_tokens wasn't already hit
                                    let _ = cmd_tx_out.send(EngineCmd::CancelSeq(seq_id));
                                } else if !send_ok {
                                    let _ = cmd_tx_out.send(EngineCmd::CancelSeq(seq_id));
                                }
                                entries.remove(&seq_id);
                            } else if eff_finish.is_some() {
                                entries.remove(&seq_id);
                            }
                        }
                        OutputMsg::Error {
                            seq_id,
                            prompt_tokens,
                            completion_tokens,
                            reason,
                        } => {
                            if let Some(entry) = entries.remove(&seq_id) {
                                let _ = entry.tx.send(StreamDelta {
                                    text: String::new(),
                                    token_id: None,
                                    finish_reason: Some(reason),
                                    prompt_tokens,
                                    completion_tokens,
                                    ttft_ms: None,
                                    logprob: None,
                                });
                            }
                        }
                        OutputMsg::Remove(seq_id) => {
                            entries.remove(&seq_id);
                        }
                        OutputMsg::Shutdown => break,
                    }
                }
            })
            .map_err(|e| RinferError::BackendError(format!("spawn output loop: {e}")))?;

        let backend_handle = Arc::clone(executor.primary_backend());
        let cfg_reload = cfg.clone();
        let worker_thread = std::thread::Builder::new()
            .name("rinfer-engine-loop".into())
            .spawn(move || {
                let mut scheduler = ContinuousScheduler::new(
                    cfg.max_num_seqs,
                    cfg.max_num_batched_tokens,
                    num_kv_blocks,
                    block_size,
                    cfg.enable_prefix_cache && !executor.config().is_inkling2_loop(),
                );
                if let Some(ref dir) = cfg.kv_offload_dir {
                    let max_b = (cfg.kv_offload_max_gb.max(0.001) * 1024.0 * 1024.0 * 1024.0) as usize;
                    if let Ok(off) = DiskKvOffloader::new(dir, max_b) {
                        scheduler.kv_mgr.set_disk_offloader(off);
                    }
                }
                let mut draft_kv_mgr = draft_executor.as_ref().map(|de| {
                    let pool = de.kv_pool();
                    rinfer_kv::KvCacheManager::new(pool.num_blocks, pool.block_size, true)
                });
                let spec_cfg = cfg.speculative.clone();
                let mut eagle_hidden_cache: HashMap<u64, Vec<f32>> = HashMap::new();
                let mut suffix_drafter = SuffixTreeDrafter::new(16);

                let cancel_sequence = |sid: u64,
                                       sched: &mut ContinuousScheduler,
                                       exec: &mut dyn ModelExecutor,
                                       dkv_opt: &mut Option<rinfer_kv::KvCacheManager>,
                                       dexec_opt: &mut Option<Box<dyn ModelExecutor>>| {
                    if let Some(pos) = sched.running.iter().position(|s| s.seq_id == sid) {
                        sched.running.remove(pos);
                    }
                    if let Some(pos) = sched.waiting.iter().position(|s| s.seq_id == sid) {
                        sched.waiting.remove(pos);
                    }
                    if let Some(pos) = sched.swapped.iter().position(|s| s.seq_id == sid) {
                        sched.swapped.remove(pos);
                    }
                    sched.kv_mgr.free_sequence(sid);
                    exec.free_seq_state(sid);
                    if let (Some(dkv), Some(de)) = (dkv_opt.as_mut(), dexec_opt.as_deref_mut()) {
                        dkv.free_sequence(sid);
                        de.free_seq_state(sid);
                    }
                    let _ = out_tx.send(OutputMsg::Remove(sid));
                };

                struct PendingAsyncStep {
                    out_ids_tensor: Tensor,
                    handle: Box<dyn StepHandle>,
                    output_seq_ids: Vec<u64>,
                    prefill_progress: Vec<(u64, usize)>,
                    cancelled_seqs: Vec<u64>,
                    deferred_frees: Vec<u64>,
                }

                let build_gpu_sample_req = |output_seq_ids: &[u64],
                                            sched: &mut ContinuousScheduler,
                                            vocab_opt: Option<&crate::guided::VocabTokenTable>,
                                            eos: &[u32],
                                            v_size: usize|
                 -> GpuSampleRequest {
                    let b = output_seq_ids.len();
                    let mut apply_penalties = false;
                    let mut hist_stride = 0usize;
                    let mut any_guided = false;
                    for sid in output_seq_ids {
                        if let Some(seq) = sched.running.iter().find(|s| s.seq_id == *sid) {
                            let has_p = (seq.params.repetition_penalty - 1.0).abs() >= 1e-6
                                || seq.params.frequency_penalty != 0.0
                                || seq.params.presence_penalty != 0.0;
                            if has_p {
                                apply_penalties = true;
                                hist_stride = hist_stride.max(seq.sampler.token_counts.len());
                            }
                            if seq.guided.is_some() {
                                any_guided = true;
                            }
                        }
                    }
                    let mask_words = if any_guided && vocab_opt.is_some() {
                        v_size.div_ceil(32)
                    } else {
                        0
                    };
                    let mut bitmask = if mask_words > 0 {
                        Some(vec![!0u32; b * mask_words])
                    } else {
                        None
                    };
                    let mut history_tokens = if apply_penalties && hist_stride > 0 {
                        vec![u32::MAX; b * hist_stride]
                    } else {
                        Vec::new()
                    };
                    let mut history_counts = if apply_penalties && hist_stride > 0 {
                        vec![0u32; b * hist_stride]
                    } else {
                        Vec::new()
                    };
                    let mut rep_penalties = Vec::with_capacity(b);
                    let mut freq_penalties = Vec::with_capacity(b);
                    let mut pres_penalties = Vec::with_capacity(b);
                    let mut temperatures = Vec::with_capacity(b);
                    let mut top_ks = Vec::with_capacity(b);
                    let mut top_ps = Vec::with_capacity(b);
                    let mut min_ps = Vec::with_capacity(b);
                    let mut seeds = Vec::with_capacity(b);

                    for (bi, sid) in output_seq_ids.iter().enumerate() {
                        if let Some(seq) = sched.running.iter_mut().find(|s| s.seq_id == *sid) {
                            if apply_penalties && hist_stride > 0 {
                                let base = bi * hist_stride;
                                for (k, (&tok, &cnt)) in
                                    seq.sampler.token_counts.iter().enumerate()
                                {
                                    history_tokens[base + k] = tok;
                                    history_counts[base + k] = cnt;
                                }
                            }
                            if let (Some(ref mut bm), Some(g), Some(vt)) =
                                (bitmask.as_mut(), seq.guided.as_ref(), vocab_opt)
                            {
                                let seq_mask = g.compute_bitmask(vt, eos);
                                let copy_len = mask_words.min(seq_mask.len());
                                bm[bi * mask_words..bi * mask_words + copy_len]
                                    .copy_from_slice(&seq_mask[..copy_len]);
                            }
                            rep_penalties.push(seq.params.repetition_penalty);
                            freq_penalties.push(seq.params.frequency_penalty);
                            pres_penalties.push(seq.params.presence_penalty);
                            temperatures.push(seq.params.temperature);
                            top_ks.push(seq.params.top_k as u32);
                            top_ps.push(seq.params.top_p);
                            min_ps.push(seq.params.min_p);
                            seeds.push(seq.sampler.rng.random::<u64>());
                        } else {
                            rep_penalties.push(1.0);
                            freq_penalties.push(0.0);
                            pres_penalties.push(0.0);
                            temperatures.push(0.0);
                            top_ks.push(0);
                            top_ps.push(1.0);
                            min_ps.push(0.0);
                            seeds.push(0);
                        }
                    }

                    GpuSampleRequest {
                        history_tokens,
                        history_counts,
                        hist_stride,
                        rep_penalties,
                        freq_penalties,
                        pres_penalties,
                        apply_penalties,
                        bitmask,
                        mask_words,
                        temperatures,
                        top_ks,
                        top_ps,
                        min_ps,
                        seeds,
                    }
                };

                let drain_pending_step = |step_async: PendingAsyncStep,
                                          sched: &mut ContinuousScheduler,
                                          exec: &mut dyn ModelExecutor,
                                          defer_kv_free: bool|
                 -> Vec<u64> {
                    let wait_res = step_async.handle.wait();
                    let read_res = wait_res.and_then(|_| {
                        exec.primary_backend()
                            .copy_to_host_unsynced(&step_async.out_ids_tensor)
                    });
                    for sid in step_async.deferred_frees {
                        sched.kv_mgr.free_sequence(sid);
                        exec.free_seq_state(sid);
                    }
                    let sampled_ids: Vec<u32> = match read_res {
                        Ok(bytes) => bytemuck::cast_slice(&bytes).to_vec(),
                        Err(e) => {
                            tracing::error!("async forward_batch error: {e}");
                            for seq in sched.running.drain(..) {
                                let _ = out_tx.send(OutputMsg::Error {
                                    seq_id: seq.seq_id,
                                    prompt_tokens: seq.prompt_tokens.len(),
                                    completion_tokens: seq.generated_tokens.len(),
                                    reason: format!("error: {e}"),
                                });
                                sched.kv_mgr.free_sequence(seq.seq_id);
                                exec.free_seq_state(seq.seq_id);
                            }
                            return Vec::new();
                        }
                    };
                    for (sid, new_comp) in step_async.prefill_progress {
                        if let Some(seq) = sched.running.iter_mut().find(|s| s.seq_id == sid) {
                            let delta_toks = new_comp.saturating_sub(seq.num_computed_tokens);
                            metrics_bg
                                .prompt_tokens_total
                                .fetch_add(delta_toks as u64, Ordering::Relaxed);
                            seq.num_computed_tokens = new_comp;
                        }
                    }
                    let mut finished_ids = Vec::new();
                    for (out_i, sid) in step_async.output_seq_ids.iter().enumerate() {
                        if step_async.cancelled_seqs.contains(sid) {
                            continue;
                        }
                        let next_tok = sampled_ids[out_i];
                        let Some(seq) = sched.running.iter_mut().find(|s| s.seq_id == *sid) else {
                            continue;
                        };
                        seq.sampler.record_token(next_tok);
                        if emit_token_async(
                            seq,
                            next_tok,
                            None,
                            &out_tx,
                            &tok_bg,
                            &eos_ids,
                            &metrics_bg,
                        ) {
                            finished_ids.push(*sid);
                        }
                    }
                    if !defer_kv_free {
                        for &sid in &finished_ids {
                            if let Some(pos) = sched.running.iter().position(|s| s.seq_id == sid) {
                                sched.running.remove(pos);
                            }
                            sched.kv_mgr.free_sequence(sid);
                            exec.free_seq_state(sid);
                        }
                    } else {
                        for &sid in &finished_ids {
                            if let Some(pos) = sched.running.iter().position(|s| s.seq_id == sid) {
                                sched.running.remove(pos);
                            }
                        }
                    }
                    *metrics_bg.kv_stats.write() = sched.kv_mgr.stats();
                    finished_ids
                };

                let mut pending: Option<PendingAsyncStep> = None;

                loop {
                    if scheduler.is_idle() && pending.is_none() {
                        match cmd_rx.blocking_recv() {
                            Some(EngineCmd::Submit(seq)) => {
                                if seq.params.beam_width > 1 {
                                    execute_beam_search_sequence(
                                        seq,
                                        &mut scheduler,
                                        executor.as_mut(),
                                        &tok_bg,
                                        &eos_ids,
                                        vocab_size,
                                        &metrics_bg,
                                    );
                                } else {
                                    let _ = out_tx.send(OutputMsg::Register {
                                        seq_id: seq.seq_id,
                                        stop_words: seq.params.stop.clone(),
                                        tx: seq.tx.clone(),
                                    });
                                    if matches!(spec_cfg, SpeculativeConfig::Suffix { .. }) {
                                        suffix_drafter.ingest_tokens(&seq.prompt_tokens);
                                    }
                                    scheduler.enqueue(seq);
                                }
                            }
                            Some(EngineCmd::EmbedTokens(ids, reply)) => {
                                let _ = reply.send(executor.embed_tokens_f32(&ids));
                                continue;
                            }
                            Some(EngineCmd::EmbedPool {
                                token_ids,
                                pooling,
                                normalize,
                                dimensions,
                                reply,
                            }) => {
                                let _ = reply.send(exec_embed_pool(
                                    executor.as_mut(),
                                    &token_ids,
                                    pooling,
                                    normalize,
                                    dimensions,
                                ));
                                continue;
                            }
                            Some(EngineCmd::Classify {
                                token_ids,
                                token_type_ids,
                                reply,
                            }) => {
                                let _ = reply.send(
                                    executor.forward_classify(&token_ids, token_type_ids.as_deref()),
                                );
                                continue;
                            }
                            Some(EngineCmd::CancelSeq(sid)) => {
                                cancel_sequence(
                                    sid,
                                    &mut scheduler,
                                    executor.as_mut(),
                                    &mut draft_kv_mgr,
                                    &mut draft_executor,
                                );
                                continue;
                            }
                            Some(EngineCmd::Sleep { level, reply }) => {
                                sleeping_bg.store(true, Ordering::Relaxed);
                                scheduler.kv_mgr.clear_prefix_cache();
                                if let Some(dkv) = draft_kv_mgr.as_mut() {
                                    dkv.clear_prefix_cache();
                                }
                                if level >= 2 {
                                    executor.release_scratchpad();
                                    executor.primary_backend().clear_captured_graphs();
                                    if let Some(de) = draft_executor.as_deref_mut() {
                                        de.release_scratchpad();
                                        de.primary_backend().clear_captured_graphs();
                                    }
                                }
                                let _ = reply.send(Ok(()));
                                continue;
                            }
                            Some(EngineCmd::WakeUp { reply }) => {
                                sleeping_bg.store(false, Ordering::Relaxed);
                                let _ = reply.send(Ok(()));
                                continue;
                            }
                            Some(EngineCmd::ReloadWeights { model, reply }) => {
                                let target = model.or_else(|| {
                                    if cfg_reload.model.is_empty() {
                                        None
                                    } else {
                                        Some(cfg_reload.model.clone())
                                    }
                                });
                                let res = if let Some(m_spec) = target {
                                    reload_single_executor(&m_spec, &cfg_reload).map(|new_exec| {
                                        let np = new_exec.kv_pool();
                                        let apc = cfg_reload.enable_prefix_cache && !new_exec.config().is_inkling2_loop();
                                        scheduler = ContinuousScheduler::new(
                                            cfg_reload.max_num_seqs,
                                            cfg_reload.max_num_batched_tokens,
                                            np.num_blocks,
                                            np.block_size,
                                            apc,
                                        );
                                        executor = new_exec;
                                    })
                                } else {
                                    scheduler.kv_mgr.clear_prefix_cache();
                                    executor.release_scratchpad();
                                    executor.primary_backend().clear_captured_graphs();
                                    Ok(())
                                };
                                let _ = reply.send(res);
                                continue;
                            }
                            Some(EngineCmd::LoadLora { name, path, reply }) => {
                                let res = executor.load_lora_adapter(name, &path);
                                if res.is_ok() {
                                    *lora_names_bg.write() = executor.list_lora_adapters();
                                }
                                let _ = reply.send(res);
                                continue;
                            }
                            Some(EngineCmd::UnloadLora { name, reply }) => {
                                let res = executor.unload_lora_adapter(&name);
                                if let Ok(true) = res {
                                    scheduler.kv_mgr.clear_prefix_cache();
                                    *lora_names_bg.write() = executor.list_lora_adapters();
                                }
                                let _ = reply.send(res);
                                continue;
                            }
                            Some(EngineCmd::PrefillExport {
                                prompt_tokens,
                                reply,
                            }) => {
                                let _ = reply.send(handle_prefill_export(
                                    &prompt_tokens,
                                    &mut scheduler,
                                    executor.as_mut(),
                                ));
                                continue;
                            }
                            Some(EngineCmd::ImportDecode {
                                seq_id,
                                transfer,
                                sampling,
                                tx,
                                reply,
                            }) => {
                                let _ = reply.send(handle_import_decode(
                                    seq_id,
                                    transfer,
                                    sampling,
                                    tx,
                                    &mut scheduler,
                                    executor.as_mut(),
                                    &out_tx,
                                    &tok_bg,
                                    &eos_ids,
                                    &metrics_bg,
                                ));
                                continue;
                            }
                            Some(EngineCmd::GetDiskStats(reply)) => {
                                let _ = reply.send(scheduler.kv_mgr.disk_stats());
                                continue;
                            }
                            Some(EngineCmd::Shutdown) | None => {
                                let _ = out_tx.send(OutputMsg::Shutdown);
                                break;
                            }
                        }
                    }
                    while let Ok(cmd) = cmd_rx.try_recv() {
                        if !matches!(cmd, EngineCmd::Submit(ref s) if s.params.beam_width <= 1)
                            && !matches!(cmd, EngineCmd::GetDiskStats(_))
                        {
                            if let Some(p) = pending.take() {
                                drain_pending_step(p, &mut scheduler, executor.as_mut(), false);
                            }
                        }
                        match cmd {
                            EngineCmd::Submit(seq) => {
                                if seq.params.beam_width > 1 {
                                    execute_beam_search_sequence(
                                        seq,
                                        &mut scheduler,
                                        executor.as_mut(),
                                        &tok_bg,
                                        &eos_ids,
                                        vocab_size,
                                        &metrics_bg,
                                    );
                                } else {
                                    let _ = out_tx.send(OutputMsg::Register {
                                        seq_id: seq.seq_id,
                                        stop_words: seq.params.stop.clone(),
                                        tx: seq.tx.clone(),
                                    });
                                    if matches!(spec_cfg, SpeculativeConfig::Suffix { .. }) {
                                        suffix_drafter.ingest_tokens(&seq.prompt_tokens);
                                    }
                                    scheduler.enqueue(seq);
                                }
                            }
                            EngineCmd::EmbedTokens(ids, reply) => {
                                let _ = reply.send(executor.embed_tokens_f32(&ids));
                            }
                            EngineCmd::EmbedPool {
                                token_ids,
                                pooling,
                                normalize,
                                dimensions,
                                reply,
                            } => {
                                let _ = reply.send(exec_embed_pool(
                                    executor.as_mut(),
                                    &token_ids,
                                    pooling,
                                    normalize,
                                    dimensions,
                                ));
                            }
                            EngineCmd::Classify {
                                token_ids,
                                token_type_ids,
                                reply,
                            } => {
                                let _ = reply.send(
                                    executor.forward_classify(&token_ids, token_type_ids.as_deref()),
                                );
                            }
                            EngineCmd::CancelSeq(sid) => {
                                cancel_sequence(
                                    sid,
                                    &mut scheduler,
                                    executor.as_mut(),
                                    &mut draft_kv_mgr,
                                    &mut draft_executor,
                                );
                            }
                            EngineCmd::Sleep { level, reply } => {
                                sleeping_bg.store(true, Ordering::Relaxed);
                                scheduler.kv_mgr.clear_prefix_cache();
                                if level >= 2 {
                                    executor.release_scratchpad();
                                    executor.primary_backend().clear_captured_graphs();
                                }
                                let _ = reply.send(Ok(()));
                            }
                            EngineCmd::WakeUp { reply } => {
                                sleeping_bg.store(false, Ordering::Relaxed);
                                let _ = reply.send(Ok(()));
                            }
                            EngineCmd::ReloadWeights { model, reply } => {
                                if !scheduler.is_idle() {
                                    let _ = reply.send(Err(RinferError::InvalidArgument(
                                        "cannot reload weights while sequences are active".into(),
                                    )));
                                } else {
                                    let target = model.or_else(|| {
                                        if cfg_reload.model.is_empty() {
                                            None
                                        } else {
                                            Some(cfg_reload.model.clone())
                                        }
                                    });
                                    let res = if let Some(m_spec) = target {
                                        reload_single_executor(&m_spec, &cfg_reload).map(|new_exec| {
                                            let np = new_exec.kv_pool();
                                            scheduler = ContinuousScheduler::new(
                                                cfg_reload.max_num_seqs,
                                                cfg_reload.max_num_batched_tokens,
                                                np.num_blocks,
                                                np.block_size,
                                                cfg_reload.enable_prefix_cache,
                                            );
                                            executor = new_exec;
                                        })
                                    } else {
                                        scheduler.kv_mgr.clear_prefix_cache();
                                        executor.release_scratchpad();
                                        executor.primary_backend().clear_captured_graphs();
                                        Ok(())
                                    };
                                    let _ = reply.send(res);
                                }
                            }
                            EngineCmd::LoadLora { name, path, reply } => {
                                let res = executor.load_lora_adapter(name, &path);
                                if res.is_ok() {
                                    *lora_names_bg.write() = executor.list_lora_adapters();
                                }
                                let _ = reply.send(res);
                            }
                            EngineCmd::UnloadLora { name, reply } => {
                                let res = executor.unload_lora_adapter(&name);
                                if let Ok(true) = res {
                                    scheduler.kv_mgr.clear_prefix_cache();
                                    *lora_names_bg.write() = executor.list_lora_adapters();
                                }
                                let _ = reply.send(res);
                            }
                            EngineCmd::PrefillExport {
                                prompt_tokens,
                                reply,
                            } => {
                                let _ = reply.send(handle_prefill_export(
                                    &prompt_tokens,
                                    &mut scheduler,
                                    executor.as_mut(),
                                ));
                            }
                            EngineCmd::ImportDecode {
                                seq_id,
                                transfer,
                                sampling,
                                tx,
                                reply,
                            } => {
                                let _ = reply.send(handle_import_decode(
                                    seq_id,
                                    transfer,
                                    sampling,
                                    tx,
                                    &mut scheduler,
                                    executor.as_mut(),
                                    &out_tx,
                                    &tok_bg,
                                    &eos_ids,
                                    &metrics_bg,
                                ));
                            }
                            EngineCmd::GetDiskStats(reply) => {
                                let _ = reply.send(scheduler.kv_mgr.disk_stats());
                            }
                            EngineCmd::Shutdown => {
                                let _ = out_tx.send(OutputMsg::Shutdown);
                                return;
                            }
                        }
                    }

                    // Drain in-flight async step before speculative decode, queued waits, or swaps
                    if pending.is_some()
                        && (!matches!(spec_cfg, SpeculativeConfig::None)
                            || !scheduler.waiting.is_empty()
                            || !scheduler.swapped.is_empty())
                    {
                        if let Some(p) = pending.take() {
                            drain_pending_step(p, &mut scheduler, executor.as_mut(), false);
                        }
                    }

                    // 1-step async overlap: launch Step N+1 on device before waiting for Step N
                    if let Some(prev) = pending.take() {
                        if executor.supports_async_overlap()
                            && matches!(spec_cfg, SpeculativeConfig::None)
                        {
                            match scheduler.schedule_overlap_decode_step(
                                &prev.output_seq_ids,
                                prev.out_ids_tensor.clone(),
                            ) {
                                Ok(Some(next_step)) => {
                                    let sample_req = build_gpu_sample_req(
                                        &next_step.output_seq_ids,
                                        &mut scheduler,
                                        None,
                                        &eos_ids,
                                        vocab_size,
                                    );
                                    match executor
                                        .forward_batch_sampled_async(&next_step.batch, &sample_req)
                                    {
                                        Ok((Some(out_t), handle)) => {
                                            let finished = drain_pending_step(
                                                prev,
                                                &mut scheduler,
                                                executor.as_mut(),
                                                true,
                                            );
                                            pending = Some(PendingAsyncStep {
                                                out_ids_tensor: out_t,
                                                handle,
                                                output_seq_ids: next_step.output_seq_ids,
                                                prefill_progress: next_step.prefill_progress,
                                                cancelled_seqs: finished.clone(),
                                                deferred_frees: finished,
                                            });
                                            continue;
                                        }
                                        Ok((None, handle)) => {
                                            let _ = handle.wait();
                                            drain_pending_step(
                                                prev,
                                                &mut scheduler,
                                                executor.as_mut(),
                                                false,
                                            );
                                        }
                                        Err(e) => {
                                            drain_pending_step(
                                                prev,
                                                &mut scheduler,
                                                executor.as_mut(),
                                                false,
                                            );
                                            tracing::error!(
                                                "overlap forward_batch_sampled_async error: {e}"
                                            );
                                            for seq in scheduler.running.drain(..) {
                                                let _ = out_tx.send(OutputMsg::Error {
                                                    seq_id: seq.seq_id,
                                                    prompt_tokens: seq.prompt_tokens.len(),
                                                    completion_tokens: seq.generated_tokens.len(),
                                                    reason: format!("error: {e}"),
                                                });
                                                scheduler.kv_mgr.free_sequence(seq.seq_id);
                                                executor.free_seq_state(seq.seq_id);
                                            }
                                            continue;
                                        }
                                    }
                                }
                                Ok(None) => {
                                    drain_pending_step(
                                        prev,
                                        &mut scheduler,
                                        executor.as_mut(),
                                        false,
                                    );
                                }
                                Err(e) => {
                                    drain_pending_step(
                                        prev,
                                        &mut scheduler,
                                        executor.as_mut(),
                                        false,
                                    );
                                    tracing::error!("schedule_overlap_decode_step error: {e}");
                                }
                            }
                        } else {
                            drain_pending_step(prev, &mut scheduler, executor.as_mut(), false);
                        }
                    }

                    // Fast speculative decode path when 1 decode seq is active without logprobs/guided
                    if !matches!(spec_cfg, SpeculativeConfig::None)
                        && scheduler.waiting.is_empty()
                        && scheduler.swapped.is_empty()
                        && scheduler.running.len() == 1
                        && !scheduler.running[0].is_prefilling()
                        && scheduler.running[0].guided.is_none()
                        && !scheduler.running[0].params.logprobs
                        && scheduler.running[0].params.top_logprobs == 0
                        && scheduler.running[0].params.logit_bias.is_empty()
                        && (scheduler.running[0].params.repetition_penalty - 1.0).abs() < 1e-6
                        && scheduler.running[0].params.frequency_penalty == 0.0
                        && scheduler.running[0].params.presence_penalty == 0.0
                    {
                        if let Some(finished_sid) = try_speculative_decode_step(
                            &spec_cfg,
                            &mut scheduler,
                            executor.as_mut(),
                            &mut draft_executor,
                            &mut draft_kv_mgr,
                            eagle_draft.as_ref(),
                            &mut eagle_hidden_cache,
                            &mut suffix_drafter,
                            &out_tx,
                            &tok_bg,
                            &eos_ids,
                            vocab_size,
                            &metrics_bg,
                        ) {
                            if let Some(sid) = finished_sid {
                                eagle_hidden_cache.remove(&sid);
                                if let Some(pos) = scheduler.running.iter().position(|s| s.seq_id == sid) {
                                    scheduler.running.remove(pos);
                                }
                                scheduler.kv_mgr.free_sequence(sid);
                                executor.free_seq_state(sid);
                                if let (Some(dkv), Some(de)) = (draft_kv_mgr.as_mut(), draft_executor.as_deref_mut()) {
                                    dkv.free_sequence(sid);
                                    de.free_seq_state(sid);
                                }
                            }
                            *metrics_bg.kv_stats.write() = scheduler.kv_mgr.stats();
                            continue;
                        }
                    }

                    let sched = scheduler.schedule_step(executor.as_mut());
                    let Ok(Some(step)) = sched else {
                        std::thread::yield_now();
                        continue;
                    };

                    metrics_bg
                        .requests_active
                        .store(scheduler.running.len() as u64, Ordering::Relaxed);
                    metrics_bg
                        .requests_waiting
                        .store(scheduler.waiting.len() as u64, Ordering::Relaxed);

                    // Advance guided state for any jump-forward forced tokens processed in KV this step
                    // BEFORE computing the bitmask / sampling for `step.output_seq_ids`.
                    for (sid, forced) in &step.forced_emitted {
                        if let Some(seq) = scheduler.running.iter_mut().find(|s| s.seq_id == *sid) {
                            if let Some(g) = seq.guided.as_mut() {
                                for &ft in forced {
                                    let piece = tok_bg.decode_token_piece(ft);
                                    g.advance(&piece);
                                }
                            }
                        }
                    }

                    let any_guided = step.output_seq_ids.iter().any(|sid| {
                        scheduler
                            .running
                            .iter()
                            .find(|s| s.seq_id == *sid)
                            .is_some_and(|s| s.guided.is_some())
                    });
                    let all_greedy = !step.output_seq_ids.is_empty()
                        && step.output_seq_ids.iter().all(|sid| {
                            scheduler
                                .running
                                .iter()
                                .find(|s| s.seq_id == *sid)
                                .map(|s| s.params.is_fast_greedy() && s.guided.is_none())
                                .unwrap_or(false)
                        });
                    let all_gpu_sample = !step.output_seq_ids.is_empty()
                        && step.output_seq_ids.iter().all(|sid| {
                            scheduler
                                .running
                                .iter()
                                .find(|s| s.seq_id == *sid)
                                .map(|s| s.params.is_gpu_sampleable())
                                .unwrap_or(false)
                        });

                    if all_gpu_sample
                        && !any_guided
                        && step.forced_emitted.is_empty()
                        && executor.supports_async_overlap()
                        && matches!(spec_cfg, SpeculativeConfig::None)
                    {
                        let sample_req = build_gpu_sample_req(
                            &step.output_seq_ids,
                            &mut scheduler,
                            None,
                            &eos_ids,
                            vocab_size,
                        );
                        match executor.forward_batch_sampled_async(&step.batch, &sample_req) {
                            Ok((Some(out_t), handle)) => {
                                pending = Some(PendingAsyncStep {
                                    out_ids_tensor: out_t,
                                    handle,
                                    output_seq_ids: step.output_seq_ids,
                                    prefill_progress: step.prefill_progress,
                                    cancelled_seqs: Vec::new(),
                                    deferred_frees: Vec::new(),
                                });
                                *metrics_bg.kv_stats.write() = scheduler.kv_mgr.stats();
                                continue;
                            }
                            Ok((None, handle)) => {
                                let _ = handle.wait();
                                for (sid, new_comp) in step.prefill_progress {
                                    if let Some(seq) =
                                        scheduler.running.iter_mut().find(|s| s.seq_id == sid)
                                    {
                                        let delta_toks =
                                            new_comp.saturating_sub(seq.num_computed_tokens);
                                        metrics_bg
                                            .prompt_tokens_total
                                            .fetch_add(delta_toks as u64, Ordering::Relaxed);
                                        seq.num_computed_tokens = new_comp;
                                    }
                                }
                                *metrics_bg.kv_stats.write() = scheduler.kv_mgr.stats();
                                continue;
                            }
                            Err(e) => {
                                tracing::error!("forward_batch_sampled_async error: {e}");
                                for seq in scheduler.running.drain(..) {
                                    let _ = out_tx.send(OutputMsg::Error {
                                        seq_id: seq.seq_id,
                                        prompt_tokens: seq.prompt_tokens.len(),
                                        completion_tokens: seq.generated_tokens.len(),
                                        reason: format!("error: {e}"),
                                    });
                                    scheduler.kv_mgr.free_sequence(seq.seq_id);
                                    executor.free_seq_state(seq.seq_id);
                                }
                                continue;
                            }
                        }
                    }

                    let sampled: Result<Vec<(u32, Option<TokenLogprob>)>> = if all_greedy {
                        executor
                            .forward_batch_greedy(&step.batch)
                            .map(|ids| ids.into_iter().map(|id| (id, None)).collect())
                    } else if all_gpu_sample {
                        let vocab_ref = if any_guided {
                            Some(tok_bg.vocab_table())
                        } else {
                            None
                        };
                        let sample_req = build_gpu_sample_req(
                            &step.output_seq_ids,
                            &mut scheduler,
                            vocab_ref,
                            &eos_ids,
                            vocab_size,
                        );
                        executor
                            .forward_batch_sampled(&step.batch, &sample_req)
                            .map(|ids| ids.into_iter().map(|id| (id, None)).collect())
                    } else {
                        let need_vocab = step.output_seq_ids.iter().any(|sid| {
                            scheduler
                                .running
                                .iter()
                                .find(|s| s.seq_id == *sid)
                                .map(|s| s.guided.is_some() || s.params.logprobs || s.params.top_logprobs > 0)
                                .unwrap_or(false)
                        });
                        let vocab_ref = if need_vocab {
                            Some(tok_bg.vocab_table())
                        } else {
                            None
                        };
                        executor.forward_batch(&step.batch).map(|logits| {
                            step.output_seq_ids
                                .iter()
                                .enumerate()
                                .map(|(out_i, sid)| {
                                    let row = &logits[out_i * vocab_size..(out_i + 1) * vocab_size];
                                    if let Some(seq) =
                                        scheduler.running.iter_mut().find(|s| s.seq_id == *sid)
                                    {
                                        sample_next_token_with_logprobs(
                                            row,
                                            &seq.params,
                                            &mut seq.sampler,
                                            seq.guided.as_ref(),
                                            vocab_ref,
                                            &eos_ids,
                                        )
                                    } else {
                                        (0, None)
                                    }
                                })
                                .collect()
                        })
                    };

                    let sampled = match sampled {
                        Ok(ids) => ids,
                        Err(e) => {
                            tracing::error!("forward_batch error: {e}");
                            for seq in scheduler.running.drain(..) {
                                let _ = out_tx.send(OutputMsg::Error {
                                    seq_id: seq.seq_id,
                                    prompt_tokens: seq.prompt_tokens.len(),
                                    completion_tokens: seq.generated_tokens.len(),
                                    reason: format!("error: {e}"),
                                });
                                scheduler.kv_mgr.free_sequence(seq.seq_id);
                                executor.free_seq_state(seq.seq_id);
                            }
                            continue;
                        }
                    };

                    // Update chunked-prefill progress
                    for (sid, new_comp) in step.prefill_progress {
                        if let Some(seq) = scheduler.running.iter_mut().find(|s| s.seq_id == sid) {
                            let delta_toks = new_comp.saturating_sub(seq.num_computed_tokens);
                            metrics_bg
                                .prompt_tokens_total
                                .fetch_add(delta_toks as u64, Ordering::Relaxed);
                            seq.num_computed_tokens = new_comp;
                        }
                    }

                    // Emit any jump-forward forced tokens whose KV states were populated this step
                    // (their `guided` states were already advanced prior to sampling).
                    for (sid, forced) in step.forced_emitted {
                        if let Some(seq) = scheduler.running.iter_mut().find(|s| s.seq_id == sid) {
                            for ftok in forced {
                                seq.sampler.record_token(ftok);
                                seq.generated_tokens.push(ftok);
                                metrics_bg
                                    .generated_tokens_total
                                    .fetch_add(1, Ordering::Relaxed);
                                let _ = out_tx.send(OutputMsg::Token {
                                    seq_id: seq.seq_id,
                                    token_id: ftok,
                                    prompt_tokens: seq.prompt_tokens.len(),
                                    completion_tokens: seq.generated_tokens.len(),
                                    ttft_ms: None,
                                    logprob: None,
                                    finish_reason: None,
                                    is_eos: false,
                                });
                            }
                        }
                    }

                    // Apply sampled next token for each sequence producing an output logit
                    let mut finished_ids = Vec::new();
                    for (out_i, sid) in step.output_seq_ids.iter().enumerate() {
                        let (next_tok, lp_meta) = sampled[out_i].clone();
                        let Some(seq) = scheduler.running.iter_mut().find(|s| s.seq_id == *sid)
                        else {
                            continue;
                        };
                        if all_greedy || all_gpu_sample {
                            seq.sampler.record_token(next_tok);
                        }
                        if emit_token_async(
                            seq,
                            next_tok,
                            lp_meta,
                            &out_tx,
                            &tok_bg,
                            &eos_ids,
                            &metrics_bg,
                        ) {
                            finished_ids.push(*sid);
                        } else if seq.guided.is_some()
                            && seq.pending_forced_tokens.is_empty()
                            && !seq.params.logprobs
                            && seq.params.top_logprobs == 0
                            && seq.params.stop.is_empty()
                            && seq.params.stop_token_ids.is_empty()
                        {
                            if let Some(lit) =
                                seq.guided.as_ref().and_then(|g| g.jump_forward_str())
                            {
                                if let Ok(toks) = tok_bg.encode(&lit, false) {
                                    let fits = toks.len() >= 2
                                        && seq.generated_tokens.len() + toks.len()
                                            < seq.params.max_tokens
                                        && !toks.iter().any(|t| eos_ids.contains(t))
                                        && tok_bg.decode(&toks, false).ok().as_deref()
                                            == Some(lit.as_str());
                                    if fits {
                                        if let Some(mut g_sim) = seq.guided.clone() {
                                            let mut valid = true;
                                            for &ft in &toks {
                                                let piece = tok_bg.decode_token_piece(ft);
                                                if piece.is_empty() || !g_sim.can_append(&piece) {
                                                    valid = false;
                                                    break;
                                                }
                                                g_sim.advance(&piece);
                                            }
                                            if valid {
                                                seq.pending_forced_tokens = toks;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    for sid in finished_ids {
                        if let Some(pos) = scheduler.running.iter().position(|s| s.seq_id == sid) {
                            scheduler.running.remove(pos);
                        }
                        scheduler.kv_mgr.free_sequence(sid);
                        executor.free_seq_state(sid);
                    }
                    *metrics_bg.kv_stats.write() = scheduler.kv_mgr.stats();
                }
            })
            .map_err(|e| RinferError::BackendError(format!("spawn engine loop: {e}")))?;

        Ok(Self {
            handle: EngineHandle {
                model_name,
                model_config: Some(model_cfg),
                backend: Some(backend_handle),
                tokenizer: Some(tokenizer),
                vision,
                audio: None,
                diffusion,
                diffusion_model_name: None,
                metrics,
                is_encoder_only,
                has_classifier,
                default_pooling,
                task: cfg.task,
                sleeping,
                lora_names,
                cmd_tx: Some(cmd_tx),
                next_seq_id: Arc::new(AtomicU64::new(1)),
            },
            worker_thread: Some(worker_thread),
            output_thread: Some(output_thread),
        })
    }

    /// Creates a handle wrapping only a Diffusion pipeline (for `rinfer image` or image-only serve).
    pub fn diffusion_only(model_name: String, diffusion: Arc<dyn DiffusionPipeline>) -> Self {
        Self {
            handle: EngineHandle {
                model_name: model_name.clone(),
                model_config: None,
                backend: None,
                tokenizer: None,
                vision: None,
                audio: None,
                diffusion: Some(diffusion),
                diffusion_model_name: Some(model_name),
                metrics: Arc::new(EngineMetrics::default()),
                is_encoder_only: false,
                has_classifier: false,
                default_pooling: PoolingType::Last,
                task: EngineTask::Generate,
                sleeping: Arc::new(AtomicBool::new(false)),
                lora_names: Arc::new(RwLock::new(Vec::new())),
                cmd_tx: None,
                next_seq_id: Arc::new(AtomicU64::new(1)),
            },
            worker_thread: None,
            output_thread: None,
        }
    }
}

fn exec_embed_pool(
    executor: &mut dyn ModelExecutor,
    token_ids: &[u32],
    pooling: Option<PoolingType>,
    normalize: bool,
    dimensions: Option<usize>,
) -> Result<Vec<f32>> {
    let h = executor.config().hidden_size;
    let hidden = executor.forward_hidden_states(token_ids)?;
    let p = pooling.unwrap_or_else(|| executor.default_pooling());
    pool_and_normalize(&hidden, token_ids.len(), h, p, normalize, dimensions)
}

fn handle_prefill_export(
    prompt_tokens: &[u32],
    scheduler: &mut ContinuousScheduler,
    executor: &mut dyn ModelExecutor,
) -> Result<DisaggKvTransfer> {
    if prompt_tokens.is_empty() {
        return Err(RinferError::InvalidArgument(
            "prefill_and_export_kv requires non-empty prompt_tokens".into(),
        ));
    }
    let tmp_sid = 0xFFFF_FFFF_0000_0001u64;
    let _ = scheduler.kv_mgr.free_sequence(tmp_sid);
    let _ = executor.free_seq_state(tmp_sid);

    let _cached = executor.allocate_kv_seq(&mut scheduler.kv_mgr, tmp_sid, prompt_tokens, None)?;
    let blocks = scheduler
        .kv_mgr
        .seq_state(tmp_sid)
        .ok_or_else(|| RinferError::BackendError("missing temp seq KV state".into()))?
        .block_table
        .clone();
    let n = prompt_tokens.len();
    let mut slot_mapping = Vec::with_capacity(n);
    for p in 0..n {
        slot_mapping.push(scheduler.kv_mgr.physical_slot(tmp_sid, p)?);
    }
    let batch = ForwardBatch {
        total_tokens: n,
        input_ids: prompt_tokens.to_vec(),
        device_input_ids: None,
        input_embeds_f32: None,
        positions: (0..n as i32).collect(),
        positions_3d: None,
        slot_mapping,
        num_prefill_tokens: n,
        prefill_seq_ids: vec![tmp_sid],
        prefill_query_start_loc: vec![0, n as i32],
        prefill_seq_lens: vec![n as i32],
        prefill_block_tables: blocks.iter().map(|&b| b as i32).collect(),
        prefill_max_blocks: blocks.len(),
        num_decode_seqs: 0,
        decode_seq_ids: Vec::new(),
        decode_context_lens: Vec::new(),
        decode_block_tables: Vec::new(),
        decode_max_blocks: 0,
        last_token_indices: vec![n - 1],
        cow_copies: Vec::new(),
        lora_ids: None,
        tree_attn_mask: None,
        tree_mask_words: 0,
        decode_shared_prefix_len: 0,
    };

    let greedy_res = executor.forward_batch_greedy(&batch);
    let export_res = greedy_res.and_then(|ids| {
        let first_token = *ids.first().ok_or_else(|| {
            RinferError::BackendError("prefill_export produced no first token".into())
        })?;
        let (kv_blocks_per_layer, hybrid_state) = executor.export_seq_kv(tmp_sid, &blocks)?;
        Ok(DisaggKvTransfer {
            prompt_tokens: prompt_tokens.to_vec(),
            first_token,
            block_size: scheduler.kv_mgr.block_size,
            kv_blocks_per_layer,
            hybrid_state,
        })
    });

    scheduler.kv_mgr.free_sequence(tmp_sid);
    executor.free_seq_state(tmp_sid);
    export_res
}

#[allow(clippy::too_many_arguments)]
fn handle_import_decode(
    seq_id: u64,
    transfer: DisaggKvTransfer,
    sampling: SamplingParams,
    tx: mpsc::UnboundedSender<StreamDelta>,
    scheduler: &mut ContinuousScheduler,
    executor: &mut dyn ModelExecutor,
    out_tx: &std::sync::mpsc::Sender<OutputMsg>,
    tok: &RinferTokenizer,
    eos_ids: &[u32],
    metrics: &Arc<EngineMetrics>,
) -> Result<()> {
    let n = transfer.prompt_tokens.len();
    let blocks = scheduler.kv_mgr.allocate_precomputed_sequence(seq_id, n)?;
    if let Err(e) = executor.import_seq_kv(
        seq_id,
        &blocks,
        &transfer.kv_blocks_per_layer,
        transfer.hybrid_state.as_ref(),
    ) {
        scheduler.kv_mgr.free_sequence(seq_id);
        executor.free_seq_state(seq_id);
        return Err(e);
    }

    let _ = out_tx.send(OutputMsg::Register {
        seq_id,
        stop_words: sampling.stop.clone(),
        tx: tx.clone(),
    });
    let mut sampler = SamplerState::new(sampling.seed, &transfer.prompt_tokens);
    sampler.record_token(transfer.first_token);
    let stop_matcher = StopStringMatcher::new(sampling.stop.clone());
    let mut seq = ActiveSequence {
        seq_id,
        prompt_tokens: transfer.prompt_tokens,
        generated_tokens: Vec::new(),
        num_computed_tokens: n,
        params: sampling,
        sampler,
        stop_matcher,
        guided: None,
        pending_forced_tokens: Vec::new(),
        lora_id: None,
        multimodal: None,
        tx,
        admitted_at: std::time::Instant::now(),
        first_token_at: None,
    };
    metrics.requests_total.fetch_add(1, Ordering::Relaxed);
    metrics.prompt_tokens_total.fetch_add(n as u64, Ordering::Relaxed);

    if emit_token_async(&mut seq, transfer.first_token, None, out_tx, tok, eos_ids, metrics) {
        scheduler.kv_mgr.free_sequence(seq_id);
        executor.free_seq_state(seq_id);
    } else {
        scheduler.running.push(seq);
    }
    Ok(())
}

impl Drop for InferenceEngine {
    fn drop(&mut self) {
        self.handle.shutdown();
        if let Some(h) = self.worker_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.output_thread.take() {
            let _ = h.join();
        }
    }
}

fn reload_single_executor(
    model_spec: &str,
    cfg: &EngineConfig,
) -> Result<Box<dyn ModelExecutor>> {
    let resolved = resolve_model_path_with_download(model_spec, cfg.auto_download)?;
    let source = WeightSource::open(&resolved)?;
    let model_cfg = match &resolved {
        ResolvedModel::SafetensorsDir(dir) => ModelConfig::from_hf_dir(dir, Some(&source))?,
        ResolvedModel::GgufFile(_) => match &source {
            WeightSource::Gguf { archive } => ModelConfig::from_gguf(archive)?,
            _ => unreachable!(),
        },
    };
    if model_cfg.is_inkling2_loop() {
        return Ok(Box::new(Inkling2LoopExecutor::new_with_mode(
            model_cfg,
            &source,
            cfg.device,
            cfg.kv_dtype,
            cfg.kv_cache_mode,
            cfg.gpu_memory_utilization,
            cfg.max_kv_blocks,
        )?));
    }
    Ok(Box::new(SingleDeviceExecutor::new(
        model_cfg,
        &source,
        cfg.device,
        cfg.kv_dtype,
        cfg.gpu_memory_utilization,
        cfg.max_kv_blocks,
    )?))
}

fn emit_token_async(
    seq: &mut ActiveSequence,
    next_tok: u32,
    lp_meta: Option<TokenLogprob>,
    out_tx: &std::sync::mpsc::Sender<OutputMsg>,
    tok: &RinferTokenizer,
    eos_ids: &[u32],
    metrics: &Arc<EngineMetrics>,
) -> bool {
    let now = std::time::Instant::now();
    let ttft_ms = if seq.first_token_at.is_none() {
        seq.first_token_at = Some(now);
        let ms = now.duration_since(seq.admitted_at).as_secs_f64() * 1000.0;
        metrics
            .ttft_ms_sum_x1000
            .fetch_add((ms * 1000.0) as u64, Ordering::Relaxed);
        metrics.ttft_count.fetch_add(1, Ordering::Relaxed);
        Some(ms)
    } else {
        None
    };

    let is_eos = eos_ids.contains(&next_tok) || seq.params.stop_token_ids.contains(&next_tok);
    if !is_eos {
        seq.generated_tokens.push(next_tok);
        metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
        if let Some(g) = seq.guided.as_mut() {
            let guide_piece = tok.decode_token_piece(next_tok);
            g.advance(&guide_piece);
        }
    }

    let finish_reason = if is_eos {
        Some("stop".into())
    } else if seq.generated_tokens.len() >= seq.params.max_tokens {
        Some("length".into())
    } else {
        None
    };

    let _ = out_tx.send(OutputMsg::Token {
        seq_id: seq.seq_id,
        token_id: next_tok,
        prompt_tokens: seq.prompt_tokens.len(),
        completion_tokens: seq.generated_tokens.len(),
        ttft_ms,
        logprob: lp_meta,
        finish_reason: finish_reason.clone(),
        is_eos,
    });

    finish_reason.is_some()
}

fn emit_token_for_sequence(
    seq: &mut ActiveSequence,
    next_tok: u32,
    lp_meta: Option<TokenLogprob>,
    decoder: Option<&mut StreamingDecoder<'_>>,
    tok: &RinferTokenizer,
    eos_ids: &[u32],
    metrics: &Arc<EngineMetrics>,
) -> bool {
    let now = std::time::Instant::now();
    let ttft_ms = if seq.first_token_at.is_none() {
        seq.first_token_at = Some(now);
        let ms = now.duration_since(seq.admitted_at).as_secs_f64() * 1000.0;
        metrics
            .ttft_ms_sum_x1000
            .fetch_add((ms * 1000.0) as u64, Ordering::Relaxed);
        metrics.ttft_count.fetch_add(1, Ordering::Relaxed);
        Some(ms)
    } else {
        None
    };

    let hit_eos = eos_ids.contains(&next_tok) || seq.params.stop_token_ids.contains(&next_tok);
    if hit_eos {
        let tail = seq.stop_matcher.flush();
        let _ = seq.tx.send(StreamDelta {
            text: tail,
            token_id: Some(next_tok),
            finish_reason: Some("stop".into()),
            prompt_tokens: seq.prompt_tokens.len(),
            completion_tokens: seq.generated_tokens.len(),
            ttft_ms,
            logprob: lp_meta,
        });
        return true;
    }

    seq.generated_tokens.push(next_tok);
    metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);

    let raw_piece = match decoder {
        Some(d) => d.push(next_tok).ok().unwrap_or_default(),
        None => tok.decode_token_piece(next_tok),
    };
    if let Some(g) = seq.guided.as_mut() {
        let guide_piece = tok.decode_token_piece(next_tok);
        g.advance(&guide_piece);
    }

    let safe_piece = seq.stop_matcher.push(&raw_piece);
    let hit_stop_str = seq.stop_matcher.hit_stop.is_some();
    let hit_len = seq.generated_tokens.len() >= seq.params.max_tokens;
    let finish_reason = if hit_stop_str {
        Some("stop".into())
    } else if hit_len {
        Some("length".into())
    } else {
        None
    };

    let emit_text = if finish_reason.is_some() && !hit_stop_str {
        let mut s = safe_piece;
        s.push_str(&seq.stop_matcher.flush());
        s
    } else {
        safe_piece
    };

    let send_ok = seq
        .tx
        .send(StreamDelta {
            text: emit_text,
            token_id: Some(next_tok),
            finish_reason: finish_reason.clone(),
            prompt_tokens: seq.prompt_tokens.len(),
            completion_tokens: seq.generated_tokens.len(),
            ttft_ms,
            logprob: lp_meta,
        })
        .is_ok();

    finish_reason.is_some() || !send_ok
}

#[allow(clippy::too_many_arguments)]
fn try_speculative_decode_step(
    spec_cfg: &SpeculativeConfig,
    scheduler: &mut ContinuousScheduler,
    executor: &mut dyn ModelExecutor,
    draft_executor: &mut Option<Box<dyn ModelExecutor>>,
    draft_kv_mgr: &mut Option<rinfer_kv::KvCacheManager>,
    eagle_draft: Option<&EagleDraftModel>,
    eagle_hidden_cache: &mut HashMap<u64, Vec<f32>>,
    suffix_drafter: &mut SuffixTreeDrafter,
    out_tx: &std::sync::mpsc::Sender<OutputMsg>,
    tok: &RinferTokenizer,
    eos_ids: &[u32],
    vocab_size: usize,
    metrics: &Arc<EngineMetrics>,
) -> Option<Option<u64>> {
    let seq_id = scheduler.running[0].seq_id;
    let rem = scheduler.running[0]
        .params
        .max_tokens
        .saturating_sub(scheduler.running[0].generated_tokens.len());
    if rem <= 1 {
        return None;
    }

    let mut context: Vec<u32> = scheduler.running[0].prompt_tokens.clone();
    context.extend_from_slice(&scheduler.running[0].generated_tokens);
    let curr_tok = *context.last()?;
    let temperature = scheduler.running[0].params.temperature;

    let tree_opt = match spec_cfg {
        SpeculativeConfig::Eagle {
            depth,
            top_k,
            max_tree_nodes,
            ..
        } => {
            let draft = eagle_draft?;
            let h_size = executor.config().hidden_size;
            let feat_dim = if draft.is_eagle3 { 3 * h_size } else { h_size };
            let root_hidden = eagle_hidden_cache
                .get(&seq_id)
                .cloned()
                .unwrap_or_else(|| vec![0.0f32; feat_dim]);
            let eff_depth = (*depth).min(rem - 1).max(1);
            let eff_max_nodes = (*max_tree_nodes).min(rem + 1).max(2);
            draft
                .propose_tree(
                    curr_tok,
                    &root_hidden,
                    eff_depth,
                    *top_k,
                    eff_max_nodes,
                    temperature,
                )
                .ok()
        }
        SpeculativeConfig::Suffix {
            max_depth,
            max_tree_nodes,
            max_spec_factor,
        } => {
            let eff_depth = (*max_depth).min(rem - 1).max(1);
            let eff_max_nodes = (*max_tree_nodes).min(rem + 1).max(2);
            suffix_drafter.propose_tree(&context, eff_max_nodes, eff_depth, *max_spec_factor)
        }
        _ => None,
    };

    if let Some(tree) = tree_opt {
        let pre_ctx_len = scheduler.kv_mgr.get_sequence(seq_id)?.context_len;
        let n_tree = tree.token_ids.len();
        if n_tree < 2 || !scheduler.kv_mgr.can_allocate(n_tree + 1) {
            return None;
        }
        let mut positions = Vec::with_capacity(n_tree);
        let mut tree_slots = Vec::with_capacity(n_tree);
        let mut cows = Vec::new();
        for i in 0..n_tree {
            let Ok((sl, cow)) = scheduler.kv_mgr.append_slot(seq_id, None) else {
                scheduler.kv_mgr.truncate_sequence(seq_id, pre_ctx_len);
                return None;
            };
            if let Some(c) = cow {
                cows.push(c);
            }
            positions.push((pre_ctx_len as i32) + tree.depth_offsets[i]);
            tree_slots.push(sl);
        }
        let st = scheduler.kv_mgr.get_sequence(seq_id)?;
        let bt: Vec<i32> = st.block_table.iter().map(|&b| b as i32).collect();
        let verify_batch = ForwardBatch {
            total_tokens: n_tree,
            input_ids: tree.token_ids.clone(),
            positions,
            slot_mapping: tree_slots.clone(),
            num_prefill_tokens: n_tree,
            prefill_seq_ids: vec![seq_id],
            prefill_query_start_loc: vec![0, n_tree as i32],
            prefill_seq_lens: vec![(pre_ctx_len + n_tree) as i32],
            prefill_block_tables: bt.clone(),
            prefill_max_blocks: bt.len(),
            last_token_indices: (0..n_tree).collect(),
            cow_copies: cows,
            tree_attn_mask: Some(tree.tree_mask.clone()),
            tree_mask_words: tree.mask_words,
            ..Default::default()
        };

        let h_size = executor.config().hidden_size;
        let is_eagle = matches!(spec_cfg, SpeculativeConfig::Eagle { .. });
        let is_eagle3 = eagle_draft.is_some_and(|d| d.is_eagle3) && is_eagle;
        let (logits_rows, hidden_rows, h_stride) = if is_eagle3 {
            let taps = eagle3_tap_layers(executor.config().num_hidden_layers);
            let Ok((l, h)) = executor.forward_batch_logits_and_tap_hidden(&verify_batch, taps)
            else {
                scheduler.kv_mgr.truncate_sequence(seq_id, pre_ctx_len);
                return None;
            };
            (l, h, 3 * h_size)
        } else if is_eagle {
            let Ok((l, h)) = executor.forward_batch_logits_and_hidden(&verify_batch) else {
                scheduler.kv_mgr.truncate_sequence(seq_id, pre_ctx_len);
                return None;
            };
            (l, h, h_size)
        } else {
            let Ok(l) = executor.forward_batch(&verify_batch) else {
                scheduler.kv_mgr.truncate_sequence(seq_id, pre_ctx_len);
                return None;
            };
            (l, Vec::new(), 0)
        };

        let res = if temperature <= 0.0 {
            verify_draft_tree_greedy(&logits_rows, vocab_size, &tree)
        } else {
            verify_draft_tree_stochastic(
                &logits_rows,
                vocab_size,
                &tree,
                temperature,
                &mut scheduler.running[0].sampler.rng,
            )
        };
        let mut src_slots = Vec::with_capacity(1 + res.accepted_node_indices.len());
        let mut dst_slots = Vec::with_capacity(1 + res.accepted_node_indices.len());
        src_slots.push(tree_slots[0]);
        dst_slots.push(tree_slots[0]);
        for (k, &node_idx) in res.accepted_node_indices.iter().enumerate() {
            src_slots.push(tree_slots[node_idx]);
            dst_slots.push(tree_slots[k + 1]);
        }
        if executor.compact_kv_slots(&src_slots, &dst_slots).is_err() {
            scheduler.kv_mgr.truncate_sequence(seq_id, pre_ctx_len);
            return None;
        }
        scheduler
            .kv_mgr
            .truncate_sequence(seq_id, pre_ctx_len + 1 + res.accepted_node_indices.len());
        if is_eagle && h_stride > 0 {
            let h_start = res.bonus_node_idx * h_stride;
            if hidden_rows.len() >= h_start + h_stride {
                eagle_hidden_cache
                    .insert(seq_id, hidden_rows[h_start..h_start + h_stride].to_vec());
            }
        }

        let emitted: Vec<u32> = res
            .accepted_tokens
            .into_iter()
            .chain(std::iter::once(res.bonus_token))
            .collect();
        if matches!(spec_cfg, SpeculativeConfig::Suffix { .. }) {
            suffix_drafter.ingest_tokens(&emitted);
        }

        let mut finished = false;
        let seq = &mut scheduler.running[0];
        for tok_id in emitted {
            seq.sampler.record_token(tok_id);
            if emit_token_async(seq, tok_id, None, out_tx, tok, eos_ids, metrics) {
                finished = true;
                break;
            }
        }
        return Some(if finished { Some(seq_id) } else { None });
    }

    let (draft_tokens, draft_probs): (Vec<u32>, Option<Vec<Vec<f32>>>) = match spec_cfg {
        SpeculativeConfig::None
        | SpeculativeConfig::Eagle { .. }
        | SpeculativeConfig::Suffix { .. } => return None,
        SpeculativeConfig::NGram {
            max_lookup,
            num_spec_tokens,
        } => {
            let k = (*num_spec_tokens).min(rem - 1);
            (propose_ngram_tokens(&context, *max_lookup, k), None)
        }
        SpeculativeConfig::Mtp { num_spec_tokens } => {
            let k = (*num_spec_tokens).min(rem - 1);
            (propose_ngram_tokens(&context, 6, k), None)
        }
        SpeculativeConfig::DraftModel { num_spec_tokens, .. } => {
            let k = (*num_spec_tokens).min(rem - 1);
            let Some(de) = draft_executor.as_deref_mut() else {
                return None;
            };
            let Some(dkv) = draft_kv_mgr.as_mut() else {
                return None;
            };
            let d_vocab = de.config().vocab_size;

            // Ensure draft KV covers up to context.len() - 1
            let needed_prefix = context.len() - 1;
            if dkv.get_sequence(seq_id).is_none() {
                if !dkv.can_allocate(context.len() + k + 2) {
                    return None;
                }
                let _ = dkv.allocate_sequence(seq_id, &context[..needed_prefix], None).ok()?;
                let mut slots = Vec::with_capacity(needed_prefix);
                for p in 0..needed_prefix {
                    slots.push(dkv.physical_slot(seq_id, p).ok()?);
                }
                let bt: Vec<i32> = dkv
                    .get_sequence(seq_id)?
                    .block_table
                    .iter()
                    .map(|&b| b as i32)
                    .collect();
                let batch = ForwardBatch {
                    total_tokens: needed_prefix,
                    input_ids: context[..needed_prefix].to_vec(),
                    positions: (0..needed_prefix as i32).collect(),
                    slot_mapping: slots,
                    num_prefill_tokens: needed_prefix,
                    prefill_seq_ids: vec![seq_id],
                    prefill_query_start_loc: vec![0, needed_prefix as i32],
                    prefill_seq_lens: vec![needed_prefix as i32],
                    prefill_block_tables: bt.clone(),
                    prefill_max_blocks: bt.len(),
                    last_token_indices: vec![needed_prefix.saturating_sub(1)],
                    ..Default::default()
                };
                de.forward_batch(&batch).ok()?;
            } else {
                let d_cur = dkv.get_sequence(seq_id)?.context_len;
                if needed_prefix > d_cur {
                    let sync_len = needed_prefix - d_cur;
                    let mut slots = Vec::with_capacity(sync_len);
                    let mut cows = Vec::new();
                    for p in d_cur..needed_prefix {
                        let (sl, cow) = dkv.append_slot(seq_id, Some(&context[..=p])).ok()?;
                        if let Some(c) = cow {
                            cows.push(c);
                        }
                        slots.push(sl);
                    }
                    let bt: Vec<i32> = dkv
                        .get_sequence(seq_id)?
                        .block_table
                        .iter()
                        .map(|&b| b as i32)
                        .collect();
                    let batch = ForwardBatch {
                        total_tokens: sync_len,
                        input_ids: context[d_cur..needed_prefix].to_vec(),
                        positions: (d_cur as i32..needed_prefix as i32).collect(),
                        slot_mapping: slots,
                        num_prefill_tokens: sync_len,
                        prefill_seq_ids: vec![seq_id],
                        prefill_query_start_loc: vec![0, sync_len as i32],
                        prefill_seq_lens: vec![needed_prefix as i32],
                        prefill_block_tables: bt.clone(),
                        prefill_max_blocks: bt.len(),
                        last_token_indices: vec![sync_len - 1],
                        cow_copies: cows,
                        ..Default::default()
                    };
                    de.forward_batch(&batch).ok()?;
                }
            }

            // Roll out k draft tokens from curr_tok
            let mut d_toks = Vec::with_capacity(k);
            let mut d_probs_all = if temperature > 0.0 {
                Some(Vec::with_capacity(k))
            } else {
                None
            };
            let mut cur = curr_tok;
            let mut running_ctx = context.clone();
            for _ in 0..k {
                let (slot, cow) = dkv.append_slot(seq_id, Some(&running_ctx)).ok()?;
                let st = dkv.get_sequence(seq_id)?;
                let pos = st.context_len - 1;
                let bt: Vec<i32> = st.block_table.iter().map(|&b| b as i32).collect();
                let batch = ForwardBatch {
                    total_tokens: 1,
                    input_ids: vec![cur],
                    positions: vec![pos as i32],
                    slot_mapping: vec![slot],
                    num_decode_seqs: 1,
                    decode_seq_ids: vec![seq_id],
                    decode_context_lens: vec![st.context_len as i32],
                    decode_block_tables: bt.clone(),
                    decode_max_blocks: bt.len(),
                    last_token_indices: vec![0],
                    cow_copies: cow.into_iter().collect(),
                    ..Default::default()
                };
                if temperature <= 0.0 {
                    let next = de.forward_batch_greedy(&batch).ok()?[0];
                    d_toks.push(next);
                    running_ctx.push(next);
                    cur = next;
                } else {
                    let row = de.forward_batch(&batch).ok()?;
                    let mut probs = vec![0.0f32; d_vocab];
                    let inv_t = 1.0 / temperature.max(1e-5);
                    let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for (j, &v) in row.iter().enumerate() {
                        let e = ((v * inv_t) - max_l * inv_t).exp();
                        probs[j] = e;
                        sum += e;
                    }
                    if sum > 0.0 {
                        for p in &mut probs {
                            *p /= sum;
                        }
                    }
                    let next = probs
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|(i, _)| i as u32)
                        .unwrap_or(0);
                    if let Some(ref mut dp) = d_probs_all {
                        dp.push(probs);
                    }
                    d_toks.push(next);
                    running_ctx.push(next);
                    cur = next;
                }
            }
            // Rewind draft speculative KV state back to needed_prefix so accepted tokens sync cleanly
            dkv.truncate_sequence(seq_id, needed_prefix);
            (d_toks, d_probs_all)
        }
    };

    if draft_tokens.is_empty() {
        return None;
    }

    let pre_ctx_len = scheduler.kv_mgr.get_sequence(seq_id)?.context_len;
    let mut verify_inputs = Vec::with_capacity(1 + draft_tokens.len());
    verify_inputs.push(curr_tok);
    verify_inputs.extend_from_slice(&draft_tokens);
    let len = verify_inputs.len();

    if !scheduler.kv_mgr.can_allocate(len + 1) {
        return None;
    }

    let mut positions = Vec::with_capacity(len);
    let mut slot_mapping = Vec::with_capacity(len);
    let mut cows = Vec::new();
    let mut running_toks = context.clone();
    for (idx, &tok_id) in verify_inputs.iter().enumerate() {
        if idx > 0 {
            running_toks.push(tok_id);
        }
        let Ok((sl, cow)) = scheduler.kv_mgr.append_slot(seq_id, Some(&running_toks)) else {
            scheduler.kv_mgr.truncate_sequence(seq_id, pre_ctx_len);
            return None;
        };
        if let Some(c) = cow {
            cows.push(c);
        }
        positions.push((pre_ctx_len + idx) as i32);
        slot_mapping.push(sl);
    }

    let st = scheduler.kv_mgr.get_sequence(seq_id)?;
    let bt: Vec<i32> = st.block_table.iter().map(|&b| b as i32).collect();
    let verify_batch = ForwardBatch {
        total_tokens: len,
        input_ids: verify_inputs,
        positions,
        slot_mapping,
        num_prefill_tokens: len,
        prefill_seq_ids: vec![seq_id],
        prefill_query_start_loc: vec![0, len as i32],
        prefill_seq_lens: vec![(pre_ctx_len + len) as i32],
        prefill_block_tables: bt.clone(),
        prefill_max_blocks: bt.len(),
        last_token_indices: (0..len).collect(),
        cow_copies: cows,
        ..Default::default()
    };

    let Ok(logits_rows) = executor.forward_batch(&verify_batch) else {
        scheduler.kv_mgr.truncate_sequence(seq_id, pre_ctx_len);
        return None;
    };

    let res = if temperature <= 0.0 {
        verify_draft_greedy(&logits_rows, vocab_size, &draft_tokens)
    } else {
        verify_draft_stochastic(
            &logits_rows,
            vocab_size,
            &draft_tokens,
            draft_probs.as_deref(),
            temperature,
            &mut scheduler.running[0].sampler.rng,
        )
    };

    // Keep KV slots for [curr_tok] + [accepted_drafts], freeing any rejected draft slots!
    scheduler
        .kv_mgr
        .truncate_sequence(seq_id, pre_ctx_len + 1 + res.accepted_drafts);
    if let Some(dkv) = draft_kv_mgr {
        dkv.truncate_sequence(seq_id, pre_ctx_len + 1 + res.accepted_drafts);
    }

    let mut finished = false;
    let seq = &mut scheduler.running[0];
    for tok_id in res.emitted_tokens {
        seq.sampler.record_token(tok_id);
        let stop = emit_token_async(
            seq,
            tok_id,
            None,
            out_tx,
            tok,
            eos_ids,
            metrics,
        );
        if stop {
            finished = true;
            break;
        }
    }
    Some(if finished { Some(seq_id) } else { None })
}

fn log_softmax_vec(logits: &[f32]) -> Vec<f32> {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = logits
        .iter()
        .map(|&v| (v - max_l).exp())
        .sum::<f32>()
        .max(1e-30)
        .ln()
        + max_l;
    logits.iter().map(|&v| v - lse).collect()
}

fn execute_beam_search_sequence(
    mut seq: ActiveSequence,
    scheduler: &mut ContinuousScheduler,
    executor: &mut dyn ModelExecutor,
    tok: &RinferTokenizer,
    eos_ids: &[u32],
    vocab_size: usize,
    metrics: &Arc<EngineMetrics>,
) {
    let width = seq.params.beam_width.max(2).min(16);
    let base_sid = seq.seq_id;
    let prompt_len = seq.prompt_tokens.len();

    if !scheduler.kv_mgr.can_allocate(prompt_len + seq.params.max_tokens) {
        let _ = seq.tx.send(StreamDelta {
            text: String::new(),
            token_id: None,
            finish_reason: Some("error: insufficient KV blocks for beam search".into()),
            prompt_tokens: prompt_len,
            completion_tokens: 0,
            ttft_ms: None,
            logprob: None,
        });
        return;
    }

    if scheduler
        .kv_mgr
        .allocate_sequence(base_sid, &seq.prompt_tokens, None)
        .is_err()
    {
        return;
    }

    let mut slots = Vec::with_capacity(prompt_len);
    for p in 0..prompt_len {
        let Ok(sl) = scheduler.kv_mgr.physical_slot(base_sid, p) else {
            scheduler.kv_mgr.free_sequence(base_sid);
            return;
        };
        slots.push(sl);
    }
    let bt: Vec<i32> = scheduler
        .kv_mgr
        .get_sequence(base_sid)
        .unwrap()
        .block_table
        .iter()
        .map(|&b| b as i32)
        .collect();
    let prefill_batch = ForwardBatch {
        total_tokens: prompt_len,
        input_ids: seq.prompt_tokens.clone(),
        positions: (0..prompt_len as i32).collect(),
        slot_mapping: slots,
        num_prefill_tokens: prompt_len,
        prefill_seq_ids: vec![base_sid],
        prefill_query_start_loc: vec![0, prompt_len as i32],
        prefill_seq_lens: vec![prompt_len as i32],
        prefill_block_tables: bt.clone(),
        prefill_max_blocks: bt.len(),
        last_token_indices: vec![prompt_len - 1],
        ..Default::default()
    };
    let Ok(first_logits) = executor.forward_batch(&prefill_batch) else {
        scheduler.kv_mgr.free_sequence(base_sid);
        return;
    };

    #[derive(Clone)]
    struct Beam {
        kv_sid: u64,
        tokens: Vec<u32>,
        score: f32,
        finished: bool,
    }

    let lps0 = log_softmax_vec(&first_logits[..vocab_size]);
    let mut ranked0: Vec<(u32, f32)> = lps0.into_iter().enumerate().map(|(i, v)| (i as u32, v)).collect();
    ranked0.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    ranked0.truncate(width);

    let mut next_beam_sid = base_sid * 1000 + 1;
    let mut active_beams: Vec<Beam> = Vec::with_capacity(width);
    let mut completed_beams: Vec<Beam> = Vec::new();
    for (idx, (t0, sc)) in ranked0.into_iter().enumerate() {
        let is_eos = eos_ids.contains(&t0) || seq.params.stop_token_ids.contains(&t0);
        if is_eos {
            completed_beams.push(Beam {
                kv_sid: 0,
                tokens: vec![t0],
                score: sc,
                finished: true,
            });
            continue;
        }
        let b_sid = if idx == 0 {
            base_sid
        } else {
            let s = next_beam_sid;
            next_beam_sid += 1;
            let _ = scheduler.kv_mgr.fork_sequence(base_sid, s);
            s
        };
        active_beams.push(Beam {
            kv_sid: b_sid,
            tokens: vec![t0],
            score: sc,
            finished: false,
        });
    }
    if active_beams.iter().all(|b| b.kv_sid != base_sid) {
        scheduler.kv_mgr.free_sequence(base_sid);
    }

    for _step in 1..seq.params.max_tokens {
        if active_beams.is_empty() || completed_beams.len() >= width {
            break;
        }
        let mut input_ids = Vec::with_capacity(active_beams.len());
        let mut positions = Vec::with_capacity(active_beams.len());
        let mut slot_mapping = Vec::with_capacity(active_beams.len());
        let mut decode_seq_ids = Vec::with_capacity(active_beams.len());
        let mut decode_context_lens = Vec::with_capacity(active_beams.len());
        let mut cows = Vec::new();
        let mut bt_rows = Vec::with_capacity(active_beams.len());
        let mut max_blks = 0usize;

        for b in &active_beams {
            let mut full_toks = seq.prompt_tokens.clone();
            full_toks.extend_from_slice(&b.tokens);
            let Ok((sl, cow)) = scheduler.kv_mgr.append_slot(b.kv_sid, Some(&full_toks)) else {
                break;
            };
            if let Some(c) = cow {
                cows.push(c);
            }
            let st = scheduler.kv_mgr.get_sequence(b.kv_sid).unwrap();
            decode_seq_ids.push(b.kv_sid);
            decode_context_lens.push(st.context_len as i32);
            input_ids.push(*b.tokens.last().unwrap());
            positions.push((st.context_len - 1) as i32);
            slot_mapping.push(sl);
            let row: Vec<i32> = st.block_table.iter().map(|&x| x as i32).collect();
            max_blks = max_blks.max(row.len());
            bt_rows.push(row);
        }
        if input_ids.len() != active_beams.len() {
            break;
        }
        let mut decode_bt = Vec::with_capacity(bt_rows.len() * max_blks);
        for mut row in bt_rows {
            row.resize(max_blks, 0);
            decode_bt.extend_from_slice(&row);
        }
        let nb = active_beams.len();
        let batch = ForwardBatch {
            total_tokens: nb,
            input_ids,
            positions,
            slot_mapping,
            num_decode_seqs: nb,
            decode_seq_ids,
            decode_context_lens,
            decode_block_tables: decode_bt,
            decode_max_blocks: max_blks,
            last_token_indices: (0..nb).collect(),
            cow_copies: cows,
            ..Default::default()
        };
        let Ok(logits_all) = executor.forward_batch(&batch) else {
            break;
        };

        // Collect top-B global candidates across active beams
        let mut candidates: Vec<(usize, u32, f32)> = Vec::with_capacity(nb * width);
        for (bi, b) in active_beams.iter().enumerate() {
            let lps = log_softmax_vec(&logits_all[bi * vocab_size..(bi + 1) * vocab_size]);
            let mut local: Vec<(u32, f32)> = lps.into_iter().enumerate().map(|(i, v)| (i as u32, v)).collect();
            if width < local.len() {
                local.select_nth_unstable_by(width, |x, y| {
                    y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal)
                });
                local.truncate(width);
            }
            for (tid, lp) in local {
                candidates.push((bi, tid, b.score + lp));
            }
        }
        candidates.sort_unstable_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(width);

        let mut next_active = Vec::with_capacity(width);
        let mut reused_parent = vec![false; active_beams.len()];
        for (bi, tid, new_score) in candidates {
            let is_eos = eos_ids.contains(&tid) || seq.params.stop_token_ids.contains(&tid);
            let mut new_toks = active_beams[bi].tokens.clone();
            if !is_eos {
                new_toks.push(tid);
            }
            if is_eos {
                completed_beams.push(Beam {
                    kv_sid: 0,
                    tokens: new_toks,
                    score: new_score,
                    finished: true,
                });
                continue;
            }
            let kv_sid = if !reused_parent[bi] {
                reused_parent[bi] = true;
                active_beams[bi].kv_sid
            } else {
                let s = next_beam_sid;
                next_beam_sid += 1;
                let _ = scheduler.kv_mgr.fork_sequence(active_beams[bi].kv_sid, s);
                s
            };
            next_active.push(Beam {
                kv_sid,
                tokens: new_toks,
                score: new_score,
                finished: false,
            });
        }
        for (bi, b) in active_beams.into_iter().enumerate() {
            if !reused_parent[bi] {
                scheduler.kv_mgr.free_sequence(b.kv_sid);
                executor.free_seq_state(b.kv_sid);
            }
        }
        active_beams = next_active;
    }

    for b in active_beams {
        scheduler.kv_mgr.free_sequence(b.kv_sid);
        executor.free_seq_state(b.kv_sid);
        if !b.finished {
            completed_beams.push(b);
        }
    }

    let best = completed_beams
        .into_iter()
        .max_by(|a, b| {
            let sa = a.score / (a.tokens.len().max(1) as f32).powf(0.6);
            let sb = b.score / (b.tokens.len().max(1) as f32).powf(0.6);
            sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(Beam {
            kv_sid: 0,
            tokens: Vec::new(),
            score: 0.0,
            finished: true,
        });

    let mut dec = StreamingDecoder::new(tok);
    for &t in &best.tokens {
        if emit_token_for_sequence(&mut seq, t, None, Some(&mut dec), tok, eos_ids, metrics) {
            return;
        }
    }
    let tail = seq.stop_matcher.flush();
    let _ = seq.tx.send(StreamDelta {
        text: tail,
        token_id: None,
        finish_reason: Some("stop".into()),
        prompt_tokens: prompt_len,
        completion_tokens: seq.generated_tokens.len(),
        ttft_ms: None,
        logprob: None,
    });
}
