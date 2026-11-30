use crate::distributed::{
    ModelExecutor, MultiDeviceExecutor, ParallelConfig, SingleDeviceExecutor,
};
use crate::sampler::{sample_next_token, SamplerState, SamplingParams, StopStringMatcher};
use crate::scheduler::{ActiveSequence, ContinuousScheduler, MultimodalData, StreamDelta};
use crate::tokenizer::{ChatMessage, RinferTokenizer, StreamingDecoder};
use parking_lot::RwLock;
use rinfer_core::{DType, DeviceId, Result, RinferError};
use rinfer_formats::{resolve_model_path, ResolvedModel, WeightSource};
use rinfer_kv::KvStats;
use rinfer_models::{DiffusionPipeline, ModelConfig, VisionEncoder};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model: String,
    pub device: DeviceId,
    pub kv_dtype: DType,
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub gpu_memory_utilization: f32,
    pub max_kv_blocks: Option<usize>,
    pub enable_prefix_cache: bool,
    pub parallel: ParallelConfig,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model: String::new(),
            device: default_auto_device(),
            kv_dtype: DType::BF16,
            max_num_seqs: 64,
            max_num_batched_tokens: 2048,
            gpu_memory_utilization: 0.85,
            max_kv_blocks: None,
            enable_prefix_cache: true,
            parallel: ParallelConfig::default(),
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
        #[cfg(feature = "cuda")]
        {
            DeviceId::Cuda(0)
        }
        #[cfg(not(feature = "cuda"))]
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
    Tokens(Vec<u32>),
}

#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub prompt: PromptInput,
    pub images: Vec<Vec<u8>>,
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
    Shutdown,
}

#[derive(Clone)]
pub struct EngineHandle {
    pub model_name: String,
    pub model_config: Option<ModelConfig>,
    pub tokenizer: Option<Arc<RinferTokenizer>>,
    pub vision: Option<Arc<dyn VisionEncoder>>,
    pub diffusion: Option<Arc<dyn DiffusionPipeline>>,
    pub metrics: Arc<EngineMetrics>,
    cmd_tx: Option<mpsc::UnboundedSender<EngineCmd>>,
    next_seq_id: Arc<AtomicU64>,
}

impl EngineHandle {
    pub fn submit(
        &self,
        req: GenerateRequest,
    ) -> Result<mpsc::UnboundedReceiver<StreamDelta>> {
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

        // Optional VLM image encoding -> replace image_token_id placeholders or prepend visual embeds
        let multimodal = if !req.images.is_empty() {
            let vision = self.vision.as_ref().ok_or_else(|| {
                RinferError::Unsupported(
                    "images supplied in request, but no VisionEncoder is loaded for this model"
                        .into(),
                )
            })?;
            let cpu_tmp = rinfer_cpu::CpuBackend::new();
            let enc = vision.encode_images(&req.images, &cpu_tmp)?;
            let cfg = self.model_config.as_ref().unwrap();
            let h = cfg.hidden_size;
            let n_vis = enc.embeddings_f32.len() / h;
            let image_tok = cfg.image_token_id.unwrap_or(151655);

            // Expand prompt_tokens if image_tok placeholder appears, else prepend visual placeholders
            let mut expanded = Vec::with_capacity(prompt_tokens.len() + n_vis);
            if let Some(pos) = prompt_tokens.iter().position(|&t| t == image_tok) {
                expanded.extend_from_slice(&prompt_tokens[..pos]);
                expanded.extend(std::iter::repeat_n(image_tok, n_vis));
                expanded.extend_from_slice(&prompt_tokens[pos + 1..]);
            } else {
                expanded.extend(std::iter::repeat_n(image_tok, n_vis));
                expanded.extend_from_slice(&prompt_tokens);
            }
            prompt_tokens = expanded;

            // Build full prompt embeddings: scatter text embeddings + visual embeddings
            // For now we pass visual embeddings + token_ids for text via placeholder zero-merge
            // (or in Phase 3A VisionModel we build exact merged embeddings when embed_tokens is provided).
            let mut mm_hashes = vec![None; prompt_tokens.len().div_ceil(16)];
            if let Some(&h0) = enc.mm_hashes.first() {
                if !mm_hashes.is_empty() {
                    mm_hashes[0] = Some(h0);
                }
            }
            Some(Arc::new(MultimodalData {
                prompt_embeds_f32: enc.embeddings_f32,
                positions_3d: None,
                block_mm_hashes: mm_hashes,
            }))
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

    pub fn shutdown(&self) {
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.send(EngineCmd::Shutdown);
        }
    }
}

pub struct InferenceEngine {
    pub handle: EngineHandle,
    worker_thread: Option<std::thread::JoinHandle<()>>,
}

impl InferenceEngine {
    pub fn load(cfg: EngineConfig) -> Result<Self> {
        let resolved = resolve_model_path(&cfg.model)?;
        let source = WeightSource::open(&resolved)?;
        let model_cfg = match &resolved {
            ResolvedModel::SafetensorsDir(dir) => ModelConfig::from_hf_dir(dir, Some(&source))?,
            ResolvedModel::GgufFile(_) => match &source {
                WeightSource::Gguf { archive } => ModelConfig::from_gguf(archive)?,
                _ => unreachable!(),
            },
        };
        let tokenizer = Arc::new(RinferTokenizer::load(&resolved)?);

        let world = cfg.parallel.tp_size * cfg.parallel.pp_size;
        let executor: Box<dyn ModelExecutor> = if world <= 1 {
            Box::new(SingleDeviceExecutor::new(
                model_cfg.clone(),
                &source,
                cfg.device,
                cfg.kv_dtype,
                cfg.gpu_memory_utilization,
                cfg.max_kv_blocks,
            )?)
        } else {
            let mut par = cfg.parallel.clone();
            if par.devices.is_empty() {
                par.devices = vec![cfg.device];
            }
            Box::new(MultiDeviceExecutor::load_from_source(
                model_cfg.clone(),
                &source,
                &par,
                cfg.kv_dtype,
                cfg.gpu_memory_utilization,
                cfg.max_kv_blocks,
            )?)
        };

        Self::start_with_executor(cfg.model.clone(), executor, tokenizer, cfg, None, None)
    }

    pub fn start_with_executor(
        model_name: String,
        mut executor: Box<dyn ModelExecutor>,
        tokenizer: Arc<RinferTokenizer>,
        cfg: EngineConfig,
        vision: Option<Arc<dyn VisionEncoder>>,
        diffusion: Option<Arc<dyn DiffusionPipeline>>,
    ) -> Result<Self> {
        let model_cfg = executor.config().clone();
        let num_kv_blocks = executor.kv_pool().num_blocks;
        let block_size = executor.kv_pool().block_size;
        let vocab_size = model_cfg.vocab_size;
        let eos_ids = model_cfg.eos_token_ids.clone();

        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<EngineCmd>();
        let metrics = Arc::new(EngineMetrics::default());
        let metrics_bg = Arc::clone(&metrics);
        let tok_bg = Arc::clone(&tokenizer);

        let worker_thread = std::thread::Builder::new()
            .name("rinfer-engine-loop".into())
            .spawn(move || {
                let mut scheduler = ContinuousScheduler::new(
                    cfg.max_num_seqs,
                    cfg.max_num_batched_tokens,
                    num_kv_blocks,
                    block_size,
                    cfg.enable_prefix_cache,
                );
                let mut decoders: HashMap<u64, StreamingDecoder<'_>> = HashMap::new();

                loop {
                    // Drain any newly submitted requests without blocking if work is active
                    if scheduler.is_idle() {
                        match cmd_rx.blocking_recv() {
                            Some(EngineCmd::Submit(seq)) => {
                                decoders.insert(seq.seq_id, StreamingDecoder::new(&tok_bg));
                                scheduler.enqueue(seq);
                            }
                            Some(EngineCmd::Shutdown) | None => break,
                        }
                    }
                    while let Ok(cmd) = cmd_rx.try_recv() {
                        match cmd {
                            EngineCmd::Submit(seq) => {
                                decoders.insert(seq.seq_id, StreamingDecoder::new(&tok_bg));
                                scheduler.enqueue(seq);
                            }
                            EngineCmd::Shutdown => return,
                        }
                    }

                    let sched = {
                        let backend = Arc::clone(executor.primary_backend());
                        scheduler.schedule_step(backend.as_ref(), executor.kv_pool_mut())
                    };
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

                    let all_greedy = !step.output_seq_ids.is_empty()
                        && step.output_seq_ids.iter().all(|sid| {
                            scheduler
                                .running
                                .iter()
                                .find(|s| s.seq_id == *sid)
                                .map(|s| {
                                    s.params.temperature <= 0.0
                                        && (s.params.repetition_penalty - 1.0).abs() < 1e-6
                                        && s.params.frequency_penalty == 0.0
                                        && s.params.presence_penalty == 0.0
                                })
                                .unwrap_or(false)
                        });

                    let sampled_ids: Result<Vec<u32>> = if all_greedy {
                        executor.forward_batch_greedy(&step.batch)
                    } else {
                        executor.forward_batch(&step.batch).map(|logits| {
                            step.output_seq_ids
                                .iter()
                                .enumerate()
                                .map(|(out_i, sid)| {
                                    let row = &logits[out_i * vocab_size..(out_i + 1) * vocab_size];
                                    if let Some(seq) =
                                        scheduler.running.iter_mut().find(|s| s.seq_id == *sid)
                                    {
                                        sample_next_token(row, &seq.params, &mut seq.sampler)
                                    } else {
                                        0
                                    }
                                })
                                .collect()
                        })
                    };

                    let sampled_ids = match sampled_ids {
                        Ok(ids) => ids,
                        Err(e) => {
                            tracing::error!("forward_batch error: {e}");
                            for seq in scheduler.running.drain(..) {
                                let _ = seq.tx.send(StreamDelta {
                                    text: String::new(),
                                    token_id: None,
                                    finish_reason: Some(format!("error: {e}")),
                                    prompt_tokens: seq.prompt_tokens.len(),
                                    completion_tokens: seq.generated_tokens.len(),
                                    ttft_ms: None,
                                });
                                scheduler.kv_mgr.free_sequence(seq.seq_id);
                                decoders.remove(&seq.seq_id);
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

                    // Apply sampled next token for each sequence producing an output logit
                    let mut finished_ids = Vec::new();
                    for (out_i, sid) in step.output_seq_ids.iter().enumerate() {
                        let next_tok = sampled_ids[out_i];
                        let Some(seq) = scheduler.running.iter_mut().find(|s| s.seq_id == *sid)
                        else {
                            continue;
                        };
                        if all_greedy {
                            seq.sampler.record_token(next_tok);
                        }
                        let now = std::time::Instant::now();
                        let ttft_ms = if seq.first_token_at.is_none() {
                            seq.first_token_at = Some(now);
                            let ms = now.duration_since(seq.admitted_at).as_secs_f64() * 1000.0;
                            metrics_bg
                                .ttft_ms_sum_x1000
                                .fetch_add((ms * 1000.0) as u64, Ordering::Relaxed);
                            metrics_bg.ttft_count.fetch_add(1, Ordering::Relaxed);
                            Some(ms)
                        } else {
                            None
                        };

                        let hit_eos = eos_ids.contains(&next_tok)
                            || seq.params.stop_token_ids.contains(&next_tok);

                        if hit_eos {
                            let tail = seq.stop_matcher.flush();
                            let _ = seq.tx.send(StreamDelta {
                                text: tail,
                                token_id: Some(next_tok),
                                finish_reason: Some("stop".into()),
                                prompt_tokens: seq.prompt_tokens.len(),
                                completion_tokens: seq.generated_tokens.len(),
                                ttft_ms,
                            });
                            finished_ids.push(*sid);
                            continue;
                        }

                        seq.generated_tokens.push(next_tok);
                        metrics_bg
                            .generated_tokens_total
                            .fetch_add(1, Ordering::Relaxed);

                        let raw_piece = decoders
                            .get_mut(sid)
                            .and_then(|d| d.push(next_tok).ok())
                            .unwrap_or_default();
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
                            })
                            .is_ok();

                        if finish_reason.is_some() || !send_ok {
                            finished_ids.push(*sid);
                        }
                    }

                    for sid in finished_ids {
                        if let Some(pos) = scheduler.running.iter().position(|s| s.seq_id == sid) {
                            scheduler.running.remove(pos);
                        }
                        scheduler.kv_mgr.free_sequence(sid);
                        decoders.remove(&sid);
                    }
                    *metrics_bg.kv_stats.write() = scheduler.kv_mgr.stats();
                }
            })
            .map_err(|e| RinferError::BackendError(format!("spawn engine loop: {e}")))?;

        Ok(Self {
            handle: EngineHandle {
                model_name,
                model_config: Some(model_cfg),
                tokenizer: Some(tokenizer),
                vision,
                diffusion,
                metrics,
                cmd_tx: Some(cmd_tx),
                next_seq_id: Arc::new(AtomicU64::new(1)),
            },
            worker_thread: Some(worker_thread),
        })
    }

    /// Creates a handle wrapping only a Diffusion pipeline (for `rinfer image` or image-only serve).
    pub fn diffusion_only(model_name: String, diffusion: Arc<dyn DiffusionPipeline>) -> Self {
        Self {
            handle: EngineHandle {
                model_name,
                model_config: None,
                tokenizer: None,
                vision: None,
                diffusion: Some(diffusion),
                metrics: Arc::new(EngineMetrics::default()),
                cmd_tx: None,
                next_seq_id: Arc::new(AtomicU64::new(1)),
            },
            worker_thread: None,
        }
    }
}

impl Drop for InferenceEngine {
    fn drop(&mut self) {
        self.handle.shutdown();
        if let Some(h) = self.worker_thread.take() {
            let _ = h.join();
        }
    }
}
