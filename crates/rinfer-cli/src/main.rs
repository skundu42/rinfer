mod bench;
use clap::{Parser, Subcommand};
use rinfer_core::{tq3_k_row_bytes, tq3_v_row_bytes, DType, DeviceId, KvCacheMode, Result, RinferError};
use rinfer_diffusion::{DiffusionEngine, SchedulerKind};
use rinfer_engine::{
    default_auto_device, make_backend, ChatMessage, EngineConfig, EngineHandle, EngineRole,
    EngineTask, GenerateRequest, InferenceEngine, ParallelConfig, PrefillKvServer, PromptInput,
    SamplingParams, SpeculativeConfig,
};
use rinfer_formats::{resolve_model_path_with_download, ResolvedModel, WeightSource};
use rinfer_kv::{KvBlockPool, KvLayerSpec};
use rinfer_models::{
    classify_model, supported_families, ArchitectureFamily, DiffusionPipeline, ImageGenRequest,
    ModelConfig, PoolingType,
};
use rinfer_server::serve_http_with_dp;
use std::io::{self, BufRead, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "rinfer",
    version,
    about = "High-throughput unified AI inference engine for LLMs, VLMs, Audio, Embeddings, and Diffusion (Metal / CUDA / CPU)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run one-shot or interactive streaming inference
    Run {
        model: String,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long)]
        image: Vec<PathBuf>,
        #[arg(long)]
        audio: Vec<PathBuf>,
        #[arg(long)]
        video_frames: Vec<PathBuf>,
        #[arg(long)]
        system: Option<String>,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value = "bf16")]
        kv_dtype: String,
        #[arg(long, default_value_t = 1)]
        tp: usize,
        #[arg(long, default_value_t = 1)]
        pp: usize,
        #[arg(long)]
        devices: Option<String>,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        #[arg(long)]
        temp: Option<f32>,
        #[arg(long)]
        top_p: Option<f32>,
        #[arg(long)]
        top_k: Option<usize>,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, default_value_t = false)]
        no_think: bool,
        #[arg(long, default_value_t = false)]
        no_prefix_cache: bool,
        #[arg(long, default_value = "none")]
        speculative_method: String,
        #[arg(long)]
        speculative_model: Option<String>,
        #[arg(long, default_value_t = 4)]
        num_speculative_tokens: usize,
        #[arg(long, default_value_t = false)]
        download: bool,
        #[arg(long = "lora", value_name = "NAME=PATH")]
        lora: Vec<String>,
        #[arg(long, default_value_t = 1)]
        ep: usize,
        #[arg(long, default_value_t = 0)]
        node_rank: usize,
        #[arg(long, default_value_t = 1)]
        num_nodes: usize,
        #[arg(long)]
        master_addr: Option<String>,
        #[arg(long)]
        kv_offload_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 8.0)]
        kv_offload_max_gb: f64,
    },
    /// Start an OpenAI-compatible HTTP / SSE server
    Serve {
        #[arg(required_unless_present = "diffusion_model")]
        model: Option<String>,
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value_t = 64)]
        max_num_seqs: usize,
        #[arg(long, default_value_t = 2048)]
        max_batched_tokens: usize,
        #[arg(long, default_value_t = 0.85)]
        gpu_mem_util: f32,
        #[arg(long, default_value = "bf16")]
        kv_dtype: String,
        #[arg(long, default_value_t = 1)]
        tp: usize,
        #[arg(long, default_value_t = 1)]
        pp: usize,
        #[arg(long)]
        devices: Option<String>,
        #[arg(long)]
        diffusion_model: Option<String>,
        #[arg(long, default_value_t = false)]
        diffusion_offload: bool,
        #[arg(long, default_value_t = false)]
        no_prefix_cache: bool,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "none")]
        speculative_method: String,
        #[arg(long)]
        speculative_model: Option<String>,
        #[arg(long, default_value_t = 4)]
        num_speculative_tokens: usize,
        #[arg(long, default_value_t = false)]
        download: bool,
        #[arg(long = "lora", value_name = "NAME=PATH")]
        lora: Vec<String>,
        #[arg(long, default_value = "auto")]
        task: String,
        #[arg(long, default_value_t = 1)]
        ep: usize,
        #[arg(long, default_value_t = 1)]
        dp: usize,
        #[arg(long, default_value_t = 0)]
        node_rank: usize,
        #[arg(long, default_value_t = 1)]
        num_nodes: usize,
        #[arg(long)]
        master_addr: Option<String>,
        #[arg(long, default_value = "standalone")]
        role: String,
        #[arg(long)]
        disagg_addr: Option<String>,
        #[arg(long)]
        prefill_peer: Option<String>,
        #[arg(long)]
        kv_offload_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 8.0)]
        kv_offload_max_gb: f64,
    },
    /// Benchmark micro-kernels (--mode micro) or end-to-end TTFT/decode/concurrency (--mode sweep|e2e|all)
    Bench {
        model: Option<String>,
        #[arg(long, default_value = "sweep")]
        mode: String,
        #[arg(long, default_value_t = 256)]
        prompt_len: usize,
        #[arg(long, default_value_t = 64)]
        gen_len: usize,
        #[arg(long, default_value = "1,4")]
        concurrency: String,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value = "bf16")]
        kv_dtype: String,
        #[arg(long, default_value_t = 1)]
        tp: usize,
        #[arg(long, default_value_t = 1)]
        pp: usize,
        #[arg(long)]
        devices: Option<String>,
        #[arg(long, default_value_t = 1)]
        ep: usize,
        #[arg(long, default_value_t = 1)]
        dp: usize,
        #[arg(long, default_value = "none")]
        speculative_method: String,
        #[arg(long)]
        speculative_model: Option<String>,
        #[arg(long, default_value_t = 4)]
        num_speculative_tokens: usize,
        #[arg(long)]
        max_kv_blocks: Option<usize>,
        #[arg(long, default_value_t = 3)]
        trials: usize,
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        #[arg(long, default_value_t = 5)]
        micro_warmup: usize,
        #[arg(long, default_value_t = 50)]
        micro_iters: usize,
        #[arg(long, default_value_t = false)]
        download: bool,
    },
    /// Inspect model architecture, weights, quantization scheme, and memory footprint
    Inspect { model: String },
    /// List all supported 2026 LLM/VLM architecture families and quantization schemes
    Models,
    /// Generate images with a Diffusion / Flow-Matching pipeline (FLUX / SDXL / SD1.5)
    Image {
        model: String,
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        negative_prompt: Option<String>,
        #[arg(long, default_value = "512x512")]
        size: String,
        #[arg(long, default_value_t = 4)]
        steps: usize,
        #[arg(long, default_value_t = 3.5)]
        guidance: f32,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value_t = false)]
        offload: bool,
        #[arg(long, default_value = "auto")]
        scheduler: String,
        #[arg(long, default_value_t = 1)]
        n: usize,
        #[arg(short, long, default_value = "out.png")]
        output: PathBuf,
    },
    /// Compute embeddings for one or more text inputs using an encoder or decoder model
    Embed {
        model: String,
        #[arg(long = "input", required = true)]
        inputs: Vec<String>,
        #[arg(long)]
        pooling: Option<String>,
        #[arg(long)]
        dimensions: Option<usize>,
        #[arg(long, default_value_t = false)]
        no_normalize: bool,
        #[arg(long, default_value_t = false)]
        json: bool,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value_t = false)]
        download: bool,
    },
    /// Transcribe a WAV audio file using a loaded Whisper / multimodal audio model
    Transcribe {
        model: String,
        #[arg(long)]
        audio: PathBuf,
        #[arg(long)]
        language: Option<String>,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long, default_value_t = false)]
        json: bool,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value_t = false)]
        download: bool,
    },
}

fn parse_scheduler(s: &str) -> Result<Option<SchedulerKind>> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(None),
        "flowmatch" | "flow_match" | "flux" => Ok(Some(SchedulerKind::FlowMatchEuler)),
        "euler" => Ok(Some(SchedulerKind::EulerDiscrete)),
        "ddim" => Ok(Some(SchedulerKind::Ddim)),
        "dpm++" | "dpm" | "dpm_solver" => Ok(Some(SchedulerKind::DpmSolverMultistep)),
        other => Err(RinferError::InvalidArgument(format!(
            "unknown scheduler '{other}' (expected auto|flowmatch|euler|ddim|dpm++)"
        ))),
    }
}

fn parse_device(s: &str) -> Result<DeviceId> {
    let lower = s.to_ascii_lowercase();
    if lower == "auto" {
        return Ok(default_auto_device());
    }
    if lower == "cpu" {
        return Ok(DeviceId::Cpu);
    }
    if let Some(rest) = lower.strip_prefix("metal") {
        let idx = rest.strip_prefix(':').unwrap_or("0").parse().unwrap_or(0);
        return Ok(DeviceId::Metal(idx));
    }
    if let Some(rest) = lower.strip_prefix("cuda") {
        let idx = rest.strip_prefix(':').unwrap_or("0").parse().unwrap_or(0);
        return Ok(DeviceId::Cuda(idx));
    }
    Err(RinferError::InvalidArgument(format!(
        "unknown device '{s}' (expected auto|cpu|metal|cuda|cuda:N)"
    )))
}

fn parse_kv_dtype(s: &str) -> Result<(DType, KvCacheMode)> {
    match s.to_ascii_lowercase().as_str() {
        "bf16" | "bfloat16" => Ok((DType::BF16, KvCacheMode::Standard)),
        "f16" | "fp16" | "float16" => Ok((DType::F16, KvCacheMode::Standard)),
        "f32" | "fp32" | "float32" => Ok((DType::F32, KvCacheMode::Standard)),
        "fp8" | "f8e4m3" | "e4m3" => Ok((DType::F8E4M3, KvCacheMode::Standard)),
        "tq3" | "turboquant3" | "polarquant3" => Ok((DType::BF16, KvCacheMode::TurboQuant3)),
        other => Err(RinferError::InvalidArgument(format!(
            "unsupported kv-dtype '{other}' (expected bf16|f16|f32|fp8|tq3)"
        ))),
    }
}

fn parse_speculative(
    method: &str,
    model: Option<String>,
    num_tokens: usize,
) -> Result<SpeculativeConfig> {
    match method.to_ascii_lowercase().as_str() {
        "none" | "" => Ok(SpeculativeConfig::None),
        "ngram" => Ok(SpeculativeConfig::NGram {
            max_lookup: 5,
            num_spec_tokens: num_tokens.max(1),
        }),
        "suffix" => Ok(SpeculativeConfig::Suffix {
            max_depth: num_tokens.max(8),
            max_tree_nodes: 32,
            max_spec_factor: 2.0,
        }),
        other if other.starts_with("suffix:") => {
            let parts: Vec<&str> = method.split(':').collect();
            let depth = parts
                .get(1)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or_else(|| num_tokens.max(8));
            let nodes = parts
                .get(2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(32);
            Ok(SpeculativeConfig::Suffix {
                max_depth: depth.clamp(1, 32),
                max_tree_nodes: nodes.clamp(2, 128),
                max_spec_factor: 2.0,
            })
        }
        "mtp" => Ok(SpeculativeConfig::Mtp {
            num_spec_tokens: num_tokens.max(1),
        }),
        "draft" => {
            let m = model.ok_or_else(|| {
                RinferError::InvalidArgument(
                    "--speculative-model <MODEL> required with --speculative-method draft".into(),
                )
            })?;
            Ok(SpeculativeConfig::DraftModel {
                model: m,
                num_spec_tokens: num_tokens.max(1),
            })
        }
        "eagle" => {
            let m = model.ok_or_else(|| {
                RinferError::InvalidArgument(
                    "--speculative-model <PATH> required with --speculative-method eagle".into(),
                )
            })?;
            Ok(SpeculativeConfig::Eagle {
                model_path: m,
                depth: num_tokens.clamp(1, 8),
                top_k: 4,
                max_tree_nodes: 16,
            })
        }
        other if other.starts_with("eagle:") => {
            let parts: Vec<&str> = method.split(':').collect();
            let path = parts
                .get(1)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    RinferError::InvalidArgument(
                        "expected eagle:<path>[:<depth>:<topk>]".into(),
                    )
                })?
                .to_string();
            let depth = parts
                .get(2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or_else(|| num_tokens.clamp(1, 8));
            let top_k = parts
                .get(3)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4);
            Ok(SpeculativeConfig::Eagle {
                model_path: path,
                depth: depth.clamp(1, 8),
                top_k: top_k.max(1),
                max_tree_nodes: 16,
            })
        }
        other => Err(RinferError::InvalidArgument(format!(
            "unknown --speculative-method '{other}' (expected none|ngram|suffix|draft|mtp|eagle)"
        ))),
    }
}

fn build_parallel(
    device: DeviceId,
    tp: usize,
    pp: usize,
    ep: usize,
    node_rank: usize,
    num_nodes: usize,
    master_addr: Option<String>,
    devices_csv: Option<&str>,
) -> Result<ParallelConfig> {
    let world = tp * pp * ep.max(1);
    let devices = if let Some(csv) = devices_csv {
        csv.split(',')
            .map(|s| parse_device(s.trim()))
            .collect::<Result<Vec<_>>>()?
    } else {
        match device {
            DeviceId::Cuda(start) if world > 1 => {
                (0..world).map(|i| DeviceId::Cuda(start + i)).collect()
            }
            _ => vec![device],
        }
    };
    Ok(ParallelConfig {
        tp_size: tp,
        pp_size: pp,
        ep_size: ep.max(1),
        node_rank,
        num_nodes: num_nodes.max(1),
        master_addr,
        devices,
    })
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "rinfer=info,warn".into()),
        )
        .init();

    if let Err(e) = real_main().await {
        eprintln!("rinfer error: {e}");
        std::process::exit(1);
    }
}

async fn real_main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Inspect { model } => cmd_inspect(&model),
        Command::Models => cmd_models(),
        Command::Run {
            model,
            prompt,
            image,
            audio,
            video_frames,
            system,
            device,
            kv_dtype,
            tp,
            pp,
            devices,
            max_tokens,
            temp,
            top_p,
            top_k,
            seed,
            no_think,
            no_prefix_cache,
            speculative_method,
            speculative_model,
            num_speculative_tokens,
            download,
            lora,
            ep,
            node_rank,
            num_nodes,
            master_addr,
            kv_offload_dir,
            kv_offload_max_gb,
        } => {
            let dev = parse_device(&device)?;
            let (kv_dt, kv_mode) = parse_kv_dtype(&kv_dtype)?;
            let spec = parse_speculative(
                &speculative_method,
                speculative_model,
                num_speculative_tokens,
            )?;
            let eng_cfg = EngineConfig {
                model: model.clone(),
                device: dev,
                kv_dtype: kv_dt,
                kv_cache_mode: kv_mode,
                enable_prefix_cache: !no_prefix_cache,
                parallel: build_parallel(
                    dev,
                    tp,
                    pp,
                    ep,
                    node_rank,
                    num_nodes,
                    master_addr,
                    devices.as_deref(),
                )?,
                speculative: spec,
                auto_download: download,
                kv_offload_dir,
                kv_offload_max_gb,
                ..Default::default()
            };
            let t0 = Instant::now();
            let engine = InferenceEngine::load(eng_cfg)?;
            let mut active_lora_name = None;
            for spec_str in &lora {
                let (name, path) = spec_str.split_once('=').ok_or_else(|| {
                    RinferError::InvalidArgument(format!(
                        "invalid --lora '{spec_str}', expected NAME=PATH"
                    ))
                })?;
                engine
                    .handle
                    .load_lora_adapter(name.to_string(), std::path::Path::new(path))?;
                if active_lora_name.is_none() {
                    active_lora_name = Some(name.to_string());
                }
            }
            eprintln!(
                "Loaded '{}' on {} (tp={}, pp={}, kv={}) in {:.2}s",
                model,
                dev,
                tp,
                pp,
                kv_dt,
                t0.elapsed().as_secs_f64()
            );

            let mut imgs = Vec::new();
            for p in &image {
                imgs.push(std::fs::read(p)?);
            }
            let mut auds = Vec::new();
            for p in &audio {
                auds.push(std::fs::read(p)?);
            }
            let mut vids = Vec::new();
            if !video_frames.is_empty() {
                let mut frames = Vec::new();
                for p in &video_frames {
                    if p.is_dir() {
                        let mut paths: Vec<PathBuf> = std::fs::read_dir(p)?
                            .filter_map(|e| e.ok().map(|x| x.path()))
                            .filter(|x| x.is_file())
                            .collect();
                        paths.sort();
                        for fp in paths {
                            frames.push(std::fs::read(fp)?);
                        }
                    } else {
                        frames.push(std::fs::read(p)?);
                    }
                }
                if !frames.is_empty() {
                    vids.push(frames);
                }
            }

            let mcfg = engine.handle.model_config.as_ref().unwrap();
            let sampling = SamplingParams {
                temperature: temp.unwrap_or(mcfg.default_temperature),
                top_p: top_p.unwrap_or(mcfg.default_top_p),
                top_k: top_k.unwrap_or(mcfg.default_top_k),
                max_tokens,
                seed,
                lora_name: active_lora_name,
                ..Default::default()
            };

            if let Some(p_txt) = prompt {
                run_one_turn(
                    &engine.handle,
                    system.as_deref(),
                    &p_txt,
                    imgs,
                    auds,
                    vids,
                    sampling,
                    if no_think { Some(false) } else { None },
                )
                .await?;
            } else {
                // Interactive multi-turn REPL leveraging Automatic Prefix Caching across turns!
                eprintln!("Interactive chat ready. Commands: /image <path>, /exit");
                let mut history: Vec<ChatMessage> = Vec::new();
                if let Some(sys) = &system {
                    history.push(ChatMessage {
                        role: "system".into(),
                        content: sys.clone(),
                    });
                }
                let stdin = io::stdin();
                let mut pending_imgs: Vec<Vec<u8>> = imgs;
                let placeholder = image_placeholder(Some(mcfg));
                loop {
                    print!("\n> ");
                    io::stdout().flush()?;
                    let mut line = String::new();
                    if stdin.lock().read_line(&mut line)? == 0 {
                        break;
                    }
                    let line = line.trim();
                    if line.is_empty() {
                        continue;
                    }
                    if line == "/exit" || line == "/quit" {
                        break;
                    }
                    if let Some(img_path) = line.strip_prefix("/image ").map(|s| s.trim()) {
                        match std::fs::read(img_path) {
                            Ok(bytes) => {
                                pending_imgs.push(bytes);
                                eprintln!(
                                    "[attached '{img_path}' ({} image(s) queued for next turn)]",
                                    pending_imgs.len()
                                );
                            }
                            Err(e) => eprintln!("failed to read '{img_path}': {e}"),
                        }
                        continue;
                    }
                    let mut content = line.to_string();
                    if !pending_imgs.is_empty() && !has_image_placeholder(&content) {
                        let prefix: String = std::iter::repeat_n(placeholder, pending_imgs.len())
                            .collect::<Vec<_>>()
                            .join("");
                        content = format!("{prefix}{content}");
                    }
                    history.push(ChatMessage {
                        role: "user".into(),
                        content,
                    });
                    let turn_imgs = std::mem::take(&mut pending_imgs);
                    let mut rx = engine.handle.submit(GenerateRequest {
                        prompt: PromptInput::Chat {
                            messages: history.clone(),
                            enable_thinking: if no_think { Some(false) } else { None },
                        },
                        images: turn_imgs,
                        sampling: sampling.clone(),
                        ..Default::default()
                    })?;
                    let mut reply = String::new();
                    let t_start = Instant::now();
                    let mut ttft = None;
                    let mut c_toks = 0;
                    while let Some(d) = rx.recv().await {
                        if ttft.is_none() {
                            ttft = d.ttft_ms;
                        }
                        if !d.text.is_empty() {
                            print!("{}", d.text);
                            io::stdout().flush()?;
                            reply.push_str(&d.text);
                        }
                        c_toks = d.completion_tokens;
                        if d.finish_reason.is_some() {
                            break;
                        }
                    }
                    let elapsed = t_start.elapsed().as_secs_f64();
                    let tps = if elapsed > 0.0 {
                        c_toks as f64 / elapsed
                    } else {
                        0.0
                    };
                    eprintln!(
                        "\n[tokens={c_toks}, ttft={:.1}ms, speed={tps:.1} tok/s]",
                        ttft.unwrap_or(0.0)
                    );
                    history.push(ChatMessage {
                        role: "assistant".into(),
                        content: reply,
                    });
                }
            }
            Ok(())
        }
        Command::Serve {
            model,
            host,
            port,
            device,
            max_num_seqs,
            max_batched_tokens,
            gpu_mem_util,
            kv_dtype,
            tp,
            pp,
            devices,
            diffusion_model,
            diffusion_offload,
            no_prefix_cache,
            api_key,
            speculative_method,
            speculative_model,
            num_speculative_tokens,
            download,
            lora,
            task,
            ep,
            dp,
            node_rank,
            num_nodes,
            master_addr,
            role,
            disagg_addr,
            prefill_peer,
            kv_offload_dir,
            kv_offload_max_gb,
        } => {
            let dev = parse_device(&device)?;
            let (kv_dt, kv_mode) = parse_kv_dtype(&kv_dtype)?;
            let parsed_task = EngineTask::parse(&task)?;
            let parsed_role = EngineRole::parse(&role)?;
            let spec = parse_speculative(
                &speculative_method,
                speculative_model,
                num_speculative_tokens,
            )?;
            let dp_count = dp.max(1);
            let mut engines = Vec::with_capacity(dp_count);
            for dp_idx in 0..dp_count {
                let dp_dev = if let Some(ref csv) = devices {
                    let list: Vec<&str> = csv.split(',').map(|s| s.trim()).collect();
                    parse_device(list.get(dp_idx).copied().unwrap_or(list[0]))?
                } else {
                    dev
                };
                let engine = if let Some(ref m) = model {
                    let eng_cfg = EngineConfig {
                        model: m.clone(),
                        device: dp_dev,
                        kv_dtype: kv_dt,
                        kv_cache_mode: kv_mode,
                        max_num_seqs,
                        max_num_batched_tokens: max_batched_tokens,
                        gpu_memory_utilization: gpu_mem_util,
                        max_kv_blocks: None,
                        enable_prefix_cache: !no_prefix_cache,
                        parallel: build_parallel(
                            dp_dev,
                            tp,
                            pp,
                            ep,
                            node_rank,
                            num_nodes,
                            master_addr.clone(),
                            devices.as_deref(),
                        )?,
                        speculative: spec.clone(),
                        auto_download: download,
                        task: parsed_task,
                        kv_offload_dir: kv_offload_dir.clone(),
                        kv_offload_max_gb,
                        role: parsed_role,
                        disagg_addr: disagg_addr.clone(),
                        prefill_peer: prefill_peer.clone(),
                    };
                    let mut e = InferenceEngine::load(eng_cfg)?;
                    if let Some(ref d_spec) = diffusion_model {
                        let backend = make_backend(dp_dev)?;
                        let diff = Arc::new(DiffusionEngine::from_model_spec(
                            d_spec,
                            backend,
                            diffusion_offload,
                            None,
                        )?);
                        e.handle.diffusion = Some(diff);
                        e.handle.diffusion_model_name = Some(d_spec.clone());
                    }
                    e
                } else {
                    let d_spec = diffusion_model.clone().ok_or_else(|| {
                        RinferError::InvalidArgument(
                            "either <MODEL> or --diffusion-model must be supplied to `rinfer serve`".into(),
                        )
                    })?;
                    let backend = make_backend(dp_dev)?;
                    let diff = Arc::new(DiffusionEngine::from_model_spec(
                        &d_spec,
                        backend,
                        diffusion_offload,
                        None,
                    )?);
                    InferenceEngine::diffusion_only(d_spec, diff)
                };
                for spec_str in &lora {
                    let (name, path) = spec_str.split_once('=').ok_or_else(|| {
                        RinferError::InvalidArgument(format!(
                            "invalid --lora '{spec_str}', expected NAME=PATH"
                        ))
                    })?;
                    engine
                        .handle
                        .load_lora_adapter(name.to_string(), std::path::Path::new(path))?;
                }
                engines.push(engine);
            }
            if parsed_role == EngineRole::Prefill {
                if let Some(ref daddr) = disagg_addr {
                    let srv = PrefillKvServer::spawn(daddr, engines[0].handle.clone())?;
                    tracing::info!("disaggregated prefill KV server listening on {}", srv.addr);
                }
            }
            let handles: Vec<EngineHandle> = engines.iter().map(|e| e.handle.clone()).collect();
            let addr: SocketAddr = format!("{host}:{port}")
                .parse()
                .map_err(|e| RinferError::InvalidArgument(format!("bad addr: {e}")))?;
            serve_http_with_dp(handles, addr, api_key).await
        }
        Command::Bench {
            model,
            mode,
            prompt_len,
            gen_len,
            concurrency,
            device,
            kv_dtype,
            tp,
            pp,
            devices,
            ep,
            dp,
            speculative_method,
            speculative_model,
            num_speculative_tokens,
            max_kv_blocks,
            trials,
            warmup,
            micro_warmup,
            micro_iters,
            download,
        } => {
            let _ = dp;
            let dev = parse_device(&device)?;
            let (kv_dt, kv_mode) = parse_kv_dtype(&kv_dtype)?;
            if !mode.eq_ignore_ascii_case("sweep") {
                return bench::cmd_bench(
                    &mode,
                    model,
                    dev,
                    kv_dt,
                    kv_mode,
                    max_kv_blocks,
                    trials,
                    warmup,
                    micro_warmup,
                    micro_iters,
                    download,
                )
                .await;
            }
            let model = model.ok_or_else(|| {
                RinferError::InvalidArgument(
                    "<MODEL> is required for `rinfer bench` unless `--mode micro` is passed".into(),
                )
            })?;
            let spec = parse_speculative(
                &speculative_method,
                speculative_model,
                num_speculative_tokens,
            )?;
            let eng_cfg = EngineConfig {
                model: model.clone(),
                device: dev,
                kv_dtype: kv_dt,
                kv_cache_mode: kv_mode,
                enable_prefix_cache: false,
                parallel: build_parallel(dev, tp, pp, ep, 0, 1, None, devices.as_deref())?,
                speculative: spec,
                auto_download: download,
                ..Default::default()
            };
            let engine = InferenceEngine::load(eng_cfg)?;
            let concs: Vec<usize> = concurrency
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect();

            println!(
                "Benchmarking '{}' on {} (kv={}, tp={}, pp={}, prompt_len={}, gen_len={})",
                model, dev, kv_dt, tp, pp, prompt_len, gen_len
            );
            for conc in concs {
                let prompt_ids: Vec<u32> = (0..prompt_len).map(|i| 100 + (i as u32 % 500)).collect();
                let t0 = Instant::now();
                let mut tasks = Vec::with_capacity(conc);
                for _ in 0..conc {
                    let h = engine.handle.clone();
                    let pids = prompt_ids.clone();
                    tasks.push(tokio::spawn(async move {
                        let mut rx = h
                            .submit(GenerateRequest {
                                prompt: PromptInput::Tokens(pids),
                                images: Vec::new(),
                                sampling: SamplingParams {
                                    temperature: 0.0,
                                    max_tokens: gen_len,
                                    stop_token_ids: Vec::new(),
                                    ..Default::default()
                                },
                                ..Default::default()
                            })
                            .unwrap();
                        let mut ttft = 0.0;
                        let mut ctoks = 0;
                        while let Some(d) = rx.recv().await {
                            if ttft == 0.0 {
                                if let Some(ms) = d.ttft_ms {
                                    ttft = ms;
                                }
                            }
                            ctoks = d.completion_tokens;
                            if d.finish_reason.is_some() {
                                break;
                            }
                        }
                        (ttft, ctoks)
                    }));
                }
                let mut ttfts = Vec::new();
                let mut total_gen = 0usize;
                for t in tasks {
                    let (ttft, ct) = t.await.unwrap();
                    ttfts.push(ttft);
                    total_gen += ct;
                }
                let wall = t0.elapsed().as_secs_f64();
                let avg_ttft = ttfts.iter().sum::<f64>() / ttfts.len().max(1) as f64;
                let total_tps = total_gen as f64 / wall;
                let per_req_tps = total_tps / conc as f64;
                println!(
                    "  concurrency={conc:<2} | wall={wall:.2}s | avg_ttft={avg_ttft:.1}ms | total_gen={total_gen} toks | agg_decode={total_tps:.1} tok/s ({per_req_tps:.1} tok/s/req)"
                );
            }
            Ok(())
        }
        Command::Image {
            model,
            prompt,
            negative_prompt,
            size,
            steps,
            guidance,
            seed,
            device,
            offload,
            scheduler,
            n,
            output,
        } => {
            let dev = parse_device(&device)?;
            let backend = make_backend(dev)?;
            let sched_ovr = parse_scheduler(&scheduler)?;
            let (w, h) = size
                .split_once('x')
                .and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))
                .unwrap_or((512, 512));
            let diff = DiffusionEngine::from_model_spec(&model, backend, offload, sched_ovr)?;
            let t0 = Instant::now();
            let imgs = diff.generate(&ImageGenRequest {
                prompt,
                negative_prompt,
                width: w,
                height: h,
                steps,
                guidance_scale: guidance,
                seed,
                n: n.max(1),
            })?;
            let dt_s = t0.elapsed().as_secs_f64();
            if imgs.len() == 1 {
                std::fs::write(&output, &imgs[0].png_bytes)?;
                println!(
                    "Generated {}x{} image to {} in {:.2}s",
                    imgs[0].width,
                    imgs[0].height,
                    output.display(),
                    dt_s
                );
            } else {
                let stem = output
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("out");
                let parent = output.parent().unwrap_or_else(|| std::path::Path::new("."));
                for (idx, im) in imgs.iter().enumerate() {
                    let p = parent.join(format!("{stem}_{idx}.png"));
                    std::fs::write(&p, &im.png_bytes)?;
                    println!(
                        "Generated {}x{} image [{}/{}] to {} ({:.2}s total)",
                        im.width,
                        im.height,
                        idx + 1,
                        imgs.len(),
                        p.display(),
                        dt_s
                    );
                }
            }
            Ok(())
        }
        Command::Embed {
            model,
            inputs,
            pooling,
            dimensions,
            no_normalize,
            json,
            device,
            download,
        } => {
            let dev = parse_device(&device)?;
            let pooling_ty = match pooling.as_deref() {
                Some(p) => Some(PoolingType::parse(p)?),
                None => None,
            };
            let eng_cfg = EngineConfig {
                model,
                device: dev,
                enable_prefix_cache: false,
                auto_download: download,
                task: EngineTask::Embed,
                ..Default::default()
            };
            let engine = InferenceEngine::load(eng_cfg)?;
            let mut results = Vec::with_capacity(inputs.len());
            for (idx, txt) in inputs.iter().enumerate() {
                let (emb, toks) =
                    engine
                        .handle
                        .embed_text(txt, pooling_ty, !no_normalize, dimensions)?;
                results.push((idx, emb, toks));
            }
            if json {
                let data: Vec<serde_json::Value> = results
                    .iter()
                    .map(|(i, e, t)| {
                        serde_json::json!({
                            "index": i,
                            "dim": e.len(),
                            "tokens": t,
                            "embedding": e
                        })
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&data).unwrap_or_default());
            } else {
                for (i, e, t) in &results {
                    let preview: Vec<String> =
                        e.iter().take(6).map(|v| format!("{v:.5}")).collect();
                    println!(
                        "[{i}] tokens={t} dim={} head=[{}, ...]",
                        e.len(),
                        preview.join(", ")
                    );
                }
            }
            Ok(())
        }
        Command::Transcribe {
            model,
            audio,
            language,
            prompt,
            json,
            device,
            download,
        } => {
            let dev = parse_device(&device)?;
            let audio_bytes = std::fs::read(&audio)?;
            let eng_cfg = EngineConfig {
                model,
                device: dev,
                enable_prefix_cache: false,
                auto_download: download,
                ..Default::default()
            };
            let engine = InferenceEngine::load(eng_cfg)?;
            let lang_tag = language.as_deref().unwrap_or("en");
            let task_prompt = format!(
                "<|startoftranscript|><|{lang_tag}|><|transcribe|>{}",
                prompt.unwrap_or_default()
            );
            let mut rx = engine.handle.submit(GenerateRequest {
                prompt: PromptInput::RawText(task_prompt),
                images: Vec::new(),
                audios: vec![audio_bytes],
                videos: Vec::new(),
                sampling: SamplingParams {
                    temperature: 0.0,
                    max_tokens: 256,
                    ..Default::default()
                },
            })?;
            let mut text = String::new();
            while let Some(d) = rx.recv().await {
                text.push_str(&d.text);
                if d.finish_reason.is_some() {
                    break;
                }
            }
            if json {
                let obj = serde_json::json!({ "text": text, "language": lang_tag });
                println!("{}", serde_json::to_string_pretty(&obj).unwrap_or_default());
            } else {
                println!("{text}");
            }
            Ok(())
        }
    }
}

fn image_placeholder(cfg: Option<&ModelConfig>) -> &'static str {
    let Some(c) = cfg else {
        return "<image>";
    };
    match classify_model(&c.model_type, &c.architectures) {
        ArchitectureFamily::Qwen2
        | ArchitectureFamily::Qwen3
        | ArchitectureFamily::Qwen3Next => "<|vision_start|><|image_pad|><|vision_end|>",
        ArchitectureFamily::Gemma3 | ArchitectureFamily::Gemma4 => "<start_of_image>",
        _ => "<image>",
    }
}

fn has_image_placeholder(s: &str) -> bool {
    s.contains("<|image_pad|>") || s.contains("<start_of_image>") || s.contains("<image>")
}

async fn run_one_turn(
    handle: &EngineHandle,
    system: Option<&str>,
    prompt: &str,
    images: Vec<Vec<u8>>,
    audios: Vec<Vec<u8>>,
    videos: Vec<Vec<Vec<u8>>>,
    sampling: SamplingParams,
    enable_thinking: Option<bool>,
) -> Result<()> {
    let mut user_prompt = prompt.to_string();
    let vis_count = images.len() + videos.len();
    if vis_count > 0 && !has_image_placeholder(&user_prompt) {
        let ph = image_placeholder(handle.model_config.as_ref());
        let prefix: String = std::iter::repeat_n(ph, vis_count)
            .collect::<Vec<_>>()
            .join("");
        user_prompt = format!("{prefix}{user_prompt}");
    }
    let mut messages = Vec::new();
    if let Some(sys) = system {
        messages.push(ChatMessage {
            role: "system".into(),
            content: sys.into(),
        });
    }
    messages.push(ChatMessage {
        role: "user".into(),
        content: user_prompt,
    });
    let mut rx = handle.submit(GenerateRequest {
        prompt: PromptInput::Chat {
            messages,
            enable_thinking,
        },
        images,
        audios,
        videos,
        sampling,
    })?;

    let t0 = Instant::now();
    let mut ttft = None;
    let mut p_toks = 0;
    let mut c_toks = 0;
    while let Some(d) = rx.recv().await {
        if ttft.is_none() {
            ttft = d.ttft_ms;
        }
        if !d.text.is_empty() {
            print!("{}", d.text);
            io::stdout().flush()?;
        }
        p_toks = d.prompt_tokens;
        c_toks = d.completion_tokens;
        if d.finish_reason.is_some() {
            break;
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let decode_secs = (wall - ttft.unwrap_or(0.0) / 1000.0).max(1e-4);
    let decode_tps = if c_toks > 1 {
        (c_toks - 1) as f64 / decode_secs
    } else {
        c_toks as f64 / wall.max(1e-4)
    };
    println!(
        "\n\n--- prompt={p_toks} toks | generated={c_toks} toks | ttft={:.1}ms | decode={decode_tps:.1} tok/s | wall={wall:.2}s ---",
        ttft.unwrap_or(0.0)
    );
    Ok(())
}

fn cmd_models() -> Result<()> {
    let families = supported_families();
    println!(
        "Supported Model Families ({} families, 2026 vLLM-parity coverage):",
        families.len()
    );
    println!(
        "{:<28} {:<30} {:<30} {}",
        "Family", "Token Mixers", "Channel Mixers", "Key Features"
    );
    println!("{}", "-".repeat(120));
    for f in families {
        println!(
            "{:<28} {:<30} {:<30} {}",
            f.family.as_str(),
            f.token_mixers,
            f.channel_mixers,
            f.key_features
        );
    }
    println!();
    println!("Quantization Schemes: BF16, F16, F32, FP8 (E4M3), Q4_0, Q4_K, Q8_0, AWQ (INT4), GPTQ (INT4), MXFP4 (FP4 E2M1 + E8M0)");
    println!("Diffusion Pipelines:  FLUX.1 / FLUX-klein, SDXL, SD 1.5");
    Ok(())
}

fn cmd_inspect(model: &str) -> Result<()> {
    let resolved = resolve_model_path_with_download(model, false)?;
    let source = WeightSource::open(&resolved).ok();
    let cfg = match &resolved {
        ResolvedModel::SafetensorsDir(dir) => ModelConfig::from_hf_dir(dir, source.as_ref())?,
        ResolvedModel::GgufFile(_) => match source.as_ref() {
            Some(WeightSource::Gguf { archive }) => ModelConfig::from_gguf(archive)?,
            _ => {
                return Err(RinferError::FormatError(format!(
                    "could not open GGUF archive for '{model}'"
                )))
            }
        },
    };
    let (total_params, total_bytes, fmt_str) = match source.as_ref() {
        Some(WeightSource::Safetensors { archive, quant_cfg }) => {
            let p: usize = archive
                .tensors
                .values()
                .map(|i| i.shape.iter().product::<usize>())
                .sum();
            let b: usize = archive
                .tensors
                .values()
                .map(|i| i.byte_end - i.byte_start)
                .sum();
            let qm = quant_cfg
                .quant_method
                .as_deref()
                .unwrap_or("none (dense)");
            (Some(p), Some(b), format!("Safetensors (quant={qm})"))
        }
        Some(WeightSource::Gguf { archive }) => {
            let p: usize = archive
                .tensors
                .values()
                .map(|i| i.shape.iter().product::<usize>())
                .sum();
            let b: usize = archive.tensors.values().map(|i| i.byte_len).sum();
            (Some(p), Some(b), format!("GGUF v{}", archive.version))
        }
        None => (None, None, "HF Config-Only (no weight shards present)".to_string()),
    };

    let family = classify_model(&cfg.model_type, &cfg.architectures);
    println!("Model:         {model}");
    println!("Resolved Path: {}", resolved.root_dir().display());
    println!("Format:        {fmt_str}");
    println!("Family:        {}", family.as_str());
    println!("Architecture:  {} ({:?})", cfg.model_type, cfg.architectures);
    println!("Summary:       {}", cfg.summary());
    if let (Some(p), Some(b)) = (total_params, total_bytes) {
        println!("Parameters:    {:.2}M ({p})", p as f64 / 1e6);
        println!("Weight Size:   {:.2} MiB", b as f64 / (1024.0 * 1024.0));
    } else {
        println!("Parameters:    config-only (weights not downloaded)");
    }
    println!(
        "Layers/Heads:  {} layers | {} Q-heads | {} KV-heads | head_dim={} | hidden={} | inter={}",
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.hidden_size,
        cfg.intermediate_size
    );
    println!(
        "Features:      qk_norm={} | attn_bias={} | act={:?} | tied_emb={} | dtype={} | vocab={}",
        cfg.use_qk_norm,
        cfg.attention_bias,
        cfg.hidden_act,
        cfg.tie_word_embeddings,
        cfg.compute_dtype,
        cfg.vocab_size
    );
    let specs = cfg.kv_layer_specs(0, cfg.num_hidden_layers, 1);
    let kv_per_tok_bytes: usize = specs
        .iter()
        .map(|s| match s {
            KvLayerSpec::Standard {
                num_kv_heads,
                head_dim,
            } => 2 * num_kv_heads * head_dim * cfg.compute_dtype.size_bytes(),
            KvLayerSpec::TurboQuant3 {
                num_kv_heads,
                head_dim,
            } => num_kv_heads * (tq3_k_row_bytes(*head_dim) + tq3_v_row_bytes(*head_dim)),
            KvLayerSpec::MlaLatent {
                kv_lora_rank,
                qk_rope_head_dim,
            } => (kv_lora_rank + qk_rope_head_dim) * cfg.compute_dtype.size_bytes(),
            KvLayerSpec::SharedFrom(_) | KvLayerSpec::None => 0,
        })
        .sum();
    let rec_layers = specs.iter().filter(|s| matches!(s, KvLayerSpec::None)).count();
    let shared_kv_layers = specs
        .iter()
        .filter(|s| matches!(s, KvLayerSpec::SharedFrom(_)))
        .count();
    println!(
        "KV Cache/tok:  {:.1} KiB/tok ({}, {} recurrent, {} kv-shared) | {:.1} MiB per 1K ctx",
        kv_per_tok_bytes as f64 / 1024.0,
        cfg.compute_dtype,
        rec_layers,
        shared_kv_layers,
        (kv_per_tok_bytes * 1024) as f64 / (1024.0 * 1024.0)
    );
    let _ = KvBlockPool::estimate_num_blocks;
    Ok(())
}
