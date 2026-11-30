use crate::flux::{FluxConfig, FluxTransformer};
use crate::schedulers::{
    DdimScheduler, DpmSolverMultistepScheduler, EulerDiscreteScheduler,
    FlowMatchEulerDiscreteScheduler, SchedulerKind,
};
use crate::text_encoder::PromptTextEncoder;
use crate::unet::{UNet2DConditionModel, UNetConfig};
use crate::vae::{AutoencoderKlDecoder, VaeConfig};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rinfer_core::{ComputeBackend, DType, Result, RinferError, Shape, Tensor};
use rinfer_formats::{resolve_model_path, WeightSource};
use rinfer_models::{DiffusionPipeline, GeneratedImage, ImageGenRequest};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub enum DenoiserModel {
    Flux(FluxTransformer),
    UNet(UNet2DConditionModel),
}

struct ResidentPipeline {
    text_encoder: PromptTextEncoder,
    denoiser: DenoiserModel,
    vae: AutoencoderKlDecoder,
}

#[derive(Clone)]
struct OffloadedSpec {
    dir: PathBuf,
    is_flux: bool,
    vae_cfg: VaeConfig,
    flux_cfg: Option<FluxConfig>,
    unet_cfg: Option<UNetConfig>,
    cond_dim: usize,
    pooled_dim: usize,
    dt: DType,
}

enum PipelineStorage {
    Resident(Box<ResidentPipeline>),
    Offloaded(OffloadedSpec),
}

fn parse_opt_json(p: PathBuf) -> Option<serde_json::Value> {
    std::fs::read_to_string(p)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
}

fn parse_vae_cfg(dir: &Path, is_flux: bool) -> VaeConfig {
    let mut vae_cfg = if is_flux {
        VaeConfig {
            latent_channels: 16,
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            norm_num_groups: 32,
            scaling_factor: 0.3611,
            shift_factor: 0.1159,
        }
    } else {
        VaeConfig::default()
    };
    if let Some(vj) = parse_opt_json(dir.join("vae").join("config.json")) {
        if let Some(lc) = vj.get("latent_channels").and_then(|x| x.as_u64()) {
            vae_cfg.latent_channels = lc as usize;
        }
        if let Some(arr) = vj.get("block_out_channels").and_then(|x| x.as_array()) {
            let vec: Vec<usize> = arr.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect();
            if !vec.is_empty() {
                vae_cfg.block_out_channels = vec;
            }
        }
        if let Some(lp) = vj.get("layers_per_block").and_then(|x| x.as_u64()) {
            vae_cfg.layers_per_block = lp as usize;
        }
        if let Some(ng) = vj.get("norm_num_groups").and_then(|x| x.as_u64()) {
            vae_cfg.norm_num_groups = ng as usize;
        }
        if let Some(sf) = vj.get("scaling_factor").and_then(|x| x.as_f64()) {
            vae_cfg.scaling_factor = sf as f32;
        }
        if let Some(shf) = vj.get("shift_factor").and_then(|x| x.as_f64()) {
            vae_cfg.shift_factor = shf as f32;
        }
    }
    vae_cfg
}

fn detect_scheduler_kind(dir: &Path, is_flux: bool) -> SchedulerKind {
    parse_opt_json(dir.join("scheduler").join("scheduler_config.json"))
        .and_then(|s| s.get("_class_name").and_then(|v| v.as_str()).map(|x| x.to_string()))
        .map(|c| {
            if c.contains("FlowMatch") {
                SchedulerKind::FlowMatchEuler
            } else if c.contains("DDIM") {
                SchedulerKind::Ddim
            } else if c.contains("DPM") {
                SchedulerKind::DpmSolverMultistep
            } else {
                SchedulerKind::EulerDiscrete
            }
        })
        .unwrap_or(if is_flux {
            SchedulerKind::FlowMatchEuler
        } else {
            SchedulerKind::EulerDiscrete
        })
}

/// Unified Text-to-Image Diffusion Engine supporting FLUX.1 (Flow-Matching MMDiT),
/// SD1.5/SDXL (multi-resolution UNet + CFG + Euler/DDIM/DPM++), and sequential stage offloading.
pub struct DiffusionEngine {
    pub backend: Arc<dyn ComputeBackend>,
    storage: PipelineStorage,
    pub scheduler_kind: SchedulerKind,
    pub vae_scale_factor: usize,
    pub latent_channels: usize,
    pub offload_stages: bool,
}

impl DiffusionEngine {
    pub fn new_synthetic_flux(backend: Arc<dyn ComputeBackend>, dt: DType) -> Result<Self> {
        let flux_cfg = FluxConfig {
            in_channels: 16,
            patch_size: 2,
            hidden_size: 64,
            num_heads: 4,
            joint_attention_dim: 64,
            pooled_projection_dim: 64,
            guidance_embeds: true,
            num_dual_blocks: 1,
            num_single_blocks: 1,
            mlp_ratio: 2,
        };
        let vae_cfg = VaeConfig {
            latent_channels: 16,
            block_out_channels: vec![32, 64],
            layers_per_block: 1,
            norm_num_groups: 8,
            scaling_factor: 0.3611,
            shift_factor: 0.1159,
        };
        Ok(Self {
            storage: PipelineStorage::Resident(Box::new(ResidentPipeline {
                text_encoder: PromptTextEncoder::from_synthetic_flux(
                    256,
                    64,
                    64,
                    8,
                    backend.as_ref(),
                    dt,
                )?,
                denoiser: DenoiserModel::Flux(FluxTransformer::from_synthetic(
                    flux_cfg,
                    backend.as_ref(),
                    dt,
                )?),
                vae: AutoencoderKlDecoder::from_synthetic(vae_cfg.clone(), backend.as_ref(), dt)?,
            })),
            scheduler_kind: SchedulerKind::FlowMatchEuler,
            vae_scale_factor: 2,
            latent_channels: vae_cfg.latent_channels,
            offload_stages: false,
            backend,
        })
    }

    pub fn new_synthetic_sd(
        backend: Arc<dyn ComputeBackend>,
        dt: DType,
        scheduler_kind: SchedulerKind,
    ) -> Result<Self> {
        let unet_cfg = UNetConfig {
            in_channels: 4,
            block_out_channels: vec![16, 32],
            layers_per_block: 1,
            cross_attention_dim: 32,
            num_heads: 4,
            norm_num_groups: 8,
            addition_embed_dim: None,
        };
        let vae_cfg = VaeConfig {
            latent_channels: 4,
            block_out_channels: vec![32, 64],
            layers_per_block: 1,
            norm_num_groups: 8,
            scaling_factor: 0.18215,
            shift_factor: 0.0,
        };
        Ok(Self {
            storage: PipelineStorage::Resident(Box::new(ResidentPipeline {
                text_encoder: PromptTextEncoder::from_synthetic(256, 32, 8, backend.as_ref(), dt)?,
                denoiser: DenoiserModel::UNet(UNet2DConditionModel::from_synthetic(
                    unet_cfg,
                    backend.as_ref(),
                    dt,
                )?),
                vae: AutoencoderKlDecoder::from_synthetic(vae_cfg.clone(), backend.as_ref(), dt)?,
            })),
            scheduler_kind,
            vae_scale_factor: 2,
            latent_channels: vae_cfg.latent_channels,
            offload_stages: false,
            backend,
        })
    }

    /// Resolves `"synthetic-flux"`, `"synthetic-sd"`, a local path, or HF cache repo ID.
    pub fn from_model_spec(
        spec: &str,
        backend: Arc<dyn ComputeBackend>,
        offload_stages: bool,
        scheduler_override: Option<SchedulerKind>,
    ) -> Result<Self> {
        if spec == "synthetic-flux" {
            let mut eng = Self::new_synthetic_flux(backend, DType::F32)?;
            if let Some(s) = scheduler_override {
                eng.scheduler_kind = s;
            }
            return Ok(eng);
        }
        if spec == "synthetic-sd" {
            let mut eng = Self::new_synthetic_sd(
                backend,
                DType::F32,
                scheduler_override.unwrap_or(SchedulerKind::EulerDiscrete),
            )?;
            if let Some(s) = scheduler_override {
                eng.scheduler_kind = s;
            }
            return Ok(eng);
        }
        let dir = {
            let p = PathBuf::from(spec);
            if p.exists() {
                p
            } else {
                resolve_model_path(spec)?.root_dir().to_path_buf()
            }
        };
        let mut eng = Self::load_from_dir(&dir, backend, offload_stages)?;
        if let Some(s) = scheduler_override {
            eng.scheduler_kind = s;
        }
        Ok(eng)
    }

    /// Loads a diffusers directory (`model_index.json` + `vae/` + `unet/` or `transformer/` + `text_encoder/`).
    /// When `offload_stages == true`, defers loading each heavy stage inside `generate()` to fit tight VRAM.
    pub fn load_from_dir(
        dir: &Path,
        backend: Arc<dyn ComputeBackend>,
        offload_stages: bool,
    ) -> Result<Self> {
        let idx_path = dir.join("model_index.json");
        if !idx_path.exists() {
            return Err(RinferError::ConfigError(format!(
                "{} is missing model_index.json (not a diffusers pipeline directory)",
                dir.display()
            )));
        }
        let idx: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&idx_path)?)
            .map_err(|e| RinferError::ConfigError(format!("model_index.json: {e}")))?;
        let cls = idx
            .get("_class_name")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let is_flux = cls.contains("Flux") || dir.join("transformer").exists();
        let dt = DType::F32;

        let vae_cfg = parse_vae_cfg(dir, is_flux);
        let vae_scale_factor = 1usize << vae_cfg.block_out_channels.len().saturating_sub(1);
        let latent_channels = vae_cfg.latent_channels;
        let scheduler_kind = detect_scheduler_kind(dir, is_flux);

        let (flux_cfg, unet_cfg, cond_dim, pooled_dim) = if is_flux {
            let mut fcfg = FluxConfig::default();
            if let Some(tj) = parse_opt_json(dir.join("transformer").join("config.json")) {
                fcfg = FluxConfig::from_json(&tj);
            }
            let cd = fcfg.joint_attention_dim;
            let pd = fcfg.pooled_projection_dim;
            (Some(fcfg), None, cd, pd)
        } else {
            let mut ucfg = UNetConfig::default();
            if let Some(uj) = parse_opt_json(dir.join("unet").join("config.json")) {
                ucfg = UNetConfig::from_json(&uj);
            }
            let cd = ucfg.cross_attention_dim;
            let pd = ucfg.addition_embed_dim.unwrap_or(0);
            (None, Some(ucfg), cd, pd)
        };

        let spec = OffloadedSpec {
            dir: dir.to_path_buf(),
            is_flux,
            vae_cfg: vae_cfg.clone(),
            flux_cfg: flux_cfg.clone(),
            unet_cfg: unet_cfg.clone(),
            cond_dim,
            pooled_dim,
            dt,
        };

        if offload_stages {
            return Ok(Self {
                backend,
                storage: PipelineStorage::Offloaded(spec),
                scheduler_kind,
                vae_scale_factor,
                latent_channels,
                offload_stages: true,
            });
        }

        let text_encoder = PromptTextEncoder::load_from_pipeline_dir(
            dir,
            is_flux,
            cond_dim,
            pooled_dim,
            backend.as_ref(),
            dt,
        )?;
        let denoiser = load_denoiser(&spec, backend.as_ref())?;
        let vae_source = WeightSource::open_safetensors_dir(&dir.join("vae"))?;
        let vae = AutoencoderKlDecoder::load(vae_cfg, &vae_source, backend.as_ref(), dt)?;

        Ok(Self {
            backend,
            storage: PipelineStorage::Resident(Box::new(ResidentPipeline {
                text_encoder,
                denoiser,
                vae,
            })),
            scheduler_kind,
            vae_scale_factor,
            latent_channels,
            offload_stages: false,
        })
    }
}

fn load_denoiser(spec: &OffloadedSpec, b: &dyn ComputeBackend) -> Result<DenoiserModel> {
    if spec.is_flux {
        let fcfg = spec.flux_cfg.clone().unwrap_or_default();
        let tr_src = WeightSource::open_safetensors_dir(&spec.dir.join("transformer"))?;
        Ok(DenoiserModel::Flux(FluxTransformer::load(fcfg, &tr_src, b, spec.dt)?))
    } else {
        let ucfg = spec.unet_cfg.clone().unwrap_or_default();
        let unet_src = WeightSource::open_safetensors_dir(&spec.dir.join("unet"))?;
        Ok(DenoiserModel::UNet(UNet2DConditionModel::load(ucfg, &unet_src, b, spec.dt)?))
    }
}

fn run_denoiser_loop(
    denoiser: &DenoiserModel,
    scheduler_kind: SchedulerKind,
    req: &ImageGenRequest,
    lh: usize,
    lw: usize,
    txt_cond: &Tensor,
    pooled_cond: Option<&Tensor>,
    uncond: Option<&Tensor>,
    uncond_pooled: Option<&Tensor>,
    latents: &mut [f32],
    b: &dyn ComputeBackend,
) -> Result<()> {
    let steps = req.steps.max(1);
    match (denoiser, scheduler_kind) {
        (DenoiserModel::Flux(flux), _) => {
            let sched = FlowMatchEulerDiscreteScheduler::new(steps, 1.0);
            for (si, &sigma) in sched.sigmas[..steps].iter().enumerate() {
                let pred = flux.forward_with_guidance(
                    latents,
                    req.n,
                    lh,
                    lw,
                    sigma,
                    req.guidance_scale,
                    txt_cond,
                    pooled_cond,
                    b,
                )?;
                sched.step(&pred, si, latents);
            }
        }
        (DenoiserModel::UNet(unet), SchedulerKind::EulerDiscrete) => {
            let sched = EulerDiscreteScheduler::new(steps);
            let init_sig = sched.init_noise_sigma();
            for v in latents.iter_mut() {
                *v *= init_sig;
            }
            for (si, &ts) in sched.timesteps.iter().enumerate() {
                let scaled = sched.scale_model_input(latents, si);
                let mut pred = unet.forward_with_cond(&scaled, req.n, lh, lw, ts, txt_cond, pooled_cond, b)?;
                if let Some(uc) = uncond {
                    let pred_uc = unet.forward_with_cond(&scaled, req.n, lh, lw, ts, uc, uncond_pooled, b)?;
                    for i in 0..pred.len() {
                        pred[i] = pred_uc[i] + req.guidance_scale * (pred[i] - pred_uc[i]);
                    }
                }
                sched.step(&pred, si, latents);
            }
        }
        (DenoiserModel::UNet(unet), SchedulerKind::Ddim) => {
            let sched = DdimScheduler::new(steps);
            for (si, &ts) in sched.timesteps.iter().enumerate() {
                let mut pred = unet.forward_with_cond(latents, req.n, lh, lw, ts as f32, txt_cond, pooled_cond, b)?;
                if let Some(uc) = uncond {
                    let pred_uc = unet.forward_with_cond(latents, req.n, lh, lw, ts as f32, uc, uncond_pooled, b)?;
                    for i in 0..pred.len() {
                        pred[i] = pred_uc[i] + req.guidance_scale * (pred[i] - pred_uc[i]);
                    }
                }
                sched.step(&pred, si, latents);
            }
        }
        (DenoiserModel::UNet(unet), SchedulerKind::DpmSolverMultistep)
        | (DenoiserModel::UNet(unet), SchedulerKind::FlowMatchEuler) => {
            let mut sched = DpmSolverMultistepScheduler::new(steps);
            for (si, &ts) in sched.timesteps.clone().iter().enumerate() {
                let mut pred = unet.forward_with_cond(latents, req.n, lh, lw, ts as f32, txt_cond, pooled_cond, b)?;
                if let Some(uc) = uncond {
                    let pred_uc = unet.forward_with_cond(latents, req.n, lh, lw, ts as f32, uc, uncond_pooled, b)?;
                    for i in 0..pred.len() {
                        pred[i] = pred_uc[i] + req.guidance_scale * (pred[i] - pred_uc[i]);
                    }
                }
                sched.step(&pred, si, latents);
            }
        }
    }
    Ok(())
}

fn clone_to_host_snapshot(t: &Tensor, b: &dyn ComputeBackend) -> Result<(Vec<u8>, Shape, DType)> {
    Ok((b.copy_to_host(t)?, t.shape, t.dtype))
}

impl DiffusionPipeline for DiffusionEngine {
    fn generate(&self, req: &ImageGenRequest) -> Result<Vec<GeneratedImage>> {
        let b = self.backend.as_ref();
        let lh = ((req.height / self.vae_scale_factor).max(2) + 1) & !1;
        let lw = ((req.width / self.vae_scale_factor).max(2) + 1) & !1;
        let lat_elems = req.n * self.latent_channels * lh * lw;

        let mut rng = match req.seed {
            Some(s) => ChaCha8Rng::seed_from_u64(s),
            None => ChaCha8Rng::from_rng(&mut rand::rng()),
        };
        let mut latents = Vec::with_capacity(lat_elems);
        while latents.len() < lat_elems {
            let u1: f32 = rng.random::<f32>().clamp(1e-6, 1.0);
            let u2: f32 = rng.random::<f32>();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = std::f32::consts::TAU * u2;
            latents.push(r * theta.cos());
            if latents.len() < lat_elems {
                latents.push(r * theta.sin());
            }
        }

        let pngs = match &self.storage {
            PipelineStorage::Resident(res) => {
                let enc = res.text_encoder.encode_full(&req.prompt, b)?;
                let uncond_enc = if req.guidance_scale > 1.0
                    && matches!(res.denoiser, DenoiserModel::UNet(_))
                {
                    Some(
                        res.text_encoder
                            .encode_full(req.negative_prompt.as_deref().unwrap_or(""), b)?,
                    )
                } else {
                    None
                };
                run_denoiser_loop(
                    &res.denoiser,
                    self.scheduler_kind,
                    req,
                    lh,
                    lw,
                    &enc.seq_embeds,
                    enc.pooled_embeds.as_ref(),
                    uncond_enc.as_ref().map(|u| &u.seq_embeds),
                    uncond_enc.as_ref().and_then(|u| u.pooled_embeds.as_ref()),
                    &mut latents,
                    b,
                )?;
                res.vae.decode_to_png(&latents, req.n, lh, lw, b)?
            }
            PipelineStorage::Offloaded(spec) => {
                // Stage 1: Load Text Encoder -> Encode -> Drop
                let (seq_snap, pool_snap, u_seq_snap, u_pool_snap) = {
                    let te = PromptTextEncoder::load_from_pipeline_dir(
                        &spec.dir,
                        spec.is_flux,
                        spec.cond_dim,
                        spec.pooled_dim,
                        b,
                        spec.dt,
                    )?;
                    let enc = te.encode_full(&req.prompt, b)?;
                    let seq_s = clone_to_host_snapshot(&enc.seq_embeds, b)?;
                    let pool_s = match &enc.pooled_embeds {
                        Some(p) => Some(clone_to_host_snapshot(p, b)?),
                        None => None,
                    };
                    let (u_s, u_p) = if req.guidance_scale > 1.0 && !spec.is_flux {
                        let uenc = te.encode_full(req.negative_prompt.as_deref().unwrap_or(""), b)?;
                        let us = Some(clone_to_host_snapshot(&uenc.seq_embeds, b)?);
                        let up = match &uenc.pooled_embeds {
                            Some(p) => Some(clone_to_host_snapshot(p, b)?),
                            None => None,
                        };
                        (us, up)
                    } else {
                        (None, None)
                    };
                    (seq_s, pool_s, u_s, u_p)
                };

                // Stage 2: Load Denoiser -> Denoise -> Drop
                {
                    let denoiser = load_denoiser(spec, b)?;
                    let txt_cond = b.from_host_bytes(&seq_snap.0, seq_snap.1, seq_snap.2)?;
                    let pooled_cond = match &pool_snap {
                        Some((bytes, sh, dt)) => Some(b.from_host_bytes(bytes, *sh, *dt)?),
                        None => None,
                    };
                    let uncond = match &u_seq_snap {
                        Some((bytes, sh, dt)) => Some(b.from_host_bytes(bytes, *sh, *dt)?),
                        None => None,
                    };
                    let uncond_pooled = match &u_pool_snap {
                        Some((bytes, sh, dt)) => Some(b.from_host_bytes(bytes, *sh, *dt)?),
                        None => None,
                    };
                    run_denoiser_loop(
                        &denoiser,
                        self.scheduler_kind,
                        req,
                        lh,
                        lw,
                        &txt_cond,
                        pooled_cond.as_ref(),
                        uncond.as_ref(),
                        uncond_pooled.as_ref(),
                        &mut latents,
                        b,
                    )?;
                }

                // Stage 3: Load VAE -> Decode PNG -> Drop
                let vae_src = WeightSource::open_safetensors_dir(&spec.dir.join("vae"))?;
                let vae = AutoencoderKlDecoder::load(spec.vae_cfg.clone(), &vae_src, b, spec.dt)?;
                vae.decode_to_png(&latents, req.n, lh, lw, b)?
            }
        };

        let out_h = lh * self.vae_scale_factor;
        let out_w = lw * self.vae_scale_factor;
        Ok(pngs
            .into_iter()
            .map(|png_bytes| GeneratedImage {
                png_bytes,
                width: out_w,
                height: out_h,
            })
            .collect())
    }
}
