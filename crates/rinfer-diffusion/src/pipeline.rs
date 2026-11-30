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
use rinfer_core::{ComputeBackend, DType, Result, RinferError};
use rinfer_models::{DiffusionPipeline, GeneratedImage, ImageGenRequest};
use std::path::Path;
use std::sync::Arc;

pub enum DenoiserModel {
    Flux(FluxTransformer),
    UNet(UNet2DConditionModel),
}

/// Unified Text-to-Image Diffusion Engine supporting FLUX.1 (Flow-Matching MMDiT)
/// and SD1.5/SDXL (UNet + CFG + Euler/DDIM/DPM++).
pub struct DiffusionEngine {
    pub backend: Arc<dyn ComputeBackend>,
    pub text_encoder: PromptTextEncoder,
    pub denoiser: DenoiserModel,
    pub vae: AutoencoderKlDecoder,
    pub scheduler_kind: SchedulerKind,
    pub vae_scale_factor: usize,
    pub offload_stages: bool,
}

impl DiffusionEngine {
    pub fn new_synthetic_flux(backend: Arc<dyn ComputeBackend>, dt: DType) -> Result<Self> {
        let flux_cfg = FluxConfig {
            in_channels: 16,
            hidden_size: 64,
            num_heads: 4,
            joint_attention_dim: 64,
            num_dual_blocks: 1,
            num_single_blocks: 0,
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
            text_encoder: PromptTextEncoder::from_synthetic(256, 64, 8, backend.as_ref(), dt)?,
            denoiser: DenoiserModel::Flux(FluxTransformer::from_synthetic(
                flux_cfg,
                backend.as_ref(),
                dt,
            )?),
            vae: AutoencoderKlDecoder::from_synthetic(vae_cfg, backend.as_ref(), dt)?,
            scheduler_kind: SchedulerKind::FlowMatchEuler,
            vae_scale_factor: 2,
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
            model_channels: 32,
            cross_attention_dim: 32,
            num_heads: 4,
            norm_num_groups: 8,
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
            text_encoder: PromptTextEncoder::from_synthetic(256, 32, 8, backend.as_ref(), dt)?,
            denoiser: DenoiserModel::UNet(UNet2DConditionModel::from_synthetic(
                unet_cfg,
                backend.as_ref(),
                dt,
            )?),
            vae: AutoencoderKlDecoder::from_synthetic(vae_cfg, backend.as_ref(), dt)?,
            scheduler_kind,
            vae_scale_factor: 2,
            offload_stages: false,
            backend,
        })
    }

    /// Loads a diffusers directory (`model_index.json` + `vae/` + `unet/` or `transformer/` + `text_encoder/`).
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
        let dt = DType::BF16;

        let parse_opt_json = |p: std::path::PathBuf| -> Option<serde_json::Value> {
            std::fs::read_to_string(p)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
        };

        // 1. VAE Decoder
        let vae_dir = dir.join("vae");
        let vae_source = rinfer_formats::WeightSource::open_safetensors_dir(&vae_dir)?;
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
        if let Some(vj) = parse_opt_json(vae_dir.join("config.json")) {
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
        let vae_scale_factor = 1usize << vae_cfg.block_out_channels.len().saturating_sub(1);
        let vae = AutoencoderKlDecoder::load(vae_cfg, &vae_source, backend.as_ref(), dt)?;

        // 2. Denoiser (FLUX Transformer or SD/SDXL UNet)
        let (denoiser, cond_dim) = if is_flux {
            let tr_dir = dir.join("transformer");
            let mut fcfg = FluxConfig::default();
            if let Some(tj) = parse_opt_json(tr_dir.join("config.json")) {
                fcfg = FluxConfig::from_json(&tj);
            }
            let cond_d = fcfg.joint_attention_dim;
            let tr_src = rinfer_formats::WeightSource::open_safetensors_dir(&tr_dir)?;
            (
                DenoiserModel::Flux(FluxTransformer::load(fcfg, &tr_src, backend.as_ref(), dt)?),
                cond_d,
            )
        } else {
            let unet_dir = dir.join("unet");
            let mut ucfg = UNetConfig::default();
            if let Some(uj) = parse_opt_json(unet_dir.join("config.json")) {
                ucfg = UNetConfig::from_json(&uj);
            }
            let cond_d = ucfg.cross_attention_dim;
            let unet_src = rinfer_formats::WeightSource::open_safetensors_dir(&unet_dir)?;
            (
                DenoiserModel::UNet(UNet2DConditionModel::load(ucfg, &unet_src, backend.as_ref(), dt)?),
                cond_d,
            )
        };

        // 3. Text Encoder
        let seq_len = if is_flux { 16 } else { 77 };
        let te_dir = if is_flux && dir.join("text_encoder_2").exists() {
            dir.join("text_encoder_2")
        } else {
            dir.join("text_encoder")
        };
        let text_encoder = if te_dir.exists() {
            match rinfer_formats::WeightSource::open_safetensors_dir(&te_dir)
                .and_then(|src| PromptTextEncoder::load(&src, seq_len, backend.as_ref(), dt))
            {
                Ok(te) => te,
                Err(_) => PromptTextEncoder::from_synthetic(256, cond_dim, seq_len, backend.as_ref(), dt)?,
            }
        } else {
            PromptTextEncoder::from_synthetic(256, cond_dim, seq_len, backend.as_ref(), dt)?
        };

        // 4. Scheduler
        let scheduler_kind = parse_opt_json(dir.join("scheduler").join("scheduler_config.json"))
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
            });

        Ok(Self {
            backend,
            text_encoder,
            denoiser,
            vae,
            scheduler_kind,
            vae_scale_factor,
            offload_stages,
        })
    }
}

impl DiffusionPipeline for DiffusionEngine {
    fn generate(&self, req: &ImageGenRequest) -> Result<Vec<GeneratedImage>> {
        let b = self.backend.as_ref();
        let lh = (req.height / self.vae_scale_factor).max(2);
        let lw = (req.width / self.vae_scale_factor).max(2);
        let lat_ch = self.vae.cfg.latent_channels;
        let lat_elems = req.n * lat_ch * lh * lw;

        let mut rng = match req.seed {
            Some(s) => ChaCha8Rng::seed_from_u64(s),
            None => ChaCha8Rng::from_rng(&mut rand::rng()),
        };

        // Box-Muller standard normal latents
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

        let txt_cond = self.text_encoder.encode_prompt(&req.prompt, b)?;
        let uncond = if req.guidance_scale > 1.0 && matches!(self.denoiser, DenoiserModel::UNet(_)) {
            Some(
                self.text_encoder
                    .encode_prompt(req.negative_prompt.as_deref().unwrap_or(""), b)?,
            )
        } else {
            None
        };

        let steps = req.steps.max(1);
        match (&self.denoiser, self.scheduler_kind) {
            (DenoiserModel::Flux(flux), _) => {
                let sched = FlowMatchEulerDiscreteScheduler::new(steps, 1.0);
                for (si, &sigma) in sched.sigmas[..steps].iter().enumerate() {
                    let pred = flux.forward(&latents, req.n, lh, lw, sigma, &txt_cond, b)?;
                    sched.step(&pred, si, &mut latents);
                }
            }
            (DenoiserModel::UNet(unet), SchedulerKind::EulerDiscrete) => {
                let sched = EulerDiscreteScheduler::new(steps);
                let init_sig = sched.init_noise_sigma();
                for v in &mut latents {
                    *v *= init_sig;
                }
                for (si, &ts) in sched.timesteps.iter().enumerate() {
                    let scaled = sched.scale_model_input(&latents, si);
                    let mut pred = unet.forward(&scaled, req.n, lh, lw, ts, &txt_cond, b)?;
                    if let Some(uc) = &uncond {
                        let pred_uc = unet.forward(&scaled, req.n, lh, lw, ts, uc, b)?;
                        for i in 0..pred.len() {
                            pred[i] = pred_uc[i] + req.guidance_scale * (pred[i] - pred_uc[i]);
                        }
                    }
                    sched.step(&pred, si, &mut latents);
                }
            }
            (DenoiserModel::UNet(unet), SchedulerKind::Ddim) => {
                let sched = DdimScheduler::new(steps);
                for (si, &ts) in sched.timesteps.iter().enumerate() {
                    let mut pred = unet.forward(&latents, req.n, lh, lw, ts as f32, &txt_cond, b)?;
                    if let Some(uc) = &uncond {
                        let pred_uc = unet.forward(&latents, req.n, lh, lw, ts as f32, uc, b)?;
                        for i in 0..pred.len() {
                            pred[i] = pred_uc[i] + req.guidance_scale * (pred[i] - pred_uc[i]);
                        }
                    }
                    sched.step(&pred, si, &mut latents);
                }
            }
            (DenoiserModel::UNet(unet), SchedulerKind::DpmSolverMultistep)
            | (DenoiserModel::UNet(unet), SchedulerKind::FlowMatchEuler) => {
                let mut sched = DpmSolverMultistepScheduler::new(steps);
                for (si, &ts) in sched.timesteps.clone().iter().enumerate() {
                    let mut pred = unet.forward(&latents, req.n, lh, lw, ts as f32, &txt_cond, b)?;
                    if let Some(uc) = &uncond {
                        let pred_uc = unet.forward(&latents, req.n, lh, lw, ts as f32, uc, b)?;
                        for i in 0..pred.len() {
                            pred[i] = pred_uc[i] + req.guidance_scale * (pred[i] - pred_uc[i]);
                        }
                    }
                    sched.step(&pred, si, &mut latents);
                }
            }
        }

        let pngs = self.vae.decode_to_png(&latents, req.n, lh, lw, b)?;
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
