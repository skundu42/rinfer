use crate::preprocess::preprocess_image_patches;
use rinfer_core::{ComputeBackend, DType, Result, Shape, Tensor};
use rinfer_formats::WeightSource;
use rinfer_models::EncodedVision;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct SiglipConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    #[serde(default = "def_ps")]
    pub patch_size: usize,
    #[serde(default = "def_img")]
    pub image_size: usize,
    pub out_hidden_size: usize,
}

fn def_ps() -> usize { 14 }
fn def_img() -> usize { 384 }

struct SiglipBlock {
    ln1_w: Tensor,
    ln1_b: Tensor,
    q_w: Tensor,
    k_w: Tensor,
    v_w: Tensor,
    o_w: Tensor,
    ln2_w: Tensor,
    ln2_b: Tensor,
    fc1_w: Tensor,
    fc2_w: Tensor,
}

/// SigLIP / CLIP Vision Encoder + 2-layer MLP Multimodal Projector (SmolVLM / LLaVA / Gemma Vision).
pub struct SiglipVisionEncoder {
    pub cfg: SiglipConfig,
    patch_w: Tensor,
    pos_embed: Tensor,
    blocks: Vec<SiglipBlock>,
    post_ln_w: Tensor,
    post_ln_b: Tensor,
    proj_fc1_w: Tensor,
    proj_fc2_w: Tensor,
    compute_dtype: DType,
}

impl SiglipVisionEncoder {
    pub fn load(
        cfg: SiglipConfig,
        source: &WeightSource,
        backend: &dyn ComputeBackend,
        compute_dtype: DType,
    ) -> Result<Self> {
        let vp = if source.contains("vision_model.embeddings.patch_embedding.weight") {
            "vision_model"
        } else {
            "model.vision_model"
        };
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;
        let patch_w = source
            .load_tensor(&format!("{vp}.embeddings.patch_embedding.weight"), backend)?
            .view_reshape(&[cfg.hidden_size, patch_dim])?;
        let pos_embed = source.load_tensor(&format!("{vp}.embeddings.position_embedding.weight"), backend)?;

        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("{vp}.encoder.layers.{i}");
            blocks.push(SiglipBlock {
                ln1_w: source.load_tensor(&format!("{p}.layer_norm1.weight"), backend)?,
                ln1_b: source.load_tensor(&format!("{p}.layer_norm1.bias"), backend)?,
                q_w: source.load_tensor(&format!("{p}.self_attn.q_proj.weight"), backend)?,
                k_w: source.load_tensor(&format!("{p}.self_attn.k_proj.weight"), backend)?,
                v_w: source.load_tensor(&format!("{p}.self_attn.v_proj.weight"), backend)?,
                o_w: source.load_tensor(&format!("{p}.self_attn.out_proj.weight"), backend)?,
                ln2_w: source.load_tensor(&format!("{p}.layer_norm2.weight"), backend)?,
                ln2_b: source.load_tensor(&format!("{p}.layer_norm2.bias"), backend)?,
                fc1_w: source.load_tensor(&format!("{p}.mlp.fc1.weight"), backend)?,
                fc2_w: source.load_tensor(&format!("{p}.mlp.fc2.weight"), backend)?,
            });
        }
        let post_ln_w = source.load_tensor(&format!("{vp}.post_layernorm.weight"), backend)?;
        let post_ln_b = source.load_tensor(&format!("{vp}.post_layernorm.bias"), backend)?;
        let proj_fc1_w = source
            .load_tensor("multi_modal_projector.linear_1.weight", backend)
            .or_else(|_| source.load_tensor("connector.modality_projection.proj.weight", backend))?;
        let proj_fc2_w = source
            .load_tensor("multi_modal_projector.linear_2.weight", backend)
            .unwrap_or_else(|_| proj_fc1_w.clone());

        Ok(Self {
            cfg,
            patch_w,
            pos_embed,
            blocks,
            post_ln_w,
            post_ln_b,
            proj_fc1_w,
            proj_fc2_w,
            compute_dtype,
        })
    }

    pub fn from_synthetic(cfg: SiglipConfig, backend: &dyn ComputeBackend, dt: DType) -> Result<Self> {
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;
        let num_patches = (cfg.image_size / cfg.patch_size) * (cfg.image_size / cfg.patch_size);
        let fill = |shape: &[usize], val: f32| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let f = backend.from_host_bytes(
                bytemuck::cast_slice(&vec![val; n]),
                Shape::new(shape)?,
                DType::F32,
            )?;
            if dt == DType::F32 {
                Ok(f)
            } else {
                let mut o = backend.alloc(Shape::new(shape)?, dt)?;
                backend.cast_dtype(&f, &mut o)?;
                Ok(o)
            }
        };
        let mut blocks = Vec::new();
        for _ in 0..cfg.num_hidden_layers {
            blocks.push(SiglipBlock {
                ln1_w: fill(&[cfg.hidden_size], 1.0)?,
                ln1_b: fill(&[cfg.hidden_size], 0.0)?,
                q_w: fill(&[cfg.hidden_size, cfg.hidden_size], 0.02)?,
                k_w: fill(&[cfg.hidden_size, cfg.hidden_size], 0.02)?,
                v_w: fill(&[cfg.hidden_size, cfg.hidden_size], 0.02)?,
                o_w: fill(&[cfg.hidden_size, cfg.hidden_size], 0.02)?,
                ln2_w: fill(&[cfg.hidden_size], 1.0)?,
                ln2_b: fill(&[cfg.hidden_size], 0.0)?,
                fc1_w: fill(&[cfg.intermediate_size, cfg.hidden_size], 0.02)?,
                fc2_w: fill(&[cfg.hidden_size, cfg.intermediate_size], 0.02)?,
            });
        }
        Ok(Self {
            patch_w: fill(&[cfg.hidden_size, patch_dim], 0.02)?,
            pos_embed: fill(&[num_patches, cfg.hidden_size], 0.01)?,
            blocks,
            post_ln_w: fill(&[cfg.hidden_size], 1.0)?,
            post_ln_b: fill(&[cfg.hidden_size], 0.0)?,
            proj_fc1_w: fill(&[cfg.out_hidden_size, cfg.hidden_size], 0.02)?,
            proj_fc2_w: fill(&[cfg.out_hidden_size, cfg.out_hidden_size], 0.02)?,
            cfg,
            compute_dtype: dt,
        })
    }

    pub fn encode_batch_images(
        &self,
        images: &[Vec<u8>],
        backend: &dyn ComputeBackend,
    ) -> Result<EncodedVision> {
        let dt = self.compute_dtype;
        let h = self.cfg.hidden_size;
        let hd = h / self.cfg.num_attention_heads;
        let patch_dim = 3 * self.cfg.patch_size * self.cfg.patch_size;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut all_emb = Vec::new();
        let mut grids = Vec::new();
        let mut hashes = Vec::new();

        for img in images {
            let target_px = self.cfg.image_size * self.cfg.image_size;
            let prep = preprocess_image_patches(
                img,
                self.cfg.patch_size,
                1,
                1,
                target_px,
                target_px,
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
            )?;
            let n = prep.grid_thw[1] * prep.grid_thw[2];

            backend.begin_step()?;
            let px_f32 = backend.from_host_bytes(
                bytemuck::cast_slice(&prep.pixels_f32),
                Shape::new(&[n, patch_dim])?,
                DType::F32,
            )?;
            let mut px = backend.alloc(Shape::new(&[n, patch_dim])?, dt)?;
            backend.cast_dtype(&px_f32, &mut px)?;

            let mut x = backend.alloc(Shape::new(&[n, h])?, dt)?;
            backend.matmul(&px, &self.patch_w, &mut x)?;
            if self.pos_embed.shape.dim(0)? == n {
                backend.add_inplace(&mut x, &self.pos_embed)?;
            }

            let mut norm = backend.alloc(Shape::new(&[n, h])?, dt)?;
            let mut q = backend.alloc(Shape::new(&[n, h])?, dt)?;
            let mut k = backend.alloc(Shape::new(&[n, h])?, dt)?;
            let mut v = backend.alloc(Shape::new(&[n, h])?, dt)?;
            let ao = backend.alloc(Shape::new(&[n, h])?, dt)?;
            let mut proj = backend.alloc(Shape::new(&[n, h])?, dt)?;
            let mut fc1 = backend.alloc(Shape::new(&[n, self.cfg.intermediate_size])?, dt)?;

            for blk in &self.blocks {
                backend.layer_norm(&x, Some(&blk.ln1_w), Some(&blk.ln1_b), 1e-6, &mut norm)?;
                backend.matmul(&norm, &blk.q_w, &mut q)?;
                backend.matmul(&norm, &blk.k_w, &mut k)?;
                backend.matmul(&norm, &blk.v_w, &mut v)?;
                let q4 = q.view_reshape(&[1, n, self.cfg.num_attention_heads, hd])?;
                let k4 = k.view_reshape(&[1, n, self.cfg.num_attention_heads, hd])?;
                let v4 = v.view_reshape(&[1, n, self.cfg.num_attention_heads, hd])?;
                let mut ao4 = ao.view_reshape(&[1, n, self.cfg.num_attention_heads, hd])?;
                backend.full_attention(&q4, &k4, &v4, scale, false, &mut ao4)?;
                backend.matmul(&ao, &blk.o_w, &mut proj)?;
                backend.add_inplace(&mut x, &proj)?;

                backend.layer_norm(&x, Some(&blk.ln2_w), Some(&blk.ln2_b), 1e-6, &mut norm)?;
                backend.matmul(&norm, &blk.fc1_w, &mut fc1)?;
                backend.gelu_inplace(&mut fc1, true)?;
                backend.matmul(&fc1, &blk.fc2_w, &mut proj)?;
                backend.add_inplace(&mut x, &proj)?;
            }

            backend.layer_norm(&x, Some(&self.post_ln_w), Some(&self.post_ln_b), 1e-6, &mut norm)?;
            let mut p1 = backend.alloc(Shape::new(&[n, self.cfg.out_hidden_size])?, dt)?;
            backend.matmul(&norm, &self.proj_fc1_w, &mut p1)?;
            backend.gelu_inplace(&mut p1, false)?;
            let mut p2 = backend.alloc(Shape::new(&[n, self.cfg.out_hidden_size])?, dt)?;
            backend.matmul(&p1, &self.proj_fc2_w, &mut p2)?;

            let mut f32_o = backend.alloc(Shape::new(&[n, self.cfg.out_hidden_size])?, DType::F32)?;
            backend.cast_dtype(&p2, &mut f32_o)?;
            backend.end_step_and_sync()?;

            let bytes = backend.copy_to_host(&f32_o)?;
            let vec: Vec<f32> = bytemuck::cast_slice(&bytes).to_vec();
            all_emb.extend_from_slice(&vec);
            grids.push(prep.grid_thw);
            hashes.push(prep.mm_hash);
        }

        Ok(EncodedVision {
            embeddings_f32: all_emb,
            grid_thw: grids,
            mm_hashes: hashes,
        })
    }
}
