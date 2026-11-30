use crate::preprocess::preprocess_image_patches;
use rinfer_core::{read_f32_elem, write_f32_elem, ComputeBackend, DType, Result, Shape, Tensor};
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
    #[serde(default)]
    pub out_hidden_size: usize,
    #[serde(default)]
    pub avg_pool_kernel: usize,
    #[serde(default)]
    pub use_rms_projector: bool,
}

fn def_ps() -> usize { 14 }
fn def_img() -> usize { 384 }

struct SiglipBlock {
    ln1_w: Tensor,
    ln1_b: Tensor,
    q_w: Tensor,
    q_b: Option<Tensor>,
    k_w: Tensor,
    k_b: Option<Tensor>,
    v_w: Tensor,
    v_b: Option<Tensor>,
    o_w: Tensor,
    o_b: Option<Tensor>,
    ln2_w: Tensor,
    ln2_b: Tensor,
    fc1_w: Tensor,
    fc1_b: Option<Tensor>,
    fc2_w: Tensor,
    fc2_b: Option<Tensor>,
}

/// SigLIP / CLIP Vision Encoder + 2-layer MLP or Gemma 3/4 RMSNorm Multimodal Projector.
pub struct SiglipVisionEncoder {
    pub cfg: SiglipConfig,
    patch_w: Tensor,
    patch_b: Option<Tensor>,
    pos_embed: Tensor,
    blocks: Vec<SiglipBlock>,
    post_ln_w: Tensor,
    post_ln_b: Tensor,
    mm_soft_emb_norm_w: Option<Tensor>,
    proj_fc1_w: Tensor,
    proj_fc2_w: Option<Tensor>,
    compute_dtype: DType,
}

impl SiglipVisionEncoder {
    pub fn load(
        mut cfg: SiglipConfig,
        source: &WeightSource,
        backend: &dyn ComputeBackend,
        compute_dtype: DType,
    ) -> Result<Self> {
        let vp = if source.contains("vision_model.embeddings.patch_embedding.weight") {
            "vision_model"
        } else {
            "model.vision_model"
        };
        let opt = |name: &str| -> Result<Option<Tensor>> {
            if source.contains(name) {
                Ok(Some(source.load_tensor(name, backend)?))
            } else {
                Ok(None)
            }
        };
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;
        let patch_w = source
            .load_tensor(&format!("{vp}.embeddings.patch_embedding.weight"), backend)?
            .view_reshape(&[cfg.hidden_size, patch_dim])?;
        let patch_b = opt(&format!("{vp}.embeddings.patch_embedding.bias"))?;
        let pos_embed = source.load_tensor(&format!("{vp}.embeddings.position_embedding.weight"), backend)?;

        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("{vp}.encoder.layers.{i}");
            blocks.push(SiglipBlock {
                ln1_w: source.load_tensor(&format!("{p}.layer_norm1.weight"), backend)?,
                ln1_b: source.load_tensor(&format!("{p}.layer_norm1.bias"), backend)?,
                q_w: source.load_tensor(&format!("{p}.self_attn.q_proj.weight"), backend)?,
                q_b: opt(&format!("{p}.self_attn.q_proj.bias"))?,
                k_w: source.load_tensor(&format!("{p}.self_attn.k_proj.weight"), backend)?,
                k_b: opt(&format!("{p}.self_attn.k_proj.bias"))?,
                v_w: source.load_tensor(&format!("{p}.self_attn.v_proj.weight"), backend)?,
                v_b: opt(&format!("{p}.self_attn.v_proj.bias"))?,
                o_w: source.load_tensor(&format!("{p}.self_attn.out_proj.weight"), backend)?,
                o_b: opt(&format!("{p}.self_attn.out_proj.bias"))?,
                ln2_w: source.load_tensor(&format!("{p}.layer_norm2.weight"), backend)?,
                ln2_b: source.load_tensor(&format!("{p}.layer_norm2.bias"), backend)?,
                fc1_w: source.load_tensor(&format!("{p}.mlp.fc1.weight"), backend)?,
                fc1_b: opt(&format!("{p}.mlp.fc1.bias"))?,
                fc2_w: source.load_tensor(&format!("{p}.mlp.fc2.weight"), backend)?,
                fc2_b: opt(&format!("{p}.mlp.fc2.bias"))?,
            });
        }
        let post_ln_w = source.load_tensor(&format!("{vp}.post_layernorm.weight"), backend)?;
        let post_ln_b = source.load_tensor(&format!("{vp}.post_layernorm.bias"), backend)?;

        let gemma_proj_key = "multi_modal_projector.mm_input_projection_weight";
        let (mm_soft_emb_norm_w, proj_fc1_w, proj_fc2_w) = if source.contains(gemma_proj_key) {
            cfg.use_rms_projector = true;
            if cfg.avg_pool_kernel == 0 {
                cfg.avg_pool_kernel = 2;
            }
            let norm_w = opt("multi_modal_projector.mm_soft_emb_norm.weight")?;
            let raw_p = source.load_tensor(gemma_proj_key, backend)?;
            // Gemma stores mm_input_projection_weight as [vis_hidden, text_hidden]; transpose to [text_hidden, vis_hidden]
            let p_rows = raw_p.shape.dim(0)?;
            let p_cols = raw_p.shape.dim(1)?;
            let proj = if p_rows == cfg.hidden_size && p_cols == cfg.out_hidden_size && p_rows != p_cols {
                let bytes = backend.copy_to_host(&raw_p)?;
                let mut tr = vec![0u8; bytes.len()];
                for r in 0..p_rows {
                    for c in 0..p_cols {
                        write_f32_elem(
                            &mut tr,
                            c * p_rows + r,
                            raw_p.dtype,
                            read_f32_elem(&bytes, r * p_cols + c, raw_p.dtype),
                        );
                    }
                }
                backend.from_host_bytes(&tr, Shape::new(&[p_cols, p_rows])?, raw_p.dtype)?
            } else {
                raw_p
            };
            (norm_w, proj, None)
        } else {
            let fc1 = source
                .load_tensor("multi_modal_projector.linear_1.weight", backend)
                .or_else(|_| source.load_tensor("connector.modality_projection.proj.weight", backend))?;
            let fc2 = opt("multi_modal_projector.linear_2.weight")?;
            (None, fc1, fc2)
        };

        Ok(Self {
            cfg,
            patch_w,
            patch_b,
            pos_embed,
            blocks,
            post_ln_w,
            post_ln_b,
            mm_soft_emb_norm_w,
            proj_fc1_w,
            proj_fc2_w,
            compute_dtype,
        })
    }

    pub fn from_synthetic(cfg: SiglipConfig, backend: &dyn ComputeBackend, dt: DType) -> Result<Self> {
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;
        let num_patches = (cfg.image_size / cfg.patch_size) * (cfg.image_size / cfg.patch_size);
        let fill = |shape: &[usize], val: f32, salt: u64| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = if salt == 0 {
                vec![val; n]
            } else {
                let mut st = salt.wrapping_mul(6364136223846793005).wrapping_add(1) | 1;
                (0..n)
                    .map(|_| {
                        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let u = (((st >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
                        u * val * 2.0
                    })
                    .collect()
            };
            let f = backend.from_host_bytes(
                bytemuck::cast_slice(&vals),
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
        for bi in 0..cfg.num_hidden_layers {
            let b = (bi as u64 + 1) * 100;
            blocks.push(SiglipBlock {
                ln1_w: fill(&[cfg.hidden_size], 1.0, 0)?,
                ln1_b: fill(&[cfg.hidden_size], 0.0, 0)?,
                q_w: fill(&[cfg.hidden_size, cfg.hidden_size], 0.02, b + 1)?,
                q_b: None,
                k_w: fill(&[cfg.hidden_size, cfg.hidden_size], 0.02, b + 2)?,
                k_b: None,
                v_w: fill(&[cfg.hidden_size, cfg.hidden_size], 0.02, b + 3)?,
                v_b: None,
                o_w: fill(&[cfg.hidden_size, cfg.hidden_size], 0.02, b + 4)?,
                o_b: None,
                ln2_w: fill(&[cfg.hidden_size], 1.0, 0)?,
                ln2_b: fill(&[cfg.hidden_size], 0.0, 0)?,
                fc1_w: fill(&[cfg.intermediate_size, cfg.hidden_size], 0.02, b + 5)?,
                fc1_b: None,
                fc2_w: fill(&[cfg.hidden_size, cfg.intermediate_size], 0.02, b + 6)?,
                fc2_b: None,
            });
        }
        let (mm_soft_emb_norm_w, proj_fc1_w, proj_fc2_w) = if cfg.use_rms_projector {
            (
                Some(fill(&[cfg.hidden_size], 1.0, 0)?),
                fill(&[cfg.out_hidden_size, cfg.hidden_size], 0.02, 777)?,
                None,
            )
        } else {
            (
                None,
                fill(&[cfg.out_hidden_size, cfg.hidden_size], 0.02, 778)?,
                Some(fill(&[cfg.out_hidden_size, cfg.out_hidden_size], 0.02, 779)?),
            )
        };
        Ok(Self {
            patch_w: fill(&[cfg.hidden_size, patch_dim], 0.02, 11)?,
            patch_b: None,
            pos_embed: fill(&[num_patches, cfg.hidden_size], 0.01, 12)?,
            blocks,
            post_ln_w: fill(&[cfg.hidden_size], 1.0, 0)?,
            post_ln_b: fill(&[cfg.hidden_size], 0.0, 0)?,
            mm_soft_emb_norm_w,
            proj_fc1_w,
            proj_fc2_w,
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
            let gh = prep.grid_thw[1];
            let gw = prep.grid_thw[2];
            let n = gh * gw;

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
            if let Some(pb) = &self.patch_b {
                backend.add_bias_inplace(&mut x, pb)?;
            }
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
                if let Some(qb) = &blk.q_b {
                    backend.add_bias_inplace(&mut q, qb)?;
                }
                backend.matmul(&norm, &blk.k_w, &mut k)?;
                if let Some(kb) = &blk.k_b {
                    backend.add_bias_inplace(&mut k, kb)?;
                }
                backend.matmul(&norm, &blk.v_w, &mut v)?;
                if let Some(vb) = &blk.v_b {
                    backend.add_bias_inplace(&mut v, vb)?;
                }
                let q4 = q.view_reshape(&[1, n, self.cfg.num_attention_heads, hd])?;
                let k4 = k.view_reshape(&[1, n, self.cfg.num_attention_heads, hd])?;
                let v4 = v.view_reshape(&[1, n, self.cfg.num_attention_heads, hd])?;
                let mut ao4 = ao.view_reshape(&[1, n, self.cfg.num_attention_heads, hd])?;
                backend.full_attention(&q4, &k4, &v4, scale, false, &mut ao4)?;
                backend.matmul(&ao, &blk.o_w, &mut proj)?;
                if let Some(ob) = &blk.o_b {
                    backend.add_bias_inplace(&mut proj, ob)?;
                }
                backend.add_inplace(&mut x, &proj)?;

                backend.layer_norm(&x, Some(&blk.ln2_w), Some(&blk.ln2_b), 1e-6, &mut norm)?;
                backend.matmul(&norm, &blk.fc1_w, &mut fc1)?;
                if let Some(fb1) = &blk.fc1_b {
                    backend.add_bias_inplace(&mut fc1, fb1)?;
                }
                backend.gelu_inplace(&mut fc1, true)?;
                backend.matmul(&fc1, &blk.fc2_w, &mut proj)?;
                if let Some(fb2) = &blk.fc2_b {
                    backend.add_bias_inplace(&mut proj, fb2)?;
                }
                backend.add_inplace(&mut x, &proj)?;
            }

            backend.layer_norm(&x, Some(&self.post_ln_w), Some(&self.post_ln_b), 1e-6, &mut norm)?;

            // Optional 2D average pooling + RMSNorm + linear projection (Gemma 3 / Gemma 4)
            let k_pool = self.cfg.avg_pool_kernel;
            let (feat_in, out_tokens, out_gh, out_gw) = if k_pool > 1 && gh >= k_pool && gw >= k_pool && gh % k_pool == 0 && gw % k_pool == 0 {
                backend.end_step_and_sync()?;
                let raw = backend.copy_to_host(&norm)?;
                let oh = gh / k_pool;
                let ow = gw / k_pool;
                let on = oh * ow;
                let norm_div = 1.0f32 / ((k_pool * k_pool) as f32);
                let mut pooled = vec![0u8; on * h * dt.size_bytes()];
                for y in 0..oh {
                    for x_i in 0..ow {
                        for c in 0..h {
                            let mut sum = 0.0f32;
                            for dy in 0..k_pool {
                                for dx in 0..k_pool {
                                    let idx = ((y * k_pool + dy) * gw + (x_i * k_pool + dx)) * h + c;
                                    sum += read_f32_elem(&raw, idx, dt);
                                }
                            }
                            write_f32_elem(&mut pooled, (y * ow + x_i) * h + c, dt, sum * norm_div);
                        }
                    }
                }
                backend.begin_step()?;
                let t = backend.from_host_bytes(&pooled, Shape::new(&[on, h])?, dt)?;
                (t, on, oh, ow)
            } else {
                (norm.clone(), n, gh, gw)
            };

            let final_out = if self.cfg.use_rms_projector {
                let mut normed_in = backend.alloc(Shape::new(&[out_tokens, h])?, dt)?;
                if let Some(nw) = &self.mm_soft_emb_norm_w {
                    backend.rmsnorm(&feat_in, nw, 1e-6, 0.0, &mut normed_in)?;
                } else {
                    backend.copy_tensor(&feat_in, &mut normed_in)?;
                }
                let mut proj_o = backend.alloc(Shape::new(&[out_tokens, self.cfg.out_hidden_size])?, dt)?;
                backend.matmul(&normed_in, &self.proj_fc1_w, &mut proj_o)?;
                proj_o
            } else {
                let mut p1 = backend.alloc(Shape::new(&[out_tokens, self.cfg.out_hidden_size])?, dt)?;
                backend.matmul(&feat_in, &self.proj_fc1_w, &mut p1)?;
                if let Some(fc2) = &self.proj_fc2_w {
                    backend.gelu_inplace(&mut p1, false)?;
                    let mut p2 = backend.alloc(Shape::new(&[out_tokens, self.cfg.out_hidden_size])?, dt)?;
                    backend.matmul(&p1, fc2, &mut p2)?;
                    p2
                } else {
                    p1
                }
            };

            let mut f32_o = backend.alloc(Shape::new(&[out_tokens, self.cfg.out_hidden_size])?, DType::F32)?;
            backend.cast_dtype(&final_out, &mut f32_o)?;
            backend.end_step_and_sync()?;

            let bytes = backend.copy_to_host(&f32_o)?;
            let vec: Vec<f32> = bytemuck::cast_slice(&bytes).to_vec();
            all_emb.extend_from_slice(&vec);
            grids.push([1, out_gh, out_gw]);
            hashes.push(prep.mm_hash);
        }

        Ok(EncodedVision {
            embeddings_f32: all_emb,
            grid_thw: grids,
            mm_hashes: hashes,
        })
    }
}
