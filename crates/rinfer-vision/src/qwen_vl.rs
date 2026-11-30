use crate::preprocess::{preprocess_image_patches, PreprocessedImage};
use rinfer_core::{
    ComputeBackend, DType, Result, RinferError, RopeConfig, RopeScaling, RopeStyle, Shape, Tensor,
};
use rinfer_formats::WeightSource;
use rinfer_models::EncodedVision;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct QwenVlVisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub out_hidden_size: usize,
    #[serde(default = "default_in_chans")]
    pub in_chans: usize,
    #[serde(default = "default_ps")]
    pub patch_size: usize,
    #[serde(default = "default_tps")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_merge")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub fullatt_block_indexes: Vec<usize>,
    #[serde(default = "default_win")]
    pub window_size: usize,
}

fn default_in_chans() -> usize { 3 }
fn default_ps() -> usize { 14 }
fn default_tps() -> usize { 2 }
fn default_merge() -> usize { 2 }
fn default_act() -> String { "silu".into() }
fn default_win() -> usize { 112 }

struct VitBlock {
    norm1_w: Tensor,
    norm1_b: Option<Tensor>,
    qkv_w: Tensor,
    qkv_b: Option<Tensor>,
    proj_w: Tensor,
    proj_b: Option<Tensor>,
    norm2_w: Tensor,
    norm2_b: Option<Tensor>,
    gate_up_w: Option<Tensor>,
    fc1_w: Option<Tensor>,
    fc1_b: Option<Tensor>,
    down_w: Tensor,
    down_b: Option<Tensor>,
}

/// Qwen2.5-VL & Qwen3-VL Vision Transformer encoder + Spatial Patch Merger.
pub struct QwenVlVisionEncoder {
    pub cfg: QwenVlVisionConfig,
    patch_embed_w: Tensor, // [hidden, patch_dim]
    patch_embed_b: Option<Tensor>,
    blocks: Vec<VitBlock>,
    merger_norm_w: Tensor,
    merger_norm_b: Option<Tensor>,
    merger_fc1_w: Tensor,
    merger_fc1_b: Option<Tensor>,
    merger_fc2_w: Tensor,
    merger_fc2_b: Option<Tensor>,
    compute_dtype: DType,
}

impl QwenVlVisionEncoder {
    pub fn load(
        cfg: QwenVlVisionConfig,
        source: &WeightSource,
        backend: &dyn ComputeBackend,
        compute_dtype: DType,
    ) -> Result<Self> {
        let vp = if source.contains("visual.patch_embed.proj.weight") {
            "visual"
        } else {
            "model.visual"
        };
        let raw_pe = source.load_tensor(&format!("{vp}.patch_embed.proj.weight"), backend)?;
        let patch_dim = cfg.in_chans * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
        let patch_embed_w = raw_pe.view_reshape(&[cfg.hidden_size, patch_dim])?;
        let patch_embed_b = if source.contains(&format!("{vp}.patch_embed.proj.bias")) {
            Some(source.load_tensor(&format!("{vp}.patch_embed.proj.bias"), backend)?)
        } else {
            None
        };

        let opt = |name: &str| -> Result<Option<Tensor>> {
            if source.contains(name) {
                Ok(Some(source.load_tensor(name, backend)?))
            } else {
                Ok(None)
            }
        };

        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let b = format!("{vp}.blocks.{i}");
            let norm1_w = source.load_tensor(&format!("{b}.norm1.weight"), backend)?;
            let norm1_b = opt(&format!("{b}.norm1.bias"))?;
            let qkv_w = source.load_tensor(&format!("{b}.attn.qkv.weight"), backend)?;
            let qkv_b = opt(&format!("{b}.attn.qkv.bias"))?;
            let proj_w = source.load_tensor(&format!("{b}.attn.proj.weight"), backend)?;
            let proj_b = opt(&format!("{b}.attn.proj.bias"))?;
            let norm2_w = source.load_tensor(&format!("{b}.norm2.weight"), backend)?;
            let norm2_b = opt(&format!("{b}.norm2.bias"))?;

            let (gate_up_w, fc1_w, fc1_b, down_w, down_b) =
                if source.contains(&format!("{b}.mlp.gate_proj.weight")) {
                    let g = source.load_tensor(&format!("{b}.mlp.gate_proj.weight"), backend)?;
                    let u = source.load_tensor(&format!("{b}.mlp.up_proj.weight"), backend)?;
                    let mut gb = backend.copy_to_host(&g)?;
                    gb.extend_from_slice(&backend.copy_to_host(&u)?);
                    let gu = backend.from_host_bytes(
                        &gb,
                        Shape::new(&[2 * cfg.intermediate_size, cfg.hidden_size])?,
                        g.dtype,
                    )?;
                    let dw = source.load_tensor(&format!("{b}.mlp.down_proj.weight"), backend)?;
                    (Some(gu), None, None, dw, None)
                } else {
                    let fc1 = source.load_tensor(&format!("{b}.mlp.linear_fc1.weight"), backend)?;
                    let fc1b = opt(&format!("{b}.mlp.linear_fc1.bias"))?;
                    let fc2 = source.load_tensor(&format!("{b}.mlp.linear_fc2.weight"), backend)?;
                    let fc2b = opt(&format!("{b}.mlp.linear_fc2.bias"))?;
                    (None, Some(fc1), fc1b, fc2, fc2b)
                };

            blocks.push(VitBlock {
                norm1_w,
                norm1_b,
                qkv_w,
                qkv_b,
                proj_w,
                proj_b,
                norm2_w,
                norm2_b,
                gate_up_w,
                fc1_w,
                fc1_b,
                down_w,
                down_b,
            });
        }

        let mp = format!("{vp}.merger");
        let merger_norm_w = source.load_tensor(&format!("{mp}.ln_q.weight"), backend)
            .or_else(|_| source.load_tensor(&format!("{mp}.norm.weight"), backend))?;
        let merger_norm_b = opt(&format!("{mp}.ln_q.bias"))?.or(opt(&format!("{mp}.norm.bias"))?);
        let merger_fc1_w = source.load_tensor(&format!("{mp}.mlp.0.weight"), backend)
            .or_else(|_| source.load_tensor(&format!("{mp}.linear_fc1.weight"), backend))?;
        let merger_fc1_b = opt(&format!("{mp}.mlp.0.bias"))?.or(opt(&format!("{mp}.linear_fc1.bias"))?);
        let merger_fc2_w = source.load_tensor(&format!("{mp}.mlp.2.weight"), backend)
            .or_else(|_| source.load_tensor(&format!("{mp}.linear_fc2.weight"), backend))?;
        let merger_fc2_b = opt(&format!("{mp}.mlp.2.bias"))?.or(opt(&format!("{mp}.linear_fc2.bias"))?);

        Ok(Self {
            cfg,
            patch_embed_w,
            patch_embed_b,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b,
            merger_fc2_w,
            merger_fc2_b,
            compute_dtype,
        })
    }

    pub fn from_synthetic(cfg: QwenVlVisionConfig, backend: &dyn ComputeBackend, dt: DType) -> Result<Self> {
        let patch_dim = cfg.in_chans * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
        let fill = |shape: &[usize], val: f32| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let f32_t = backend.from_host_bytes(
                bytemuck::cast_slice(&vec![val; n]),
                Shape::new(shape)?,
                DType::F32,
            )?;
            if dt == DType::F32 {
                Ok(f32_t)
            } else {
                let mut o = backend.alloc(Shape::new(shape)?, dt)?;
                backend.cast_dtype(&f32_t, &mut o)?;
                Ok(o)
            }
        };
        let mut blocks = Vec::new();
        for _ in 0..cfg.depth {
            blocks.push(VitBlock {
                norm1_w: fill(&[cfg.hidden_size], 1.0)?,
                norm1_b: None,
                qkv_w: fill(&[3 * cfg.hidden_size, cfg.hidden_size], 0.02)?,
                qkv_b: None,
                proj_w: fill(&[cfg.hidden_size, cfg.hidden_size], 0.02)?,
                proj_b: None,
                norm2_w: fill(&[cfg.hidden_size], 1.0)?,
                norm2_b: None,
                gate_up_w: Some(fill(&[2 * cfg.intermediate_size, cfg.hidden_size], 0.02)?),
                fc1_w: None,
                fc1_b: None,
                down_w: fill(&[cfg.hidden_size, cfg.intermediate_size], 0.02)?,
                down_b: None,
            });
        }
        let merge_dim = cfg.hidden_size * cfg.spatial_merge_size * cfg.spatial_merge_size;
        Ok(Self {
            patch_embed_w: fill(&[cfg.hidden_size, patch_dim], 0.02)?,
            patch_embed_b: None,
            blocks,
            merger_norm_w: fill(&[cfg.hidden_size], 1.0)?,
            merger_norm_b: None,
            merger_fc1_w: fill(&[merge_dim, merge_dim], 0.02)?,
            merger_fc1_b: None,
            merger_fc2_w: fill(&[cfg.out_hidden_size, merge_dim], 0.02)?,
            merger_fc2_b: None,
            cfg,
            compute_dtype: dt,
        })
    }

    pub fn forward_preprocessed(
        &self,
        prep: &PreprocessedImage,
        backend: &dyn ComputeBackend,
    ) -> Result<Vec<f32>> {
        let dt = self.compute_dtype;
        let [gt, gh, gw] = prep.grid_thw;
        let num_patches = gt * gh * gw;
        let patch_dim =
            self.cfg.in_chans * self.cfg.temporal_patch_size * self.cfg.patch_size * self.cfg.patch_size;
        let h = self.cfg.hidden_size;
        let hd = h / self.cfg.num_heads;

        backend.begin_step()?;
        let px_f32 = backend.from_host_bytes(
            bytemuck::cast_slice(&prep.pixels_f32),
            Shape::new(&[num_patches, patch_dim])?,
            DType::F32,
        )?;
        let mut px = backend.alloc(Shape::new(&[num_patches, patch_dim])?, dt)?;
        backend.cast_dtype(&px_f32, &mut px)?;

        let mut hidden = backend.alloc(Shape::new(&[num_patches, h])?, dt)?;
        backend.matmul(&px, &self.patch_embed_w, &mut hidden)?;
        if let Some(b) = &self.patch_embed_b {
            backend.add_bias_inplace(&mut hidden, b)?;
        }

        // Build 1D patch position sequence for 2D-like rotary encoding
        let pos_ids: Vec<i32> = (0..num_patches as i32).collect();
        let pos_t = backend.from_host_bytes(
            bytemuck::cast_slice(&pos_ids),
            Shape::new(&[num_patches])?,
            DType::I32,
        )?;
        let rope = RopeConfig {
            theta: 10000.0,
            rotary_dim: hd / 2,
            style: RopeStyle::NeoX,
            scaling: RopeScaling::None,
        };
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut norm = backend.alloc(Shape::new(&[num_patches, h])?, dt)?;
        let mut qkv = backend.alloc(Shape::new(&[num_patches, 3 * h])?, dt)?;
        let mut attn_proj = backend.alloc(Shape::new(&[num_patches, h])?, dt)?;

        for blk in &self.blocks {
            if blk.norm1_b.is_some() {
                backend.layer_norm(
                    &hidden,
                    Some(&blk.norm1_w),
                    blk.norm1_b.as_ref(),
                    1e-6,
                    &mut norm,
                )?;
            } else {
                backend.rmsnorm(&hidden, &blk.norm1_w, 1e-6, 0.0, &mut norm)?;
            }
            backend.matmul(&norm, &blk.qkv_w, &mut qkv)?;
            if let Some(qb) = &blk.qkv_b {
                backend.add_bias_inplace(&mut qkv, qb)?;
            }

            // Split Q, K, V from [N, 3H]
            backend.end_step_and_sync()?;
            let raw = backend.copy_to_host(&qkv)?;
            let row_b = 3 * h * dt.size_bytes();
            let hb = h * dt.size_bytes();
            let mut qb = Vec::with_capacity(num_patches * hb);
            let mut kb = Vec::with_capacity(num_patches * hb);
            let mut vb = Vec::with_capacity(num_patches * hb);
            for i in 0..num_patches {
                let r = &raw[i * row_b..(i + 1) * row_b];
                qb.extend_from_slice(&r[0..hb]);
                kb.extend_from_slice(&r[hb..2 * hb]);
                vb.extend_from_slice(&r[2 * hb..]);
            }
            let mut q = backend.from_host_bytes(&qb, Shape::new(&[num_patches, self.cfg.num_heads, hd])?, dt)?;
            let mut k = backend.from_host_bytes(&kb, Shape::new(&[num_patches, self.cfg.num_heads, hd])?, dt)?;
            let v = backend.from_host_bytes(&vb, Shape::new(&[num_patches, self.cfg.num_heads, hd])?, dt)?;
            backend.begin_step()?;

            backend.qk_norm_rope(&mut q, &mut k, None, None, &pos_t, &rope, 1e-6)?;

            let q4 = q.view_reshape(&[1, num_patches, self.cfg.num_heads, hd])?;
            let k4 = k.view_reshape(&[1, num_patches, self.cfg.num_heads, hd])?;
            let v4 = v.view_reshape(&[1, num_patches, self.cfg.num_heads, hd])?;
            let mut ao4 = backend.alloc(Shape::new(&[1, num_patches, self.cfg.num_heads, hd])?, dt)?;
            backend.full_attention(&q4, &k4, &v4, scale, false, &mut ao4)?;
            let ao2 = ao4.view_reshape(&[num_patches, h])?;
            backend.matmul(&ao2, &blk.proj_w, &mut attn_proj)?;
            if let Some(pb) = &blk.proj_b {
                backend.add_bias_inplace(&mut attn_proj, pb)?;
            }
            backend.add_inplace(&mut hidden, &attn_proj)?;

            // MLP
            if blk.norm2_b.is_some() {
                backend.layer_norm(
                    &hidden,
                    Some(&blk.norm2_w),
                    blk.norm2_b.as_ref(),
                    1e-6,
                    &mut norm,
                )?;
            } else {
                backend.rmsnorm(&hidden, &blk.norm2_w, 1e-6, 0.0, &mut norm)?;
            }
            if let Some(gu) = &blk.gate_up_w {
                let mut gu_out = backend.alloc(Shape::new(&[num_patches, 2 * self.cfg.intermediate_size])?, dt)?;
                let mut act = backend.alloc(Shape::new(&[num_patches, self.cfg.intermediate_size])?, dt)?;
                backend.matmul(&norm, gu, &mut gu_out)?;
                backend.silu_mul(&gu_out, &mut act)?;
                backend.matmul(&act, &blk.down_w, &mut attn_proj)?;
            } else if let Some(fc1) = &blk.fc1_w {
                let mut fc1_out = backend.alloc(Shape::new(&[num_patches, self.cfg.intermediate_size])?, dt)?;
                backend.matmul(&norm, fc1, &mut fc1_out)?;
                if let Some(b1) = &blk.fc1_b {
                    backend.add_bias_inplace(&mut fc1_out, b1)?;
                }
                backend.gelu_inplace(&mut fc1_out, true)?;
                backend.matmul(&fc1_out, &blk.down_w, &mut attn_proj)?;
                if let Some(b2) = &blk.down_b {
                    backend.add_bias_inplace(&mut attn_proj, b2)?;
                }
            }
            backend.add_inplace(&mut hidden, &attn_proj)?;
        }

        // Spatial Patch Merger: norm -> reshape [merged_tokens, merge^2 * hidden] -> fc1 -> gelu -> fc2
        let mut normed = backend.alloc(Shape::new(&[num_patches, h])?, dt)?;
        if self.merger_norm_b.is_some() {
            backend.layer_norm(
                &hidden,
                Some(&self.merger_norm_w),
                self.merger_norm_b.as_ref(),
                1e-6,
                &mut normed,
            )?;
        } else {
            backend.rmsnorm(&hidden, &self.merger_norm_w, 1e-6, 0.0, &mut normed)?;
        }

        let m2 = self.cfg.spatial_merge_size * self.cfg.spatial_merge_size;
        let merged_tokens = num_patches / m2;
        let merge_dim = h * m2;
        let merged = normed.view_reshape(&[merged_tokens, merge_dim])?;

        let mut fc1_out = backend.alloc(Shape::new(&[merged_tokens, merge_dim])?, dt)?;
        backend.matmul(&merged, &self.merger_fc1_w, &mut fc1_out)?;
        if let Some(b1) = &self.merger_fc1_b {
            backend.add_bias_inplace(&mut fc1_out, b1)?;
        }
        backend.gelu_inplace(&mut fc1_out, false)?;

        let mut out = backend.alloc(Shape::new(&[merged_tokens, self.cfg.out_hidden_size])?, dt)?;
        backend.matmul(&fc1_out, &self.merger_fc2_w, &mut out)?;
        if let Some(b2) = &self.merger_fc2_b {
            backend.add_bias_inplace(&mut out, b2)?;
        }

        let mut out_f32 = backend.alloc(Shape::new(&[merged_tokens, self.cfg.out_hidden_size])?, DType::F32)?;
        backend.cast_dtype(&out, &mut out_f32)?;
        backend.end_step_and_sync()?;

        let bytes = backend.copy_to_host(&out_f32)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }

    pub fn encode_single(&self, bytes: &[u8], backend: &dyn ComputeBackend) -> Result<(Vec<f32>, [usize; 3], u128)> {
        let prep = preprocess_image_patches(
            bytes,
            self.cfg.patch_size,
            self.cfg.temporal_patch_size,
            self.cfg.spatial_merge_size,
            56 * 56,
            512 * 512,
            [0.48145466, 0.4578275, 0.40821073],
            [0.26862954, 0.26130258, 0.27577711],
        )?;
        let emb = self.forward_preprocessed(&prep, backend)?;
        Ok((emb, prep.grid_thw, prep.mm_hash))
    }

    pub fn encode_batch_images(
        &self,
        images: &[Vec<u8>],
        backend: &dyn ComputeBackend,
    ) -> Result<EncodedVision> {
        let mut all_emb = Vec::new();
        let mut grids = Vec::with_capacity(images.len());
        let mut hashes = Vec::with_capacity(images.len());
        for img in images {
            let (e, g, h) = self.encode_single(img, backend)?;
            all_emb.extend_from_slice(&e);
            grids.push(g);
            hashes.push(h);
        }
        Ok(EncodedVision {
            embeddings_f32: all_emb,
            grid_thw: grids,
            mm_hashes: hashes,
        })
    }
}

/// Computes 3D M-RoPE `[3, total_len]` `(temporal, height, width)` positions for a prompt
/// containing visual placeholder spans (`image_token_id`) paired with `grid_thw` shapes.
pub fn build_mrope_positions(
    prompt_tokens: &[u32],
    image_token_id: u32,
    grid_thw: &[[usize; 3]],
    spatial_merge_size: usize,
) -> Vec<i32> {
    let n = prompt_tokens.len();
    let mut pt = Vec::with_capacity(n);
    let mut ph = Vec::with_capacity(n);
    let mut pw = Vec::with_capacity(n);

    let mut i = 0usize;
    let mut img_idx = 0usize;
    let mut cur_pos = 0i32;
    while i < n {
        if prompt_tokens[i] == image_token_id && img_idx < grid_thw.len() {
            let [gt, gh, gw] = grid_thw[img_idx];
            let mh = gh / spatial_merge_size.max(1);
            let mw = gw / spatial_merge_size.max(1);
            let span = gt * mh * mw;
            for t in 0..gt {
                for y in 0..mh {
                    for x in 0..mw {
                        if i < n && prompt_tokens[i] == image_token_id {
                            pt.push(cur_pos + t as i32);
                            ph.push(cur_pos + y as i32);
                            pw.push(cur_pos + x as i32);
                            i += 1;
                        }
                    }
                }
            }
            let max_dim = gt.max(mh).max(mw) as i32;
            cur_pos += max_dim.max(1);
            img_idx += 1;
            let _ = span;
        } else {
            pt.push(cur_pos);
            ph.push(cur_pos);
            pw.push(cur_pos);
            cur_pos += 1;
            i += 1;
        }
    }

    let mut out = Vec::with_capacity(3 * n);
    out.extend_from_slice(&pt);
    out.extend_from_slice(&ph);
    out.extend_from_slice(&pw);
    out
}

#[allow(dead_code)]
fn _unused(_e: RinferError) {}
