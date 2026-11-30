use crate::preprocess::{preprocess_image_patches, preprocess_video_patches, PreprocessedImage};
use rinfer_core::{
    read_f32_elem, write_f32_elem, ComputeBackend, DType, Result, RinferError, RopeConfig,
    RopeScaling, RopeStyle, Shape, Tensor,
};
use rinfer_formats::WeightSource;
use rinfer_models::EncodedVision;
use serde::Deserialize;
use std::collections::BTreeMap;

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
    pos_embed: Option<Tensor>, // optional [grid*grid, hidden] (Qwen3-VL / Qwen3.5)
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
        let pos_embed = if source.contains(&format!("{vp}.pos_embed.weight")) {
            Some(source.load_tensor(&format!("{vp}.pos_embed.weight"), backend)?)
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
            pos_embed,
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
            pos_embed: None,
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
        let merge = self.cfg.spatial_merge_size.max(1);

        // Compute optional bilinear-interpolated absolute 2D positional embedding on host
        let pos_emb_tensor = if let Some(pe) = &self.pos_embed {
            let pe_rows = pe.shape.dim(0)?;
            let src_side = (pe_rows as f64).sqrt().round() as usize;
            if src_side > 0 && src_side * src_side == pe_rows {
                let raw = backend.copy_to_host(pe)?;
                let mut pe_f32 = vec![0.0f32; pe_rows * h];
                for i in 0..pe_rows * h {
                    pe_f32[i] = read_f32_elem(&raw, i, pe.dtype);
                }
                let mut resized = vec![0.0f32; num_patches * h];
                let mh_blocks = (gh / merge).max(1);
                let mw_blocks = (gw / merge).max(1);
                let mut p_idx = 0usize;
                for _t in 0..gt {
                    for bh in 0..mh_blocks {
                        for bw in 0..mw_blocks {
                            for mh in 0..merge {
                                for mw in 0..merge {
                                    let py = bh * merge + mh;
                                    let px = bw * merge + mw;
                                    let fy = if gh > 1 {
                                        (py as f32) * ((src_side - 1) as f32) / ((gh - 1) as f32)
                                    } else {
                                        0.0
                                    };
                                    let fx = if gw > 1 {
                                        (px as f32) * ((src_side - 1) as f32) / ((gw - 1) as f32)
                                    } else {
                                        0.0
                                    };
                                    let y0 = (fy.floor() as usize).min(src_side - 1);
                                    let x0 = (fx.floor() as usize).min(src_side - 1);
                                    let y1 = (y0 + 1).min(src_side - 1);
                                    let x1 = (x0 + 1).min(src_side - 1);
                                    let wy = fy - y0 as f32;
                                    let wx = fx - x0 as f32;
                                    for c in 0..h {
                                        let v00 = pe_f32[(y0 * src_side + x0) * h + c];
                                        let v01 = pe_f32[(y0 * src_side + x1) * h + c];
                                        let v10 = pe_f32[(y1 * src_side + x0) * h + c];
                                        let v11 = pe_f32[(y1 * src_side + x1) * h + c];
                                        let top = v00 * (1.0 - wx) + v01 * wx;
                                        let bot = v10 * (1.0 - wx) + v11 * wx;
                                        resized[p_idx * h + c] = top * (1.0 - wy) + bot * wy;
                                    }
                                    p_idx += 1;
                                }
                            }
                        }
                    }
                }
                let mut out_bytes = vec![0u8; num_patches * h * dt.size_bytes()];
                for (i, &v) in resized.iter().enumerate() {
                    write_f32_elem(&mut out_bytes, i, dt, v);
                }
                Some(backend.from_host_bytes(
                    &out_bytes,
                    Shape::new(&[num_patches, h])?,
                    dt,
                )?)
            } else {
                None
            }
        } else {
            None
        };

        // 2D Vision RoPE positions [3, num_patches]: row0=0, row1=y, row2=x
        let pos_2d_i32 = build_2d_vision_positions(prep.grid_thw, merge);
        // Optional Spatial Window Attention partition for non-fullatt blocks
        let win_p = if self.cfg.window_size > 0 && self.cfg.patch_size > 0 {
            (self.cfg.window_size / self.cfg.patch_size).max(merge)
        } else {
            0
        };
        let win_plan = if !self.cfg.fullatt_block_indexes.is_empty() && win_p > 0 && (gh > win_p || gw > win_p) {
            let (gather_idx, inv_idx, ranges) = build_window_partition(prep.grid_thw, merge, win_p);
            let gather_t = backend.from_host_bytes(
                bytemuck::cast_slice(&gather_idx),
                Shape::new(&[num_patches])?,
                DType::U32,
            )?;
            let inv_t = backend.from_host_bytes(
                bytemuck::cast_slice(&inv_idx),
                Shape::new(&[num_patches])?,
                DType::U32,
            )?;
            Some((gather_t, inv_t, ranges))
        } else {
            None
        };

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
        if let Some(pe) = &pos_emb_tensor {
            backend.add_inplace(&mut hidden, pe)?;
        }

        let pos_2d_t = backend.from_host_bytes(
            bytemuck::cast_slice(&pos_2d_i32),
            Shape::new(&[3, num_patches])?,
            DType::I32,
        )?;
        let rot_dim = (hd / 4) * 4;
        let rope_2d = RopeConfig {
            theta: 10000.0,
            rotary_dim: rot_dim,
            style: RopeStyle::NeoX,
            scaling: RopeScaling::MRope {
                sections: [0, rot_dim / 4, rot_dim / 4],
                interleaved: false,
            },
        };
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut norm = backend.alloc(Shape::new(&[num_patches, h])?, dt)?;
        let mut qkv = backend.alloc(Shape::new(&[num_patches, 3 * h])?, dt)?;
        let mut q2 = backend.alloc(Shape::new(&[num_patches, h])?, dt)?;
        let mut k2 = backend.alloc(Shape::new(&[num_patches, h])?, dt)?;
        let mut v2 = backend.alloc(Shape::new(&[num_patches, h])?, dt)?;
        let mut q_win = backend.alloc(Shape::new(&[num_patches, h])?, dt)?;
        let mut k_win = backend.alloc(Shape::new(&[num_patches, h])?, dt)?;
        let mut v_win = backend.alloc(Shape::new(&[num_patches, h])?, dt)?;
        let ao_win = backend.alloc(Shape::new(&[num_patches, h])?, dt)?;
        let mut ao2 = backend.alloc(Shape::new(&[num_patches, h])?, dt)?;
        let mut attn_proj = backend.alloc(Shape::new(&[num_patches, h])?, dt)?;

        for (blk_idx, blk) in self.blocks.iter().enumerate() {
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

            // Pure on-device QKV split (zero host round-trips per block)
            backend.split_qkv(&qkv, h, h, h, &mut q2, &mut k2, &mut v2)?;
            {
                let mut q3 = q2.view_reshape(&[num_patches, self.cfg.num_heads, hd])?;
                let mut k3 = k2.view_reshape(&[num_patches, self.cfg.num_heads, hd])?;
                if rot_dim >= 4 {
                    backend.mrope(&mut q3, &mut k3, None, None, &pos_2d_t, &rope_2d, 1e-6)?;
                }
            }

            let is_full_block = self.cfg.fullatt_block_indexes.is_empty()
                || self.cfg.fullatt_block_indexes.contains(&blk_idx);
            if let (false, Some((gather_t, inv_t, ranges))) = (is_full_block, &win_plan) {
                backend.select_rows(&q2, gather_t, &mut q_win)?;
                backend.select_rows(&k2, gather_t, &mut k_win)?;
                backend.select_rows(&v2, gather_t, &mut v_win)?;
                for &(w0, w1) in ranges {
                    let wlen = w1 - w0;
                    if wlen == 0 {
                        continue;
                    }
                    let qw4 = q_win.slice_outer(w0, w1)?.view_reshape(&[1, wlen, self.cfg.num_heads, hd])?;
                    let kw4 = k_win.slice_outer(w0, w1)?.view_reshape(&[1, wlen, self.cfg.num_heads, hd])?;
                    let vw4 = v_win.slice_outer(w0, w1)?.view_reshape(&[1, wlen, self.cfg.num_heads, hd])?;
                    let mut ow4 = ao_win.slice_outer(w0, w1)?.view_reshape(&[1, wlen, self.cfg.num_heads, hd])?;
                    backend.full_attention(&qw4, &kw4, &vw4, scale, false, &mut ow4)?;
                }
                backend.select_rows(&ao_win, inv_t, &mut ao2)?;
            } else {
                let q4 = q2.view_reshape(&[1, num_patches, self.cfg.num_heads, hd])?;
                let k4 = k2.view_reshape(&[1, num_patches, self.cfg.num_heads, hd])?;
                let v4 = v2.view_reshape(&[1, num_patches, self.cfg.num_heads, hd])?;
                let mut ao4 = ao2.view_reshape(&[1, num_patches, self.cfg.num_heads, hd])?;
                backend.full_attention(&q4, &k4, &v4, scale, false, &mut ao4)?;
            }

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

    pub fn encode_video_frames(
        &self,
        frames: &[Vec<u8>],
        backend: &dyn ComputeBackend,
    ) -> Result<EncodedVision> {
        let prep = preprocess_video_patches(
            frames,
            self.cfg.patch_size,
            self.cfg.temporal_patch_size,
            self.cfg.spatial_merge_size,
            56 * 56,
            512 * 512,
            [0.48145466, 0.4578275, 0.40821073],
            [0.26862954, 0.26130258, 0.27577711],
        )?;
        let emb = self.forward_preprocessed(&prep, backend)?;
        Ok(EncodedVision {
            embeddings_f32: emb,
            grid_thw: vec![prep.grid_thw],
            mm_hashes: vec![prep.mm_hash],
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

/// Emits `[3, num_patches]` `(0, row_y, col_x)` 2D Vision RoPE positions matching
/// `preprocess_image_patches` spatial-merge-grouped patch order.
pub fn build_2d_vision_positions(grid_thw: [usize; 3], spatial_merge_size: usize) -> Vec<i32> {
    let [gt, gh, gw] = grid_thw;
    let merge = spatial_merge_size.max(1);
    let mh_blocks = (gh / merge).max(1);
    let mw_blocks = (gw / merge).max(1);
    let num_patches = gt * gh * gw;
    let mut pt = Vec::with_capacity(num_patches);
    let mut ph = Vec::with_capacity(num_patches);
    let mut pw = Vec::with_capacity(num_patches);
    for _t in 0..gt {
        for bh in 0..mh_blocks {
            for bw in 0..mw_blocks {
                for mh in 0..merge {
                    for mw in 0..merge {
                        pt.push(0i32);
                        ph.push((bh * merge + mh) as i32);
                        pw.push((bw * merge + mw) as i32);
                    }
                }
            }
        }
    }
    let mut out = Vec::with_capacity(3 * num_patches);
    out.extend_from_slice(&pt);
    out.extend_from_slice(&ph);
    out.extend_from_slice(&pw);
    out
}

/// Computes gather/inverse permutation indices and `[start..end)` ranges for spatial window attention.
fn build_window_partition(
    grid_thw: [usize; 3],
    spatial_merge_size: usize,
    win_patches: usize,
) -> (Vec<u32>, Vec<u32>, Vec<(usize, usize)>) {
    let [gt, gh, gw] = grid_thw;
    let merge = spatial_merge_size.max(1);
    let mh_blocks = (gh / merge).max(1);
    let mw_blocks = (gw / merge).max(1);
    let num_patches = gt * gh * gw;
    let mut groups: BTreeMap<(usize, usize, usize), Vec<u32>> = BTreeMap::new();
    let mut idx = 0u32;
    for t in 0..gt {
        for bh in 0..mh_blocks {
            for bw in 0..mw_blocks {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let y = bh * merge + mh;
                        let x = bw * merge + mw;
                        let key = (t, y / win_patches, x / win_patches);
                        groups.entry(key).or_default().push(idx);
                        idx += 1;
                    }
                }
            }
        }
    }
    let mut gather = Vec::with_capacity(num_patches);
    let mut inv = vec![0u32; num_patches];
    let mut ranges = Vec::with_capacity(groups.len());
    for (_, g) in groups {
        let start = gather.len();
        for &orig_idx in &g {
            inv[orig_idx as usize] = gather.len() as u32;
            gather.push(orig_idx);
        }
        ranges.push((start, gather.len()));
    }
    (gather, inv, ranges)
}

#[allow(dead_code)]
fn _unused(_e: RinferError) {}
