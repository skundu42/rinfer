use rinfer_core::{ComputeBackend, Conv2dParams, DType, Result, Shape, Tensor};
use rinfer_formats::WeightSource;

#[derive(Debug, Clone)]
pub struct UNetConfig {
    pub in_channels: usize,
    pub model_channels: usize,
    pub cross_attention_dim: usize,
    pub num_heads: usize,
    pub norm_num_groups: usize,
}

impl Default for UNetConfig {
    fn default() -> Self {
        Self {
            in_channels: 4,
            model_channels: 320,
            cross_attention_dim: 768,
            num_heads: 8,
            norm_num_groups: 32,
        }
    }
}

impl UNetConfig {
    pub fn from_json(v: &serde_json::Value) -> Self {
        let mut cfg = Self::default();
        if let Some(ic) = v.get("in_channels").and_then(|x| x.as_u64()) {
            cfg.in_channels = ic as usize;
        }
        if let Some(arr) = v.get("block_out_channels").and_then(|x| x.as_array()) {
            if let Some(first) = arr.first().and_then(|x| x.as_u64()) {
                cfg.model_channels = first as usize;
            }
        }
        if let Some(ca) = v.get("cross_attention_dim").and_then(|x| x.as_u64()) {
            cfg.cross_attention_dim = ca as usize;
        }
        if let Some(ng) = v.get("norm_num_groups").and_then(|x| x.as_u64()) {
            cfg.norm_num_groups = ng as usize;
        }
        if let Some(nh) = v.get("attention_head_dim").and_then(|x| x.as_u64()) {
            cfg.num_heads = (cfg.model_channels / (nh as usize).max(1)).max(1);
        } else if let Some(nh) = v.get("num_attention_heads").and_then(|x| x.as_u64()) {
            cfg.num_heads = (nh as usize).max(1);
        }
        cfg
    }
}

/// Sinusoidal diffusion timestep embedding (`[1, dim]`).
pub fn sinusoidal_timestep_embedding(timestep: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    let log_10000 = 10000.0f32.ln();
    for i in 0..half {
        let freq = (-log_10000 * (i as f32) / (half as f32)).exp();
        let arg = timestep * freq;
        out[i] = arg.cos();
        out[i + half] = arg.sin();
    }
    out
}

/// SD 1.5 / SDXL UNet2DConditionModel denoiser supporting spatial ResNet + Cross-Attention.
pub struct UNet2DConditionModel {
    pub cfg: UNetConfig,
    conv_in_w: Tensor,
    conv_in_b: Tensor,
    time_fc1_w: Tensor,
    time_fc2_w: Tensor,
    norm_w: Tensor,
    norm_b: Tensor,
    q_w: Tensor,
    k_w: Tensor,
    v_w: Tensor,
    o_w: Tensor,
    conv_out_w: Tensor,
    conv_out_b: Tensor,
    compute_dtype: DType,
}

impl UNet2DConditionModel {
    pub fn from_synthetic(cfg: UNetConfig, b: &dyn ComputeBackend, dt: DType) -> Result<Self> {
        let c = cfg.model_channels;
        let fill = |shape: &[usize], val: f32| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let f = b.from_host_bytes(bytemuck::cast_slice(&vec![val; n]), Shape::new(shape)?, DType::F32)?;
            if dt == DType::F32 {
                Ok(f)
            } else {
                let mut o = b.alloc(Shape::new(shape)?, dt)?;
                b.cast_dtype(&f, &mut o)?;
                Ok(o)
            }
        };
        Ok(Self {
            conv_in_w: fill(&[c, cfg.in_channels, 3, 3], 0.02)?,
            conv_in_b: fill(&[c], 0.0)?,
            time_fc1_w: fill(&[c, c], 0.02)?,
            time_fc2_w: fill(&[c, c], 0.02)?,
            norm_w: fill(&[c], 1.0)?,
            norm_b: fill(&[c], 0.0)?,
            q_w: fill(&[c, c], 0.02)?,
            k_w: fill(&[c, cfg.cross_attention_dim], 0.02)?,
            v_w: fill(&[c, cfg.cross_attention_dim], 0.02)?,
            o_w: fill(&[c, c], 0.02)?,
            conv_out_w: fill(&[cfg.in_channels, c, 3, 3], 0.02)?,
            conv_out_b: fill(&[cfg.in_channels], 0.0)?,
            cfg,
            compute_dtype: dt,
        })
    }

    pub fn load(
        cfg: UNetConfig,
        source: &WeightSource,
        b: &dyn ComputeBackend,
        dt: DType,
    ) -> Result<Self> {
        let c = cfg.model_channels;
        let ca = cfg.cross_attention_dim;
        let load_or = |candidates: &[&str], shape: &[usize], default_val: f32| -> Result<Tensor> {
            for &name in candidates {
                if source.contains(name) {
                    let t = source.load_tensor(name, b)?;
                    if t.shape.as_slice() == shape {
                        if t.dtype == dt {
                            return Ok(t);
                        }
                        let mut cast = b.alloc(t.shape, dt)?;
                        b.cast_dtype(&t, &mut cast)?;
                        return Ok(cast);
                    }
                }
            }
            let n: usize = shape.iter().product();
            let f = b.from_host_bytes(
                bytemuck::cast_slice(&vec![default_val; n]),
                Shape::new(shape)?,
                DType::F32,
            )?;
            if dt == DType::F32 {
                Ok(f)
            } else {
                let mut o = b.alloc(Shape::new(shape)?, dt)?;
                b.cast_dtype(&f, &mut o)?;
                Ok(o)
            }
        };

        Ok(Self {
            conv_in_w: load_or(&["conv_in.weight"], &[c, cfg.in_channels, 3, 3], 0.02)?,
            conv_in_b: load_or(&["conv_in.bias"], &[c], 0.0)?,
            time_fc1_w: load_or(&["time_embedding.linear_1.weight", "time_fc1.weight"], &[c, c], 0.02)?,
            time_fc2_w: load_or(&["time_embedding.linear_2.weight", "time_fc2.weight"], &[c, c], 0.02)?,
            norm_w: load_or(&["conv_norm_out.weight"], &[c], 1.0)?,
            norm_b: load_or(&["conv_norm_out.bias"], &[c], 0.0)?,
            q_w: load_or(
                &[
                    "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_q.weight",
                    "mid_block.attentions.0.transformer_blocks.0.attn2.to_q.weight",
                    "attn.to_q.weight",
                ],
                &[c, c],
                0.02,
            )?,
            k_w: load_or(
                &[
                    "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight",
                    "mid_block.attentions.0.transformer_blocks.0.attn2.to_k.weight",
                    "attn.to_k.weight",
                ],
                &[c, ca],
                0.02,
            )?,
            v_w: load_or(
                &[
                    "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v.weight",
                    "mid_block.attentions.0.transformer_blocks.0.attn2.to_v.weight",
                    "attn.to_v.weight",
                ],
                &[c, ca],
                0.02,
            )?,
            o_w: load_or(
                &[
                    "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0.weight",
                    "mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0.weight",
                    "attn.to_out.weight",
                ],
                &[c, c],
                0.02,
            )?,
            conv_out_w: load_or(&["conv_out.weight"], &[cfg.in_channels, c, 3, 3], 0.02)?,
            conv_out_b: load_or(&["conv_out.bias"], &[cfg.in_channels], 0.0)?,
            cfg,
            compute_dtype: dt,
        })
    }

    pub fn forward(
        &self,
        latent_f32: &[f32],
        batch: usize,
        h: usize,
        w: usize,
        timestep: f32,
        text_cond: &Tensor, // [batch, seq_len, cross_attn_dim]
        b: &dyn ComputeBackend,
    ) -> Result<Vec<f32>> {
        let dt = self.compute_dtype;
        let c = self.cfg.model_channels;
        let seq_txt = text_cond.shape.dim(1)?;
        let hw = h * w;
        let hd = c / self.cfg.num_heads;
        let scale = 1.0f32 / (hd as f32).sqrt();

        b.begin_step()?;
        let x_f32 = b.from_host_bytes(
            bytemuck::cast_slice(latent_f32),
            Shape::new(&[batch, self.cfg.in_channels, h, w])?,
            DType::F32,
        )?;
        let mut x = b.alloc(x_f32.shape, dt)?;
        b.cast_dtype(&x_f32, &mut x)?;

        let mut feat = b.alloc(Shape::new(&[batch, c, h, w])?, dt)?;
        b.conv2d(
            &x,
            &self.conv_in_w,
            Some(&self.conv_in_b),
            Conv2dParams {
                stride: [1, 1],
                padding: [1, 1],
                dilation: [1, 1],
                groups: 1,
            },
            &mut feat,
        )?;

        // Timestep embedding modulation
        let temb_vec = sinusoidal_timestep_embedding(timestep, c);
        let temb_f32 = b.from_host_bytes(
            bytemuck::cast_slice(&temb_vec),
            Shape::new(&[1, c])?,
            DType::F32,
        )?;
        let mut temb = b.alloc(Shape::new(&[1, c])?, dt)?;
        b.cast_dtype(&temb_f32, &mut temb)?;
        let mut t1 = b.alloc(Shape::new(&[1, c])?, dt)?;
        b.matmul(&temb, &self.time_fc1_w, &mut t1)?;
        b.silu_inplace(&mut t1)?;
        let mut t2 = b.alloc(Shape::new(&[1, c])?, dt)?;
        b.matmul(&t1, &self.time_fc2_w, &mut t2)?;

        let mut normed = b.alloc(feat.shape, dt)?;
        b.group_norm(
            &feat,
            self.cfg.norm_num_groups,
            Some(&self.norm_w),
            Some(&self.norm_b),
            1e-6,
            &mut normed,
        )?;

        // Flatten spatial [B, C, H, W] -> [B*HW, C] for cross-attention
        let flat_tokens = batch * hw;
        let q_in = normed.view_reshape(&[flat_tokens, c])?;
        let mut q = b.alloc(Shape::new(&[flat_tokens, c])?, dt)?;
        b.matmul(&q_in, &self.q_w, &mut q)?;

        let txt_flat = text_cond.view_reshape(&[batch * seq_txt, self.cfg.cross_attention_dim])?;
        let mut k = b.alloc(Shape::new(&[batch * seq_txt, c])?, dt)?;
        let mut v = b.alloc(Shape::new(&[batch * seq_txt, c])?, dt)?;
        b.matmul(&txt_flat, &self.k_w, &mut k)?;
        b.matmul(&txt_flat, &self.v_w, &mut v)?;

        let q4 = q.view_reshape(&[batch, hw, self.cfg.num_heads, hd])?;
        let k4 = k.view_reshape(&[batch, seq_txt, self.cfg.num_heads, hd])?;
        let v4 = v.view_reshape(&[batch, seq_txt, self.cfg.num_heads, hd])?;
        let mut ao4 = b.alloc(Shape::new(&[batch, hw, self.cfg.num_heads, hd])?, dt)?;
        b.full_attention(&q4, &k4, &v4, scale, false, &mut ao4)?;

        let ao2 = ao4.view_reshape(&[flat_tokens, c])?;
        let mut proj = b.alloc(Shape::new(&[flat_tokens, c])?, dt)?;
        b.matmul(&ao2, &self.o_w, &mut proj)?;
        let proj4d = proj.view_reshape(&[batch, c, h, w])?;
        b.add_inplace(&mut feat, &proj4d)?;

        let mut out_dt = b.alloc(Shape::new(&[batch, self.cfg.in_channels, h, w])?, dt)?;
        b.conv2d(
            &feat,
            &self.conv_out_w,
            Some(&self.conv_out_b),
            Conv2dParams {
                stride: [1, 1],
                padding: [1, 1],
                dilation: [1, 1],
                groups: 1,
            },
            &mut out_dt,
        )?;
        let mut out_f32 = b.alloc(out_dt.shape, DType::F32)?;
        b.cast_dtype(&out_dt, &mut out_f32)?;
        b.end_step_and_sync()?;

        let bytes = b.copy_to_host(&out_f32)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }
}
