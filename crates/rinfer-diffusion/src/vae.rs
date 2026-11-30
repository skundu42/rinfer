use image::{ImageBuffer, Rgb};
use rinfer_core::{ComputeBackend, Conv2dParams, DType, Result, Shape, Tensor};
use rinfer_formats::WeightSource;
use std::io::Cursor;

#[derive(Debug, Clone)]
pub struct VaeConfig {
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub norm_num_groups: usize,
    pub scaling_factor: f32,
    pub shift_factor: f32,
}

impl Default for VaeConfig {
    fn default() -> Self {
        Self {
            latent_channels: 4,
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            norm_num_groups: 32,
            scaling_factor: 0.18215,
            shift_factor: 0.0,
        }
    }
}

struct ResnetBlock2D {
    norm1_w: Tensor,
    norm1_b: Tensor,
    conv1_w: Tensor,
    conv1_b: Tensor,
    norm2_w: Tensor,
    norm2_b: Tensor,
    conv2_w: Tensor,
    conv2_b: Tensor,
    shortcut_w: Option<Tensor>,
    shortcut_b: Option<Tensor>,
    num_groups: usize,
}

impl ResnetBlock2D {
    fn forward(&self, b: &dyn ComputeBackend, x: &Tensor) -> Result<Tensor> {
        let batch = x.shape.dim(0)?;
        let c_in = x.shape.dim(1)?;
        let h = x.shape.dim(2)?;
        let w = x.shape.dim(3)?;
        let c_out = self.conv1_w.shape.dim(0)?;

        let mut h1 = b.alloc(x.shape, x.dtype)?;
        b.group_norm(x, self.num_groups, Some(&self.norm1_w), Some(&self.norm1_b), 1e-6, &mut h1)?;
        b.silu_inplace(&mut h1)?;
        let mut c1 = b.alloc(Shape::new(&[batch, c_out, h, w])?, x.dtype)?;
        b.conv2d(
            &h1,
            &self.conv1_w,
            Some(&self.conv1_b),
            Conv2dParams {
                stride: [1, 1],
                padding: [1, 1],
                dilation: [1, 1],
                groups: 1,
            },
            &mut c1,
        )?;

        let mut h2 = b.alloc(c1.shape, x.dtype)?;
        b.group_norm(&c1, self.num_groups, Some(&self.norm2_w), Some(&self.norm2_b), 1e-6, &mut h2)?;
        b.silu_inplace(&mut h2)?;
        let mut c2 = b.alloc(Shape::new(&[batch, c_out, h, w])?, x.dtype)?;
        b.conv2d(
            &h2,
            &self.conv2_w,
            Some(&self.conv2_b),
            Conv2dParams {
                stride: [1, 1],
                padding: [1, 1],
                dilation: [1, 1],
                groups: 1,
            },
            &mut c2,
        )?;

        if let Some(sw) = &self.shortcut_w {
            let mut sc = b.alloc(Shape::new(&[batch, c_out, h, w])?, x.dtype)?;
            b.conv2d(
                x,
                sw,
                self.shortcut_b.as_ref(),
                Conv2dParams::default(),
                &mut sc,
            )?;
            b.add_inplace(&mut c2, &sc)?;
        } else if c_in == c_out {
            b.add_inplace(&mut c2, x)?;
        }
        Ok(c2)
    }
}

/// Converts raw element bytes between `[B, C, H, W]` (`NCHW`) and `[B, H*W, C]` (`NHWC`).
pub fn permute_nchw_to_nhwc(
    src: &[u8],
    batch: usize,
    ch: usize,
    h: usize,
    w: usize,
    elem_bytes: usize,
) -> Vec<u8> {
    let hw = h * w;
    let mut dst = vec![0u8; src.len()];
    for bi in 0..batch {
        for yx in 0..hw {
            for c in 0..ch {
                let s = ((bi * ch + c) * hw + yx) * elem_bytes;
                let d = ((bi * hw + yx) * ch + c) * elem_bytes;
                dst[d..d + elem_bytes].copy_from_slice(&src[s..s + elem_bytes]);
            }
        }
    }
    dst
}

/// Converts raw element bytes between `[B, H*W, C]` (`NHWC`) and `[B, C, H, W]` (`NCHW`).
pub fn permute_nhwc_to_nchw(
    src: &[u8],
    batch: usize,
    ch: usize,
    h: usize,
    w: usize,
    elem_bytes: usize,
) -> Vec<u8> {
    let hw = h * w;
    let mut dst = vec![0u8; src.len()];
    for bi in 0..batch {
        for yx in 0..hw {
            for c in 0..ch {
                let s = ((bi * hw + yx) * ch + c) * elem_bytes;
                let d = ((bi * ch + c) * hw + yx) * elem_bytes;
                dst[d..d + elem_bytes].copy_from_slice(&src[s..s + elem_bytes]);
            }
        }
    }
    dst
}

struct MidAttention2D {
    norm_w: Tensor,
    norm_b: Tensor,
    q_w: Tensor,
    q_b: Option<Tensor>,
    k_w: Tensor,
    k_b: Option<Tensor>,
    v_w: Tensor,
    v_b: Option<Tensor>,
    o_w: Tensor,
    o_b: Option<Tensor>,
    num_groups: usize,
    num_heads: usize,
}

impl MidAttention2D {
    fn forward(&self, b: &dyn ComputeBackend, x: &Tensor) -> Result<Tensor> {
        let batch = x.shape.dim(0)?;
        let c = x.shape.dim(1)?;
        let h = x.shape.dim(2)?;
        let w = x.shape.dim(3)?;
        let hw = h * w;
        let dt = x.dtype;
        let hd = (c / self.num_heads.max(1)).max(1);
        let nh = c / hd;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut gn = b.alloc(x.shape, dt)?;
        b.group_norm(x, self.num_groups, Some(&self.norm_w), Some(&self.norm_b), 1e-6, &mut gn)?;
        b.end_step_and_sync()?;
        let nhwc_bytes = permute_nchw_to_nhwc(&b.copy_to_host(&gn)?, batch, c, h, w, dt.size_bytes());
        b.begin_step()?;

        let tok_in = b.from_host_bytes(&nhwc_bytes, Shape::new(&[batch * hw, c])?, dt)?;
        let mut q = b.alloc(Shape::new(&[batch * hw, c])?, dt)?;
        let mut k = b.alloc(Shape::new(&[batch * hw, c])?, dt)?;
        let mut v = b.alloc(Shape::new(&[batch * hw, c])?, dt)?;
        b.matmul(&tok_in, &self.q_w, &mut q)?;
        if let Some(qb) = &self.q_b { b.add_bias_inplace(&mut q, qb)?; }
        b.matmul(&tok_in, &self.k_w, &mut k)?;
        if let Some(kb) = &self.k_b { b.add_bias_inplace(&mut k, kb)?; }
        b.matmul(&tok_in, &self.v_w, &mut v)?;
        if let Some(vb) = &self.v_b { b.add_bias_inplace(&mut v, vb)?; }

        let q4 = q.view_reshape(&[batch, hw, nh, hd])?;
        let k4 = k.view_reshape(&[batch, hw, nh, hd])?;
        let v4 = v.view_reshape(&[batch, hw, nh, hd])?;
        let mut ao4 = b.alloc(Shape::new(&[batch, hw, nh, hd])?, dt)?;
        b.full_attention(&q4, &k4, &v4, scale, false, &mut ao4)?;

        let ao2 = ao4.view_reshape(&[batch * hw, c])?;
        let mut proj = b.alloc(Shape::new(&[batch * hw, c])?, dt)?;
        b.matmul(&ao2, &self.o_w, &mut proj)?;
        if let Some(ob) = &self.o_b { b.add_bias_inplace(&mut proj, ob)?; }

        b.end_step_and_sync()?;
        let nchw_bytes = permute_nhwc_to_nchw(&b.copy_to_host(&proj)?, batch, c, h, w, dt.size_bytes());
        b.begin_step()?;

        let mut out = b.from_host_bytes(&nchw_bytes, x.shape, dt)?;
        b.add_inplace(&mut out, x)?;
        Ok(out)
    }
}

struct UpDecoderBlock {
    resnets: Vec<ResnetBlock2D>,
    upsample_conv_w: Option<Tensor>,
    upsample_conv_b: Option<Tensor>,
}

/// AutoencoderKL Decoder (supports 4ch SD1.5/SDXL and 16ch FLUX.1 latents).
pub struct AutoencoderKlDecoder {
    pub cfg: VaeConfig,
    post_quant_conv_w: Option<Tensor>,
    post_quant_conv_b: Option<Tensor>,
    conv_in_w: Tensor,
    conv_in_b: Tensor,
    mid_res1: ResnetBlock2D,
    mid_attn: Option<MidAttention2D>,
    mid_res2: ResnetBlock2D,
    up_blocks: Vec<UpDecoderBlock>,
    conv_norm_out_w: Tensor,
    conv_norm_out_b: Tensor,
    conv_out_w: Tensor,
    conv_out_b: Tensor,
    compute_dtype: DType,
}

impl AutoencoderKlDecoder {
    pub fn from_synthetic(cfg: VaeConfig, b: &dyn ComputeBackend, dt: DType) -> Result<Self> {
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
        let mk_res = |cin: usize, cout: usize| -> Result<ResnetBlock2D> {
            Ok(ResnetBlock2D {
                norm1_w: fill(&[cin], 1.0)?,
                norm1_b: fill(&[cin], 0.0)?,
                conv1_w: fill(&[cout, cin, 3, 3], 0.01)?,
                conv1_b: fill(&[cout], 0.0)?,
                norm2_w: fill(&[cout], 1.0)?,
                norm2_b: fill(&[cout], 0.0)?,
                conv2_w: fill(&[cout, cout, 3, 3], 0.01)?,
                conv2_b: fill(&[cout], 0.0)?,
                shortcut_w: if cin != cout {
                    Some(fill(&[cout, cin, 1, 1], 0.01)?)
                } else {
                    None
                },
                shortcut_b: if cin != cout {
                    Some(fill(&[cout], 0.0)?)
                } else {
                    None
                },
                num_groups: cfg.norm_num_groups,
            })
        };

        let rev: Vec<usize> = cfg.block_out_channels.iter().copied().rev().collect();
        let top_c = rev[0];
        let conv_in_w = fill(&[top_c, cfg.latent_channels, 3, 3], 0.02)?;
        let conv_in_b = fill(&[top_c], 0.0)?;
        let mid_res1 = mk_res(top_c, top_c)?;
        let mid_attn = Some(MidAttention2D {
            norm_w: fill(&[top_c], 1.0)?,
            norm_b: fill(&[top_c], 0.0)?,
            q_w: fill(&[top_c, top_c], 0.02)?,
            q_b: None,
            k_w: fill(&[top_c, top_c], 0.02)?,
            k_b: None,
            v_w: fill(&[top_c, top_c], 0.02)?,
            v_b: None,
            o_w: fill(&[top_c, top_c], 0.02)?,
            o_b: None,
            num_groups: cfg.norm_num_groups,
            num_heads: 1,
        });
        let mid_res2 = mk_res(top_c, top_c)?;

        let mut up_blocks = Vec::new();
        let mut prev_c = top_c;
        for (idx, &out_c) in rev.iter().enumerate() {
            let mut resnets = Vec::new();
            for l in 0..=cfg.layers_per_block {
                let cin = if l == 0 { prev_c } else { out_c };
                resnets.push(mk_res(cin, out_c)?);
            }
            let has_up = idx + 1 < rev.len();
            up_blocks.push(UpDecoderBlock {
                resnets,
                upsample_conv_w: if has_up {
                    Some(fill(&[out_c, out_c, 3, 3], 0.01)?)
                } else {
                    None
                },
                upsample_conv_b: if has_up {
                    Some(fill(&[out_c], 0.0)?)
                } else {
                    None
                },
            });
            prev_c = out_c;
        }

        Ok(Self {
            post_quant_conv_w: None,
            post_quant_conv_b: None,
            conv_in_w,
            conv_in_b,
            mid_res1,
            mid_attn,
            mid_res2,
            up_blocks,
            conv_norm_out_w: fill(&[prev_c], 1.0)?,
            conv_norm_out_b: fill(&[prev_c], 0.0)?,
            conv_out_w: fill(&[3, prev_c, 3, 3], 0.02)?,
            conv_out_b: fill(&[3], 0.0)?,
            cfg,
            compute_dtype: dt,
        })
    }

    pub fn load(cfg: VaeConfig, source: &WeightSource, b: &dyn ComputeBackend, dt: DType) -> Result<Self> {
        let lt = |k: &str| source.load_tensor(k, b);
        let opt = |k: &str| -> Result<Option<Tensor>> {
            if source.contains(k) {
                Ok(Some(lt(k)?))
            } else {
                Ok(None)
            }
        };
        let load_res = |p: &str| -> Result<ResnetBlock2D> {
            Ok(ResnetBlock2D {
                norm1_w: lt(&format!("{p}.norm1.weight"))?,
                norm1_b: lt(&format!("{p}.norm1.bias"))?,
                conv1_w: lt(&format!("{p}.conv1.weight"))?,
                conv1_b: lt(&format!("{p}.conv1.bias"))?,
                norm2_w: lt(&format!("{p}.norm2.weight"))?,
                norm2_b: lt(&format!("{p}.norm2.bias"))?,
                conv2_w: lt(&format!("{p}.conv2.weight"))?,
                conv2_b: lt(&format!("{p}.conv2.bias"))?,
                shortcut_w: opt(&format!("{p}.conv_shortcut.weight"))?,
                shortcut_b: opt(&format!("{p}.conv_shortcut.bias"))?,
                num_groups: cfg.norm_num_groups,
            })
        };

        let post_quant_conv_w = opt("post_quant_conv.weight")?;
        let post_quant_conv_b = opt("post_quant_conv.bias")?;
        let conv_in_w = lt("decoder.conv_in.weight")?;
        let conv_in_b = lt("decoder.conv_in.bias")?;
        let mid_res1 = load_res("decoder.mid_block.resnets.0")?;
        let mid_ap = "decoder.mid_block.attentions.0";
        let mid_attn = if source.contains(&format!("{mid_ap}.group_norm.weight"))
            || source.contains(&format!("{mid_ap}.norm.weight"))
        {
            let norm_w = lt(&format!("{mid_ap}.group_norm.weight"))
                .or_else(|_| lt(&format!("{mid_ap}.norm.weight")))?;
            let norm_b = lt(&format!("{mid_ap}.group_norm.bias"))
                .or_else(|_| lt(&format!("{mid_ap}.norm.bias")))?;
            let q_w = lt(&format!("{mid_ap}.to_q.weight"))
                .or_else(|_| lt(&format!("{mid_ap}.query.weight")))?;
            let q_b = opt(&format!("{mid_ap}.to_q.bias"))?.or(opt(&format!("{mid_ap}.query.bias"))?);
            let k_w = lt(&format!("{mid_ap}.to_k.weight"))
                .or_else(|_| lt(&format!("{mid_ap}.key.weight")))?;
            let k_b = opt(&format!("{mid_ap}.to_k.bias"))?.or(opt(&format!("{mid_ap}.key.bias"))?);
            let v_w = lt(&format!("{mid_ap}.to_v.weight"))
                .or_else(|_| lt(&format!("{mid_ap}.value.weight")))?;
            let v_b = opt(&format!("{mid_ap}.to_v.bias"))?.or(opt(&format!("{mid_ap}.value.bias"))?);
            let o_w = lt(&format!("{mid_ap}.to_out.0.weight"))
                .or_else(|_| lt(&format!("{mid_ap}.proj_attn.weight")))?;
            let o_b = opt(&format!("{mid_ap}.to_out.0.bias"))?.or(opt(&format!("{mid_ap}.proj_attn.bias"))?);
            Some(MidAttention2D {
                norm_w,
                norm_b,
                q_w,
                q_b,
                k_w,
                k_b,
                v_w,
                v_b,
                o_w,
                o_b,
                num_groups: cfg.norm_num_groups,
                num_heads: 1,
            })
        } else {
            None
        };
        let mid_res2 = load_res("decoder.mid_block.resnets.1")?;

        let mut up_blocks = Vec::new();
        for idx in 0..cfg.block_out_channels.len() {
            let mut resnets = Vec::new();
            for l in 0..=cfg.layers_per_block {
                resnets.push(load_res(&format!("decoder.up_blocks.{idx}.resnets.{l}"))?);
            }
            let up_p = format!("decoder.up_blocks.{idx}.upsamplers.0.conv");
            let upsample_conv_w = if source.contains(&format!("{up_p}.weight")) {
                Some(lt(&format!("{up_p}.weight"))?)
            } else {
                None
            };
            let upsample_conv_b = if source.contains(&format!("{up_p}.bias")) {
                Some(lt(&format!("{up_p}.bias"))?)
            } else {
                None
            };
            up_blocks.push(UpDecoderBlock {
                resnets,
                upsample_conv_w,
                upsample_conv_b,
            });
        }

        Ok(Self {
            post_quant_conv_w,
            post_quant_conv_b,
            conv_in_w,
            conv_in_b,
            mid_res1,
            mid_attn,
            mid_res2,
            up_blocks,
            conv_norm_out_w: lt("decoder.conv_norm_out.weight")?,
            conv_norm_out_b: lt("decoder.conv_norm_out.bias")?,
            conv_out_w: lt("decoder.conv_out.weight")?,
            conv_out_b: lt("decoder.conv_out.bias")?,
            cfg,
            compute_dtype: dt,
        })
    }

    pub fn decode_to_png(&self, latents_f32: &[f32], batch: usize, lh: usize, lw: usize, b: &dyn ComputeBackend) -> Result<Vec<Vec<u8>>> {
        let scaled: Vec<f32> = latents_f32
            .iter()
            .map(|&v| v / self.cfg.scaling_factor + self.cfg.shift_factor)
            .collect();

        b.begin_step()?;
        let lat_f32 = b.from_host_bytes(
            bytemuck::cast_slice(&scaled),
            Shape::new(&[batch, self.cfg.latent_channels, lh, lw])?,
            DType::F32,
        )?;
        let mut x = b.alloc(lat_f32.shape, self.compute_dtype)?;
        b.cast_dtype(&lat_f32, &mut x)?;
        if let Some(pq_w) = &self.post_quant_conv_w {
            let mut pq_out = b.alloc(x.shape, self.compute_dtype)?;
            b.conv2d(
                &x,
                pq_w,
                self.post_quant_conv_b.as_ref(),
                Conv2dParams::default(),
                &mut pq_out,
            )?;
            x = pq_out;
        }

        let top_c = self.conv_in_w.shape.dim(0)?;
        let mut h = b.alloc(Shape::new(&[batch, top_c, lh, lw])?, self.compute_dtype)?;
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
            &mut h,
        )?;
        h = self.mid_res1.forward(b, &h)?;
        if let Some(ma) = &self.mid_attn {
            h = ma.forward(b, &h)?;
        }
        h = self.mid_res2.forward(b, &h)?;

        for ub in &self.up_blocks {
            for r in &ub.resnets {
                h = r.forward(b, &h)?;
            }
            if let Some(uw) = &ub.upsample_conv_w {
                let c = h.shape.dim(1)?;
                let hh = h.shape.dim(2)?;
                let ww = h.shape.dim(3)?;
                let mut up = b.alloc(Shape::new(&[batch, c, hh * 2, ww * 2])?, self.compute_dtype)?;
                b.upsample_nearest_2x(&h, &mut up)?;
                let mut next = b.alloc(up.shape, self.compute_dtype)?;
                b.conv2d(
                    &up,
                    uw,
                    ub.upsample_conv_b.as_ref(),
                    Conv2dParams {
                        stride: [1, 1],
                        padding: [1, 1],
                        dilation: [1, 1],
                        groups: 1,
                    },
                    &mut next,
                )?;
                h = next;
            }
        }

        let out_h = h.shape.dim(2)?;
        let out_w = h.shape.dim(3)?;
        let mut normed = b.alloc(h.shape, self.compute_dtype)?;
        b.group_norm(
            &h,
            self.cfg.norm_num_groups,
            Some(&self.conv_norm_out_w),
            Some(&self.conv_norm_out_b),
            1e-6,
            &mut normed,
        )?;
        b.silu_inplace(&mut normed)?;

        let mut rgb_t = b.alloc(Shape::new(&[batch, 3, out_h, out_w])?, self.compute_dtype)?;
        b.conv2d(
            &normed,
            &self.conv_out_w,
            Some(&self.conv_out_b),
            Conv2dParams {
                stride: [1, 1],
                padding: [1, 1],
                dilation: [1, 1],
                groups: 1,
            },
            &mut rgb_t,
        )?;
        let mut rgb_f32 = b.alloc(Shape::new(&[batch, 3, out_h, out_w])?, DType::F32)?;
        b.cast_dtype(&rgb_t, &mut rgb_f32)?;
        b.end_step_and_sync()?;

        let raw_bytes = b.copy_to_host(&rgb_f32)?;
        let vals: &[f32] = bytemuck::cast_slice(&raw_bytes);
        let hw = out_h * out_w;
        let mut pngs = Vec::with_capacity(batch);
        for bi in 0..batch {
            let base = bi * 3 * hw;
            let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
                ImageBuffer::from_fn(out_w as u32, out_h as u32, |px, py| {
                    let idx = py as usize * out_w + px as usize;
                    let ch = |c: usize| -> u8 {
                        let v = (vals[base + c * hw + idx] * 0.5 + 0.5).clamp(0.0, 1.0);
                        (v * 255.0).round() as u8
                    };
                    Rgb([ch(0), ch(1), ch(2)])
                });
            let mut cur = Cursor::new(Vec::new());
            img.write_to(&mut cur, image::ImageFormat::Png).unwrap();
            pngs.push(cur.into_inner());
        }
        let _ = &mut x;
        Ok(pngs)
    }
}
