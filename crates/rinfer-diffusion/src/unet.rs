use crate::vae::{permute_nchw_to_nhwc, permute_nhwc_to_nchw};
use rinfer_core::{read_f32_elem, write_f32_elem, ComputeBackend, Conv2dParams, DType, Result, Shape, Tensor};
use rinfer_formats::WeightSource;

#[derive(Debug, Clone)]
pub struct UNetConfig {
    pub in_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub cross_attention_dim: usize,
    pub num_heads: usize,
    pub norm_num_groups: usize,
    pub addition_embed_dim: Option<usize>,
}

impl Default for UNetConfig {
    fn default() -> Self {
        Self {
            in_channels: 4,
            block_out_channels: vec![320, 640],
            layers_per_block: 1,
            cross_attention_dim: 768,
            num_heads: 8,
            norm_num_groups: 32,
            addition_embed_dim: None,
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
            let channels: Vec<usize> = arr.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect();
            if !channels.is_empty() {
                cfg.block_out_channels = channels;
            }
        }
        if let Some(lpb) = v.get("layers_per_block").and_then(|x| x.as_u64()) {
            cfg.layers_per_block = (lpb as usize).max(1);
        }
        if let Some(ca) = v.get("cross_attention_dim").and_then(|x| x.as_u64()) {
            cfg.cross_attention_dim = ca as usize;
        }
        if let Some(ng) = v.get("norm_num_groups").and_then(|x| x.as_u64()) {
            cfg.norm_num_groups = ng as usize;
        }
        let c0 = cfg.block_out_channels[0];
        if let Some(nh) = v.get("attention_head_dim").and_then(|x| x.as_u64()) {
            cfg.num_heads = (c0 / (nh as usize).max(1)).max(1);
        } else if let Some(nh) = v.get("num_attention_heads").and_then(|x| x.as_u64()) {
            cfg.num_heads = (nh as usize).max(1);
        }
        if let Some(aed) = v.get("addition_embed_dim").and_then(|x| x.as_u64()) {
            cfg.addition_embed_dim = Some(aed as usize);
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
        let freq = (-log_10000 * (i as f32) / (half as f32).max(1.0)).exp();
        let arg = timestep * freq;
        out[i] = arg.cos();
        out[i + half] = arg.sin();
    }
    out
}

fn synth_tensor(b: &dyn ComputeBackend, shape: &[usize], scale: f32, dt: DType, salt: u64) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    let vals: Vec<f32> = if salt == 0 {
        vec![scale; n]
    } else {
        let mut st = salt.wrapping_mul(6364136223846793005).wrapping_add(1) | 1;
        (0..n)
            .map(|_| {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = (((st >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
                u * scale
            })
            .collect()
    };
    let f = b.from_host_bytes(bytemuck::cast_slice(&vals), Shape::new(shape)?, DType::F32)?;
    if dt == DType::F32 {
        Ok(f)
    } else {
        let mut o = b.alloc(Shape::new(shape)?, dt)?;
        b.cast_dtype(&f, &mut o)?;
        Ok(o)
    }
}

fn load_or(
    source: &WeightSource,
    candidates: &[&str],
    shape: &[usize],
    default_scale: f32,
    salt: u64,
    b: &dyn ComputeBackend,
    dt: DType,
) -> Result<Tensor> {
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
    synth_tensor(b, shape, default_scale, dt, salt)
}

fn load_squeeze_2d(
    source: &WeightSource,
    candidates: &[&str],
    shape2d: [usize; 2],
    default_scale: f32,
    salt: u64,
    b: &dyn ComputeBackend,
    dt: DType,
) -> Result<Tensor> {
    for &name in candidates {
        if source.contains(name) {
            let t = source.load_tensor(name, b)?;
            let squeezed = if t.shape.as_slice() == [shape2d[0], shape2d[1], 1, 1] {
                t.view_reshape(&shape2d)?
            } else {
                t
            };
            if squeezed.shape.as_slice() == shape2d {
                if squeezed.dtype == dt {
                    return Ok(squeezed);
                }
                let mut cast = b.alloc(squeezed.shape, dt)?;
                b.cast_dtype(&squeezed, &mut cast)?;
                return Ok(cast);
            }
        }
    }
    synth_tensor(b, &shape2d, default_scale, dt, salt)
}

fn add_channel_bias_4d(b: &dyn ComputeBackend, x: &mut Tensor, bias_vec: &Tensor) -> Result<()> {
    let batch = x.shape.dim(0)?;
    let ch = x.shape.dim(1)?;
    let hw = x.shape.dim(2)? * x.shape.dim(3)?;
    let dt = x.dtype;
    let es = dt.size_bytes();
    b.end_step_and_sync()?;
    let mut xb = b.copy_to_host(x)?;
    let bb = b.copy_to_host(bias_vec)?;
    let bv: Vec<f32> = (0..ch).map(|c| read_f32_elem(&bb, c, dt)).collect();
    for bi in 0..batch {
        for c in 0..ch {
            let add_v = bv[c];
            for yx in 0..hw {
                let idx = (bi * ch + c) * hw + yx;
                let v = read_f32_elem(&xb, idx, dt) + add_v;
                write_f32_elem(&mut xb, idx, dt, v);
            }
        }
    }
    let _ = es;
    b.begin_step()?;
    let updated = b.from_host_bytes(&xb, x.shape, dt)?;
    b.copy_tensor(&updated, x)
}

fn concat_nchw_channels(b: &dyn ComputeBackend, a: &Tensor, skip: &Tensor) -> Result<Tensor> {
    let batch = a.shape.dim(0)?;
    let ca = a.shape.dim(1)?;
    let cb = skip.shape.dim(1)?;
    let h = a.shape.dim(2)?;
    let w = a.shape.dim(3)?;
    let dt = a.dtype;
    let plane = h * w * dt.size_bytes();
    b.end_step_and_sync()?;
    let ab = b.copy_to_host(a)?;
    let sb = b.copy_to_host(skip)?;
    let mut out = Vec::with_capacity(ab.len() + sb.len());
    for bi in 0..batch {
        out.extend_from_slice(&ab[bi * ca * plane..(bi + 1) * ca * plane]);
        out.extend_from_slice(&sb[bi * cb * plane..(bi + 1) * cb * plane]);
    }
    b.begin_step()?;
    b.from_host_bytes(&out, Shape::new(&[batch, ca + cb, h, w])?, dt)
}

struct UNetResnetBlock2D {
    norm1_w: Tensor,
    norm1_b: Tensor,
    conv1_w: Tensor,
    conv1_b: Tensor,
    time_emb_w: Tensor,
    time_emb_b: Tensor,
    norm2_w: Tensor,
    norm2_b: Tensor,
    conv2_w: Tensor,
    conv2_b: Tensor,
    shortcut_w: Option<Tensor>,
    shortcut_b: Option<Tensor>,
    num_groups: usize,
}

impl UNetResnetBlock2D {
    fn from_synth(cin: usize, cout: usize, temb_dim: usize, ng: usize, b: &dyn ComputeBackend, dt: DType, salt: u64) -> Result<Self> {
        let g = ng.min(cin).min(cout).max(1);
        Ok(Self {
            norm1_w: synth_tensor(b, &[cin], 1.0, dt, 0)?,
            norm1_b: synth_tensor(b, &[cin], 0.0, dt, 0)?,
            conv1_w: synth_tensor(b, &[cout, cin, 3, 3], 0.02, dt, salt + 1)?,
            conv1_b: synth_tensor(b, &[cout], 0.0, dt, 0)?,
            time_emb_w: synth_tensor(b, &[cout, temb_dim], 0.02, dt, salt + 2)?,
            time_emb_b: synth_tensor(b, &[cout], 0.0, dt, 0)?,
            norm2_w: synth_tensor(b, &[cout], 1.0, dt, 0)?,
            norm2_b: synth_tensor(b, &[cout], 0.0, dt, 0)?,
            conv2_w: synth_tensor(b, &[cout, cout, 3, 3], 0.02, dt, salt + 3)?,
            conv2_b: synth_tensor(b, &[cout], 0.0, dt, 0)?,
            shortcut_w: if cin != cout {
                Some(synth_tensor(b, &[cout, cin, 1, 1], 0.02, dt, salt + 4)?)
            } else {
                None
            },
            shortcut_b: if cin != cout {
                Some(synth_tensor(b, &[cout], 0.0, dt, 0)?)
            } else {
                None
            },
            num_groups: g,
        })
    }

    fn load(source: &WeightSource, p: &str, cin: usize, cout: usize, temb_dim: usize, ng: usize, b: &dyn ComputeBackend, dt: DType, salt: u64) -> Result<Self> {
        let g = ng.min(cin).min(cout).max(1);
        Ok(Self {
            norm1_w: load_or(source, &[&format!("{p}.norm1.weight")], &[cin], 1.0, 0, b, dt)?,
            norm1_b: load_or(source, &[&format!("{p}.norm1.bias")], &[cin], 0.0, 0, b, dt)?,
            conv1_w: load_or(source, &[&format!("{p}.conv1.weight")], &[cout, cin, 3, 3], 0.02, salt + 1, b, dt)?,
            conv1_b: load_or(source, &[&format!("{p}.conv1.bias")], &[cout], 0.0, 0, b, dt)?,
            time_emb_w: load_or(source, &[&format!("{p}.time_emb_proj.weight")], &[cout, temb_dim], 0.02, salt + 2, b, dt)?,
            time_emb_b: load_or(source, &[&format!("{p}.time_emb_proj.bias")], &[cout], 0.0, 0, b, dt)?,
            norm2_w: load_or(source, &[&format!("{p}.norm2.weight")], &[cout], 1.0, 0, b, dt)?,
            norm2_b: load_or(source, &[&format!("{p}.norm2.bias")], &[cout], 0.0, 0, b, dt)?,
            conv2_w: load_or(source, &[&format!("{p}.conv2.weight")], &[cout, cout, 3, 3], 0.02, salt + 3, b, dt)?,
            conv2_b: load_or(source, &[&format!("{p}.conv2.bias")], &[cout], 0.0, 0, b, dt)?,
            shortcut_w: if cin != cout || source.contains(&format!("{p}.conv_shortcut.weight")) {
                Some(load_or(source, &[&format!("{p}.conv_shortcut.weight")], &[cout, cin, 1, 1], 0.02, salt + 4, b, dt)?)
            } else {
                None
            },
            shortcut_b: if cin != cout || source.contains(&format!("{p}.conv_shortcut.bias")) {
                Some(load_or(source, &[&format!("{p}.conv_shortcut.bias")], &[cout], 0.0, 0, b, dt)?)
            } else {
                None
            },
            num_groups: g,
        })
    }

    fn forward(&self, b: &dyn ComputeBackend, x: &Tensor, temb: &Tensor) -> Result<Tensor> {
        let batch = x.shape.dim(0)?;
        let c_in = x.shape.dim(1)?;
        let h = x.shape.dim(2)?;
        let w = x.shape.dim(3)?;
        let c_out = self.conv1_w.shape.dim(0)?;
        let dt = x.dtype;

        let mut h1 = b.alloc(x.shape, dt)?;
        b.group_norm(x, self.num_groups, Some(&self.norm1_w), Some(&self.norm1_b), 1e-6, &mut h1)?;
        b.silu_inplace(&mut h1)?;
        let mut c1 = b.alloc(Shape::new(&[batch, c_out, h, w])?, dt)?;
        b.conv2d(
            &h1,
            &self.conv1_w,
            Some(&self.conv1_b),
            Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 },
            &mut c1,
        )?;

        // Add time embedding projection: SiLU(temb) @ W^T + bias
        let mut ts = b.alloc(temb.shape, dt)?;
        b.copy_tensor(temb, &mut ts)?;
        b.silu_inplace(&mut ts)?;
        let mut tproj = b.alloc(Shape::new(&[1, c_out])?, dt)?;
        b.matmul(&ts, &self.time_emb_w, &mut tproj)?;
        b.add_bias_inplace(&mut tproj, &self.time_emb_b)?;
        add_channel_bias_4d(b, &mut c1, &tproj)?;

        let mut h2 = b.alloc(c1.shape, dt)?;
        b.group_norm(&c1, self.num_groups, Some(&self.norm2_w), Some(&self.norm2_b), 1e-6, &mut h2)?;
        b.silu_inplace(&mut h2)?;
        let mut c2 = b.alloc(Shape::new(&[batch, c_out, h, w])?, dt)?;
        b.conv2d(
            &h2,
            &self.conv2_w,
            Some(&self.conv2_b),
            Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 },
            &mut c2,
        )?;

        if let Some(sw) = &self.shortcut_w {
            let mut sc = b.alloc(Shape::new(&[batch, c_out, h, w])?, dt)?;
            b.conv2d(x, sw, self.shortcut_b.as_ref(), Conv2dParams::default(), &mut sc)?;
            b.add_inplace(&mut c2, &sc)?;
        } else if c_in == c_out {
            b.add_inplace(&mut c2, x)?;
        }
        Ok(c2)
    }
}

struct SpatialTransformerBlock {
    norm_w: Tensor,
    norm_b: Tensor,
    proj_in_w: Tensor,
    proj_in_b: Tensor,
    // BasicTransformerBlock
    ln1_w: Tensor,
    ln1_b: Tensor,
    q1_w: Tensor,
    k1_w: Tensor,
    v1_w: Tensor,
    o1_w: Tensor,
    ln2_w: Tensor,
    ln2_b: Tensor,
    q2_w: Tensor,
    k2_w: Tensor,
    v2_w: Tensor,
    o2_w: Tensor,
    ln3_w: Tensor,
    ln3_b: Tensor,
    ff_proj_w: Tensor, // [2 * ffn_dim, ch] GEGLU
    ff_out_w: Tensor,  // [ch, ffn_dim]
    proj_out_w: Tensor,
    proj_out_b: Tensor,
    num_groups: usize,
    num_heads: usize,
    ffn_dim: usize,
}

impl SpatialTransformerBlock {
    fn from_synth(ch: usize, cross_dim: usize, nh: usize, ng: usize, b: &dyn ComputeBackend, dt: DType, salt: u64) -> Result<Self> {
        let ffn_dim = ch * 2;
        let g = ng.min(ch).max(1);
        let heads = (1..=nh.max(1)).rev().find(|&k| ch % k == 0).unwrap_or(1);
        Ok(Self {
            norm_w: synth_tensor(b, &[ch], 1.0, dt, 0)?,
            norm_b: synth_tensor(b, &[ch], 0.0, dt, 0)?,
            proj_in_w: synth_tensor(b, &[ch, ch], 0.03, dt, salt + 1)?,
            proj_in_b: synth_tensor(b, &[ch], 0.0, dt, 0)?,
            ln1_w: synth_tensor(b, &[ch], 1.0, dt, 0)?,
            ln1_b: synth_tensor(b, &[ch], 0.0, dt, 0)?,
            q1_w: synth_tensor(b, &[ch, ch], 0.03, dt, salt + 2)?,
            k1_w: synth_tensor(b, &[ch, ch], 0.03, dt, salt + 3)?,
            v1_w: synth_tensor(b, &[ch, ch], 0.03, dt, salt + 4)?,
            o1_w: synth_tensor(b, &[ch, ch], 0.03, dt, salt + 5)?,
            ln2_w: synth_tensor(b, &[ch], 1.0, dt, 0)?,
            ln2_b: synth_tensor(b, &[ch], 0.0, dt, 0)?,
            q2_w: synth_tensor(b, &[ch, ch], 0.03, dt, salt + 6)?,
            k2_w: synth_tensor(b, &[ch, cross_dim], 0.03, dt, salt + 7)?,
            v2_w: synth_tensor(b, &[ch, cross_dim], 0.03, dt, salt + 8)?,
            o2_w: synth_tensor(b, &[ch, ch], 0.03, dt, salt + 9)?,
            ln3_w: synth_tensor(b, &[ch], 1.0, dt, 0)?,
            ln3_b: synth_tensor(b, &[ch], 0.0, dt, 0)?,
            ff_proj_w: synth_tensor(b, &[2 * ffn_dim, ch], 0.03, dt, salt + 10)?,
            ff_out_w: synth_tensor(b, &[ch, ffn_dim], 0.03, dt, salt + 11)?,
            proj_out_w: synth_tensor(b, &[ch, ch], 0.03, dt, salt + 12)?,
            proj_out_b: synth_tensor(b, &[ch], 0.0, dt, 0)?,
            num_groups: g,
            num_heads: heads,
            ffn_dim,
        })
    }

    fn load(source: &WeightSource, p: &str, ch: usize, cross_dim: usize, nh: usize, ng: usize, b: &dyn ComputeBackend, dt: DType, salt: u64) -> Result<Self> {
        let tb = format!("{p}.transformer_blocks.0");
        let ffn_dim = if source.contains(&format!("{tb}.ff.net.0.proj.weight")) {
            source.load_tensor(&format!("{tb}.ff.net.0.proj.weight"), b)?.shape.dim(0)? / 2
        } else {
            ch * 2
        };
        let g = ng.min(ch).max(1);
        let heads = (1..=nh.max(1)).rev().find(|&k| ch % k == 0).unwrap_or(1);
        Ok(Self {
            norm_w: load_or(source, &[&format!("{p}.norm.weight")], &[ch], 1.0, 0, b, dt)?,
            norm_b: load_or(source, &[&format!("{p}.norm.bias")], &[ch], 0.0, 0, b, dt)?,
            proj_in_w: load_squeeze_2d(source, &[&format!("{p}.proj_in.weight")], [ch, ch], 0.03, salt + 1, b, dt)?,
            proj_in_b: load_or(source, &[&format!("{p}.proj_in.bias")], &[ch], 0.0, 0, b, dt)?,
            ln1_w: load_or(source, &[&format!("{tb}.norm1.weight")], &[ch], 1.0, 0, b, dt)?,
            ln1_b: load_or(source, &[&format!("{tb}.norm1.bias")], &[ch], 0.0, 0, b, dt)?,
            q1_w: load_or(source, &[&format!("{tb}.attn1.to_q.weight")], &[ch, ch], 0.03, salt + 2, b, dt)?,
            k1_w: load_or(source, &[&format!("{tb}.attn1.to_k.weight")], &[ch, ch], 0.03, salt + 3, b, dt)?,
            v1_w: load_or(source, &[&format!("{tb}.attn1.to_v.weight")], &[ch, ch], 0.03, salt + 4, b, dt)?,
            o1_w: load_or(source, &[&format!("{tb}.attn1.to_out.0.weight")], &[ch, ch], 0.03, salt + 5, b, dt)?,
            ln2_w: load_or(source, &[&format!("{tb}.norm2.weight")], &[ch], 1.0, 0, b, dt)?,
            ln2_b: load_or(source, &[&format!("{tb}.norm2.bias")], &[ch], 0.0, 0, b, dt)?,
            q2_w: load_or(source, &[&format!("{tb}.attn2.to_q.weight"), "attn.to_q.weight"], &[ch, ch], 0.03, salt + 6, b, dt)?,
            k2_w: load_or(source, &[&format!("{tb}.attn2.to_k.weight"), "attn.to_k.weight"], &[ch, cross_dim], 0.03, salt + 7, b, dt)?,
            v2_w: load_or(source, &[&format!("{tb}.attn2.to_v.weight"), "attn.to_v.weight"], &[ch, cross_dim], 0.03, salt + 8, b, dt)?,
            o2_w: load_or(source, &[&format!("{tb}.attn2.to_out.0.weight"), "attn.to_out.weight"], &[ch, ch], 0.03, salt + 9, b, dt)?,
            ln3_w: load_or(source, &[&format!("{tb}.norm3.weight")], &[ch], 1.0, 0, b, dt)?,
            ln3_b: load_or(source, &[&format!("{tb}.norm3.bias")], &[ch], 0.0, 0, b, dt)?,
            ff_proj_w: load_or(source, &[&format!("{tb}.ff.net.0.proj.weight")], &[2 * ffn_dim, ch], 0.03, salt + 10, b, dt)?,
            ff_out_w: load_or(source, &[&format!("{tb}.ff.net.2.weight")], &[ch, ffn_dim], 0.03, salt + 11, b, dt)?,
            proj_out_w: load_squeeze_2d(source, &[&format!("{p}.proj_out.weight")], [ch, ch], 0.03, salt + 12, b, dt)?,
            proj_out_b: load_or(source, &[&format!("{p}.proj_out.bias")], &[ch], 0.0, 0, b, dt)?,
            num_groups: g,
            num_heads: heads,
            ffn_dim,
        })
    }

    fn forward(&self, b: &dyn ComputeBackend, x_nchw: &Tensor, text_cond: &Tensor) -> Result<Tensor> {
        let batch = x_nchw.shape.dim(0)?;
        let ch = x_nchw.shape.dim(1)?;
        let h = x_nchw.shape.dim(2)?;
        let w = x_nchw.shape.dim(3)?;
        let hw = h * w;
        let flat = batch * hw;
        let seq_txt = text_cond.shape.dim(1)?;
        let cross_dim = text_cond.shape.dim(2)?;
        let dt = x_nchw.dtype;
        let hd = ch / self.num_heads;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut gn = b.alloc(x_nchw.shape, dt)?;
        b.group_norm(x_nchw, self.num_groups, Some(&self.norm_w), Some(&self.norm_b), 1e-6, &mut gn)?;
        b.end_step_and_sync()?;
        let nhwc_bytes = permute_nchw_to_nhwc(&b.copy_to_host(&gn)?, batch, ch, h, w, dt.size_bytes());
        b.begin_step()?;

        let tok_in = b.from_host_bytes(&nhwc_bytes, Shape::new(&[flat, ch])?, dt)?;
        let mut x = b.alloc(Shape::new(&[flat, ch])?, dt)?;
        b.matmul(&tok_in, &self.proj_in_w, &mut x)?;
        b.add_bias_inplace(&mut x, &self.proj_in_b)?;

        let mut norm = b.alloc(Shape::new(&[flat, ch])?, dt)?;
        let mut q = b.alloc(Shape::new(&[flat, ch])?, dt)?;
        let mut k1 = b.alloc(Shape::new(&[flat, ch])?, dt)?;
        let mut v1 = b.alloc(Shape::new(&[flat, ch])?, dt)?;
        let mut ao1 = b.alloc(Shape::new(&[batch, hw, self.num_heads, hd])?, dt)?;
        let mut proj = b.alloc(Shape::new(&[flat, ch])?, dt)?;

        // 1. Self-Attention
        b.layer_norm(&x, Some(&self.ln1_w), Some(&self.ln1_b), 1e-5, &mut norm)?;
        b.matmul(&norm, &self.q1_w, &mut q)?;
        b.matmul(&norm, &self.k1_w, &mut k1)?;
        b.matmul(&norm, &self.v1_w, &mut v1)?;
        let q4 = q.view_reshape(&[batch, hw, self.num_heads, hd])?;
        let k4 = k1.view_reshape(&[batch, hw, self.num_heads, hd])?;
        let v4 = v1.view_reshape(&[batch, hw, self.num_heads, hd])?;
        b.full_attention(&q4, &k4, &v4, scale, false, &mut ao1)?;
        b.matmul(&ao1.view_reshape(&[flat, ch])?, &self.o1_w, &mut proj)?;
        b.add_inplace(&mut x, &proj)?;

        // 2. Cross-Attention with text_cond
        b.layer_norm(&x, Some(&self.ln2_w), Some(&self.ln2_b), 1e-5, &mut norm)?;
        b.matmul(&norm, &self.q2_w, &mut q)?;
        let txt_flat = text_cond.view_reshape(&[batch * seq_txt, cross_dim])?;
        let mut k2 = b.alloc(Shape::new(&[batch * seq_txt, ch])?, dt)?;
        let mut v2 = b.alloc(Shape::new(&[batch * seq_txt, ch])?, dt)?;
        b.matmul(&txt_flat, &self.k2_w, &mut k2)?;
        b.matmul(&txt_flat, &self.v2_w, &mut v2)?;
        let k2_4 = k2.view_reshape(&[batch, seq_txt, self.num_heads, hd])?;
        let v2_4 = v2.view_reshape(&[batch, seq_txt, self.num_heads, hd])?;
        b.full_attention(&q4, &k2_4, &v2_4, scale, false, &mut ao1)?;
        b.matmul(&ao1.view_reshape(&[flat, ch])?, &self.o2_w, &mut proj)?;
        b.add_inplace(&mut x, &proj)?;

        // 3. GEGLU FFN
        b.layer_norm(&x, Some(&self.ln3_w), Some(&self.ln3_b), 1e-5, &mut norm)?;
        let mut gu = b.alloc(Shape::new(&[flat, 2 * self.ffn_dim])?, dt)?;
        b.matmul(&norm, &self.ff_proj_w, &mut gu)?;
        let mut act = b.alloc(Shape::new(&[flat, self.ffn_dim])?, dt)?;
        b.gelu_mul(&gu, &mut act)?;
        b.matmul(&act, &self.ff_out_w, &mut proj)?;
        b.add_inplace(&mut x, &proj)?;

        let mut out_tok = b.alloc(Shape::new(&[flat, ch])?, dt)?;
        b.matmul(&x, &self.proj_out_w, &mut out_tok)?;
        b.add_bias_inplace(&mut out_tok, &self.proj_out_b)?;

        b.end_step_and_sync()?;
        let nchw_bytes = permute_nhwc_to_nchw(&b.copy_to_host(&out_tok)?, batch, ch, h, w, dt.size_bytes());
        b.begin_step()?;
        let mut out = b.from_host_bytes(&nchw_bytes, x_nchw.shape, dt)?;
        b.add_inplace(&mut out, x_nchw)?;
        Ok(out)
    }
}

struct DownBlock2D {
    resnets: Vec<UNetResnetBlock2D>,
    attentions: Vec<SpatialTransformerBlock>,
    downsample_w: Option<Tensor>,
    downsample_b: Option<Tensor>,
}

struct UpBlock2D {
    resnets: Vec<UNetResnetBlock2D>,
    attentions: Vec<SpatialTransformerBlock>,
    upsample_w: Option<Tensor>,
    upsample_b: Option<Tensor>,
}

/// Multi-resolution SD 1.5 / SDXL UNet2DConditionModel denoiser (Down + Mid + Up + Skip + Cross-Attn + GEGLU).
pub struct UNet2DConditionModel {
    pub cfg: UNetConfig,
    conv_in_w: Tensor,
    conv_in_b: Tensor,
    time_fc1_w: Tensor,
    time_fc1_b: Tensor,
    time_fc2_w: Tensor,
    time_fc2_b: Tensor,
    add_emb1_w: Option<Tensor>,
    add_emb2_w: Option<Tensor>,
    down_blocks: Vec<DownBlock2D>,
    mid_res1: UNetResnetBlock2D,
    mid_attn: SpatialTransformerBlock,
    mid_res2: UNetResnetBlock2D,
    up_blocks: Vec<UpBlock2D>,
    conv_norm_out_w: Tensor,
    conv_norm_out_b: Tensor,
    conv_out_w: Tensor,
    conv_out_b: Tensor,
    compute_dtype: DType,
}

impl UNet2DConditionModel {
    pub fn from_synthetic(cfg: UNetConfig, b: &dyn ComputeBackend, dt: DType) -> Result<Self> {
        let c0 = cfg.block_out_channels[0];
        let temb_dim = c0 * 2;
        let mut down_blocks = Vec::new();
        let mut skip_chs = vec![c0];
        let mut prev_c = c0;
        let num_levels = cfg.block_out_channels.len();

        for (i, &ch) in cfg.block_out_channels.iter().enumerate() {
            let mut resnets = Vec::new();
            let mut attentions = Vec::new();
            for j in 0..cfg.layers_per_block {
                let s = ((i * 10 + j + 1) * 53) as u64;
                resnets.push(UNetResnetBlock2D::from_synth(prev_c, ch, temb_dim, cfg.norm_num_groups, b, dt, s)?);
                attentions.push(SpatialTransformerBlock::from_synth(ch, cfg.cross_attention_dim, cfg.num_heads, cfg.norm_num_groups, b, dt, s + 20)?);
                skip_chs.push(ch);
                prev_c = ch;
            }
            let has_down = i + 1 < num_levels;
            if has_down {
                skip_chs.push(ch);
            }
            down_blocks.push(DownBlock2D {
                resnets,
                attentions,
                downsample_w: if has_down {
                    Some(synth_tensor(b, &[ch, ch, 3, 3], 0.02, dt, (i as u64 + 1) * 201)?)
                } else {
                    None
                },
                downsample_b: if has_down { Some(synth_tensor(b, &[ch], 0.0, dt, 0)?) } else { None },
            });
        }

        let mid_c = *cfg.block_out_channels.last().unwrap();
        let mid_res1 = UNetResnetBlock2D::from_synth(mid_c, mid_c, temb_dim, cfg.norm_num_groups, b, dt, 901)?;
        let mid_attn = SpatialTransformerBlock::from_synth(mid_c, cfg.cross_attention_dim, cfg.num_heads, cfg.norm_num_groups, b, dt, 921)?;
        let mid_res2 = UNetResnetBlock2D::from_synth(mid_c, mid_c, temb_dim, cfg.norm_num_groups, b, dt, 941)?;

        let rev: Vec<usize> = cfg.block_out_channels.iter().copied().rev().collect();
        let mut up_blocks = Vec::new();
        prev_c = mid_c;
        for (i, &ch) in rev.iter().enumerate() {
            let mut resnets = Vec::new();
            let mut attentions = Vec::new();
            for j in 0..=cfg.layers_per_block {
                let skip_c = skip_chs.pop().unwrap_or(ch);
                let s = ((i * 10 + j + 1) * 71 + 1000) as u64;
                resnets.push(UNetResnetBlock2D::from_synth(prev_c + skip_c, ch, temb_dim, cfg.norm_num_groups, b, dt, s)?);
                attentions.push(SpatialTransformerBlock::from_synth(ch, cfg.cross_attention_dim, cfg.num_heads, cfg.norm_num_groups, b, dt, s + 20)?);
                prev_c = ch;
            }
            let has_up = i + 1 < num_levels;
            up_blocks.push(UpBlock2D {
                resnets,
                attentions,
                upsample_w: if has_up {
                    Some(synth_tensor(b, &[ch, ch, 3, 3], 0.02, dt, (i as u64 + 1) * 301)?)
                } else {
                    None
                },
                upsample_b: if has_up { Some(synth_tensor(b, &[ch], 0.0, dt, 0)?) } else { None },
            });
        }

        let (add_emb1_w, add_emb2_w) = if let Some(aed) = cfg.addition_embed_dim {
            (
                Some(synth_tensor(b, &[temb_dim, aed], 0.02, dt, 501)?),
                Some(synth_tensor(b, &[temb_dim, temb_dim], 0.02, dt, 502)?),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            conv_in_w: synth_tensor(b, &[c0, cfg.in_channels, 3, 3], 0.02, dt, 11)?,
            conv_in_b: synth_tensor(b, &[c0], 0.0, dt, 0)?,
            time_fc1_w: synth_tensor(b, &[temb_dim, c0], 0.02, dt, 12)?,
            time_fc1_b: synth_tensor(b, &[temb_dim], 0.0, dt, 0)?,
            time_fc2_w: synth_tensor(b, &[temb_dim, temb_dim], 0.02, dt, 13)?,
            time_fc2_b: synth_tensor(b, &[temb_dim], 0.0, dt, 0)?,
            add_emb1_w,
            add_emb2_w,
            down_blocks,
            mid_res1,
            mid_attn,
            mid_res2,
            up_blocks,
            conv_norm_out_w: synth_tensor(b, &[c0], 1.0, dt, 0)?,
            conv_norm_out_b: synth_tensor(b, &[c0], 0.0, dt, 0)?,
            conv_out_w: synth_tensor(b, &[cfg.in_channels, c0, 3, 3], 0.02, dt, 14)?,
            conv_out_b: synth_tensor(b, &[cfg.in_channels], 0.0, dt, 0)?,
            cfg,
            compute_dtype: dt,
        })
    }

    pub fn load(cfg: UNetConfig, source: &WeightSource, b: &dyn ComputeBackend, dt: DType) -> Result<Self> {
        let c0 = cfg.block_out_channels[0];
        let temb_dim = if source.contains("time_embedding.linear_1.weight") {
            source.load_tensor("time_embedding.linear_1.weight", b)?.shape.dim(0)?
        } else {
            c0 * 2
        };

        let mut down_blocks = Vec::new();
        let mut skip_chs = vec![c0];
        let mut prev_c = c0;
        let num_levels = cfg.block_out_channels.len();

        for (i, &ch) in cfg.block_out_channels.iter().enumerate() {
            let mut resnets = Vec::new();
            let mut attentions = Vec::new();
            for j in 0..cfg.layers_per_block {
                let s = ((i * 10 + j + 1) * 53) as u64;
                resnets.push(UNetResnetBlock2D::load(
                    source,
                    &format!("down_blocks.{i}.resnets.{j}"),
                    prev_c,
                    ch,
                    temb_dim,
                    cfg.norm_num_groups,
                    b,
                    dt,
                    s,
                )?);
                attentions.push(SpatialTransformerBlock::load(
                    source,
                    &format!("down_blocks.{i}.attentions.{j}"),
                    ch,
                    cfg.cross_attention_dim,
                    cfg.num_heads,
                    cfg.norm_num_groups,
                    b,
                    dt,
                    s + 20,
                )?);
                skip_chs.push(ch);
                prev_c = ch;
            }
            let has_down = i + 1 < num_levels;
            if has_down {
                skip_chs.push(ch);
            }
            let dp = format!("down_blocks.{i}.downsamplers.0.conv");
            down_blocks.push(DownBlock2D {
                resnets,
                attentions,
                downsample_w: if has_down {
                    Some(load_or(source, &[&format!("{dp}.weight")], &[ch, ch, 3, 3], 0.02, (i as u64 + 1) * 201, b, dt)?)
                } else {
                    None
                },
                downsample_b: if has_down {
                    Some(load_or(source, &[&format!("{dp}.bias")], &[ch], 0.0, 0, b, dt)?)
                } else {
                    None
                },
            });
        }

        let mid_c = *cfg.block_out_channels.last().unwrap();
        let mid_res1 = UNetResnetBlock2D::load(source, "mid_block.resnets.0", mid_c, mid_c, temb_dim, cfg.norm_num_groups, b, dt, 901)?;
        let mid_attn = SpatialTransformerBlock::load(source, "mid_block.attentions.0", mid_c, cfg.cross_attention_dim, cfg.num_heads, cfg.norm_num_groups, b, dt, 921)?;
        let mid_res2 = UNetResnetBlock2D::load(source, "mid_block.resnets.1", mid_c, mid_c, temb_dim, cfg.norm_num_groups, b, dt, 941)?;

        let rev: Vec<usize> = cfg.block_out_channels.iter().copied().rev().collect();
        let mut up_blocks = Vec::new();
        prev_c = mid_c;
        for (i, &ch) in rev.iter().enumerate() {
            let mut resnets = Vec::new();
            let mut attentions = Vec::new();
            for j in 0..=cfg.layers_per_block {
                let skip_c = skip_chs.pop().unwrap_or(ch);
                let s = ((i * 10 + j + 1) * 71 + 1000) as u64;
                resnets.push(UNetResnetBlock2D::load(
                    source,
                    &format!("up_blocks.{i}.resnets.{j}"),
                    prev_c + skip_c,
                    ch,
                    temb_dim,
                    cfg.norm_num_groups,
                    b,
                    dt,
                    s,
                )?);
                attentions.push(SpatialTransformerBlock::load(
                    source,
                    &format!("up_blocks.{i}.attentions.{j}"),
                    ch,
                    cfg.cross_attention_dim,
                    cfg.num_heads,
                    cfg.norm_num_groups,
                    b,
                    dt,
                    s + 20,
                )?);
                prev_c = ch;
            }
            let has_up = i + 1 < num_levels;
            let up_p = format!("up_blocks.{i}.upsamplers.0.conv");
            up_blocks.push(UpBlock2D {
                resnets,
                attentions,
                upsample_w: if has_up {
                    Some(load_or(source, &[&format!("{up_p}.weight")], &[ch, ch, 3, 3], 0.02, (i as u64 + 1) * 301, b, dt)?)
                } else {
                    None
                },
                upsample_b: if has_up {
                    Some(load_or(source, &[&format!("{up_p}.bias")], &[ch], 0.0, 0, b, dt)?)
                } else {
                    None
                },
            });
        }

        let (add_emb1_w, add_emb2_w) = if let Some(aed) = cfg.addition_embed_dim {
            (
                Some(load_or(source, &["add_embedding.linear_1.weight"], &[temb_dim, aed], 0.02, 501, b, dt)?),
                Some(load_or(source, &["add_embedding.linear_2.weight"], &[temb_dim, temb_dim], 0.02, 502, b, dt)?),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            conv_in_w: load_or(source, &["conv_in.weight"], &[c0, cfg.in_channels, 3, 3], 0.02, 11, b, dt)?,
            conv_in_b: load_or(source, &["conv_in.bias"], &[c0], 0.0, 0, b, dt)?,
            time_fc1_w: load_or(source, &["time_embedding.linear_1.weight", "time_fc1.weight"], &[temb_dim, c0], 0.02, 12, b, dt)?,
            time_fc1_b: load_or(source, &["time_embedding.linear_1.bias"], &[temb_dim], 0.0, 0, b, dt)?,
            time_fc2_w: load_or(source, &["time_embedding.linear_2.weight", "time_fc2.weight"], &[temb_dim, temb_dim], 0.02, 13, b, dt)?,
            time_fc2_b: load_or(source, &["time_embedding.linear_2.bias"], &[temb_dim], 0.0, 0, b, dt)?,
            add_emb1_w,
            add_emb2_w,
            down_blocks,
            mid_res1,
            mid_attn,
            mid_res2,
            up_blocks,
            conv_norm_out_w: load_or(source, &["conv_norm_out.weight"], &[c0], 1.0, 0, b, dt)?,
            conv_norm_out_b: load_or(source, &["conv_norm_out.bias"], &[c0], 0.0, 0, b, dt)?,
            conv_out_w: load_or(source, &["conv_out.weight"], &[cfg.in_channels, c0, 3, 3], 0.02, 14, b, dt)?,
            conv_out_b: load_or(source, &["conv_out.bias"], &[cfg.in_channels], 0.0, 0, b, dt)?,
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
        text_cond: &Tensor,
        b: &dyn ComputeBackend,
    ) -> Result<Vec<f32>> {
        self.forward_with_cond(latent_f32, batch, h, w, timestep, text_cond, None, b)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_cond(
        &self,
        latent_f32: &[f32],
        batch: usize,
        h: usize,
        w: usize,
        timestep: f32,
        text_cond: &Tensor,
        pooled_cond: Option<&Tensor>,
        b: &dyn ComputeBackend,
    ) -> Result<Vec<f32>> {
        let dt = self.compute_dtype;
        let c0 = self.cfg.block_out_channels[0];
        let temb_dim = self.time_fc1_w.shape.dim(0)?;

        b.begin_step()?;
        let x_f32 = b.from_host_bytes(
            bytemuck::cast_slice(latent_f32),
            Shape::new(&[batch, self.cfg.in_channels, h, w])?,
            DType::F32,
        )?;
        let mut x = b.alloc(x_f32.shape, dt)?;
        b.cast_dtype(&x_f32, &mut x)?;

        // 1. Time + optional SDXL add_embedding
        let tvec = sinusoidal_timestep_embedding(timestep, c0);
        let tf32 = b.from_host_bytes(bytemuck::cast_slice(&tvec), Shape::new(&[1, c0])?, DType::F32)?;
        let mut t0 = b.alloc(Shape::new(&[1, c0])?, dt)?;
        b.cast_dtype(&tf32, &mut t0)?;
        let mut t1 = b.alloc(Shape::new(&[1, temb_dim])?, dt)?;
        b.matmul(&t0, &self.time_fc1_w, &mut t1)?;
        b.add_bias_inplace(&mut t1, &self.time_fc1_b)?;
        b.silu_inplace(&mut t1)?;
        let mut temb = b.alloc(Shape::new(&[1, temb_dim])?, dt)?;
        b.matmul(&t1, &self.time_fc2_w, &mut temb)?;
        b.add_bias_inplace(&mut temb, &self.time_fc2_b)?;

        if let (Some(a1), Some(a2), Some(pc)) = (&self.add_emb1_w, &self.add_emb2_w, pooled_cond) {
            let mut ah1 = b.alloc(Shape::new(&[1, temb_dim])?, dt)?;
            b.matmul(pc, a1, &mut ah1)?;
            b.silu_inplace(&mut ah1)?;
            let mut ah2 = b.alloc(Shape::new(&[1, temb_dim])?, dt)?;
            b.matmul(&ah1, a2, &mut ah2)?;
            b.add_inplace(&mut temb, &ah2)?;
        }

        // 2. Conv In
        let mut feat = b.alloc(Shape::new(&[batch, c0, h, w])?, dt)?;
        b.conv2d(
            &x,
            &self.conv_in_w,
            Some(&self.conv_in_b),
            Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 },
            &mut feat,
        )?;

        // 3. Down Path (saving skip residuals)
        let mut skips = vec![feat.clone()];
        for db in &self.down_blocks {
            for (r, attn) in db.resnets.iter().zip(&db.attentions) {
                feat = r.forward(b, &feat, &temb)?;
                feat = attn.forward(b, &feat, text_cond)?;
                skips.push(feat.clone());
            }
            if let Some(dw) = &db.downsample_w {
                let c = feat.shape.dim(1)?;
                let fh = feat.shape.dim(2)?;
                let fw = feat.shape.dim(3)?;
                let dh = (fh / 2).max(1);
                let dw_dim = (fw / 2).max(1);
                let mut down = b.alloc(Shape::new(&[batch, c, dh, dw_dim])?, dt)?;
                b.conv2d(
                    &feat,
                    dw,
                    db.downsample_b.as_ref(),
                    Conv2dParams { stride: [2, 2], padding: [1, 1], dilation: [1, 1], groups: 1 },
                    &mut down,
                )?;
                feat = down;
                skips.push(feat.clone());
            }
        }

        // 4. Mid Block
        feat = self.mid_res1.forward(b, &feat, &temb)?;
        feat = self.mid_attn.forward(b, &feat, text_cond)?;
        feat = self.mid_res2.forward(b, &feat, &temb)?;

        // 5. Up Path (concatenating skips)
        for ub in &self.up_blocks {
            for (r, attn) in ub.resnets.iter().zip(&ub.attentions) {
                if let Some(skip) = skips.pop() {
                    feat = concat_nchw_channels(b, &feat, &skip)?;
                }
                feat = r.forward(b, &feat, &temb)?;
                feat = attn.forward(b, &feat, text_cond)?;
            }
            if let Some(uw) = &ub.upsample_w {
                let c = feat.shape.dim(1)?;
                let fh = feat.shape.dim(2)?;
                let fw = feat.shape.dim(3)?;
                let mut up = b.alloc(Shape::new(&[batch, c, fh * 2, fw * 2])?, dt)?;
                b.upsample_nearest_2x(&feat, &mut up)?;
                let mut conv_up = b.alloc(up.shape, dt)?;
                b.conv2d(
                    &up,
                    uw,
                    ub.upsample_b.as_ref(),
                    Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 },
                    &mut conv_up,
                )?;
                feat = conv_up;
            }
        }

        // 6. Norm + SiLU + Conv Out
        let mut normed = b.alloc(feat.shape, dt)?;
        b.group_norm(
            &feat,
            self.cfg.norm_num_groups.min(c0).max(1),
            Some(&self.conv_norm_out_w),
            Some(&self.conv_norm_out_b),
            1e-6,
            &mut normed,
        )?;
        b.silu_inplace(&mut normed)?;

        let mut out_dt = b.alloc(Shape::new(&[batch, self.cfg.in_channels, h, w])?, dt)?;
        b.conv2d(
            &normed,
            &self.conv_out_w,
            Some(&self.conv_out_b),
            Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 },
            &mut out_dt,
        )?;
        let mut out_f32 = b.alloc(out_dt.shape, DType::F32)?;
        b.cast_dtype(&out_dt, &mut out_f32)?;
        b.end_step_and_sync()?;

        let bytes = b.copy_to_host(&out_f32)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }
}
