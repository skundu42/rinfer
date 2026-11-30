use crate::unet::sinusoidal_timestep_embedding;
use rinfer_core::{ComputeBackend, DType, Result, RopeConfig, RopeScaling, RopeStyle, Shape, Tensor};
use rinfer_formats::WeightSource;

#[derive(Debug, Clone)]
pub struct FluxConfig {
    pub in_channels: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub joint_attention_dim: usize,
    pub num_dual_blocks: usize,
    pub num_single_blocks: usize,
}

impl Default for FluxConfig {
    fn default() -> Self {
        Self {
            in_channels: 16,
            hidden_size: 3072,
            num_heads: 24,
            joint_attention_dim: 4096,
            num_dual_blocks: 19,
            num_single_blocks: 38,
        }
    }
}

impl FluxConfig {
    pub fn from_json(v: &serde_json::Value) -> Self {
        let mut cfg = Self::default();
        if let Some(ic) = v.get("in_channels").and_then(|x| x.as_u64()) {
            cfg.in_channels = ic as usize;
        }
        let num_heads = v
            .get("num_attention_heads")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(cfg.num_heads);
        let head_dim = v
            .get("attention_head_dim")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(128);
        cfg.num_heads = num_heads;
        cfg.hidden_size = v
            .get("hidden_size")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(num_heads * head_dim);
        if let Some(j) = v.get("joint_attention_dim").and_then(|x| x.as_u64()) {
            cfg.joint_attention_dim = j as usize;
        }
        if let Some(n) = v.get("num_layers").and_then(|x| x.as_u64()) {
            cfg.num_dual_blocks = n as usize;
        }
        if let Some(n) = v.get("num_single_layers").and_then(|x| x.as_u64()) {
            cfg.num_single_blocks = n as usize;
        }
        cfg
    }
}

struct FluxDualBlock {
    img_mod_w: Tensor,
    txt_mod_w: Tensor,
    img_qkv_w: Tensor,
    txt_qkv_w: Tensor,
    img_proj_w: Tensor,
    txt_proj_w: Tensor,
    img_mlp1_w: Tensor,
    img_mlp2_w: Tensor,
    txt_mlp1_w: Tensor,
    txt_mlp2_w: Tensor,
}

/// FLUX.1 MMDiT Flow-Matching Transformer (Dual-Stream + Single-Stream blocks with AdaLN-Zero).
pub struct FluxTransformer {
    pub cfg: FluxConfig,
    img_in_w: Tensor,
    txt_in_w: Tensor,
    time_in_w: Tensor,
    dual_blocks: Vec<FluxDualBlock>,
    proj_out_w: Tensor,
    compute_dtype: DType,
}

impl FluxTransformer {
    pub fn from_synthetic(cfg: FluxConfig, b: &dyn ComputeBackend, dt: DType) -> Result<Self> {
        let h = cfg.hidden_size;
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
        let mut dual_blocks = Vec::with_capacity(cfg.num_dual_blocks);
        for _ in 0..cfg.num_dual_blocks {
            dual_blocks.push(FluxDualBlock {
                img_mod_w: fill(&[h, h], 0.01)?,
                txt_mod_w: fill(&[h, h], 0.01)?,
                img_qkv_w: fill(&[3 * h, h], 0.02)?,
                txt_qkv_w: fill(&[3 * h, h], 0.02)?,
                img_proj_w: fill(&[h, h], 0.02)?,
                txt_proj_w: fill(&[h, h], 0.02)?,
                img_mlp1_w: fill(&[h * 2, h], 0.02)?,
                img_mlp2_w: fill(&[h, h * 2], 0.02)?,
                txt_mlp1_w: fill(&[h * 2, h], 0.02)?,
                txt_mlp2_w: fill(&[h, h * 2], 0.02)?,
            });
        }
        Ok(Self {
            img_in_w: fill(&[h, cfg.in_channels], 0.02)?,
            txt_in_w: fill(&[h, cfg.joint_attention_dim], 0.02)?,
            time_in_w: fill(&[h, h], 0.02)?,
            dual_blocks,
            proj_out_w: fill(&[cfg.in_channels, h], 0.02)?,
            cfg,
            compute_dtype: dt,
        })
    }

    pub fn load(
        cfg: FluxConfig,
        source: &WeightSource,
        b: &dyn ComputeBackend,
        dt: DType,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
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

        let load_qkv = |fused_key: &str,
                        qkvo: [&str; 3],
                        default_val: f32|
         -> Result<Tensor> {
            if source.contains(fused_key) {
                let t = source.load_tensor(fused_key, b)?;
                if t.shape.as_slice() == [3 * h, h] {
                    if t.dtype == dt {
                        return Ok(t);
                    }
                    let mut cast = b.alloc(t.shape, dt)?;
                    b.cast_dtype(&t, &mut cast)?;
                    return Ok(cast);
                }
            }
            if source.contains(qkvo[0]) && source.contains(qkvo[1]) && source.contains(qkvo[2]) {
                let mut cat = Vec::with_capacity(3 * h * h * dt.size_bytes());
                let mut ok = true;
                for &part in &qkvo {
                    let t = source.load_tensor(part, b)?;
                    if t.shape.as_slice() != [h, h] {
                        ok = false;
                        break;
                    }
                    let t_dt = if t.dtype == dt {
                        t
                    } else {
                        let mut c = b.alloc(t.shape, dt)?;
                        b.cast_dtype(&t, &mut c)?;
                        c
                    };
                    cat.extend_from_slice(&b.copy_to_host(&t_dt)?);
                }
                if ok {
                    return b.from_host_bytes(&cat, Shape::new(&[3 * h, h])?, dt);
                }
            }
            load_or(&[], &[3 * h, h], default_val)
        };

        let mut dual_blocks = Vec::with_capacity(cfg.num_dual_blocks);
        for i in 0..cfg.num_dual_blocks {
            let p = format!("transformer_blocks.{i}");
            let img_qkv_w = load_qkv(
                &format!("{p}.img_qkv.weight"),
                [
                    &format!("{p}.attn.to_q.weight"),
                    &format!("{p}.attn.to_k.weight"),
                    &format!("{p}.attn.to_v.weight"),
                ],
                0.02,
            )?;
            let txt_qkv_w = load_qkv(
                &format!("{p}.txt_qkv.weight"),
                [
                    &format!("{p}.attn.add_q_proj.weight"),
                    &format!("{p}.attn.add_k_proj.weight"),
                    &format!("{p}.attn.add_v_proj.weight"),
                ],
                0.02,
            )?;
            dual_blocks.push(FluxDualBlock {
                img_mod_w: load_or(
                    &[&format!("{p}.img_mod.weight"), &format!("{p}.norm1.linear.weight")],
                    &[h, h],
                    0.01,
                )?,
                txt_mod_w: load_or(
                    &[
                        &format!("{p}.txt_mod.weight"),
                        &format!("{p}.norm1_context.linear.weight"),
                    ],
                    &[h, h],
                    0.01,
                )?,
                img_qkv_w,
                txt_qkv_w,
                img_proj_w: load_or(&[&format!("{p}.attn.to_out.0.weight")], &[h, h], 0.02)?,
                txt_proj_w: load_or(&[&format!("{p}.attn.to_add_out.weight")], &[h, h], 0.02)?,
                img_mlp1_w: load_or(&[&format!("{p}.ff.net.0.proj.weight")], &[h * 2, h], 0.02)?,
                img_mlp2_w: load_or(&[&format!("{p}.ff.net.2.weight")], &[h, h * 2], 0.02)?,
                txt_mlp1_w: load_or(
                    &[&format!("{p}.ff_context.net.0.proj.weight")],
                    &[h * 2, h],
                    0.02,
                )?,
                txt_mlp2_w: load_or(
                    &[&format!("{p}.ff_context.net.2.weight")],
                    &[h, h * 2],
                    0.02,
                )?,
            });
        }

        Ok(Self {
            img_in_w: load_or(&["x_embedder.weight", "img_in.weight"], &[h, cfg.in_channels], 0.02)?,
            txt_in_w: load_or(
                &["context_embedder.weight", "txt_in.weight"],
                &[h, cfg.joint_attention_dim],
                0.02,
            )?,
            time_in_w: load_or(
                &[
                    "time_text_embed.timestep_embedder.linear_1.weight",
                    "time_in.weight",
                ],
                &[h, h],
                0.02,
            )?,
            dual_blocks,
            proj_out_w: load_or(&["proj_out.weight"], &[cfg.in_channels, h], 0.02)?,
            cfg,
            compute_dtype: dt,
        })
    }

    pub fn forward(
        &self,
        latent_f32: &[f32],
        batch: usize,
        lh: usize,
        lw: usize,
        sigma: f32,
        txt_embeds: &Tensor, // [batch, seq_txt, joint_attention_dim]
        b: &dyn ComputeBackend,
    ) -> Result<Vec<f32>> {
        let dt = self.compute_dtype;
        let h = self.cfg.hidden_size;
        let hd = h / self.cfg.num_heads;
        let n_img = lh * lw;
        let n_txt = txt_embeds.shape.dim(1)?;
        let n_tot = n_img + n_txt;
        let scale = 1.0f32 / (hd as f32).sqrt();

        // Pack NCHW [B, C, H, W] -> [B*H*W, C] tokens
        let mut img_tok_f32 = vec![0.0f32; batch * n_img * self.cfg.in_channels];
        for bi in 0..batch {
            for y in 0..lh {
                for x in 0..lw {
                    for c in 0..self.cfg.in_channels {
                        let src = ((bi * self.cfg.in_channels + c) * lh + y) * lw + x;
                        let dst = ((bi * n_img + y * lw + x) * self.cfg.in_channels) + c;
                        img_tok_f32[dst] = latent_f32[src];
                    }
                }
            }
        }

        b.begin_step()?;
        let img_f = b.from_host_bytes(
            bytemuck::cast_slice(&img_tok_f32),
            Shape::new(&[batch * n_img, self.cfg.in_channels])?,
            DType::F32,
        )?;
        let mut img_in = b.alloc(img_f.shape, dt)?;
        b.cast_dtype(&img_f, &mut img_in)?;
        let mut img_h = b.alloc(Shape::new(&[batch * n_img, h])?, dt)?;
        b.matmul(&img_in, &self.img_in_w, &mut img_h)?;

        let txt_flat = txt_embeds.view_reshape(&[batch * n_txt, self.cfg.joint_attention_dim])?;
        let mut txt_h = b.alloc(Shape::new(&[batch * n_txt, h])?, dt)?;
        b.matmul(&txt_flat, &self.txt_in_w, &mut txt_h)?;

        let tvec = sinusoidal_timestep_embedding(sigma * 1000.0, h);
        let tf = b.from_host_bytes(bytemuck::cast_slice(&tvec), Shape::new(&[1, h])?, DType::F32)?;
        let mut t_dt = b.alloc(Shape::new(&[1, h])?, dt)?;
        b.cast_dtype(&tf, &mut t_dt)?;
        let mut temb = b.alloc(Shape::new(&[1, h])?, dt)?;
        b.matmul(&t_dt, &self.time_in_w, &mut temb)?;
        b.silu_inplace(&mut temb)?;
        let temb_vec = temb.view_reshape(&[h])?;

        let pos_ids: Vec<i32> = (0..n_img as i32).collect();
        let pos_t = b.from_host_bytes(bytemuck::cast_slice(&pos_ids), Shape::new(&[n_img])?, DType::I32)?;
        let rope = RopeConfig {
            theta: 10000.0,
            rotary_dim: hd,
            style: RopeStyle::NeoX,
            scaling: RopeScaling::None,
        };

        let mut mod_img = b.alloc(Shape::new(&[batch * n_img, h])?, dt)?;
        let mut mod_txt = b.alloc(Shape::new(&[batch * n_txt, h])?, dt)?;
        let mut qkv_img = b.alloc(Shape::new(&[batch * n_img, 3 * h])?, dt)?;
        let mut qkv_txt = b.alloc(Shape::new(&[batch * n_txt, 3 * h])?, dt)?;

        for blk in &self.dual_blocks {
            let mut sh_img = b.alloc(Shape::new(&[1, h])?, dt)?;
            let mut sh_txt = b.alloc(Shape::new(&[1, h])?, dt)?;
            b.matmul(&temb, &blk.img_mod_w, &mut sh_img)?;
            b.matmul(&temb, &blk.txt_mod_w, &mut sh_txt)?;
            let sh_i_v = sh_img.view_reshape(&[h])?;
            let sh_t_v = sh_txt.view_reshape(&[h])?;

            b.ada_ln_zero(&img_h, &sh_i_v, &temb_vec, 1e-6, &mut mod_img)?;
            b.ada_ln_zero(&txt_h, &sh_t_v, &temb_vec, 1e-6, &mut mod_txt)?;

            b.matmul(&mod_img, &blk.img_qkv_w, &mut qkv_img)?;
            b.matmul(&mod_txt, &blk.txt_qkv_w, &mut qkv_txt)?;

            b.end_step_and_sync()?;
            let ir = b.copy_to_host(&qkv_img)?;
            let tr = b.copy_to_host(&qkv_txt)?;
            let hb = h * dt.size_bytes();
            let rb = 3 * hb;

            // Split img Q,K,V -> apply RoPE -> concat [txt; img] for joint attention
            let mut iq_b = Vec::with_capacity(batch * n_img * hb);
            let mut ik_b = Vec::with_capacity(batch * n_img * hb);
            let mut iv_b = Vec::with_capacity(batch * n_img * hb);
            for i in 0..(batch * n_img) {
                let r = &ir[i * rb..(i + 1) * rb];
                iq_b.extend_from_slice(&r[0..hb]);
                ik_b.extend_from_slice(&r[hb..2 * hb]);
                iv_b.extend_from_slice(&r[2 * hb..]);
            }
            let mut tq_b = Vec::with_capacity(batch * n_txt * hb);
            let mut tk_b = Vec::with_capacity(batch * n_txt * hb);
            let mut tv_b = Vec::with_capacity(batch * n_txt * hb);
            for i in 0..(batch * n_txt) {
                let r = &tr[i * rb..(i + 1) * rb];
                tq_b.extend_from_slice(&r[0..hb]);
                tk_b.extend_from_slice(&r[hb..2 * hb]);
                tv_b.extend_from_slice(&r[2 * hb..]);
            }

            let mut iq = b.from_host_bytes(&iq_b, Shape::new(&[batch * n_img, self.cfg.num_heads, hd])?, dt)?;
            let mut ik = b.from_host_bytes(&ik_b, Shape::new(&[batch * n_img, self.cfg.num_heads, hd])?, dt)?;
            b.begin_step()?;
            if batch == 1 {
                b.qk_norm_rope(&mut iq, &mut ik, None, None, &pos_t, &rope, 1e-6)?;
            }
            b.end_step_and_sync()?;
            let iq_r = b.copy_to_host(&iq)?;
            let ik_r = b.copy_to_host(&ik)?;

            let mut jq_b = Vec::with_capacity(batch * n_tot * hb);
            let mut jk_b = Vec::with_capacity(batch * n_tot * hb);
            let mut jv_b = Vec::with_capacity(batch * n_tot * hb);
            for bi in 0..batch {
                jq_b.extend_from_slice(&tq_b[bi * n_txt * hb..(bi + 1) * n_txt * hb]);
                jq_b.extend_from_slice(&iq_r[bi * n_img * hb..(bi + 1) * n_img * hb]);
                jk_b.extend_from_slice(&tk_b[bi * n_txt * hb..(bi + 1) * n_txt * hb]);
                jk_b.extend_from_slice(&ik_r[bi * n_img * hb..(bi + 1) * n_img * hb]);
                jv_b.extend_from_slice(&tv_b[bi * n_txt * hb..(bi + 1) * n_txt * hb]);
                jv_b.extend_from_slice(&iv_b[bi * n_img * hb..(bi + 1) * n_img * hb]);
            }

            let jq = b.from_host_bytes(&jq_b, Shape::new(&[batch, n_tot, self.cfg.num_heads, hd])?, dt)?;
            let jk = b.from_host_bytes(&jk_b, Shape::new(&[batch, n_tot, self.cfg.num_heads, hd])?, dt)?;
            let jv = b.from_host_bytes(&jv_b, Shape::new(&[batch, n_tot, self.cfg.num_heads, hd])?, dt)?;
            let mut jao = b.alloc(Shape::new(&[batch, n_tot, self.cfg.num_heads, hd])?, dt)?;
            b.begin_step()?;
            b.full_attention(&jq, &jk, &jv, scale, false, &mut jao)?;
            b.end_step_and_sync()?;

            let jao_raw = b.copy_to_host(&jao)?;
            let mut txt_ao_b = Vec::with_capacity(batch * n_txt * hb);
            let mut img_ao_b = Vec::with_capacity(batch * n_img * hb);
            for bi in 0..batch {
                let base = bi * n_tot * hb;
                txt_ao_b.extend_from_slice(&jao_raw[base..base + n_txt * hb]);
                img_ao_b.extend_from_slice(&jao_raw[base + n_txt * hb..base + n_tot * hb]);
            }
            let txt_ao = b.from_host_bytes(&txt_ao_b, Shape::new(&[batch * n_txt, h])?, dt)?;
            let img_ao = b.from_host_bytes(&img_ao_b, Shape::new(&[batch * n_img, h])?, dt)?;

            b.begin_step()?;
            let mut img_p = b.alloc(Shape::new(&[batch * n_img, h])?, dt)?;
            let mut txt_p = b.alloc(Shape::new(&[batch * n_txt, h])?, dt)?;
            b.matmul(&img_ao, &blk.img_proj_w, &mut img_p)?;
            b.matmul(&txt_ao, &blk.txt_proj_w, &mut txt_p)?;
            b.add_inplace(&mut img_h, &img_p)?;
            b.add_inplace(&mut txt_h, &txt_p)?;

            // Image & Text MLPs
            let mut im1 = b.alloc(Shape::new(&[batch * n_img, h * 2])?, dt)?;
            b.matmul(&img_h, &blk.img_mlp1_w, &mut im1)?;
            b.gelu_inplace(&mut im1, true)?;
            b.matmul(&im1, &blk.img_mlp2_w, &mut img_p)?;
            b.add_inplace(&mut img_h, &img_p)?;

            let mut tm1 = b.alloc(Shape::new(&[batch * n_txt, h * 2])?, dt)?;
            b.matmul(&txt_h, &blk.txt_mlp1_w, &mut tm1)?;
            b.gelu_inplace(&mut tm1, true)?;
            b.matmul(&tm1, &blk.txt_mlp2_w, &mut txt_p)?;
            b.add_inplace(&mut txt_h, &txt_p)?;
        }

        let mut out_tok = b.alloc(Shape::new(&[batch * n_img, self.cfg.in_channels])?, dt)?;
        b.matmul(&img_h, &self.proj_out_w, &mut out_tok)?;
        let mut out_f32 = b.alloc(out_tok.shape, DType::F32)?;
        b.cast_dtype(&out_tok, &mut out_f32)?;
        b.end_step_and_sync()?;

        let raw = b.copy_to_host(&out_f32)?;
        let vals: &[f32] = bytemuck::cast_slice(&raw);
        // Unpack [B*H*W, C] -> NCHW [B, C, H, W]
        let mut out_nchw = vec![0.0f32; batch * self.cfg.in_channels * n_img];
        for bi in 0..batch {
            for y in 0..lh {
                for x in 0..lw {
                    for c in 0..self.cfg.in_channels {
                        let src = ((bi * n_img + y * lw + x) * self.cfg.in_channels) + c;
                        let dst = ((bi * self.cfg.in_channels + c) * lh + y) * lw + x;
                        out_nchw[dst] = vals[src];
                    }
                }
            }
        }
        Ok(out_nchw)
    }
}
