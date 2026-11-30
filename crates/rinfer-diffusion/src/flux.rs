use crate::unet::sinusoidal_timestep_embedding;
use rinfer_core::{
    read_f32_elem, write_f32_elem, ComputeBackend, DType, Result, RopeConfig, RopeScaling,
    RopeStyle, Shape, Tensor,
};
use rinfer_formats::WeightSource;

#[derive(Debug, Clone)]
pub struct FluxConfig {
    pub in_channels: usize,
    pub patch_size: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub joint_attention_dim: usize,
    pub pooled_projection_dim: usize,
    pub guidance_embeds: bool,
    pub num_dual_blocks: usize,
    pub num_single_blocks: usize,
    pub mlp_ratio: usize,
}

impl Default for FluxConfig {
    fn default() -> Self {
        Self {
            in_channels: 16,
            patch_size: 2,
            hidden_size: 3072,
            num_heads: 24,
            joint_attention_dim: 4096,
            pooled_projection_dim: 768,
            guidance_embeds: true,
            num_dual_blocks: 19,
            num_single_blocks: 38,
            mlp_ratio: 4,
        }
    }
}

impl FluxConfig {
    pub fn from_json(v: &serde_json::Value) -> Self {
        let mut cfg = Self::default();
        if let Some(ic) = v.get("in_channels").and_then(|x| x.as_u64()) {
            // Diffusers config stores packed in_channels (= 64 = 16 * 2 * 2)
            cfg.in_channels = if ic == 64 { 16 } else { ic as usize };
        }
        if let Some(ps) = v.get("patch_size").and_then(|x| x.as_u64()) {
            cfg.patch_size = (ps as usize).max(1);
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
        if let Some(p) = v.get("pooled_projection_dim").and_then(|x| x.as_u64()) {
            cfg.pooled_projection_dim = p as usize;
        }
        if let Some(g) = v.get("guidance_embeds").and_then(|x| x.as_bool()) {
            cfg.guidance_embeds = g;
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

fn load_qkv(
    source: &WeightSource,
    fused_key: &str,
    qkv_keys: [&str; 3],
    h: usize,
    salt: u64,
    b: &dyn ComputeBackend,
    dt: DType,
) -> Result<Tensor> {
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
    if source.contains(qkv_keys[0]) && source.contains(qkv_keys[1]) && source.contains(qkv_keys[2]) {
        let mut cat = Vec::with_capacity(3 * h * h * dt.size_bytes());
        let mut ok = true;
        for &part in &qkv_keys {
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
    synth_tensor(b, &[3 * h, h], 0.03, dt, salt)
}

/// Applies `dst += src * gate` where `gate` is `[B, H]` mapped across `[B*seq, H]`.
fn gated_residual(
    b: &dyn ComputeBackend,
    dst: &mut Tensor,
    src: &Tensor,
    gate: &Tensor,
    batch: usize,
) -> Result<()> {
    let total = dst.shape.dim(0)?;
    let h = dst.shape.dim(1)?;
    let seq = total / batch.max(1);
    let dt = dst.dtype;
    b.end_step_and_sync()?;
    let mut db = b.copy_to_host(dst)?;
    let sb = b.copy_to_host(src)?;
    let gb = b.copy_to_host(gate)?;
    let g_rows = gate.shape.dim(0)?;
    for bi in 0..batch {
        let gr = bi.min(g_rows - 1);
        for ti in 0..seq {
            let row = bi * seq + ti;
            for c in 0..h {
                let idx = row * h + c;
                let g_val = read_f32_elem(&gb, gr * h + c, dt);
                let val = read_f32_elem(&db, idx, dt) + g_val * read_f32_elem(&sb, idx, dt);
                write_f32_elem(&mut db, idx, dt, val);
            }
        }
    }
    b.begin_step()?;
    let updated = b.from_host_bytes(&db, dst.shape, dt)?;
    b.copy_tensor(&updated, dst)
}

struct FluxDualBlock {
    img_mod_w: Tensor, // [6*H, H] or [H, H]
    txt_mod_w: Tensor,
    img_qkv_w: Tensor,
    txt_qkv_w: Tensor,
    norm_q_w: Tensor,
    norm_k_w: Tensor,
    norm_added_q_w: Tensor,
    norm_added_k_w: Tensor,
    img_proj_w: Tensor,
    txt_proj_w: Tensor,
    img_mlp1_w: Tensor,
    img_mlp2_w: Tensor,
    txt_mlp1_w: Tensor,
    txt_mlp2_w: Tensor,
}

struct FluxSingleBlock {
    mod_w: Tensor,      // [3*H, H]
    to_qkv_w: Tensor,   // [3*H, H]
    to_mlp_w: Tensor,   // [H * mlp_ratio, H]
    norm_q_w: Tensor,   // [hd]
    norm_k_w: Tensor,   // [hd]
    proj_out_w: Tensor, // [H, H + H * mlp_ratio]
}

/// FLUX.1 MMDiT Flow-Matching Transformer:
/// - 2×2 Patchify / Unpatchify
/// - Timestep + Guidance + Pooled CLIP Text vector conditioning
/// - Dual-Stream & Single-Stream blocks with AdaLN-Zero, QK-RMSNorm, batched 2D Axial RoPE
pub struct FluxTransformer {
    pub cfg: FluxConfig,
    img_in_w: Tensor,
    txt_in_w: Tensor,
    time_in1_w: Tensor,
    time_in2_w: Tensor,
    guidance_in1_w: Option<Tensor>,
    guidance_in2_w: Option<Tensor>,
    vector_in1_w: Option<Tensor>,
    vector_in2_w: Option<Tensor>,
    dual_blocks: Vec<FluxDualBlock>,
    single_blocks: Vec<FluxSingleBlock>,
    norm_out_mod_w: Tensor,
    proj_out_w: Tensor,
    compute_dtype: DType,
}

impl FluxTransformer {
    pub fn from_synthetic(cfg: FluxConfig, b: &dyn ComputeBackend, dt: DType) -> Result<Self> {
        let h = cfg.hidden_size;
        let hd = (h / cfg.num_heads.max(1)).max(1);
        let packed_c = cfg.in_channels * cfg.patch_size * cfg.patch_size;
        let mlp_dim = h * cfg.mlp_ratio.max(1);

        let mut dual_blocks = Vec::with_capacity(cfg.num_dual_blocks);
        for i in 0..cfg.num_dual_blocks {
            let s = (i as u64 + 1) * 100;
            dual_blocks.push(FluxDualBlock {
                img_mod_w: synth_tensor(b, &[6 * h, h], 0.02, dt, s + 1)?,
                txt_mod_w: synth_tensor(b, &[6 * h, h], 0.02, dt, s + 2)?,
                img_qkv_w: synth_tensor(b, &[3 * h, h], 0.03, dt, s + 3)?,
                txt_qkv_w: synth_tensor(b, &[3 * h, h], 0.03, dt, s + 4)?,
                norm_q_w: synth_tensor(b, &[hd], 1.0, dt, 0)?,
                norm_k_w: synth_tensor(b, &[hd], 1.0, dt, 0)?,
                norm_added_q_w: synth_tensor(b, &[hd], 1.0, dt, 0)?,
                norm_added_k_w: synth_tensor(b, &[hd], 1.0, dt, 0)?,
                img_proj_w: synth_tensor(b, &[h, h], 0.03, dt, s + 5)?,
                txt_proj_w: synth_tensor(b, &[h, h], 0.03, dt, s + 6)?,
                img_mlp1_w: synth_tensor(b, &[mlp_dim, h], 0.03, dt, s + 7)?,
                img_mlp2_w: synth_tensor(b, &[h, mlp_dim], 0.03, dt, s + 8)?,
                txt_mlp1_w: synth_tensor(b, &[mlp_dim, h], 0.03, dt, s + 9)?,
                txt_mlp2_w: synth_tensor(b, &[h, mlp_dim], 0.03, dt, s + 10)?,
            });
        }

        let mut single_blocks = Vec::with_capacity(cfg.num_single_blocks);
        for i in 0..cfg.num_single_blocks {
            let s = (i as u64 + 1) * 100 + 5000;
            single_blocks.push(FluxSingleBlock {
                mod_w: synth_tensor(b, &[3 * h, h], 0.02, dt, s + 1)?,
                to_qkv_w: synth_tensor(b, &[3 * h, h], 0.03, dt, s + 2)?,
                to_mlp_w: synth_tensor(b, &[mlp_dim, h], 0.03, dt, s + 3)?,
                norm_q_w: synth_tensor(b, &[hd], 1.0, dt, 0)?,
                norm_k_w: synth_tensor(b, &[hd], 1.0, dt, 0)?,
                proj_out_w: synth_tensor(b, &[h, h + mlp_dim], 0.02, dt, s + 4)?,
            });
        }

        Ok(Self {
            img_in_w: synth_tensor(b, &[h, packed_c], 0.03, dt, 11)?,
            txt_in_w: synth_tensor(b, &[h, cfg.joint_attention_dim], 0.03, dt, 12)?,
            time_in1_w: synth_tensor(b, &[h, h], 0.03, dt, 13)?,
            time_in2_w: synth_tensor(b, &[h, h], 0.03, dt, 14)?,
            guidance_in1_w: if cfg.guidance_embeds {
                Some(synth_tensor(b, &[h, h], 0.03, dt, 15)?)
            } else {
                None
            },
            guidance_in2_w: if cfg.guidance_embeds {
                Some(synth_tensor(b, &[h, h], 0.03, dt, 16)?)
            } else {
                None
            },
            vector_in1_w: Some(synth_tensor(b, &[h, cfg.pooled_projection_dim], 0.03, dt, 17)?),
            vector_in2_w: Some(synth_tensor(b, &[h, h], 0.03, dt, 18)?),
            dual_blocks,
            single_blocks,
            norm_out_mod_w: synth_tensor(b, &[2 * h, h], 0.02, dt, 19)?,
            proj_out_w: synth_tensor(b, &[packed_c, h], 0.03, dt, 20)?,
            cfg,
            compute_dtype: dt,
        })
    }

    pub fn load(mut cfg: FluxConfig, source: &WeightSource, b: &dyn ComputeBackend, dt: DType) -> Result<Self> {
        let h = cfg.hidden_size;
        let hd = (h / cfg.num_heads.max(1)).max(1);
        let packed_c = cfg.in_channels * cfg.patch_size * cfg.patch_size;

        // Detect MLP ratio from checkpoint if block 0 exists
        if source.contains("transformer_blocks.0.ff.net.0.proj.weight") {
            let r = source
                .load_tensor("transformer_blocks.0.ff.net.0.proj.weight", b)?
                .shape
                .dim(0)?;
            cfg.mlp_ratio = (r / h.max(1)).max(1);
        }
        let mlp_dim = h * cfg.mlp_ratio.max(1);

        let mut dual_blocks = Vec::with_capacity(cfg.num_dual_blocks);
        for i in 0..cfg.num_dual_blocks {
            let p = format!("transformer_blocks.{i}");
            let s = (i as u64 + 1) * 100;
            let img_qkv_w = load_qkv(
                source,
                &format!("{p}.img_qkv.weight"),
                [&format!("{p}.attn.to_q.weight"), &format!("{p}.attn.to_k.weight"), &format!("{p}.attn.to_v.weight")],
                h, s + 3, b, dt,
            )?;
            let txt_qkv_w = load_qkv(
                source,
                &format!("{p}.txt_qkv.weight"),
                [&format!("{p}.attn.add_q_proj.weight"), &format!("{p}.attn.add_k_proj.weight"), &format!("{p}.attn.add_v_proj.weight")],
                h, s + 4, b, dt,
            )?;
            dual_blocks.push(FluxDualBlock {
                img_mod_w: load_or(source, &[&format!("{p}.norm1.linear.weight"), &format!("{p}.img_mod.weight")], &[6 * h, h], 0.02, s + 1, b, dt)?,
                txt_mod_w: load_or(source, &[&format!("{p}.norm1_context.linear.weight"), &format!("{p}.txt_mod.weight")], &[6 * h, h], 0.02, s + 2, b, dt)?,
                img_qkv_w,
                txt_qkv_w,
                norm_q_w: load_or(source, &[&format!("{p}.attn.norm_q.weight")], &[hd], 1.0, 0, b, dt)?,
                norm_k_w: load_or(source, &[&format!("{p}.attn.norm_k.weight")], &[hd], 1.0, 0, b, dt)?,
                norm_added_q_w: load_or(source, &[&format!("{p}.attn.norm_added_q.weight")], &[hd], 1.0, 0, b, dt)?,
                norm_added_k_w: load_or(source, &[&format!("{p}.attn.norm_added_k.weight")], &[hd], 1.0, 0, b, dt)?,
                img_proj_w: load_or(source, &[&format!("{p}.attn.to_out.0.weight")], &[h, h], 0.03, s + 5, b, dt)?,
                txt_proj_w: load_or(source, &[&format!("{p}.attn.to_add_out.weight")], &[h, h], 0.03, s + 6, b, dt)?,
                img_mlp1_w: load_or(source, &[&format!("{p}.ff.net.0.proj.weight")], &[mlp_dim, h], 0.03, s + 7, b, dt)?,
                img_mlp2_w: load_or(source, &[&format!("{p}.ff.net.2.weight")], &[h, mlp_dim], 0.03, s + 8, b, dt)?,
                txt_mlp1_w: load_or(source, &[&format!("{p}.ff_context.net.0.proj.weight")], &[mlp_dim, h], 0.03, s + 9, b, dt)?,
                txt_mlp2_w: load_or(source, &[&format!("{p}.ff_context.net.2.weight")], &[h, mlp_dim], 0.03, s + 10, b, dt)?,
            });
        }

        let mut single_blocks = Vec::with_capacity(cfg.num_single_blocks);
        for i in 0..cfg.num_single_blocks {
            let p = format!("single_transformer_blocks.{i}");
            let s = (i as u64 + 1) * 100 + 5000;
            let to_qkv_w = load_qkv(
                source,
                &format!("{p}.qkv.weight"),
                [&format!("{p}.attn.to_q.weight"), &format!("{p}.attn.to_k.weight"), &format!("{p}.attn.to_v.weight")],
                h, s + 2, b, dt,
            )?;
            single_blocks.push(FluxSingleBlock {
                mod_w: load_or(source, &[&format!("{p}.norm.linear.weight")], &[3 * h, h], 0.02, s + 1, b, dt)?,
                to_qkv_w,
                to_mlp_w: load_or(source, &[&format!("{p}.proj_mlp.weight")], &[mlp_dim, h], 0.03, s + 3, b, dt)?,
                norm_q_w: load_or(source, &[&format!("{p}.attn.norm_q.weight")], &[hd], 1.0, 0, b, dt)?,
                norm_k_w: load_or(source, &[&format!("{p}.attn.norm_k.weight")], &[hd], 1.0, 0, b, dt)?,
                proj_out_w: load_or(source, &[&format!("{p}.proj_out.weight")], &[h, h + mlp_dim], 0.02, s + 4, b, dt)?,
            });
        }

        Ok(Self {
            img_in_w: load_or(source, &["x_embedder.weight", "img_in.weight"], &[h, packed_c], 0.03, 11, b, dt)?,
            txt_in_w: load_or(source, &["context_embedder.weight", "txt_in.weight"], &[h, cfg.joint_attention_dim], 0.03, 12, b, dt)?,
            time_in1_w: load_or(source, &["time_text_embed.timestep_embedder.linear_1.weight", "time_in.weight"], &[h, h], 0.03, 13, b, dt)?,
            time_in2_w: load_or(source, &["time_text_embed.timestep_embedder.linear_2.weight"], &[h, h], 0.03, 14, b, dt)?,
            guidance_in1_w: if cfg.guidance_embeds {
                Some(load_or(source, &["time_text_embed.guidance_embedder.linear_1.weight"], &[h, h], 0.03, 15, b, dt)?)
            } else {
                None
            },
            guidance_in2_w: if cfg.guidance_embeds {
                Some(load_or(source, &["time_text_embed.guidance_embedder.linear_2.weight"], &[h, h], 0.03, 16, b, dt)?)
            } else {
                None
            },
            vector_in1_w: Some(load_or(source, &["time_text_embed.text_embedder.linear_1.weight"], &[h, cfg.pooled_projection_dim], 0.03, 17, b, dt)?),
            vector_in2_w: Some(load_or(source, &["time_text_embed.text_embedder.linear_2.weight"], &[h, h], 0.03, 18, b, dt)?),
            dual_blocks,
            single_blocks,
            norm_out_mod_w: load_or(source, &["norm_out.linear.weight"], &[2 * h, h], 0.02, 19, b, dt)?,
            proj_out_w: load_or(source, &["proj_out.weight"], &[packed_c, h], 0.03, 20, b, dt)?,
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
        txt_embeds: &Tensor,
        b: &dyn ComputeBackend,
    ) -> Result<Vec<f32>> {
        self.forward_with_guidance(latent_f32, batch, lh, lw, sigma, 3.5, txt_embeds, None, b)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_guidance(
        &self,
        latent_f32: &[f32],
        batch: usize,
        lh: usize,
        lw: usize,
        sigma: f32,
        guidance: f32,
        txt_embeds: &Tensor,
        pooled_embeds: Option<&Tensor>,
        b: &dyn ComputeBackend,
    ) -> Result<Vec<f32>> {
        let dt = self.compute_dtype;
        let h = self.cfg.hidden_size;
        let nh = self.cfg.num_heads.max(1);
        let hd = h / nh;
        let ps = self.cfg.patch_size.max(1);
        let ph = lh / ps;
        let pw = lw / ps;
        let n_img = ph * pw;
        let packed_c = self.cfg.in_channels * ps * ps;
        let n_txt = txt_embeds.shape.dim(1)?;
        let n_tot = n_txt + n_img;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mlp_dim = h * self.cfg.mlp_ratio.max(1);

        // 1. 2x2 Spatial Patchify: [B, C, lh, lw] -> [B * ph * pw, C * ps * ps]
        let mut img_tok_f32 = vec![0.0f32; batch * n_img * packed_c];
        for bi in 0..batch {
            for py in 0..ph {
                for px in 0..pw {
                    let tok_base = (bi * n_img + py * pw + px) * packed_c;
                    for dy in 0..ps {
                        for dx in 0..ps {
                            let y = py * ps + dy;
                            let x = px * ps + dx;
                            for c in 0..self.cfg.in_channels {
                                let src = ((bi * self.cfg.in_channels + c) * lh + y) * lw + x;
                                let dst = tok_base + ((c * ps + dy) * ps + dx);
                                img_tok_f32[dst] = latent_f32[src];
                            }
                        }
                    }
                }
            }
        }

        b.begin_step()?;
        let img_f = b.from_host_bytes(bytemuck::cast_slice(&img_tok_f32), Shape::new(&[batch * n_img, packed_c])?, DType::F32)?;
        let mut img_in = b.alloc(img_f.shape, dt)?;
        b.cast_dtype(&img_f, &mut img_in)?;
        let mut img_h = b.alloc(Shape::new(&[batch * n_img, h])?, dt)?;
        b.matmul(&img_in, &self.img_in_w, &mut img_h)?;

        // Tile txt_embeds to batch if batch > 1 and txt_embeds is [1, n_txt, dim]
        let txt_h_in = if txt_embeds.shape.dim(0)? == 1 && batch > 1 {
            b.end_step_and_sync()?;
            let single = b.copy_to_host(txt_embeds)?;
            let mut tiled = Vec::with_capacity(batch * single.len());
            for _ in 0..batch {
                tiled.extend_from_slice(&single);
            }
            b.begin_step()?;
            b.from_host_bytes(&tiled, Shape::new(&[batch * n_txt, self.cfg.joint_attention_dim])?, txt_embeds.dtype)?
        } else {
            txt_embeds.view_reshape(&[batch * n_txt, self.cfg.joint_attention_dim])?
        };
        let mut txt_h = b.alloc(Shape::new(&[batch * n_txt, h])?, dt)?;
        b.matmul(&txt_h_in, &self.txt_in_w, &mut txt_h)?;

        // Conditioning vector `temb`: timestep + optional guidance + optional pooled text
        let tvec = sinusoidal_timestep_embedding(sigma * 1000.0, h);
        let tf = b.from_host_bytes(bytemuck::cast_slice(&tvec), Shape::new(&[1, h])?, DType::F32)?;
        let mut t_dt = b.alloc(Shape::new(&[1, h])?, dt)?;
        b.cast_dtype(&tf, &mut t_dt)?;
        let mut t_mid = b.alloc(Shape::new(&[1, h])?, dt)?;
        b.matmul(&t_dt, &self.time_in1_w, &mut t_mid)?;
        b.silu_inplace(&mut t_mid)?;
        let mut temb = b.alloc(Shape::new(&[1, h])?, dt)?;
        b.matmul(&t_mid, &self.time_in2_w, &mut temb)?;

        if let (Some(g1), Some(g2)) = (&self.guidance_in1_w, &self.guidance_in2_w) {
            let gvec = sinusoidal_timestep_embedding(guidance * 1000.0, h);
            let gf = b.from_host_bytes(bytemuck::cast_slice(&gvec), Shape::new(&[1, h])?, DType::F32)?;
            let mut g_dt = b.alloc(Shape::new(&[1, h])?, dt)?;
            b.cast_dtype(&gf, &mut g_dt)?;
            let mut gm1 = b.alloc(Shape::new(&[1, h])?, dt)?;
            b.matmul(&g_dt, g1, &mut gm1)?;
            b.silu_inplace(&mut gm1)?;
            let mut gm2 = b.alloc(Shape::new(&[1, h])?, dt)?;
            b.matmul(&gm1, g2, &mut gm2)?;
            b.add_inplace(&mut temb, &gm2)?;
        }
        if let (Some(v1), Some(v2), Some(pe)) = (&self.vector_in1_w, &self.vector_in2_w, pooled_embeds) {
            let pe_row = if pe.shape.dim(0)? > 1 { pe.slice_outer(0, 1)? } else { pe.clone() };
            let mut vm1 = b.alloc(Shape::new(&[1, h])?, dt)?;
            b.matmul(&pe_row, v1, &mut vm1)?;
            b.silu_inplace(&mut vm1)?;
            let mut vm2 = b.alloc(Shape::new(&[1, h])?, dt)?;
            b.matmul(&vm1, v2, &mut vm2)?;
            b.add_inplace(&mut temb, &vm2)?;
        }
        let mut temb_act = b.alloc(Shape::new(&[1, h])?, dt)?;
        b.copy_tensor(&temb, &mut temb_act)?;
        b.silu_inplace(&mut temb_act)?;

        // Batched 2D Axial RoPE positions [3, batch * n_img]: row0=0, row1=py, row2=px
        let mut pt = Vec::with_capacity(batch * n_img);
        let mut py_vec = Vec::with_capacity(batch * n_img);
        let mut px_vec = Vec::with_capacity(batch * n_img);
        for _ in 0..batch {
            for y in 0..ph {
                for x in 0..pw {
                    pt.push(0i32);
                    py_vec.push(y as i32);
                    px_vec.push(x as i32);
                }
            }
        }
        let mut pos_2d_all = Vec::with_capacity(3 * batch * n_img);
        pos_2d_all.extend_from_slice(&pt);
        pos_2d_all.extend_from_slice(&py_vec);
        pos_2d_all.extend_from_slice(&px_vec);
        let pos_2d_t = b.from_host_bytes(bytemuck::cast_slice(&pos_2d_all), Shape::new(&[3, batch * n_img])?, DType::I32)?;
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

        // Pre-allocate dual-block scratchpads
        let mut mod6_i = b.alloc(Shape::new(&[1, 6 * h])?, dt)?;
        let mut mod6_t = b.alloc(Shape::new(&[1, 6 * h])?, dt)?;
        let mut msa_3 = b.alloc(Shape::new(&[1, 3 * h])?, dt)?;
        let mut mlp_3 = b.alloc(Shape::new(&[1, 3 * h])?, dt)?;
        let mut sh_msa = b.alloc(Shape::new(&[1, h])?, dt)?;
        let mut sc_msa = b.alloc(Shape::new(&[1, h])?, dt)?;
        let mut gt_msa = b.alloc(Shape::new(&[1, h])?, dt)?;
        let mut sh_mlp = b.alloc(Shape::new(&[1, h])?, dt)?;
        let mut sc_mlp = b.alloc(Shape::new(&[1, h])?, dt)?;
        let mut gt_mlp = b.alloc(Shape::new(&[1, h])?, dt)?;

        let mut mod_img = b.alloc(Shape::new(&[batch * n_img, h])?, dt)?;
        let mut mod_txt = b.alloc(Shape::new(&[batch * n_txt, h])?, dt)?;
        let mut qkv_img = b.alloc(Shape::new(&[batch * n_img, 3 * h])?, dt)?;
        let mut qkv_txt = b.alloc(Shape::new(&[batch * n_txt, 3 * h])?, dt)?;
        let mut iq = b.alloc(Shape::new(&[batch * n_img, h])?, dt)?;
        let mut ik = b.alloc(Shape::new(&[batch * n_img, h])?, dt)?;
        let mut iv = b.alloc(Shape::new(&[batch * n_img, h])?, dt)?;
        let mut tq = b.alloc(Shape::new(&[batch * n_txt, h])?, dt)?;
        let mut tk = b.alloc(Shape::new(&[batch * n_txt, h])?, dt)?;
        let mut tv = b.alloc(Shape::new(&[batch * n_txt, h])?, dt)?;
        let mut tqn = b.alloc(Shape::new(&[batch * n_txt * nh, hd])?, dt)?;
        let mut tkn = b.alloc(Shape::new(&[batch * n_txt * nh, hd])?, dt)?;
        let mut img_p = b.alloc(Shape::new(&[batch * n_img, h])?, dt)?;
        let mut txt_p = b.alloc(Shape::new(&[batch * n_txt, h])?, dt)?;
        let mut im1 = b.alloc(Shape::new(&[batch * n_img, mlp_dim])?, dt)?;
        let mut tm1 = b.alloc(Shape::new(&[batch * n_txt, mlp_dim])?, dt)?;

        // 2. Dual-Stream MMDiT Blocks
        for blk in &self.dual_blocks {
            // 6-way AdaLN-Zero for image stream
            b.matmul(&temb_act, &blk.img_mod_w, &mut mod6_i)?;
            b.split_qkv(&mod6_i, 3 * h, 3 * h, 0, &mut msa_3, &mut mlp_3, &mut b.alloc(Shape::new(&[1, 0])?, dt)?)?;
            b.split_qkv(&msa_3, h, h, h, &mut sh_msa, &mut sc_msa, &mut gt_msa)?;
            b.ada_ln_zero(&img_h, &sc_msa.view_reshape(&[h])?, &sh_msa.view_reshape(&[h])?, 1e-6, &mut mod_img)?;

            // 6-way AdaLN-Zero for text stream
            b.matmul(&temb_act, &blk.txt_mod_w, &mut mod6_t)?;
            b.split_qkv(&mod6_t, 3 * h, 3 * h, 0, &mut msa_3, &mut mlp_3, &mut b.alloc(Shape::new(&[1, 0])?, dt)?)?;
            let mut sh_t = b.alloc(Shape::new(&[1, h])?, dt)?;
            let mut sc_t = b.alloc(Shape::new(&[1, h])?, dt)?;
            let mut gt_t = b.alloc(Shape::new(&[1, h])?, dt)?;
            b.split_qkv(&msa_3, h, h, h, &mut sh_t, &mut sc_t, &mut gt_t)?;
            b.ada_ln_zero(&txt_h, &sc_t.view_reshape(&[h])?, &sh_t.view_reshape(&[h])?, 1e-6, &mut mod_txt)?;

            b.matmul(&mod_img, &blk.img_qkv_w, &mut qkv_img)?;
            b.matmul(&mod_txt, &blk.txt_qkv_w, &mut qkv_txt)?;

            // On-device QKV split + QK-RMSNorm + batched 2D Axial RoPE
            b.split_qkv(&qkv_img, h, h, h, &mut iq, &mut ik, &mut iv)?;
            b.split_qkv(&qkv_txt, h, h, h, &mut tq, &mut tk, &mut tv)?;
            {
                let mut iq3 = iq.view_reshape(&[batch * n_img, nh, hd])?;
                let mut ik3 = ik.view_reshape(&[batch * n_img, nh, hd])?;
                if rot_dim >= 4 {
                    b.mrope(&mut iq3, &mut ik3, Some(&blk.norm_q_w), Some(&blk.norm_k_w), &pos_2d_t, &rope_2d, 1e-6)?;
                } else {
                    let q_flat = iq3.view_reshape(&[batch * n_img * nh, hd])?;
                    let mut qn_out = iq3.view_reshape(&[batch * n_img * nh, hd])?;
                    b.rmsnorm(&q_flat, &blk.norm_q_w, 1e-6, 0.0, &mut qn_out)?;
                    let k_flat = ik3.view_reshape(&[batch * n_img * nh, hd])?;
                    let mut kn_out = ik3.view_reshape(&[batch * n_img * nh, hd])?;
                    b.rmsnorm(&k_flat, &blk.norm_k_w, 1e-6, 0.0, &mut kn_out)?;
                }
            }
            b.rmsnorm(&tq.view_reshape(&[batch * n_txt * nh, hd])?, &blk.norm_added_q_w, 1e-6, 0.0, &mut tqn)?;
            b.rmsnorm(&tk.view_reshape(&[batch * n_txt * nh, hd])?, &blk.norm_added_k_w, 1e-6, 0.0, &mut tkn)?;

            // Joint attention [txt; img] per batch
            b.end_step_and_sync()?;
            let iq_r = b.copy_to_host(&iq)?;
            let ik_r = b.copy_to_host(&ik)?;
            let iv_r = b.copy_to_host(&iv)?;
            let tq_r = b.copy_to_host(&tqn)?;
            let tk_r = b.copy_to_host(&tkn)?;
            let tv_r = b.copy_to_host(&tv)?;
            let hb = h * dt.size_bytes();

            let mut jq_b = Vec::with_capacity(batch * n_tot * hb);
            let mut jk_b = Vec::with_capacity(batch * n_tot * hb);
            let mut jv_b = Vec::with_capacity(batch * n_tot * hb);
            for bi in 0..batch {
                jq_b.extend_from_slice(&tq_r[bi * n_txt * hb..(bi + 1) * n_txt * hb]);
                jq_b.extend_from_slice(&iq_r[bi * n_img * hb..(bi + 1) * n_img * hb]);
                jk_b.extend_from_slice(&tk_r[bi * n_txt * hb..(bi + 1) * n_txt * hb]);
                jk_b.extend_from_slice(&ik_r[bi * n_img * hb..(bi + 1) * n_img * hb]);
                jv_b.extend_from_slice(&tv_r[bi * n_txt * hb..(bi + 1) * n_txt * hb]);
                jv_b.extend_from_slice(&iv_r[bi * n_img * hb..(bi + 1) * n_img * hb]);
            }
            let jq = b.from_host_bytes(&jq_b, Shape::new(&[batch, n_tot, nh, hd])?, dt)?;
            let jk = b.from_host_bytes(&jk_b, Shape::new(&[batch, n_tot, nh, hd])?, dt)?;
            let jv = b.from_host_bytes(&jv_b, Shape::new(&[batch, n_tot, nh, hd])?, dt)?;
            let mut jao = b.alloc(Shape::new(&[batch, n_tot, nh, hd])?, dt)?;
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
            b.matmul(&img_ao, &blk.img_proj_w, &mut img_p)?;
            b.matmul(&txt_ao, &blk.txt_proj_w, &mut txt_p)?;
            gated_residual(b, &mut img_h, &img_p, &gt_msa, batch)?;
            gated_residual(b, &mut txt_h, &txt_p, &gt_t, batch)?;

            // Gated Image & Text MLPs using 2nd half of AdaLN modulation
            b.matmul(&temb_act, &blk.img_mod_w, &mut mod6_i)?;
            b.split_qkv(&mod6_i, 3 * h, 3 * h, 0, &mut msa_3, &mut mlp_3, &mut b.alloc(Shape::new(&[1, 0])?, dt)?)?;
            b.split_qkv(&mlp_3, h, h, h, &mut sh_mlp, &mut sc_mlp, &mut gt_mlp)?;
            b.ada_ln_zero(&img_h, &sc_mlp.view_reshape(&[h])?, &sh_mlp.view_reshape(&[h])?, 1e-6, &mut mod_img)?;
            b.matmul(&mod_img, &blk.img_mlp1_w, &mut im1)?;
            b.gelu_inplace(&mut im1, true)?;
            b.matmul(&im1, &blk.img_mlp2_w, &mut img_p)?;
            gated_residual(b, &mut img_h, &img_p, &gt_mlp, batch)?;

            b.matmul(&temb_act, &blk.txt_mod_w, &mut mod6_t)?;
            b.split_qkv(&mod6_t, 3 * h, 3 * h, 0, &mut msa_3, &mut mlp_3, &mut b.alloc(Shape::new(&[1, 0])?, dt)?)?;
            b.split_qkv(&mlp_3, h, h, h, &mut sh_t, &mut sc_t, &mut gt_t)?;
            b.ada_ln_zero(&txt_h, &sc_t.view_reshape(&[h])?, &sh_t.view_reshape(&[h])?, 1e-6, &mut mod_txt)?;
            b.matmul(&mod_txt, &blk.txt_mlp1_w, &mut tm1)?;
            b.gelu_inplace(&mut tm1, true)?;
            b.matmul(&tm1, &blk.txt_mlp2_w, &mut txt_p)?;
            gated_residual(b, &mut txt_h, &txt_p, &gt_t, batch)?;
        }

        // 3. Single-Stream Blocks on concatenated [txt; img]
        if !self.single_blocks.is_empty() {
            b.end_step_and_sync()?;
            let tb = b.copy_to_host(&txt_h)?;
            let ib = b.copy_to_host(&img_h)?;
            let hb = h * dt.size_bytes();
            let mut joint_b = Vec::with_capacity(tb.len() + ib.len());
            for bi in 0..batch {
                joint_b.extend_from_slice(&tb[bi * n_txt * hb..(bi + 1) * n_txt * hb]);
                joint_b.extend_from_slice(&ib[bi * n_img * hb..(bi + 1) * n_img * hb]);
            }
            b.begin_step()?;
            let mut x_joint = b.from_host_bytes(&joint_b, Shape::new(&[batch * n_tot, h])?, dt)?;
            let mut mod_x = b.alloc(Shape::new(&[batch * n_tot, h])?, dt)?;
            let mut qkv_j = b.alloc(Shape::new(&[batch * n_tot, 3 * h])?, dt)?;
            let mut qj = b.alloc(Shape::new(&[batch * n_tot, h])?, dt)?;
            let mut kj = b.alloc(Shape::new(&[batch * n_tot, h])?, dt)?;
            let mut vj = b.alloc(Shape::new(&[batch * n_tot, h])?, dt)?;
            let mut qjn = b.alloc(Shape::new(&[batch * n_tot * nh, hd])?, dt)?;
            let mut kjn = b.alloc(Shape::new(&[batch * n_tot * nh, hd])?, dt)?;
            let mut mlp_j = b.alloc(Shape::new(&[batch * n_tot, mlp_dim])?, dt)?;
            let mut ao_j = b.alloc(Shape::new(&[batch, n_tot, nh, hd])?, dt)?;
            let mut cat_am = b.alloc(Shape::new(&[batch * n_tot, h + mlp_dim])?, dt)?;
            let mut sb_out = b.alloc(Shape::new(&[batch * n_tot, h])?, dt)?;

            for sblk in &self.single_blocks {
                b.matmul(&temb_act, &sblk.mod_w, &mut msa_3)?;
                b.split_qkv(&msa_3, h, h, h, &mut sh_msa, &mut sc_msa, &mut gt_msa)?;
                b.ada_ln_zero(&x_joint, &sc_msa.view_reshape(&[h])?, &sh_msa.view_reshape(&[h])?, 1e-6, &mut mod_x)?;
                b.matmul(&mod_x, &sblk.to_qkv_w, &mut qkv_j)?;
                b.matmul(&mod_x, &sblk.to_mlp_w, &mut mlp_j)?;
                b.gelu_inplace(&mut mlp_j, true)?;

                b.split_qkv(&qkv_j, h, h, h, &mut qj, &mut kj, &mut vj)?;
                b.rmsnorm(&qj.view_reshape(&[batch * n_tot * nh, hd])?, &sblk.norm_q_w, 1e-6, 0.0, &mut qjn)?;
                b.rmsnorm(&kj.view_reshape(&[batch * n_tot * nh, hd])?, &sblk.norm_k_w, 1e-6, 0.0, &mut kjn)?;

                // Apply 2D Axial RoPE to image positions (skip txt prefix inside each batch)
                if rot_dim >= 4 {
                    b.end_step_and_sync()?;
                    let qr = b.copy_to_host(&qjn)?;
                    let kr = b.copy_to_host(&kjn)?;
                    let mut iqr_b = Vec::with_capacity(batch * n_img * hb);
                    let mut ikr_b = Vec::with_capacity(batch * n_img * hb);
                    for bi in 0..batch {
                        let start = (bi * n_tot + n_txt) * hb;
                        iqr_b.extend_from_slice(&qr[start..start + n_img * hb]);
                        ikr_b.extend_from_slice(&kr[start..start + n_img * hb]);
                    }
                    b.begin_step()?;
                    let mut iq3 = b.from_host_bytes(&iqr_b, Shape::new(&[batch * n_img, nh, hd])?, dt)?;
                    let mut ik3 = b.from_host_bytes(&ikr_b, Shape::new(&[batch * n_img, nh, hd])?, dt)?;
                    b.mrope(&mut iq3, &mut ik3, None, None, &pos_2d_t, &rope_2d, 1e-6)?;
                    b.end_step_and_sync()?;
                    let iq_rot = b.copy_to_host(&iq3)?;
                    let ik_rot = b.copy_to_host(&ik3)?;
                    let mut q_merged = qr;
                    let mut k_merged = kr;
                    for bi in 0..batch {
                        let dst = (bi * n_tot + n_txt) * hb;
                        let src = bi * n_img * hb;
                        q_merged[dst..dst + n_img * hb].copy_from_slice(&iq_rot[src..src + n_img * hb]);
                        k_merged[dst..dst + n_img * hb].copy_from_slice(&ik_rot[src..src + n_img * hb]);
                    }
                    b.begin_step()?;
                    let qn_new = b.from_host_bytes(&q_merged, Shape::new(&[batch * n_tot * nh, hd])?, dt)?;
                    let kn_new = b.from_host_bytes(&k_merged, Shape::new(&[batch * n_tot * nh, hd])?, dt)?;
                    b.copy_tensor(&qn_new, &mut qjn)?;
                    b.copy_tensor(&kn_new, &mut kjn)?;
                }

                let q4 = qjn.view_reshape(&[batch, n_tot, nh, hd])?;
                let k4 = kjn.view_reshape(&[batch, n_tot, nh, hd])?;
                let v4 = vj.view_reshape(&[batch, n_tot, nh, hd])?;
                b.full_attention(&q4, &k4, &v4, scale, false, &mut ao_j)?;

                b.concat_last_dim(&ao_j.view_reshape(&[batch * n_tot, h])?, &mlp_j, &mut cat_am)?;
                b.matmul(&cat_am, &sblk.proj_out_w, &mut sb_out)?;
                gated_residual(b, &mut x_joint, &sb_out, &gt_msa, batch)?;
            }

            // Extract final img_h from x_joint
            b.end_step_and_sync()?;
            let jr = b.copy_to_host(&x_joint)?;
            let mut img_final_b = Vec::with_capacity(batch * n_img * hb);
            for bi in 0..batch {
                let start = (bi * n_tot + n_txt) * hb;
                img_final_b.extend_from_slice(&jr[start..start + n_img * hb]);
            }
            b.begin_step()?;
            img_h = b.from_host_bytes(&img_final_b, Shape::new(&[batch * n_img, h])?, dt)?;
        }

        // 4. Final norm_out AdaLN + proj_out + 2x2 Unpatchify
        let mut mod_out2 = b.alloc(Shape::new(&[1, 2 * h])?, dt)?;
        b.matmul(&temb_act, &self.norm_out_mod_w, &mut mod_out2)?;
        b.split_qkv(&mod_out2, h, h, 0, &mut sc_msa, &mut sh_msa, &mut b.alloc(Shape::new(&[1, 0])?, dt)?)?;
        let mut final_norm = b.alloc(Shape::new(&[batch * n_img, h])?, dt)?;
        b.ada_ln_zero(&img_h, &sc_msa.view_reshape(&[h])?, &sh_msa.view_reshape(&[h])?, 1e-6, &mut final_norm)?;

        let mut out_tok = b.alloc(Shape::new(&[batch * n_img, packed_c])?, dt)?;
        b.matmul(&final_norm, &self.proj_out_w, &mut out_tok)?;
        let mut out_f32 = b.alloc(out_tok.shape, DType::F32)?;
        b.cast_dtype(&out_tok, &mut out_f32)?;
        b.end_step_and_sync()?;

        let raw = b.copy_to_host(&out_f32)?;
        let vals: &[f32] = bytemuck::cast_slice(&raw);
        let mut out_nchw = vec![0.0f32; batch * self.cfg.in_channels * lh * lw];
        for bi in 0..batch {
            for py in 0..ph {
                for px in 0..pw {
                    let tok_base = (bi * n_img + py * pw + px) * packed_c;
                    for dy in 0..ps {
                        for dx in 0..ps {
                            let y = py * ps + dy;
                            let x = px * ps + dx;
                            for c in 0..self.cfg.in_channels {
                                let src = tok_base + ((c * ps + dy) * ps + dx);
                                let dst = ((bi * self.cfg.in_channels + c) * lh + y) * lw + x;
                                out_nchw[dst] = vals[src];
                            }
                        }
                    }
                }
            }
        }
        Ok(out_nchw)
    }
}
