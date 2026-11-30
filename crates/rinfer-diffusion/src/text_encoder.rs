use rinfer_core::{ComputeBackend, DType, Result, Shape, Tensor};
use rinfer_formats::WeightSource;
use std::path::Path;
use tokenizers::Tokenizer;

#[derive(Debug)]
pub struct EncodedPrompt {
    pub seq_embeds: Tensor,
    pub pooled_embeds: Option<Tensor>,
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

fn tokenize_prompt(
    tok: Option<&Tokenizer>,
    prompt: &str,
    seq_len: usize,
    vocab_size: usize,
    pad_id: u32,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
) -> (Vec<u32>, usize) {
    let mut ids = vec![pad_id % (vocab_size.max(1) as u32); seq_len];
    let eos_pos;
    if let Some(t) = tok {
        if let Ok(enc) = t.encode(prompt, true) {
            let raw = enc.get_ids();
            let take = raw.len().min(seq_len);
            for i in 0..take {
                ids[i] = raw[i] % (vocab_size.max(1) as u32);
            }
            eos_pos = take.saturating_sub(1);
            return (ids, eos_pos);
        }
    }
    let mut cursor = 0usize;
    if let Some(bos) = bos_id {
        if cursor < seq_len {
            ids[cursor] = bos % (vocab_size.max(1) as u32);
            cursor += 1;
        }
    }
    for byte in prompt.bytes() {
        if cursor + usize::from(eos_id.is_some()) >= seq_len {
            break;
        }
        ids[cursor] = (byte as u32) % (vocab_size.max(1) as u32);
        cursor += 1;
    }
    if let Some(eos) = eos_id {
        let idx = cursor.min(seq_len.saturating_sub(1));
        ids[idx] = eos % (vocab_size.max(1) as u32);
        eos_pos = idx;
    } else {
        eos_pos = cursor.saturating_sub(1);
    }
    (ids, eos_pos)
}

#[derive(Debug, Clone)]
pub struct ClipConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub seq_len: usize,
}

struct ClipLayer {
    ln1_w: Tensor,
    ln1_b: Option<Tensor>,
    q_w: Tensor,
    q_b: Option<Tensor>,
    k_w: Tensor,
    k_b: Option<Tensor>,
    v_w: Tensor,
    v_b: Option<Tensor>,
    o_w: Tensor,
    o_b: Option<Tensor>,
    ln2_w: Tensor,
    ln2_b: Option<Tensor>,
    fc1_w: Tensor,
    fc1_b: Option<Tensor>,
    fc2_w: Tensor,
    fc2_b: Option<Tensor>,
}

/// Real CLIP Transformer text encoder producing sequence embeddings & optional pooled EOS projection.
pub struct ClipTextEncoder {
    pub cfg: ClipConfig,
    tokenizer: Option<Tokenizer>,
    token_embed: Tensor,
    pos_embed: Option<Tensor>,
    layers: Vec<ClipLayer>,
    final_ln_w: Tensor,
    final_ln_b: Option<Tensor>,
    text_proj_w: Option<Tensor>,
    compute_dtype: DType,
}

impl ClipTextEncoder {
    pub fn from_synthetic(
        vocab_size: usize,
        hidden_size: usize,
        seq_len: usize,
        num_layers: usize,
        num_heads: usize,
        b: &dyn ComputeBackend,
        dt: DType,
    ) -> Result<Self> {
        let inter = hidden_size * 2;
        let mut layers = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let s = (li as u64 + 1) * 31;
            layers.push(ClipLayer {
                ln1_w: synth_tensor(b, &[hidden_size], 1.0, dt, 0)?,
                ln1_b: Some(synth_tensor(b, &[hidden_size], 0.0, dt, 0)?),
                q_w: synth_tensor(b, &[hidden_size, hidden_size], 0.04, dt, s + 1)?,
                q_b: None,
                k_w: synth_tensor(b, &[hidden_size, hidden_size], 0.04, dt, s + 2)?,
                k_b: None,
                v_w: synth_tensor(b, &[hidden_size, hidden_size], 0.04, dt, s + 3)?,
                v_b: None,
                o_w: synth_tensor(b, &[hidden_size, hidden_size], 0.04, dt, s + 4)?,
                o_b: None,
                ln2_w: synth_tensor(b, &[hidden_size], 1.0, dt, 0)?,
                ln2_b: Some(synth_tensor(b, &[hidden_size], 0.0, dt, 0)?),
                fc1_w: synth_tensor(b, &[inter, hidden_size], 0.04, dt, s + 5)?,
                fc1_b: None,
                fc2_w: synth_tensor(b, &[hidden_size, inter], 0.04, dt, s + 6)?,
                fc2_b: None,
            });
        }
        Ok(Self {
            cfg: ClipConfig {
                vocab_size,
                hidden_size,
                intermediate_size: inter,
                num_heads: num_heads.max(1),
                num_layers,
                seq_len,
            },
            tokenizer: None,
            token_embed: synth_tensor(b, &[vocab_size, hidden_size], 0.08, dt, 7)?,
            pos_embed: Some(synth_tensor(b, &[seq_len, hidden_size], 0.02, dt, 8)?),
            layers,
            final_ln_w: synth_tensor(b, &[hidden_size], 1.0, dt, 0)?,
            final_ln_b: Some(synth_tensor(b, &[hidden_size], 0.0, dt, 0)?),
            text_proj_w: Some(synth_tensor(b, &[hidden_size, hidden_size], 0.05, dt, 9)?),
            compute_dtype: dt,
        })
    }

    pub fn load(
        source: &WeightSource,
        cfg_json: Option<&serde_json::Value>,
        tokenizer: Option<Tokenizer>,
        default_seq_len: usize,
        b: &dyn ComputeBackend,
        dt: DType,
    ) -> Result<Self> {
        let cast = |t: Tensor| -> Result<Tensor> {
            if t.dtype == dt {
                Ok(t)
            } else {
                let mut o = b.alloc(t.shape, dt)?;
                b.cast_dtype(&t, &mut o)?;
                Ok(o)
            }
        };
        let opt = |k: &str| -> Result<Option<Tensor>> {
            if source.contains(k) {
                Ok(Some(cast(source.load_tensor(k, b)?)?))
            } else {
                Ok(None)
            }
        };

        let emb_keys = [
            "text_model.embeddings.token_embedding.weight",
            "shared.weight",
            "encoder.embed_tokens.weight",
            "embed.weight",
        ];
        let mut token_embed = None;
        for &k in &emb_keys {
            if source.contains(k) {
                let t = source.load_tensor(k, b)?;
                if t.shape.rank() == 2 {
                    token_embed = Some(cast(t)?);
                    break;
                }
            }
        }
        let token_embed = token_embed.ok_or_else(|| {
            rinfer_core::RinferError::FormatError(
                "missing CLIP/text_encoder token_embedding weight in safetensors".into(),
            )
        })?;
        let vocab_size = token_embed.shape.dim(0)?;
        let hidden_size = token_embed.shape.dim(1)?;
        let pos_embed = opt("text_model.embeddings.position_embedding.weight")?;

        let mut layers = Vec::new();
        let mut idx = 0usize;
        while source.contains(&format!("text_model.encoder.layers.{idx}.self_attn.q_proj.weight")) {
            let p = format!("text_model.encoder.layers.{idx}");
            let fc1_w = cast(source.load_tensor(&format!("{p}.mlp.fc1.weight"), b)?)?;
            layers.push(ClipLayer {
                ln1_w: cast(source.load_tensor(&format!("{p}.layer_norm1.weight"), b)?)?,
                ln1_b: opt(&format!("{p}.layer_norm1.bias"))?,
                q_w: cast(source.load_tensor(&format!("{p}.self_attn.q_proj.weight"), b)?)?,
                q_b: opt(&format!("{p}.self_attn.q_proj.bias"))?,
                k_w: cast(source.load_tensor(&format!("{p}.self_attn.k_proj.weight"), b)?)?,
                k_b: opt(&format!("{p}.self_attn.k_proj.bias"))?,
                v_w: cast(source.load_tensor(&format!("{p}.self_attn.v_proj.weight"), b)?)?,
                v_b: opt(&format!("{p}.self_attn.v_proj.bias"))?,
                o_w: cast(source.load_tensor(&format!("{p}.self_attn.out_proj.weight"), b)?)?,
                o_b: opt(&format!("{p}.self_attn.out_proj.bias"))?,
                ln2_w: cast(source.load_tensor(&format!("{p}.layer_norm2.weight"), b)?)?,
                ln2_b: opt(&format!("{p}.layer_norm2.bias"))?,
                fc1_w,
                fc1_b: opt(&format!("{p}.mlp.fc1.bias"))?,
                fc2_w: cast(source.load_tensor(&format!("{p}.mlp.fc2.weight"), b)?)?,
                fc2_b: opt(&format!("{p}.mlp.fc2.bias"))?,
            });
            idx += 1;
        }
        let num_heads = cfg_json
            .and_then(|j| j.get("num_attention_heads").and_then(|x| x.as_u64()))
            .map(|x| x as usize)
            .unwrap_or((hidden_size / 64).max(1));
        let intermediate_size = layers
            .first()
            .and_then(|l| l.fc1_w.shape.dim(0).ok())
            .unwrap_or(hidden_size * 4);
        let final_ln_w = opt("text_model.final_layer_norm.weight")?
            .unwrap_or(synth_tensor(b, &[hidden_size], 1.0, dt, 0)?);
        let final_ln_b = opt("text_model.final_layer_norm.bias")?;
        let text_proj_w = opt("text_projection.weight")?.or(opt("proj.weight")?);

        Ok(Self {
            cfg: ClipConfig {
                vocab_size,
                hidden_size,
                intermediate_size,
                num_heads: num_heads.max(1),
                num_layers: layers.len(),
                seq_len: cfg_json
                    .and_then(|j| j.get("max_position_embeddings").and_then(|x| x.as_u64()))
                    .map(|x| (x as usize).min(default_seq_len))
                    .unwrap_or(default_seq_len),
            },
            tokenizer,
            token_embed,
            pos_embed,
            layers,
            final_ln_w,
            final_ln_b,
            text_proj_w,
            compute_dtype: dt,
        })
    }

    pub fn encode(&self, prompt: &str, b: &dyn ComputeBackend) -> Result<EncodedPrompt> {
        let dt = self.compute_dtype;
        let seq_len = self.cfg.seq_len;
        let h = self.cfg.hidden_size;
        let nh = self.cfg.num_heads.max(1);
        let hd = (h / nh).max(1);
        let scale = 1.0f32 / (hd as f32).sqrt();

        let (ids, eos_pos) = tokenize_prompt(
            self.tokenizer.as_ref(),
            prompt,
            seq_len,
            self.cfg.vocab_size,
            0,
            Some(1),
            Some(2),
        );

        b.begin_step()?;
        let ids_t = b.from_host_bytes(bytemuck::cast_slice(&ids), Shape::new(&[seq_len])?, DType::U32)?;
        let mut x = b.alloc(Shape::new(&[seq_len, h])?, dt)?;
        b.embedding_gather(&self.token_embed, &ids_t, &mut x)?;
        if let Some(pe) = &self.pos_embed {
            let pe_rows = pe.shape.dim(0)?;
            if pe_rows >= seq_len {
                let pe_slice = pe.slice_outer(0, seq_len)?;
                b.add_inplace(&mut x, &pe_slice)?;
            }
        }

        let mut norm = b.alloc(Shape::new(&[seq_len, h])?, dt)?;
        let mut q = b.alloc(Shape::new(&[seq_len, h])?, dt)?;
        let mut k = b.alloc(Shape::new(&[seq_len, h])?, dt)?;
        let mut v = b.alloc(Shape::new(&[seq_len, h])?, dt)?;
        let mut ao = b.alloc(Shape::new(&[1, seq_len, nh, hd])?, dt)?;
        let mut proj = b.alloc(Shape::new(&[seq_len, h])?, dt)?;
        let mut fc1 = b.alloc(Shape::new(&[seq_len, self.cfg.intermediate_size])?, dt)?;

        for l in &self.layers {
            b.layer_norm(&x, Some(&l.ln1_w), l.ln1_b.as_ref(), 1e-5, &mut norm)?;
            b.matmul(&norm, &l.q_w, &mut q)?;
            if let Some(qb) = &l.q_b { b.add_bias_inplace(&mut q, qb)?; }
            b.matmul(&norm, &l.k_w, &mut k)?;
            if let Some(kb) = &l.k_b { b.add_bias_inplace(&mut k, kb)?; }
            b.matmul(&norm, &l.v_w, &mut v)?;
            if let Some(vb) = &l.v_b { b.add_bias_inplace(&mut v, vb)?; }

            let q4 = q.view_reshape(&[1, seq_len, nh, hd])?;
            let k4 = k.view_reshape(&[1, seq_len, nh, hd])?;
            let v4 = v.view_reshape(&[1, seq_len, nh, hd])?;
            b.full_attention(&q4, &k4, &v4, scale, true, &mut ao)?;

            let ao2 = ao.view_reshape(&[seq_len, h])?;
            b.matmul(&ao2, &l.o_w, &mut proj)?;
            if let Some(ob) = &l.o_b { b.add_bias_inplace(&mut proj, ob)?; }
            b.add_inplace(&mut x, &proj)?;

            b.layer_norm(&x, Some(&l.ln2_w), l.ln2_b.as_ref(), 1e-5, &mut norm)?;
            b.matmul(&norm, &l.fc1_w, &mut fc1)?;
            if let Some(fb1) = &l.fc1_b { b.add_bias_inplace(&mut fc1, fb1)?; }
            b.gelu_inplace(&mut fc1, true)?;
            b.matmul(&fc1, &l.fc2_w, &mut proj)?;
            if let Some(fb2) = &l.fc2_b { b.add_bias_inplace(&mut proj, fb2)?; }
            b.add_inplace(&mut x, &proj)?;
        }

        let mut seq_out = b.alloc(Shape::new(&[seq_len, h])?, dt)?;
        b.layer_norm(&x, Some(&self.final_ln_w), self.final_ln_b.as_ref(), 1e-5, &mut seq_out)?;

        let pooled = if let Some(tp_w) = &self.text_proj_w {
            let eos_t = b.from_host_bytes(bytemuck::cast_slice(&[eos_pos as u32]), Shape::new(&[1])?, DType::U32)?;
            let mut eos_h = b.alloc(Shape::new(&[1, h])?, dt)?;
            b.select_rows(&seq_out, &eos_t, &mut eos_h)?;
            let out_dim = tp_w.shape.dim(0)?;
            let mut p = b.alloc(Shape::new(&[1, out_dim])?, dt)?;
            b.matmul(&eos_h, tp_w, &mut p)?;
            Some(p)
        } else {
            None
        };
        b.end_step_and_sync()?;

        Ok(EncodedPrompt {
            seq_embeds: seq_out.view_reshape(&[1, seq_len, h])?,
            pooled_embeds: pooled,
        })
    }
}

struct T5Layer {
    rms1: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    rms2: Tensor,
    wi_0: Tensor,
    wi_1: Tensor,
    wo: Tensor,
}

/// T5-XXL Bidirectional Encoder for FLUX.1 text conditioning.
pub struct T5TextEncoder {
    pub vocab_size: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub num_heads: usize,
    pub seq_len: usize,
    tokenizer: Option<Tokenizer>,
    embed: Tensor,
    layers: Vec<T5Layer>,
    final_norm: Tensor,
    compute_dtype: DType,
}

impl T5TextEncoder {
    pub fn from_synthetic(
        vocab_size: usize,
        d_model: usize,
        seq_len: usize,
        num_layers: usize,
        num_heads: usize,
        b: &dyn ComputeBackend,
        dt: DType,
    ) -> Result<Self> {
        let d_ff = d_model * 2;
        let mut layers = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let s = (li as u64 + 1) * 97;
            layers.push(T5Layer {
                rms1: synth_tensor(b, &[d_model], 1.0, dt, 0)?,
                q: synth_tensor(b, &[d_model, d_model], 0.04, dt, s + 1)?,
                k: synth_tensor(b, &[d_model, d_model], 0.04, dt, s + 2)?,
                v: synth_tensor(b, &[d_model, d_model], 0.04, dt, s + 3)?,
                o: synth_tensor(b, &[d_model, d_model], 0.04, dt, s + 4)?,
                rms2: synth_tensor(b, &[d_model], 1.0, dt, 0)?,
                wi_0: synth_tensor(b, &[d_ff, d_model], 0.04, dt, s + 5)?,
                wi_1: synth_tensor(b, &[d_ff, d_model], 0.04, dt, s + 6)?,
                wo: synth_tensor(b, &[d_model, d_ff], 0.04, dt, s + 7)?,
            });
        }
        Ok(Self {
            vocab_size,
            d_model,
            d_ff,
            num_heads: num_heads.max(1),
            seq_len,
            tokenizer: None,
            embed: synth_tensor(b, &[vocab_size, d_model], 0.08, dt, 19)?,
            layers,
            final_norm: synth_tensor(b, &[d_model], 1.0, dt, 0)?,
            compute_dtype: dt,
        })
    }

    pub fn load(
        source: &WeightSource,
        cfg_json: Option<&serde_json::Value>,
        tokenizer: Option<Tokenizer>,
        seq_len: usize,
        b: &dyn ComputeBackend,
        dt: DType,
    ) -> Result<Self> {
        let cast = |t: Tensor| -> Result<Tensor> {
            if t.dtype == dt {
                Ok(t)
            } else {
                let mut o = b.alloc(t.shape, dt)?;
                b.cast_dtype(&t, &mut o)?;
                Ok(o)
            }
        };
        let emb_keys = ["shared.weight", "encoder.embed_tokens.weight"];
        let mut embed = None;
        for &k in &emb_keys {
            if source.contains(k) {
                embed = Some(cast(source.load_tensor(k, b)?)?);
                break;
            }
        }
        let embed = embed.ok_or_else(|| {
            rinfer_core::RinferError::FormatError("missing T5 shared.weight".into())
        })?;
        let vocab_size = embed.shape.dim(0)?;
        let d_model = embed.shape.dim(1)?;

        let mut layers = Vec::new();
        let mut idx = 0usize;
        while source.contains(&format!("encoder.block.{idx}.layer.0.SelfAttention.q.weight")) {
            let p = format!("encoder.block.{idx}");
            let wi_0 = cast(
                source
                    .load_tensor(&format!("{p}.layer.1.DenseReluDense.wi_0.weight"), b)
                    .or_else(|_| source.load_tensor(&format!("{p}.layer.1.DenseReluDense.wi.weight"), b))?,
            )?;
            let wi_1 = if source.contains(&format!("{p}.layer.1.DenseReluDense.wi_1.weight")) {
                cast(source.load_tensor(&format!("{p}.layer.1.DenseReluDense.wi_1.weight"), b)?)?
            } else {
                wi_0.clone()
            };
            layers.push(T5Layer {
                rms1: cast(source.load_tensor(&format!("{p}.layer.0.layer_norm.weight"), b)?)?,
                q: cast(source.load_tensor(&format!("{p}.layer.0.SelfAttention.q.weight"), b)?)?,
                k: cast(source.load_tensor(&format!("{p}.layer.0.SelfAttention.k.weight"), b)?)?,
                v: cast(source.load_tensor(&format!("{p}.layer.0.SelfAttention.v.weight"), b)?)?,
                o: cast(source.load_tensor(&format!("{p}.layer.0.SelfAttention.o.weight"), b)?)?,
                rms2: cast(source.load_tensor(&format!("{p}.layer.1.layer_norm.weight"), b)?)?,
                wi_0,
                wi_1,
                wo: cast(source.load_tensor(&format!("{p}.layer.1.DenseReluDense.wo.weight"), b)?)?,
            });
            idx += 1;
        }
        let num_heads = cfg_json
            .and_then(|j| j.get("num_heads").and_then(|x| x.as_u64()))
            .map(|x| x as usize)
            .unwrap_or((d_model / 64).max(1));
        let d_ff = layers
            .first()
            .and_then(|l| l.wi_0.shape.dim(0).ok())
            .unwrap_or(d_model * 4);
        let final_norm = if source.contains("encoder.final_layer_norm.weight") {
            cast(source.load_tensor("encoder.final_layer_norm.weight", b)?)?
        } else {
            synth_tensor(b, &[d_model], 1.0, dt, 0)?
        };

        Ok(Self {
            vocab_size,
            d_model,
            d_ff,
            num_heads: num_heads.max(1),
            seq_len,
            tokenizer,
            embed,
            layers,
            final_norm,
            compute_dtype: dt,
        })
    }

    pub fn encode(&self, prompt: &str, b: &dyn ComputeBackend) -> Result<Tensor> {
        let dt = self.compute_dtype;
        let seq_len = self.seq_len;
        let d = self.d_model;
        let nh = self.num_heads.max(1);
        let hd = (d / nh).max(1);

        let (ids, _) = tokenize_prompt(
            self.tokenizer.as_ref(),
            prompt,
            seq_len,
            self.vocab_size,
            0,
            None,
            Some(1),
        );

        b.begin_step()?;
        let ids_t = b.from_host_bytes(bytemuck::cast_slice(&ids), Shape::new(&[seq_len])?, DType::U32)?;
        let mut x = b.alloc(Shape::new(&[seq_len, d])?, dt)?;
        b.embedding_gather(&self.embed, &ids_t, &mut x)?;

        let mut norm = b.alloc(Shape::new(&[seq_len, d])?, dt)?;
        let mut q = b.alloc(Shape::new(&[seq_len, d])?, dt)?;
        let mut k = b.alloc(Shape::new(&[seq_len, d])?, dt)?;
        let mut v = b.alloc(Shape::new(&[seq_len, d])?, dt)?;
        let mut ao = b.alloc(Shape::new(&[1, seq_len, nh, hd])?, dt)?;
        let mut proj = b.alloc(Shape::new(&[seq_len, d])?, dt)?;
        let mut w0 = b.alloc(Shape::new(&[seq_len, self.d_ff])?, dt)?;
        let mut w1 = b.alloc(Shape::new(&[seq_len, self.d_ff])?, dt)?;
        let mut geglu_in = b.alloc(Shape::new(&[seq_len, 2 * self.d_ff])?, dt)?;
        let mut ffn_act = b.alloc(Shape::new(&[seq_len, self.d_ff])?, dt)?;

        for l in &self.layers {
            b.rmsnorm(&x, &l.rms1, 1e-6, 0.0, &mut norm)?;
            b.matmul(&norm, &l.q, &mut q)?;
            b.matmul(&norm, &l.k, &mut k)?;
            b.matmul(&norm, &l.v, &mut v)?;
            let q4 = q.view_reshape(&[1, seq_len, nh, hd])?;
            let k4 = k.view_reshape(&[1, seq_len, nh, hd])?;
            let v4 = v.view_reshape(&[1, seq_len, nh, hd])?;
            b.full_attention(&q4, &k4, &v4, 1.0, false, &mut ao)?;
            let ao2 = ao.view_reshape(&[seq_len, d])?;
            b.matmul(&ao2, &l.o, &mut proj)?;
            b.add_inplace(&mut x, &proj)?;

            b.rmsnorm(&x, &l.rms2, 1e-6, 0.0, &mut norm)?;
            b.matmul(&norm, &l.wi_0, &mut w0)?;
            b.matmul(&norm, &l.wi_1, &mut w1)?;
            b.concat_last_dim(&w0, &w1, &mut geglu_in)?;
            b.gelu_mul(&geglu_in, &mut ffn_act)?;
            b.matmul(&ffn_act, &l.wo, &mut proj)?;
            b.add_inplace(&mut x, &proj)?;
        }

        let mut out = b.alloc(Shape::new(&[seq_len, d])?, dt)?;
        b.rmsnorm(&x, &self.final_norm, 1e-6, 0.0, &mut out)?;
        b.end_step_and_sync()?;
        out.view_reshape(&[1, seq_len, d])
    }
}

/// Unified Diffusion Text Encoder supporting Single CLIP (SD1.5), Dual CLIP (SDXL), and CLIP + T5 (FLUX.1).
pub enum PromptTextEncoder {
    Clip(ClipTextEncoder),
    DualClip {
        clip1: ClipTextEncoder,
        clip2: ClipTextEncoder,
    },
    Flux {
        clip: ClipTextEncoder,
        t5: T5TextEncoder,
    },
}

fn try_load_tok(dir: &Path, parent_sub: &str) -> Option<Tokenizer> {
    let local = dir.join("tokenizer.json");
    if local.exists() {
        if let Ok(t) = Tokenizer::from_file(local) {
            return Some(t);
        }
    }
    if let Some(parent) = dir.parent() {
        let p = parent.join(parent_sub).join("tokenizer.json");
        if p.exists() {
            if let Ok(t) = Tokenizer::from_file(p) {
                return Some(t);
            }
        }
    }
    None
}

impl PromptTextEncoder {
    pub fn from_synthetic(
        vocab_size: usize,
        hidden_size: usize,
        seq_len: usize,
        b: &dyn ComputeBackend,
        dt: DType,
    ) -> Result<Self> {
        Ok(Self::Clip(ClipTextEncoder::from_synthetic(
            vocab_size,
            hidden_size,
            seq_len,
            1,
            (hidden_size / 16).max(1),
            b,
            dt,
        )?))
    }

    pub fn from_synthetic_flux(
        vocab_size: usize,
        t5_dim: usize,
        pooled_dim: usize,
        seq_len: usize,
        b: &dyn ComputeBackend,
        dt: DType,
    ) -> Result<Self> {
        Ok(Self::Flux {
            clip: ClipTextEncoder::from_synthetic(vocab_size, pooled_dim, seq_len, 1, (pooled_dim / 16).max(1), b, dt)?,
            t5: T5TextEncoder::from_synthetic(vocab_size, t5_dim, seq_len, 1, (t5_dim / 16).max(1), b, dt)?,
        })
    }

    pub fn load(
        source: &WeightSource,
        seq_len: usize,
        b: &dyn ComputeBackend,
        dt: DType,
    ) -> Result<Self> {
        if source.contains("encoder.block.0.layer.0.SelfAttention.q.weight") {
            let t5 = T5TextEncoder::load(source, None, None, seq_len, b, dt)?;
            let clip = ClipTextEncoder::from_synthetic(256, 32, seq_len, 0, 1, b, dt)?;
            return Ok(Self::Flux { clip, t5 });
        }
        Ok(Self::Clip(ClipTextEncoder::load(
            source,
            None,
            None,
            seq_len,
            b,
            dt,
        )?))
    }

    pub fn load_from_pipeline_dir(
        dir: &Path,
        is_flux: bool,
        cond_dim: usize,
        pooled_dim: usize,
        b: &dyn ComputeBackend,
        dt: DType,
    ) -> Result<Self> {
        let parse_cfg = |sub: &Path| -> Option<serde_json::Value> {
            std::fs::read_to_string(sub.join("config.json"))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
        };
        if is_flux {
            let clip_dir = dir.join("text_encoder");
            let clip = if clip_dir.exists() {
                if let Ok(src) = WeightSource::open_safetensors_dir(&clip_dir) {
                    ClipTextEncoder::load(
                        &src,
                        parse_cfg(&clip_dir).as_ref(),
                        try_load_tok(&clip_dir, "tokenizer"),
                        77,
                        b,
                        dt,
                    )
                    .unwrap_or_else(|_| {
                        ClipTextEncoder::from_synthetic(256, pooled_dim, 16, 1, (pooled_dim / 16).max(1), b, dt).unwrap()
                    })
                } else {
                    ClipTextEncoder::from_synthetic(256, pooled_dim, 16, 1, (pooled_dim / 16).max(1), b, dt)?
                }
            } else {
                ClipTextEncoder::from_synthetic(256, pooled_dim, 16, 1, (pooled_dim / 16).max(1), b, dt)?
            };

            let t5_dir = dir.join("text_encoder_2");
            let t5 = if t5_dir.exists() {
                if let Ok(src) = WeightSource::open_safetensors_dir(&t5_dir) {
                    T5TextEncoder::load(
                        &src,
                        parse_cfg(&t5_dir).as_ref(),
                        try_load_tok(&t5_dir, "tokenizer_2"),
                        16,
                        b,
                        dt,
                    )
                    .unwrap_or_else(|_| {
                        T5TextEncoder::from_synthetic(256, cond_dim, 16, 1, (cond_dim / 16).max(1), b, dt).unwrap()
                    })
                } else {
                    T5TextEncoder::from_synthetic(256, cond_dim, 16, 1, (cond_dim / 16).max(1), b, dt)?
                }
            } else {
                T5TextEncoder::from_synthetic(256, cond_dim, 16, 1, (cond_dim / 16).max(1), b, dt)?
            };
            return Ok(Self::Flux { clip, t5 });
        }

        // SD 1.5 / SDXL
        let te1_dir = dir.join("text_encoder");
        let te2_dir = dir.join("text_encoder_2");
        if te1_dir.exists() && te2_dir.exists() {
            if let (Ok(s1), Ok(s2)) = (
                WeightSource::open_safetensors_dir(&te1_dir),
                WeightSource::open_safetensors_dir(&te2_dir),
            ) {
                let c1 = ClipTextEncoder::load(
                    &s1,
                    parse_cfg(&te1_dir).as_ref(),
                    try_load_tok(&te1_dir, "tokenizer"),
                    77,
                    b,
                    dt,
                )?;
                let c2 = ClipTextEncoder::load(
                    &s2,
                    parse_cfg(&te2_dir).as_ref(),
                    try_load_tok(&te2_dir, "tokenizer_2"),
                    77,
                    b,
                    dt,
                )?;
                return Ok(Self::DualClip { clip1: c1, clip2: c2 });
            }
        }
        if te1_dir.exists() {
            if let Ok(src) = WeightSource::open_safetensors_dir(&te1_dir) {
                if let Ok(c) = ClipTextEncoder::load(
                    &src,
                    parse_cfg(&te1_dir).as_ref(),
                    try_load_tok(&te1_dir, "tokenizer"),
                    77,
                    b,
                    dt,
                ) {
                    return Ok(Self::Clip(c));
                }
            }
        }
        Self::from_synthetic(256, cond_dim, 16, b, dt)
    }

    pub fn encode_full(&self, prompt: &str, b: &dyn ComputeBackend) -> Result<EncodedPrompt> {
        match self {
            PromptTextEncoder::Clip(c) => c.encode(prompt, b),
            PromptTextEncoder::DualClip { clip1, clip2 } => {
                let e1 = clip1.encode(prompt, b)?;
                let e2 = clip2.encode(prompt, b)?;
                let s = e1.seq_embeds.shape.dim(1)?;
                let d1 = e1.seq_embeds.shape.dim(2)?;
                let d2 = e2.seq_embeds.shape.dim(2)?;
                let a = e1.seq_embeds.view_reshape(&[s, d1])?;
                let c = e2.seq_embeds.view_reshape(&[s, d2])?;
                let mut cat = b.alloc(Shape::new(&[s, d1 + d2])?, a.dtype)?;
                b.begin_step()?;
                b.concat_last_dim(&a, &c, &mut cat)?;
                b.end_step_and_sync()?;
                Ok(EncodedPrompt {
                    seq_embeds: cat.view_reshape(&[1, s, d1 + d2])?,
                    pooled_embeds: e2.pooled_embeds,
                })
            }
            PromptTextEncoder::Flux { clip, t5 } => {
                let c = clip.encode(prompt, b)?;
                let t = t5.encode(prompt, b)?;
                Ok(EncodedPrompt {
                    seq_embeds: t,
                    pooled_embeds: c.pooled_embeds,
                })
            }
        }
    }

    pub fn encode_prompt(&self, prompt: &str, b: &dyn ComputeBackend) -> Result<Tensor> {
        Ok(self.encode_full(prompt, b)?.seq_embeds)
    }
}
