use crate::allocator::{cpu_bytes, cpu_bytes_mut};
use rayon::prelude::*;
use rinfer_core::{
    read_f32_elem, write_f32_elem, DType, Result, RinferError, RopeConfig, RopeScaling, RopeStyle,
    Tensor,
};

pub fn embedding_gather(table: &Tensor, token_ids: &Tensor, out: &mut Tensor) -> Result<()> {
    if table.shape.rank() != 2 || out.shape.rank() != 2 {
        return Err(RinferError::ShapeMismatch(
            "embedding_gather expects 2D table and output".into(),
        ));
    }
    let vocab = table.shape.dim(0)?;
    let hidden = table.shape.dim(1)?;
    let num_tokens = token_ids.numel();
    if out.shape.dim(0)? != num_tokens || out.shape.dim(1)? != hidden {
        return Err(RinferError::ShapeMismatch(format!(
            "embedding_gather output shape mismatch: expected [{num_tokens},{hidden}], got {}",
            out.shape
        )));
    }

    let tbl_bytes = cpu_bytes(table)?;
    let ids_bytes = cpu_bytes(token_ids)?;
    let tbl_dtype = table.dtype;
    let out_dtype = out.dtype;
    let ids_dtype = token_ids.dtype;
    let out_bytes = cpu_bytes_mut(out)?;
    let elem_out = out_dtype.size_bytes();

    if tbl_dtype == out_dtype {
        let row_bytes = hidden * elem_out;
        out_bytes
            .par_chunks_mut(row_bytes)
            .enumerate()
            .try_for_each(|(ti, dst_row)| -> Result<()> {
                let tid = read_id(ids_bytes, ti, ids_dtype)?;
                if tid >= vocab {
                    return Err(RinferError::InvalidArgument(format!(
                        "token_id {tid} >= vocab {vocab}"
                    )));
                }
                let src_off = tid * row_bytes;
                dst_row.copy_from_slice(&tbl_bytes[src_off..src_off + row_bytes]);
                Ok(())
            })
    } else {
        let row_bytes = hidden * elem_out;
        out_bytes
            .par_chunks_mut(row_bytes)
            .enumerate()
            .try_for_each(|(ti, dst_row)| -> Result<()> {
                let tid = read_id(ids_bytes, ti, ids_dtype)?;
                if tid >= vocab {
                    return Err(RinferError::InvalidArgument(format!(
                        "token_id {tid} >= vocab {vocab}"
                    )));
                }
                let base = tid * hidden;
                for i in 0..hidden {
                    let v = read_f32_elem(tbl_bytes, base + i, tbl_dtype);
                    write_f32_elem(dst_row, i, out_dtype, v);
                }
                Ok(())
            })
    }
}

#[inline]
pub(crate) fn read_id(bytes: &[u8], idx: usize, dtype: DType) -> Result<usize> {
    match dtype {
        DType::U32 => {
            let o = idx * 4;
            Ok(u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) as usize)
        }
        DType::I32 => {
            let o = idx * 4;
            let v = i32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
            if v < 0 {
                return Err(RinferError::InvalidArgument(format!("negative id {v}")));
            }
            Ok(v as usize)
        }
        DType::I64 => {
            let o = idx * 8;
            let v = i64::from_le_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
                bytes[o + 4],
                bytes[o + 5],
                bytes[o + 6],
                bytes[o + 7],
            ]);
            if v < 0 {
                return Err(RinferError::InvalidArgument(format!("negative id {v}")));
            }
            Ok(v as usize)
        }
        _ => Err(RinferError::DTypeMismatch {
            expected: "u32/i32/i64".into(),
            got: dtype.to_string(),
        }),
    }
}

pub fn rmsnorm(
    x: &Tensor,
    weight: &Tensor,
    eps: f32,
    offset: f32,
    out: &mut Tensor,
) -> Result<()> {
    let rank = x.shape.rank();
    let hidden = x.shape.dim(rank - 1)?;
    if weight.numel() != hidden || x.shape != out.shape {
        return Err(RinferError::ShapeMismatch("rmsnorm shape mismatch".into()));
    }
    let _rows = x.numel() / hidden;
    let x_bytes = cpu_bytes(x)?;
    let w_bytes = cpu_bytes(weight)?;
    let x_dt = x.dtype;
    let w_dt = weight.dtype;
    let o_dt = out.dtype;
    let out_bytes = cpu_bytes_mut(out)?;
    let row_out_bytes = hidden * o_dt.size_bytes();

    out_bytes
        .par_chunks_mut(row_out_bytes)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let base = r * hidden;
            let mut ss = 0.0f32;
            for i in 0..hidden {
                let v = read_f32_elem(x_bytes, base + i, x_dt);
                ss += v * v;
            }
            let inv_rms = 1.0f32 / (ss / hidden as f32 + eps).sqrt();
            for i in 0..hidden {
                let v = read_f32_elem(x_bytes, base + i, x_dt);
                let w = read_f32_elem(w_bytes, i, w_dt) + offset;
                write_f32_elem(dst_row, i, o_dt, v * inv_rms * w);
            }
        });
    Ok(())
}

pub fn add_rmsnorm(
    x: &mut Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f32,
    offset: f32,
    norm_out: &mut Tensor,
) -> Result<()> {
    let rank = x.shape.rank();
    let hidden = x.shape.dim(rank - 1)?;
    if x.shape != residual.shape || x.shape != norm_out.shape || weight.numel() != hidden {
        return Err(RinferError::ShapeMismatch(
            "add_rmsnorm shape mismatch".into(),
        ));
    }
    let x_dt = x.dtype;
    let r_dt = residual.dtype;
    let w_dt = weight.dtype;
    let o_dt = norm_out.dtype;
    let r_bytes = cpu_bytes(residual)?;
    let w_bytes = cpu_bytes(weight)?;
    let x_bytes = cpu_bytes_mut(x)?;
    let row_x_bytes = hidden * x_dt.size_bytes();
    let row_o_bytes = hidden * o_dt.size_bytes();

    // Access norm_out mutably after x_bytes borrow? Cannot hold two &mut on same if disjoint,
    // wait: x and norm_out are distinct tensors.
    let out_bytes = unsafe {
        let buf = norm_out
            .buffer
            .downcast_ref::<crate::allocator::CpuBuffer>()
            .ok_or_else(|| RinferError::DeviceMismatch {
                expected: "cpu".into(),
                got: norm_out.device().to_string(),
            })?;
        std::slice::from_raw_parts_mut(
            buf.as_mut_ptr().add(norm_out.byte_offset),
            norm_out.size_bytes(),
        )
    };

    x_bytes
        .par_chunks_mut(row_x_bytes)
        .zip(out_bytes.par_chunks_mut(row_o_bytes))
        .enumerate()
        .for_each(|(r, (x_row, o_row))| {
            let base = r * hidden;
            let mut ss = 0.0f32;
            for i in 0..hidden {
                let xv = read_f32_elem(x_row, i, x_dt) + read_f32_elem(r_bytes, base + i, r_dt);
                write_f32_elem(x_row, i, x_dt, xv);
                ss += xv * xv;
            }
            let inv_rms = 1.0f32 / (ss / hidden as f32 + eps).sqrt();
            for i in 0..hidden {
                let xv = read_f32_elem(x_row, i, x_dt);
                let w = read_f32_elem(w_bytes, i, w_dt) + offset;
                write_f32_elem(o_row, i, o_dt, xv * inv_rms * w);
            }
        });
    Ok(())
}

/// Computes RoPE inverse frequency for pair index `pair_idx` (`0 .. rotary_dim/2`).
#[inline]
pub(crate) fn rope_inv_freq(pair_idx: usize, rope: &RopeConfig) -> (f32, f32) {
    let base_freq = 1.0f32 / rope.theta.powf((2 * pair_idx) as f32 / rope.rotary_dim as f32);
    match &rope.scaling {
        RopeScaling::None | RopeScaling::MRope { .. } => (base_freq, 1.0),
        RopeScaling::Linear { factor } => (base_freq / factor, 1.0),
        RopeScaling::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings,
        } => {
            let wavelen = std::f32::consts::TAU / base_freq;
            let orig = *original_max_position_embeddings as f32;
            let high_wavelen = orig / high_freq_factor;
            let low_wavelen = orig / low_freq_factor;
            let scaled = if wavelen < high_wavelen {
                base_freq
            } else if wavelen > low_wavelen {
                base_freq / factor
            } else {
                let smooth = (orig / wavelen - low_freq_factor)
                    / (high_freq_factor - low_freq_factor);
                (1.0 - smooth) * base_freq / factor + smooth * base_freq
            };
            (scaled, 1.0)
        }
        RopeScaling::YaRN {
            factor,
            original_max_position_embeddings,
            beta_fast,
            beta_slow,
            attention_factor,
        } => {
            let orig = *original_max_position_embeddings as f32;
            let low = (rope.rotary_dim as f32
                * (orig / (beta_fast * std::f32::consts::TAU)).ln()
                / (2.0 * rope.theta.ln()))
            .floor()
            .max(0.0);
            let high = (rope.rotary_dim as f32
                * (orig / (beta_slow * std::f32::consts::TAU)).ln()
                / (2.0 * rope.theta.ln()))
            .ceil()
            .min((rope.rotary_dim - 1) as f32);
            let ramp = if (high - low).abs() < 1e-6 {
                0.0
            } else {
                ((pair_idx as f32 - low) / (high - low)).clamp(0.0, 1.0)
            };
            let inv = base_freq * ((1.0 - ramp) / factor + ramp);
            (inv, *attention_factor)
        }
    }
}

fn apply_qk_head_norm_and_rope(
    bytes: &mut [u8],
    dt: DType,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    norm_bytes: Option<(&[u8], DType)>,
    pos_bytes: &[u8],
    pos_dt: DType,
    rope: &RopeConfig,
    eps: f32,
) -> Result<()> {
    let head_bytes = head_dim * dt.size_bytes();
    let half_rot = rope.rotary_dim / 2;

    bytes
        .par_chunks_mut(head_bytes)
        .enumerate()
        .try_for_each(|(idx, head_slice)| -> Result<()> {
            let tok = idx / num_heads;
            let pos = read_id(pos_bytes, tok, pos_dt)? as f32;

            let mut buf = [0.0f32; 256];
            let mut heap_buf = Vec::new();
            let vals: &mut [f32] = if head_dim <= 256 {
                &mut buf[..head_dim]
            } else {
                heap_buf.resize(head_dim, 0.0f32);
                &mut heap_buf
            };

            for i in 0..head_dim {
                vals[i] = read_f32_elem(head_slice, i, dt);
            }

            // Optional per-head RMSNorm (Qwen3) BEFORE RoPE
            if let Some((nw, n_dt)) = norm_bytes {
                let mut ss = 0.0f32;
                for &v in vals.iter() {
                    ss += v * v;
                }
                let inv = 1.0f32 / (ss / head_dim as f32 + eps).sqrt();
                for i in 0..head_dim {
                    vals[i] = vals[i] * inv * read_f32_elem(nw, i, n_dt);
                }
            }

            // RoPE
            match rope.style {
                RopeStyle::NeoX => {
                    for p in 0..half_rot {
                        let (inv_freq, mscale) = rope_inv_freq(p, rope);
                        let angle = pos * inv_freq;
                        let (sin_a, cos_a) = angle.sin_cos();
                        let x0 = vals[p];
                        let x1 = vals[p + half_rot];
                        vals[p] = (x0 * cos_a - x1 * sin_a) * mscale;
                        vals[p + half_rot] = (x0 * sin_a + x1 * cos_a) * mscale;
                    }
                }
                RopeStyle::GptJ => {
                    for p in 0..half_rot {
                        let (inv_freq, mscale) = rope_inv_freq(p, rope);
                        let angle = pos * inv_freq;
                        let (sin_a, cos_a) = angle.sin_cos();
                        let x0 = vals[2 * p];
                        let x1 = vals[2 * p + 1];
                        vals[2 * p] = (x0 * cos_a - x1 * sin_a) * mscale;
                        vals[2 * p + 1] = (x0 * sin_a + x1 * cos_a) * mscale;
                    }
                }
            }

            for i in 0..head_dim {
                write_f32_elem(head_slice, i, dt, vals[i]);
            }
            Ok(())
        })?;
    let _ = num_tokens;
    Ok(())
}

pub fn qk_norm_rope(
    q: &mut Tensor,
    k: &mut Tensor,
    q_norm: Option<&Tensor>,
    k_norm: Option<&Tensor>,
    positions: &Tensor,
    rope: &RopeConfig,
    eps: f32,
) -> Result<()> {
    if q.shape.rank() != 3 || k.shape.rank() != 3 {
        return Err(RinferError::ShapeMismatch(
            "qk_norm_rope expects 3D [T, H, D] tensors".into(),
        ));
    }
    let t = q.shape.dim(0)?;
    let hq = q.shape.dim(1)?;
    let d = q.shape.dim(2)?;
    let hk = k.shape.dim(1)?;
    if k.shape.dim(0)? != t || k.shape.dim(2)? != d || positions.numel() != t {
        return Err(RinferError::ShapeMismatch(
            "qk_norm_rope dimension mismatch".into(),
        ));
    }
    let pos_bytes = cpu_bytes(positions)?;
    let pos_dt = positions.dtype;
    let qn = match q_norm {
        Some(n) => Some((cpu_bytes(n)?, n.dtype)),
        None => None,
    };
    let kn = match k_norm {
        Some(n) => Some((cpu_bytes(n)?, n.dtype)),
        None => None,
    };

    let q_dt = q.dtype;
    let q_bytes = cpu_bytes_mut(q)?;
    apply_qk_head_norm_and_rope(q_bytes, q_dt, t, hq, d, qn, pos_bytes, pos_dt, rope, eps)?;

    let k_dt = k.dtype;
    let k_bytes = cpu_bytes_mut(k)?;
    apply_qk_head_norm_and_rope(k_bytes, k_dt, t, hk, d, kn, pos_bytes, pos_dt, rope, eps)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn fused_qkv_norm_rope_cache(
    qkv: &Tensor,
    q_norm_w: Option<&Tensor>,
    k_norm_w: Option<&Tensor>,
    positions: &Tensor,
    slot_mapping: &Tensor,
    rope: &RopeConfig,
    rms_eps: f32,
    attn_temp_tuning: Option<(f32, f32)>,
    kv_scale: Option<(f32, f32)>,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_out: &mut Tensor,
    k_cache: &mut Tensor,
    v_cache: &mut Tensor,
) -> Result<()> {
    let t = qkv.shape.dim(0)?;
    if t == 0 {
        return Ok(());
    }
    let qkv_stride = (num_q_heads + 2 * num_kv_heads) * head_dim;
    if qkv.shape.dim(1)? != qkv_stride
        || q_out.shape.as_slice() != [t, num_q_heads, head_dim]
        || positions.numel() != t
        || slot_mapping.numel() != t
    {
        return Err(RinferError::ShapeMismatch(
            "fused_qkv_norm_rope_cache shape mismatch".into(),
        ));
    }
    let block_size = k_cache.shape.dim(2)?;
    let (k_inv_scale, v_inv_scale) = kv_scale
        .map(|(ks, vs)| (1.0f32 / ks, 1.0f32 / vs))
        .unwrap_or((1.0f32, 1.0f32));

    let qkv_bytes = cpu_bytes(qkv)?;
    let qkv_dt = qkv.dtype;
    let q_out_dt = q_out.dtype;
    let cache_dt = k_cache.dtype;
    let pos_bytes = cpu_bytes(positions)?;
    let pos_dt = positions.dtype;
    let slots: &[i32] = bytemuck::cast_slice(cpu_bytes(slot_mapping)?);
    let qn = match q_norm_w {
        Some(n) => Some((cpu_bytes(n)?, n.dtype)),
        None => None,
    };
    let kn = match k_norm_w {
        Some(n) => Some((cpu_bytes(n)?, n.dtype)),
        None => None,
    };
    let half_rot = rope.rotary_dim / 2;

    let q_out_bytes = cpu_bytes_mut(q_out)?;
    let q_tok_bytes = num_q_heads * head_dim * q_out_dt.size_bytes();

    // Parallelize Q normalization + RoPE + temperature scaling -> q_out
    q_out_bytes
        .par_chunks_mut(q_tok_bytes)
        .enumerate()
        .try_for_each(|(ti, dst_tok)| -> Result<()> {
            let pos = read_id(pos_bytes, ti, pos_dt)? as f32;
            let mult = match attn_temp_tuning {
                Some((sf, fl)) => {
                    1.0f32 + sf * (((pos + 1.0f32) / fl).floor().max(1.0f32)).ln().max(0.0f32)
                }
                None => 1.0f32,
            };
            let mut vals = vec![0.0f32; head_dim];
            for h in 0..num_q_heads {
                let src_base = ti * qkv_stride + h * head_dim;
                for i in 0..head_dim {
                    vals[i] = read_f32_elem(qkv_bytes, src_base + i, qkv_dt);
                }
                if let Some((nw, n_dt)) = qn {
                    let ss: f32 = vals.iter().map(|v| v * v).sum();
                    let inv = 1.0f32 / (ss / head_dim as f32 + rms_eps).sqrt();
                    for i in 0..head_dim {
                        vals[i] = vals[i] * inv * read_f32_elem(nw, i, n_dt);
                    }
                }
                for p in 0..half_rot {
                    let (inv_freq, mscale) = rope_inv_freq(p, rope);
                    let angle = pos * inv_freq;
                    let (sin_a, cos_a) = angle.sin_cos();
                    let (i0, i1) = match rope.style {
                        RopeStyle::NeoX => (p, p + half_rot),
                        RopeStyle::GptJ => (2 * p, 2 * p + 1),
                    };
                    let x0 = vals[i0];
                    let x1 = vals[i1];
                    vals[i0] = (x0 * cos_a - x1 * sin_a) * mscale;
                    vals[i1] = (x0 * sin_a + x1 * cos_a) * mscale;
                }
                let dst_base = h * head_dim;
                for i in 0..head_dim {
                    write_f32_elem(dst_tok, dst_base + i, q_out_dt, vals[i] * mult);
                }
            }
            Ok(())
        })?;

    // K norm + RoPE + scale -> k_cache, V scale -> v_cache
    let k_cache_bytes = cpu_bytes_mut(k_cache)?;
    let v_cache_bytes = cpu_bytes_mut(v_cache)?;
    let mut vals = vec![0.0f32; head_dim];
    for ti in 0..t {
        let slot = slots[ti];
        if slot < 0 {
            continue;
        }
        let pos = read_id(pos_bytes, ti, pos_dt)? as f32;
        let blk = (slot as usize) / block_size;
        let off = (slot as usize) % block_size;
        for kvh in 0..num_kv_heads {
            let k_src_base = ti * qkv_stride + (num_q_heads + kvh) * head_dim;
            let v_src_base = ti * qkv_stride + (num_q_heads + num_kv_heads + kvh) * head_dim;
            let cache_base = ((blk * num_kv_heads + kvh) * block_size + off) * head_dim;
            for i in 0..head_dim {
                vals[i] = read_f32_elem(qkv_bytes, k_src_base + i, qkv_dt);
            }
            if let Some((nw, n_dt)) = kn {
                let ss: f32 = vals.iter().map(|v| v * v).sum();
                let inv = 1.0f32 / (ss / head_dim as f32 + rms_eps).sqrt();
                for i in 0..head_dim {
                    vals[i] = vals[i] * inv * read_f32_elem(nw, i, n_dt);
                }
            }
            for p in 0..half_rot {
                let (inv_freq, mscale) = rope_inv_freq(p, rope);
                let angle = pos * inv_freq;
                let (sin_a, cos_a) = angle.sin_cos();
                let (i0, i1) = match rope.style {
                    RopeStyle::NeoX => (p, p + half_rot),
                    RopeStyle::GptJ => (2 * p, 2 * p + 1),
                };
                let x0 = vals[i0];
                let x1 = vals[i1];
                vals[i0] = (x0 * cos_a - x1 * sin_a) * mscale;
                vals[i1] = (x0 * sin_a + x1 * cos_a) * mscale;
            }
            for i in 0..head_dim {
                write_f32_elem(k_cache_bytes, cache_base + i, cache_dt, vals[i] * k_inv_scale);
                let vv = read_f32_elem(qkv_bytes, v_src_base + i, qkv_dt) * v_inv_scale;
                write_f32_elem(v_cache_bytes, cache_base + i, cache_dt, vv);
            }
        }
    }
    Ok(())
}

/// 3D M-RoPE for Qwen2.5-VL & Qwen3-VL (`positions_3d [3, T]`).
pub fn mrope(
    q: &mut Tensor,
    k: &mut Tensor,
    q_norm: Option<&Tensor>,
    k_norm: Option<&Tensor>,
    positions_3d: &Tensor,
    rope: &RopeConfig,
    eps: f32,
) -> Result<()> {
    let t = q.shape.dim(0)?;
    let hq = q.shape.dim(1)?;
    let d = q.shape.dim(2)?;
    let hk = k.shape.dim(1)?;
    if positions_3d.shape.as_slice() != [3, t] {
        return Err(RinferError::ShapeMismatch(format!(
            "mrope positions_3d must be [3, {t}], got {}",
            positions_3d.shape
        )));
    }
    let (sections, interleaved) = match rope.scaling {
        RopeScaling::MRope {
            sections,
            interleaved,
        } => (sections, interleaved),
        _ => ([d / 6, d / 6, d / 2 - 2 * (d / 6)], false),
    };
    let pos_bytes = cpu_bytes(positions_3d)?;
    let pos_dt = positions_3d.dtype;
    let qn = match q_norm {
        Some(n) => Some((cpu_bytes(n)?, n.dtype)),
        None => None,
    };
    let kn = match k_norm {
        Some(n) => Some((cpu_bytes(n)?, n.dtype)),
        None => None,
    };

    let apply = |bytes: &mut [u8],
                 dt: DType,
                 num_heads: usize,
                 norm: Option<(&[u8], DType)>|
     -> Result<()> {
        let head_bytes = d * dt.size_bytes();
        let half_rot = rope.rotary_dim / 2;
        bytes
            .par_chunks_mut(head_bytes)
            .enumerate()
            .try_for_each(|(idx, head_slice)| -> Result<()> {
                let tok = idx / num_heads;
                let p_t = read_id(pos_bytes, tok, pos_dt)? as f32;
                let p_h = read_id(pos_bytes, t + tok, pos_dt)? as f32;
                let p_w = read_id(pos_bytes, 2 * t + tok, pos_dt)? as f32;

                let mut vals = vec![0.0f32; d];
                for i in 0..d {
                    vals[i] = read_f32_elem(head_slice, i, dt);
                }
                if let Some((nw, n_dt)) = norm {
                    let ss: f32 = vals.iter().map(|v| v * v).sum();
                    let inv = 1.0f32 / (ss / d as f32 + eps).sqrt();
                    for i in 0..d {
                        vals[i] = vals[i] * inv * read_f32_elem(nw, i, n_dt);
                    }
                }
                for p in 0..half_rot {
                    let axis = if interleaved {
                        p % 3
                    } else if p < sections[0] {
                        0
                    } else if p < sections[0] + sections[1] {
                        1
                    } else {
                        2
                    };
                    let pos = match axis {
                        0 => p_t,
                        1 => p_h,
                        _ => p_w,
                    };
                    let inv_freq =
                        1.0f32 / rope.theta.powf((2 * p) as f32 / rope.rotary_dim as f32);
                    let (sin_a, cos_a) = (pos * inv_freq).sin_cos();
                    let x0 = vals[p];
                    let x1 = vals[p + half_rot];
                    vals[p] = x0 * cos_a - x1 * sin_a;
                    vals[p + half_rot] = x0 * sin_a + x1 * cos_a;
                }
                for i in 0..d {
                    write_f32_elem(head_slice, i, dt, vals[i]);
                }
                Ok(())
            })
    };

    let q_dt = q.dtype;
    let q_bytes = cpu_bytes_mut(q)?;
    apply(q_bytes, q_dt, hq, qn)?;
    let k_dt = k.dtype;
    let k_bytes = cpu_bytes_mut(k)?;
    apply(k_bytes, k_dt, hk, kn)?;
    Ok(())
}

pub fn silu_mul(gate_up: &Tensor, out: &mut Tensor) -> Result<()> {
    let rank = gate_up.shape.rank();
    let two_i = gate_up.shape.dim(rank - 1)?;
    let inter = two_i / 2;
    if two_i != inter * 2 || out.shape.dim(rank - 1)? != inter {
        return Err(RinferError::ShapeMismatch("silu_mul shape mismatch".into()));
    }
    let in_bytes = cpu_bytes(gate_up)?;
    let in_dt = gate_up.dtype;
    let out_dt = out.dtype;
    let out_bytes = cpu_bytes_mut(out)?;
    let row_out_bytes = inter * out_dt.size_bytes();

    out_bytes
        .par_chunks_mut(row_out_bytes)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let base = r * two_i;
            for i in 0..inter {
                let g = read_f32_elem(in_bytes, base + i, in_dt);
                let u = read_f32_elem(in_bytes, base + inter + i, in_dt);
                let silu = g / (1.0f32 + (-g).exp());
                write_f32_elem(dst_row, i, out_dt, silu * u);
            }
        });
    Ok(())
}

#[inline(always)]
pub(crate) fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh())
}

#[inline(always)]
pub(crate) fn gelu_exact(x: f32) -> f32 {
    // erf approximation max error < 1.5e-7 (Abramowitz & Stegun 7.1.26)
    let ax = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = (1.0 - poly * (-ax * ax).exp()).copysign(x);
    0.5 * x * (1.0 + erf)
}

pub fn gelu_mul(gate_up: &Tensor, out: &mut Tensor) -> Result<()> {
    let rank = gate_up.shape.rank();
    let two_i = gate_up.shape.dim(rank - 1)?;
    let inter = two_i / 2;
    if two_i != inter * 2 || out.shape.dim(rank - 1)? != inter {
        return Err(RinferError::ShapeMismatch("gelu_mul shape mismatch".into()));
    }
    let in_bytes = cpu_bytes(gate_up)?;
    let in_dt = gate_up.dtype;
    let out_dt = out.dtype;
    let out_bytes = cpu_bytes_mut(out)?;
    let row_out_bytes = inter * out_dt.size_bytes();

    out_bytes
        .par_chunks_mut(row_out_bytes)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let base = r * two_i;
            for i in 0..inter {
                let g = read_f32_elem(in_bytes, base + i, in_dt);
                let u = read_f32_elem(in_bytes, base + inter + i, in_dt);
                write_f32_elem(dst_row, i, out_dt, gelu_tanh(g) * u);
            }
        });
    Ok(())
}

pub fn add_inplace(a: &mut Tensor, b: &Tensor) -> Result<()> {
    if a.shape != b.shape {
        return Err(RinferError::ShapeMismatch(format!(
            "add_inplace: {} vs {}",
            a.shape, b.shape
        )));
    }
    let n = a.numel();
    let a_dt = a.dtype;
    let b_dt = b.dtype;
    let b_bytes = cpu_bytes(b)?;
    let a_bytes = cpu_bytes_mut(a)?;
    for i in 0..n {
        let av = read_f32_elem(a_bytes, i, a_dt);
        let bv = read_f32_elem(b_bytes, i, b_dt);
        write_f32_elem(a_bytes, i, a_dt, av + bv);
    }
    Ok(())
}

pub fn add_bias_inplace(a: &mut Tensor, bias: &Tensor) -> Result<()> {
    let rank = a.shape.rank();
    let cols = a.shape.dim(rank - 1)?;
    if bias.numel() != cols {
        return Err(RinferError::ShapeMismatch(
            "add_bias_inplace bias len mismatch".into(),
        ));
    }
    let a_dt = a.dtype;
    let b_dt = bias.dtype;
    let b_bytes = cpu_bytes(bias)?;
    let a_bytes = cpu_bytes_mut(a)?;
    let row_bytes = cols * a_dt.size_bytes();
    a_bytes
        .par_chunks_mut(row_bytes)
        .for_each(|row| {
            for i in 0..cols {
                let av = read_f32_elem(row, i, a_dt);
                let bv = read_f32_elem(b_bytes, i, b_dt);
                write_f32_elem(row, i, a_dt, av + bv);
            }
        });
    Ok(())
}

pub fn scale_inplace(a: &mut Tensor, scale: f32) -> Result<()> {
    let n = a.numel();
    let dt = a.dtype;
    let a_bytes = cpu_bytes_mut(a)?;
    for i in 0..n {
        let v = read_f32_elem(a_bytes, i, dt);
        write_f32_elem(a_bytes, i, dt, v * scale);
    }
    Ok(())
}

pub fn cast_dtype(src: &Tensor, dst: &mut Tensor) -> Result<()> {
    if src.shape != dst.shape {
        return Err(RinferError::ShapeMismatch(
            "cast_dtype shape mismatch".into(),
        ));
    }
    let n = src.numel();
    let s_dt = src.dtype;
    let d_dt = dst.dtype;
    let s_bytes = cpu_bytes(src)?;
    let d_bytes = cpu_bytes_mut(dst)?;
    if s_dt == d_dt {
        d_bytes.copy_from_slice(s_bytes);
        return Ok(());
    }
    for i in 0..n {
        let v = read_f32_elem(s_bytes, i, s_dt);
        write_f32_elem(d_bytes, i, d_dt, v);
    }
    Ok(())
}

pub fn layer_norm(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f32,
    out: &mut Tensor,
) -> Result<()> {
    let rank = x.shape.rank();
    let hidden = x.shape.dim(rank - 1)?;
    if x.shape != out.shape {
        return Err(RinferError::ShapeMismatch(
            "layer_norm shape mismatch".into(),
        ));
    }
    let x_bytes = cpu_bytes(x)?;
    let w_opt = match weight {
        Some(w) => Some((cpu_bytes(w)?, w.dtype)),
        None => None,
    };
    let b_opt = match bias {
        Some(b) => Some((cpu_bytes(b)?, b.dtype)),
        None => None,
    };
    let x_dt = x.dtype;
    let o_dt = out.dtype;
    let out_bytes = cpu_bytes_mut(out)?;
    let row_bytes = hidden * o_dt.size_bytes();

    out_bytes
        .par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let base = r * hidden;
            let mut mean = 0.0f32;
            for i in 0..hidden {
                mean += read_f32_elem(x_bytes, base + i, x_dt);
            }
            mean /= hidden as f32;
            let mut var = 0.0f32;
            for i in 0..hidden {
                let d = read_f32_elem(x_bytes, base + i, x_dt) - mean;
                var += d * d;
            }
            let inv = 1.0f32 / (var / hidden as f32 + eps).sqrt();
            for i in 0..hidden {
                let mut val = (read_f32_elem(x_bytes, base + i, x_dt) - mean) * inv;
                if let Some((wb, wdt)) = w_opt {
                    val *= read_f32_elem(wb, i, wdt);
                }
                if let Some((bb, bdt)) = b_opt {
                    val += read_f32_elem(bb, i, bdt);
                }
                write_f32_elem(dst_row, i, o_dt, val);
            }
        });
    Ok(())
}

pub fn group_norm(
    x: &Tensor,
    num_groups: usize,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f32,
    out: &mut Tensor,
) -> Result<()> {
    if x.shape.rank() != 4 || x.shape != out.shape {
        return Err(RinferError::ShapeMismatch(
            "group_norm expects 4D [B, C, H, W]".into(),
        ));
    }
    let _b = x.shape.dim(0)?;
    let c = x.shape.dim(1)?;
    let h = x.shape.dim(2)?;
    let w = x.shape.dim(3)?;
    if c % num_groups != 0 {
        return Err(RinferError::ShapeMismatch(format!(
            "channels {c} not divisible by num_groups {num_groups}"
        )));
    }
    let c_per_g = c / num_groups;
    let hw = h * w;
    let group_elems = c_per_g * hw;

    let x_bytes = cpu_bytes(x)?;
    let w_opt = match weight {
        Some(wt) => Some((cpu_bytes(wt)?, wt.dtype)),
        None => None,
    };
    let b_opt = match bias {
        Some(bt) => Some((cpu_bytes(bt)?, bt.dtype)),
        None => None,
    };
    let x_dt = x.dtype;
    let o_dt = out.dtype;
    let out_bytes = cpu_bytes_mut(out)?;
    let grp_out_bytes = group_elems * o_dt.size_bytes();

    out_bytes
        .par_chunks_mut(grp_out_bytes)
        .enumerate()
        .for_each(|(bg, dst_grp)| {
            let bi = bg / num_groups;
            let gi = bg % num_groups;
            let c_start = gi * c_per_g;
            let x_base = (bi * c + c_start) * hw;

            let mut mean = 0.0f32;
            for i in 0..group_elems {
                mean += read_f32_elem(x_bytes, x_base + i, x_dt);
            }
            mean /= group_elems as f32;

            let mut var = 0.0f32;
            for i in 0..group_elems {
                let d = read_f32_elem(x_bytes, x_base + i, x_dt) - mean;
                var += d * d;
            }
            let inv = 1.0f32 / (var / group_elems as f32 + eps).sqrt();

            for ci in 0..c_per_g {
                let ch = c_start + ci;
                let gamma = w_opt.map_or(1.0, |(wb, dt)| read_f32_elem(wb, ch, dt));
                let beta = b_opt.map_or(0.0, |(bb, dt)| read_f32_elem(bb, ch, dt));
                for sp in 0..hw {
                    let idx = ci * hw + sp;
                    let v = (read_f32_elem(x_bytes, x_base + idx, x_dt) - mean) * inv;
                    write_f32_elem(dst_grp, idx, o_dt, v * gamma + beta);
                }
            }
        });
    Ok(())
}

pub fn gelu_inplace(x: &mut Tensor, approx_tanh: bool) -> Result<()> {
    let n = x.numel();
    let dt = x.dtype;
    let bytes = cpu_bytes_mut(x)?;
    for i in 0..n {
        let v = read_f32_elem(bytes, i, dt);
        let out = if approx_tanh {
            gelu_tanh(v)
        } else {
            gelu_exact(v)
        };
        write_f32_elem(bytes, i, dt, out);
    }
    Ok(())
}

pub fn silu_inplace(x: &mut Tensor) -> Result<()> {
    let n = x.numel();
    let dt = x.dtype;
    let bytes = cpu_bytes_mut(x)?;
    for i in 0..n {
        let v = read_f32_elem(bytes, i, dt);
        write_f32_elem(bytes, i, dt, v / (1.0 + (-v).exp()));
    }
    Ok(())
}

pub fn ada_ln_zero(
    x: &Tensor,
    shift: &Tensor,
    scale: &Tensor,
    eps: f32,
    out: &mut Tensor,
) -> Result<()> {
    let rank = x.shape.rank();
    let hidden = x.shape.dim(rank - 1)?;
    if x.shape != out.shape || shift.numel() != hidden || scale.numel() != hidden {
        return Err(RinferError::ShapeMismatch(
            "ada_ln_zero shape mismatch".into(),
        ));
    }
    let xb = cpu_bytes(x)?;
    let shb = cpu_bytes(shift)?;
    let scb = cpu_bytes(scale)?;
    let x_dt = x.dtype;
    let sh_dt = shift.dtype;
    let sc_dt = scale.dtype;
    let o_dt = out.dtype;
    let ob = cpu_bytes_mut(out)?;
    let row_bytes = hidden * o_dt.size_bytes();

    ob.par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(r, dst)| {
            let base = r * hidden;
            let mut mean = 0.0f32;
            for i in 0..hidden {
                mean += read_f32_elem(xb, base + i, x_dt);
            }
            mean /= hidden as f32;
            let mut var = 0.0f32;
            for i in 0..hidden {
                let d = read_f32_elem(xb, base + i, x_dt) - mean;
                var += d * d;
            }
            let inv = 1.0f32 / (var / hidden as f32 + eps).sqrt();
            for i in 0..hidden {
                let n = (read_f32_elem(xb, base + i, x_dt) - mean) * inv;
                let s = read_f32_elem(scb, i, sc_dt);
                let b = read_f32_elem(shb, i, sh_dt);
                write_f32_elem(dst, i, o_dt, n * (1.0 + s) + b);
            }
        });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn split_qkv(
    qkv: &Tensor,
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    q: &mut Tensor,
    k: &mut Tensor,
    v: &mut Tensor,
) -> Result<()> {
    let t = qkv.shape.dim(0)?;
    let total = q_dim + k_dim + v_dim;
    if qkv.shape.dim(1)? != total
        || q.shape.as_slice() != [t, q_dim]
        || k.shape.as_slice() != [t, k_dim]
        || (v_dim > 0 && v.shape.as_slice() != [t, v_dim])
        || q.dtype != qkv.dtype
        || k.dtype != qkv.dtype
        || (v_dim > 0 && v.dtype != qkv.dtype)
    {
        return Err(RinferError::ShapeMismatch("split_qkv shape/dtype mismatch".into()));
    }
    let es = qkv.dtype.size_bytes();
    let q_bytes = q_dim * es;
    let k_bytes = k_dim * es;
    let v_bytes = v_dim * es;
    let row_bytes = total * es;
    let src = cpu_bytes(qkv)?;
    let qb = cpu_bytes_mut(q)?.as_mut_ptr();
    let kb = cpu_bytes_mut(k)?.as_mut_ptr();
    let vb = if v_bytes > 0 {
        cpu_bytes_mut(v)?.as_mut_ptr()
    } else {
        std::ptr::null_mut()
    };
    for ti in 0..t {
        let s = &src[ti * row_bytes..(ti + 1) * row_bytes];
        unsafe {
            std::ptr::copy_nonoverlapping(s.as_ptr(), qb.add(ti * q_bytes), q_bytes);
            std::ptr::copy_nonoverlapping(s[q_bytes..].as_ptr(), kb.add(ti * k_bytes), k_bytes);
            if v_bytes > 0 {
                std::ptr::copy_nonoverlapping(
                    s[q_bytes + k_bytes..].as_ptr(),
                    vb.add(ti * v_bytes),
                    v_bytes,
                );
            }
        }
    }
    Ok(())
}

pub fn concat_last_dim(a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
    let t = a.shape.dim(0)?;
    let d0 = a.shape.dim(1)?;
    let d1 = b.shape.dim(1)?;
    if b.shape.dim(0)? != t
        || out.shape.as_slice() != [t, d0 + d1]
        || a.dtype != b.dtype
        || out.dtype != a.dtype
    {
        return Err(RinferError::ShapeMismatch(
            "concat_last_dim shape/dtype mismatch".into(),
        ));
    }
    let es = a.dtype.size_bytes();
    let b0 = d0 * es;
    let b1 = d1 * es;
    let row_b = b0 + b1;
    let ab = cpu_bytes(a)?;
    let bb = cpu_bytes(b)?;
    let ob = cpu_bytes_mut(out)?;
    for ti in 0..t {
        let dst = &mut ob[ti * row_b..(ti + 1) * row_b];
        dst[..b0].copy_from_slice(&ab[ti * b0..(ti + 1) * b0]);
        dst[b0..].copy_from_slice(&bb[ti * b1..(ti + 1) * b1]);
    }
    Ok(())
}

pub fn select_rows(src: &Tensor, indices: &Tensor, out: &mut Tensor) -> Result<()> {
    let t = src.shape.dim(0)?;
    let hidden = src.shape.dim(1)?;
    let num_out = indices.numel();
    if out.shape.as_slice() != [num_out, hidden] || out.dtype != src.dtype {
        return Err(RinferError::ShapeMismatch(
            "select_rows shape/dtype mismatch".into(),
        ));
    }
    let idx_dt = indices.dtype;
    let idx_b = cpu_bytes(indices)?;
    let src_b = cpu_bytes(src)?;
    let es = src.dtype.size_bytes();
    let row_b = hidden * es;
    let ob = cpu_bytes_mut(out)?;
    for oi in 0..num_out {
        let row_idx = read_id(idx_b, oi, idx_dt)?;
        if row_idx >= t {
            return Err(RinferError::ShapeMismatch(format!(
                "select_rows index {row_idx} >= {t}"
            )));
        }
        ob[oi * row_b..(oi + 1) * row_b]
            .copy_from_slice(&src_b[row_idx * row_b..(row_idx + 1) * row_b]);
    }
    Ok(())
}

pub fn argmax_rows(logits: &Tensor, out_ids: &mut Tensor) -> Result<()> {
    let rows = logits.shape.dim(0)?;
    let cols = logits.shape.dim(1)?;
    if out_ids.numel() != rows || out_ids.dtype != DType::U32 {
        return Err(RinferError::ShapeMismatch(
            "argmax_rows shape/dtype mismatch".into(),
        ));
    }
    let dt = logits.dtype;
    let lb = cpu_bytes(logits)?;
    let ob = cpu_bytes_mut(out_ids)?;
    let out_u32: &mut [u32] = bytemuck::cast_slice_mut(ob);
    out_u32.par_iter_mut().enumerate().for_each(|(r, slot)| {
        let base = r * cols;
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for c in 0..cols {
            let v = read_f32_elem(lb, base + c, dt);
            if v > best_val {
                best_val = v;
                best_idx = c;
            }
        }
        *slot = best_idx as u32;
    });
    Ok(())
}

/// `a [T, H, D_in]`, `w [H, D_out, D_in]` -> `out [T, H, D_out]`
pub fn batched_head_matmul(a: &Tensor, w: &Tensor, out: &mut Tensor) -> Result<()> {
    let t = a.shape.dim(0)?;
    let h = a.shape.dim(1)?;
    let d_in = a.shape.dim(2)?;
    let d_out = w.shape.dim(1)?;
    if w.shape.as_slice() != [h, d_out, d_in] || out.shape.as_slice() != [t, h, d_out] {
        return Err(RinferError::ShapeMismatch(
            "batched_head_matmul shape mismatch".into(),
        ));
    }
    if t == 0 {
        return Ok(());
    }
    let ab = cpu_bytes(a)?;
    let wb = cpu_bytes(w)?;
    let adt = a.dtype;
    let wdt = w.dtype;
    let odt = out.dtype;
    let ob = cpu_bytes_mut(out)?;
    let row_b = d_out * odt.size_bytes();

    ob.par_chunks_mut(row_b).enumerate().for_each(|(th, dst)| {
        let ti = th / h;
        let hi = th % h;
        let a_base = (ti * h + hi) * d_in;
        let w_head = hi * d_out * d_in;
        for o in 0..d_out {
            let w_base = w_head + o * d_in;
            let mut acc = 0.0f32;
            for i in 0..d_in {
                acc += read_f32_elem(ab, a_base + i, adt) * read_f32_elem(wb, w_base + i, wdt);
            }
            write_f32_elem(dst, o, odt, acc);
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn moe_topk_route(
    logits: &Tensor,
    correction_bias: Option<&Tensor>,
    top_k: usize,
    is_sigmoid: bool,
    norm_topk_prob: bool,
    scaling_factor: f32,
    out_expert_ids: &mut Tensor,
    out_weights: &mut Tensor,
) -> Result<()> {
    let t = logits.shape.dim(0)?;
    let ne = logits.shape.dim(1)?;
    let lb = cpu_bytes(logits)?;
    let ldt = logits.dtype;
    let cb = match correction_bias {
        Some(c) => Some((cpu_bytes(c)?, c.dtype)),
        None => None,
    };
    let mut ids = vec![0u32; t * top_k];
    let mut wts = vec![0.0f32; t * top_k];
    for ti in 0..t {
        let mut scores = Vec::with_capacity(ne);
        if is_sigmoid {
            for e in 0..ne {
                let v = read_f32_elem(lb, ti * ne + e, ldt);
                scores.push(1.0 / (1.0 + (-v).exp()));
            }
        } else {
            let mut max_v = f32::NEG_INFINITY;
            for e in 0..ne {
                let v = read_f32_elem(lb, ti * ne + e, ldt);
                if v > max_v {
                    max_v = v;
                }
                scores.push(v);
            }
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_v).exp();
                sum_e += *s;
            }
            let inv = 1.0 / sum_e.max(1e-12);
            for s in &mut scores {
                *s *= inv;
            }
        }
        let mut ranked: Vec<(usize, f32, f32)> = (0..ne)
            .map(|e| {
                let corr = cb.map_or(0.0, |(b, dt)| read_f32_elem(b, e, dt));
                (e, scores[e] + corr, scores[e])
            })
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(top_k);
        let w_sum: f32 = ranked.iter().map(|r| r.2).sum::<f32>().max(1e-12);
        for (ki, (e, _, rw)) in ranked.into_iter().enumerate() {
            ids[ti * top_k + ki] = e as u32;
            wts[ti * top_k + ki] = (if norm_topk_prob { rw / w_sum } else { rw }) * scaling_factor;
        }
    }
    cpu_bytes_mut(out_expert_ids)?.copy_from_slice(bytemuck::cast_slice(&ids));
    cpu_bytes_mut(out_weights)?.copy_from_slice(bytemuck::cast_slice(&wts));
    Ok(())
}

pub fn moe_grouped_gemm(
    x: &Tensor,
    w_experts: &Tensor,
    expert_ids: &Tensor,
    ep_start: usize,
    is_first_stage: bool,
    out: &mut Tensor,
) -> Result<()> {
    let t = expert_ids.shape.dim(0)?;
    let top_k = expert_ids.shape.dim(1)?;
    let e_local = w_experts.shape.dim(0)?;
    let n = w_experts.shape.dim(1)?;
    let k = w_experts.shape.dim(2)?;
    let xb = cpu_bytes(x)?;
    let wb = cpu_bytes(w_experts)?;
    let eb = cpu_bytes(expert_ids)?;
    let e_u32: &[u32] = bytemuck::cast_slice(eb);
    let xdt = x.dtype;
    let wdt = w_experts.dtype;
    let odt = out.dtype;
    let ob = cpu_bytes_mut(out)?;
    let row_b = n * odt.size_bytes();

    ob.par_chunks_mut(row_b).enumerate().for_each(|(slot, dst)| {
        let eid = e_u32[slot] as usize;
        if eid < ep_start || eid >= ep_start + e_local {
            for ni in 0..n {
                write_f32_elem(dst, ni, odt, 0.0);
            }
            return;
        }
        let local_e = eid - ep_start;
        let x_row = if is_first_stage { slot / top_k } else { slot };
        let x_base = x_row * k;
        let w_ebase = local_e * n * k;
        for ni in 0..n {
            let w_base = w_ebase + ni * k;
            let mut acc = 0.0f32;
            for ki in 0..k {
                acc += read_f32_elem(xb, x_base + ki, xdt) * read_f32_elem(wb, w_base + ki, wdt);
            }
            write_f32_elem(dst, ni, odt, acc);
        }
    });
    let _ = t;
    Ok(())
}

pub fn silu_mul_clamped(gate_up: &Tensor, limit: f32, out: &mut Tensor) -> Result<()> {
    let rows = gate_up.shape.dim(0)?;
    let inter = out.shape.dim(1)?;
    let gb = cpu_bytes(gate_up)?;
    let dt = gate_up.dtype;
    let odt = out.dtype;
    let ob = cpu_bytes_mut(out)?;
    let row_b = inter * odt.size_bytes();
    ob.par_chunks_mut(row_b).enumerate().for_each(|(r, dst)| {
        let base = r * 2 * inter;
        for i in 0..inter {
            let gv = read_f32_elem(gb, base + i, dt).min(limit);
            let uv = read_f32_elem(gb, base + inter + i, dt).clamp(-limit, limit);
            let sg = gv / (1.0 + (-gv).exp());
            write_f32_elem(dst, i, odt, sg * (uv + 1.0));
        }
    });
    let _ = rows;
    Ok(())
}

pub fn moe_weighted_reduce(
    expert_outs: &Tensor,
    weights: &Tensor,
    expert_ids: &Tensor,
    ep_start: usize,
    ep_end: usize,
    out: &mut Tensor,
) -> Result<()> {
    let t = weights.shape.dim(0)?;
    let top_k = weights.shape.dim(1)?;
    let h = out.shape.dim(1)?;
    let sb = cpu_bytes(expert_outs)?;
    let wb = cpu_bytes(weights)?;
    let eb = cpu_bytes(expert_ids)?;
    let w_f32: &[f32] = bytemuck::cast_slice(wb);
    let e_u32: &[u32] = bytemuck::cast_slice(eb);
    let sdt = expert_outs.dtype;
    let odt = out.dtype;
    let ob = cpu_bytes_mut(out)?;
    let row_b = h * odt.size_bytes();
    ob.par_chunks_mut(row_b).enumerate().for_each(|(ti, dst)| {
        for hi in 0..h {
            let mut acc = 0.0f32;
            for ki in 0..top_k {
                let slot = ti * top_k + ki;
                let eid = e_u32[slot] as usize;
                if eid >= ep_start && eid < ep_end {
                    acc += w_f32[slot] * read_f32_elem(sb, slot * h + hi, sdt);
                }
            }
            write_f32_elem(dst, hi, odt, acc);
        }
    });
    let _ = t;
    Ok(())
}

pub fn sigmoid_gate_add(src: &Tensor, gate_logits: &Tensor, dst: &mut Tensor) -> Result<()> {
    let t = src.shape.dim(0)?;
    let h = src.shape.dim(1)?;
    let sb = cpu_bytes(src)?;
    let gb = cpu_bytes(gate_logits)?;
    let sdt = src.dtype;
    let gdt = gate_logits.dtype;
    let ddt = dst.dtype;
    let db = cpu_bytes_mut(dst)?;
    let row_b = h * ddt.size_bytes();
    db.par_chunks_mut(row_b).enumerate().for_each(|(ti, row)| {
        let gv = read_f32_elem(gb, ti, gdt);
        let gw = 1.0f32 / (1.0 + (-gv).exp());
        let base = ti * h;
        for hi in 0..h {
            let cur = read_f32_elem(row, hi, ddt);
            let sv = read_f32_elem(sb, base + hi, sdt);
            write_f32_elem(row, hi, ddt, cur + gw * sv);
        }
    });
    let _ = t;
    Ok(())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn mamba2_ssd_step(
    proj: &Tensor,
    conv_w: &Tensor,
    a_log: &Tensor,
    d_skip: &Tensor,
    dt_bias: &Tensor,
    norm_w: &Tensor,
    conv_state: &mut Tensor,
    ssm_state: &mut Tensor,
    num_heads: usize,
    head_dim: usize,
    d_state: usize,
    d_conv: usize,
    n_groups: usize,
    out: &mut Tensor,
) -> Result<()> {
    let s = proj.shape.dim(0)?;
    let in_dim = proj.shape.dim(1)?;
    let d_inner = num_heads * head_dim;
    let d_bc = n_groups * d_state;
    let conv_dim = d_inner + 2 * d_bc;
    let hist = d_conv.saturating_sub(1);
    let pdt = proj.dtype;
    let odt = out.dtype;

    let pb = cpu_bytes(proj)?;
    let cw: Vec<f32> = {
        let b = cpu_bytes(conv_w)?;
        (0..conv_w.numel()).map(|i| read_f32_elem(b, i, conv_w.dtype)).collect()
    };
    let al: Vec<f32> = {
        let b = cpu_bytes(a_log)?;
        (0..a_log.numel()).map(|i| read_f32_elem(b, i, a_log.dtype)).collect()
    };
    let ds: Vec<f32> = {
        let b = cpu_bytes(d_skip)?;
        (0..d_skip.numel()).map(|i| read_f32_elem(b, i, d_skip.dtype)).collect()
    };
    let dtb: Vec<f32> = {
        let b = cpu_bytes(dt_bias)?;
        (0..dt_bias.numel()).map(|i| read_f32_elem(b, i, dt_bias.dtype)).collect()
    };
    let nw: Vec<f32> = {
        let b = cpu_bytes(norm_w)?;
        (0..norm_w.numel()).map(|i| read_f32_elem(b, i, norm_w.dtype)).collect()
    };

    let cs_f32: &mut [f32] = bytemuck::cast_slice_mut(cpu_bytes_mut(conv_state)?);
    let sm_f32: &mut [f32] = bytemuck::cast_slice_mut(cpu_bytes_mut(ssm_state)?);
    let ob = cpu_bytes_mut(out)?;

    let mut conv_out = vec![0.0f32; conv_dim];
    let mut y_buf = vec![0.0f32; d_inner];

    for ti in 0..s {
        let base = ti * in_dim;
        for c in 0..conv_dim {
            let xc = read_f32_elem(pb, base + d_inner + c, pdt);
            let w_row = &cw[c * d_conv..(c + 1) * d_conv];
            let s_row = &mut cs_f32[c * hist.max(1)..c * hist.max(1) + hist];
            let mut acc = 0.0f32;
            for k in 0..hist {
                acc += s_row[k] * w_row[k];
            }
            acc += xc * w_row[hist];
            conv_out[c] = acc / (1.0 + (-acc).exp());
            if hist > 0 {
                s_row.copy_within(1..hist, 0);
                s_row[hist - 1] = xc;
            }
        }
        let x_sl = &conv_out[0..d_inner];
        let b_sl = &conv_out[d_inner..d_inner + d_bc];
        let c_sl = &conv_out[d_inner + d_bc..];

        y_buf.fill(0.0);
        for h in 0..num_heads {
            let grp = h * n_groups / num_heads.max(1);
            let dt_raw = read_f32_elem(pb, base + d_inner + conv_dim + h, pdt);
            let dt_val = softplus_f32(dt_raw + dtb[h]);
            let da = (-al[h].exp() * dt_val).exp();
            let b_vec = &b_sl[grp * d_state..(grp + 1) * d_state];
            let c_vec = &c_sl[grp * d_state..(grp + 1) * d_state];
            let st_mat = &mut sm_f32[h * head_dim * d_state..(h + 1) * head_dim * d_state];
            for p in 0..head_dim {
                let xp = x_sl[h * head_dim + p];
                let row = &mut st_mat[p * d_state..(p + 1) * d_state];
                let mut y_acc = ds[h] * xp;
                for si in 0..d_state {
                    let ns = da * row[si] + dt_val * b_vec[si] * xp;
                    row[si] = ns;
                    y_acc += ns * c_vec[si];
                }
                let zv = read_f32_elem(pb, base + h * head_dim + p, pdt);
                let z_silu = zv / (1.0 + (-zv).exp());
                y_buf[h * head_dim + p] = y_acc * z_silu;
            }
        }
        let ss: f32 = y_buf.iter().map(|&v| v * v).sum();
        let inv = 1.0f32 / (ss / (d_inner as f32) + 1e-6).sqrt();
        for i in 0..d_inner {
            write_f32_elem(ob, ti * d_inner + i, odt, y_buf[i] * inv * nw[i]);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn gated_deltanet_step(
    qkv: &Tensor,
    z: &Tensor,
    a: &Tensor,
    b_in: &Tensor,
    conv_w: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    norm_w: &Tensor,
    conv_state: &mut Tensor,
    s_state: &mut Tensor,
    num_k_heads: usize,
    num_v_heads: usize,
    k_head_dim: usize,
    v_head_dim: usize,
    conv_kernel_size: usize,
    out: &mut Tensor,
) -> Result<()> {
    let s = qkv.shape.dim(0)?;
    let key_dim = num_k_heads * k_head_dim;
    let val_dim = num_v_heads * v_head_dim;
    let conv_dim = 2 * key_dim + val_dim;
    let hist = conv_kernel_size.saturating_sub(1);

    let qkv_b = cpu_bytes(qkv)?;
    let z_b = cpu_bytes(z)?;
    let a_b = cpu_bytes(a)?;
    let bb = cpu_bytes(b_in)?;
    let qdt = qkv.dtype;
    let zdt = z.dtype;
    let adt = a.dtype;
    let bdt = b_in.dtype;
    let odt = out.dtype;

    let cw: Vec<f32> = {
        let b = cpu_bytes(conv_w)?;
        (0..conv_w.numel()).map(|i| read_f32_elem(b, i, conv_w.dtype)).collect()
    };
    let al: Vec<f32> = {
        let b = cpu_bytes(a_log)?;
        (0..a_log.numel()).map(|i| read_f32_elem(b, i, a_log.dtype)).collect()
    };
    let dtb: Vec<f32> = {
        let b = cpu_bytes(dt_bias)?;
        (0..dt_bias.numel()).map(|i| read_f32_elem(b, i, dt_bias.dtype)).collect()
    };
    let nw: Vec<f32> = {
        let b = cpu_bytes(norm_w)?;
        (0..norm_w.numel()).map(|i| read_f32_elem(b, i, norm_w.dtype)).collect()
    };

    let cs_f32: &mut [f32] = bytemuck::cast_slice_mut(cpu_bytes_mut(conv_state)?);
    let st_f32: &mut [f32] = bytemuck::cast_slice_mut(cpu_bytes_mut(s_state)?);
    let ob = cpu_bytes_mut(out)?;

    let mut conv_out = vec![0.0f32; conv_dim];
    let mut q_h = vec![0.0f32; k_head_dim];
    let mut k_h = vec![0.0f32; k_head_dim];
    let mut o_h = vec![0.0f32; v_head_dim];
    let mut pred = vec![0.0f32; v_head_dim];
    let scale = 1.0f32 / (k_head_dim as f32).sqrt();

    for ti in 0..s {
        for c in 0..conv_dim {
            let xc = read_f32_elem(qkv_b, ti * conv_dim + c, qdt);
            let w_row = &cw[c * conv_kernel_size..(c + 1) * conv_kernel_size];
            let s_row = &mut cs_f32[c * hist.max(1)..c * hist.max(1) + hist];
            let mut acc = 0.0f32;
            for k in 0..hist {
                acc += s_row[k] * w_row[k];
            }
            acc += xc * w_row[hist];
            conv_out[c] = acc / (1.0 + (-acc).exp());
            if hist > 0 {
                s_row.copy_within(1..hist, 0);
                s_row[hist - 1] = xc;
            }
        }
        let q_slice = &conv_out[0..key_dim];
        let k_slice = &conv_out[key_dim..2 * key_dim];
        let v_slice = &conv_out[2 * key_dim..];

        for vh in 0..num_v_heads {
            let kh = vh * num_k_heads / num_v_heads.max(1);
            let mut q_ss = 1e-12f32;
            let mut k_ss = 1e-12f32;
            for d in 0..k_head_dim {
                let qv = q_slice[kh * k_head_dim + d];
                let kv = k_slice[kh * k_head_dim + d];
                q_ss += qv * qv;
                k_ss += kv * kv;
                q_h[d] = qv;
                k_h[d] = kv;
            }
            let q_inv = scale / q_ss.sqrt();
            let k_inv = 1.0f32 / k_ss.sqrt();
            for d in 0..k_head_dim {
                q_h[d] *= q_inv;
                k_h[d] *= k_inv;
            }
            let av = read_f32_elem(a_b, ti * num_v_heads + vh, adt);
            let bv = read_f32_elem(bb, ti * num_v_heads + vh, bdt);
            let g = (-al[vh].exp() * softplus_f32(av + dtb[vh])).exp();
            let beta = 1.0 / (1.0 + (-bv).exp());

            let s_mat = &mut st_f32[vh * k_head_dim * v_head_dim..(vh + 1) * k_head_dim * v_head_dim];
            let v_head = &v_slice[vh * v_head_dim..(vh + 1) * v_head_dim];
            for sv in s_mat.iter_mut() {
                *sv *= g;
            }
            pred.fill(0.0);
            for kd in 0..k_head_dim {
                let kv = k_h[kd];
                let row = &s_mat[kd * v_head_dim..(kd + 1) * v_head_dim];
                for vd in 0..v_head_dim {
                    pred[vd] += row[vd] * kv;
                }
            }
            for kd in 0..k_head_dim {
                let kv = k_h[kd] * beta;
                let row = &mut s_mat[kd * v_head_dim..(kd + 1) * v_head_dim];
                for vd in 0..v_head_dim {
                    row[vd] += kv * (v_head[vd] - pred[vd]);
                }
            }
            o_h.fill(0.0);
            for kd in 0..k_head_dim {
                let qv = q_h[kd];
                let row = &s_mat[kd * v_head_dim..(kd + 1) * v_head_dim];
                for vd in 0..v_head_dim {
                    o_h[vd] += row[vd] * qv;
                }
            }
            let o_ss: f32 = o_h.iter().map(|&v| v * v).sum();
            let rms_inv = 1.0f32 / (o_ss / (v_head_dim as f32) + 1e-6).sqrt();
            let dst_base = ti * val_dim + vh * v_head_dim;
            for vd in 0..v_head_dim {
                let zv = read_f32_elem(z_b, dst_base + vd, zdt);
                let z_silu = zv / (1.0 + (-zv).exp());
                let gated = (o_h[vd] * rms_inv * nw[vd]) * z_silu;
                write_f32_elem(ob, dst_base + vd, odt, gated);
            }
        }
    }
    Ok(())
}

pub fn lightning_linear_attn_step(
    qkvg: &Tensor,
    slopes: &Tensor,
    norm_w: &Tensor,
    s_state: &mut Tensor,
    num_heads: usize,
    head_dim: usize,
    out: &mut Tensor,
) -> Result<()> {
    let s = qkvg.shape.dim(0)?;
    let dim = num_heads * head_dim;
    let qb = cpu_bytes(qkvg)?;
    let qdt = qkvg.dtype;
    let odt = out.dtype;
    let sl: Vec<f32> = {
        let b = cpu_bytes(slopes)?;
        (0..slopes.numel()).map(|i| read_f32_elem(b, i, slopes.dtype)).collect()
    };
    let nw: Vec<f32> = {
        let b = cpu_bytes(norm_w)?;
        (0..norm_w.numel()).map(|i| read_f32_elem(b, i, norm_w.dtype)).collect()
    };
    let st_f32: &mut [f32] = bytemuck::cast_slice_mut(cpu_bytes_mut(s_state)?);
    let ob = cpu_bytes_mut(out)?;
    let mut o_h = vec![0.0f32; head_dim];
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    for ti in 0..s {
        let base = ti * 4 * dim;
        for h in 0..num_heads {
            let ho = h * head_dim;
            let decay = (-sl[h]).exp();
            let s_mat = &mut st_f32[h * head_dim * head_dim..(h + 1) * head_dim * head_dim];
            for kd in 0..head_dim {
                let kv = read_f32_elem(qb, base + dim + ho + kd, qdt);
                let k_act = kv / (1.0 + (-kv).exp());
                let row = &mut s_mat[kd * head_dim..(kd + 1) * head_dim];
                for vd in 0..head_dim {
                    let vv = read_f32_elem(qb, base + 2 * dim + ho + vd, qdt);
                    row[vd] = decay * row[vd] + k_act * vv;
                }
            }
            o_h.fill(0.0);
            for kd in 0..head_dim {
                let qv = read_f32_elem(qb, base + ho + kd, qdt);
                let q_act = (qv / (1.0 + (-qv).exp())) * scale;
                let row = &s_mat[kd * head_dim..(kd + 1) * head_dim];
                for vd in 0..head_dim {
                    o_h[vd] += row[vd] * q_act;
                }
            }
            let ss: f32 = o_h.iter().map(|&v| v * v).sum();
            let inv = 1.0f32 / (ss / (head_dim as f32) + 1e-6).sqrt();
            for vd in 0..head_dim {
                let gv = read_f32_elem(qb, base + 3 * dim + ho + vd, qdt);
                let g_sig = 1.0 / (1.0 + (-gv).exp());
                write_f32_elem(ob, ti * dim + ho + vd, odt, o_h[vd] * inv * nw[vd] * g_sig);
            }
        }
    }
    Ok(())
}

fn splitmix64_f32(mut x: u64) -> f32 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x >> 40) as u32 as f32) * (1.0f32 / 16_777_216.0f32)
}

pub fn apply_sampling_penalties(
    logits: &mut Tensor,
    history_tokens: &Tensor,
    history_counts: &Tensor,
    rep_penalties: &Tensor,
    freq_penalties: &Tensor,
    pres_penalties: &Tensor,
) -> Result<()> {
    let b = logits.shape.dim(0)?;
    let v = logits.shape.dim(1)?;
    let h = history_tokens.shape.dim(1)?;
    let ldt = logits.dtype;
    let ht_u32: &[u32] = bytemuck::cast_slice(cpu_bytes(history_tokens)?);
    let hc_u32: &[u32] = bytemuck::cast_slice(cpu_bytes(history_counts)?);
    let reps: &[f32] = bytemuck::cast_slice(cpu_bytes(rep_penalties)?);
    let freqs: &[f32] = bytemuck::cast_slice(cpu_bytes(freq_penalties)?);
    let press: &[f32] = bytemuck::cast_slice(cpu_bytes(pres_penalties)?);
    let lb = cpu_bytes_mut(logits)?;
    let row_bytes = v * ldt.size_bytes();

    lb.par_chunks_mut(row_bytes).enumerate().for_each(|(bi, row)| {
        if bi >= b {
            return;
        }
        let rep = reps[bi];
        let freq = freqs[bi];
        let pres = press[bi];
        let apply_rep = (rep - 1.0).abs() >= 1e-6;
        if !apply_rep && freq == 0.0 && pres == 0.0 {
            return;
        }
        let base = bi * h;
        for hi in 0..h {
            let cnt = hc_u32[base + hi];
            if cnt == 0 {
                continue;
            }
            let tid = ht_u32[base + hi] as usize;
            if tid >= v {
                continue;
            }
            let mut val = read_f32_elem(row, tid, ldt);
            if apply_rep {
                if val > 0.0 {
                    val /= rep;
                } else {
                    val *= rep;
                }
            }
            val -= freq * (cnt as f32) + pres;
            write_f32_elem(row, tid, ldt, val);
        }
    });
    Ok(())
}

pub fn apply_token_bitmask(logits: &mut Tensor, bitmask: &Tensor) -> Result<()> {
    let b = logits.shape.dim(0)?;
    let v = logits.shape.dim(1)?;
    let mask_words = bitmask.shape.dim(1)?;
    let ldt = logits.dtype;
    let mask_u32: &[u32] = bytemuck::cast_slice(cpu_bytes(bitmask)?);
    let lb = cpu_bytes_mut(logits)?;
    let row_bytes = v * ldt.size_bytes();

    lb.par_chunks_mut(row_bytes).enumerate().for_each(|(bi, row)| {
        if bi >= b {
            return;
        }
        let mrow = &mask_u32[bi * mask_words..(bi + 1) * mask_words];
        for vi in 0..v {
            let word = mrow[vi >> 5];
            if ((word >> (vi & 31)) & 1) == 0 {
                write_f32_elem(row, vi, ldt, f32::NEG_INFINITY);
            }
        }
    });
    Ok(())
}

pub fn sample_logits(
    logits: &Tensor,
    temperatures: &Tensor,
    top_ks: &Tensor,
    top_ps: &Tensor,
    min_ps: &Tensor,
    seeds: &Tensor,
    out_tokens: &mut Tensor,
) -> Result<()> {
    let b = logits.shape.dim(0)?;
    let v = logits.shape.dim(1)?;
    let ldt = logits.dtype;
    let lb = cpu_bytes(logits)?;
    let temps: &[f32] = bytemuck::cast_slice(cpu_bytes(temperatures)?);
    let top_k_slice: &[u32] = bytemuck::cast_slice(cpu_bytes(top_ks)?);
    let top_p_slice: &[f32] = bytemuck::cast_slice(cpu_bytes(top_ps)?);
    let min_p_slice: &[f32] = bytemuck::cast_slice(cpu_bytes(min_ps)?);
    let seed_slice: &[u64] = bytemuck::cast_slice(cpu_bytes(seeds)?);
    let out_u32: &mut [u32] = bytemuck::cast_slice_mut(cpu_bytes_mut(out_tokens)?);
    let row_bytes = v * ldt.size_bytes();

    out_u32[..b].par_iter_mut().enumerate().for_each(|(bi, dst)| {
        let row = &lb[bi * row_bytes..(bi + 1) * row_bytes];
        let temp = temps[bi];
        if temp <= 0.0 {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for vi in 0..v {
                let val = read_f32_elem(row, vi, ldt);
                if val > best_val {
                    best_val = val;
                    best_id = vi as u32;
                }
            }
            *dst = best_id;
            return;
        }
        let inv_temp = 1.0f32 / temp.max(1e-5);
        let mut work: Vec<(u32, f32)> = (0..v)
            .map(|vi| (vi as u32, read_f32_elem(row, vi, ldt) * inv_temp))
            .collect();
        let top_k = top_k_slice[bi] as usize;
        if top_k > 0 && top_k < work.len() {
            work.select_nth_unstable_by(top_k, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            work.truncate(top_k);
        }
        work.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        let max_logit = work[0].1;
        if !max_logit.is_finite() {
            *dst = work[0].0;
            return;
        }
        let mut probs: Vec<(u32, f32)> = work
            .into_iter()
            .map(|(id, l)| (id, (l - max_logit).exp()))
            .collect();
        let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
        if sum <= 0.0 || !sum.is_finite() {
            *dst = probs[0].0;
            return;
        }
        for (_, p) in &mut probs {
            *p /= sum;
        }
        let min_p = min_p_slice[bi];
        if min_p > 0.0 {
            let thresh = probs[0].1 * min_p;
            let keep = probs.iter().take_while(|(_, p)| *p >= thresh).count().max(1);
            probs.truncate(keep);
        }
        let top_p = top_p_slice[bi];
        if top_p > 0.0 && top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for (_, p) in &probs {
                cum += *p;
                keep += 1;
                if cum >= top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
        }
        let kept_sum: f32 = probs.iter().map(|(_, p)| *p).sum();
        let mut r = splitmix64_f32(seed_slice[bi]) * kept_sum;
        let mut picked = probs[0].0;
        for &(id, p) in &probs {
            if r <= p {
                picked = id;
                break;
            }
            r -= p;
        }
        *dst = picked;
    });
    Ok(())
}
