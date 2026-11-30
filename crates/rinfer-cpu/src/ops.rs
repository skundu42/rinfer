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
