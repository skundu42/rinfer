use crate::allocator::{cpu_bytes, cpu_bytes_mut};
use rayon::prelude::*;
use rinfer_core::dtype::{e4m3_to_f32, e8m0_to_f32, read_f32_elem, write_f32_elem, FP4_E2M1_LUT};
use rinfer_core::{DType, Result, RinferError, Tensor};

#[inline]
fn read_i32(bytes: &[u8], idx: usize) -> i32 {
    let o = idx * 4;
    i32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
}

#[inline]
fn read_u32(bytes: &[u8], idx: usize) -> u32 {
    let o = idx * 4;
    u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
}

#[inline]
fn read_f32_raw(bytes: &[u8], idx: usize) -> f32 {
    let o = idx * 4;
    f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
}

#[inline]
fn write_f32_raw(bytes: &mut [u8], idx: usize, v: f32) {
    let o = idx * 4;
    bytes[o..o + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn softcap_f32(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

pub fn l2_clip_scale(
    x: &mut Tensor,
    scale: Option<&Tensor>,
    positions: Option<&Tensor>,
    threshold: f32,
    log_alpha: f32,
    log_n_floor: f32,
) -> Result<()> {
    let t = x.shape.dim(0)?;
    let h = x.shape.dim(1)?;
    let d = x.shape.dim(2)?;
    let x_dt = x.dtype;
    let sc_vec: Option<(Vec<u8>, DType)> = match scale {
        Some(s) => Some((cpu_bytes(s)?.to_vec(), s.dtype)),
        None => None,
    };
    let pos_vec: Option<(Vec<u8>, DType)> = match positions {
        Some(p) => Some((cpu_bytes(p)?.to_vec(), p.dtype)),
        None => None,
    };
    let xb = cpu_bytes_mut(x)?;
    for ti in 0..t {
        let log_tau = match &pos_vec {
            Some((pb, pdt)) => {
                let p = match pdt {
                    DType::I32 => read_i32(pb, ti) as f32,
                    DType::U32 => read_u32(pb, ti) as f32,
                    _ => read_f32_elem(pb, ti, *pdt),
                };
                1.0 + log_alpha * (((p + 1.0) / log_n_floor).max(1.0)).ln()
            }
            None => 1.0,
        };
        for hi in 0..h {
            let base = (ti * h + hi) * d;
            let mut vals = vec![0.0f32; d];
            let mut norm_sq = 0.0f32;
            for di in 0..d {
                let mut v = read_f32_elem(xb, base + di, x_dt);
                if let Some((ref sb, sdt)) = sc_vec {
                    v *= read_f32_elem(sb, hi * d + di, sdt);
                }
                vals[di] = v;
                norm_sq += v * v;
            }
            let clip_factor = (threshold / (norm_sq.sqrt() + 1e-6)).min(1.0);
            for (di, &v) in vals.iter().enumerate() {
                let clipped = v * clip_factor;
                let final_v = clipped * log_tau;
                write_f32_elem(xb, base + di, x_dt, final_v);
            }
        }
    }
    Ok(())
}

pub fn unweighted_rmsnorm(x: &Tensor, eps: f32, out: &mut Tensor) -> Result<()> {
    let rank = x.shape.rank();
    if rank == 0 {
        return Err(RinferError::ShapeMismatch("empty rank for unweighted_rmsnorm".into()));
    }
    let cols = x.shape.dim(rank - 1)?;
    let rows = x.numel() / cols.max(1);
    let xb = cpu_bytes(x)?;
    let x_dt = x.dtype;
    let out_dt = out.dtype;
    let ob = cpu_bytes_mut(out)?;
    for r in 0..rows {
        let base = r * cols;
        let mut sq = 0.0f32;
        for c in 0..cols {
            let v = read_f32_elem(xb, base + c, x_dt);
            sq += v * v;
        }
        let inv = 1.0 / (sq / cols as f32 + eps).sqrt();
        for c in 0..cols {
            let v = read_f32_elem(xb, base + c, x_dt) * inv;
            write_f32_elem(ob, base + c, out_dt, v);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn sconv_static(
    x: &Tensor,
    weight: &Tensor,
    conv_pool: &mut Tensor,
    seq_slots: &Tensor,
    query_start_loc: Option<&Tensor>,
    num_seqs: usize,
    kernel_size: usize,
    out: &mut Tensor,
) -> Result<()> {
    let total_t = x.shape.dim(0)?;
    let channels = x.shape.dim(1)?;
    let hist = kernel_size.saturating_sub(1);
    let x_dt = x.dtype;
    let w_dt = weight.dtype;
    let out_dt = out.dtype;
    let xb = cpu_bytes(x)?;
    let wb = cpu_bytes(weight)?;
    let slots_b = cpu_bytes(seq_slots)?;
    let qsl_b: Option<Vec<u8>> = match query_start_loc {
        Some(q) => Some(cpu_bytes(q)?.to_vec()),
        None => None,
    };
    let pool_b = cpu_bytes_mut(conv_pool)?;
    let ob = cpu_bytes_mut(out)?;
    let res_scale = 1.0 / (kernel_size as f32 + 1.0).sqrt();

    if num_seqs == 0 || total_t == 0 {
        return Ok(());
    }

    for s in 0..num_seqs {
        let slot = read_u32(slots_b, s) as usize;
        let (tok_start, tok_end) = match &qsl_b {
            Some(qb) => (read_i32(qb, s) as usize, read_i32(qb, s + 1) as usize),
            None => (s, s + 1),
        };
        for tok in tok_start..tok_end {
            for c in 0..channels {
                let x_curr = read_f32_elem(xb, tok * channels + c, x_dt);
                let p_base = (slot * channels + c) * hist;
                let w_base = c * kernel_size;
                let mut conv = 0.0f32;
                for i in 0..hist {
                    conv += read_f32_raw(pool_b, p_base + i) * read_f32_elem(wb, w_base + i, w_dt);
                }
                conv += x_curr * read_f32_elem(wb, w_base + hist, w_dt);
                if hist > 0 {
                    for i in 0..hist - 1 {
                        let nxt = read_f32_raw(pool_b, p_base + i + 1);
                        write_f32_raw(pool_b, p_base + i, nxt);
                    }
                    write_f32_raw(pool_b, p_base + hist - 1, x_curr);
                }
                write_f32_elem(ob, tok * channels + c, out_dt, (conv + x_curr) * res_scale);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn sconv_static_add_residual(
    x: &mut Tensor,
    weight: &Tensor,
    conv_pool: &mut Tensor,
    seq_slots: &Tensor,
    query_start_loc: Option<&Tensor>,
    num_seqs: usize,
    kernel_size: usize,
    residual_in: Option<&Tensor>,
    residual_f32: &mut Tensor,
    out_dt: Option<&mut Tensor>,
    clear_x: bool,
) -> Result<()> {
    if residual_f32.dtype != DType::F32 {
        return Err(RinferError::InvalidArgument(
            "inkling2_sconv_static_add_residual requires F32 residual_f32".into(),
        ));
    }
    let total_t = x.shape.dim(0)?;
    let channels = x.shape.dim(1)?;
    if num_seqs == 0 || total_t == 0 {
        return Ok(());
    }
    let hist = kernel_size.saturating_sub(1);
    let x_dt = x.dtype;
    let w_dt = weight.dtype;
    let wb = cpu_bytes(weight)?;
    let slots_b = cpu_bytes(seq_slots)?;
    let qsl_b: Option<Vec<u8>> = match query_start_loc {
        Some(q) => Some(cpu_bytes(q)?.to_vec()),
        None => None,
    };
    let res_in_vec: Option<(Vec<u8>, DType)> = match residual_in {
        Some(r) => Some((cpu_bytes(r)?.to_vec(), r.dtype)),
        None => None,
    };
    let xb = cpu_bytes_mut(x)?;
    let pool_b = cpu_bytes_mut(conv_pool)?;
    let res_f32_b = cpu_bytes_mut(residual_f32)?;
    let out_dt_val = out_dt.as_ref().map(|o| o.dtype);
    let mut out_b = match out_dt {
        Some(o) => Some(cpu_bytes_mut(o)?),
        None => None,
    };
    let res_scale = 1.0 / (kernel_size as f32 + 1.0).sqrt();
    let do_clear = clear_x && x_dt == DType::F32;

    for s in 0..num_seqs {
        let slot = read_u32(slots_b, s) as usize;
        let (tok_start, tok_end) = match &qsl_b {
            Some(qb) => (read_i32(qb, s) as usize, read_i32(qb, s + 1) as usize),
            None => (s, s + 1),
        };
        for tok in tok_start..tok_end {
            for c in 0..channels {
                let idx = tok * channels + c;
                let x_curr = read_f32_elem(xb, idx, x_dt);
                if do_clear {
                    write_f32_raw(xb, idx, 0.0);
                }
                let p_base = (slot * channels + c) * hist;
                let w_base = c * kernel_size;
                let mut conv = 0.0f32;
                for i in 0..hist {
                    conv += read_f32_raw(pool_b, p_base + i) * read_f32_elem(wb, w_base + i, w_dt);
                }
                conv += x_curr * read_f32_elem(wb, w_base + hist, w_dt);
                if hist > 0 {
                    for i in 0..hist - 1 {
                        let nxt = read_f32_raw(pool_b, p_base + i + 1);
                        write_f32_raw(pool_b, p_base + i, nxt);
                    }
                    write_f32_raw(pool_b, p_base + hist - 1, x_curr);
                }
                let conv_out = (conv + x_curr) * res_scale;
                let base_r = match &res_in_vec {
                    Some((rb, rdt)) => read_f32_elem(rb, idx, *rdt),
                    None => read_f32_raw(res_f32_b, idx),
                };
                let new_res = base_r + conv_out;
                write_f32_raw(res_f32_b, idx, new_res);
                if let (Some(ob), Some(odt)) = (out_b.as_deref_mut(), out_dt_val) {
                    write_f32_elem(ob, idx, odt, new_res);
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn kv_norm_and_cache(
    k: &Tensor,
    v: &Tensor,
    k_cache: &mut Tensor,
    v_cache: &mut Tensor,
    slot_mapping: &Tensor,
    qk_thresh: f32,
    eps: f32,
    kv_scale: Option<(f32, f32)>,
) -> Result<()> {
    let num_tokens = k.shape.dim(0)?;
    let num_kv_heads = k.shape.dim(1)?;
    let head_dim = k.shape.dim(2)?;
    if num_tokens == 0 || num_kv_heads == 0 || head_dim == 0 {
        return Ok(());
    }
    let block_size = k_cache.shape.dim(2)?;
    let k_dt = k.dtype;
    let v_dt = v.dtype;
    let kc_dt = k_cache.dtype;
    let vc_dt = v_cache.dtype;
    let (k_inv_scale, v_inv_scale) = match kv_scale {
        Some((ks, vs)) => (1.0 / ks.max(1e-8), 1.0 / vs.max(1e-8)),
        None => (1.0, 1.0),
    };
    let kb = cpu_bytes(k)?;
    let vb = cpu_bytes(v)?;
    let sm_b = cpu_bytes(slot_mapping)?;
    if sm_b.len() / 4 != num_tokens {
        return Err(RinferError::ShapeMismatch(
            "slot_mapping len != num_tokens".into(),
        ));
    }
    let kc_b = cpu_bytes_mut(k_cache)?;
    let vc_b = cpu_bytes_mut(v_cache)?;

    for ti in 0..num_tokens {
        let slot = read_i32(sm_b, ti);
        if slot < 0 {
            continue;
        }
        let slot_u = slot as usize;
        let blk = slot_u / block_size;
        let off = slot_u % block_size;
        for hi in 0..num_kv_heads {
            let src_base = (ti * num_kv_heads + hi) * head_dim;
            let dst_base = ((blk * num_kv_heads + hi) * block_size + off) * head_dim;
            let mut k_sq = 0.0f32;
            let mut v_sq = 0.0f32;
            for d in 0..head_dim {
                let kv = read_f32_elem(kb, src_base + d, k_dt);
                let vv = read_f32_elem(vb, src_base + d, v_dt);
                k_sq += kv * kv;
                v_sq += vv * vv;
            }
            let k_clip = (qk_thresh / (k_sq.sqrt() + 1e-6)).min(1.0) * k_inv_scale;
            let v_inv = (1.0 / (v_sq / head_dim as f32 + eps).sqrt()) * v_inv_scale;
            for d in 0..head_dim {
                let kv = read_f32_elem(kb, src_base + d, k_dt) * k_clip;
                let vv = read_f32_elem(vb, src_base + d, v_dt) * v_inv;
                write_f32_elem(kc_b, dst_base + d, kc_dt, kv);
                write_f32_elem(vc_b, dst_base + d, vc_dt, vv);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn sconv_dynamic(
    x: &Tensor,
    static_w: &Tensor,
    dyn_w: &Tensor,
    conv_pool: &mut Tensor,
    seq_slots: &Tensor,
    query_start_loc: Option<&Tensor>,
    num_seqs: usize,
    num_heads: usize,
    kernel_size: usize,
    out: &mut Tensor,
) -> Result<()> {
    let total_t = x.shape.dim(0)?;
    let channels = x.shape.dim(1)?;
    let head_dim = channels / num_heads.max(1);
    let hist = kernel_size.saturating_sub(1);
    let x_dt = x.dtype;
    let sw_dt = static_w.dtype;
    let dw_dt = dyn_w.dtype;
    let out_dt = out.dtype;
    let xb = cpu_bytes(x)?;
    let swb = cpu_bytes(static_w)?;
    let dwb = cpu_bytes(dyn_w)?;
    let slots_b = cpu_bytes(seq_slots)?;
    let qsl_b: Option<Vec<u8>> = match query_start_loc {
        Some(q) => Some(cpu_bytes(q)?.to_vec()),
        None => None,
    };
    let pool_b = cpu_bytes_mut(conv_pool)?;
    let ob = cpu_bytes_mut(out)?;
    let res_scale = 1.0 / (2.0 * kernel_size as f32 + 1.0).sqrt();

    if num_seqs == 0 || total_t == 0 {
        return Ok(());
    }

    for s in 0..num_seqs {
        let slot = read_u32(slots_b, s) as usize;
        let (tok_start, tok_end) = match &qsl_b {
            Some(qb) => (read_i32(qb, s) as usize, read_i32(qb, s + 1) as usize),
            None => (s, s + 1),
        };
        for tok in tok_start..tok_end {
            for c in 0..channels {
                let h = c / head_dim;
                let x_curr = read_f32_elem(xb, tok * channels + c, x_dt);
                let p_base = (slot * channels + c) * hist;
                let dw_base = (tok * num_heads + h) * kernel_size;
                // lag 0 = current token, lag i = buf[hist - i]
                let w0 = read_f32_elem(swb, c, sw_dt) + read_f32_elem(dwb, dw_base, dw_dt);
                let mut conv = x_curr * w0;
                for lag in 1..kernel_size {
                    let s_val = read_f32_raw(pool_b, p_base + (hist - lag));
                    let w_lag = read_f32_elem(swb, lag * channels + c, sw_dt)
                        + read_f32_elem(dwb, dw_base + lag, dw_dt);
                    conv += s_val * w_lag;
                }
                if hist > 0 {
                    for i in 0..hist - 1 {
                        let nxt = read_f32_raw(pool_b, p_base + i + 1);
                        write_f32_raw(pool_b, p_base + i, nxt);
                    }
                    write_f32_raw(pool_b, p_base + hist - 1, x_curr);
                }
                write_f32_elem(ob, tok * channels + c, out_dt, (conv + x_curr) * res_scale);
            }
        }
    }
    Ok(())
}

pub fn attn_res_mix(
    states: &[&Tensor],
    queries: &Tensor,
    eps: f32,
    out: &mut Tensor,
) -> Result<()> {
    let k = states.len();
    if k == 0 {
        return Err(RinferError::InvalidArgument("attn_res_mix requires >= 1 state".into()));
    }
    let t = states[0].shape.dim(0)?;
    let h = states[0].shape.dim(1)?;
    let q_cnt = queries.shape.dim(0)?;
    if t == 0 || q_cnt == 0 {
        return Ok(());
    }
    let qb = cpu_bytes(queries)?;
    let q_dt = queries.dtype;
    let out_dt = out.dtype;
    let state_bytes: Vec<(&[u8], DType)> = states
        .iter()
        .map(|s| Ok((cpu_bytes(s)?, s.dtype)))
        .collect::<Result<_>>()?;
    let ob = cpu_bytes_mut(out)?;
    let scale = 1.0 / (h as f32).sqrt();

    let mut norm_u = vec![0.0f32; k * h];
    let mut logits = vec![0.0f32; k];
    for ti in 0..t {
        for (si, (sb, sdt)) in state_bytes.iter().enumerate() {
            let base = ti * h;
            let mut sq = 0.0f32;
            for hi in 0..h {
                let v = read_f32_elem(sb, base + hi, *sdt);
                norm_u[si * h + hi] = v;
                sq += v * v;
            }
            let inv = 1.0 / (sq / h as f32 + eps).sqrt();
            for hi in 0..h {
                norm_u[si * h + hi] *= inv;
            }
        }
        for qi in 0..q_cnt {
            let q_base = qi * h;
            let mut max_l = f32::NEG_INFINITY;
            for si in 0..k {
                let mut dot = 0.0f32;
                for hi in 0..h {
                    dot += read_f32_elem(qb, q_base + hi, q_dt) * norm_u[si * h + hi];
                }
                let l = dot * scale;
                logits[si] = l;
                if l > max_l {
                    max_l = l;
                }
            }
            let mut sum_e = 0.0f32;
            for si in 0..k {
                let e = (logits[si] - max_l).exp();
                logits[si] = e;
                sum_e += e;
            }
            let inv_e = 1.0 / sum_e;
            let out_base = (qi * t + ti) * h;
            for hi in 0..h {
                let mut acc = 0.0f32;
                for si in 0..k {
                    acc += (logits[si] * inv_e) * norm_u[si * h + hi];
                }
                write_f32_elem(ob, out_base + hi, out_dt, acc);
            }
        }
    }
    Ok(())
}

pub fn message_gate(
    hidden: &Tensor,
    message: &Tensor,
    forget_pre: &Tensor,
    gain_pre: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let n = hidden.numel();
    let hb = cpu_bytes(hidden)?;
    let mb = cpu_bytes(message)?;
    let fb = cpu_bytes(forget_pre)?;
    let gb = cpu_bytes(gain_pre)?;
    let (h_dt, m_dt, f_dt, g_dt, o_dt) =
        (hidden.dtype, message.dtype, forget_pre.dtype, gain_pre.dtype, out.dtype);
    let ob = cpu_bytes_mut(out)?;
    for i in 0..n {
        let h = read_f32_elem(hb, i, h_dt);
        let m = read_f32_elem(mb, i, m_dt);
        let fg = read_f32_elem(fb, i, f_dt).tanh();
        let mg = read_f32_elem(gb, i, g_dt).tanh();
        write_f32_elem(ob, i, o_dt, (1.0 - fg) * h + mg * m);
    }
    Ok(())
}

pub fn sigmoid_mul(a: &Tensor, gate: &Tensor, out: &mut Tensor) -> Result<()> {
    let n = a.numel();
    let ab = cpu_bytes(a)?;
    let gb = cpu_bytes(gate)?;
    let (a_dt, g_dt, o_dt) = (a.dtype, gate.dtype, out.dtype);
    let ob = cpu_bytes_mut(out)?;
    for i in 0..n {
        let av = read_f32_elem(ab, i, a_dt);
        let gv = read_f32_elem(gb, i, g_dt);
        let sig = 1.0 / (1.0 + (-gv).exp());
        write_f32_elem(ob, i, o_dt, av * sig);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub fn paged_attention_decode(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    block_tables: &Tensor,
    context_lens: &Tensor,
    rel_states: &Tensor,
    rel_proj_t: &Tensor,
    sinks: &Tensor,
    scale: f32,
    sliding_window: Option<usize>,
    kv_scale: Option<(f32, f32)>,
    gate: Option<&Tensor>,
    out: &mut Tensor,
) -> Result<()> {
    let num_seqs = q.shape.dim(0)?;
    let num_q_heads = q.shape.dim(1)?;
    let head_dim = q.shape.dim(2)?;
    let num_kv_heads = k_cache.shape.dim(1)?;
    let block_size = k_cache.shape.dim(2)?;
    let max_num_blocks = block_tables.shape.dim(1)?;
    let d_rel = rel_states.shape.dim(2)?;
    let rel_extent = rel_proj_t.shape.dim(0)?;
    let gqa = num_q_heads / num_kv_heads.max(1);
    let (ks, vs) = kv_scale.unwrap_or((1.0, 1.0));

    let qb = cpu_bytes(q)?;
    let kb = cpu_bytes(k_cache)?;
    let vb = cpu_bytes(v_cache)?;
    let btb = cpu_bytes(block_tables)?;
    let clb = cpu_bytes(context_lens)?;
    let rsb = cpu_bytes(rel_states)?;
    let rpb = cpu_bytes(rel_proj_t)?;
    let skb = cpu_bytes(sinks)?;
    let gate_b = match gate {
        Some(g) => Some((cpu_bytes(g)?, g.dtype)),
        None => None,
    };
    let (q_dt, kv_dt, rs_dt, rp_dt, sk_dt, out_dt) = (
        q.dtype,
        k_cache.dtype,
        rel_states.dtype,
        rel_proj_t.dtype,
        sinks.dtype,
        out.dtype,
    );
    let ob = cpu_bytes_mut(out)?;

    for s in 0..num_seqs {
        let ctx_len = read_i32(clb, s).max(0) as usize;
        let q_pos = ctx_len.saturating_sub(1);
        let kv_start = sliding_window.map(|w| ctx_len.saturating_sub(w)).unwrap_or(0);
        for qh in 0..num_q_heads {
            let kvh = qh / gqa;
            let q_base = (s * num_q_heads + qh) * head_dim;
            let r_base = (s * num_q_heads + qh) * d_rel;
            let sink_logit = read_f32_elem(skb, s * num_q_heads + qh, sk_dt);

            let mut max_logit = sink_logit;
            let mut exp_sum = 1.0f32;
            let mut acc = vec![0.0f32; head_dim];

            for kv_pos in kv_start..ctx_len {
                let blk = read_i32(btb, s * max_num_blocks + kv_pos / block_size) as usize;
                let off = kv_pos % block_size;
                let kv_base = ((blk * num_kv_heads + kvh) * block_size + off) * head_dim;

                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += read_f32_elem(qb, q_base + d, q_dt)
                        * read_f32_elem(kb, kv_base + d, kv_dt);
                }
                let dist = q_pos - kv_pos;
                let mut rel_bias = 0.0f32;
                if dist < rel_extent {
                    let p_base = dist * d_rel;
                    for rk in 0..d_rel {
                        rel_bias += read_f32_elem(rsb, r_base + rk, rs_dt)
                            * read_f32_elem(rpb, p_base + rk, rp_dt);
                    }
                }
                let logit = dot * scale * ks + rel_bias;
                let new_max = max_logit.max(logit);
                let resc = (max_logit - new_max).exp();
                let prob = (logit - new_max).exp();
                exp_sum = exp_sum * resc + prob;
                for (d, a) in acc.iter_mut().enumerate() {
                    *a = *a * resc + prob * (read_f32_elem(vb, kv_base + d, kv_dt) * vs);
                }
                max_logit = new_max;
            }
            let inv = if exp_sum > 0.0 { 1.0 / exp_sum } else { 0.0 };
            for (d, &a) in acc.iter().enumerate() {
                let mut v = a * inv;
                if let Some((gb, gdt)) = gate_b {
                    let gv = read_f32_elem(gb, q_base + d, gdt);
                    v *= 1.0 / (1.0 + (-gv).exp());
                }
                write_f32_elem(ob, q_base + d, out_dt, v);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn paged_attention_prefill(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    block_tables: &Tensor,
    query_start_loc: &Tensor,
    seq_lens: &Tensor,
    rel_states: &Tensor,
    rel_proj_t: &Tensor,
    sinks: &Tensor,
    scale: f32,
    sliding_window: Option<usize>,
    kv_scale: Option<(f32, f32)>,
    gate: Option<&Tensor>,
    out: &mut Tensor,
) -> Result<()> {
    let total_q = q.shape.dim(0)?;
    let num_q_heads = q.shape.dim(1)?;
    let head_dim = q.shape.dim(2)?;
    let num_seqs = seq_lens.shape.dim(0)?;
    let num_kv_heads = k_cache.shape.dim(1)?;
    let block_size = k_cache.shape.dim(2)?;
    let max_num_blocks = block_tables.shape.dim(1)?;
    let d_rel = rel_states.shape.dim(2)?;
    let rel_extent = rel_proj_t.shape.dim(0)?;
    let gqa = num_q_heads / num_kv_heads.max(1);
    let (ks, vs) = kv_scale.unwrap_or((1.0, 1.0));
    if total_q == 0 || num_seqs == 0 {
        return Ok(());
    }

    let qb = cpu_bytes(q)?;
    let kb = cpu_bytes(k_cache)?;
    let vb = cpu_bytes(v_cache)?;
    let btb = cpu_bytes(block_tables)?;
    let qslb = cpu_bytes(query_start_loc)?;
    let slb = cpu_bytes(seq_lens)?;
    let rsb = cpu_bytes(rel_states)?;
    let rpb = cpu_bytes(rel_proj_t)?;
    let skb = cpu_bytes(sinks)?;
    let gate_b = match gate {
        Some(g) => Some((cpu_bytes(g)?, g.dtype)),
        None => None,
    };
    let (q_dt, kv_dt, rs_dt, rp_dt, sk_dt, out_dt) = (
        q.dtype,
        k_cache.dtype,
        rel_states.dtype,
        rel_proj_t.dtype,
        sinks.dtype,
        out.dtype,
    );
    let ob = cpu_bytes_mut(out)?;

    for s in 0..num_seqs {
        let q_start = read_i32(qslb, s) as usize;
        let q_end = read_i32(qslb, s + 1) as usize;
        let seq_q_len = q_end.saturating_sub(q_start);
        let seq_len = read_i32(slb, s).max(0) as usize;
        let ctx_offset = seq_len.saturating_sub(seq_q_len);

        for (local_i, tok) in (q_start..q_end).enumerate() {
            let q_pos = ctx_offset + local_i;
            let kv_end = q_pos + 1;
            let kv_start = sliding_window.map(|w| kv_end.saturating_sub(w)).unwrap_or(0);
            for qh in 0..num_q_heads {
                let kvh = qh / gqa;
                let q_base = (tok * num_q_heads + qh) * head_dim;
                let r_base = (tok * num_q_heads + qh) * d_rel;
                let sink_logit = read_f32_elem(skb, tok * num_q_heads + qh, sk_dt);

                let mut max_logit = sink_logit;
                let mut exp_sum = 1.0f32;
                let mut acc = vec![0.0f32; head_dim];

                for kv_pos in kv_start..kv_end {
                    let blk = read_i32(btb, s * max_num_blocks + kv_pos / block_size) as usize;
                    let off = kv_pos % block_size;
                    let kv_base = ((blk * num_kv_heads + kvh) * block_size + off) * head_dim;

                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += read_f32_elem(qb, q_base + d, q_dt)
                            * read_f32_elem(kb, kv_base + d, kv_dt);
                    }
                    let dist = q_pos - kv_pos;
                    let mut rel_bias = 0.0f32;
                    if dist < rel_extent {
                        let p_base = dist * d_rel;
                        for rk in 0..d_rel {
                            rel_bias += read_f32_elem(rsb, r_base + rk, rs_dt)
                                * read_f32_elem(rpb, p_base + rk, rp_dt);
                        }
                    }
                    let logit = dot * scale * ks + rel_bias;
                    let new_max = max_logit.max(logit);
                    let resc = (max_logit - new_max).exp();
                    let prob = (logit - new_max).exp();
                    exp_sum = exp_sum * resc + prob;
                    for (d, a) in acc.iter_mut().enumerate() {
                        *a = *a * resc + prob * (read_f32_elem(vb, kv_base + d, kv_dt) * vs);
                    }
                    max_logit = new_max;
                }
                let inv = if exp_sum > 0.0 { 1.0 / exp_sum } else { 0.0 };
                for (d, &a) in acc.iter().enumerate() {
                    let mut v = a * inv;
                    if let Some((gb, gdt)) = gate_b {
                        let gv = read_f32_elem(gb, q_base + d, gdt);
                        v *= 1.0 / (1.0 + (-gv).exp());
                    }
                    write_f32_elem(ob, q_base + d, out_dt, v);
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn moe_nvfp4(
    x: &Tensor,
    w13_qdata: &Tensor,
    w13_scales: &Tensor,
    w13_expert_scales: &Tensor,
    w2_qdata: &Tensor,
    w2_scales: &Tensor,
    w2_expert_scales: &Tensor,
    expert_ids: &Tensor,
    weights: &Tensor,
    gate_softcap: f32,
    up_softcap: f32,
    inter_buf: &mut Tensor,
    out: &mut Tensor,
    _out_prezeroed: bool,
) -> Result<()> {
    let t = x.shape.dim(0)?;
    let hidden = x.shape.dim(1)?;
    let top_k = expert_ids.shape.dim(1)?;
    let inter = inter_buf.shape.dim(1)?;
    let total_slots = t * top_k;
    if total_slots == 0 {
        return Ok(());
    }

    let xb = cpu_bytes(x)?;
    let x_dt = x.dtype;
    let w13_qd = cpu_bytes(w13_qdata)?;
    let w13_sc = cpu_bytes(w13_scales)?;
    let w13_es = cpu_bytes(w13_expert_scales)?;
    let w2_qd = cpu_bytes(w2_qdata)?;
    let w2_sc = cpu_bytes(w2_scales)?;
    let w2_es = cpu_bytes(w2_expert_scales)?;
    let eid_b = cpu_bytes(expert_ids)?;
    let wt_b = cpu_bytes(weights)?;
    let (inter_dt, out_dt) = (inter_buf.dtype, out.dtype);
    let ib = cpu_bytes_mut(inter_buf)?;

    let k13_blocks = hidden / 16;
    let k13_bytes = hidden / 2;
    let mut inter_f32 = vec![0.0f32; total_slots * inter];
    inter_f32
        .par_chunks_mut(inter)
        .enumerate()
        .for_each(|(slot, row_out)| {
            let tok = slot / top_k;
            let eid = read_u32(eid_b, slot) as usize;
            let es = read_f32_raw(w13_es, eid);
            let x_base = tok * hidden;
            for (j, dst) in row_out.iter_mut().enumerate() {
                let row_g = eid * (2 * inter) + (2 * j);
                let row_u = row_g + 1;
                let mut acc_g = 0.0f32;
                let mut acc_u = 0.0f32;
                for b in 0..k13_blocks {
                    let g_sc = e4m3_to_f32(w13_sc[row_g * k13_blocks + b]) * es;
                    let u_sc = e4m3_to_f32(w13_sc[row_u * k13_blocks + b]) * es;
                    let g_q = row_g * k13_bytes + b * 8;
                    let u_q = row_u * k13_bytes + b * 8;
                    let mut bg = 0.0f32;
                    let mut bu = 0.0f32;
                    for l in 0..8 {
                        let k0 = b * 16 + l * 2;
                        let a0 = read_f32_elem(xb, x_base + k0, x_dt);
                        let a1 = read_f32_elem(xb, x_base + k0 + 1, x_dt);
                        let bv_g = w13_qd[g_q + l];
                        bg += a0 * FP4_E2M1_LUT[(bv_g & 0x0F) as usize]
                            + a1 * FP4_E2M1_LUT[((bv_g >> 4) & 0x0F) as usize];
                        let bv_u = w13_qd[u_q + l];
                        bu += a0 * FP4_E2M1_LUT[(bv_u & 0x0F) as usize]
                            + a1 * FP4_E2M1_LUT[((bv_u >> 4) & 0x0F) as usize];
                    }
                    acc_g += bg * g_sc;
                    acc_u += bu * u_sc;
                }
                let sig_g = 1.0 / (1.0 + (-acc_g).exp());
                *dst = softcap_f32(acc_g, gate_softcap) * sig_g * softcap_f32(acc_u, up_softcap);
            }
        });
    for (idx, &v) in inter_f32.iter().enumerate() {
        write_f32_elem(ib, idx, inter_dt, v);
    }

    let k2_blocks = inter / 16;
    let k2_bytes = inter / 2;
    let mut out_f32 = vec![0.0f32; t * hidden];
    out_f32
        .par_chunks_mut(hidden)
        .enumerate()
        .for_each(|(tok, row_out)| {
            for (n, dst) in row_out.iter_mut().enumerate() {
                let mut sum_h = 0.0f32;
                for k in 0..top_k {
                    let slot = tok * top_k + k;
                    let eid = read_u32(eid_b, slot) as usize;
                    let wt = read_f32_raw(wt_b, slot);
                    let es = read_f32_raw(w2_es, eid);
                    let row_w = eid * hidden + n;
                    let i_base = slot * inter;
                    let mut dot = 0.0f32;
                    for b in 0..k2_blocks {
                        let sc = e4m3_to_f32(w2_sc[row_w * k2_blocks + b]) * es;
                        let q_base = row_w * k2_bytes + b * 8;
                        let mut bsum = 0.0f32;
                        for l in 0..8 {
                            let k0 = b * 16 + l * 2;
                            let bv = w2_qd[q_base + l];
                            bsum += inter_f32[i_base + k0] * FP4_E2M1_LUT[(bv & 0x0F) as usize]
                                + inter_f32[i_base + k0 + 1]
                                    * FP4_E2M1_LUT[((bv >> 4) & 0x0F) as usize];
                        }
                        dot += bsum * sc;
                    }
                    sum_h += wt * dot;
                }
                *dst = sum_h;
            }
        });

    let ob = cpu_bytes_mut(out)?;
    for (idx, &v) in out_f32.iter().enumerate() {
        write_f32_elem(ob, idx, out_dt, v);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn moe_mxfp8(
    x: &Tensor,
    w13_fp8: &Tensor,
    w13_scales: &Tensor,
    w2_fp8: &Tensor,
    w2_scales: &Tensor,
    expert_ids: &Tensor,
    weights: &Tensor,
    gate_softcap: f32,
    up_softcap: f32,
    inter_buf: &mut Tensor,
    out: &mut Tensor,
    _out_prezeroed: bool,
) -> Result<()> {
    let t = x.shape.dim(0)?;
    let hidden = x.shape.dim(1)?;
    let top_k = expert_ids.shape.dim(1)?;
    let inter = inter_buf.shape.dim(1)?;
    let total_slots = t * top_k;
    if total_slots == 0 {
        return Ok(());
    }

    let xb = cpu_bytes(x)?;
    let x_dt = x.dtype;
    let w13_f = cpu_bytes(w13_fp8)?;
    let w13_sc = cpu_bytes(w13_scales)?;
    let w2_f = cpu_bytes(w2_fp8)?;
    let w2_sc = cpu_bytes(w2_scales)?;
    let eid_b = cpu_bytes(expert_ids)?;
    let wt_b = cpu_bytes(weights)?;
    let (inter_dt, out_dt) = (inter_buf.dtype, out.dtype);
    let ib = cpu_bytes_mut(inter_buf)?;

    let k13_blocks = hidden / 32;
    let mut inter_f32 = vec![0.0f32; total_slots * inter];
    inter_f32
        .par_chunks_mut(inter)
        .enumerate()
        .for_each(|(slot, row_out)| {
            let tok = slot / top_k;
            let eid = read_u32(eid_b, slot) as usize;
            let x_base = tok * hidden;
            for (j, dst) in row_out.iter_mut().enumerate() {
                let row_g = eid * (2 * inter) + (2 * j);
                let row_u = row_g + 1;
                let mut acc_g = 0.0f32;
                let mut acc_u = 0.0f32;
                for b in 0..k13_blocks {
                    let g_sc = e8m0_to_f32(w13_sc[row_g * k13_blocks + b]);
                    let u_sc = e8m0_to_f32(w13_sc[row_u * k13_blocks + b]);
                    let mut bg = 0.0f32;
                    let mut bu = 0.0f32;
                    let k0 = b * 32;
                    for l in 0..32 {
                        let av = read_f32_elem(xb, x_base + k0 + l, x_dt);
                        bg += av * e4m3_to_f32(w13_f[row_g * hidden + k0 + l]);
                        bu += av * e4m3_to_f32(w13_f[row_u * hidden + k0 + l]);
                    }
                    acc_g += bg * g_sc;
                    acc_u += bu * u_sc;
                }
                let sig_g = 1.0 / (1.0 + (-acc_g).exp());
                *dst = softcap_f32(acc_g, gate_softcap) * sig_g * softcap_f32(acc_u, up_softcap);
            }
        });
    for (idx, &v) in inter_f32.iter().enumerate() {
        write_f32_elem(ib, idx, inter_dt, v);
    }

    let k2_blocks = inter / 32;
    let mut out_f32 = vec![0.0f32; t * hidden];
    out_f32
        .par_chunks_mut(hidden)
        .enumerate()
        .for_each(|(tok, row_out)| {
            for (n, dst) in row_out.iter_mut().enumerate() {
                let mut sum_h = 0.0f32;
                for k in 0..top_k {
                    let slot = tok * top_k + k;
                    let eid = read_u32(eid_b, slot) as usize;
                    let wt = read_f32_raw(wt_b, slot);
                    let row_w = eid * hidden + n;
                    let i_base = slot * inter;
                    let mut dot = 0.0f32;
                    for b in 0..k2_blocks {
                        let sc = e8m0_to_f32(w2_sc[row_w * k2_blocks + b]);
                        let k0 = b * 32;
                        let mut bsum = 0.0f32;
                        for l in 0..32 {
                            bsum += inter_f32[i_base + k0 + l]
                                * e4m3_to_f32(w2_f[row_w * inter + k0 + l]);
                        }
                        dot += bsum * sc;
                    }
                    sum_h += wt * dot;
                }
                *dst = sum_h;
            }
        });

    let ob = cpu_bytes_mut(out)?;
    for (idx, &v) in out_f32.iter().enumerate() {
        write_f32_elem(ob, idx, out_dt, v);
    }
    Ok(())
}

pub fn softcap_inplace(x: &mut Tensor, cap: f32) -> Result<()> {
    let n = x.numel();
    let dt = x.dtype;
    let xb = cpu_bytes_mut(x)?;
    for i in 0..n {
        let v = read_f32_elem(xb, i, dt);
        write_f32_elem(xb, i, dt, softcap_f32(v, cap));
    }
    Ok(())
}

pub fn dual_rmsnorm_concat(h: &Tensor, m: &Tensor, eps: f32, out_cat: &mut Tensor) -> Result<()> {
    let t = h.shape.dim(0)?;
    let hs = h.shape.dim(1)?;
    let (h_dt, m_dt, o_dt) = (h.dtype, m.dtype, out_cat.dtype);
    let hb = cpu_bytes(h)?;
    let mb = cpu_bytes(m)?;
    let ob = cpu_bytes_mut(out_cat)?;
    for ti in 0..t {
        let row = ti * hs;
        let out_row = ti * 2 * hs;
        let mut h_sq = 0.0f32;
        let mut m_sq = 0.0f32;
        for c in 0..hs {
            let hv = read_f32_elem(hb, row + c, h_dt);
            let mv = read_f32_elem(mb, row + c, m_dt);
            h_sq += hv * hv;
            m_sq += mv * mv;
        }
        let h_inv = 1.0f32 / (h_sq / (hs as f32) + eps).sqrt();
        let m_inv = 1.0f32 / (m_sq / (hs as f32) + eps).sqrt();
        for c in 0..hs {
            write_f32_elem(ob, out_row + c, o_dt, read_f32_elem(hb, row + c, h_dt) * h_inv);
            write_f32_elem(ob, out_row + hs + c, o_dt, read_f32_elem(mb, row + c, m_dt) * m_inv);
        }
    }
    Ok(())
}

pub fn fused_fg_message_gate(
    h: &Tensor,
    m: &Tensor,
    down: &Tensor,
    forget_w: &Tensor,
    gain_w: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let t = h.shape.dim(0)?;
    let hs = h.shape.dim(1)?;
    let rank = down.shape.dim(1)?;
    let (h_dt, m_dt, d_dt, f_dt, g_dt, o_dt) = (
        h.dtype,
        m.dtype,
        down.dtype,
        forget_w.dtype,
        gain_w.dtype,
        out.dtype,
    );
    let hb = cpu_bytes(h)?;
    let mb = cpu_bytes(m)?;
    let db = cpu_bytes(down)?;
    let fb = cpu_bytes(forget_w)?;
    let gb = cpu_bytes(gain_w)?;
    let ob = cpu_bytes_mut(out)?;
    for ti in 0..t {
        let d_base = ti * rank;
        for c in 0..hs {
            let w_base = c * rank;
            let mut fg = 0.0f32;
            let mut gn = 0.0f32;
            for r in 0..rank {
                let dv = read_f32_elem(db, d_base + r, d_dt);
                fg += dv * read_f32_elem(fb, w_base + r, f_dt);
                gn += dv * read_f32_elem(gb, w_base + r, g_dt);
            }
            let idx = ti * hs + c;
            let hv = read_f32_elem(hb, idx, h_dt);
            let mv = read_f32_elem(mb, idx, m_dt);
            write_f32_elem(ob, idx, o_dt, (1.0 - fg.tanh()) * hv + gn.tanh() * mv);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn split_qgrs_l2_clip(
    qgrs: &Tensor,
    q_scale: &Tensor,
    rel_scale: &Tensor,
    positions: Option<&Tensor>,
    num_heads: usize,
    head_dim: usize,
    d_rel: usize,
    qk_thresh: f32,
    rel_thresh: f32,
    log_alpha: f32,
    log_n_floor: f32,
    q_out: &mut Tensor,
    gate_out: &mut Tensor,
    rel_out: &mut Tensor,
    sink_out: &mut Tensor,
) -> Result<()> {
    let t = qgrs.shape.dim(0)?;
    let q_dim = num_heads * head_dim;
    let r_dim = num_heads * d_rel;
    let total_cols = 2 * q_dim + r_dim + num_heads;
    let (in_dt, qs_dt, rs_dt) = (qgrs.dtype, q_scale.dtype, rel_scale.dtype);
    let (qo_dt, go_dt, ro_dt, so_dt) = (q_out.dtype, gate_out.dtype, rel_out.dtype, sink_out.dtype);
    let ib = cpu_bytes(qgrs)?;
    let qsb = cpu_bytes(q_scale)?;
    let rsb = cpu_bytes(rel_scale)?;
    let pos_b = positions.map(cpu_bytes).transpose()?;
    let qob = cpu_bytes_mut(q_out)?;
    let gob = cpu_bytes_mut(gate_out)?;
    let rob = cpu_bytes_mut(rel_out)?;
    let sob = cpu_bytes_mut(sink_out)?;

    for ti in 0..t {
        let src = ti * total_cols;
        let log_tau = match pos_b {
            Some(pb) => {
                let p = read_i32(pb, ti) as f32;
                let ratio = ((p + 1.0) / log_n_floor).max(1.0);
                1.0 + log_alpha * ratio.ln()
            }
            None => 1.0,
        };
        for hi in 0..num_heads {
            let mut q_sq = 0.0f32;
            for d in 0..head_dim {
                let v = read_f32_elem(ib, src + hi * head_dim + d, in_dt)
                    * read_f32_elem(qsb, hi * head_dim + d, qs_dt);
                q_sq += v * v;
            }
            let q_clip = (qk_thresh / (q_sq.sqrt() + 1e-6)).min(1.0);
            for d in 0..head_dim {
                let v = read_f32_elem(ib, src + hi * head_dim + d, in_dt)
                    * read_f32_elem(qsb, hi * head_dim + d, qs_dt);
                write_f32_elem(qob, ti * q_dim + hi * head_dim + d, qo_dt, (v * q_clip) * log_tau);
            }
            let mut r_sq = 0.0f32;
            for rk in 0..d_rel {
                let v = read_f32_elem(ib, src + 2 * q_dim + hi * d_rel + rk, in_dt)
                    * read_f32_elem(rsb, hi * d_rel + rk, rs_dt);
                r_sq += v * v;
            }
            let r_clip = (rel_thresh / (r_sq.sqrt() + 1e-6)).min(1.0);
            for rk in 0..d_rel {
                let v = read_f32_elem(ib, src + 2 * q_dim + hi * d_rel + rk, in_dt)
                    * read_f32_elem(rsb, hi * d_rel + rk, rs_dt);
                write_f32_elem(rob, ti * r_dim + hi * d_rel + rk, ro_dt, (v * r_clip) * log_tau);
            }
            write_f32_elem(
                sob,
                ti * num_heads + hi,
                so_dt,
                read_f32_elem(ib, src + 2 * q_dim + r_dim + hi, in_dt),
            );
        }
        for d in 0..q_dim {
            write_f32_elem(gob, ti * q_dim + d, go_dt, read_f32_elem(ib, src + q_dim + d, in_dt));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn split_qgate_kv(
    fused: &Tensor,
    q_dim: usize,
    head_dim: usize,
    kv_dim: usize,
    q_out: &mut Tensor,
    gate_out: &mut Tensor,
    mut k_out: Option<&mut Tensor>,
    mut v_out: Option<&mut Tensor>,
) -> Result<()> {
    let t = fused.shape.dim(0)?;
    let hd = head_dim.max(1);
    let has_kv = k_out.is_some() && v_out.is_some();
    let total_cols = 2 * q_dim + if has_kv { 2 * kv_dim } else { 0 };
    let (in_dt, q_dt, g_dt) = (fused.dtype, q_out.dtype, gate_out.dtype);
    let ib = cpu_bytes(fused)?;
    let qob = cpu_bytes_mut(q_out)?;
    let gob = cpu_bytes_mut(gate_out)?;
    for ti in 0..t {
        let src = ti * total_cols;
        for c in 0..q_dim {
            let h = c / hd;
            let d = c % hd;
            let base = src + h * 2 * hd;
            write_f32_elem(qob, ti * q_dim + c, q_dt, read_f32_elem(ib, base + d, in_dt));
            write_f32_elem(gob, ti * q_dim + c, g_dt, read_f32_elem(ib, base + hd + d, in_dt));
        }
    }
    if let (Some(ko), Some(vo)) = (k_out.as_deref_mut(), v_out.as_deref_mut()) {
        let (k_dt, v_dt) = (ko.dtype, vo.dtype);
        let kob = cpu_bytes_mut(ko)?;
        let vob = cpu_bytes_mut(vo)?;
        for ti in 0..t {
            let src = ti * total_cols + 2 * q_dim;
            for d in 0..kv_dim {
                write_f32_elem(kob, ti * kv_dim + d, k_dt, read_f32_elem(ib, src + d, in_dt));
                write_f32_elem(vob, ti * kv_dim + d, v_dt, read_f32_elem(ib, src + kv_dim + d, in_dt));
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn gated_deltanet_batched(
    qkvz: &Tensor,
    ab: &Tensor,
    conv_w: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    norm_w: &Tensor,
    conv_pool: &mut Tensor,
    s_pool: &mut Tensor,
    seq_slots: &Tensor,
    query_start_loc: Option<&Tensor>,
    num_seqs: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    k_head_dim: usize,
    v_head_dim: usize,
    conv_kernel_size: usize,
    out: &mut Tensor,
) -> Result<()> {
    let key_dim = num_k_heads * k_head_dim;
    let val_dim = num_v_heads * v_head_dim;
    let conv_dim = 2 * key_dim + val_dim;
    let qkvz_stride = conv_dim + val_dim;
    let ab_stride = 2 * num_v_heads;
    let hist = conv_kernel_size.saturating_sub(1);
    let hist_stride = hist.max(1);
    let s_seq_stride = num_v_heads * k_head_dim * v_head_dim;

    let qkvz_b = cpu_bytes(qkvz)?;
    let ab_b = cpu_bytes(ab)?;
    let slots_b = cpu_bytes(seq_slots)?;
    let qsl_b = query_start_loc.map(cpu_bytes).transpose()?;
    let (qdt, abdt, odt) = (qkvz.dtype, ab.dtype, out.dtype);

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

    let cp_f32: &mut [f32] = bytemuck::cast_slice_mut(cpu_bytes_mut(conv_pool)?);
    let sp_f32: &mut [f32] = bytemuck::cast_slice_mut(cpu_bytes_mut(s_pool)?);
    let ob = cpu_bytes_mut(out)?;
    let scale = 1.0f32 / (k_head_dim as f32).sqrt();

    let mut conv_out = vec![0.0f32; conv_dim];
    let mut q_h = vec![0.0f32; k_head_dim];
    let mut k_h = vec![0.0f32; k_head_dim];
    let mut o_h = vec![0.0f32; v_head_dim];
    let mut pred = vec![0.0f32; v_head_dim];

    for seq in 0..num_seqs {
        let slot = read_u32(slots_b, seq) as usize;
        let (t0, t1) = match qsl_b {
            Some(qb) => (read_i32(qb, seq) as usize, read_i32(qb, seq + 1) as usize),
            None => (seq, seq + 1),
        };
        for ti in t0..t1 {
            let qkv_base = ti * qkvz_stride;
            for c in 0..conv_dim {
                let xc = read_f32_elem(qkvz_b, qkv_base + c, qdt);
                let w_row = &cw[c * conv_kernel_size..(c + 1) * conv_kernel_size];
                let cs_base = (slot * conv_dim + c) * hist_stride;
                let s_row = &mut cp_f32[cs_base..cs_base + hist];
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
                let av = read_f32_elem(ab_b, ti * ab_stride + vh, abdt);
                let bv = read_f32_elem(ab_b, ti * ab_stride + num_v_heads + vh, abdt);
                let sp_x = av + dtb[vh];
                let dt_val = if sp_x > 20.0 { sp_x } else { (1.0 + sp_x.exp()).ln() };
                let g = (-al[vh].exp() * dt_val).exp();
                let beta = 1.0 / (1.0 + (-bv).exp());

                let sm_base = slot * s_seq_stride + vh * k_head_dim * v_head_dim;
                let s_mat = &mut sp_f32[sm_base..sm_base + k_head_dim * v_head_dim];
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
                let z_base = qkv_base + conv_dim + vh * v_head_dim;
                for vd in 0..v_head_dim {
                    let zv = read_f32_elem(qkvz_b, z_base + vd, qdt);
                    let silu_z = zv / (1.0 + (-zv).exp());
                    let val = o_h[vd] * rms_inv * nw[vd] * silu_z;
                    write_f32_elem(ob, dst_base + vd, odt, val);
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn router_topk_fused(
    x: &Tensor,
    gate_weight: &Tensor,
    gate_bias: Option<&Tensor>,
    top_k: usize,
    norm_topk_prob: bool,
    use_sigmoid: bool,
    route_scale: f32,
    out_expert_ids: &mut Tensor,
    out_weights: &mut Tensor,
) -> Result<()> {
    let t = x.shape.dim(0)?;
    let h = x.shape.dim(1)?;
    let e_cnt = gate_weight.shape.dim(0)?;
    if t == 0 || e_cnt == 0 {
        return Ok(());
    }
    let x_dt = x.dtype;
    let gw_dt = gate_weight.dtype;
    let gb_dt = gate_bias.map(|b| b.dtype).unwrap_or(DType::F32);
    let xb = cpu_bytes(x)?;
    let gwb = cpu_bytes(gate_weight)?;
    let gbb = gate_bias.map(cpu_bytes).transpose()?;
    let oid_b = cpu_bytes_mut(out_expert_ids)?;
    let owt_b = cpu_bytes_mut(out_weights)?;

    let mut x_row = vec![0.0f32; h];
    let mut probs = vec![0.0f32; e_cnt];
    let mut sel = vec![0.0f32; e_cnt];
    let mut used = vec![false; e_cnt];
    let k_max = top_k.min(e_cnt);

    for ti in 0..t {
        let xr = ti * h;
        for (c, dst) in x_row.iter_mut().enumerate() {
            *dst = read_f32_elem(xb, xr + c, x_dt);
        }
        for (e, prob_dst) in probs.iter_mut().enumerate() {
            let wr = e * h;
            let mut dot = 0.0f32;
            for (c, &xv) in x_row.iter().enumerate() {
                dot += xv * read_f32_elem(gwb, wr + c, gw_dt);
            }
            *prob_dst = dot;
        }
        if use_sigmoid {
            for e in 0..e_cnt {
                let p = 1.0f32 / (1.0f32 + (-probs[e]).exp());
                let bias = gbb.map(|b| read_f32_elem(b, e, gb_dt)).unwrap_or(0.0);
                probs[e] = p;
                sel[e] = p + bias;
            }
        } else {
            let max_l = probs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_e = 0.0f32;
            for p in probs.iter_mut() {
                let ev = (*p - max_l).exp();
                *p = ev;
                sum_e += ev;
            }
            let inv_e = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
            for e in 0..e_cnt {
                let p = probs[e] * inv_e;
                let bias = gbb.map(|b| read_f32_elem(b, e, gb_dt)).unwrap_or(0.0);
                probs[e] = p;
                sel[e] = p + bias;
            }
        }

        used.fill(false);
        let mut sum_w = 0.0f32;
        for k in 0..top_k {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for e in 0..e_cnt {
                if !used[e] && sel[e] > best_v {
                    best_v = sel[e];
                    best_i = e;
                }
            }
            let dst = ti * top_k + k;
            if k < k_max {
                used[best_i] = true;
                let w = probs[best_i];
                oid_b[dst * 4..(dst + 1) * 4].copy_from_slice(&(best_i as u32).to_le_bytes());
                write_f32_raw(owt_b, dst, w);
                sum_w += w;
            } else {
                oid_b[dst * 4..(dst + 1) * 4].copy_from_slice(&0u32.to_le_bytes());
                write_f32_raw(owt_b, dst, 0.0);
            }
        }
        let scale_out = if norm_topk_prob && sum_w > 0.0 {
            route_scale / sum_w
        } else {
            route_scale
        };
        for k in 0..top_k {
            let dst = ti * top_k + k;
            let w = read_f32_raw(owt_b, dst) * scale_out;
            write_f32_raw(owt_b, dst, w);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn message_gate_fused(
    h: &Tensor,
    m: &Tensor,
    down_w: &Tensor,
    forget_w: &Tensor,
    gain_w: &Tensor,
    eps: f32,
    out: &mut Tensor,
) -> Result<()> {
    let t = h.shape.dim(0)?;
    let hs = h.shape.dim(1)?;
    let rank = down_w.shape.dim(0)?;
    if t == 0 || hs == 0 {
        return Ok(());
    }
    let (h_dt, m_dt, dw_dt, fw_dt, gw_dt, o_dt) = (
        h.dtype,
        m.dtype,
        down_w.dtype,
        forget_w.dtype,
        gain_w.dtype,
        out.dtype,
    );
    let hb = cpu_bytes(h)?;
    let mb = cpu_bytes(m)?;
    let dwb = cpu_bytes(down_w)?;
    let fwb = cpu_bytes(forget_w)?;
    let gwb = cpu_bytes(gain_w)?;
    let ob = cpu_bytes_mut(out)?;

    let mut cat = vec![0.0f32; 2 * hs];
    let mut down = vec![0.0f32; rank];
    for ti in 0..t {
        let row = ti * hs;
        let mut h_sq = 0.0f32;
        let mut m_sq = 0.0f32;
        for c in 0..hs {
            let hv = read_f32_elem(hb, row + c, h_dt);
            let mv = read_f32_elem(mb, row + c, m_dt);
            h_sq += hv * hv;
            m_sq += mv * mv;
            cat[c] = hv;
            cat[hs + c] = mv;
        }
        let h_inv = 1.0f32 / (h_sq / (hs as f32) + eps).sqrt();
        let m_inv = 1.0f32 / (m_sq / (hs as f32) + eps).sqrt();
        for c in 0..hs {
            cat[c] *= h_inv;
            cat[hs + c] *= m_inv;
        }
        for (r, d_dst) in down.iter_mut().enumerate() {
            let wr = r * 2 * hs;
            let mut dot = 0.0f32;
            for (c, &cv) in cat.iter().enumerate() {
                dot += cv * read_f32_elem(dwb, wr + c, dw_dt);
            }
            *d_dst = dot;
        }
        for n in 0..hs {
            let wr = n * rank;
            let mut fg = 0.0f32;
            let mut gn = 0.0f32;
            for (r, &dv) in down.iter().enumerate() {
                fg += dv * read_f32_elem(fwb, wr + r, fw_dt);
                gn += dv * read_f32_elem(gwb, wr + r, gw_dt);
            }
            let hv = read_f32_elem(hb, row + n, h_dt);
            let mv = read_f32_elem(mb, row + n, m_dt);
            write_f32_elem(ob, row + n, o_dt, (1.0 - fg.tanh()) * hv + gn.tanh() * mv);
        }
    }
    Ok(())
}

pub fn attn_res_mix_rmsnorm(
    states: &[&Tensor],
    queries: &Tensor,
    norm_weights: &[&Tensor],
    eps: f32,
    outs: &mut [&mut Tensor],
) -> Result<()> {
    let k = states.len();
    if k == 0 {
        return Err(RinferError::InvalidArgument("attn_res_mix_rmsnorm requires >= 1 state".into()));
    }
    let t = states[0].shape.dim(0)?;
    let h = states[0].shape.dim(1)?;
    let q_cnt = queries.shape.dim(0)?;
    if norm_weights.len() != q_cnt || outs.len() != q_cnt {
        return Err(RinferError::InvalidArgument(
            "attn_res_mix_rmsnorm expects norm_weights.len() == outs.len() == Q".into(),
        ));
    }
    if t == 0 || q_cnt == 0 {
        return Ok(());
    }
    let qb = cpu_bytes(queries)?;
    let q_dt = queries.dtype;
    let state_bytes: Vec<(&[u8], DType)> = states
        .iter()
        .map(|s| Ok((cpu_bytes(s)?, s.dtype)))
        .collect::<Result<_>>()?;
    let nw_bytes: Vec<(&[u8], DType)> = norm_weights
        .iter()
        .map(|w| Ok((cpu_bytes(w)?, w.dtype)))
        .collect::<Result<_>>()?;
    let out_dts: Vec<DType> = outs.iter().map(|o| o.dtype).collect();
    let mut out_bytes: Vec<&mut [u8]> = Vec::with_capacity(q_cnt);
    for o in outs.iter_mut() {
        out_bytes.push(cpu_bytes_mut(o)?);
    }

    let scale = 1.0 / (h as f32).sqrt();
    let mut norm_u = vec![0.0f32; k * h];
    let mut logits = vec![0.0f32; k];
    let mut mix = vec![0.0f32; h];

    for ti in 0..t {
        for (si, (sb, sdt)) in state_bytes.iter().enumerate() {
            let base = ti * h;
            let mut sq = 0.0f32;
            for hi in 0..h {
                let v = read_f32_elem(sb, base + hi, *sdt);
                norm_u[si * h + hi] = v;
                sq += v * v;
            }
            let inv = 1.0 / (sq / h as f32 + eps).sqrt();
            for hi in 0..h {
                norm_u[si * h + hi] *= inv;
            }
        }
        for qi in 0..q_cnt {
            let q_base = qi * h;
            let mut max_l = f32::NEG_INFINITY;
            for si in 0..k {
                let mut dot = 0.0f32;
                for hi in 0..h {
                    dot += read_f32_elem(qb, q_base + hi, q_dt) * norm_u[si * h + hi];
                }
                let l = dot * scale;
                logits[si] = l;
                if l > max_l {
                    max_l = l;
                }
            }
            let mut sum_e = 0.0f32;
            for si in 0..k {
                let e = (logits[si] - max_l).exp();
                logits[si] = e;
                sum_e += e;
            }
            let inv_e = 1.0 / sum_e;
            let mut nsq = 0.0f32;
            for hi in 0..h {
                let mut acc = 0.0f32;
                for si in 0..k {
                    acc += (logits[si] * inv_e) * norm_u[si * h + hi];
                }
                mix[hi] = acc;
                nsq += acc * acc;
            }
            let norm_inv = 1.0 / (nsq / h as f32 + eps).sqrt();
            let (nwb, nw_dt) = nw_bytes[qi];
            let odt = out_dts[qi];
            let out_base = ti * h;
            for (hi, &mv) in mix.iter().enumerate() {
                let v = mv * norm_inv * read_f32_elem(nwb, hi, nw_dt);
                write_f32_elem(out_bytes[qi], out_base + hi, odt, v);
            }
        }
    }
    Ok(())
}
