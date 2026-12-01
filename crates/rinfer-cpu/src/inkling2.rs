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
                write_f32_elem(ob, q_base + d, out_dt, a * inv);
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
                    write_f32_elem(ob, q_base + d, out_dt, a * inv);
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
