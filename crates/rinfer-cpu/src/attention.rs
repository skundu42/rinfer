use crate::allocator::{cpu_bytes, cpu_bytes_mut};
use crate::ops::read_id;
use rayon::prelude::*;
use rinfer_core::{
    read_f32_elem, tq3_k_row_bytes, tq3_supported_head_dim, tq3_v_row_bytes, write_f32_elem,
    DType, Result, RinferError, Tensor, TQ3_SEED_K, TQ3_SEED_QJL, TQ3_SEED_V,
};

#[inline]
fn read_i32_slice(t: &Tensor) -> Result<Vec<i32>> {
    let b = cpu_bytes(t)?;
    let n = t.numel();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        match t.dtype {
            DType::I32 => {
                let o = i * 4;
                out.push(i32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]));
            }
            DType::U32 => {
                let o = i * 4;
                out.push(u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as i32);
            }
            _ => {
                return Err(RinferError::DTypeMismatch {
                    expected: "i32/u32".into(),
                    got: t.dtype.to_string(),
                })
            }
        }
    }
    Ok(out)
}

/// Writes `k [T, num_kv_heads, head_dim]` & `v [T, num_kv_heads, head_dim]` into
/// `[num_blocks, num_kv_heads, block_size, head_dim]` using `slot_mapping [T]`.
pub fn reshape_and_cache(
    k: &Tensor,
    v: &Tensor,
    k_cache: &mut Tensor,
    v_cache: &mut Tensor,
    slot_mapping: &Tensor,
    kv_scale: Option<(f32, f32)>,
) -> Result<()> {
    let num_tokens = k.shape.dim(0)?;
    let num_kv_heads = k.shape.dim(1)?;
    let head_dim = k.shape.dim(2)?;
    let block_size = k_cache.shape.dim(2)?;
    let slots = read_i32_slice(slot_mapping)?;
    if slots.len() != num_tokens {
        return Err(RinferError::ShapeMismatch(
            "slot_mapping len != num_tokens".into(),
        ));
    }

    let k_src = cpu_bytes(k)?;
    let v_src = cpu_bytes(v)?;
    let k_src_dt = k.dtype;
    let v_src_dt = v.dtype;
    let kc_dt = k_cache.dtype;
    let vc_dt = v_cache.dtype;

    let (k_inv_scale, v_inv_scale) = match kv_scale {
        Some((ks, vs)) => (1.0 / ks.max(1e-8), 1.0 / vs.max(1e-8)),
        None => (1.0, 1.0),
    };

    let kc_ptr = cpu_bytes_mut(k_cache)?.as_mut_ptr() as usize;
    let kc_len = k_cache.size_bytes();
    let vc_ptr = cpu_bytes_mut(v_cache)?.as_mut_ptr() as usize;
    let vc_len = v_cache.size_bytes();

    (0..num_tokens).into_par_iter().for_each(|t| {
        let slot = slots[t];
        if slot < 0 {
            return;
        }
        let slot = slot as usize;
        let block_idx = slot / block_size;
        let block_off = slot % block_size;

        let kc_bytes = unsafe { std::slice::from_raw_parts_mut(kc_ptr as *mut u8, kc_len) };
        let vc_bytes = unsafe { std::slice::from_raw_parts_mut(vc_ptr as *mut u8, vc_len) };

        for h in 0..num_kv_heads {
            let src_base = (t * num_kv_heads + h) * head_dim;
            let dst_base = ((block_idx * num_kv_heads + h) * block_size + block_off) * head_dim;
            for d in 0..head_dim {
                let kv = read_f32_elem(k_src, src_base + d, k_src_dt) * k_inv_scale;
                let vv = read_f32_elem(v_src, src_base + d, v_src_dt) * v_inv_scale;
                write_f32_elem(kc_bytes, dst_base + d, kc_dt, kv);
                write_f32_elem(vc_bytes, dst_base + d, vc_dt, vv);
            }
        }
    });
    Ok(())
}

pub fn copy_blocks(
    k_caches: &mut [Tensor],
    v_caches: &mut [Tensor],
    block_pairs: &[(u32, u32)],
) -> Result<()> {
    if block_pairs.is_empty() {
        return Ok(());
    }
    let max_blk = block_pairs
        .iter()
        .flat_map(|&(s, d)| [s, d])
        .max()
        .unwrap_or(0) as usize;
    for (kc, vc) in k_caches.iter_mut().zip(v_caches.iter_mut()) {
        let k_blocks = kc.shape.dim(0)?;
        if k_blocks > max_blk {
            let block_elems = kc.numel() / k_blocks;
            let kb_size = block_elems * kc.dtype.size_bytes();
            let k_bytes = cpu_bytes_mut(kc)?;
            for &(src, dst) in block_pairs {
                let s = src as usize * kb_size;
                let d = dst as usize * kb_size;
                k_bytes.copy_within(s..s + kb_size, d);
            }
        }
        let v_blocks = vc.shape.dim(0)?;
        if v_blocks > max_blk {
            let v_elems = vc.numel() / v_blocks;
            let vb_size = v_elems * vc.dtype.size_bytes();
            let v_bytes = cpu_bytes_mut(vc)?;
            for &(src, dst) in block_pairs {
                let s = src as usize * vb_size;
                let d = dst as usize * vb_size;
                v_bytes.copy_within(s..s + vb_size, d);
            }
        }
    }
    Ok(())
}

/// Core online-softmax attention helper reading K/V from paged blocks up to `[min_kv..max_kv)`.
#[inline]
fn attend_over_paged_kv(
    q_vec: &[f32],
    kc_bytes: &[u8],
    vc_bytes: &[u8],
    kc_dt: DType,
    vc_dt: DType,
    num_kv_heads: usize,
    kv_head: usize,
    block_size: usize,
    head_dim: usize,
    block_table: &[i32],
    kv_start: usize,
    kv_end: usize,
    scale: f32,
    logit_softcap: Option<f32>,
    k_scale: f32,
    v_scale: f32,
    out_acc: &mut [f32],
) {
    out_acc.fill(0.0);
    if kv_start >= kv_end {
        return;
    }
    let mut max_logit = f32::NEG_INFINITY;
    let mut exp_sum = 0.0f32;

    for kv_pos in kv_start..kv_end {
        let phys_block = block_table[kv_pos / block_size] as usize;
        let block_off = kv_pos % block_size;
        let kv_base = ((phys_block * num_kv_heads + kv_head) * block_size + block_off) * head_dim;

        let mut dot = 0.0f32;
        for d in 0..head_dim {
            dot += q_vec[d] * read_f32_elem(kc_bytes, kv_base + d, kc_dt);
        }
        let mut logit = dot * scale * k_scale;
        if let Some(cap) = logit_softcap {
            if cap > 0.0 {
                logit = cap * (logit / cap).tanh();
            }
        }

        let new_max = max_logit.max(logit);
        let rescale = if max_logit.is_finite() {
            (max_logit - new_max).exp()
        } else {
            0.0
        };
        let p = (logit - new_max).exp();
        exp_sum = exp_sum * rescale + p;
        for d in 0..head_dim {
            let vv = read_f32_elem(vc_bytes, kv_base + d, vc_dt) * v_scale;
            out_acc[d] = out_acc[d] * rescale + p * vv;
        }
        max_logit = new_max;
    }

    if exp_sum > 0.0 {
        let inv = 1.0 / exp_sum;
        for d in 0..head_dim {
            out_acc[d] *= inv;
        }
    }
}

pub fn paged_attention_decode(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    block_tables: &Tensor,
    context_lens: &Tensor,
    scale: f32,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    kv_scale: Option<(f32, f32)>,
    out: &mut Tensor,
) -> Result<()> {
    let _num_seqs = q.shape.dim(0)?;
    let num_q_heads = q.shape.dim(1)?;
    let head_dim = q.shape.dim(2)?;
    let num_kv_heads = k_cache.shape.dim(1)?;
    let block_size = k_cache.shape.dim(2)?;
    let max_num_blocks = block_tables.shape.dim(1)?;
    let gqa_ratio = num_q_heads / num_kv_heads;

    let q_bytes = cpu_bytes(q)?;
    let kc_bytes = cpu_bytes(k_cache)?;
    let vc_bytes = cpu_bytes(v_cache)?;
    let bt = read_i32_slice(block_tables)?;
    let ctx_lens = read_i32_slice(context_lens)?;

    let q_dt = q.dtype;
    let kc_dt = k_cache.dtype;
    let vc_dt = v_cache.dtype;
    let out_dt = out.dtype;
    let (k_scale, v_scale) = kv_scale.unwrap_or((1.0, 1.0));

    let out_bytes = cpu_bytes_mut(out)?;
    let head_out_bytes = head_dim * out_dt.size_bytes();

    out_bytes
        .par_chunks_mut(head_out_bytes)
        .enumerate()
        .for_each(|(idx, dst)| {
            let seq = idx / num_q_heads;
            let qh = idx % num_q_heads;
            let kvh = qh / gqa_ratio;
            let ctx_len = ctx_lens[seq].max(0) as usize;
            let kv_start = match sliding_window {
                Some(w) if ctx_len > w => ctx_len - w,
                _ => 0,
            };

            let q_base = (seq * num_q_heads + qh) * head_dim;
            let mut q_vec = vec![0.0f32; head_dim];
            for d in 0..head_dim {
                q_vec[d] = read_f32_elem(q_bytes, q_base + d, q_dt);
            }
            let mut acc = vec![0.0f32; head_dim];
            let seq_bt = &bt[seq * max_num_blocks..(seq + 1) * max_num_blocks];

            attend_over_paged_kv(
                &q_vec,
                kc_bytes,
                vc_bytes,
                kc_dt,
                vc_dt,
                num_kv_heads,
                kvh,
                block_size,
                head_dim,
                seq_bt,
                kv_start,
                ctx_len,
                scale,
                logit_softcap,
                k_scale,
                v_scale,
                &mut acc,
            );
            for d in 0..head_dim {
                write_f32_elem(dst, d, out_dt, acc[d]);
            }
        });

    Ok(())
}

pub fn paged_attention_prefill(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    block_tables: &Tensor,
    query_start_loc: &Tensor,
    seq_lens: &Tensor,
    scale: f32,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    kv_scale: Option<(f32, f32)>,
    out: &mut Tensor,
) -> Result<()> {
    let total_q = q.shape.dim(0)?;
    let num_q_heads = q.shape.dim(1)?;
    let head_dim = q.shape.dim(2)?;
    let num_kv_heads = k_cache.shape.dim(1)?;
    let block_size = k_cache.shape.dim(2)?;
    let max_num_blocks = block_tables.shape.dim(1)?;
    let gqa_ratio = num_q_heads / num_kv_heads;

    let q_bytes = cpu_bytes(q)?;
    let kc_bytes = cpu_bytes(k_cache)?;
    let vc_bytes = cpu_bytes(v_cache)?;
    let bt = read_i32_slice(block_tables)?;
    let q_starts = read_i32_slice(query_start_loc)?;
    let s_lens = read_i32_slice(seq_lens)?;
    let num_seqs = s_lens.len();

    let q_dt = q.dtype;
    let kc_dt = k_cache.dtype;
    let vc_dt = v_cache.dtype;
    let out_dt = out.dtype;
    let (k_scale, v_scale) = kv_scale.unwrap_or((1.0, 1.0));

    // Precompute (seq_idx, abs_q_pos) for every packed query token
    let mut tok_meta = vec![(0usize, 0usize); total_q];
    for seq in 0..num_seqs {
        let q0 = q_starts[seq] as usize;
        let q1 = q_starts[seq + 1] as usize;
        let q_len = q1 - q0;
        let total_ctx = s_lens[seq] as usize;
        let prefix_len = total_ctx.saturating_sub(q_len);
        for off in 0..q_len {
            tok_meta[q0 + off] = (seq, prefix_len + off);
        }
    }

    let out_bytes = cpu_bytes_mut(out)?;
    let head_out_bytes = head_dim * out_dt.size_bytes();

    out_bytes
        .par_chunks_mut(head_out_bytes)
        .enumerate()
        .for_each(|(idx, dst)| {
            let tok = idx / num_q_heads;
            let qh = idx % num_q_heads;
            let kvh = qh / gqa_ratio;
            let (seq, q_pos) = tok_meta[tok];
            let kv_end = q_pos + 1;
            let kv_start = match sliding_window {
                Some(w) if kv_end > w => kv_end - w,
                _ => 0,
            };

            let q_base = (tok * num_q_heads + qh) * head_dim;
            let mut q_vec = vec![0.0f32; head_dim];
            for d in 0..head_dim {
                q_vec[d] = read_f32_elem(q_bytes, q_base + d, q_dt);
            }
            let mut acc = vec![0.0f32; head_dim];
            let seq_bt = &bt[seq * max_num_blocks..(seq + 1) * max_num_blocks];

            attend_over_paged_kv(
                &q_vec,
                kc_bytes,
                vc_bytes,
                kc_dt,
                vc_dt,
                num_kv_heads,
                kvh,
                block_size,
                head_dim,
                seq_bt,
                kv_start,
                kv_end,
                scale,
                logit_softcap,
                k_scale,
                v_scale,
                &mut acc,
            );
            for d in 0..head_dim {
                write_f32_elem(dst, d, out_dt, acc[d]);
            }
        });
    Ok(())
}

/// Bidirectional / causal dense multi-head attention:
/// `q [B, Sq, Hq, D]`, `k [B, Skv, Hkv, D]`, `v [B, Skv, Hkv, D]` -> `out [B, Sq, Hq, D]`.
pub fn full_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
    out: &mut Tensor,
) -> Result<()> {
    if q.shape.rank() != 4 || k.shape.rank() != 4 || v.shape.rank() != 4 || out.shape != q.shape {
        return Err(RinferError::ShapeMismatch(
            "full_attention expects 4D [B, S, H, D]".into(),
        ));
    }
    let b = q.shape.dim(0)?;
    let sq = q.shape.dim(1)?;
    let hq = q.shape.dim(2)?;
    let d = q.shape.dim(3)?;
    let skv = k.shape.dim(1)?;
    let hkv = k.shape.dim(2)?;
    let gqa = hq / hkv;

    let qb = cpu_bytes(q)?;
    let kb = cpu_bytes(k)?;
    let vb = cpu_bytes(v)?;
    let qdt = q.dtype;
    let kdt = k.dtype;
    let vdt = v.dtype;
    let odt = out.dtype;
    let ob = cpu_bytes_mut(out)?;
    let head_out_bytes = d * odt.size_bytes();

    ob.par_chunks_mut(head_out_bytes)
        .enumerate()
        .for_each(|(idx, dst)| {
            let bi = idx / (sq * hq);
            let rem = idx % (sq * hq);
            let qi = rem / hq;
            let qh = rem % hq;
            let kvh = qh / gqa;
            let q_base = ((bi * sq + qi) * hq + qh) * d;
            let kv_limit = if is_causal { (qi + 1).min(skv) } else { skv };

            let mut max_l = f32::NEG_INFINITY;
            let mut sum_e = 0.0f32;
            let mut acc = vec![0.0f32; d];
            for kvi in 0..kv_limit {
                let k_base = ((bi * skv + kvi) * hkv + kvh) * d;
                let mut dot = 0.0f32;
                for di in 0..d {
                    dot += read_f32_elem(qb, q_base + di, qdt) * read_f32_elem(kb, k_base + di, kdt);
                }
                let l = dot * scale;
                let nm = max_l.max(l);
                let resc = if max_l.is_finite() { (max_l - nm).exp() } else { 0.0 };
                let p = (l - nm).exp();
                sum_e = sum_e * resc + p;
                for di in 0..d {
                    acc[di] = acc[di] * resc + p * read_f32_elem(vb, k_base + di, vdt);
                }
                max_l = nm;
            }
            let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
            for di in 0..d {
                write_f32_elem(dst, di, odt, acc[di] * inv);
            }
        });
    let _ = (b, read_id);
    Ok(())
}

/// Packs `c_kv_norm [T, R]` + `k_pe [T, D_rope]` into `latent_cache [num_blocks, 1, block_size, R + D_rope]`.
pub fn mla_cache_latent(
    c_kv_norm: &Tensor,
    k_pe: &Tensor,
    latent_cache: &mut Tensor,
    slot_mapping: &Tensor,
    kv_scale: Option<f32>,
) -> Result<()> {
    let total_tokens = c_kv_norm.shape.dim(0)?;
    let r = c_kv_norm.shape.dim(1)?;
    let d_rope = k_pe.shape.dim(1)?;
    let lat_dim = r + d_rope;
    if total_tokens == 0 {
        return Ok(());
    }
    let block_size = latent_cache.shape.dim(2)?;
    let inv_scale = 1.0f32 / kv_scale.unwrap_or(1.0);
    let c_b = cpu_bytes(c_kv_norm)?;
    let p_b = cpu_bytes(k_pe)?;
    let slots = read_i32_slice(slot_mapping)?;
    let c_dt = c_kv_norm.dtype;
    let p_dt = k_pe.dtype;
    let lc_dt = latent_cache.dtype;
    let lc_b = cpu_bytes_mut(latent_cache)?;

    for ti in 0..total_tokens {
        let slot = slots[ti];
        if slot < 0 {
            continue;
        }
        let blk = (slot as usize) / block_size;
        let off = (slot as usize) % block_size;
        let dst = (blk * block_size + off) * lat_dim;
        for d in 0..r {
            let v = read_f32_elem(c_b, ti * r + d, c_dt) * inv_scale;
            write_f32_elem(lc_b, dst + d, lc_dt, v);
        }
        for d in 0..d_rope {
            let v = read_f32_elem(p_b, ti * d_rope + d, p_dt) * inv_scale;
            write_f32_elem(lc_b, dst + r + d, lc_dt, v);
        }
    }
    Ok(())
}

/// Absorbed Multi-Head Latent Attention directly over `latent_cache [num_blocks, 1, block_size, R + D_rope]`.
#[allow(clippy::too_many_arguments)]
pub fn mla_paged_attention(
    q_absorbed: &Tensor,
    q_pe: &Tensor,
    latent_cache: &Tensor,
    block_tables: &Tensor,
    seq_meta_a: &Tensor,
    seq_meta_b: Option<&Tensor>,
    scale: f32,
    is_prefill: bool,
    kv_scale: Option<f32>,
    out_lat: &mut Tensor,
) -> Result<()> {
    let total_q = q_absorbed.shape.dim(0)?;
    let num_heads = q_absorbed.shape.dim(1)?;
    let r = q_absorbed.shape.dim(2)?;
    let d_rope = q_pe.shape.dim(2)?;
    let lat_dim = r + d_rope;
    let block_size = latent_cache.shape.dim(2)?;
    let max_num_blocks = block_tables.shape.dim(1)?;
    if total_q == 0 {
        return Ok(());
    }

    let qa_b = cpu_bytes(q_absorbed)?;
    let qp_b = cpu_bytes(q_pe)?;
    let lc_b = cpu_bytes(latent_cache)?;
    let bt = read_i32_slice(block_tables)?;
    let meta_a = read_i32_slice(seq_meta_a)?;
    let meta_b = match seq_meta_b {
        Some(t) => Some(read_i32_slice(t)?),
        None => None,
    };

    let qa_dt = q_absorbed.dtype;
    let qp_dt = q_pe.dtype;
    let lc_dt = latent_cache.dtype;
    let out_dt = out_lat.dtype;
    let k_scale = kv_scale.unwrap_or(1.0);

    let mut tok_seq_end = vec![(0usize, 0usize); total_q];
    if is_prefill {
        let s_lens = meta_b.as_ref().ok_or_else(|| {
            RinferError::InvalidArgument("mla_paged_attention prefill requires seq_lens".into())
        })?;
        let num_seqs = s_lens.len();
        for seq in 0..num_seqs {
            let q0 = meta_a[seq] as usize;
            let q1 = meta_a[seq + 1] as usize;
            let q_len = q1 - q0;
            let total_ctx = s_lens[seq] as usize;
            let prefix_len = total_ctx.saturating_sub(q_len);
            for off in 0..q_len {
                tok_seq_end[q0 + off] = (seq, prefix_len + off + 1);
            }
        }
    } else {
        for seq in 0..total_q {
            tok_seq_end[seq] = (seq, meta_a[seq].max(0) as usize);
        }
    }

    let head_out_bytes = r * out_dt.size_bytes();
    let out_b = cpu_bytes_mut(out_lat)?;
    out_b
        .par_chunks_mut(head_out_bytes)
        .enumerate()
        .for_each(|(idx, dst)| {
            let tok = idx / num_heads;
            let h = idx % num_heads;
            let (seq, kv_end) = tok_seq_end[tok];
            let qa_base = (tok * num_heads + h) * r;
            let qp_base = (tok * num_heads + h) * d_rope;
            let seq_bt = &bt[seq * max_num_blocks..(seq + 1) * max_num_blocks];

            let mut max_logit = f32::NEG_INFINITY;
            let mut exp_sum = 0.0f32;
            let mut acc = vec![0.0f32; r];

            for kv_pos in 0..kv_end {
                let phys_blk = seq_bt[kv_pos / block_size] as usize;
                let blk_off = kv_pos % block_size;
                let lc_base = (phys_blk * block_size + blk_off) * lat_dim;

                let mut dot = 0.0f32;
                for d in 0..r {
                    dot += read_f32_elem(qa_b, qa_base + d, qa_dt)
                        * read_f32_elem(lc_b, lc_base + d, lc_dt);
                }
                for d in 0..d_rope {
                    dot += read_f32_elem(qp_b, qp_base + d, qp_dt)
                        * read_f32_elem(lc_b, lc_base + r + d, lc_dt);
                }
                let logit = dot * scale * k_scale;
                let nm = max_logit.max(logit);
                let resc = if max_logit.is_finite() {
                    (max_logit - nm).exp()
                } else {
                    0.0
                };
                let p = (logit - nm).exp();
                exp_sum = exp_sum * resc + p;
                for d in 0..r {
                    let lv = read_f32_elem(lc_b, lc_base + d, lc_dt) * k_scale;
                    acc[d] = acc[d] * resc + p * lv;
                }
                max_logit = nm;
            }
            let inv = if exp_sum > 0.0 { 1.0 / exp_sum } else { 0.0 };
            for d in 0..r {
                write_f32_elem(dst, d, out_dt, acc[d] * inv);
            }
        });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn paged_attention_tree(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    block_tables: &Tensor,
    prefix_len: usize,
    tree_mask: &Tensor,
    scale: f32,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    kv_scale: Option<(f32, f32)>,
    out: &mut Tensor,
) -> Result<()> {
    let n_tree = q.shape.dim(0)?;
    if n_tree == 0 {
        return Ok(());
    }
    let num_q_heads = q.shape.dim(1)?;
    let head_dim = q.shape.dim(2)?;
    let num_kv_heads = k_cache.shape.dim(1)?;
    let block_size = k_cache.shape.dim(2)?;
    let gqa_ratio = num_q_heads / num_kv_heads;
    let mask_words = tree_mask.shape.dim(1)?;

    let q_bytes = cpu_bytes(q)?;
    let kc_bytes = cpu_bytes(k_cache)?;
    let vc_bytes = cpu_bytes(v_cache)?;
    let bt = read_i32_slice(block_tables)?;
    let mask_u32: &[u32] = bytemuck::cast_slice(cpu_bytes(tree_mask)?);

    let q_dt = q.dtype;
    let kc_dt = k_cache.dtype;
    let vc_dt = v_cache.dtype;
    let out_dt = out.dtype;
    let (k_scale, v_scale) = kv_scale.unwrap_or((1.0, 1.0));
    let out_bytes = cpu_bytes_mut(out)?;
    let head_bytes = head_dim * out_dt.size_bytes();

    let kv_start = sliding_window.map_or(0, |sw| prefix_len.saturating_sub(sw));
    out_bytes
        .par_chunks_mut(head_bytes)
        .enumerate()
        .for_each(|(idx, dst)| {
            let qi = idx / num_q_heads;
            let qh = idx % num_q_heads;
            let kvh = qh / gqa_ratio;
            let q_base = (qi * num_q_heads + qh) * head_dim;
            let m_row = &mask_u32[qi * mask_words..(qi + 1) * mask_words];

            let mut max_logit = f32::NEG_INFINITY;
            let mut exp_sum = 0.0f32;
            let mut acc = vec![0.0f32; head_dim];

            let mut step_kv = |kv_pos: usize| {
                let phys_block = bt[kv_pos / block_size] as usize;
                let block_off = kv_pos % block_size;
                let kv_base =
                    ((phys_block * num_kv_heads + kvh) * block_size + block_off) * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += read_f32_elem(q_bytes, q_base + d, q_dt)
                        * read_f32_elem(kc_bytes, kv_base + d, kc_dt);
                }
                let mut logit = dot * scale * k_scale;
                if let Some(cap) = logit_softcap {
                    if cap > 0.0 {
                        logit = cap * (logit / cap).tanh();
                    }
                }
                let nm = max_logit.max(logit);
                let resc = if max_logit.is_finite() {
                    (max_logit - nm).exp()
                } else {
                    0.0
                };
                let p = (logit - nm).exp();
                exp_sum = exp_sum * resc + p;
                for d in 0..head_dim {
                    let vv = read_f32_elem(vc_bytes, kv_base + d, vc_dt) * v_scale;
                    acc[d] = acc[d] * resc + p * vv;
                }
                max_logit = nm;
            };

            for p in kv_start..prefix_len {
                step_kv(p);
            }
            for j in 0..n_tree {
                if ((m_row[j >> 5] >> (j & 31)) & 1) != 0 {
                    step_kv(prefix_len + j);
                }
            }

            let inv = if exp_sum > 0.0 { 1.0 / exp_sum } else { 0.0 };
            for d in 0..head_dim {
                write_f32_elem(dst, d, out_dt, acc[d] * inv);
            }
        });
    Ok(())
}

pub fn compact_kv_slots(
    k_caches: &mut [Tensor],
    v_caches: &mut [Tensor],
    src_slots: &[i32],
    dst_slots: &[i32],
) -> Result<()> {
    if src_slots.len() != dst_slots.len() {
        return Err(RinferError::InvalidArgument(
            "compact_kv_slots src/dst len mismatch".into(),
        ));
    }
    if src_slots.is_empty() {
        return Ok(());
    }
    let compact_one = |cache: &mut Tensor| -> Result<()> {
        let num_blocks = cache.shape.dim(0)?;
        let num_kv_heads = cache.shape.dim(1)?;
        let block_size = cache.shape.dim(2)?;
        let head_dim = cache.shape.dim(3)?;
        let elem_b = cache.dtype.size_bytes();
        let row_bytes = head_dim * elem_b;
        let max_blk = src_slots
            .iter()
            .chain(dst_slots.iter())
            .filter(|&&s| s >= 0)
            .map(|&s| (s as usize) / block_size)
            .max()
            .unwrap_or(0);
        if max_blk >= num_blocks {
            // Skip placeholder v_cache `[1, 1, 1, 1]` on MLA layers
            return Ok(());
        }
        let n = src_slots.len();
        let mut staged = vec![0u8; n * num_kv_heads * row_bytes];
        let bytes = cpu_bytes_mut(cache)?;
        for (i, &ss) in src_slots.iter().enumerate() {
            if ss < 0 || dst_slots[i] < 0 || ss == dst_slots[i] {
                continue;
            }
            let sb = (ss as usize) / block_size;
            let so = (ss as usize) % block_size;
            for h in 0..num_kv_heads {
                let s_off = ((sb * num_kv_heads + h) * block_size + so) * row_bytes;
                let t_off = (i * num_kv_heads + h) * row_bytes;
                staged[t_off..t_off + row_bytes].copy_from_slice(&bytes[s_off..s_off + row_bytes]);
            }
        }
        for (i, &ds) in dst_slots.iter().enumerate() {
            let ss = src_slots[i];
            if ss < 0 || ds < 0 || ss == ds {
                continue;
            }
            let db = (ds as usize) / block_size;
            let doff = (ds as usize) % block_size;
            for h in 0..num_kv_heads {
                let d_off = ((db * num_kv_heads + h) * block_size + doff) * row_bytes;
                let t_off = (i * num_kv_heads + h) * row_bytes;
                bytes[d_off..d_off + row_bytes].copy_from_slice(&staged[t_off..t_off + row_bytes]);
            }
        }
        Ok(())
    };
    for kc in k_caches.iter_mut() {
        compact_one(kc)?;
    }
    for vc in v_caches.iter_mut() {
        compact_one(vc)?;
    }
    Ok(())
}

// ============================================================================
// TurboQuant3 (~3-bit WHT + 2-bit Lloyd-Max + 1-bit QJL K, 3-bit Lloyd-Max V)
// ============================================================================
const TQ3_C2: [f32; 4] = [-1.5104176, -0.4527800, 0.4527800, 1.5104176];
const TQ3_T2: [f32; 3] = [-0.9815988, 0.0, 0.9815988];
const TQ3_C3: [f32; 8] = [
    -2.1519927, -1.3439093, -0.7560052, -0.2450942, 0.2450942, 0.7560052, 1.3439093, 2.1519927,
];
const TQ3_T3: [f32; 7] = [
    -1.7479510, -1.0499573, -0.5005497, 0.0, 0.5005497, 1.0499573, 1.7479510,
];
const TQ3_QJL_COEFF: f32 = 1.253314137; // sqrt(pi / 2)

#[inline]
fn tq3_sign(seed: u32, d: usize) -> f32 {
    let x = seed ^ (d as u32);
    let mut h = x.wrapping_mul(0x9E37_79B1);
    h = (h >> 15) ^ x.wrapping_mul(0x85EB_CA77);
    if (h & 1) != 0 { -1.0 } else { 1.0 }
}

fn wht_inplace(buf: &mut [f32]) {
    let n = buf.len();
    let mut len = 1usize;
    while len < n {
        let step = len << 1;
        for base in (0..n).step_by(step) {
            for off in 0..len {
                let a = buf[base + off];
                let b = buf[base + off + len];
                buf[base + off] = a + b;
                buf[base + off + len] = a - b;
            }
        }
        len = step;
    }
    let inv_sqrt_n = 1.0f32 / (n as f32).sqrt();
    for v in buf.iter_mut() {
        *v *= inv_sqrt_n;
    }
}

#[inline]
fn rht_forward(buf: &mut [f32], seed: u32) {
    for (d, v) in buf.iter_mut().enumerate() {
        *v *= tq3_sign(seed, d);
    }
    wht_inplace(buf);
}

#[inline]
fn rht_inverse(buf: &mut [f32], seed: u32) {
    wht_inplace(buf);
    for (d, v) in buf.iter_mut().enumerate() {
        *v *= tq3_sign(seed, d);
    }
}

#[inline]
fn quant_c2(x_scaled: f32) -> u8 {
    if x_scaled < TQ3_T2[0] {
        0
    } else if x_scaled < TQ3_T2[1] {
        1
    } else if x_scaled < TQ3_T2[2] {
        2
    } else {
        3
    }
}

#[inline]
fn quant_c3(x_scaled: f32) -> u8 {
    let mut idx = 0u8;
    for &t in &TQ3_T3 {
        if x_scaled >= t {
            idx += 1;
        }
    }
    idx
}

pub fn reshape_and_cache_tq3(
    k: &Tensor,
    v: &Tensor,
    k_cache: &mut Tensor,
    v_cache: &mut Tensor,
    slot_mapping: &Tensor,
    head_dim: usize,
) -> Result<()> {
    if !tq3_supported_head_dim(head_dim) {
        return Err(RinferError::InvalidArgument(format!(
            "TurboQuant3 requires power-of-2 head_dim in [16, 256], got {head_dim}"
        )));
    }
    let num_tokens = k.shape.dim(0)?;
    let num_kv_heads = k.shape.dim(1)?;
    let block_size = k_cache.shape.dim(2)?;
    let k_row_bytes = tq3_k_row_bytes(head_dim);
    let v_row_bytes = tq3_v_row_bytes(head_dim);
    let sqrt_d = (head_dim as f32).sqrt();
    let inv_sqrt_d = 1.0f32 / sqrt_d;

    let k_bytes = cpu_bytes(k)?;
    let v_bytes = cpu_bytes(v)?;
    let k_dt = k.dtype;
    let v_dt = v.dtype;
    let slots: &[i32] = bytemuck::cast_slice(cpu_bytes(slot_mapping)?);
    let kc_mut = cpu_bytes_mut(k_cache)?;
    let vc_mut = cpu_bytes_mut(v_cache)?;

    let mut u = vec![0.0f32; head_dim];
    let mut r = vec![0.0f32; head_dim];
    let d4 = head_dim / 4;
    let d8 = head_dim / 8;

    for (t, &slot) in slots.iter().enumerate().take(num_tokens) {
        if slot < 0 {
            continue;
        }
        let blk = (slot as usize) / block_size;
        let off = (slot as usize) % block_size;
        for h in 0..num_kv_heads {
            let src_base = (t * num_kv_heads + h) * head_dim;
            let k_dst_off = ((blk * num_kv_heads + h) * block_size + off) * k_row_bytes;
            let v_dst_off = ((blk * num_kv_heads + h) * block_size + off) * v_row_bytes;

            // 1) Quantize K row
            let mut k_norm_sq = 0.0f32;
            for d in 0..head_dim {
                let x = read_f32_elem(k_bytes, src_base + d, k_dt);
                u[d] = x;
                k_norm_sq += x * x;
            }
            let k_norm = k_norm_sq.sqrt();
            let kr = &mut kc_mut[k_dst_off..k_dst_off + k_row_bytes];
            kr.fill(0);
            if k_norm > 1e-8 {
                let inv_kn = 1.0 / k_norm;
                for v_u in &mut u {
                    *v_u *= inv_kn;
                }
                rht_forward(&mut u, TQ3_SEED_K);
                let mut res_sq = 0.0f32;
                for d in 0..head_dim {
                    let q2 = quant_c2(u[d] * sqrt_d);
                    kr[d >> 2] |= q2 << ((d & 3) * 2);
                    let diff = u[d] - TQ3_C2[q2 as usize] * inv_sqrt_d;
                    r[d] = diff;
                    res_sq += diff * diff;
                }
                let res_norm = res_sq.sqrt();
                rht_forward(&mut r, TQ3_SEED_QJL);
                for (d, &zv) in r.iter().enumerate() {
                    if zv >= 0.0 {
                        kr[d4 + (d >> 3)] |= 1u8 << (d & 7);
                    }
                }
                kr[d4 + d8..d4 + d8 + 4].copy_from_slice(&k_norm.to_le_bytes());
                kr[d4 + d8 + 4..d4 + d8 + 8].copy_from_slice(&res_norm.to_le_bytes());
            }

            // 2) Quantize V row
            let mut v_norm_sq = 0.0f32;
            for d in 0..head_dim {
                let x = read_f32_elem(v_bytes, src_base + d, v_dt);
                u[d] = x;
                v_norm_sq += x * x;
            }
            let v_norm = v_norm_sq.sqrt();
            let vr = &mut vc_mut[v_dst_off..v_dst_off + v_row_bytes];
            vr.fill(0);
            if v_norm > 1e-8 {
                let inv_vn = 1.0 / v_norm;
                for v_u in &mut u {
                    *v_u *= inv_vn;
                }
                rht_forward(&mut u, TQ3_SEED_V);
                for g in 0..d8 {
                    let mut word24 = 0u32;
                    for j in 0..8 {
                        let q3 = quant_c3(u[g * 8 + j] * sqrt_d) as u32;
                        word24 |= q3 << (3 * j);
                    }
                    vr[g * 3] = (word24 & 0xFF) as u8;
                    vr[g * 3 + 1] = ((word24 >> 8) & 0xFF) as u8;
                    vr[g * 3 + 2] = ((word24 >> 16) & 0xFF) as u8;
                }
                vr[d8 * 3..d8 * 3 + 4].copy_from_slice(&v_norm.to_le_bytes());
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn attend_over_tq3_paged_kv(
    q_vec: &[f32],
    kc_bytes: &[u8],
    vc_bytes: &[u8],
    num_kv_heads: usize,
    kvh: usize,
    block_size: usize,
    head_dim: usize,
    seq_bt: &[i32],
    kv_start: usize,
    kv_end: usize,
    scale: f32,
    logit_softcap: Option<f32>,
    out_acc: &mut [f32],
) {
    let k_row_bytes = tq3_k_row_bytes(head_dim);
    let v_row_bytes = tq3_v_row_bytes(head_dim);
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let d4 = head_dim / 4;
    let d8 = head_dim / 8;

    let mut q_rot = q_vec.to_vec();
    rht_forward(&mut q_rot, TQ3_SEED_K);
    let mut q_qjl = q_rot.clone();
    rht_forward(&mut q_qjl, TQ3_SEED_QJL);

    let mut max_logit = f32::NEG_INFINITY;
    let mut exp_sum = 0.0f32;
    let mut acc_rot = vec![0.0f32; head_dim];

    for kv_pos in kv_start..kv_end {
        let phys_blk = seq_bt[kv_pos / block_size] as usize;
        let blk_off = kv_pos % block_size;
        let slot_base = (phys_blk * num_kv_heads + kvh) * block_size + blk_off;
        let kr = &kc_bytes[slot_base * k_row_bytes..(slot_base + 1) * k_row_bytes];
        let vr = &vc_bytes[slot_base * v_row_bytes..(slot_base + 1) * v_row_bytes];

        let k_norm = f32::from_le_bytes([kr[d4 + d8], kr[d4 + d8 + 1], kr[d4 + d8 + 2], kr[d4 + d8 + 3]]);
        let res_norm =
            f32::from_le_bytes([kr[d4 + d8 + 4], kr[d4 + d8 + 5], kr[d4 + d8 + 6], kr[d4 + d8 + 7]]);
        let v_norm = f32::from_le_bytes([vr[d8 * 3], vr[d8 * 3 + 1], vr[d8 * 3 + 2], vr[d8 * 3 + 3]]);

        let mut dot_mse = 0.0f32;
        let mut dot_qjl = 0.0f32;
        if k_norm > 0.0 {
            for d in 0..head_dim {
                let q2 = ((kr[d >> 2] >> ((d & 3) * 2)) & 3) as usize;
                dot_mse += q_rot[d] * (TQ3_C2[q2] * inv_sqrt_d);
                let b = (kr[d4 + (d >> 3)] >> (d & 7)) & 1;
                let sgn = if b != 0 { 1.0f32 } else { -1.0f32 };
                dot_qjl += q_qjl[d] * sgn;
            }
        }
        let raw_dot = k_norm * (dot_mse + TQ3_QJL_COEFF * inv_sqrt_d * res_norm * dot_qjl);
        let mut logit = raw_dot * scale;
        if let Some(cap) = logit_softcap {
            if cap > 0.0 {
                logit = cap * (logit / cap).tanh();
            }
        }

        let new_max = max_logit.max(logit);
        let resc = if max_logit.is_finite() {
            (max_logit - new_max).exp()
        } else {
            0.0
        };
        let prob = (logit - new_max).exp();
        exp_sum = exp_sum * resc + prob;
        let pv = prob * v_norm * inv_sqrt_d;
        for g in 0..d8 {
            let w24 = (vr[g * 3] as u32)
                | ((vr[g * 3 + 1] as u32) << 8)
                | ((vr[g * 3 + 2] as u32) << 16);
            for j in 0..8 {
                let q3 = ((w24 >> (3 * j)) & 7) as usize;
                let d = g * 8 + j;
                acc_rot[d] = acc_rot[d] * resc + pv * TQ3_C3[q3];
            }
        }
        max_logit = new_max;
    }

    if exp_sum > 0.0 {
        let inv = 1.0 / exp_sum;
        for v in &mut acc_rot {
            *v *= inv;
        }
        rht_inverse(&mut acc_rot, TQ3_SEED_V);
        out_acc.copy_from_slice(&acc_rot);
    } else {
        out_acc.fill(0.0);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn paged_attention_tq3_decode(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    block_tables: &Tensor,
    context_lens: &Tensor,
    head_dim: usize,
    scale: f32,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    out: &mut Tensor,
) -> Result<()> {
    let num_seqs = q.shape.dim(0)?;
    let num_q_heads = q.shape.dim(1)?;
    let num_kv_heads = k_cache.shape.dim(1)?;
    let block_size = k_cache.shape.dim(2)?;
    let max_num_blocks = block_tables.shape.dim(1)?;
    let gqa_ratio = num_q_heads / num_kv_heads;

    let q_bytes = cpu_bytes(q)?;
    let kc_bytes = cpu_bytes(k_cache)?;
    let vc_bytes = cpu_bytes(v_cache)?;
    let bt: &[i32] = bytemuck::cast_slice(cpu_bytes(block_tables)?);
    let ctx_lens: &[i32] = bytemuck::cast_slice(cpu_bytes(context_lens)?);
    let q_dt = q.dtype;
    let out_dt = out.dtype;
    let out_bytes = cpu_bytes_mut(out)?;
    let head_out_bytes = head_dim * out_dt.size_bytes();

    out_bytes
        .par_chunks_mut(head_out_bytes)
        .enumerate()
        .for_each(|(idx, dst)| {
            let seq = idx / num_q_heads;
            if seq >= num_seqs {
                return;
            }
            let qh = idx % num_q_heads;
            let kvh = qh / gqa_ratio;
            let ctx_len = ctx_lens[seq].max(0) as usize;
            let kv_start = match sliding_window {
                Some(w) if ctx_len > w => ctx_len - w,
                _ => 0,
            };
            let q_base = (seq * num_q_heads + qh) * head_dim;
            let q_vec: Vec<f32> = (0..head_dim).map(|d| read_f32_elem(q_bytes, q_base + d, q_dt)).collect();
            let seq_bt = &bt[seq * max_num_blocks..(seq + 1) * max_num_blocks];
            let mut acc = vec![0.0f32; head_dim];
            attend_over_tq3_paged_kv(
                &q_vec, kc_bytes, vc_bytes, num_kv_heads, kvh, block_size, head_dim, seq_bt,
                kv_start, ctx_len, scale, logit_softcap, &mut acc,
            );
            for d in 0..head_dim {
                write_f32_elem(dst, d, out_dt, acc[d]);
            }
        });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn paged_attention_tq3_prefill(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    block_tables: &Tensor,
    query_start_loc: &Tensor,
    seq_lens: &Tensor,
    head_dim: usize,
    scale: f32,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    out: &mut Tensor,
) -> Result<()> {
    let total_q = q.shape.dim(0)?;
    let num_q_heads = q.shape.dim(1)?;
    let num_kv_heads = k_cache.shape.dim(1)?;
    let block_size = k_cache.shape.dim(2)?;
    let max_num_blocks = block_tables.shape.dim(1)?;
    let num_seqs = seq_lens.numel();
    let gqa_ratio = num_q_heads / num_kv_heads;

    let q_bytes = cpu_bytes(q)?;
    let kc_bytes = cpu_bytes(k_cache)?;
    let vc_bytes = cpu_bytes(v_cache)?;
    let bt: &[i32] = bytemuck::cast_slice(cpu_bytes(block_tables)?);
    let q_starts: &[i32] = bytemuck::cast_slice(cpu_bytes(query_start_loc)?);
    let s_lens: &[i32] = bytemuck::cast_slice(cpu_bytes(seq_lens)?);
    let q_dt = q.dtype;
    let out_dt = out.dtype;

    let mut tok_meta = vec![(0usize, 0usize); total_q];
    for seq in 0..num_seqs {
        let q0 = q_starts[seq].max(0) as usize;
        let q1 = q_starts[seq + 1].max(0) as usize;
        let q_len = q1.saturating_sub(q0);
        let total_ctx = s_lens[seq].max(0) as usize;
        let prefix_len = total_ctx.saturating_sub(q_len);
        for off in 0..q_len {
            tok_meta[q0 + off] = (seq, prefix_len + off);
        }
    }

    let out_bytes = cpu_bytes_mut(out)?;
    let head_out_bytes = head_dim * out_dt.size_bytes();

    out_bytes
        .par_chunks_mut(head_out_bytes)
        .enumerate()
        .for_each(|(idx, dst)| {
            let tok = idx / num_q_heads;
            let qh = idx % num_q_heads;
            let kvh = qh / gqa_ratio;
            let (seq, q_pos) = tok_meta[tok];
            let kv_end = q_pos + 1;
            let kv_start = match sliding_window {
                Some(w) if kv_end > w => kv_end - w,
                _ => 0,
            };
            let q_base = (tok * num_q_heads + qh) * head_dim;
            let q_vec: Vec<f32> = (0..head_dim).map(|d| read_f32_elem(q_bytes, q_base + d, q_dt)).collect();
            let seq_bt = &bt[seq * max_num_blocks..(seq + 1) * max_num_blocks];
            let mut acc = vec![0.0f32; head_dim];
            attend_over_tq3_paged_kv(
                &q_vec, kc_bytes, vc_bytes, num_kv_heads, kvh, block_size, head_dim, seq_bt,
                kv_start, kv_end, scale, logit_softcap, &mut acc,
            );
            for d in 0..head_dim {
                write_f32_elem(dst, d, out_dt, acc[d]);
            }
        });
    Ok(())
}

// ============================================================================
// FlashInfer Cascade Attention (Stage 1 Prefix + Stage 2 Suffix Merge)
// ============================================================================
#[allow(clippy::too_many_arguments)]
fn partial_attend_with_lse(
    q_vec: &[f32],
    kc_bytes: &[u8],
    vc_bytes: &[u8],
    kc_dt: rinfer_core::DType,
    vc_dt: rinfer_core::DType,
    num_kv_heads: usize,
    kvh: usize,
    block_size: usize,
    head_dim: usize,
    seq_bt: &[i32],
    kv_start: usize,
    kv_end: usize,
    scale: f32,
    logit_softcap: Option<f32>,
    k_scale: f32,
    v_scale: f32,
    out_acc: &mut [f32],
) -> f32 {
    if kv_start >= kv_end {
        out_acc.fill(0.0);
        return -1e38f32;
    }
    let mut max_logit = f32::NEG_INFINITY;
    let mut exp_sum = 0.0f32;
    out_acc.fill(0.0);
    for kv_pos in kv_start..kv_end {
        let phys_blk = seq_bt[kv_pos / block_size] as usize;
        let blk_off = kv_pos % block_size;
        let kv_base = ((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim;
        let mut dot = 0.0f32;
        for d in 0..head_dim {
            dot += q_vec[d] * read_f32_elem(kc_bytes, kv_base + d, kc_dt);
        }
        let mut logit = dot * scale * k_scale;
        if let Some(cap) = logit_softcap {
            if cap > 0.0 {
                logit = cap * (logit / cap).tanh();
            }
        }
        let new_max = max_logit.max(logit);
        let resc = if max_logit.is_finite() {
            (max_logit - new_max).exp()
        } else {
            0.0
        };
        let prob = (logit - new_max).exp();
        exp_sum = exp_sum * resc + prob;
        for d in 0..head_dim {
            let vv = read_f32_elem(vc_bytes, kv_base + d, vc_dt) * v_scale;
            out_acc[d] = out_acc[d] * resc + prob * vv;
        }
        max_logit = new_max;
    }
    if exp_sum > 0.0 {
        let inv = 1.0 / exp_sum;
        for v in out_acc.iter_mut() {
            *v *= inv;
        }
        max_logit + exp_sum.ln()
    } else {
        out_acc.fill(0.0);
        -1e38f32
    }
}

#[allow(clippy::too_many_arguments)]
pub fn paged_attention_cascade_prefix(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    shared_block_table: &Tensor,
    prefix_len: usize,
    scale: f32,
    logit_softcap: Option<f32>,
    kv_scale: Option<(f32, f32)>,
    prefix_out: &mut Tensor,
    prefix_lse: &mut Tensor,
) -> Result<()> {
    let num_seqs = q.shape.dim(0)?;
    let num_q_heads = q.shape.dim(1)?;
    let head_dim = q.shape.dim(2)?;
    let num_kv_heads = k_cache.shape.dim(1)?;
    let block_size = k_cache.shape.dim(2)?;
    let gqa_ratio = num_q_heads / num_kv_heads;
    let (k_scale, v_scale) = kv_scale.unwrap_or((1.0, 1.0));

    let q_bytes = cpu_bytes(q)?;
    let kc_bytes = cpu_bytes(k_cache)?;
    let vc_bytes = cpu_bytes(v_cache)?;
    let shared_bt: &[i32] = bytemuck::cast_slice(cpu_bytes(shared_block_table)?);
    let q_dt = q.dtype;
    let kc_dt = k_cache.dtype;
    let vc_dt = v_cache.dtype;

    let out_f32: &mut [f32] = bytemuck::cast_slice_mut(cpu_bytes_mut(prefix_out)?);
    let lse_f32: &mut [f32] = bytemuck::cast_slice_mut(cpu_bytes_mut(prefix_lse)?);

    out_f32
        .par_chunks_mut(head_dim)
        .zip(lse_f32.par_iter_mut())
        .enumerate()
        .for_each(|(idx, (dst, dst_lse))| {
            let seq = idx / num_q_heads;
            if seq >= num_seqs {
                return;
            }
            let qh = idx % num_q_heads;
            let kvh = qh / gqa_ratio;
            let q_base = (seq * num_q_heads + qh) * head_dim;
            let q_vec: Vec<f32> = (0..head_dim).map(|d| read_f32_elem(q_bytes, q_base + d, q_dt)).collect();
            *dst_lse = partial_attend_with_lse(
                &q_vec, kc_bytes, vc_bytes, kc_dt, vc_dt, num_kv_heads, kvh, block_size, head_dim,
                shared_bt, 0, prefix_len, scale, logit_softcap, k_scale, v_scale, dst,
            );
        });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn paged_attention_cascade_suffix_merge(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    block_tables: &Tensor,
    context_lens: &Tensor,
    prefix_len: usize,
    prefix_out: &Tensor,
    prefix_lse: &Tensor,
    scale: f32,
    logit_softcap: Option<f32>,
    kv_scale: Option<(f32, f32)>,
    out: &mut Tensor,
) -> Result<()> {
    let num_seqs = q.shape.dim(0)?;
    let num_q_heads = q.shape.dim(1)?;
    let head_dim = q.shape.dim(2)?;
    let num_kv_heads = k_cache.shape.dim(1)?;
    let block_size = k_cache.shape.dim(2)?;
    let max_num_blocks = block_tables.shape.dim(1)?;
    let gqa_ratio = num_q_heads / num_kv_heads;
    let (k_scale, v_scale) = kv_scale.unwrap_or((1.0, 1.0));

    let q_bytes = cpu_bytes(q)?;
    let kc_bytes = cpu_bytes(k_cache)?;
    let vc_bytes = cpu_bytes(v_cache)?;
    let bt: &[i32] = bytemuck::cast_slice(cpu_bytes(block_tables)?);
    let ctx_lens: &[i32] = bytemuck::cast_slice(cpu_bytes(context_lens)?);
    let po_f32: &[f32] = bytemuck::cast_slice(cpu_bytes(prefix_out)?);
    let pl_f32: &[f32] = bytemuck::cast_slice(cpu_bytes(prefix_lse)?);
    let q_dt = q.dtype;
    let kc_dt = k_cache.dtype;
    let vc_dt = v_cache.dtype;
    let out_dt = out.dtype;
    let out_bytes = cpu_bytes_mut(out)?;
    let head_out_bytes = head_dim * out_dt.size_bytes();

    out_bytes
        .par_chunks_mut(head_out_bytes)
        .enumerate()
        .for_each(|(idx, dst)| {
            let seq = idx / num_q_heads;
            if seq >= num_seqs {
                return;
            }
            let qh = idx % num_q_heads;
            let kvh = qh / gqa_ratio;
            let ctx_len = ctx_lens[seq].max(0) as usize;
            let kv_start = prefix_len.min(ctx_len);
            let q_base = (seq * num_q_heads + qh) * head_dim;
            let q_vec: Vec<f32> = (0..head_dim).map(|d| read_f32_elem(q_bytes, q_base + d, q_dt)).collect();
            let seq_bt = &bt[seq * max_num_blocks..(seq + 1) * max_num_blocks];

            let mut suf_acc = vec![0.0f32; head_dim];
            let lse_s = partial_attend_with_lse(
                &q_vec, kc_bytes, vc_bytes, kc_dt, vc_dt, num_kv_heads, kvh, block_size, head_dim,
                seq_bt, kv_start, ctx_len, scale, logit_softcap, k_scale, v_scale, &mut suf_acc,
            );
            let lse_p = if prefix_len > 0 { pl_f32[idx] } else { -1e38f32 };
            let p_row = &po_f32[idx * head_dim..(idx + 1) * head_dim];

            if lse_p > -1e37f32 && lse_s > -1e37f32 {
                let m = lse_p.max(lse_s);
                let wp = (lse_p - m).exp();
                let ws = (lse_s - m).exp();
                let inv = 1.0 / (wp + ws);
                for d in 0..head_dim {
                    write_f32_elem(dst, d, out_dt, (wp * p_row[d] + ws * suf_acc[d]) * inv);
                }
            } else if lse_p > -1e37f32 {
                for d in 0..head_dim {
                    write_f32_elem(dst, d, out_dt, p_row[d]);
                }
            } else if lse_s > -1e37f32 {
                for d in 0..head_dim {
                    write_f32_elem(dst, d, out_dt, suf_acc[d]);
                }
            } else {
                for d in 0..head_dim {
                    write_f32_elem(dst, d, out_dt, 0.0);
                }
            }
        });
    Ok(())
}
