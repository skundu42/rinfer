use crate::allocator::{cpu_bytes, cpu_bytes_mut, cpu_raw_buf};
use crate::ops::read_id;
use half::{bf16, f16};
use rayon::prelude::*;
use rinfer_core::{
    e4m3_to_f32, read_f32_elem, write_f32_elem, DType, QuantizedTensor, Result, RinferError,
    Tensor,
};

fn load_a_f32(a: &Tensor, m: usize, k: usize) -> Result<Vec<f32>> {
    let bytes = cpu_bytes(a)?;
    let mut out = vec![0.0f32; m * k];
    for i in 0..(m * k) {
        out[i] = read_f32_elem(bytes, i, a.dtype);
    }
    Ok(out)
}

fn store_out_f32(out: &mut Tensor, data: &[f32]) -> Result<()> {
    let dt = out.dtype;
    let bytes = cpu_bytes_mut(out)?;
    for (i, &v) in data.iter().enumerate() {
        write_f32_elem(bytes, i, dt, v);
    }
    Ok(())
}

/// Unpacks GGUF Q4_K 6-bit scale & min at sub-block index `j` (`0..8`) from 12-byte `scales`.
#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        let mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, mn)
    }
}

/// AutoAWQ nibble unpack shift order for col `0..8` inside a `u32`:
/// AutoAWQ packs columns `[0, 2, 4, 6, 1, 3, 5, 7]` into nibbles `[0..8]`.
/// Therefore column `j` in `0..8` lives at nibble index:
/// col 0 -> nibble 0, col 1 -> nibble 4, col 2 -> nibble 1, col 3 -> nibble 5,
/// col 4 -> nibble 2, col 5 -> nibble 6, col 6 -> nibble 3, col 7 -> nibble 7.
pub const AWQ_COL_TO_NIBBLE: [u32; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

pub fn quant_matmul(a: &Tensor, w: &QuantizedTensor, out: &mut Tensor) -> Result<()> {
    if a.shape.rank() != 2 || out.shape.rank() != 2 {
        return Err(RinferError::ShapeMismatch(
            "quant_matmul expects 2D tensors".into(),
        ));
    }
    let m = a.shape.dim(0)?;
    let k = a.shape.dim(1)?;
    let (n, wk) = w.dims();
    if k != wk || out.shape.dim(0)? != m || out.shape.dim(1)? != n {
        return Err(RinferError::ShapeMismatch(format!(
            "quant_matmul mismatch: a=[{m},{k}], w=[{n},{wk}], out={}",
            out.shape
        )));
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }

    let a_f32 = load_a_f32(a, m, k)?;
    let mut c_f32 = vec![0.0f32; m * n];

    match w {
        QuantizedTensor::GgufQ4_0 { data, .. } => {
            if k % 32 != 0 {
                return Err(RinferError::ShapeMismatch("Q4_0 requires K % 32 == 0".into()));
            }
            let raw = cpu_raw_buf(data)?.as_slice();
            let nb = k / 32;
            let row_bytes = nb * 18;
            for mi in 0..m {
                let a_row = &a_f32[mi * k..(mi + 1) * k];
                let c_row = &mut c_f32[mi * n..(mi + 1) * n];
                c_row.par_iter_mut().enumerate().for_each(|(ni, dst)| {
                    let row_ptr = &raw[ni * row_bytes..(ni + 1) * row_bytes];
                    let mut sum = 0.0f32;
                    for b in 0..nb {
                        let blk = &row_ptr[b * 18..(b + 1) * 18];
                        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                        let qs = &blk[2..18];
                        let base = b * 32;
                        let mut bsum = 0.0f32;
                        for l in 0..16 {
                            let byte = qs[l];
                            let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                            let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
                            bsum += a_row[base + l] * q0 + a_row[base + 16 + l] * q1;
                        }
                        sum += d * bsum;
                    }
                    *dst = sum;
                });
            }
        }
        QuantizedTensor::GgufQ4K { data, .. } => {
            if k % 256 != 0 {
                return Err(RinferError::ShapeMismatch("Q4_K requires K % 256 == 0".into()));
            }
            let raw = cpu_raw_buf(data)?.as_slice();
            let nb = k / 256;
            let row_bytes = nb * 144;
            for mi in 0..m {
                let a_row = &a_f32[mi * k..(mi + 1) * k];
                let c_row = &mut c_f32[mi * n..(mi + 1) * n];
                c_row.par_iter_mut().enumerate().for_each(|(ni, dst)| {
                    let row_ptr = &raw[ni * row_bytes..(ni + 1) * row_bytes];
                    let mut sum = 0.0f32;
                    for b in 0..nb {
                        let blk = &row_ptr[b * 144..(b + 1) * 144];
                        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                        let scales = &blk[4..16];
                        let qs = &blk[16..144];
                        let base = b * 256;
                        for chunk in 0..4 {
                            let is = chunk * 2;
                            let (sc1, m1) = get_scale_min_k4(is, scales);
                            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                            let d1 = d * sc1 as f32;
                            let min1 = dmin * m1 as f32;
                            let d2 = d * sc2 as f32;
                            let min2 = dmin * m2 as f32;
                            let q_chunk = &qs[chunk * 32..(chunk + 1) * 32];
                            let a_off = base + chunk * 64;
                            for l in 0..32 {
                                let q = q_chunk[l];
                                let v0 = d1 * ((q & 0x0F) as f32) - min1;
                                let v1 = d2 * ((q >> 4) as f32) - min2;
                                sum += a_row[a_off + l] * v0 + a_row[a_off + 32 + l] * v1;
                            }
                        }
                    }
                    *dst = sum;
                });
            }
        }
        QuantizedTensor::GgufQ6K { data, .. } => {
            if k % 256 != 0 {
                return Err(RinferError::ShapeMismatch("Q6_K requires K % 256 == 0".into()));
            }
            let raw = cpu_raw_buf(data)?.as_slice();
            let nb = k / 256;
            let row_bytes = nb * 210;
            for mi in 0..m {
                let a_row = &a_f32[mi * k..(mi + 1) * k];
                let c_row = &mut c_f32[mi * n..(mi + 1) * n];
                c_row.par_iter_mut().enumerate().for_each(|(ni, dst)| {
                    let row_ptr = &raw[ni * row_bytes..(ni + 1) * row_bytes];
                    let mut sum = 0.0f32;
                    for b in 0..nb {
                        let blk = &row_ptr[b * 210..(b + 1) * 210];
                        let ql = &blk[0..128];
                        let qh = &blk[128..192];
                        let scales = &blk[192..208];
                        let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                        let base = b * 256;
                        for h in 0..2 {
                            let ql_h = &ql[h * 64..(h + 1) * 64];
                            let qh_h = &qh[h * 32..(h + 1) * 32];
                            let sc_h = &scales[h * 8..(h + 1) * 8];
                            let a_h = &a_row[base + h * 128..base + (h + 1) * 128];
                            for l in 0..32 {
                                let is = l / 16;
                                let q_lo0 = ql_h[l];
                                let q_lo1 = ql_h[l + 32];
                                let q_hi = qh_h[l];
                                let q1 = (((q_lo0 & 0xF) | ((q_hi & 3) << 4)) as i32) - 32;
                                let q2 = (((q_lo1 & 0xF) | (((q_hi >> 2) & 3) << 4)) as i32) - 32;
                                let q3 = (((q_lo0 >> 4) | (((q_hi >> 4) & 3) << 4)) as i32) - 32;
                                let q4 = (((q_lo1 >> 4) | (((q_hi >> 6) & 3) << 4)) as i32) - 32;
                                let s1 = (sc_h[is] as i8) as f32;
                                let s2 = (sc_h[is + 2] as i8) as f32;
                                let s3 = (sc_h[is + 4] as i8) as f32;
                                let s4 = (sc_h[is + 6] as i8) as f32;
                                sum += d
                                    * (s1 * (q1 as f32) * a_h[l]
                                        + s2 * (q2 as f32) * a_h[l + 32]
                                        + s3 * (q3 as f32) * a_h[l + 64]
                                        + s4 * (q4 as f32) * a_h[l + 96]);
                            }
                        }
                    }
                    *dst = sum;
                });
            }
        }
        QuantizedTensor::GgufQ8_0 { data, .. } => {
            if k % 32 != 0 {
                return Err(RinferError::ShapeMismatch("Q8_0 requires K % 32 == 0".into()));
            }
            let raw = cpu_raw_buf(data)?.as_slice();
            let nb = k / 32;
            let row_bytes = nb * 34;
            for mi in 0..m {
                let a_row = &a_f32[mi * k..(mi + 1) * k];
                let c_row = &mut c_f32[mi * n..(mi + 1) * n];
                c_row.par_iter_mut().enumerate().for_each(|(ni, dst)| {
                    let row_ptr = &raw[ni * row_bytes..(ni + 1) * row_bytes];
                    let mut sum = 0.0f32;
                    for b in 0..nb {
                        let blk = &row_ptr[b * 34..(b + 1) * 34];
                        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                        let qs = &blk[2..34];
                        let base = b * 32;
                        let mut bsum = 0.0f32;
                        for l in 0..32 {
                            let q = qs[l] as i8 as f32;
                            bsum += a_row[base + l] * q;
                        }
                        sum += d * bsum;
                    }
                    *dst = sum;
                });
            }
        }
        QuantizedTensor::AwqInt4 {
            qweight,
            qzeros,
            scales,
            group_size,
            ..
        } => {
            // qweight: [K, N/8] U32, qzeros: [K/group_size, N/8] U32, scales: [K/group_size, N]
            let qw: &[u32] = bytemuck::cast_slice(cpu_bytes(qweight)?);
            let qz: &[u32] = bytemuck::cast_slice(cpu_bytes(qzeros)?);
            let sc_bytes = cpu_bytes(scales)?;
            let sc_dtype = scales.dtype;
            let n8 = n / 8;
            let gs = *group_size;

            for mi in 0..m {
                let a_row = &a_f32[mi * k..(mi + 1) * k];
                let c_row = &mut c_f32[mi * n..(mi + 1) * n];
                c_row.par_iter_mut().enumerate().for_each(|(ni, dst)| {
                    let pack_col = ni / 8;
                    let sub_col = ni % 8;
                    let shift = AWQ_COL_TO_NIBBLE[sub_col] * 4;
                    let mut sum = 0.0f32;
                    for ki in 0..k {
                        let g = ki / gs;
                        let w_val = ((qw[ki * n8 + pack_col] >> shift) & 0xF) as i32;
                        let z_val = ((qz[g * n8 + pack_col] >> shift) & 0xF) as i32;
                        let scale = read_f32_elem(sc_bytes, g * n + ni, sc_dtype);
                        sum += a_row[ki] * ((w_val - z_val) as f32 * scale);
                    }
                    *dst = sum;
                });
            }
        }
        QuantizedTensor::GptqInt4 {
            qweight,
            qzeros,
            scales,
            g_idx,
            group_size,
            ..
        } => {
            // qweight: [K/8, N] U32, qzeros: [K/group_size, N/8] U32 (+1 convention), scales: [K/group_size, N]
            let qw: &[u32] = bytemuck::cast_slice(cpu_bytes(qweight)?);
            let qz: &[u32] = bytemuck::cast_slice(cpu_bytes(qzeros)?);
            let sc_bytes = cpu_bytes(scales)?;
            let sc_dtype = scales.dtype;
            let g_idx_slice: Option<&[i32]> = match g_idx {
                Some(t) => Some(bytemuck::cast_slice(cpu_bytes(t)?)),
                None => None,
            };
            let n8 = n / 8;
            let gs = *group_size;

            for mi in 0..m {
                let a_row = &a_f32[mi * k..(mi + 1) * k];
                let c_row = &mut c_f32[mi * n..(mi + 1) * n];
                c_row.par_iter_mut().enumerate().for_each(|(ni, dst)| {
                    let pack_col = ni / 8;
                    let col_shift = (ni % 8) * 4;
                    let mut sum = 0.0f32;
                    for ki in 0..k {
                        let g = match g_idx_slice {
                            Some(gi) => gi[ki] as usize,
                            None => ki / gs,
                        };
                        let qw_word = qw[(ki / 8) * n + ni];
                        let w_val = ((qw_word >> ((ki % 8) * 4)) & 0xF) as i32;
                        let z_val = (((qz[g * n8 + pack_col] >> col_shift) & 0xF) as i32) + 1;
                        let scale = read_f32_elem(sc_bytes, g * n + ni, sc_dtype);
                        sum += a_row[ki] * ((w_val - z_val) as f32 * scale);
                    }
                    *dst = sum;
                });
            }
        }
        QuantizedTensor::Fp8E4M3 {
            weight,
            scale_inv,
            block_size,
            ..
        } => {
            let w_bytes = cpu_bytes(weight)?;
            let sc_bytes = cpu_bytes(scale_inv)?;
            let sc_dtype = scale_inv.dtype;
            let [br, bc] = *block_size;
            let num_sc_elems = scale_inv.numel();
            let sc_cols = if bc > 0 { k.div_ceil(bc) } else { 1 };

            for mi in 0..m {
                let a_row = &a_f32[mi * k..(mi + 1) * k];
                let c_row = &mut c_f32[mi * n..(mi + 1) * n];
                c_row.par_iter_mut().enumerate().for_each(|(ni, dst)| {
                    let w_row = &w_bytes[ni * k..(ni + 1) * k];
                    let mut sum = 0.0f32;
                    if br == 0 && bc == 0 {
                        let s = if num_sc_elems == 1 {
                            read_f32_elem(sc_bytes, 0, sc_dtype)
                        } else {
                            // per-output-channel scale [N]
                            read_f32_elem(sc_bytes, ni, sc_dtype)
                        };
                        for ki in 0..k {
                            sum += a_row[ki] * e4m3_to_f32(w_row[ki]);
                        }
                        sum *= s;
                    } else {
                        let r_blk = ni / br;
                        for (c_blk, chunk) in w_row.chunks(bc).enumerate() {
                            let s = read_f32_elem(sc_bytes, r_blk * sc_cols + c_blk, sc_dtype);
                            let base = c_blk * bc;
                            let mut bsum = 0.0f32;
                            for (off, &wb) in chunk.iter().enumerate() {
                                bsum += a_row[base + off] * e4m3_to_f32(wb);
                            }
                            sum += bsum * s;
                        }
                    }
                    *dst = sum;
                });
            }
        }
        QuantizedTensor::MxFp4 { blocks, scales, .. } => {
            let blk_bytes = cpu_bytes(blocks)?;
            let sc_bytes = cpu_bytes(scales)?;
            let nb = k / 32;
            let k2 = k / 2;
            for mi in 0..m {
                let a_row = &a_f32[mi * k..(mi + 1) * k];
                let c_row = &mut c_f32[mi * n..(mi + 1) * n];
                c_row.par_iter_mut().enumerate().for_each(|(ni, dst)| {
                    let row_blk = &blk_bytes[ni * k2..(ni + 1) * k2];
                    let row_sc = &sc_bytes[ni * nb..(ni + 1) * nb];
                    let mut sum = 0.0f32;
                    for b in 0..nb {
                        let s = rinfer_core::e8m0_to_f32(row_sc[b]);
                        let base_b = b * 16;
                        let base_k = b * 32;
                        let mut bsum = 0.0f32;
                        for l in 0..16 {
                            let byte = row_blk[base_b + l];
                            let w0 = rinfer_core::FP4_E2M1_LUT[(byte & 0x0F) as usize];
                            let w1 = rinfer_core::FP4_E2M1_LUT[((byte >> 4) & 0x0F) as usize];
                            bsum += a_row[base_k + l * 2] * w0 + a_row[base_k + l * 2 + 1] * w1;
                        }
                        sum += bsum * s;
                    }
                    *dst = sum;
                });
            }
        }
        QuantizedTensor::NvFp4 {
            qdata,
            block_scales,
            tensor_scale,
            ..
        } => {
            let qd_bytes = cpu_bytes(qdata)?;
            let sc_bytes = cpu_bytes(block_scales)?;
            let nb = k / 16;
            let k2 = k / 2;
            let ts = *tensor_scale;
            for mi in 0..m {
                let a_row = &a_f32[mi * k..(mi + 1) * k];
                let c_row = &mut c_f32[mi * n..(mi + 1) * n];
                c_row.par_iter_mut().enumerate().for_each(|(ni, dst)| {
                    let row_qd = &qd_bytes[ni * k2..(ni + 1) * k2];
                    let row_sc = &sc_bytes[ni * nb..(ni + 1) * nb];
                    let mut sum = 0.0f32;
                    for b in 0..nb {
                        let s = e4m3_to_f32(row_sc[b]) * ts;
                        let base_b = b * 8;
                        let base_k = b * 16;
                        let mut bsum = 0.0f32;
                        for l in 0..8 {
                            let byte = row_qd[base_b + l];
                            let w0 = rinfer_core::FP4_E2M1_LUT[(byte & 0x0F) as usize];
                            let w1 = rinfer_core::FP4_E2M1_LUT[((byte >> 4) & 0x0F) as usize];
                            bsum += a_row[base_k + l * 2] * w0 + a_row[base_k + l * 2 + 1] * w1;
                        }
                        sum += bsum * s;
                    }
                    *dst = sum;
                });
            }
        }
        QuantizedTensor::AffineInt4 {
            qweight,
            scales,
            biases,
            group_size,
            ..
        } => {
            let qw_bytes = cpu_bytes(qweight)?;
            let sc_bytes = cpu_bytes(scales)?;
            let bi_bytes = cpu_bytes(biases)?;
            let sc_dtype = scales.dtype;
            let bi_dtype = biases.dtype;
            let gs = *group_size;
            let ng = k / gs;
            let k8 = k / 8;
            for mi in 0..m {
                let a_row = &a_f32[mi * k..(mi + 1) * k];
                let c_row = &mut c_f32[mi * n..(mi + 1) * n];
                c_row.par_iter_mut().enumerate().for_each(|(ni, dst)| {
                    let qw_row_off = ni * k8;
                    let g_row_off = ni * ng;
                    let mut sum = 0.0f32;
                    for g in 0..ng {
                        let s = read_f32_elem(sc_bytes, g_row_off + g, sc_dtype);
                        let b = read_f32_elem(bi_bytes, g_row_off + g, bi_dtype);
                        let k_start = g * gs;
                        let w_start = k_start / 8;
                        let w_count = gs / 8;
                        let mut dot_q = 0.0f32;
                        let mut sum_a = 0.0f32;
                        for wi in 0..w_count {
                            let off = (qw_row_off + w_start + wi) * 4;
                            let word = u32::from_le_bytes([
                                qw_bytes[off],
                                qw_bytes[off + 1],
                                qw_bytes[off + 2],
                                qw_bytes[off + 3],
                            ]);
                            let ak = k_start + wi * 8;
                            for j in 0..8 {
                                let av = a_row[ak + j];
                                let q = ((word >> (j * 4)) & 0xF) as f32;
                                dot_q += av * q;
                                sum_a += av;
                            }
                        }
                        sum += s * dot_q + b * sum_a;
                    }
                    *dst = sum;
                });
            }
        }
    }

    store_out_f32(out, &c_f32)
}

pub fn quant_embedding_gather(
    table: &QuantizedTensor,
    token_ids: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    if out.shape.rank() != 2 {
        return Err(RinferError::ShapeMismatch(
            "quant_embedding_gather expects 2D output".into(),
        ));
    }
    let (vocab, hidden) = table.dims();
    let num_tokens = token_ids.numel();
    if out.shape.dim(0)? != num_tokens || out.shape.dim(1)? != hidden {
        return Err(RinferError::ShapeMismatch(format!(
            "quant_embedding_gather output mismatch: expected [{num_tokens},{hidden}], got {}",
            out.shape
        )));
    }
    if num_tokens == 0 || hidden == 0 {
        return Ok(());
    }

    let ids_bytes = cpu_bytes(token_ids)?;
    let ids_dtype = token_ids.dtype;
    let out_dtype = out.dtype;
    let out_bytes = cpu_bytes_mut(out)?;
    let row_out_bytes = hidden * out_dtype.size_bytes();

    match table {
        QuantizedTensor::GgufQ4_0 { data, .. } => {
            let raw = cpu_raw_buf(data)?.as_slice();
            let nb = hidden / 32;
            let row_bytes = nb * 18;
            out_bytes
                .par_chunks_mut(row_out_bytes)
                .enumerate()
                .try_for_each(|(ti, dst)| -> Result<()> {
                    let tid = read_id(ids_bytes, ti, ids_dtype)?;
                    if tid >= vocab {
                        return Err(RinferError::InvalidArgument(format!(
                            "token_id {tid} >= vocab {vocab}"
                        )));
                    }
                    let row = &raw[tid * row_bytes..(tid + 1) * row_bytes];
                    for b in 0..nb {
                        let blk = &row[b * 18..(b + 1) * 18];
                        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                        let qs = &blk[2..18];
                        let base = b * 32;
                        for l in 0..16 {
                            let byte = qs[l];
                            write_f32_elem(dst, base + l, out_dtype, d * ((byte & 0x0F) as i32 - 8) as f32);
                            write_f32_elem(dst, base + 16 + l, out_dtype, d * (((byte >> 4) & 0x0F) as i32 - 8) as f32);
                        }
                    }
                    Ok(())
                })
        }
        QuantizedTensor::GgufQ4K { data, .. } => {
            let raw = cpu_raw_buf(data)?.as_slice();
            let nb = hidden / 256;
            let row_bytes = nb * 144;
            out_bytes
                .par_chunks_mut(row_out_bytes)
                .enumerate()
                .try_for_each(|(ti, dst)| -> Result<()> {
                    let tid = read_id(ids_bytes, ti, ids_dtype)?;
                    if tid >= vocab {
                        return Err(RinferError::InvalidArgument(format!(
                            "token_id {tid} >= vocab {vocab}"
                        )));
                    }
                    let row = &raw[tid * row_bytes..(tid + 1) * row_bytes];
                    for b in 0..nb {
                        let blk = &row[b * 144..(b + 1) * 144];
                        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                        let scales = &blk[4..16];
                        let qs = &blk[16..144];
                        let base = b * 256;
                        for chunk in 0..4 {
                            let is = chunk * 2;
                            let (sc1, m1) = get_scale_min_k4(is, scales);
                            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                            let d1 = d * sc1 as f32;
                            let min1 = dmin * m1 as f32;
                            let d2 = d * sc2 as f32;
                            let min2 = dmin * m2 as f32;
                            let q_chunk = &qs[chunk * 32..(chunk + 1) * 32];
                            let a_off = base + chunk * 64;
                            for l in 0..32 {
                                let q = q_chunk[l];
                                write_f32_elem(dst, a_off + l, out_dtype, d1 * ((q & 0x0F) as f32) - min1);
                                write_f32_elem(dst, a_off + 32 + l, out_dtype, d2 * ((q >> 4) as f32) - min2);
                            }
                        }
                    }
                    Ok(())
                })
        }
        QuantizedTensor::GgufQ6K { data, .. } => {
            let raw = cpu_raw_buf(data)?.as_slice();
            let nb = hidden / 256;
            let row_bytes = nb * 210;
            out_bytes
                .par_chunks_mut(row_out_bytes)
                .enumerate()
                .try_for_each(|(ti, dst)| -> Result<()> {
                    let tid = read_id(ids_bytes, ti, ids_dtype)?;
                    if tid >= vocab {
                        return Err(RinferError::InvalidArgument(format!(
                            "token_id {tid} >= vocab {vocab}"
                        )));
                    }
                    let row = &raw[tid * row_bytes..(tid + 1) * row_bytes];
                    for b in 0..nb {
                        let blk = &row[b * 210..(b + 1) * 210];
                        let ql = &blk[0..128];
                        let qh = &blk[128..192];
                        let scales = &blk[192..208];
                        let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                        let base = b * 256;
                        for h in 0..2 {
                            let ql_h = &ql[h * 64..(h + 1) * 64];
                            let qh_h = &qh[h * 32..(h + 1) * 32];
                            let sc_h = &scales[h * 8..(h + 1) * 8];
                            let off = base + h * 128;
                            for l in 0..32 {
                                let is = l / 16;
                                let q_lo0 = ql_h[l];
                                let q_lo1 = ql_h[l + 32];
                                let q_hi = qh_h[l];
                                let q1 = (((q_lo0 & 0xF) | ((q_hi & 3) << 4)) as i32) - 32;
                                let q2 = (((q_lo1 & 0xF) | (((q_hi >> 2) & 3) << 4)) as i32) - 32;
                                let q3 = (((q_lo0 >> 4) | (((q_hi >> 4) & 3) << 4)) as i32) - 32;
                                let q4 = (((q_lo1 >> 4) | (((q_hi >> 6) & 3) << 4)) as i32) - 32;
                                write_f32_elem(dst, off + l, out_dtype, d * ((sc_h[is] as i8) as f32) * (q1 as f32));
                                write_f32_elem(dst, off + 32 + l, out_dtype, d * ((sc_h[is + 2] as i8) as f32) * (q2 as f32));
                                write_f32_elem(dst, off + 64 + l, out_dtype, d * ((sc_h[is + 4] as i8) as f32) * (q3 as f32));
                                write_f32_elem(dst, off + 96 + l, out_dtype, d * ((sc_h[is + 6] as i8) as f32) * (q4 as f32));
                            }
                        }
                    }
                    Ok(())
                })
        }
        QuantizedTensor::GgufQ8_0 { data, .. } => {
            let raw = cpu_raw_buf(data)?.as_slice();
            let nb = hidden / 32;
            let row_bytes = nb * 34;
            out_bytes
                .par_chunks_mut(row_out_bytes)
                .enumerate()
                .try_for_each(|(ti, dst)| -> Result<()> {
                    let tid = read_id(ids_bytes, ti, ids_dtype)?;
                    if tid >= vocab {
                        return Err(RinferError::InvalidArgument(format!(
                            "token_id {tid} >= vocab {vocab}"
                        )));
                    }
                    let row = &raw[tid * row_bytes..(tid + 1) * row_bytes];
                    for b in 0..nb {
                        let blk = &row[b * 34..(b + 1) * 34];
                        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                        let qs = &blk[2..34];
                        let base = b * 32;
                        for l in 0..32 {
                            write_f32_elem(dst, base + l, out_dtype, d * ((qs[l] as i8) as f32));
                        }
                    }
                    Ok(())
                })
        }
        QuantizedTensor::AffineInt4 {
            qweight,
            scales,
            biases,
            group_size,
            ..
        } => {
            let qw_bytes = cpu_bytes(qweight)?;
            let sc_bytes = cpu_bytes(scales)?;
            let bi_bytes = cpu_bytes(biases)?;
            let sc_dtype = scales.dtype;
            let bi_dtype = biases.dtype;
            let gs = *group_size;
            let ng = hidden / gs;
            let k8 = hidden / 8;
            out_bytes
                .par_chunks_mut(row_out_bytes)
                .enumerate()
                .try_for_each(|(ti, dst)| -> Result<()> {
                    let tid = read_id(ids_bytes, ti, ids_dtype)?;
                    if tid >= vocab {
                        return Err(RinferError::InvalidArgument(format!(
                            "token_id {tid} >= vocab {vocab}"
                        )));
                    }
                    let qw_row_off = tid * k8;
                    let g_row_off = tid * ng;
                    for wi in 0..k8 {
                        let off = (qw_row_off + wi) * 4;
                        let word = u32::from_le_bytes([
                            qw_bytes[off],
                            qw_bytes[off + 1],
                            qw_bytes[off + 2],
                            qw_bytes[off + 3],
                        ]);
                        let base_k = wi * 8;
                        let g = base_k / gs;
                        let s = read_f32_elem(sc_bytes, g_row_off + g, sc_dtype);
                        let b = read_f32_elem(bi_bytes, g_row_off + g, bi_dtype);
                        for j in 0..8 {
                            let q = ((word >> (j * 4)) & 0xF) as f32;
                            write_f32_elem(dst, base_k + j, out_dtype, q * s + b);
                        }
                    }
                    Ok(())
                })
        }
        QuantizedTensor::NvFp4 {
            qdata,
            block_scales,
            tensor_scale,
            ..
        } => {
            let qd_bytes = cpu_bytes(qdata)?;
            let sc_bytes = cpu_bytes(block_scales)?;
            let nb = hidden / 16;
            let k2 = hidden / 2;
            let ts = *tensor_scale;
            out_bytes
                .par_chunks_mut(row_out_bytes)
                .enumerate()
                .try_for_each(|(ti, dst)| -> Result<()> {
                    let tid = read_id(ids_bytes, ti, ids_dtype)?;
                    if tid >= vocab {
                        return Err(RinferError::InvalidArgument(format!(
                            "token_id {tid} >= vocab {vocab}"
                        )));
                    }
                    let row_qd = &qd_bytes[tid * k2..(tid + 1) * k2];
                    let row_sc = &sc_bytes[tid * nb..(tid + 1) * nb];
                    for b in 0..nb {
                        let s = e4m3_to_f32(row_sc[b]) * ts;
                        let base_b = b * 8;
                        let base_k = b * 16;
                        for l in 0..8 {
                            let byte = row_qd[base_b + l];
                            let w0 = rinfer_core::FP4_E2M1_LUT[(byte & 0x0F) as usize] * s;
                            let w1 = rinfer_core::FP4_E2M1_LUT[((byte >> 4) & 0x0F) as usize] * s;
                            write_f32_elem(dst, base_k + l * 2, out_dtype, w0);
                            write_f32_elem(dst, base_k + l * 2 + 1, out_dtype, w1);
                        }
                    }
                    Ok(())
                })
        }
        other => Err(RinferError::Unsupported(format!(
            "quant_embedding_gather unsupported for {:?}",
            other.scheme()
        ))),
    }
}

#[allow(dead_code)]
fn _unused(_a: bf16, _b: DType) {}
