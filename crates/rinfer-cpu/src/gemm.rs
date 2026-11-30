use crate::allocator::{cpu_bytes, cpu_bytes_mut};
use half::{bf16, f16};
use rayon::prelude::*;
use rinfer_core::{DType, Result, RinferError, Tensor};

#[cfg(all(target_os = "macos", feature = "accelerate"))]
mod accelerate {
    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        pub fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }
    pub const CBLAS_ROW_MAJOR: i32 = 101;
    pub const CBLAS_NO_TRANS: i32 = 111;
    pub const CBLAS_TRANS: i32 = 112;
}

/// Converts a slice of F32/F16/BF16 bytes into F32 vector in parallel.
fn to_f32_vec(bytes: &[u8], dtype: DType, len: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; len];
    match dtype {
        DType::F32 => {
            let src: &[f32] = bytemuck::cast_slice(&bytes[..len * 4]);
            out.copy_from_slice(src);
        }
        DType::F16 => {
            let src: &[u16] = bytemuck::cast_slice(&bytes[..len * 2]);
            out.par_iter_mut()
                .zip(src.par_iter())
                .for_each(|(d, &s)| *d = f16::from_bits(s).to_f32());
        }
        DType::BF16 => {
            let src: &[u16] = bytemuck::cast_slice(&bytes[..len * 2]);
            out.par_iter_mut()
                .zip(src.par_iter())
                .for_each(|(d, &s)| *d = bf16::from_bits(s).to_f32());
        }
        _ => {
            return Err(RinferError::Unsupported(format!(
                "matmul unsupported dtype {dtype}"
            )))
        }
    }
    Ok(out)
}

fn write_f32_slice(dst: &mut [u8], dtype: DType, src: &[f32]) -> Result<()> {
    match dtype {
        DType::F32 => {
            let out: &mut [f32] = bytemuck::cast_slice_mut(&mut dst[..src.len() * 4]);
            out.copy_from_slice(src);
        }
        DType::F16 => {
            let out: &mut [u16] = bytemuck::cast_slice_mut(&mut dst[..src.len() * 2]);
            out.par_iter_mut()
                .zip(src.par_iter())
                .for_each(|(d, &s)| *d = f16::from_f32(s).to_bits());
        }
        DType::BF16 => {
            let out: &mut [u16] = bytemuck::cast_slice_mut(&mut dst[..src.len() * 2]);
            out.par_iter_mut()
                .zip(src.par_iter())
                .for_each(|(d, &s)| *d = bf16::from_f32(s).to_bits());
        }
        _ => {
            return Err(RinferError::Unsupported(format!(
                "matmul unsupported output dtype {dtype}"
            )))
        }
    }
    Ok(())
}

#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if a.len() >= 16 {
            return unsafe { dot_f32_neon(a, b) };
        }
    }
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let o = i * 4;
        s0 += a[o] * b[o];
        s1 += a[o + 1] * b[o + 1];
        s2 += a[o + 2] * b[o + 2];
        s3 += a[o + 3] * b[o + 3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let len = a.len();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    while i + 8 <= len {
        let va0 = vld1q_f32(pa.add(i));
        let vb0 = vld1q_f32(pb.add(i));
        let va1 = vld1q_f32(pa.add(i + 4));
        let vb1 = vld1q_f32(pb.add(i + 4));
        acc0 = vfmaq_f32(acc0, va0, vb0);
        acc1 = vfmaq_f32(acc1, va1, vb1);
        i += 8;
    }
    acc0 = vaddq_f32(acc0, acc1);
    let mut sum = vaddvq_f32(acc0);
    while i < len {
        sum += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    sum
}

#[inline(always)]
fn dot_f32_bf16(a: &[f32], b_bits: &[u16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if a.len() >= 16 {
            return unsafe { dot_f32_bf16_neon(a, b_bits) };
        }
    }
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let o = i * 4;
        s0 += a[o] * f32::from_bits((b_bits[o] as u32) << 16);
        s1 += a[o + 1] * f32::from_bits((b_bits[o + 1] as u32) << 16);
        s2 += a[o + 2] * f32::from_bits((b_bits[o + 2] as u32) << 16);
        s3 += a[o + 3] * f32::from_bits((b_bits[o + 3] as u32) << 16);
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..a.len() {
        sum += a[i] * f32::from_bits((b_bits[i] as u32) << 16);
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_f32_bf16_neon(a: &[f32], b_bits: &[u16]) -> f32 {
    use std::arch::aarch64::*;
    let len = a.len();
    let pa = a.as_ptr();
    let pb = b_bits.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= len {
        let vb16 = vld1q_u16(pb.add(i));
        let lo32 = vshll_n_u16::<16>(vget_low_u16(vb16));
        let hi32 = vshll_n_u16::<16>(vget_high_u16(vb16));
        let fb0 = vreinterpretq_f32_u32(lo32);
        let fb1 = vreinterpretq_f32_u32(hi32);
        let fa0 = vld1q_f32(pa.add(i));
        let fa1 = vld1q_f32(pa.add(i + 4));
        acc0 = vfmaq_f32(acc0, fa0, fb0);
        acc1 = vfmaq_f32(acc1, fa1, fb1);
        i += 8;
    }
    acc0 = vaddq_f32(acc0, acc1);
    let mut sum = vaddvq_f32(acc0);
    while i < len {
        sum += *pa.add(i) * f32::from_bits((*pb.add(i) as u32) << 16);
        i += 1;
    }
    sum
}

#[inline(always)]
fn dot_f32_f16(a: &[f32], b_bits: &[u16]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let o = i * 4;
        s0 += a[o] * f16::from_bits(b_bits[o]).to_f32();
        s1 += a[o + 1] * f16::from_bits(b_bits[o + 1]).to_f32();
        s2 += a[o + 2] * f16::from_bits(b_bits[o + 2]).to_f32();
        s3 += a[o + 3] * f16::from_bits(b_bits[o + 3]).to_f32();
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..a.len() {
        sum += a[i] * f16::from_bits(b_bits[i]).to_f32();
    }
    sum
}

/// Dense matrix multiplication: `a [M, K] @ b_t [N, K]^T -> out [M, N]`.
pub fn matmul(a: &Tensor, b_t: &Tensor, out: &mut Tensor) -> Result<()> {
    if !a.is_contiguous() || !b_t.is_contiguous() || !out.is_contiguous() {
        return Err(RinferError::ShapeMismatch(
            "cpu::matmul requires contiguous tensors".into(),
        ));
    }
    if a.shape.rank() != 2 || b_t.shape.rank() != 2 || out.shape.rank() != 2 {
        return Err(RinferError::ShapeMismatch(format!(
            "matmul expects 2D tensors, got a={}, b_t={}, out={}",
            a.shape, b_t.shape, out.shape
        )));
    }
    let m = a.shape.dim(0)?;
    let k = a.shape.dim(1)?;
    let n = b_t.shape.dim(0)?;
    let k_b = b_t.shape.dim(1)?;
    if k != k_b || out.shape.dim(0)? != m || out.shape.dim(1)? != n {
        return Err(RinferError::ShapeMismatch(format!(
            "matmul shape mismatch: [{m},{k}] x [{n},{k_b}]^T -> {}",
            out.shape
        )));
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }

    let a_bytes = cpu_bytes(a)?;
    let b_bytes = cpu_bytes(b_t)?;
    let out_dtype = out.dtype;

    // Fast path for decode / small M: read weights directly without expanding weight matrix to F32!
    if m <= 4 {
        let a_f32 = to_f32_vec(a_bytes, a.dtype, m * k)?;
        let mut c_f32 = vec![0.0f32; m * n];
        match b_t.dtype {
            DType::F32 => {
                let b_f32: &[f32] = bytemuck::cast_slice(&b_bytes[..n * k * 4]);
                for mi in 0..m {
                    let a_row = &a_f32[mi * k..(mi + 1) * k];
                    let c_row = &mut c_f32[mi * n..(mi + 1) * n];
                    c_row.par_iter_mut().enumerate().for_each(|(ni, dst)| {
                        *dst = dot_f32(a_row, &b_f32[ni * k..(ni + 1) * k]);
                    });
                }
            }
            DType::BF16 => {
                let b_u16: &[u16] = bytemuck::cast_slice(&b_bytes[..n * k * 2]);
                for mi in 0..m {
                    let a_row = &a_f32[mi * k..(mi + 1) * k];
                    let c_row = &mut c_f32[mi * n..(mi + 1) * n];
                    c_row.par_iter_mut().enumerate().for_each(|(ni, dst)| {
                        *dst = dot_f32_bf16(a_row, &b_u16[ni * k..(ni + 1) * k]);
                    });
                }
            }
            DType::F16 => {
                let b_u16: &[u16] = bytemuck::cast_slice(&b_bytes[..n * k * 2]);
                for mi in 0..m {
                    let a_row = &a_f32[mi * k..(mi + 1) * k];
                    let c_row = &mut c_f32[mi * n..(mi + 1) * n];
                    c_row.par_iter_mut().enumerate().for_each(|(ni, dst)| {
                        *dst = dot_f32_f16(a_row, &b_u16[ni * k..(ni + 1) * k]);
                    });
                }
            }
            dt => {
                return Err(RinferError::Unsupported(format!(
                    "matmul weight dtype {dt} unsupported"
                )))
            }
        }
        let out_bytes = cpu_bytes_mut(out)?;
        return write_f32_slice(out_bytes, out_dtype, &c_f32);
    }

    // Compute-bound prefill path (M > 4): use Apple Accelerate AMX cblas_sgemm on macOS,
    // or tiled parallel fallback on non-macOS.
    let a_f32 = to_f32_vec(a_bytes, a.dtype, m * k)?;
    let b_f32 = to_f32_vec(b_bytes, b_t.dtype, n * k)?;
    let mut c_f32 = vec![0.0f32; m * n];

    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    unsafe {
        accelerate::cblas_sgemm(
            accelerate::CBLAS_ROW_MAJOR,
            accelerate::CBLAS_NO_TRANS,
            accelerate::CBLAS_TRANS,
            m as i32,
            n as i32,
            k as i32,
            1.0f32,
            a_f32.as_ptr(),
            k as i32,
            b_f32.as_ptr(),
            k as i32,
            0.0f32,
            c_f32.as_mut_ptr(),
            n as i32,
        );
    }

    #[cfg(not(all(target_os = "macos", feature = "accelerate")))]
    {
        c_f32
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(mi, c_row)| {
                let a_row = &a_f32[mi * k..(mi + 1) * k];
                for ni in 0..n {
                    c_row[ni] = dot_f32(a_row, &b_f32[ni * k..(ni + 1) * k]);
                }
            });
    }

    let out_bytes = cpu_bytes_mut(out)?;
    write_f32_slice(out_bytes, out_dtype, &c_f32)
}
