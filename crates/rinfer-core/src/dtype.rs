use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::LazyLock;

/// Element data types supported on CPU, Metal, and CUDA backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F32,
    F16,
    BF16,
    /// FP8 E4M3FN (1 sign, 4 exponent, 3 mantissa, bias 7, max +-448.0, NaN = 0x7F/0xFF).
    F8E4M3,
    U8,
    I32,
    U32,
    I64,
}

/// Paged KV cache storage mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum KvCacheMode {
    #[default]
    Standard,
    /// TurboQuant / PolarQuant ~3-bit KV cache (WHT rotation + 2-bit Lloyd-Max + 1-bit QJL K, 3-bit Lloyd-Max V).
    TurboQuant3,
}

/// Fixed TurboQuant3 deterministic Hadamard-Rademacher seeds.
pub const TQ3_SEED_K: u32 = 0xA5A5_5A5A;
pub const TQ3_SEED_QJL: u32 = 0x3C6E_F372;
pub const TQ3_SEED_V: u32 = 0x517C_C1B7;

/// Packed byte width per head per token in TurboQuant3 K cache:
/// `D/4` (2-bit MSE indices) + `D/8` (1-bit QJL signs) + 8 bytes (`f32 norm_k`, `f32 res_norm`).
#[inline]
pub const fn tq3_k_row_bytes(head_dim: usize) -> usize {
    (head_dim / 4) + (head_dim / 8) + 8
}

/// Packed byte width per head per token in TurboQuant3 V cache:
/// `3*D/8` (3-bit packed indices) + 4 bytes (`f32 norm_v`).
#[inline]
pub const fn tq3_v_row_bytes(head_dim: usize) -> usize {
    (head_dim / 8) * 3 + 4
}

/// Returns true if `head_dim` is supported by fast Walsh-Hadamard TurboQuant3 kernels.
#[inline]
pub const fn tq3_supported_head_dim(head_dim: usize) -> bool {
    head_dim >= 16 && head_dim <= 256 && head_dim.is_power_of_two()
}

impl DType {
    /// Returns the byte width of a single element.
    #[inline]
    pub const fn size_bytes(self) -> usize {
        match self {
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::F8E4M3 | DType::U8 => 1,
            DType::I64 => 8,
        }
    }

    /// Returns true if the dtype represents a floating-point format.
    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::F8E4M3 => "f8e4m3",
            DType::U8 => "u8",
            DType::I32 => "i32",
            DType::U32 => "u32",
            DType::I64 => "i64",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Supported quantized weight formats kept natively packed on device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QuantScheme {
    GgufQ4_0,
    GgufQ4K,
    GgufQ6K,
    GgufQ8_0,
    AwqInt4,
    GptqInt4,
    Fp8E4M3,
    MxFp4,
    NvFp4,
    AffineInt4,
}

impl QuantScheme {
    pub const fn as_str(self) -> &'static str {
        match self {
            QuantScheme::GgufQ4_0 => "q4_0",
            QuantScheme::GgufQ4K => "q4_k",
            QuantScheme::GgufQ6K => "q6_k",
            QuantScheme::GgufQ8_0 => "q8_0",
            QuantScheme::AwqInt4 => "awq_int4",
            QuantScheme::GptqInt4 => "gptq_int4",
            QuantScheme::Fp8E4M3 => "fp8_e4m3",
            QuantScheme::MxFp4 => "mxfp4",
            QuantScheme::NvFp4 => "nvfp4",
            QuantScheme::AffineInt4 => "affine_int4",
        }
    }
}

/// OCP MXFP4 (FP4 E2M1) lookup table for nibbles `0..16`.
pub const FP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Converts an OCP E8M0 unsigned 8-bit exponent (`2^(e - 127)`) to `f32`.
#[inline]
pub const fn e8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        f32::from_bits(0x0040_0000) // 2^-127
    } else if e == 255 {
        0.0
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

impl fmt::Display for QuantScheme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Precomputed 256-entry lookup table for FP8 E4M3FN -> F32 decoding.
pub static FP8_E4M3_TO_F32_LUT: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut table = [0.0f32; 256];
    for i in 0..256u32 {
        table[i as usize] = decode_e4m3_slow(i as u8);
    }
    table
});

const fn decode_e4m3_slow(bits: u8) -> f32 {
    let sign = (bits >> 7) & 1;
    let exp = (bits >> 3) & 0x0F;
    let man = bits & 0x07;

    if exp == 0x0F && man == 0x07 {
        return f32::NAN;
    }

    let val_bits = if exp == 0 {
        if man == 0 {
            0u32
        } else {
            // Subnormal: (-1)^s * 2^(-6) * (man / 8)
            // Normalize man (1..7)
            let mut m = man as u32;
            let mut e = 127i32 - 9; // 2^-6 / 8 = 2^-9
            while (m & 0x08) == 0 {
                m <<= 1;
                e -= 1;
            }
            // Note: leading 1 is at bit 3 (0x08). Shift it into bit 23 and drop implicit 1.
            // Wait: m has value in [8..15], so real value is (m / 8) * 2^(e+3)?
            // Let's compute carefully: initial value = man * 2^-9.
            // After k shifts left, m = man * 2^k in [8..15], so value = (m / 8) * 2^(-6 - k).
            // So exponent = 127 - 6 - k. Let's recompute without confusion:
            let _ = e;
            let mut m2 = man as u32;
            let mut shift = 0i32;
            while (m2 & 0x08) == 0 {
                m2 <<= 1;
                shift += 1;
            }
            let ieee_exp = (127 - 6 - shift) as u32;
            let ieee_man = (m2 & 0x07) << 20;
            (ieee_exp << 23) | ieee_man
        }
    } else {
        // Normal: (-1)^s * 2^(exp - 7) * (1 + man / 8)
        let ieee_exp = ((exp as i32 - 7) + 127) as u32;
        let ieee_man = (man as u32) << 20;
        (ieee_exp << 23) | ieee_man
    };

    f32::from_bits(((sign as u32) << 31) | val_bits)
}

/// Fast LUT-backed FP8 E4M3FN -> F32 conversion.
#[inline]
pub fn e4m3_to_f32(bits: u8) -> f32 {
    FP8_E4M3_TO_F32_LUT[bits as usize]
}

/// Converts an `f32` to FP8 E4M3FN with round-to-nearest-even and saturation to +-448.0.
#[inline]
pub fn f32_to_e4m3(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let bits = x.to_bits();
    let sign = ((bits >> 31) & 1) as u8;
    let abs_x = f32::from_bits(bits & 0x7FFF_FFFF);

    if abs_x >= 448.0 {
        return (sign << 7) | 0x7E; // max finite E4M3FN = 448.0 (exp=15, man=6)
    }
    if abs_x < 0.0009765625 {
        // < 2^-10 (half of smallest subnormal 2^-9) -> +/- 0
        return sign << 7;
    }

    if abs_x < 0.015625 {
        // Subnormal range: < 2^-6. Step size is 2^-9.
        let scaled = (abs_x * 512.0).round() as u32;
        if scaled >= 8 {
            return (sign << 7) | 0x08; // smallest normal (exp=1, man=0)
        }
        return (sign << 7) | (scaled as u8 & 0x07);
    }

    // Normal range: exponent in [1..15]
    let f_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mut e4_exp = f_exp + 7;
    let f_man = bits & 0x007F_FFFF; // 23 bits
    // Round mantissa to 3 bits (round to nearest even)
    let rem = f_man & 0xFFFFF; // lower 20 bits
    let mut man3 = (f_man >> 20) & 0x07;
    if rem > 0x80000 || (rem == 0x80000 && (man3 & 1) == 1) {
        man3 += 1;
        if man3 == 8 {
            man3 = 0;
            e4_exp += 1;
        }
    }

    if e4_exp >= 15 && man3 >= 7 {
        return (sign << 7) | 0x7E; // clamp to max finite 448.0
    }
    if e4_exp <= 0 {
        return sign << 7;
    }
    (sign << 7) | (((e4_exp as u8) & 0x0F) << 3) | (man3 as u8 & 0x07)
}

/// Converts raw little-endian scalar bytes from `dtype` to `f32`.
#[inline]
pub fn read_f32_elem(bytes: &[u8], idx: usize, dtype: DType) -> f32 {
    match dtype {
        DType::F32 => {
            let off = idx * 4;
            f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        }
        DType::F16 => {
            let off = idx * 2;
            f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32()
        }
        DType::BF16 => {
            let off = idx * 2;
            bf16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32()
        }
        DType::F8E4M3 => e4m3_to_f32(bytes[idx]),
        DType::U8 => bytes[idx] as f32,
        DType::I32 => {
            let off = idx * 4;
            i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as f32
        }
        DType::U32 => {
            let off = idx * 4;
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as f32
        }
        DType::I64 => {
            let off = idx * 8;
            i64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]) as f32
        }
    }
}

/// Writes an `f32` value into raw little-endian bytes of `dtype` at element index `idx`.
#[inline]
pub fn write_f32_elem(bytes: &mut [u8], idx: usize, dtype: DType, val: f32) {
    match dtype {
        DType::F32 => {
            let off = idx * 4;
            bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        DType::F16 => {
            let off = idx * 2;
            bytes[off..off + 2].copy_from_slice(&f16::from_f32(val).to_le_bytes());
        }
        DType::BF16 => {
            let off = idx * 2;
            bytes[off..off + 2].copy_from_slice(&bf16::from_f32(val).to_le_bytes());
        }
        DType::F8E4M3 => {
            bytes[idx] = f32_to_e4m3(val);
        }
        DType::U8 => {
            bytes[idx] = val.clamp(0.0, 255.0) as u8;
        }
        DType::I32 => {
            let off = idx * 4;
            bytes[off..off + 4].copy_from_slice(&(val as i32).to_le_bytes());
        }
        DType::U32 => {
            let off = idx * 4;
            bytes[off..off + 4].copy_from_slice(&(val as u32).to_le_bytes());
        }
        DType::I64 => {
            let off = idx * 8;
            bytes[off..off + 8].copy_from_slice(&(val as i64).to_le_bytes());
        }
    }
}
