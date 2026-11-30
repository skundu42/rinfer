#ifndef RINFER_METAL_COMMON_H
#define RINFER_METAL_COMMON_H

#include <metal_stdlib>
using namespace metal;

constant int DTYPE_F32 = 0;
constant int DTYPE_F16 = 1;
constant int DTYPE_BF16 = 2;
constant int DTYPE_F8E4M3 = 3;
constant int DTYPE_I32 = 5;
constant int DTYPE_U32 = 6;

inline float fp8_e4m3_to_float(uchar bits) {
    uint sign = (bits >> 7) & 1u;
    uint exp = (bits >> 3) & 0xFu;
    uint man = bits & 0x7u;
    if (exp == 0xFu && man == 0x7u) {
        return NAN;
    }
    uint val_bits = 0u;
    if (exp == 0u) {
        if (man != 0u) {
            uint m = man;
            int shift = 0;
            while ((m & 0x8u) == 0u) {
                m <<= 1;
                shift += 1;
            }
            uint ieee_exp = uint(127 - 6 - shift);
            uint ieee_man = (m & 0x7u) << 20;
            val_bits = (ieee_exp << 23) | ieee_man;
        }
    } else {
        uint ieee_exp = uint(int(exp) - 7 + 127);
        uint ieee_man = man << 20;
        val_bits = (ieee_exp << 23) | ieee_man;
    }
    return as_type<float>((sign << 31) | val_bits);
}

inline uchar float_to_fp8_e4m3(float x) {
    if (isnan(x)) return 0x7Fu;
    uint bits = as_type<uint>(x);
    uchar sign = uchar((bits >> 31) & 1u);
    float abs_x = abs(x);
    if (abs_x >= 448.0f) return (sign << 7) | 0x7Eu;
    if (abs_x < 0.0009765625f) return (sign << 7);
    if (abs_x < 0.015625f) {
        uint sc = uint(rint(abs_x * 512.0f));
        if (sc >= 8u) return (sign << 7) | 0x08u;
        return (sign << 7) | uchar(sc & 0x7u);
    }
    int f_exp = int((bits >> 23) & 0xFFu) - 127;
    int e4_exp = f_exp + 7;
    uint f_man = bits & 0x007FFFFFu;
    uint rem = f_man & 0xFFFFFu;
    uint man3 = (f_man >> 20) & 0x7u;
    if (rem > 0x80000u || (rem == 0x80000u && (man3 & 1u) == 1u)) {
        man3 += 1u;
        if (man3 == 8u) {
            man3 = 0u;
            e4_exp += 1;
        }
    }
    if (e4_exp >= 15 && man3 >= 7u) return (sign << 7) | 0x7Eu;
    if (e4_exp <= 0) return (sign << 7);
    return (sign << 7) | uchar((uint(e4_exp) & 0xFu) << 3) | uchar(man3 & 0x7u);
}

inline float load_elem(device const uchar* base, uint idx, int dtype) {
    if (dtype == DTYPE_F32) {
        return reinterpret_cast<device const float*>(base)[idx];
    } else if (dtype == DTYPE_F16) {
        return float(reinterpret_cast<device const half*>(base)[idx]);
    } else if (dtype == DTYPE_BF16) {
        return float(reinterpret_cast<device const bfloat*>(base)[idx]);
    } else if (dtype == DTYPE_F8E4M3) {
        return fp8_e4m3_to_float(base[idx]);
    }
    return 0.0f;
}

inline void store_elem(device uchar* base, uint idx, int dtype, float v) {
    if (dtype == DTYPE_F32) {
        reinterpret_cast<device float*>(base)[idx] = v;
    } else if (dtype == DTYPE_F16) {
        reinterpret_cast<device half*>(base)[idx] = half(v);
    } else if (dtype == DTYPE_BF16) {
        reinterpret_cast<device bfloat*>(base)[idx] = bfloat(v);
    } else if (dtype == DTYPE_F8E4M3) {
        base[idx] = float_to_fp8_e4m3(v);
    }
}

inline float gelu_tanh_f(float x) {
    const float k = 0.7978845608f;
    return 0.5f * x * (1.0f + tanh(k * (x + 0.044715f * x * x * x)));
}

inline float gelu_exact_f(float x) {
    float ax = abs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float erf_v = copysign(1.0f - poly * exp(-ax * ax), x);
    return 0.5f * x * (1.0f + erf_v);
}

inline float4 fp8_e4m3_to_float4(uchar4 v) {
    return float4(
        fp8_e4m3_to_float(v.x),
        fp8_e4m3_to_float(v.y),
        fp8_e4m3_to_float(v.z),
        fp8_e4m3_to_float(v.w)
    );
}

#endif
