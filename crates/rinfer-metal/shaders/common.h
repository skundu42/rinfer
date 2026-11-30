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

constant ushort FP8_E4M3_HALF_BITS[256] = {
    0x0000u, 0x1800u, 0x1C00u, 0x1E00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u, 0x2400u, 0x2480u, 0x2500u, 0x2580u, 0x2600u, 0x2680u, 0x2700u, 0x2780u,
    0x2800u, 0x2880u, 0x2900u, 0x2980u, 0x2A00u, 0x2A80u, 0x2B00u, 0x2B80u, 0x2C00u, 0x2C80u, 0x2D00u, 0x2D80u, 0x2E00u, 0x2E80u, 0x2F00u, 0x2F80u,
    0x3000u, 0x3080u, 0x3100u, 0x3180u, 0x3200u, 0x3280u, 0x3300u, 0x3380u, 0x3400u, 0x3480u, 0x3500u, 0x3580u, 0x3600u, 0x3680u, 0x3700u, 0x3780u,
    0x3800u, 0x3880u, 0x3900u, 0x3980u, 0x3A00u, 0x3A80u, 0x3B00u, 0x3B80u, 0x3C00u, 0x3C80u, 0x3D00u, 0x3D80u, 0x3E00u, 0x3E80u, 0x3F00u, 0x3F80u,
    0x4000u, 0x4080u, 0x4100u, 0x4180u, 0x4200u, 0x4280u, 0x4300u, 0x4380u, 0x4400u, 0x4480u, 0x4500u, 0x4580u, 0x4600u, 0x4680u, 0x4700u, 0x4780u,
    0x4800u, 0x4880u, 0x4900u, 0x4980u, 0x4A00u, 0x4A80u, 0x4B00u, 0x4B80u, 0x4C00u, 0x4C80u, 0x4D00u, 0x4D80u, 0x4E00u, 0x4E80u, 0x4F00u, 0x4F80u,
    0x5000u, 0x5080u, 0x5100u, 0x5180u, 0x5200u, 0x5280u, 0x5300u, 0x5380u, 0x5400u, 0x5480u, 0x5500u, 0x5580u, 0x5600u, 0x5680u, 0x5700u, 0x5780u,
    0x5800u, 0x5880u, 0x5900u, 0x5980u, 0x5A00u, 0x5A80u, 0x5B00u, 0x5B80u, 0x5C00u, 0x5C80u, 0x5D00u, 0x5D80u, 0x5E00u, 0x5E80u, 0x5F00u, 0x7E00u,
    0x8000u, 0x9800u, 0x9C00u, 0x9E00u, 0xA000u, 0xA100u, 0xA200u, 0xA300u, 0xA400u, 0xA480u, 0xA500u, 0xA580u, 0xA600u, 0xA680u, 0xA700u, 0xA780u,
    0xA800u, 0xA880u, 0xA900u, 0xA980u, 0xAA00u, 0xAA80u, 0xAB00u, 0xAB80u, 0xAC00u, 0xAC80u, 0xAD00u, 0xAD80u, 0xAE00u, 0xAE80u, 0xAF00u, 0xAF80u,
    0xB000u, 0xB080u, 0xB100u, 0xB180u, 0xB200u, 0xB280u, 0xB300u, 0xB380u, 0xB400u, 0xB480u, 0xB500u, 0xB580u, 0xB600u, 0xB680u, 0xB700u, 0xB780u,
    0xB800u, 0xB880u, 0xB900u, 0xB980u, 0xBA00u, 0xBA80u, 0xBB00u, 0xBB80u, 0xBC00u, 0xBC80u, 0xBD00u, 0xBD80u, 0xBE00u, 0xBE80u, 0xBF00u, 0xBF80u,
    0xC000u, 0xC080u, 0xC100u, 0xC180u, 0xC200u, 0xC280u, 0xC300u, 0xC380u, 0xC400u, 0xC480u, 0xC500u, 0xC580u, 0xC600u, 0xC680u, 0xC700u, 0xC780u,
    0xC800u, 0xC880u, 0xC900u, 0xC980u, 0xCA00u, 0xCA80u, 0xCB00u, 0xCB80u, 0xCC00u, 0xCC80u, 0xCD00u, 0xCD80u, 0xCE00u, 0xCE80u, 0xCF00u, 0xCF80u,
    0xD000u, 0xD080u, 0xD100u, 0xD180u, 0xD200u, 0xD280u, 0xD300u, 0xD380u, 0xD400u, 0xD480u, 0xD500u, 0xD580u, 0xD600u, 0xD680u, 0xD700u, 0xD780u,
    0xD800u, 0xD880u, 0xD900u, 0xD980u, 0xDA00u, 0xDA80u, 0xDB00u, 0xDB80u, 0xDC00u, 0xDC80u, 0xDD00u, 0xDD80u, 0xDE00u, 0xDE80u, 0xDF00u, 0x7E00u
};

inline half fp8_e4m3_to_half_lut(uchar bits) {
    return as_type<half>(FP8_E4M3_HALF_BITS[bits]);
}

inline float fp8_e4m3_to_float_lut(uchar bits) {
    return float(as_type<half>(FP8_E4M3_HALF_BITS[bits]));
}

inline float4 fp8_e4m3_to_float4_lut(uchar4 v) {
    return float4(
        float(as_type<half>(FP8_E4M3_HALF_BITS[v.x])),
        float(as_type<half>(FP8_E4M3_HALF_BITS[v.y])),
        float(as_type<half>(FP8_E4M3_HALF_BITS[v.z])),
        float(as_type<half>(FP8_E4M3_HALF_BITS[v.w]))
    );
}

#endif
