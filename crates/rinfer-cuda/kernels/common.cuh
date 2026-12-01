#ifndef RINFER_COMMON_CUH
#define RINFER_COMMON_CUH

#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef signed char int8_t;
typedef long long int64_t;
#else
#include <stdint.h>
#endif

#define DTYPE_F32 0
#define DTYPE_F16 1
#define DTYPE_BF16 2
#define DTYPE_F8E4M3 3
#define DTYPE_I32 5
#define DTYPE_U32 6
#define DTYPE_I64 7

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    u += rounding_bias;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (man == 0) {
            out = sign;
        } else {
            int shift = 0;
            while ((man & 0x0400u) == 0) {
                man <<= 1;
                shift++;
            }
            man &= 0x03FFu;
            uint32_t e = (127 - 14 - shift) << 23;
            out = sign | e | (man << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (man << 13);
    }
    return __uint_as_float(out);
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float f) {
    uint32_t x = __float_as_uint(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t man = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man = (man | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((man + 0x1000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | (exp << 10) | ((man + 0x1000u) >> 13));
}

__device__ __forceinline__ float fp8_e4m3_to_float(uint8_t bits) {
    uint32_t sign = (bits >> 7) & 1u;
    uint32_t exp = (bits >> 3) & 0xFu;
    uint32_t man = bits & 0x7u;
    if (exp == 0xFu && man == 0x7u) return __uint_as_float(0x7FC00000u);
    uint32_t val_bits = 0;
    if (exp == 0) {
        if (man != 0) {
            uint32_t m = man;
            int shift = 0;
            while ((m & 0x8u) == 0) { m <<= 1; shift++; }
            val_bits = ((uint32_t)(127 - 6 - shift) << 23) | ((m & 0x7u) << 20);
        }
    } else {
        val_bits = ((uint32_t)(exp - 7 + 127) << 23) | (man << 20);
    }
    return __uint_as_float((sign << 31) | val_bits);
}

__device__ __forceinline__ uint8_t float_to_fp8_e4m3(float x) {
    if (isnan(x)) return 0x7Fu;
    uint32_t bits = __float_as_uint(x);
    uint8_t sign = (uint8_t)((bits >> 31) & 1u);
    float abs_x = fabsf(x);
    if (abs_x >= 448.0f) return (sign << 7) | 0x7Eu;
    if (abs_x < 0.0009765625f) return (sign << 7);
    if (abs_x < 0.015625f) {
        uint32_t sc = (uint32_t)rintf(abs_x * 512.0f);
        if (sc >= 8u) return (sign << 7) | 0x08u;
        return (sign << 7) | (uint8_t)(sc & 0x7u);
    }
    int f_exp = (int)((bits >> 23) & 0xFFu) - 127;
    int e4_exp = f_exp + 7;
    uint32_t f_man = bits & 0x007FFFFFu;
    uint32_t rem = f_man & 0xFFFFFu;
    uint32_t man3 = (f_man >> 20) & 0x7u;
    if (rem > 0x80000u || (rem == 0x80000u && (man3 & 1u) == 1u)) {
        man3++;
        if (man3 == 8u) { man3 = 0; e4_exp++; }
    }
    if (e4_exp >= 15 && man3 >= 7u) return (sign << 7) | 0x7Eu;
    if (e4_exp <= 0) return (sign << 7);
    return (sign << 7) | (uint8_t)(((e4_exp & 0xF) << 3) | (man3 & 0x7));
}

__device__ __forceinline__ float load_elem(const uint8_t* base, uint32_t idx, int dtype) {
    if (dtype == DTYPE_F32) return ((const float*)base)[idx];
    if (dtype == DTYPE_F16) return f16_bits_to_f32(((const uint16_t*)base)[idx]);
    if (dtype == DTYPE_BF16) return bf16_bits_to_f32(((const uint16_t*)base)[idx]);
    if (dtype == DTYPE_F8E4M3) return fp8_e4m3_to_float(base[idx]);
    return 0.0f;
}

__device__ __forceinline__ void store_elem(uint8_t* base, uint32_t idx, int dtype, float v) {
    if (dtype == DTYPE_F32) ((float*)base)[idx] = v;
    else if (dtype == DTYPE_F16) ((uint16_t*)base)[idx] = f32_to_f16_bits(v);
    else if (dtype == DTYPE_BF16) ((uint16_t*)base)[idx] = f32_to_bf16_bits(v);
    else if (dtype == DTYPE_F8E4M3) base[idx] = float_to_fp8_e4m3(v);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_broadcast(float val, int src_lane) {
    return __shfl_sync(0xFFFFFFFFu, val, src_lane);
}

__device__ __forceinline__ float warp_allreduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_allreduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}
#endif // RINFER_COMMON_CUH
