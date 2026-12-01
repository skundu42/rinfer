#include "common.cuh"

__device__ __constant__ float CUDA_FP4_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float fp8_e4m3_to_float_lut(uint8_t bits) {
    uint32_t b = (uint32_t)bits;
    uint32_t u = b & 0x7Fu;
    if (u == 0x7Fu) return __uint_as_float(0x7FC00000u);
    uint32_t sign = (b & 0x80u) << 24;
    uint32_t exp = u >> 3;
    uint32_t mant = u & 7u;
    if (exp == 0u) {
        float v = (float)mant * 0.001953125f;
        return (b & 0x80u) ? -v : v;
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ uint32_t quant_fp8x2_to_half2(uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(pair));
    return h2;
#else
    uint16_t lo = f32_to_f16_bits(fp8_e4m3_to_float_lut((uint8_t)(pair & 0xFFu)));
    uint16_t hi = f32_to_f16_bits(fp8_e4m3_to_float_lut((uint8_t)(pair >> 8)));
    return (uint32_t)lo | ((uint32_t)hi << 16);
#endif
}

__device__ __forceinline__ uint32_t quant_bf16x2_to_half2(uint32_t bf2) {
    uint16_t lo = f32_to_f16_bits(bf16_bits_to_f32((uint16_t)(bf2 & 0xFFFFu)));
    uint16_t hi = f32_to_f16_bits(bf16_bits_to_f32((uint16_t)(bf2 >> 16)));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ float read_f16_unaligned(const uint8_t* p) {
    return f16_bits_to_f32((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

__device__ __forceinline__ float e8m0_to_float(uint8_t e) {
    if (e == 0u) return __uint_as_float(0x00400000u);
    if (e == 255u) return 0.0f;
    return __uint_as_float((uint32_t)e << 23);
}

__device__ __forceinline__ void get_scale_min_k4(uint32_t j, const uint8_t* q, uint8_t& sc, uint8_t& mn) {
    if (j < 4u) {
        sc = q[j] & 63u;
        mn = q[j + 4u] & 63u;
    } else {
        sc = (q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4);
        mn = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4);
    }
}

// ============================================================================
// Dense GEMV kernels (M <= 8)
// ============================================================================
extern "C" __global__ void gemv_generic(
    const uint8_t* A,
    const uint8_t* B,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int b_dtype,
    int out_dtype
) {
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (m >= M || n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t a_base = m * K;
    uint32_t b_base = n * K;

    float sum = 0.0f;
    for (uint32_t k = lane; k < K; k += 32u) {
        sum += load_elem(A, a_base + k, a_dtype) * load_elem(B, b_base + k, b_dtype);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) {
        store_elem(C, m * N + n, out_dtype, sum);
    }
}

extern "C" __global__ void gemv_batched(
    const uint8_t* A,
    const uint8_t* B,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int b_dtype,
    int out_dtype
) {
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t m_cap = (M < 8u) ? M : 8u;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t b_base = n * K;
    for (uint32_t k = lane; k < K; k += 32u) {
        float vb = load_elem(B, b_base + k, b_dtype);
        for (uint32_t m = 0u; m < m_cap; m++) {
            acc[m] += load_elem(A, m * K + k, a_dtype) * vb;
        }
    }
    for (uint32_t m = 0u; m < m_cap; m++) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0u) {
            store_elem(C, m * N + n, out_dtype, s);
        }
    }
}

// ============================================================================
// Vectorized 128-bit Dense GEMV kernels (F16 / BF16, M <= 8, K % 8 == 0, 16B aligned)
// ============================================================================
__device__ __forceinline__ float dot8_bf16(uint4 a, uint4 b) {
    float s = __uint_as_float(a.x << 16) * __uint_as_float(b.x << 16)
            + __uint_as_float(a.x & 0xFFFF0000u) * __uint_as_float(b.x & 0xFFFF0000u);
    s += __uint_as_float(a.y << 16) * __uint_as_float(b.y << 16)
       + __uint_as_float(a.y & 0xFFFF0000u) * __uint_as_float(b.y & 0xFFFF0000u);
    s += __uint_as_float(a.z << 16) * __uint_as_float(b.z << 16)
       + __uint_as_float(a.z & 0xFFFF0000u) * __uint_as_float(b.z & 0xFFFF0000u);
    s += __uint_as_float(a.w << 16) * __uint_as_float(b.w << 16)
       + __uint_as_float(a.w & 0xFFFF0000u) * __uint_as_float(b.w & 0xFFFF0000u);
    return s;
}

__device__ __forceinline__ float dot8_f16(uint4 a, uint4 b) {
    float s = f16_bits_to_f32((uint16_t)(a.x & 0xFFFFu)) * f16_bits_to_f32((uint16_t)(b.x & 0xFFFFu))
            + f16_bits_to_f32((uint16_t)(a.x >> 16)) * f16_bits_to_f32((uint16_t)(b.x >> 16));
    s += f16_bits_to_f32((uint16_t)(a.y & 0xFFFFu)) * f16_bits_to_f32((uint16_t)(b.y & 0xFFFFu))
       + f16_bits_to_f32((uint16_t)(a.y >> 16)) * f16_bits_to_f32((uint16_t)(b.y >> 16));
    s += f16_bits_to_f32((uint16_t)(a.z & 0xFFFFu)) * f16_bits_to_f32((uint16_t)(b.z & 0xFFFFu))
       + f16_bits_to_f32((uint16_t)(a.z >> 16)) * f16_bits_to_f32((uint16_t)(b.z >> 16));
    s += f16_bits_to_f32((uint16_t)(a.w & 0xFFFFu)) * f16_bits_to_f32((uint16_t)(b.w & 0xFFFFu))
       + f16_bits_to_f32((uint16_t)(a.w >> 16)) * f16_bits_to_f32((uint16_t)(b.w >> 16));
    return s;
}

extern "C" __global__ void gemv_vec8_m1_splitk(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    uint8_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int b_dtype,
    int out_dtype
) {
    (void)M;
    (void)b_dtype;
    uint32_t n = blockIdx.x;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t k8 = K >> 3;
    const uint4* a4 = reinterpret_cast<const uint4*>(A);
    const uint4* b4 = reinterpret_cast<const uint4*>(B) + (size_t)n * k8;

    float sum = 0.0f;
    uint32_t i = tid;
    if (a_dtype == DTYPE_BF16) {
        for (; i + 128u < k8; i += 256u) {
            sum += dot8_bf16(a4[i], b4[i]) + dot8_bf16(a4[i + 128u], b4[i + 128u]);
        }
        for (; i < k8; i += 128u) {
            sum += dot8_bf16(a4[i], b4[i]);
        }
    } else {
        for (; i + 128u < k8; i += 256u) {
            sum += dot8_f16(a4[i], b4[i]) + dot8_f16(a4[i + 128u], b4[i + 128u]);
        }
        for (; i < k8; i += 128u) {
            sum += dot8_f16(a4[i], b4[i]);
        }
    }
    sum = warp_reduce_sum(sum);
    __shared__ float s_sum[4];
    if (lane == 0u) s_sum[wid] = sum;
    __syncthreads();
    if (wid == 0u && lane == 0u) {
        store_elem(C, n, out_dtype, s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]);
    }
}

extern "C" __global__ void gemv_vec8_m1_splitk_multi(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    float* __restrict__ C_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t split_k,
    int a_dtype,
    int b_dtype
) {
    (void)M;
    (void)b_dtype;
    uint32_t n = blockIdx.x;
    uint32_t sk_id = blockIdx.y;
    if (n >= N || sk_id >= split_k) return;
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t k8 = K >> 3;
    uint32_t i_start = (k8 * sk_id) / split_k;
    uint32_t i_end = (k8 * (sk_id + 1u)) / split_k;
    const uint4* a4 = reinterpret_cast<const uint4*>(A);
    const uint4* b4 = reinterpret_cast<const uint4*>(B) + (size_t)n * k8;

    float sum = 0.0f;
    uint32_t i = i_start + tid;
    if (a_dtype == DTYPE_BF16) {
        for (; i + 128u < i_end; i += 256u) {
            sum += dot8_bf16(a4[i], b4[i]) + dot8_bf16(a4[i + 128u], b4[i + 128u]);
        }
        for (; i < i_end; i += 128u) {
            sum += dot8_bf16(a4[i], b4[i]);
        }
    } else {
        for (; i + 128u < i_end; i += 256u) {
            sum += dot8_f16(a4[i], b4[i]) + dot8_f16(a4[i + 128u], b4[i + 128u]);
        }
        for (; i < i_end; i += 128u) {
            sum += dot8_f16(a4[i], b4[i]);
        }
    }
    sum = warp_reduce_sum(sum);
    __shared__ float s_sum[4];
    if (lane == 0u) s_sum[wid] = sum;
    __syncthreads();
    if (wid == 0u && lane == 0u) {
        atomicAdd(&C_f32[n], s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]);
    }
}

extern "C" __global__ void gemv_f32_vec4_splitk(
    const float* A,
    const float* B,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int out_dtype
) {
    (void)M;
    uint32_t n = blockIdx.x;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t k4 = K >> 2;
    const float4* a4 = reinterpret_cast<const float4*>(A);
    const float4* b4 = reinterpret_cast<const float4*>(B) + (size_t)n * k4;

    float sum = 0.0f;
    for (uint32_t i = wid * 32u + lane; i < k4; i += 128u) {
        float4 av = a4[i];
        float4 bv = b4[i];
        sum += av.x * bv.x + av.y * bv.y + av.z * bv.z + av.w * bv.w;
    }
    sum = warp_reduce_sum(sum);
    __shared__ float s_sum[4];
    if (lane == 0u) s_sum[wid] = sum;
    __syncthreads();
    if (wid == 0u && lane == 0u) {
        store_elem(C, n, out_dtype, s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]);
    }
}

__device__ __forceinline__ void gemv_vec8_r2_accum(
    const uint4* __restrict__ a_src,
    const uint4* __restrict__ b4_0,
    const uint4* __restrict__ b4_1,
    uint32_t k8,
    uint32_t lane,
    bool is_bf16,
    bool has1,
    float& sum0,
    float& sum1
) {
    float s0_0 = 0.0f, s0_1 = 0.0f;
    float s1_0 = 0.0f, s1_1 = 0.0f;
    if (has1) {
        uint32_t i = lane;
        for (; i + 96u < k8; i += 128u) {
            uint4 av0 = a_src[i];
            uint4 av1 = a_src[i + 32u];
            uint4 av2 = a_src[i + 64u];
            uint4 av3 = a_src[i + 96u];
            uint4 b0_0 = b4_0[i];
            uint4 b0_1 = b4_0[i + 32u];
            uint4 b0_2 = b4_0[i + 64u];
            uint4 b0_3 = b4_0[i + 96u];
            uint4 b1_0 = b4_1[i];
            uint4 b1_1 = b4_1[i + 32u];
            uint4 b1_2 = b4_1[i + 64u];
            uint4 b1_3 = b4_1[i + 96u];
            if (is_bf16) {
                s0_0 += dot8_bf16(av0, b0_0) + dot8_bf16(av2, b0_2);
                s0_1 += dot8_bf16(av1, b0_1) + dot8_bf16(av3, b0_3);
                s1_0 += dot8_bf16(av0, b1_0) + dot8_bf16(av2, b1_2);
                s1_1 += dot8_bf16(av1, b1_1) + dot8_bf16(av3, b1_3);
            } else {
                s0_0 += dot8_f16(av0, b0_0) + dot8_f16(av2, b0_2);
                s0_1 += dot8_f16(av1, b0_1) + dot8_f16(av3, b0_3);
                s1_0 += dot8_f16(av0, b1_0) + dot8_f16(av2, b1_2);
                s1_1 += dot8_f16(av1, b1_1) + dot8_f16(av3, b1_3);
            }
        }
        for (; i < k8; i += 32u) {
            uint4 av = a_src[i];
            uint4 b0 = b4_0[i];
            uint4 b1 = b4_1[i];
            if (is_bf16) {
                s0_0 += dot8_bf16(av, b0);
                s1_0 += dot8_bf16(av, b1);
            } else {
                s0_0 += dot8_f16(av, b0);
                s1_0 += dot8_f16(av, b1);
            }
        }
    } else {
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint4 av = a_src[i];
            uint4 b0 = b4_0[i];
            s0_0 += is_bf16 ? dot8_bf16(av, b0) : dot8_f16(av, b0);
        }
    }
    sum0 = s0_0 + s0_1;
    sum1 = s1_0 + s1_1;
}

extern "C" __global__ void gemv_vec8_m1_r2(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    uint8_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int b_dtype,
    int out_dtype
) {
    (void)M;
    (void)b_dtype;
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t n0 = (blockIdx.x * 4u + wid) * 2u;
    uint32_t k8 = K >> 3;
    const uint4* __restrict__ a4 = reinterpret_cast<const uint4*>(A);

    __shared__ uint4 sA[1024];
    bool use_smem = (k8 <= 1024u);
    if (use_smem) {
        for (uint32_t i = tid; i < k8; i += 128u) {
            sA[i] = a4[i];
        }
        __syncthreads();
    }

    if (n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    bool is_bf16 = (a_dtype == DTYPE_BF16);
    const uint4* __restrict__ b4_0 = reinterpret_cast<const uint4*>(B) + (size_t)n0 * k8;
    const uint4* __restrict__ b4_1 = has1 ? (b4_0 + k8) : b4_0;

    float sum0 = 0.0f, sum1 = 0.0f;
    if (use_smem) {
        gemv_vec8_r2_accum(sA, b4_0, b4_1, k8, lane, is_bf16, has1, sum0, sum1);
    } else {
        gemv_vec8_r2_accum(a4, b4_0, b4_1, k8, lane, is_bf16, has1, sum0, sum1);
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    if (lane == 0u) {
        store_elem(C, n0, out_dtype, sum0);
        if (has1) store_elem(C, n0 + 1u, out_dtype, sum1);
    }
}

extern "C" __global__ void gemv_vec8_batched_splitk(
    const uint8_t* A,
    const uint8_t* B,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int b_dtype,
    int out_dtype
) {
    (void)b_dtype;
    uint32_t n = blockIdx.x;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t k8 = K >> 3;
    uint32_t m_cap = (M < 8u) ? M : 8u;
    const uint4* a4 = reinterpret_cast<const uint4*>(A);
    const uint4* b4 = reinterpret_cast<const uint4*>(B) + (size_t)n * k8;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (a_dtype == DTYPE_BF16) {
        for (uint32_t i = wid * 32u + lane; i < k8; i += 128u) {
            uint4 bv = b4[i];
            for (uint32_t m = 0u; m < m_cap; m++) {
                acc[m] += dot8_bf16(a4[(size_t)m * k8 + i], bv);
            }
        }
    } else {
        for (uint32_t i = wid * 32u + lane; i < k8; i += 128u) {
            uint4 bv = b4[i];
            for (uint32_t m = 0u; m < m_cap; m++) {
                acc[m] += dot8_f16(a4[(size_t)m * k8 + i], bv);
            }
        }
    }
    __shared__ float s_sum[4][8];
    for (uint32_t m = 0u; m < m_cap; m++) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0u) s_sum[wid][m] = s;
    }
    __syncthreads();
    if (wid == 0u && lane < m_cap) {
        float tot = s_sum[0][lane] + s_sum[1][lane] + s_sum[2][lane] + s_sum[3][lane];
        store_elem(C, (size_t)lane * N + n, out_dtype, tot);
    }
}

extern "C" __global__ void gemv_vec8_batched(
    const uint8_t* A,
    const uint8_t* B,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int b_dtype,
    int out_dtype
) {
    (void)b_dtype;
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t k8 = K >> 3;
    uint32_t m_cap = (M < 8u) ? M : 8u;
    const uint4* a4 = reinterpret_cast<const uint4*>(A);
    const uint4* b4 = reinterpret_cast<const uint4*>(B) + (size_t)n * k8;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (a_dtype == DTYPE_BF16) {
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint4 bv = b4[i];
            for (uint32_t m = 0u; m < m_cap; m++) {
                acc[m] += dot8_bf16(a4[(size_t)m * k8 + i], bv);
            }
        }
    } else {
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint4 bv = b4[i];
            for (uint32_t m = 0u; m < m_cap; m++) {
                acc[m] += dot8_f16(a4[(size_t)m * k8 + i], bv);
            }
        }
    }
    for (uint32_t m = 0u; m < m_cap; m++) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0u) {
            store_elem(C, (size_t)m * N + n, out_dtype, s);
        }
    }
}

// ============================================================================
// Q4_0: 18 bytes / 32 weights
// ============================================================================
extern "C" __global__ void quant_matmul_q4_0_m1(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    (void)M;
    uint32_t n0 = (blockIdx.x * 4u + threadIdx.y) * 2u;
    if (n0 >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t nb = K >> 5;
    uint32_t total_u = nb * 4u;
    size_t row_bytes = (size_t)nb * 18u;
    bool has1 = (n0 + 1u) < N;
    const uint8_t* row0 = W + (size_t)n0 * row_bytes;
    const uint8_t* row1 = has1 ? (row0 + row_bytes) : row0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint32_t u = lane; u < total_u; u += 32u) {
        uint32_t b = u >> 2;
        uint32_t s4 = u & 3u;
        uint32_t k_lo = b * 32u + s4 * 4u;
        uint32_t k_hi = k_lo + 16u;
        float a0 = load_elem(A, k_lo, a_dtype);
        float a1 = load_elem(A, k_lo + 1u, a_dtype);
        float a2 = load_elem(A, k_lo + 2u, a_dtype);
        float a3 = load_elem(A, k_lo + 3u, a_dtype);
        float b0 = load_elem(A, k_hi, a_dtype);
        float b1 = load_elem(A, k_hi + 1u, a_dtype);
        float b2 = load_elem(A, k_hi + 2u, a_dtype);
        float b3 = load_elem(A, k_hi + 3u, a_dtype);

        const uint8_t* blk0 = row0 + b * 18u;
        float d0 = read_f16_unaligned(blk0);
        const uint8_t* qs0 = blk0 + 2u + s4 * 4u;
        sum0 += d0 * (
            a0 * (float)((int)(qs0[0] & 0xFu) - 8) + a1 * (float)((int)(qs0[1] & 0xFu) - 8) +
            a2 * (float)((int)(qs0[2] & 0xFu) - 8) + a3 * (float)((int)(qs0[3] & 0xFu) - 8) +
            b0 * (float)((int)(qs0[0] >> 4) - 8)   + b1 * (float)((int)(qs0[1] >> 4) - 8) +
            b2 * (float)((int)(qs0[2] >> 4) - 8)   + b3 * (float)((int)(qs0[3] >> 4) - 8));

        if (has1) {
            const uint8_t* blk1 = row1 + b * 18u;
            float d1 = read_f16_unaligned(blk1);
            const uint8_t* qs1 = blk1 + 2u + s4 * 4u;
            sum1 += d1 * (
                a0 * (float)((int)(qs1[0] & 0xFu) - 8) + a1 * (float)((int)(qs1[1] & 0xFu) - 8) +
                a2 * (float)((int)(qs1[2] & 0xFu) - 8) + a3 * (float)((int)(qs1[3] & 0xFu) - 8) +
                b0 * (float)((int)(qs1[0] >> 4) - 8)   + b1 * (float)((int)(qs1[1] >> 4) - 8) +
                b2 * (float)((int)(qs1[2] >> 4) - 8)   + b3 * (float)((int)(qs1[3] >> 4) - 8));
        }
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    if (lane == 0u) {
        store_elem(C, n0, out_dtype, sum0);
        if (has1) store_elem(C, n0 + 1u, out_dtype, sum1);
    }
}

extern "C" __global__ void quant_matmul_q4_0_batched(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t nb = K >> 5;
    uint32_t total_u = nb * 4u;
    const uint8_t* row = W + (size_t)n * nb * 18u;
    uint32_t m_cap = (M < 8u) ? M : 8u;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint32_t u = lane; u < total_u; u += 32u) {
        uint32_t b = u >> 2;
        uint32_t s4 = u & 3u;
        const uint8_t* blk = row + b * 18u;
        float d = read_f16_unaligned(blk);
        const uint8_t* qs = blk + 2u + s4 * 4u;
        float w_lo0 = d * (float)((int)(qs[0] & 0xFu) - 8);
        float w_lo1 = d * (float)((int)(qs[1] & 0xFu) - 8);
        float w_lo2 = d * (float)((int)(qs[2] & 0xFu) - 8);
        float w_lo3 = d * (float)((int)(qs[3] & 0xFu) - 8);
        float w_hi0 = d * (float)((int)(qs[0] >> 4) - 8);
        float w_hi1 = d * (float)((int)(qs[1] >> 4) - 8);
        float w_hi2 = d * (float)((int)(qs[2] >> 4) - 8);
        float w_hi3 = d * (float)((int)(qs[3] >> 4) - 8);
        uint32_t k0 = b * 32u + s4 * 4u;
        for (uint32_t m = 0u; m < m_cap; m++) {
            uint32_t ab = m * K + k0;
            acc[m] += load_elem(A, ab, a_dtype) * w_lo0 + load_elem(A, ab + 1u, a_dtype) * w_lo1
                    + load_elem(A, ab + 2u, a_dtype) * w_lo2 + load_elem(A, ab + 3u, a_dtype) * w_lo3
                    + load_elem(A, ab + 16u, a_dtype) * w_hi0 + load_elem(A, ab + 17u, a_dtype) * w_hi1
                    + load_elem(A, ab + 18u, a_dtype) * w_hi2 + load_elem(A, ab + 19u, a_dtype) * w_hi3;
        }
    }
    for (uint32_t m = 0u; m < m_cap; m++) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, s);
    }
}

extern "C" __global__ void quant_gemm_q4_0(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t row0 = blockIdx.y * 32u;
    uint32_t col0 = blockIdx.x * 32u;
    uint32_t lr = tid >> 2;
    uint32_t lc4 = tid & 3u;
    uint32_t gm = row0 + lr;
    uint32_t gn = col0 + lr;
    uint32_t nb = K >> 5;
    const uint8_t* w_row = (gn < N) ? (W + (size_t)gn * nb * 18u) : W;

    float acc[8];
    for (uint32_t i = 0u; i < 8u; i++) acc[i] = 0.0f;
    uint32_t out_r = tid >> 2;         // 0..31
    uint32_t out_c = (tid & 3u) << 3;  // 0,8,16,24 (8 cols/thread)

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t k0 = b * 32u;
        uint32_t lc8 = lc4 << 3;
        for (uint32_t i = 0u; i < 8u; i++) {
            As[lr][lc8 + i] = (gm < M && (k0 + lc8 + i) < K) ? load_elem(A, (size_t)gm * K + k0 + lc8 + i, a_dtype) : 0.0f;
        }
        if (gn < N) {
            const uint8_t* blk = w_row + b * 18u;
            float d = read_f16_unaligned(blk);
            const uint8_t* qs = blk + 2u;
            uint32_t l0 = lc4 * 4u;
            for (uint32_t i = 0u; i < 4u; i++) {
                uint8_t q = qs[l0 + i];
                Bs[lr][l0 + i] = d * (float)((int)(q & 0xFu) - 8);
                Bs[lr][16u + l0 + i] = d * (float)((int)(q >> 4) - 8);
            }
        } else {
            for (uint32_t i = 0u; i < 8u; i++) Bs[lr][lc8 + i] = 0.0f;
        }
        __syncthreads();
        for (uint32_t kk = 0u; kk < 32u; kk++) {
            float va = As[out_r][kk];
            for (uint32_t c = 0u; c < 8u; c++) {
                acc[c] += va * Bs[out_c + c][kk];
            }
        }
        __syncthreads();
    }
    uint32_t out_gm = row0 + out_r;
    if (out_gm < M) {
        for (uint32_t c = 0u; c < 8u; c++) {
            uint32_t out_gn = col0 + out_c + c;
            if (out_gn < N) store_elem(C, (size_t)out_gm * N + out_gn, out_dtype, acc[c]);
        }
    }
}

extern "C" __global__ void quant_matmul_q4_0(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (m >= M || n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t nb = K / 32u;
    const uint8_t* row = W + (size_t)n * nb * 18u;
    uint32_t a_base = m * K;

    float sum = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint8_t* blk = row + b * 18u;
        float d = read_f16_unaligned(blk);
        const uint8_t* qs = blk + 2;
        uint32_t base = a_base + b * 32u;
        float bsum = 0.0f;
        for (uint32_t l = 0u; l < 16u; l++) {
            uint8_t q = qs[l];
            bsum += load_elem(A, base + l, a_dtype) * (float)((int)(q & 0xFu) - 8)
                  + load_elem(A, base + 16u + l, a_dtype) * (float)((int)(q >> 4) - 8);
        }
        sum += d * bsum;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, sum);
}

// ============================================================================
// Q4_K: 144 bytes / 256 weights (32 lanes cooperate per superblock)
// ============================================================================
extern "C" __global__ void quant_matmul_q4_k_m1(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    (void)M;
    uint32_t n0 = (blockIdx.x * 4u + threadIdx.y) * 2u;
    if (n0 >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t nb = K >> 8;
    size_t row_bytes = (size_t)nb * 144u;
    bool has1 = (n0 + 1u) < N;
    const uint8_t* row0 = W + (size_t)n0 * row_bytes;
    const uint8_t* row1 = has1 ? (row0 + row_bytes) : row0;

    uint32_t chunk = lane >> 3;
    uint32_t il = (lane & 7u) << 2;
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t a_off = b * 256u + chunk * 64u + il;
        float a0 = load_elem(A, a_off, a_dtype);
        float a1 = load_elem(A, a_off + 1u, a_dtype);
        float a2 = load_elem(A, a_off + 2u, a_dtype);
        float a3 = load_elem(A, a_off + 3u, a_dtype);
        float b0 = load_elem(A, a_off + 32u, a_dtype);
        float b1 = load_elem(A, a_off + 33u, a_dtype);
        float b2 = load_elem(A, a_off + 34u, a_dtype);
        float b3 = load_elem(A, a_off + 35u, a_dtype);
        float sa = a0 + a1 + a2 + a3;
        float sb = b0 + b1 + b2 + b3;

        const uint8_t* blk0 = row0 + b * 144u;
        float d0 = read_f16_unaligned(blk0);
        float dm0 = read_f16_unaligned(blk0 + 2u);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(chunk * 2u, blk0 + 4u, sc1, m1);
        get_scale_min_k4(chunk * 2u + 1u, blk0 + 4u, sc2, m2);
        const uint8_t* q0 = blk0 + 16u + chunk * 32u + il;
        sum0 += (d0 * (float)sc1) * (a0 * (float)(q0[0] & 0xFu) + a1 * (float)(q0[1] & 0xFu) +
                                     a2 * (float)(q0[2] & 0xFu) + a3 * (float)(q0[3] & 0xFu)) - (dm0 * (float)m1) * sa
              + (d0 * (float)sc2) * (b0 * (float)(q0[0] >> 4)   + b1 * (float)(q0[1] >> 4) +
                                     b2 * (float)(q0[2] >> 4)   + b3 * (float)(q0[3] >> 4))   - (dm0 * (float)m2) * sb;

        if (has1) {
            const uint8_t* blk1 = row1 + b * 144u;
            float d1 = read_f16_unaligned(blk1);
            float dm1 = read_f16_unaligned(blk1 + 2u);
            get_scale_min_k4(chunk * 2u, blk1 + 4u, sc1, m1);
            get_scale_min_k4(chunk * 2u + 1u, blk1 + 4u, sc2, m2);
            const uint8_t* q1 = blk1 + 16u + chunk * 32u + il;
            sum1 += (d1 * (float)sc1) * (a0 * (float)(q1[0] & 0xFu) + a1 * (float)(q1[1] & 0xFu) +
                                         a2 * (float)(q1[2] & 0xFu) + a3 * (float)(q1[3] & 0xFu)) - (dm1 * (float)m1) * sa
                  + (d1 * (float)sc2) * (b0 * (float)(q1[0] >> 4)   + b1 * (float)(q1[1] >> 4) +
                                         b2 * (float)(q1[2] >> 4)   + b3 * (float)(q1[3] >> 4))   - (dm1 * (float)m2) * sb;
        }
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    if (lane == 0u) {
        store_elem(C, n0, out_dtype, sum0);
        if (has1) store_elem(C, n0 + 1u, out_dtype, sum1);
    }
}

extern "C" __global__ void quant_matmul_q4_k_batched(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t nb = K >> 8;
    const uint8_t* row = W + (size_t)n * nb * 144u;
    uint32_t chunk = lane >> 3;
    uint32_t il = (lane & 7u) << 2;
    uint32_t m_cap = (M < 8u) ? M : 8u;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint32_t b = 0u; b < nb; b++) {
        const uint8_t* blk = row + b * 144u;
        float d = read_f16_unaligned(blk);
        float dmin = read_f16_unaligned(blk + 2u);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(chunk * 2u, blk + 4u, sc1, m1);
        get_scale_min_k4(chunk * 2u + 1u, blk + 4u, sc2, m2);
        float d1 = d * (float)sc1, min1 = dmin * (float)m1;
        float d2 = d * (float)sc2, min2 = dmin * (float)m2;
        const uint8_t* qc = blk + 16u + chunk * 32u + il;
        float wl0 = d1 * (float)(qc[0] & 0xFu) - min1;
        float wl1 = d1 * (float)(qc[1] & 0xFu) - min1;
        float wl2 = d1 * (float)(qc[2] & 0xFu) - min1;
        float wl3 = d1 * (float)(qc[3] & 0xFu) - min1;
        float wh0 = d2 * (float)(qc[0] >> 4) - min2;
        float wh1 = d2 * (float)(qc[1] >> 4) - min2;
        float wh2 = d2 * (float)(qc[2] >> 4) - min2;
        float wh3 = d2 * (float)(qc[3] >> 4) - min2;
        uint32_t k0 = b * 256u + chunk * 64u + il;
        for (uint32_t m = 0u; m < m_cap; m++) {
            uint32_t ab = m * K + k0;
            acc[m] += load_elem(A, ab, a_dtype) * wl0 + load_elem(A, ab + 1u, a_dtype) * wl1
                    + load_elem(A, ab + 2u, a_dtype) * wl2 + load_elem(A, ab + 3u, a_dtype) * wl3
                    + load_elem(A, ab + 32u, a_dtype) * wh0 + load_elem(A, ab + 33u, a_dtype) * wh1
                    + load_elem(A, ab + 34u, a_dtype) * wh2 + load_elem(A, ab + 35u, a_dtype) * wh3;
        }
    }
    for (uint32_t m = 0u; m < m_cap; m++) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, s);
    }
}

extern "C" __global__ void quant_gemm_q4_k(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t row0 = blockIdx.y * 32u;
    uint32_t col0 = blockIdx.x * 32u;
    uint32_t lr = tid >> 2;
    uint32_t lc4 = tid & 3u;
    uint32_t gm = row0 + lr;
    uint32_t gn = col0 + lr;
    uint32_t nb = K >> 8;
    const uint8_t* w_row = (gn < N) ? (W + (size_t)gn * nb * 144u) : W;
    uint32_t out_r = tid >> 2;
    uint32_t out_c = (tid & 3u) << 3;
    float acc[8];
    for (uint32_t i = 0u; i < 8u; i++) acc[i] = 0.0f;

    for (uint32_t b = 0u; b < nb; b++) {
        const uint8_t* blk = w_row + b * 144u;
        float d = (gn < N) ? read_f16_unaligned(blk) : 0.0f;
        float dmin = (gn < N) ? read_f16_unaligned(blk + 2u) : 0.0f;
        const uint8_t* scales = blk + 4u;
        const uint8_t* qs = blk + 16u;
        for (uint32_t sub = 0u; sub < 8u; sub++) {
            uint32_t chunk = sub >> 1;
            uint32_t is_hi = sub & 1u;
            uint32_t k0 = b * 256u + sub * 32u;
            uint32_t lc8 = lc4 << 3;
            for (uint32_t i = 0u; i < 8u; i++) {
                As[lr][lc8 + i] = (gm < M && (k0 + lc8 + i) < K) ? load_elem(A, (size_t)gm * K + k0 + lc8 + i, a_dtype) : 0.0f;
            }
            if (gn < N) {
                uint8_t sc, mn;
                get_scale_min_k4(sub, scales, sc, mn);
                float d_eff = d * (float)sc;
                float m_eff = dmin * (float)mn;
                const uint8_t* qp = qs + chunk * 32u + lc8;
                uint32_t sh = is_hi * 4u;
                for (uint32_t i = 0u; i < 8u; i++) {
                    Bs[lr][lc8 + i] = d_eff * (float)((qp[i] >> sh) & 0xFu) - m_eff;
                }
            } else {
                for (uint32_t i = 0u; i < 8u; i++) Bs[lr][lc8 + i] = 0.0f;
            }
            __syncthreads();
            for (uint32_t kk = 0u; kk < 32u; kk++) {
                float va = As[out_r][kk];
                for (uint32_t c = 0u; c < 8u; c++) {
                    acc[c] += va * Bs[out_c + c][kk];
                }
            }
            __syncthreads();
        }
    }
    uint32_t out_gm = row0 + out_r;
    if (out_gm < M) {
        for (uint32_t c = 0u; c < 8u; c++) {
            uint32_t out_gn = col0 + out_c + c;
            if (out_gn < N) store_elem(C, (size_t)out_gm * N + out_gn, out_dtype, acc[c]);
        }
    }
}

extern "C" __global__ void quant_matmul_q4_k(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (m >= M || n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t nb = K / 256u;
    const uint8_t* row = W + (size_t)n * nb * 144u;
    uint32_t a_base = m * K;

    float sum = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint8_t* blk = row + b * 144u;
        float d = read_f16_unaligned(blk);
        float dmin = read_f16_unaligned(blk + 2u);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        uint32_t base = a_base + b * 256u;
        for (uint32_t chunk = 0; chunk < 4u; chunk++) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(chunk * 2u, scales, sc1, m1);
            get_scale_min_k4(chunk * 2u + 1u, scales, sc2, m2);
            float d1 = d * (float)sc1;
            float min1 = dmin * (float)m1;
            float d2 = d * (float)sc2;
            float min2 = dmin * (float)m2;
            const uint8_t* qc = qs + chunk * 32u;
            uint32_t a_off = base + chunk * 64u;
            for (uint32_t l = 0; l < 32u; l++) {
                uint8_t q = qc[l];
                sum += load_elem(A, a_off + l, a_dtype) * (d1 * (float)(q & 0xFu) - min1)
                     + load_elem(A, a_off + 32u + l, a_dtype) * (d2 * (float)(q >> 4) - min2);
            }
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, sum);
}

// ============================================================================
// Q6_K: 210 bytes / 256 weights
// ============================================================================
extern "C" __global__ void quant_matmul_q6_k_m1(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    (void)M;
    uint32_t n0 = (blockIdx.x * 4u + threadIdx.y) * 2u;
    if (n0 >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t nb = K >> 8;
    size_t row_bytes = (size_t)nb * 210u;
    bool has1 = (n0 + 1u) < N;
    const uint8_t* row0 = W + (size_t)n0 * row_bytes;
    const uint8_t* row1 = has1 ? (row0 + row_bytes) : row0;

    uint32_t half_i = lane >> 4;
    uint32_t l0 = (lane & 15u) << 1;
    uint32_t is = l0 >> 4;
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t a_off = b * 256u + half_i * 128u + l0;
        float a00 = load_elem(A, a_off, a_dtype);
        float a01 = load_elem(A, a_off + 1u, a_dtype);
        float a10 = load_elem(A, a_off + 32u, a_dtype);
        float a11 = load_elem(A, a_off + 33u, a_dtype);
        float a20 = load_elem(A, a_off + 64u, a_dtype);
        float a21 = load_elem(A, a_off + 65u, a_dtype);
        float a30 = load_elem(A, a_off + 96u, a_dtype);
        float a31 = load_elem(A, a_off + 97u, a_dtype);

        const uint8_t* blk0 = row0 + b * 210u;
        float d0 = read_f16_unaligned(blk0 + 208u);
        const uint8_t* ql0 = blk0 + half_i * 64u + l0;
        const uint8_t* qh0 = blk0 + 128u + half_i * 32u + l0;
        const int8_t* sc0 = (const int8_t*)(blk0 + 192u + half_i * 8u);
        float s0 = (float)sc0[is] * (a00 * (float)((int)((ql0[0] & 0xFu) | ((qh0[0] & 3u) << 4)) - 32)
                                   + a01 * (float)((int)((ql0[1] & 0xFu) | ((qh0[1] & 3u) << 4)) - 32))
                 + (float)sc0[is + 2u] * (a10 * (float)((int)((ql0[32] & 0xFu) | (((qh0[0] >> 2) & 3u) << 4)) - 32)
                                        + a11 * (float)((int)((ql0[33] & 0xFu) | (((qh0[1] >> 2) & 3u) << 4)) - 32))
                 + (float)sc0[is + 4u] * (a20 * (float)((int)((ql0[0] >> 4)   | (((qh0[0] >> 4) & 3u) << 4)) - 32)
                                        + a21 * (float)((int)((ql0[1] >> 4)   | (((qh0[1] >> 4) & 3u) << 4)) - 32))
                 + (float)sc0[is + 6u] * (a30 * (float)((int)((ql0[32] >> 4)  | (((qh0[0] >> 6) & 3u) << 4)) - 32)
                                        + a31 * (float)((int)((ql0[33] >> 4)  | (((qh0[1] >> 6) & 3u) << 4)) - 32));
        sum0 += d0 * s0;

        if (has1) {
            const uint8_t* blk1 = row1 + b * 210u;
            float d1 = read_f16_unaligned(blk1 + 208u);
            const uint8_t* ql1 = blk1 + half_i * 64u + l0;
            const uint8_t* qh1 = blk1 + 128u + half_i * 32u + l0;
            const int8_t* sc1 = (const int8_t*)(blk1 + 192u + half_i * 8u);
            float s1 = (float)sc1[is] * (a00 * (float)((int)((ql1[0] & 0xFu) | ((qh1[0] & 3u) << 4)) - 32)
                                       + a01 * (float)((int)((ql1[1] & 0xFu) | ((qh1[1] & 3u) << 4)) - 32))
                     + (float)sc1[is + 2u] * (a10 * (float)((int)((ql1[32] & 0xFu) | (((qh1[0] >> 2) & 3u) << 4)) - 32)
                                            + a11 * (float)((int)((ql1[33] & 0xFu) | (((qh1[1] >> 2) & 3u) << 4)) - 32))
                     + (float)sc1[is + 4u] * (a20 * (float)((int)((ql1[0] >> 4)   | (((qh1[0] >> 4) & 3u) << 4)) - 32)
                                            + a21 * (float)((int)((ql1[1] >> 4)   | (((qh1[1] >> 4) & 3u) << 4)) - 32))
                     + (float)sc1[is + 6u] * (a30 * (float)((int)((ql1[32] >> 4)  | (((qh1[0] >> 6) & 3u) << 4)) - 32)
                                            + a31 * (float)((int)((ql1[33] >> 4)  | (((qh1[1] >> 6) & 3u) << 4)) - 32));
            sum1 += d1 * s1;
        }
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    if (lane == 0u) {
        store_elem(C, n0, out_dtype, sum0);
        if (has1) store_elem(C, n0 + 1u, out_dtype, sum1);
    }
}

extern "C" __global__ void quant_matmul_q6_k_batched(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t nb = K >> 8;
    const uint8_t* row = W + (size_t)n * nb * 210u;
    uint32_t half_i = lane >> 4;
    uint32_t l0 = (lane & 15u) << 1;
    uint32_t is = l0 >> 4;
    uint32_t m_cap = (M < 8u) ? M : 8u;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint32_t b = 0u; b < nb; b++) {
        const uint8_t* blk = row + b * 210u;
        float d = read_f16_unaligned(blk + 208u);
        const uint8_t* ql = blk + half_i * 64u + l0;
        const uint8_t* qh = blk + 128u + half_i * 32u + l0;
        const int8_t* sc = (const int8_t*)(blk + 192u + half_i * 8u);
        float d0 = d * (float)sc[is], d1 = d * (float)sc[is + 2u], d2 = d * (float)sc[is + 4u], d3 = d * (float)sc[is + 6u];
        float w00 = d0 * (float)((int)((ql[0] & 0xFu)  | ((qh[0] & 3u) << 4)) - 32);
        float w01 = d0 * (float)((int)((ql[1] & 0xFu)  | ((qh[1] & 3u) << 4)) - 32);
        float w10 = d1 * (float)((int)((ql[32] & 0xFu) | (((qh[0] >> 2) & 3u) << 4)) - 32);
        float w11 = d1 * (float)((int)((ql[33] & 0xFu) | (((qh[1] >> 2) & 3u) << 4)) - 32);
        float w20 = d2 * (float)((int)((ql[0] >> 4)    | (((qh[0] >> 4) & 3u) << 4)) - 32);
        float w21 = d2 * (float)((int)((ql[1] >> 4)    | (((qh[1] >> 4) & 3u) << 4)) - 32);
        float w30 = d3 * (float)((int)((ql[32] >> 4)   | (((qh[0] >> 6) & 3u) << 4)) - 32);
        float w31 = d3 * (float)((int)((ql[33] >> 4)   | (((qh[1] >> 6) & 3u) << 4)) - 32);
        uint32_t k0 = b * 256u + half_i * 128u + l0;
        for (uint32_t m = 0u; m < m_cap; m++) {
            uint32_t ab = m * K + k0;
            acc[m] += load_elem(A, ab, a_dtype) * w00 + load_elem(A, ab + 1u, a_dtype) * w01
                    + load_elem(A, ab + 32u, a_dtype) * w10 + load_elem(A, ab + 33u, a_dtype) * w11
                    + load_elem(A, ab + 64u, a_dtype) * w20 + load_elem(A, ab + 65u, a_dtype) * w21
                    + load_elem(A, ab + 96u, a_dtype) * w30 + load_elem(A, ab + 97u, a_dtype) * w31;
        }
    }
    for (uint32_t m = 0u; m < m_cap; m++) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, s);
    }
}

extern "C" __global__ void quant_gemm_q6_k(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t row0 = blockIdx.y * 32u;
    uint32_t col0 = blockIdx.x * 32u;
    uint32_t lr = tid >> 2;
    uint32_t lc4 = tid & 3u;
    uint32_t gm = row0 + lr;
    uint32_t gn = col0 + lr;
    uint32_t nb = K >> 8;
    const uint8_t* w_row = (gn < N) ? (W + (size_t)gn * nb * 210u) : W;
    uint32_t out_r = tid >> 2;
    uint32_t out_c = (tid & 3u) << 3;
    float acc[8];
    for (uint32_t i = 0u; i < 8u; i++) acc[i] = 0.0f;
    uint32_t is = lc4 >> 1;
    uint32_t l0 = lc4 << 3;

    for (uint32_t b = 0u; b < nb; b++) {
        const uint8_t* blk = w_row + b * 210u;
        float d = (gn < N) ? read_f16_unaligned(blk + 208u) : 0.0f;
        for (uint32_t sub = 0u; sub < 8u; sub++) {
            uint32_t half_i = sub >> 2;
            uint32_t qtr = sub & 3u;
            uint32_t k0 = b * 256u + sub * 32u;
            for (uint32_t i = 0u; i < 8u; i++) {
                As[lr][l0 + i] = (gm < M && (k0 + l0 + i) < K) ? load_elem(A, (size_t)gm * K + k0 + l0 + i, a_dtype) : 0.0f;
            }
            if (gn < N) {
                const uint8_t* ql_h = blk + half_i * 64u + (qtr & 1u) * 32u;
                const uint8_t* qh_h = blk + 128u + half_i * 32u;
                const int8_t* sc_h = (const int8_t*)(blk + 192u + half_i * 8u);
                float d_sc = d * (float)sc_h[is + qtr * 2u];
                uint32_t ql_sh = (qtr >= 2u) ? 4u : 0u;
                uint32_t qh_sh = qtr * 2u;
                for (uint32_t i = 0u; i < 8u; i++) {
                    uint32_t l = l0 + i;
                    int q = (int)(((ql_h[l] >> ql_sh) & 0xFu) | (((qh_h[l] >> qh_sh) & 3u) << 4)) - 32;
                    Bs[lr][l] = d_sc * (float)q;
                }
            } else {
                for (uint32_t i = 0u; i < 8u; i++) Bs[lr][l0 + i] = 0.0f;
            }
            __syncthreads();
            for (uint32_t kk = 0u; kk < 32u; kk++) {
                float va = As[out_r][kk];
                for (uint32_t c = 0u; c < 8u; c++) {
                    acc[c] += va * Bs[out_c + c][kk];
                }
            }
            __syncthreads();
        }
    }
    uint32_t out_gm = row0 + out_r;
    if (out_gm < M) {
        for (uint32_t c = 0u; c < 8u; c++) {
            uint32_t out_gn = col0 + out_c + c;
            if (out_gn < N) store_elem(C, (size_t)out_gm * N + out_gn, out_dtype, acc[c]);
        }
    }
}

extern "C" __global__ void quant_matmul_q6_k(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (m >= M || n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t nb = K / 256u;
    const uint8_t* row = W + (size_t)n * nb * 210u;
    uint32_t a_base = m * K;

    float sum = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint8_t* blk = row + b * 210u;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128u;
        const int8_t* sc = (const int8_t*)(blk + 192u);
        float d = read_f16_unaligned(blk + 208u);
        uint32_t base = a_base + b * 256u;
        for (uint32_t h = 0u; h < 2u; h++) {
            const uint8_t* ql_h = ql + h * 64u;
            const uint8_t* qh_h = qh + h * 32u;
            const int8_t* sc_h = sc + h * 8u;
            uint32_t a_h = base + h * 128u;
            for (uint32_t l = 0u; l < 32u; l++) {
                uint32_t is = l / 16u;
                uint8_t q_lo0 = ql_h[l];
                uint8_t q_lo1 = ql_h[l + 32u];
                uint8_t q_hi = qh_h[l];
                int q1 = (int)((q_lo0 & 0xFu) | ((q_hi & 3u) << 4)) - 32;
                int q2 = (int)((q_lo1 & 0xFu) | (((q_hi >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((q_lo0 >> 4)   | (((q_hi >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((q_lo1 >> 4)   | (((q_hi >> 6) & 3u) << 4)) - 32;
                sum += d * ((float)sc_h[is] * (float)q1 * load_elem(A, a_h + l, a_dtype)
                          + (float)sc_h[is + 2u] * (float)q2 * load_elem(A, a_h + 32u + l, a_dtype)
                          + (float)sc_h[is + 4u] * (float)q3 * load_elem(A, a_h + 64u + l, a_dtype)
                          + (float)sc_h[is + 6u] * (float)q4 * load_elem(A, a_h + 96u + l, a_dtype));
            }
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, sum);
}

// ============================================================================
// Q8_0: 34 bytes / 32 weights
// ============================================================================
extern "C" __global__ void quant_matmul_q8_0_m1(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    (void)M;
    uint32_t n0 = (blockIdx.x * 4u + threadIdx.y) * 2u;
    if (n0 >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t nb = K >> 5;
    uint32_t total_u = nb * 4u;
    size_t row_bytes = (size_t)nb * 34u;
    bool has1 = (n0 + 1u) < N;
    const uint8_t* row0 = W + (size_t)n0 * row_bytes;
    const uint8_t* row1 = has1 ? (row0 + row_bytes) : row0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint32_t u = lane; u < total_u; u += 32u) {
        uint32_t b = u >> 2;
        uint32_t s4 = u & 3u;
        uint32_t k0 = b * 32u + s4 * 8u;
        float va[8];
        for (uint32_t i = 0u; i < 8u; i++) va[i] = load_elem(A, k0 + i, a_dtype);
        const uint8_t* blk0 = row0 + b * 34u;
        float d0 = read_f16_unaligned(blk0);
        const int8_t* qs0 = (const int8_t*)(blk0 + 2u + s4 * 8u);
        float p0 = 0.0f;
        for (uint32_t i = 0u; i < 8u; i++) p0 += va[i] * (float)qs0[i];
        sum0 += d0 * p0;
        if (has1) {
            const uint8_t* blk1 = row1 + b * 34u;
            float d1 = read_f16_unaligned(blk1);
            const int8_t* qs1 = (const int8_t*)(blk1 + 2u + s4 * 8u);
            float p1 = 0.0f;
            for (uint32_t i = 0u; i < 8u; i++) p1 += va[i] * (float)qs1[i];
            sum1 += d1 * p1;
        }
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    if (lane == 0u) {
        store_elem(C, n0, out_dtype, sum0);
        if (has1) store_elem(C, n0 + 1u, out_dtype, sum1);
    }
}

extern "C" __global__ void quant_matmul_q8_0_batched(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t nb = K >> 5;
    uint32_t total_u = nb * 4u;
    const uint8_t* row = W + (size_t)n * nb * 34u;
    uint32_t m_cap = (M < 8u) ? M : 8u;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint32_t u = lane; u < total_u; u += 32u) {
        uint32_t b = u >> 2;
        uint32_t s4 = u & 3u;
        const uint8_t* blk = row + b * 34u;
        float d = read_f16_unaligned(blk);
        const int8_t* qs = (const int8_t*)(blk + 2u + s4 * 8u);
        uint32_t k0 = b * 32u + s4 * 8u;
        for (uint32_t m = 0u; m < m_cap; m++) {
            for (uint32_t i = 0u; i < 8u; i++) {
                acc[m] += load_elem(A, m * K + k0 + i, a_dtype) * (d * (float)qs[i]);
            }
        }
    }
    for (uint32_t m = 0u; m < m_cap; m++) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, s);
    }
}

extern "C" __global__ void quant_gemm_q8_0(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t row0 = blockIdx.y * 32u;
    uint32_t col0 = blockIdx.x * 32u;
    uint32_t lr = tid >> 2;
    uint32_t lc8 = (tid & 3u) << 3;
    uint32_t gm = row0 + lr;
    uint32_t gn = col0 + lr;
    uint32_t nb = K >> 5;
    const uint8_t* w_row = (gn < N) ? (W + (size_t)gn * nb * 34u) : W;
    uint32_t out_r = tid >> 2;
    uint32_t out_c = (tid & 3u) << 3;
    float acc[8];
    for (uint32_t i = 0u; i < 8u; i++) acc[i] = 0.0f;

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t k0 = b * 32u;
        for (uint32_t i = 0u; i < 8u; i++) {
            As[lr][lc8 + i] = (gm < M && (k0 + lc8 + i) < K) ? load_elem(A, (size_t)gm * K + k0 + lc8 + i, a_dtype) : 0.0f;
        }
        if (gn < N) {
            const uint8_t* blk = w_row + b * 34u;
            float d = read_f16_unaligned(blk);
            const int8_t* qs = (const int8_t*)(blk + 2u + lc8);
            for (uint32_t i = 0u; i < 8u; i++) Bs[lr][lc8 + i] = d * (float)qs[i];
        } else {
            for (uint32_t i = 0u; i < 8u; i++) Bs[lr][lc8 + i] = 0.0f;
        }
        __syncthreads();
        for (uint32_t kk = 0u; kk < 32u; kk++) {
            float va = As[out_r][kk];
            for (uint32_t c = 0u; c < 8u; c++) acc[c] += va * Bs[out_c + c][kk];
        }
        __syncthreads();
    }
    uint32_t out_gm = row0 + out_r;
    if (out_gm < M) {
        for (uint32_t c = 0u; c < 8u; c++) {
            uint32_t out_gn = col0 + out_c + c;
            if (out_gn < N) store_elem(C, (size_t)out_gm * N + out_gn, out_dtype, acc[c]);
        }
    }
}

extern "C" __global__ void quant_matmul_q8_0(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (m >= M || n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t nb = K / 32u;
    const uint8_t* row = W + (size_t)n * nb * 34u;
    uint32_t a_base = m * K;

    float sum = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint8_t* blk = row + b * 34u;
        float d = read_f16_unaligned(blk);
        const int8_t* qs = (const int8_t*)(blk + 2);
        uint32_t base = a_base + b * 32u;
        float bsum = 0.0f;
        for (uint32_t l = 0u; l < 32u; l++) {
            bsum += load_elem(A, base + l, a_dtype) * (float)qs[l];
        }
        sum += d * bsum;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, sum);
}

// ============================================================================
// AWQ INT4: qweight [K, N/8] U32, qzeros [K/gs, N/8] U32, scales [K/gs, N]
// ============================================================================
extern "C" __global__ void quant_matmul_awq_m1(
    const uint8_t* A,
    const uint32_t* qweight,
    const uint32_t* qzeros,
    const uint8_t* scales,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t group_size,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
    (void)M;
    __shared__ float shared[8][16][8];
    uint32_t n8 = N >> 3;
    uint32_t pack_col = blockIdx.x * 16u + threadIdx.x;
    uint32_t k_split = threadIdx.y;
    uint32_t ng = K / group_size;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (pack_col < n8) {
        uint32_t col0 = pack_col * 8u;
        for (uint32_t g = k_split; g < ng; g += 8u) {
            uint32_t qz = qzeros[g * n8 + pack_col];
            float sc[8];
            for (uint32_t j = 0u; j < 8u; j++) sc[j] = load_elem(scales, g * N + col0 + j, scale_dtype);
            float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float g_a_sum = 0.0f;
            uint32_t ks = g * group_size;
            uint32_t ke = ks + group_size;
            for (uint32_t k = ks; k < ke; k++) {
                float va = load_elem(A, k, a_dtype);
                uint32_t qw = qweight[k * n8 + pack_col];
                g_a_sum += va;
                g_acc[0] += va * (float)(qw & 0xFu);
                g_acc[2] += va * (float)((qw >> 4) & 0xFu);
                g_acc[4] += va * (float)((qw >> 8) & 0xFu);
                g_acc[6] += va * (float)((qw >> 12) & 0xFu);
                g_acc[1] += va * (float)((qw >> 16) & 0xFu);
                g_acc[3] += va * (float)((qw >> 20) & 0xFu);
                g_acc[5] += va * (float)((qw >> 24) & 0xFu);
                g_acc[7] += va * (float)((qw >> 28) & 0xFu);
            }
            acc[0] += sc[0] * (g_acc[0] - (float)(qz & 0xFu) * g_a_sum);
            acc[2] += sc[2] * (g_acc[2] - (float)((qz >> 4) & 0xFu) * g_a_sum);
            acc[4] += sc[4] * (g_acc[4] - (float)((qz >> 8) & 0xFu) * g_a_sum);
            acc[6] += sc[6] * (g_acc[6] - (float)((qz >> 12) & 0xFu) * g_a_sum);
            acc[1] += sc[1] * (g_acc[1] - (float)((qz >> 16) & 0xFu) * g_a_sum);
            acc[3] += sc[3] * (g_acc[3] - (float)((qz >> 20) & 0xFu) * g_a_sum);
            acc[5] += sc[5] * (g_acc[5] - (float)((qz >> 24) & 0xFu) * g_a_sum);
            acc[7] += sc[7] * (g_acc[7] - (float)((qz >> 28) & 0xFu) * g_a_sum);
        }
    }
    for (uint32_t j = 0u; j < 8u; j++) shared[k_split][threadIdx.x][j] = acc[j];
    __syncthreads();
    if (pack_col < n8) {
        uint32_t j = threadIdx.y;
        float tot = 0.0f;
        for (uint32_t s = 0u; s < 8u; s++) tot += shared[s][threadIdx.x][j];
        store_elem(C, pack_col * 8u + j, out_dtype, tot);
    }
}

extern "C" __global__ void quant_matmul_awq_batched(
    const uint8_t* A,
    const uint32_t* qweight,
    const uint32_t* qzeros,
    const uint8_t* scales,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t group_size,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
    __shared__ float shared[8][16][8];
    uint32_t n8 = N >> 3;
    uint32_t pack_col = blockIdx.x * 16u + threadIdx.x;
    uint32_t k_split = threadIdx.y;
    uint32_t m_cap = (M < 8u) ? M : 8u;
    uint32_t ng = K / group_size;

    float acc[8][8];
    for (uint32_t m = 0u; m < 8u; m++)
        for (uint32_t j = 0u; j < 8u; j++) acc[m][j] = 0.0f;

    if (pack_col < n8) {
        uint32_t col0 = pack_col * 8u;
        for (uint32_t g = k_split; g < ng; g += 8u) {
            uint32_t qz = qzeros[g * n8 + pack_col];
            float sc[8];
            for (uint32_t j = 0u; j < 8u; j++) sc[j] = load_elem(scales, g * N + col0 + j, scale_dtype);
            float z[8] = {
                (float)(qz & 0xFu), (float)((qz >> 16) & 0xFu),
                (float)((qz >> 4) & 0xFu), (float)((qz >> 20) & 0xFu),
                (float)((qz >> 8) & 0xFu), (float)((qz >> 24) & 0xFu),
                (float)((qz >> 12) & 0xFu), (float)((qz >> 28) & 0xFu)
            };
            float g_acc[8][8];
            float g_a_sum[8];
            for (uint32_t m = 0u; m < m_cap; m++) {
                g_a_sum[m] = 0.0f;
                for (uint32_t j = 0u; j < 8u; j++) g_acc[m][j] = 0.0f;
            }
            uint32_t ks = g * group_size;
            uint32_t ke = ks + group_size;
            for (uint32_t k = ks; k < ke; k++) {
                uint32_t qw = qweight[k * n8 + pack_col];
                float w[8] = {
                    (float)(qw & 0xFu), (float)((qw >> 16) & 0xFu),
                    (float)((qw >> 4) & 0xFu), (float)((qw >> 20) & 0xFu),
                    (float)((qw >> 8) & 0xFu), (float)((qw >> 24) & 0xFu),
                    (float)((qw >> 12) & 0xFu), (float)((qw >> 28) & 0xFu)
                };
                for (uint32_t m = 0u; m < m_cap; m++) {
                    float va = load_elem(A, m * K + k, a_dtype);
                    g_a_sum[m] += va;
                    for (uint32_t j = 0u; j < 8u; j++) g_acc[m][j] += va * w[j];
                }
            }
            for (uint32_t m = 0u; m < m_cap; m++) {
                for (uint32_t j = 0u; j < 8u; j++) {
                    acc[m][j] += sc[j] * (g_acc[m][j] - z[j] * g_a_sum[m]);
                }
            }
        }
    }
    for (uint32_t m = 0u; m < m_cap; m++) {
        for (uint32_t j = 0u; j < 8u; j++) shared[k_split][threadIdx.x][j] = acc[m][j];
        __syncthreads();
        if (pack_col < n8) {
            uint32_t j = threadIdx.y;
            float tot = 0.0f;
            for (uint32_t s = 0u; s < 8u; s++) tot += shared[s][threadIdx.x][j];
            store_elem(C, (size_t)m * N + pack_col * 8u + j, out_dtype, tot);
        }
        __syncthreads();
    }
}

extern "C" __global__ void quant_gemm_awq(
    const uint8_t* A,
    const uint32_t* qweight,
    const uint32_t* qzeros,
    const uint8_t* scales,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t group_size,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33]; // [k][n]
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t row0 = blockIdx.y * 32u;
    uint32_t col0 = blockIdx.x * 32u;
    uint32_t lr = tid >> 2;
    uint32_t lc8 = (tid & 3u) << 3;
    uint32_t gm = row0 + lr;
    uint32_t n8 = N >> 3;
    uint32_t lp = tid & 3u;
    uint32_t pack_col = (col0 >> 3) + lp;
    uint32_t out_r = tid >> 2;
    uint32_t out_c = (tid & 3u) << 3;
    float acc[8];
    for (uint32_t i = 0u; i < 8u; i++) acc[i] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        for (uint32_t i = 0u; i < 8u; i++) {
            As[lr][lc8 + i] = (gm < M && (k0 + lc8 + i) < K) ? load_elem(A, (size_t)gm * K + k0 + lc8 + i, a_dtype) : 0.0f;
        }
        uint32_t gk = k0 + lr;
        if (gk < K && pack_col < n8) {
            uint32_t g = gk / group_size;
            uint32_t qw = qweight[gk * n8 + pack_col];
            uint32_t qz = qzeros[g * n8 + pack_col];
            uint32_t cb = g * N + pack_col * 8u;
            Bs[lr][lp * 8u + 0u] = (float)((int)(qw & 0xFu) - (int)(qz & 0xFu)) * load_elem(scales, cb, scale_dtype);
            Bs[lr][lp * 8u + 2u] = (float)((int)((qw >> 4) & 0xFu) - (int)((qz >> 4) & 0xFu)) * load_elem(scales, cb + 2u, scale_dtype);
            Bs[lr][lp * 8u + 4u] = (float)((int)((qw >> 8) & 0xFu) - (int)((qz >> 8) & 0xFu)) * load_elem(scales, cb + 4u, scale_dtype);
            Bs[lr][lp * 8u + 6u] = (float)((int)((qw >> 12) & 0xFu) - (int)((qz >> 12) & 0xFu)) * load_elem(scales, cb + 6u, scale_dtype);
            Bs[lr][lp * 8u + 1u] = (float)((int)((qw >> 16) & 0xFu) - (int)((qz >> 16) & 0xFu)) * load_elem(scales, cb + 1u, scale_dtype);
            Bs[lr][lp * 8u + 3u] = (float)((int)((qw >> 20) & 0xFu) - (int)((qz >> 20) & 0xFu)) * load_elem(scales, cb + 3u, scale_dtype);
            Bs[lr][lp * 8u + 5u] = (float)((int)((qw >> 24) & 0xFu) - (int)((qz >> 24) & 0xFu)) * load_elem(scales, cb + 5u, scale_dtype);
            Bs[lr][lp * 8u + 7u] = (float)((int)((qw >> 28) & 0xFu) - (int)((qz >> 28) & 0xFu)) * load_elem(scales, cb + 7u, scale_dtype);
        } else {
            for (uint32_t i = 0u; i < 8u; i++) Bs[lr][lp * 8u + i] = 0.0f;
        }
        __syncthreads();
        for (uint32_t kk = 0u; kk < 32u; kk++) {
            float va = As[out_r][kk];
            for (uint32_t c = 0u; c < 8u; c++) acc[c] += va * Bs[kk][out_c + c];
        }
        __syncthreads();
    }
    uint32_t out_gm = row0 + out_r;
    if (out_gm < M) {
        for (uint32_t c = 0u; c < 8u; c++) {
            uint32_t out_gn = col0 + out_c + c;
            if (out_gn < N) store_elem(C, (size_t)out_gm * N + out_gn, out_dtype, acc[c]);
        }
    }
}

extern "C" __global__ void quant_matmul_awq(
    const uint8_t* A,
    const uint32_t* qweight,
    const uint32_t* qzeros,
    const uint8_t* scales,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t group_size,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
    const uint32_t AWQ_MAP[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (m >= M || n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t n8 = N / 8u;
    uint32_t pack_col = n / 8u;
    uint32_t shift = AWQ_MAP[n % 8u] * 4u;
    uint32_t a_base = m * K;

    float sum = 0.0f;
    for (uint32_t k = lane; k < K; k += 32u) {
        uint32_t g = k / group_size;
        int w_val = (int)((qweight[k * n8 + pack_col] >> shift) & 0xFu);
        int z_val = (int)((qzeros[g * n8 + pack_col] >> shift) & 0xFu);
        float sc = load_elem(scales, g * N + n, scale_dtype);
        sum += load_elem(A, a_base + k, a_dtype) * ((float)(w_val - z_val) * sc);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, sum);
}

// ============================================================================
// GPTQ INT4
// ============================================================================
extern "C" __global__ void quant_matmul_gptq(
    const uint8_t* A,
    const uint32_t* qweight,
    const uint32_t* qzeros,
    const uint8_t* scales,
    const int* g_idx,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t group_size,
    uint32_t has_gidx,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (m >= M || n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t n8 = N / 8u;
    uint32_t pack_col = n / 8u;
    uint32_t col_shift = (n % 8u) * 4u;
    uint32_t a_base = m * K;

    float sum = 0.0f;
    for (uint32_t k = lane; k < K; k += 32u) {
        uint32_t g = has_gidx ? (uint32_t)g_idx[k] : (k / group_size);
        uint32_t qw = qweight[(k / 8u) * N + n];
        int w_val = (int)((qw >> ((k % 8u) * 4u)) & 0xFu);
        int z_val = (int)((qzeros[g * n8 + pack_col] >> col_shift) & 0xFu) + 1;
        float sc = load_elem(scales, g * N + n, scale_dtype);
        sum += load_elem(A, a_base + k, a_dtype) * ((float)(w_val - z_val) * sc);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, sum);
}

// ============================================================================
// MXFP4: blocks [N, K/2] U8, scales [N, K/32] U8
// ============================================================================
extern "C" __global__ void quant_matmul_mxfp4_m1(
    const uint8_t* A,
    const uint8_t* Blocks,
    const uint8_t* Scales,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    (void)M;
    uint32_t n0 = (blockIdx.x * 4u + threadIdx.y) * 2u;
    if (n0 >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t nb = K >> 5;
    uint32_t k2 = K >> 1;
    uint32_t total_u = nb * 4u;
    bool has1 = (n0 + 1u) < N;
    const uint32_t* blk0 = (const uint32_t*)(Blocks + (size_t)n0 * k2);
    const uint8_t* sc0 = Scales + (size_t)n0 * nb;
    const uint32_t* blk1 = has1 ? (const uint32_t*)(Blocks + (size_t)(n0 + 1u) * k2) : blk0;
    const uint8_t* sc1 = has1 ? (Scales + (size_t)(n0 + 1u) * nb) : sc0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint32_t u = lane; u < total_u; u += 32u) {
        uint32_t b = u >> 2;
        uint32_t s4 = u & 3u;
        uint32_t k0 = b * 32u + s4 * 8u;
        float va[8];
        for (uint32_t i = 0u; i < 8u; i++) va[i] = load_elem(A, k0 + i, a_dtype);

        float fsc0 = e8m0_to_float(sc0[b]);
        uint32_t p0 = blk0[b * 4u + s4];
        float d0 = 0.0f;
        for (uint32_t i = 0u; i < 8u; i++) {
            d0 += va[i] * CUDA_FP4_E2M1_LUT[(p0 >> (i * 4u)) & 0xFu];
        }
        sum0 += fsc0 * d0;

        if (has1) {
            float fsc1 = e8m0_to_float(sc1[b]);
            uint32_t p1 = blk1[b * 4u + s4];
            float d1 = 0.0f;
            for (uint32_t i = 0u; i < 8u; i++) {
                d1 += va[i] * CUDA_FP4_E2M1_LUT[(p1 >> (i * 4u)) & 0xFu];
            }
            sum1 += fsc1 * d1;
        }
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    if (lane == 0u) {
        store_elem(C, n0, out_dtype, sum0);
        if (has1) store_elem(C, n0 + 1u, out_dtype, sum1);
    }
}

extern "C" __global__ void quant_matmul_mxfp4_batched(
    const uint8_t* A,
    const uint8_t* Blocks,
    const uint8_t* Scales,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t nb = K >> 5;
    uint32_t total_u = nb * 4u;
    const uint32_t* rb = (const uint32_t*)(Blocks + (size_t)n * (K >> 1));
    const uint8_t* rs = Scales + (size_t)n * nb;
    uint32_t m_cap = (M < 8u) ? M : 8u;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint32_t u = lane; u < total_u; u += 32u) {
        uint32_t b = u >> 2;
        uint32_t s4 = u & 3u;
        float sc = e8m0_to_float(rs[b]);
        uint32_t p = rb[b * 4u + s4];
        float w[8];
        for (uint32_t i = 0u; i < 8u; i++) {
            w[i] = sc * CUDA_FP4_E2M1_LUT[(p >> (i * 4u)) & 0xFu];
        }
        uint32_t k0 = b * 32u + s4 * 8u;
        for (uint32_t m = 0u; m < m_cap; m++) {
            for (uint32_t i = 0u; i < 8u; i++) {
                acc[m] += load_elem(A, m * K + k0 + i, a_dtype) * w[i];
            }
        }
    }
    for (uint32_t m = 0u; m < m_cap; m++) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, s);
    }
}

extern "C" __global__ void quant_gemm_mxfp4(
    const uint8_t* A,
    const uint8_t* Blocks,
    const uint8_t* Scales,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t row0 = blockIdx.y * 32u;
    uint32_t col0 = blockIdx.x * 32u;
    uint32_t lr = tid >> 2;
    uint32_t lc4 = tid & 3u;
    uint32_t lc8 = lc4 << 3;
    uint32_t gm = row0 + lr;
    uint32_t gn = col0 + lr;
    uint32_t nb = K >> 5;
    const uint32_t* rb = (gn < N) ? (const uint32_t*)(Blocks + (size_t)gn * (K >> 1)) : (const uint32_t*)Blocks;
    const uint8_t* rs = (gn < N) ? (Scales + (size_t)gn * nb) : Scales;
    uint32_t out_r = tid >> 2;
    uint32_t out_c = (tid & 3u) << 3;
    float acc[8];
    for (uint32_t i = 0u; i < 8u; i++) acc[i] = 0.0f;

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t k0 = b * 32u;
        for (uint32_t i = 0u; i < 8u; i++) {
            As[lr][lc8 + i] = (gm < M && (k0 + lc8 + i) < K) ? load_elem(A, (size_t)gm * K + k0 + lc8 + i, a_dtype) : 0.0f;
        }
        if (gn < N) {
            float sc = e8m0_to_float(rs[b]);
            uint32_t p = rb[b * 4u + lc4];
            for (uint32_t i = 0u; i < 8u; i++) {
                Bs[lr][lc8 + i] = sc * CUDA_FP4_E2M1_LUT[(p >> (i * 4u)) & 0xFu];
            }
        } else {
            for (uint32_t i = 0u; i < 8u; i++) Bs[lr][lc8 + i] = 0.0f;
        }
        __syncthreads();
        for (uint32_t kk = 0u; kk < 32u; kk++) {
            float va = As[out_r][kk];
            for (uint32_t c = 0u; c < 8u; c++) acc[c] += va * Bs[out_c + c][kk];
        }
        __syncthreads();
    }
    uint32_t out_gm = row0 + out_r;
    if (out_gm < M) {
        for (uint32_t c = 0u; c < 8u; c++) {
            uint32_t out_gn = col0 + out_c + c;
            if (out_gn < N) store_elem(C, (size_t)out_gm * N + out_gn, out_dtype, acc[c]);
        }
    }
}

extern "C" __global__ void quant_matmul_mxfp4(
    const uint8_t* A,
    const uint8_t* Blocks,
    const uint8_t* Scales,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int out_dtype
) {
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (m >= M || n >= N) return;

    uint32_t lane = threadIdx.x;
    uint32_t nb = K / 32u;
    const uint8_t* row_blk = Blocks + (size_t)n * (K / 2u);
    const uint8_t* row_sc = Scales + (size_t)n * nb;
    uint32_t a_base = m * K;

    float sum = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        float sc = e8m0_to_float(row_sc[b]);
        uint32_t base_b = b * 16u;
        uint32_t base_k = a_base + b * 32u;
        float bsum = 0.0f;
        for (uint32_t l = 0u; l < 16u; l++) {
            uint8_t bv = row_blk[base_b + l];
            bsum += load_elem(A, base_k + l * 2u, a_dtype) * CUDA_FP4_E2M1_LUT[bv & 0xFu]
                  + load_elem(A, base_k + l * 2u + 1u, a_dtype) * CUDA_FP4_E2M1_LUT[(bv >> 4) & 0xFu];
        }
        sum += bsum * sc;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, sum);
}

// ============================================================================
// FP8 E4M3FN Weight-Only & W8A8 FP8 Tensor Core Kernels
// ============================================================================
extern "C" __global__ void quant_matmul_fp8_vec1(
    const uint8_t* A,
    const uint8_t* W,
    const uint8_t* scale_inv,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t block_rows,
    uint32_t block_cols,
    uint32_t scale_elems,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
    (void)M;
    uint32_t n0 = (blockIdx.x * 4u + threadIdx.y) * 4u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u) < N, has2 = (n0 + 2u) < N, has3 = (n0 + 3u) < N;
    uint32_t lane = threadIdx.x;
    uint32_t k4 = K >> 2;
    const uint32_t* w0 = (const uint32_t*)(W + (size_t)n0 * K);
    const uint32_t* w1 = (const uint32_t*)(W + (size_t)(has1 ? n0 + 1u : n0) * K);
    const uint32_t* w2 = (const uint32_t*)(W + (size_t)(has2 ? n0 + 2u : n0) * K);
    const uint32_t* w3 = (const uint32_t*)(W + (size_t)(has3 ? n0 + 3u : n0) * K);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    bool block_sc = (block_rows != 0u && block_cols != 0u);
    uint32_t sc_cols = block_sc ? ((K + block_cols - 1u) / block_cols) : 1u;
    uint32_t rb0 = block_sc ? (n0 / block_rows) : 0u;
    uint32_t rb1 = block_sc ? ((has1 ? n0 + 1u : n0) / block_rows) : 0u;
    uint32_t rb2 = block_sc ? ((has2 ? n0 + 2u : n0) / block_rows) : 0u;
    uint32_t rb3 = block_sc ? ((has3 ? n0 + 3u : n0) / block_rows) : 0u;

    if ((K & 3u) == 0u && (!block_sc || (block_cols & 3u) == 0u)) {
        for (uint32_t i = lane; i < k4; i += 32u) {
            uint32_t k0 = i * 4u;
            float a0 = load_elem(A, k0, a_dtype), a1 = load_elem(A, k0 + 1u, a_dtype);
            float a2 = load_elem(A, k0 + 2u, a_dtype), a3 = load_elem(A, k0 + 3u, a_dtype);
            uint32_t cb = block_sc ? (k0 / block_cols) : 0u;
            float sc0 = block_sc ? load_elem(scale_inv, rb0 * sc_cols + cb, scale_dtype) : 1.0f;
            uint32_t p0 = w0[i];
            s0 += sc0 * (a0 * fp8_e4m3_to_float_lut(p0 & 0xFFu)
                       + a1 * fp8_e4m3_to_float_lut((p0 >> 8) & 0xFFu)
                       + a2 * fp8_e4m3_to_float_lut((p0 >> 16) & 0xFFu)
                       + a3 * fp8_e4m3_to_float_lut(p0 >> 24));
            if (has1) {
                float sc1 = block_sc ? load_elem(scale_inv, rb1 * sc_cols + cb, scale_dtype) : 1.0f;
                uint32_t p1 = w1[i];
                s1 += sc1 * (a0 * fp8_e4m3_to_float_lut(p1 & 0xFFu)
                           + a1 * fp8_e4m3_to_float_lut((p1 >> 8) & 0xFFu)
                           + a2 * fp8_e4m3_to_float_lut((p1 >> 16) & 0xFFu)
                           + a3 * fp8_e4m3_to_float_lut(p1 >> 24));
            }
            if (has2) {
                float sc2 = block_sc ? load_elem(scale_inv, rb2 * sc_cols + cb, scale_dtype) : 1.0f;
                uint32_t p2 = w2[i];
                s2 += sc2 * (a0 * fp8_e4m3_to_float_lut(p2 & 0xFFu)
                           + a1 * fp8_e4m3_to_float_lut((p2 >> 8) & 0xFFu)
                           + a2 * fp8_e4m3_to_float_lut((p2 >> 16) & 0xFFu)
                           + a3 * fp8_e4m3_to_float_lut(p2 >> 24));
            }
            if (has3) {
                float sc3 = block_sc ? load_elem(scale_inv, rb3 * sc_cols + cb, scale_dtype) : 1.0f;
                uint32_t p3 = w3[i];
                s3 += sc3 * (a0 * fp8_e4m3_to_float_lut(p3 & 0xFFu)
                           + a1 * fp8_e4m3_to_float_lut((p3 >> 8) & 0xFFu)
                           + a2 * fp8_e4m3_to_float_lut((p3 >> 16) & 0xFFu)
                           + a3 * fp8_e4m3_to_float_lut(p3 >> 24));
            }
        }
    } else {
        for (uint32_t k = lane; k < K; k += 32u) {
            float va = load_elem(A, k, a_dtype);
            uint32_t cb = block_sc ? (k / block_cols) : 0u;
            s0 += va * fp8_e4m3_to_float_lut(W[(size_t)n0 * K + k]) * (block_sc ? load_elem(scale_inv, rb0 * sc_cols + cb, scale_dtype) : 1.0f);
            if (has1) s1 += va * fp8_e4m3_to_float_lut(W[(size_t)(n0 + 1u) * K + k]) * (block_sc ? load_elem(scale_inv, rb1 * sc_cols + cb, scale_dtype) : 1.0f);
            if (has2) s2 += va * fp8_e4m3_to_float_lut(W[(size_t)(n0 + 2u) * K + k]) * (block_sc ? load_elem(scale_inv, rb2 * sc_cols + cb, scale_dtype) : 1.0f);
            if (has3) s3 += va * fp8_e4m3_to_float_lut(W[(size_t)(n0 + 3u) * K + k]) * (block_sc ? load_elem(scale_inv, rb3 * sc_cols + cb, scale_dtype) : 1.0f);
        }
    }
    float m0 = block_sc ? 1.0f : ((scale_elems == 1u) ? load_elem(scale_inv, 0u, scale_dtype) : load_elem(scale_inv, n0, scale_dtype));
    float m1 = block_sc ? 1.0f : ((scale_elems == 1u) ? m0 : (has1 ? load_elem(scale_inv, n0 + 1u, scale_dtype) : m0));
    float m2 = block_sc ? 1.0f : ((scale_elems == 1u) ? m0 : (has2 ? load_elem(scale_inv, n0 + 2u, scale_dtype) : m0));
    float m3 = block_sc ? 1.0f : ((scale_elems == 1u) ? m0 : (has3 ? load_elem(scale_inv, n0 + 3u, scale_dtype) : m0));
    s0 = warp_reduce_sum(s0) * m0;
    s1 = warp_reduce_sum(s1) * m1;
    s2 = warp_reduce_sum(s2) * m2;
    s3 = warp_reduce_sum(s3) * m3;
    if (lane == 0u) {
        store_elem(C, n0, out_dtype, s0);
        if (has1) store_elem(C, n0 + 1u, out_dtype, s1);
        if (has2) store_elem(C, n0 + 2u, out_dtype, s2);
        if (has3) store_elem(C, n0 + 3u, out_dtype, s3);
    }
}

extern "C" __global__ void quant_matmul_fp8_batched(
    const uint8_t* A,
    const uint8_t* W,
    const uint8_t* scale_inv,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t block_rows,
    uint32_t block_cols,
    uint32_t scale_elems,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t m_cap = (M < 8u) ? M : 8u;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    bool block_sc = (block_rows != 0u && block_cols != 0u);
    uint32_t sc_cols = block_sc ? ((K + block_cols - 1u) / block_cols) : 1u;
    uint32_t rb = block_sc ? (n / block_rows) : 0u;
    size_t w_base = (size_t)n * K;

    for (uint32_t k = lane; k < K; k += 32u) {
        float vw = fp8_e4m3_to_float_lut(W[w_base + k]);
        if (block_sc) vw *= load_elem(scale_inv, rb * sc_cols + (k / block_cols), scale_dtype);
        for (uint32_t m = 0u; m < m_cap; m++) acc[m] += load_elem(A, m * K + k, a_dtype) * vw;
    }
    float row_sc = block_sc ? 1.0f : ((scale_elems == 1u) ? load_elem(scale_inv, 0u, scale_dtype) : load_elem(scale_inv, n, scale_dtype));
    for (uint32_t m = 0u; m < m_cap; m++) {
        float s = warp_reduce_sum(acc[m]) * row_sc;
        if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, s);
    }
}

extern "C" __global__ void quant_gemm_fp8(
    const uint8_t* A,
    const uint8_t* W,
    const uint8_t* scale_inv,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t block_rows,
    uint32_t block_cols,
    uint32_t scale_elems,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t row0 = blockIdx.y * 32u;
    uint32_t col0 = blockIdx.x * 32u;
    uint32_t lr = tid >> 2;
    uint32_t lc8 = (tid & 3u) << 3;
    uint32_t gm = row0 + lr;
    uint32_t gn = col0 + lr;
    bool block_sc = (block_rows != 0u && block_cols != 0u);
    uint32_t sc_cols = block_sc ? ((K + block_cols - 1u) / block_cols) : 1u;
    uint32_t rb = block_sc ? (gn / block_rows) : 0u;
    uint32_t out_r = tid >> 2;
    uint32_t out_c = (tid & 3u) << 3;
    float acc[8];
    for (uint32_t i = 0u; i < 8u; i++) acc[i] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        for (uint32_t i = 0u; i < 8u; i++) {
            uint32_t gk = k0 + lc8 + i;
            As[lr][lc8 + i] = (gm < M && gk < K) ? load_elem(A, (size_t)gm * K + gk, a_dtype) : 0.0f;
            if (gn < N && gk < K) {
                float wv = fp8_e4m3_to_float_lut(W[(size_t)gn * K + gk]);
                if (block_sc) wv *= load_elem(scale_inv, rb * sc_cols + (gk / block_cols), scale_dtype);
                Bs[lr][lc8 + i] = wv;
            } else {
                Bs[lr][lc8 + i] = 0.0f;
            }
        }
        __syncthreads();
        for (uint32_t kk = 0u; kk < 32u; kk++) {
            float va = As[out_r][kk];
            for (uint32_t c = 0u; c < 8u; c++) acc[c] += va * Bs[out_c + c][kk];
        }
        __syncthreads();
    }
    uint32_t out_gm = row0 + out_r;
    if (out_gm < M) {
        for (uint32_t c = 0u; c < 8u; c++) {
            uint32_t out_gn = col0 + out_c + c;
            if (out_gn < N) {
                float v = acc[c];
                if (!block_sc) {
                    float w_sc = (scale_elems == 1u) ? load_elem(scale_inv, 0u, scale_dtype) : load_elem(scale_inv, out_gn, scale_dtype);
                    v *= w_sc;
                }
                store_elem(C, (size_t)out_gm * N + out_gn, out_dtype, v);
            }
        }
    }
}

extern "C" __global__ void quant_matmul_fp8(
    const uint8_t* A,
    const uint8_t* W,
    const uint8_t* scale_inv,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t block_rows,
    uint32_t block_cols,
    uint32_t scale_elems,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (m >= M || n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t a_base = m * K;
    size_t w_base = (size_t)n * K;

    float sum = 0.0f;
    if (block_rows == 0u || block_cols == 0u) {
        float sc = (scale_elems == 1u) ? load_elem(scale_inv, 0u, scale_dtype) : load_elem(scale_inv, n, scale_dtype);
        for (uint32_t k = lane; k < K; k += 32u) {
            sum += load_elem(A, a_base + k, a_dtype) * fp8_e4m3_to_float_lut(W[w_base + k]);
        }
        sum = warp_reduce_sum(sum) * sc;
    } else {
        uint32_t sc_cols = (K + block_cols - 1u) / block_cols;
        uint32_t rb = n / block_rows;
        for (uint32_t k = lane; k < K; k += 32u) {
            uint32_t cb = k / block_cols;
            float sc = load_elem(scale_inv, rb * sc_cols + cb, scale_dtype);
            sum += load_elem(A, a_base + k, a_dtype) * fp8_e4m3_to_float_lut(W[w_base + k]) * sc;
        }
        sum = warp_reduce_sum(sum);
    }
    if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, sum);
}

__device__ __forceinline__ float fp8_dot16_vec(
    const uint8_t* A,
    uint32_t k0,
    uint4 w_vec,
    int a_dtype
) {
    float a[16];
    if (a_dtype == DTYPE_BF16) {
        const uint4* a4 = (const uint4*)(A + (size_t)k0 * 2u);
        uint4 x0 = a4[0], x1 = a4[1];
        a[0] = __uint_as_float(x0.x << 16);  a[1] = __uint_as_float(x0.x & 0xFFFF0000u);
        a[2] = __uint_as_float(x0.y << 16);  a[3] = __uint_as_float(x0.y & 0xFFFF0000u);
        a[4] = __uint_as_float(x0.z << 16);  a[5] = __uint_as_float(x0.z & 0xFFFF0000u);
        a[6] = __uint_as_float(x0.w << 16);  a[7] = __uint_as_float(x0.w & 0xFFFF0000u);
        a[8] = __uint_as_float(x1.x << 16);  a[9] = __uint_as_float(x1.x & 0xFFFF0000u);
        a[10] = __uint_as_float(x1.y << 16); a[11] = __uint_as_float(x1.y & 0xFFFF0000u);
        a[12] = __uint_as_float(x1.z << 16); a[13] = __uint_as_float(x1.z & 0xFFFF0000u);
        a[14] = __uint_as_float(x1.w << 16); a[15] = __uint_as_float(x1.w & 0xFFFF0000u);
    } else if (a_dtype == DTYPE_F16) {
        const uint4* a4 = (const uint4*)(A + (size_t)k0 * 2u);
        uint4 x0 = a4[0], x1 = a4[1];
        const uint16_t* h0 = (const uint16_t*)&x0;
        const uint16_t* h1 = (const uint16_t*)&x1;
        for (int i = 0; i < 8; i++) {
            a[i] = f16_bits_to_f32(h0[i]);
            a[8 + i] = f16_bits_to_f32(h1[i]);
        }
    } else {
        for (int i = 0; i < 16; i++) a[i] = load_elem(A, k0 + (uint32_t)i, a_dtype);
    }
    uint32_t w0 = w_vec.x, w1 = w_vec.y, w2 = w_vec.z, w3 = w_vec.w;
    float s = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t p[8] = {
        quant_fp8x2_to_half2((uint16_t)(w0 & 0xFFFFu)),
        quant_fp8x2_to_half2((uint16_t)(w0 >> 16)),
        quant_fp8x2_to_half2((uint16_t)(w1 & 0xFFFFu)),
        quant_fp8x2_to_half2((uint16_t)(w1 >> 16)),
        quant_fp8x2_to_half2((uint16_t)(w2 & 0xFFFFu)),
        quant_fp8x2_to_half2((uint16_t)(w2 >> 16)),
        quant_fp8x2_to_half2((uint16_t)(w3 & 0xFFFFu)),
        quant_fp8x2_to_half2((uint16_t)(w3 >> 16)),
    };
    for (int i = 0; i < 8; i++) {
        s += a[i * 2] * f16_bits_to_f32((uint16_t)(p[i] & 0xFFFFu))
           + a[i * 2 + 1] * f16_bits_to_f32((uint16_t)(p[i] >> 16));
    }
#else
    const uint8_t* wb = (const uint8_t*)&w_vec;
    for (int i = 0; i < 16; i++) s += a[i] * fp8_e4m3_to_float_lut(wb[i]);
#endif
    return s;
}

__device__ __forceinline__ void fp8_dot4_pair(
    float f0, float f1, float f2, float f3,
    uint32_t w0_4,
    uint32_t w1_4,
    bool has1,
    float& loc0,
    float& loc1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t p0 = quant_fp8x2_to_half2((uint16_t)(w0_4 & 0xFFFFu));
    uint32_t p1 = quant_fp8x2_to_half2((uint16_t)(w0_4 >> 16));
    loc0 += f0 * f16_bits_to_f32((uint16_t)(p0 & 0xFFFFu))
          + f1 * f16_bits_to_f32((uint16_t)(p0 >> 16))
          + f2 * f16_bits_to_f32((uint16_t)(p1 & 0xFFFFu))
          + f3 * f16_bits_to_f32((uint16_t)(p1 >> 16));
    if (has1) {
        uint32_t q0 = quant_fp8x2_to_half2((uint16_t)(w1_4 & 0xFFFFu));
        uint32_t q1 = quant_fp8x2_to_half2((uint16_t)(w1_4 >> 16));
        loc1 += f0 * f16_bits_to_f32((uint16_t)(q0 & 0xFFFFu))
              + f1 * f16_bits_to_f32((uint16_t)(q0 >> 16))
              + f2 * f16_bits_to_f32((uint16_t)(q1 & 0xFFFFu))
              + f3 * f16_bits_to_f32((uint16_t)(q1 >> 16));
    }
#else
    loc0 += f0 * fp8_e4m3_to_float_lut((uint8_t)(w0_4 & 0xFFu))
          + f1 * fp8_e4m3_to_float_lut((uint8_t)((w0_4 >> 8) & 0xFFu))
          + f2 * fp8_e4m3_to_float_lut((uint8_t)((w0_4 >> 16) & 0xFFu))
          + f3 * fp8_e4m3_to_float_lut((uint8_t)(w0_4 >> 24));
    if (has1) {
        loc1 += f0 * fp8_e4m3_to_float_lut((uint8_t)(w1_4 & 0xFFu))
              + f1 * fp8_e4m3_to_float_lut((uint8_t)((w1_4 >> 8) & 0xFFu))
              + f2 * fp8_e4m3_to_float_lut((uint8_t)((w1_4 >> 16) & 0xFFu))
              + f3 * fp8_e4m3_to_float_lut((uint8_t)(w1_4 >> 24));
    }
#endif
}

__device__ __forceinline__ void fp8_dot16_vec2(
    const uint8_t* __restrict__ A,
    uint32_t k0,
    uint4 wv0,
    uint4 wv1,
    bool has1,
    float sc,
    int a_dtype,
    float& sum0,
    float& sum1
) {
    float loc0 = 0.0f;
    float loc1 = 0.0f;
    if (a_dtype == DTYPE_BF16) {
        const uint4* a4 = (const uint4*)(A + (size_t)k0 * 2u);
        uint4 x0 = a4[0];
        fp8_dot4_pair(
            __uint_as_float(x0.x << 16), __uint_as_float(x0.x & 0xFFFF0000u),
            __uint_as_float(x0.y << 16), __uint_as_float(x0.y & 0xFFFF0000u),
            wv0.x, wv1.x, has1, loc0, loc1);
        fp8_dot4_pair(
            __uint_as_float(x0.z << 16), __uint_as_float(x0.z & 0xFFFF0000u),
            __uint_as_float(x0.w << 16), __uint_as_float(x0.w & 0xFFFF0000u),
            wv0.y, wv1.y, has1, loc0, loc1);
        uint4 x1 = a4[1];
        fp8_dot4_pair(
            __uint_as_float(x1.x << 16), __uint_as_float(x1.x & 0xFFFF0000u),
            __uint_as_float(x1.y << 16), __uint_as_float(x1.y & 0xFFFF0000u),
            wv0.z, wv1.z, has1, loc0, loc1);
        fp8_dot4_pair(
            __uint_as_float(x1.z << 16), __uint_as_float(x1.z & 0xFFFF0000u),
            __uint_as_float(x1.w << 16), __uint_as_float(x1.w & 0xFFFF0000u),
            wv0.w, wv1.w, has1, loc0, loc1);
    } else if (a_dtype == DTYPE_F16) {
        const uint4* a4 = (const uint4*)(A + (size_t)k0 * 2u);
        uint4 x0 = a4[0];
        fp8_dot4_pair(
            f16_bits_to_f32((uint16_t)(x0.x & 0xFFFFu)), f16_bits_to_f32((uint16_t)(x0.x >> 16)),
            f16_bits_to_f32((uint16_t)(x0.y & 0xFFFFu)), f16_bits_to_f32((uint16_t)(x0.y >> 16)),
            wv0.x, wv1.x, has1, loc0, loc1);
        fp8_dot4_pair(
            f16_bits_to_f32((uint16_t)(x0.z & 0xFFFFu)), f16_bits_to_f32((uint16_t)(x0.z >> 16)),
            f16_bits_to_f32((uint16_t)(x0.w & 0xFFFFu)), f16_bits_to_f32((uint16_t)(x0.w >> 16)),
            wv0.y, wv1.y, has1, loc0, loc1);
        uint4 x1 = a4[1];
        fp8_dot4_pair(
            f16_bits_to_f32((uint16_t)(x1.x & 0xFFFFu)), f16_bits_to_f32((uint16_t)(x1.x >> 16)),
            f16_bits_to_f32((uint16_t)(x1.y & 0xFFFFu)), f16_bits_to_f32((uint16_t)(x1.y >> 16)),
            wv0.z, wv1.z, has1, loc0, loc1);
        fp8_dot4_pair(
            f16_bits_to_f32((uint16_t)(x1.z & 0xFFFFu)), f16_bits_to_f32((uint16_t)(x1.z >> 16)),
            f16_bits_to_f32((uint16_t)(x1.w & 0xFFFFu)), f16_bits_to_f32((uint16_t)(x1.w >> 16)),
            wv0.w, wv1.w, has1, loc0, loc1);
    } else {
        fp8_dot4_pair(
            load_elem(A, k0 + 0u, a_dtype), load_elem(A, k0 + 1u, a_dtype),
            load_elem(A, k0 + 2u, a_dtype), load_elem(A, k0 + 3u, a_dtype),
            wv0.x, wv1.x, has1, loc0, loc1);
        fp8_dot4_pair(
            load_elem(A, k0 + 4u, a_dtype), load_elem(A, k0 + 5u, a_dtype),
            load_elem(A, k0 + 6u, a_dtype), load_elem(A, k0 + 7u, a_dtype),
            wv0.y, wv1.y, has1, loc0, loc1);
        fp8_dot4_pair(
            load_elem(A, k0 + 8u, a_dtype), load_elem(A, k0 + 9u, a_dtype),
            load_elem(A, k0 + 10u, a_dtype), load_elem(A, k0 + 11u, a_dtype),
            wv0.z, wv1.z, has1, loc0, loc1);
        fp8_dot4_pair(
            load_elem(A, k0 + 12u, a_dtype), load_elem(A, k0 + 13u, a_dtype),
            load_elem(A, k0 + 14u, a_dtype), load_elem(A, k0 + 15u, a_dtype),
            wv0.w, wv1.w, has1, loc0, loc1);
    }
    sum0 += loc0 * sc;
    if (has1) sum1 += loc1 * sc;
}

extern "C" __global__ void quant_matmul_fp8_vec1_b128_1w_r2(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ scale_inv,
    uint8_t* __restrict__ C,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t n0 = (blockIdx.x * 4u + wid) * 2u;
    if (n0 >= N) return;
    uint32_t n1 = n0 + 1u;
    bool has1 = (n1 < N);

    uint32_t sc_cols = K >> 7;
    uint32_t rb = n0 >> 7;
    uint32_t k16 = K >> 4;
    const uint4* __restrict__ w0p = (const uint4*)(W + (size_t)n0 * K);
    const uint4* __restrict__ w1p = has1 ? (const uint4*)(W + (size_t)n1 * K) : w0p;
    const uint8_t* __restrict__ sc_row = scale_inv + (size_t)rb * sc_cols * ((scale_dtype == DTYPE_F32) ? 4u : 2u);

    float sum0 = 0.0f, sum1 = 0.0f;
    if (lane < k16) {
        uint4 cur_w0 = w0p[lane];
        uint4 cur_w1 = has1 ? w1p[lane] : cur_w0;
        for (uint32_t i = lane; i < k16; i += 32u) {
            uint32_t next_i = i + 32u;
            uint4 next_w0 = cur_w0;
            uint4 next_w1 = cur_w1;
            if (next_i < k16) {
                next_w0 = w0p[next_i];
                if (has1) next_w1 = w1p[next_i];
            }
            float sc = load_elem(sc_row, i >> 3, scale_dtype);
            fp8_dot16_vec2(A, i * 16u, cur_w0, cur_w1, has1, sc, a_dtype, sum0, sum1);
            cur_w0 = next_w0;
            cur_w1 = next_w1;
        }
    }
    sum0 = warp_reduce_sum(sum0);
    if (has1) sum1 = warp_reduce_sum(sum1);
    if (lane == 0u) {
        store_elem(C, n0, out_dtype, sum0);
        if (has1) store_elem(C, n1, out_dtype, sum1);
    }
}

extern "C" __global__ void quant_matmul_fp8_vec1_b128_4w_r2(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ scale_inv,
    uint8_t* __restrict__ C,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
    uint32_t n0 = blockIdx.x * 2u;
    if (n0 >= N) return;
    uint32_t n1 = n0 + 1u;
    bool has1 = (n1 < N);
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t sc_cols = K >> 7;
    uint32_t rb = n0 >> 7;
    uint32_t k16 = K >> 4;
    const uint4* __restrict__ w0p = (const uint4*)(W + (size_t)n0 * K);
    const uint4* __restrict__ w1p = has1 ? (const uint4*)(W + (size_t)n1 * K) : w0p;
    const uint8_t* __restrict__ sc_row = scale_inv + (size_t)rb * sc_cols * ((scale_dtype == DTYPE_F32) ? 4u : 2u);

    float sum0 = 0.0f, sum1 = 0.0f;
    if (tid < k16) {
        uint4 cur_w0 = w0p[tid];
        uint4 cur_w1 = has1 ? w1p[tid] : cur_w0;
        for (uint32_t i = tid; i < k16; i += 128u) {
            uint32_t next_i = i + 128u;
            uint4 next_w0 = cur_w0;
            uint4 next_w1 = cur_w1;
            if (next_i < k16) {
                next_w0 = w0p[next_i];
                if (has1) next_w1 = w1p[next_i];
            }
            float sc = load_elem(sc_row, i >> 3, scale_dtype);
            fp8_dot16_vec2(A, i * 16u, cur_w0, cur_w1, has1, sc, a_dtype, sum0, sum1);
            cur_w0 = next_w0;
            cur_w1 = next_w1;
        }
    }
    sum0 = warp_reduce_sum(sum0);
    if (has1) sum1 = warp_reduce_sum(sum1);
    __shared__ float s_sum0[4];
    __shared__ float s_sum1[4];
    if (lane == 0u) {
        s_sum0[wid] = sum0;
        if (has1) s_sum1[wid] = sum1;
    }
    __syncthreads();
    if (wid == 0u && lane == 0u) {
        store_elem(C, n0, out_dtype, s_sum0[0] + s_sum0[1] + s_sum0[2] + s_sum0[3]);
        if (has1) store_elem(C, n1, out_dtype, s_sum1[0] + s_sum1[1] + s_sum1[2] + s_sum1[3]);
    }
}

extern "C" __global__ void quant_matmul_fp8_vec1_b128_splitk(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ scale_inv,
    float* __restrict__ C_f32,
    uint32_t N,
    uint32_t K,
    uint32_t split_k,
    int a_dtype,
    int scale_dtype
) {
    uint32_t n0 = blockIdx.x * 2u;
    uint32_t sk_id = blockIdx.y;
    if (n0 >= N || sk_id >= split_k) return;
    uint32_t n1 = n0 + 1u;
    bool has1 = (n1 < N);
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t sc_cols = K >> 7;
    uint32_t rb = n0 >> 7;
    uint32_t kb_start = (sc_cols * sk_id) / split_k;
    uint32_t kb_end = (sc_cols * (sk_id + 1u)) / split_k;
    uint32_t i_start = kb_start << 3;
    uint32_t i_end = kb_end << 3;
    if (i_start >= i_end) return;

    const uint4* __restrict__ w0p = (const uint4*)(W + (size_t)n0 * K);
    const uint4* __restrict__ w1p = has1 ? (const uint4*)(W + (size_t)n1 * K) : w0p;
    const uint8_t* __restrict__ sc_row = scale_inv + (size_t)rb * sc_cols * ((scale_dtype == DTYPE_F32) ? 4u : 2u);

    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint32_t i = i_start + tid; i < i_end; i += 128u) {
        float sc = load_elem(sc_row, i >> 3, scale_dtype);
        uint4 wv0 = w0p[i];
        uint4 wv1 = has1 ? w1p[i] : wv0;
        fp8_dot16_vec2(A, i * 16u, wv0, wv1, has1, sc, a_dtype, sum0, sum1);
    }
    sum0 = warp_reduce_sum(sum0);
    if (has1) sum1 = warp_reduce_sum(sum1);
    __shared__ float s_sum0[4];
    __shared__ float s_sum1[4];
    if (lane == 0u) {
        s_sum0[wid] = sum0;
        if (has1) s_sum1[wid] = sum1;
    }
    __syncthreads();
    if (wid == 0u && lane == 0u) {
        atomicAdd(&C_f32[n0], s_sum0[0] + s_sum0[1] + s_sum0[2] + s_sum0[3]);
        if (has1) atomicAdd(&C_f32[n1], s_sum1[0] + s_sum1[1] + s_sum1[2] + s_sum1[3]);
    }
}

extern "C" __global__ void quant_matmul_fp8_vec1_b128_4w(
    const uint8_t* A,
    const uint8_t* W,
    const uint8_t* scale_inv,
    uint8_t* C,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
    uint32_t n = blockIdx.x;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t sc_cols = K >> 7;
    uint32_t rb = n >> 7;
    uint32_t k16 = K >> 4;
    const uint4* w4 = (const uint4*)(W + (size_t)n * K);
    const uint8_t* sc_row = scale_inv + (size_t)rb * sc_cols * ((scale_dtype == DTYPE_F32) ? 4u : 2u);
    float sum = 0.0f;
    for (uint32_t i = tid; i < k16; i += 128u) {
        float sc = load_elem(sc_row, i >> 3, scale_dtype);
        sum += fp8_dot16_vec(A, i * 16u, w4[i], a_dtype) * sc;
    }
    sum = warp_reduce_sum(sum);
    __shared__ float s_sum[4];
    if (lane == 0u) s_sum[wid] = sum;
    __syncthreads();
    if (wid == 0u && lane == 0u) {
        store_elem(C, n, out_dtype, s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]);
    }
}

extern "C" __global__ void quant_matmul_fp8_vec1_b128_1w(
    const uint8_t* A,
    const uint8_t* W,
    const uint8_t* scale_inv,
    uint8_t* C,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t sc_cols = K >> 7;
    uint32_t rb = n >> 7;
    uint32_t k16 = K >> 4;
    const uint4* w4 = (const uint4*)(W + (size_t)n * K);
    const uint8_t* sc_row = scale_inv + (size_t)rb * sc_cols * ((scale_dtype == DTYPE_F32) ? 4u : 2u);
    float sum = 0.0f;
    for (uint32_t i = lane; i < k16; i += 32u) {
        float sc = load_elem(sc_row, i >> 3, scale_dtype);
        sum += fp8_dot16_vec(A, i * 16u, w4[i], a_dtype) * sc;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) store_elem(C, n, out_dtype, sum);
}

__device__ __forceinline__ float fp8_e4m3_to_float_branchless(uint8_t bits) {
    uint32_t b = (uint32_t)bits;
    uint32_t u = b & 0x7Fu;
    uint32_t sign = (b & 0x80u) << 24;
    uint32_t norm_bits = (((u >> 3) + 120u) << 23) | ((u & 7u) << 20);
    float sub_val = (float)(u & 7u) * 0.001953125f;
    uint32_t sub_bits = __float_as_uint(sub_val);
    uint32_t mag_bits = (u < 8u) ? sub_bits : norm_bits;
    mag_bits = (u == 0x7Fu) ? 0x7FC00000u : mag_bits;
    return __uint_as_float(sign | mag_bits);
}

__device__ __forceinline__ void fp8_dequant16_scaled(uint4 w_vec, float sc, float wf[16]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t h_lo = quant_fp8x2_to_half2((uint16_t)(words[i] & 0xFFFFu));
        uint32_t h_hi = quant_fp8x2_to_half2((uint16_t)(words[i] >> 16));
        wf[i * 4 + 0] = f16_bits_to_f32((uint16_t)(h_lo & 0xFFFFu)) * sc;
        wf[i * 4 + 1] = f16_bits_to_f32((uint16_t)(h_lo >> 16)) * sc;
        wf[i * 4 + 2] = f16_bits_to_f32((uint16_t)(h_hi & 0xFFFFu)) * sc;
        wf[i * 4 + 3] = f16_bits_to_f32((uint16_t)(h_hi >> 16)) * sc;
    }
#else
    const uint8_t* wb = (const uint8_t*)&w_vec;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        wf[i] = fp8_e4m3_to_float_branchless(wb[i]) * sc;
    }
#endif
}

__device__ __forceinline__ float fp8_dot16_bf16_u4(uint4 x0, uint4 x1, const float wf[16]) {
    float s = __uint_as_float(x0.x << 16) * wf[0]
            + __uint_as_float(x0.x & 0xFFFF0000u) * wf[1]
            + __uint_as_float(x0.y << 16) * wf[2]
            + __uint_as_float(x0.y & 0xFFFF0000u) * wf[3]
            + __uint_as_float(x0.z << 16) * wf[4]
            + __uint_as_float(x0.z & 0xFFFF0000u) * wf[5]
            + __uint_as_float(x0.w << 16) * wf[6]
            + __uint_as_float(x0.w & 0xFFFF0000u) * wf[7]
            + __uint_as_float(x1.x << 16) * wf[8]
            + __uint_as_float(x1.x & 0xFFFF0000u) * wf[9]
            + __uint_as_float(x1.y << 16) * wf[10]
            + __uint_as_float(x1.y & 0xFFFF0000u) * wf[11]
            + __uint_as_float(x1.z << 16) * wf[12]
            + __uint_as_float(x1.z & 0xFFFF0000u) * wf[13]
            + __uint_as_float(x1.w << 16) * wf[14]
            + __uint_as_float(x1.w & 0xFFFF0000u) * wf[15];
    return s;
}

__device__ __forceinline__ float fp8_dot16_f16_u4(uint4 x0, uint4 x1, const float wf[16]) {
    const uint16_t* h0 = (const uint16_t*)&x0;
    const uint16_t* h1 = (const uint16_t*)&x1;
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        s += f16_bits_to_f32(h0[i]) * wf[i];
        s += f16_bits_to_f32(h1[i]) * wf[8 + i];
    }
    return s;
}

__device__ __forceinline__ void fp8_store_elem64(uint8_t* base, size_t idx, int dtype, float v) {
    if (dtype == DTYPE_F32) ((float*)base)[idx] = v;
    else if (dtype == DTYPE_F16) ((uint16_t*)base)[idx] = f32_to_f16_bits(v);
    else if (dtype == DTYPE_BF16) ((uint16_t*)base)[idx] = f32_to_bf16_bits(v);
    else if (dtype == DTYPE_F8E4M3) base[idx] = float_to_fp8_e4m3(v);
}

extern "C" __global__ void quant_matmul_fp8_vec_m_b128_4w(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ scale_inv,
    uint8_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
    uint32_t n = blockIdx.x;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t m_cap = (M < 8u) ? M : 8u;
    uint32_t sc_cols = K >> 7;
    uint32_t rb = n >> 7;
    uint32_t k16 = K >> 4;
    const uint4* __restrict__ w4 = (const uint4*)(W + (size_t)n * K);
    const uint8_t* __restrict__ sc_row = scale_inv + (size_t)rb * sc_cols * ((scale_dtype == DTYPE_F32) ? 4u : 2u);

    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t i = tid; i < k16; i += 128u) {
        uint4 w_vec = w4[i];
        float sc = load_elem(sc_row, i >> 3, scale_dtype);
        float wf[16];
        fp8_dequant16_scaled(w_vec, sc, wf);
        uint32_t k0 = i * 16u;
        if (a_dtype == DTYPE_BF16) {
            for (uint32_t m = 0u; m < m_cap; m++) {
                const uint4* a4 = (const uint4*)(A + ((size_t)m * K + k0) * 2u);
                sum[m] += fp8_dot16_bf16_u4(a4[0], a4[1], wf);
            }
        } else if (a_dtype == DTYPE_F16) {
            for (uint32_t m = 0u; m < m_cap; m++) {
                const uint4* a4 = (const uint4*)(A + ((size_t)m * K + k0) * 2u);
                sum[m] += fp8_dot16_f16_u4(a4[0], a4[1], wf);
            }
        } else {
            for (uint32_t m = 0u; m < m_cap; m++) {
                const float* af = (const float*)(A + ((size_t)m * K + k0) * 4u);
                for (int j = 0; j < 16; j++) sum[m] += af[j] * wf[j];
            }
        }
    }
    __shared__ float s_sum[4][8];
    for (uint32_t m = 0u; m < m_cap; m++) {
        float s = warp_reduce_sum(sum[m]);
        if (lane == 0u) s_sum[wid][m] = s;
    }
    __syncthreads();
    if (wid == 0u && lane < m_cap) {
        float tot = s_sum[0][lane] + s_sum[1][lane] + s_sum[2][lane] + s_sum[3][lane];
        fp8_store_elem64(C, (size_t)lane * N + n, out_dtype, tot);
    }
}

extern "C" __global__ void quant_matmul_fp8_vec_m_b128_1w(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ scale_inv,
    uint8_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t n = blockIdx.x * 4u + wid;
    bool n_valid = (n < N);
    uint32_t m_cap = (M < 8u) ? M : 8u;
    uint32_t sc_cols = K >> 7;
    uint32_t rb = n_valid ? (n >> 7) : 0u;
    const uint4* __restrict__ w4 = n_valid ? (const uint4*)(W + (size_t)n * K) : (const uint4*)W;
    const uint8_t* __restrict__ sc_row = scale_inv + (size_t)rb * sc_cols * ((scale_dtype == DTYPE_F32) ? 4u : 2u);

    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (a_dtype == DTYPE_BF16 || a_dtype == DTYPE_F16) {
        __shared__ uint4 sA[8][2][32];
        for (uint32_t k0 = 0u; k0 < K; k0 += 512u) {
            uint32_t rem_k = K - k0;
            uint32_t tile_k = (rem_k < 512u) ? rem_k : 512u;
            uint32_t tile_u4 = tile_k >> 3;
            uint32_t total_u4 = m_cap * tile_u4;
            for (uint32_t idx = tid; idx < total_u4; idx += 128u) {
                uint32_t rm = idx / tile_u4;
                uint32_t rc = idx - rm * tile_u4;
                const uint4* ap = (const uint4*)(A + ((size_t)rm * K + k0) * 2u);
                sA[rm][rc & 1u][rc >> 1] = ap[rc];
            }
            __syncthreads();
            if (n_valid) {
                uint32_t chunks = tile_k >> 4;
                if (lane < chunks) {
                    uint32_t wi = (k0 >> 4) + lane;
                    uint4 w_vec = w4[wi];
                    float sc = load_elem(sc_row, wi >> 3, scale_dtype);
                    float wf[16];
                    fp8_dequant16_scaled(w_vec, sc, wf);
                    if (a_dtype == DTYPE_BF16) {
                        for (uint32_t m = 0u; m < m_cap; m++) {
                            sum[m] += fp8_dot16_bf16_u4(sA[m][0][lane], sA[m][1][lane], wf);
                        }
                    } else {
                        for (uint32_t m = 0u; m < m_cap; m++) {
                            sum[m] += fp8_dot16_f16_u4(sA[m][0][lane], sA[m][1][lane], wf);
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else if (n_valid) {
        uint32_t k16 = K >> 4;
        for (uint32_t i = lane; i < k16; i += 32u) {
            uint4 w_vec = w4[i];
            float sc = load_elem(sc_row, i >> 3, scale_dtype);
            float wf[16];
            fp8_dequant16_scaled(w_vec, sc, wf);
            uint32_t k0 = i * 16u;
            for (uint32_t m = 0u; m < m_cap; m++) {
                const float* af = (const float*)(A + ((size_t)m * K + k0) * 4u);
                for (int j = 0; j < 16; j++) sum[m] += af[j] * wf[j];
            }
        }
    }
    if (n_valid) {
        for (uint32_t m = 0u; m < m_cap; m++) {
            float s = warp_reduce_sum(sum[m]);
            if (lane == 0u) fp8_store_elem64(C, (size_t)m * N + n, out_dtype, s);
        }
    }
}

__device__ __forceinline__ void fp8_tc_load_a_tile(
    uint16_t* smem_row,
    const uint8_t* src_row,
    bool row_valid,
    uint32_t gk_base,
    uint32_t K,
    int a_dtype
) {
    if (!row_valid || gk_base + 8u > K) {
        *(uint4*)smem_row = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (a_dtype == DTYPE_F16) {
        uint32_t smem_addr = (uint32_t)__cvta_generic_to_shared(smem_row);
        const uint64_t* sp = (const uint64_t*)(src_row + (size_t)gk_base * 2u);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(sp));
        return;
    }
#endif
    if (a_dtype == DTYPE_BF16) {
        uint4 r = *(const uint4*)(src_row + (size_t)gk_base * 2u);
        *(uint4*)smem_row = make_uint4(
            quant_bf16x2_to_half2(r.x),
            quant_bf16x2_to_half2(r.y),
            quant_bf16x2_to_half2(r.z),
            quant_bf16x2_to_half2(r.w)
        );
        return;
    }
    for (uint32_t i = 0u; i < 8u; i++) {
        smem_row[i] = f32_to_f16_bits(load_elem(src_row, gk_base + i, a_dtype));
    }
}

__device__ __forceinline__ void fp8_tc_load_b_tile(
    uint8_t* smem_dst,
    const uint8_t* W,
    uint32_t gn,
    uint32_t N,
    uint32_t gk,
    uint32_t K
) {
    if (gn < N && gk + 16u <= K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint32_t smem_addr = (uint32_t)__cvta_generic_to_shared(smem_dst);
        const uint64_t* sp = (const uint64_t*)(W + (size_t)gn * K + gk);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(sp));
        return;
#endif
    }
    *(uint4*)smem_dst = make_uint4(0u, 0u, 0u, 0u);
}

extern "C" __global__ void quant_gemm_fp8_tc_small_m(
    const uint8_t* A,
    const uint8_t* W,
    const uint8_t* scale_inv,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t col0 = blockIdx.x * 64u;
    if (col0 >= N) return;

    __shared__ uint16_t As[2][16][72];
    __shared__ uint8_t Bs[2][64][80];

    uint32_t ar = tid >> 3;
    uint32_t ac8 = (tid & 7u) << 3;
    const uint8_t* a_row_ptr = (ar < M) ? (A + (size_t)ar * K * ((a_dtype == DTYPE_F32) ? 4u : 2u)) : A;

    uint32_t br0 = tid >> 2;
    uint32_t bc0 = (tid & 3u) << 4;
    uint32_t br1 = (tid + 128u) >> 2;
    uint32_t bc1 = ((tid + 128u) & 3u) << 4;

    fp8_tc_load_a_tile(&As[0][ar][ac8], a_row_ptr, ar < M, ac8, K, a_dtype);
    fp8_tc_load_b_tile(&Bs[0][br0][bc0], W, col0 + br0, N, bc0, K);
    fp8_tc_load_b_tile(&Bs[0][br1][bc1], W, col0 + br1, N, bc1, K);
    asm volatile("cp.async.commit_group;\n");

    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t n_warp = wid * 16u;
    uint32_t sc_cols = K >> 7;
    uint32_t rb = col0 >> 7;
    const uint8_t* sc_row = scale_inv + (size_t)rb * sc_cols * ((scale_dtype == DTYPE_F32) ? 4u : 2u);

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float blk0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float blk1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint32_t stage = 0u;
    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        uint32_t next_stage = stage ^ 1u;
        if (k0 + 64u < K) {
            fp8_tc_load_a_tile(&As[next_stage][ar][ac8], a_row_ptr, ar < M, k0 + 64u + ac8, K, a_dtype);
            fp8_tc_load_b_tile(&Bs[next_stage][br0][bc0], W, col0 + br0, N, k0 + 64u + bc0, K);
            fp8_tc_load_b_tile(&Bs[next_stage][br1][bc1], W, col0 + br1, N, k0 + 64u + bc1, K);
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();

        for (uint32_t ks = 0u; ks < 4u; ks++) {
            uint32_t ko = ks * 16u;
            uint32_t a0 = *(const uint32_t*)&As[stage][grp][ko + t4 * 2u];
            uint32_t a1 = *(const uint32_t*)&As[stage][grp + 8u][ko + t4 * 2u];
            uint32_t a2 = *(const uint32_t*)&As[stage][grp][ko + 8u + t4 * 2u];
            uint32_t a3 = *(const uint32_t*)&As[stage][grp + 8u][ko + 8u + t4 * 2u];

            uint32_t b0_lo = quant_fp8x2_to_half2(*(const uint16_t*)&Bs[stage][n_warp + grp][ko + t4 * 2u]);
            uint32_t b0_hi = quant_fp8x2_to_half2(*(const uint16_t*)&Bs[stage][n_warp + grp][ko + 8u + t4 * 2u]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(blk0[0]), "=f"(blk0[1]), "=f"(blk0[2]), "=f"(blk0[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b0_hi),
                  "f"(blk0[0]), "f"(blk0[1]), "f"(blk0[2]), "f"(blk0[3])
            );

            uint32_t b1_lo = quant_fp8x2_to_half2(*(const uint16_t*)&Bs[stage][n_warp + 8u + grp][ko + t4 * 2u]);
            uint32_t b1_hi = quant_fp8x2_to_half2(*(const uint16_t*)&Bs[stage][n_warp + 8u + grp][ko + 8u + t4 * 2u]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(blk1[0]), "=f"(blk1[1]), "=f"(blk1[2]), "=f"(blk1[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_lo), "r"(b1_hi),
                  "f"(blk1[0]), "f"(blk1[1]), "f"(blk1[2]), "f"(blk1[3])
            );
        }

        if ((k0 & 64u) != 0u) {
            float sc = load_elem(sc_row, k0 >> 7, scale_dtype);
            for (int i = 0; i < 4; i++) {
                acc0[i] += blk0[i] * sc;
                acc1[i] += blk1[i] * sc;
                blk0[i] = 0.0f;
                blk1[i] = 0.0f;
            }
        }
        __syncthreads();
        stage = next_stage;
    }
    asm volatile("cp.async.wait_all;\n");

    uint32_t c0 = col0 + n_warp + t4 * 2u;
    uint32_t c1 = c0 + 8u;
    if (grp < M) {
        size_t r0 = (size_t)grp * N;
        if (c0 < N) store_elem(C, r0 + c0, out_dtype, acc0[0]);
        if (c0 + 1u < N) store_elem(C, r0 + c0 + 1u, out_dtype, acc0[1]);
        if (c1 < N) store_elem(C, r0 + c1, out_dtype, acc1[0]);
        if (c1 + 1u < N) store_elem(C, r0 + c1 + 1u, out_dtype, acc1[1]);
    }
    if ((grp + 8u) < M) {
        size_t r1 = (size_t)(grp + 8u) * N;
        if (c0 < N) store_elem(C, r1 + c0, out_dtype, acc0[2]);
        if (c0 + 1u < N) store_elem(C, r1 + c0 + 1u, out_dtype, acc0[3]);
        if (c1 < N) store_elem(C, r1 + c1, out_dtype, acc1[2]);
        if (c1 + 1u < N) store_elem(C, r1 + c1 + 1u, out_dtype, acc1[3]);
    }
#endif
}

extern "C" __global__ void quant_gemm_fp8_tc(
    const uint8_t* A,
    const uint8_t* W,
    const uint8_t* scale_inv,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int a_dtype,
    int scale_dtype,
    int out_dtype
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t col0 = blockIdx.x * 64u;
    uint32_t row0 = blockIdx.y * 64u;
    if (col0 >= N || row0 >= M) return;

    __shared__ uint16_t As[2][64][72];
    __shared__ uint8_t Bs[2][64][80];

    size_t a_stride = (size_t)K * ((a_dtype == DTYPE_F32) ? 4u : 2u);
    uint32_t br0 = tid >> 2;
    uint32_t bc0 = (tid & 3u) << 4;
    uint32_t br1 = (tid + 128u) >> 2;
    uint32_t bc1 = ((tid + 128u) & 3u) << 4;

    for (uint32_t p = 0u; p < 4u; p++) {
        uint32_t ch = tid + p * 128u;
        uint32_t ar = ch >> 3;
        uint32_t ac8 = (ch & 7u) << 3;
        uint32_t gm = row0 + ar;
        fp8_tc_load_a_tile(&As[0][ar][ac8], A + (size_t)gm * a_stride, gm < M, ac8, K, a_dtype);
    }
    fp8_tc_load_b_tile(&Bs[0][br0][bc0], W, col0 + br0, N, bc0, K);
    fp8_tc_load_b_tile(&Bs[0][br1][bc1], W, col0 + br1, N, bc1, K);
    asm volatile("cp.async.commit_group;\n");

    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t wm = wid >> 1;
    uint32_t wn = wid & 1u;
    uint32_t m_warp = wm * 32u;
    uint32_t n_warp = wn * 32u;
    uint32_t sc_cols = K >> 7;
    uint32_t rb = col0 >> 7;
    const uint8_t* sc_row = scale_inv + (size_t)rb * sc_cols * ((scale_dtype == DTYPE_F32) ? 4u : 2u);

    float acc[2][4][4];
    float blk[2][4][4];
    for (int mi = 0; mi < 2; mi++) {
        for (int ni = 0; ni < 4; ni++) {
            for (int r = 0; r < 4; r++) { acc[mi][ni][r] = 0.0f; blk[mi][ni][r] = 0.0f; }
        }
    }

    uint32_t stage = 0u;
    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        uint32_t next_stage = stage ^ 1u;
        if (k0 + 64u < K) {
            uint32_t nk = k0 + 64u;
            for (uint32_t p = 0u; p < 4u; p++) {
                uint32_t ch = tid + p * 128u;
                uint32_t ar = ch >> 3;
                uint32_t ac8 = (ch & 7u) << 3;
                uint32_t gm = row0 + ar;
                fp8_tc_load_a_tile(&As[next_stage][ar][ac8], A + (size_t)gm * a_stride, gm < M, nk + ac8, K, a_dtype);
            }
            fp8_tc_load_b_tile(&Bs[next_stage][br0][bc0], W, col0 + br0, N, nk + bc0, K);
            fp8_tc_load_b_tile(&Bs[next_stage][br1][bc1], W, col0 + br1, N, nk + bc1, K);
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();

        for (uint32_t ks = 0u; ks < 4u; ks++) {
            uint32_t ko = ks * 16u;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            for (int mi = 0; mi < 2; mi++) {
                uint32_t mr = m_warp + (uint32_t)mi * 16u + grp;
                a0[mi] = *(const uint32_t*)&As[stage][mr][ko + t4 * 2u];
                a1[mi] = *(const uint32_t*)&As[stage][mr + 8u][ko + t4 * 2u];
                a2[mi] = *(const uint32_t*)&As[stage][mr][ko + 8u + t4 * 2u];
                a3[mi] = *(const uint32_t*)&As[stage][mr + 8u][ko + 8u + t4 * 2u];
            }
            for (int ni = 0; ni < 4; ni++) {
                uint32_t nr = n_warp + (uint32_t)ni * 8u + grp;
                uint32_t b0 = quant_fp8x2_to_half2(*(const uint16_t*)&Bs[stage][nr][ko + t4 * 2u]);
                uint32_t b1 = quant_fp8x2_to_half2(*(const uint16_t*)&Bs[stage][nr][ko + 8u + t4 * 2u]);
                for (int mi = 0; mi < 2; mi++) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(blk[mi][ni][0]), "=f"(blk[mi][ni][1]), "=f"(blk[mi][ni][2]), "=f"(blk[mi][ni][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1),
                          "f"(blk[mi][ni][0]), "f"(blk[mi][ni][1]), "f"(blk[mi][ni][2]), "f"(blk[mi][ni][3])
                    );
                }
            }
        }

        if ((k0 & 64u) != 0u) {
            float sc = load_elem(sc_row, k0 >> 7, scale_dtype);
            for (int mi = 0; mi < 2; mi++) {
                for (int ni = 0; ni < 4; ni++) {
                    for (int r = 0; r < 4; r++) {
                        acc[mi][ni][r] += blk[mi][ni][r] * sc;
                        blk[mi][ni][r] = 0.0f;
                    }
                }
            }
        }
        __syncthreads();
        stage = next_stage;
    }
    asm volatile("cp.async.wait_all;\n");

    for (int mi = 0; mi < 2; mi++) {
        uint32_t r0 = row0 + m_warp + (uint32_t)mi * 16u + grp;
        uint32_t r1 = r0 + 8u;
        for (int ni = 0; ni < 4; ni++) {
            uint32_t c0 = col0 + n_warp + (uint32_t)ni * 8u + t4 * 2u;
            if (r0 < M) {
                if (c0 < N) store_elem(C, (size_t)r0 * N + c0, out_dtype, acc[mi][ni][0]);
                if (c0 + 1u < N) store_elem(C, (size_t)r0 * N + c0 + 1u, out_dtype, acc[mi][ni][1]);
            }
            if (r1 < M) {
                if (c0 < N) store_elem(C, (size_t)r1 * N + c0, out_dtype, acc[mi][ni][2]);
                if (c0 + 1u < N) store_elem(C, (size_t)r1 * N + c0 + 1u, out_dtype, acc[mi][ni][3]);
            }
        }
    }
#endif
}

extern "C" __global__ void fp8_zero_f32_kernel(float* __restrict__ Buf, uint32_t N) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) Buf[i] = 0.0f;
}

extern "C" __global__ void fp8_cast_f32_to_out_kernel(
    const float* __restrict__ Src,
    uint8_t* __restrict__ Dst,
    uint32_t N,
    int out_dt
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) fp8_store_elem64(Dst, (size_t)i, out_dt, Src[i]);
}

extern "C" __global__ void quantize_a_fp8_b128_kernel(
    const uint8_t* __restrict__ A,
    uint8_t* __restrict__ OutFp8,
    float* __restrict__ OutScales,
    float* __restrict__ OutScalesT,
    uint32_t M,
    uint32_t K,
    int a_dtype
) {
    uint32_t kb = blockIdx.x;
    uint32_t m = blockIdx.y;
    uint32_t sc_cols = K >> 7;
    if (m >= M || kb >= sc_cols) return;
    uint32_t lane = threadIdx.x;
    uint32_t k0 = kb << 7;
    size_t elem_off = (size_t)m * K + k0 + lane * 4u;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (a_dtype == DTYPE_BF16) {
        uint2 r = *(const uint2*)(A + elem_off * 2u);
        v0 = __uint_as_float(r.x << 16);
        v1 = __uint_as_float(r.x & 0xFFFF0000u);
        v2 = __uint_as_float(r.y << 16);
        v3 = __uint_as_float(r.y & 0xFFFF0000u);
    } else if (a_dtype == DTYPE_F16) {
        uint2 r = *(const uint2*)(A + elem_off * 2u);
        v0 = f16_bits_to_f32((uint16_t)(r.x & 0xFFFFu));
        v1 = f16_bits_to_f32((uint16_t)(r.x >> 16));
        v2 = f16_bits_to_f32((uint16_t)(r.y & 0xFFFFu));
        v3 = f16_bits_to_f32((uint16_t)(r.y >> 16));
    } else {
        uint4 r = *(const uint4*)(A + elem_off * 4u);
        v0 = __uint_as_float(r.x);
        v1 = __uint_as_float(r.y);
        v2 = __uint_as_float(r.z);
        v3 = __uint_as_float(r.w);
    }

    float lmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    float rmax = warp_allreduce_max(lmax);
    float sc = fmaxf(rmax / 448.0f, 1e-12f);
    float inv = 1.0f / sc;
    if (lane == 0u) {
        OutScales[(size_t)m * sc_cols + kb] = sc;
        if (OutScalesT != nullptr) {
            OutScalesT[(size_t)kb * M + m] = sc;
        }
    }

    float f0 = v0 * inv, f1 = v1 * inv, f2 = v2 * inv, f3 = v3 * inv;
    uint32_t packed;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t lo16, hi16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo16) : "f"(f1), "f"(f0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi16) : "f"(f3), "f"(f2));
    packed = (uint32_t)lo16 | ((uint32_t)hi16 << 16);
#else
    uint32_t b0 = (uint32_t)float_to_fp8_e4m3(f0);
    uint32_t b1 = (uint32_t)float_to_fp8_e4m3(f1);
    uint32_t b2 = (uint32_t)float_to_fp8_e4m3(f2);
    uint32_t b3 = (uint32_t)float_to_fp8_e4m3(f3);
    packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
    *(uint32_t*)(OutFp8 + elem_off) = packed;
}

__device__ __forceinline__ void fp8_tc_load_fp8_tile(
    uint8_t* smem_dst,
    const uint8_t* __restrict__ src,
    uint32_t row,
    uint32_t rows,
    uint32_t col,
    uint32_t cols
) {
    if (row < rows && col + 16u <= cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint32_t smem_addr = (uint32_t)__cvta_generic_to_shared(smem_dst);
        const uint64_t* sp = (const uint64_t*)(src + (size_t)row * cols + col);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(sp));
        return;
#endif
    }
    *(uint4*)smem_dst = make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ void fp8_mma_m16n8k32(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3])
    );
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void fp8_tc_store_m16n8(
    float* __restrict__ C_f32,
    uint8_t* __restrict__ C,
    uint32_t r0,
    uint32_t c0,
    uint32_t M,
    uint32_t N,
    uint32_t split_k,
    int out_dtype,
    const float acc[4]
) {
    uint32_t r1 = r0 + 8u;
    if (split_k > 1u) {
        if (r0 < M) {
            size_t b0 = (size_t)r0 * N;
            if (c0 < N) atomicAdd(&C_f32[b0 + c0], acc[0]);
            if (c0 + 1u < N) atomicAdd(&C_f32[b0 + c0 + 1u], acc[1]);
        }
        if (r1 < M) {
            size_t b1 = (size_t)r1 * N;
            if (c0 < N) atomicAdd(&C_f32[b1 + c0], acc[2]);
            if (c0 + 1u < N) atomicAdd(&C_f32[b1 + c0 + 1u], acc[3]);
        }
    } else {
        if (r0 < M) {
            size_t b0 = (size_t)r0 * N;
            if (c0 < N) fp8_store_elem64(C, b0 + c0, out_dtype, acc[0]);
            if (c0 + 1u < N) fp8_store_elem64(C, b0 + c0 + 1u, out_dtype, acc[1]);
        }
        if (r1 < M) {
            size_t b1 = (size_t)r1 * N;
            if (c0 < N) fp8_store_elem64(C, b1 + c0, out_dtype, acc[2]);
            if (c0 + 1u < N) fp8_store_elem64(C, b1 + c0 + 1u, out_dtype, acc[3]);
        }
    }
}

extern "C" __global__ void quant_gemm_fp8_tc_sm89_small_m_splitk(
    const uint8_t* __restrict__ A_fp8,
    const float* __restrict__ A_scales,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ scale_inv,
    float* __restrict__ C_f32,
    uint8_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t split_k,
    int scale_dtype,
    int out_dtype
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t sk_id = blockIdx.z;
    uint32_t sc_cols = K >> 7;
    if (sk_id >= sc_cols) return;
    uint32_t col0 = blockIdx.x * 64u;
    if (col0 >= N) return;

    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;

    __shared__ uint8_t As[2][16][144];
    __shared__ uint8_t Bs[2][64][144];

    uint32_t ar = tid >> 3;
    uint32_t ac = (tid & 7u) << 4;
    uint32_t k0_init = sk_id << 7;
    fp8_tc_load_fp8_tile(&As[0][ar][ac], A_fp8, ar, M, k0_init + ac, K);
    for (uint32_t p = 0u; p < 4u; p++) {
        uint32_t ch = tid + p * 128u;
        uint32_t br = ch >> 3;
        uint32_t bc = (ch & 7u) << 4;
        fp8_tc_load_fp8_tile(&Bs[0][br][bc], W, col0 + br, N, k0_init + bc, K);
    }
    asm volatile("cp.async.commit_group;\n");

    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t n_warp = wid * 16u;
    uint32_t rb = col0 >> 7;
    const uint8_t* __restrict__ sc_row = scale_inv + (size_t)rb * sc_cols * ((scale_dtype == DTYPE_F32) ? 4u : 2u);

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float blk0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float blk1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint32_t stage = 0u;
    for (uint32_t kb = sk_id; kb < sc_cols; kb += split_k) {
        uint32_t next_stage = stage ^ 1u;
        uint32_t next_kb = kb + split_k;
        if (next_kb < sc_cols) {
            uint32_t nk = next_kb << 7;
            fp8_tc_load_fp8_tile(&As[next_stage][ar][ac], A_fp8, ar, M, nk + ac, K);
            for (uint32_t p = 0u; p < 4u; p++) {
                uint32_t ch = tid + p * 128u;
                uint32_t br = ch >> 3;
                uint32_t bc = (ch & 7u) << 4;
                fp8_tc_load_fp8_tile(&Bs[next_stage][br][bc], W, col0 + br, N, nk + bc, K);
            }
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();

        for (uint32_t ks = 0u; ks < 4u; ks++) {
            uint32_t ko = ks * 32u;
            uint32_t a0 = *(const uint32_t*)&As[stage][grp][ko + t4 * 4u];
            uint32_t a1 = *(const uint32_t*)&As[stage][grp + 8u][ko + t4 * 4u];
            uint32_t a2 = *(const uint32_t*)&As[stage][grp][ko + 16u + t4 * 4u];
            uint32_t a3 = *(const uint32_t*)&As[stage][grp + 8u][ko + 16u + t4 * 4u];

            uint32_t b0_lo = *(const uint32_t*)&Bs[stage][n_warp + grp][ko + t4 * 4u];
            uint32_t b0_hi = *(const uint32_t*)&Bs[stage][n_warp + grp][ko + 16u + t4 * 4u];
            fp8_mma_m16n8k32(blk0, a0, a1, a2, a3, b0_lo, b0_hi);

            uint32_t b1_lo = *(const uint32_t*)&Bs[stage][n_warp + 8u + grp][ko + t4 * 4u];
            uint32_t b1_hi = *(const uint32_t*)&Bs[stage][n_warp + 8u + grp][ko + 16u + t4 * 4u];
            fp8_mma_m16n8k32(blk1, a0, a1, a2, a3, b1_lo, b1_hi);
        }

        float wsc = load_elem(sc_row, kb, scale_dtype);
        float asc0 = (grp < M) ? A_scales[(size_t)grp * sc_cols + kb] : 0.0f;
        float asc1 = (grp + 8u < M) ? A_scales[(size_t)(grp + 8u) * sc_cols + kb] : 0.0f;
        float s0 = asc0 * wsc;
        float s1 = asc1 * wsc;
        acc0[0] += blk0[0] * s0; acc0[1] += blk0[1] * s0;
        acc0[2] += blk0[2] * s1; acc0[3] += blk0[3] * s1;
        acc1[0] += blk1[0] * s0; acc1[1] += blk1[1] * s0;
        acc1[2] += blk1[2] * s1; acc1[3] += blk1[3] * s1;
        blk0[0] = 0.0f; blk0[1] = 0.0f; blk0[2] = 0.0f; blk0[3] = 0.0f;
        blk1[0] = 0.0f; blk1[1] = 0.0f; blk1[2] = 0.0f; blk1[3] = 0.0f;

        if (next_kb < sc_cols) {
            __syncthreads();
        }
        stage = next_stage;
    }
    asm volatile("cp.async.wait_all;\n");

    uint32_t c0 = col0 + n_warp + t4 * 2u;
    fp8_tc_store_m16n8(C_f32, C, grp, c0, M, N, split_k, out_dtype, acc0);
    fp8_tc_store_m16n8(C_f32, C, grp, c0 + 8u, M, N, split_k, out_dtype, acc1);
#else
    (void)A_fp8; (void)A_scales; (void)W; (void)scale_inv; (void)C_f32; (void)C;
    (void)M; (void)N; (void)K; (void)split_k; (void)scale_dtype; (void)out_dtype;
#endif
}

extern "C" __global__ void quant_gemm_fp8_tc_sm89_bm32(
    const uint8_t* __restrict__ A_fp8,
    const float* __restrict__ A_scales,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ scale_inv,
    float* __restrict__ C_f32,
    uint8_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t split_k,
    int scale_dtype,
    int out_dtype
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t sk_id = blockIdx.z;
    uint32_t sc_cols = K >> 7;
    if (sk_id >= sc_cols) return;
    uint32_t col0 = blockIdx.x * 64u;
    uint32_t row0 = blockIdx.y * 32u;
    if (col0 >= N || row0 >= M) return;

    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;

    __shared__ uint8_t As[2][32][144];
    __shared__ uint8_t Bs[2][64][144];

    uint32_t k0_init = sk_id << 7;
    for (uint32_t p = 0u; p < 2u; p++) {
        uint32_t ch = tid + p * 128u;
        uint32_t ar = ch >> 3;
        uint32_t ac = (ch & 7u) << 4;
        fp8_tc_load_fp8_tile(&As[0][ar][ac], A_fp8, row0 + ar, M, k0_init + ac, K);
    }
    for (uint32_t p = 0u; p < 4u; p++) {
        uint32_t ch = tid + p * 128u;
        uint32_t br = ch >> 3;
        uint32_t bc = (ch & 7u) << 4;
        fp8_tc_load_fp8_tile(&Bs[0][br][bc], W, col0 + br, N, k0_init + bc, K);
    }
    asm volatile("cp.async.commit_group;\n");

    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t wm = wid >> 1;
    uint32_t wn = wid & 1u;
    uint32_t m_warp = wm * 16u;
    uint32_t n_warp = wn * 32u;
    uint32_t rb = col0 >> 7;
    const uint8_t* __restrict__ sc_row = scale_inv + (size_t)rb * sc_cols * ((scale_dtype == DTYPE_F32) ? 4u : 2u);

    float acc[4][4];
    float blk[4][4];
    for (int ni = 0; ni < 4; ni++) {
        for (int r = 0; r < 4; r++) { acc[ni][r] = 0.0f; blk[ni][r] = 0.0f; }
    }

    uint32_t stage = 0u;
    for (uint32_t kb = sk_id; kb < sc_cols; kb += split_k) {
        uint32_t next_stage = stage ^ 1u;
        uint32_t next_kb = kb + split_k;
        if (next_kb < sc_cols) {
            uint32_t nk = next_kb << 7;
            for (uint32_t p = 0u; p < 2u; p++) {
                uint32_t ch = tid + p * 128u;
                uint32_t ar = ch >> 3;
                uint32_t ac = (ch & 7u) << 4;
                fp8_tc_load_fp8_tile(&As[next_stage][ar][ac], A_fp8, row0 + ar, M, nk + ac, K);
            }
            for (uint32_t p = 0u; p < 4u; p++) {
                uint32_t ch = tid + p * 128u;
                uint32_t br = ch >> 3;
                uint32_t bc = (ch & 7u) << 4;
                fp8_tc_load_fp8_tile(&Bs[next_stage][br][bc], W, col0 + br, N, nk + bc, K);
            }
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();

        uint32_t mr = m_warp + grp;
        for (uint32_t ks = 0u; ks < 4u; ks++) {
            uint32_t ko = ks * 32u;
            uint32_t a0 = *(const uint32_t*)&As[stage][mr][ko + t4 * 4u];
            uint32_t a1 = *(const uint32_t*)&As[stage][mr + 8u][ko + t4 * 4u];
            uint32_t a2 = *(const uint32_t*)&As[stage][mr][ko + 16u + t4 * 4u];
            uint32_t a3 = *(const uint32_t*)&As[stage][mr + 8u][ko + 16u + t4 * 4u];
            for (int ni = 0; ni < 4; ni++) {
                uint32_t nr = n_warp + (uint32_t)ni * 8u + grp;
                uint32_t b0 = *(const uint32_t*)&Bs[stage][nr][ko + t4 * 4u];
                uint32_t b1 = *(const uint32_t*)&Bs[stage][nr][ko + 16u + t4 * 4u];
                fp8_mma_m16n8k32(blk[ni], a0, a1, a2, a3, b0, b1);
            }
        }

        float wsc = load_elem(sc_row, kb, scale_dtype);
        uint32_t gm0 = row0 + mr;
        float asc0 = (gm0 < M) ? A_scales[(size_t)gm0 * sc_cols + kb] : 0.0f;
        float asc1 = (gm0 + 8u < M) ? A_scales[(size_t)(gm0 + 8u) * sc_cols + kb] : 0.0f;
        float s0 = asc0 * wsc;
        float s1 = asc1 * wsc;
        for (int ni = 0; ni < 4; ni++) {
            acc[ni][0] += blk[ni][0] * s0;
            acc[ni][1] += blk[ni][1] * s0;
            acc[ni][2] += blk[ni][2] * s1;
            acc[ni][3] += blk[ni][3] * s1;
            blk[ni][0] = 0.0f; blk[ni][1] = 0.0f; blk[ni][2] = 0.0f; blk[ni][3] = 0.0f;
        }

        if (next_kb < sc_cols) {
            __syncthreads();
        }
        stage = next_stage;
    }
    asm volatile("cp.async.wait_all;\n");

    uint32_t r0 = row0 + m_warp + grp;
    for (int ni = 0; ni < 4; ni++) {
        uint32_t c0 = col0 + n_warp + (uint32_t)ni * 8u + t4 * 2u;
        fp8_tc_store_m16n8(C_f32, C, r0, c0, M, N, split_k, out_dtype, acc[ni]);
    }
#else
    (void)A_fp8; (void)A_scales; (void)W; (void)scale_inv; (void)C_f32; (void)C;
    (void)M; (void)N; (void)K; (void)split_k; (void)scale_dtype; (void)out_dtype;
#endif
}

extern "C" __global__ void quant_gemm_fp8_tc_sm89(
    const uint8_t* __restrict__ A_fp8,
    const float* __restrict__ A_scales,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ scale_inv,
    float* __restrict__ C_f32,
    uint8_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t split_k,
    int scale_dtype,
    int out_dtype
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t sk_id = blockIdx.z;
    uint32_t sc_cols = K >> 7;
    if (sk_id >= sc_cols) return;
    uint32_t col0 = blockIdx.x * 64u;
    uint32_t row0 = blockIdx.y * 64u;
    if (col0 >= N || row0 >= M) return;

    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;

    __shared__ uint8_t As[2][64][144];
    __shared__ uint8_t Bs[2][64][144];

    uint32_t k0_init = sk_id << 7;
    for (uint32_t p = 0u; p < 4u; p++) {
        uint32_t ch = tid + p * 128u;
        uint32_t r = ch >> 3;
        uint32_t c = (ch & 7u) << 4;
        fp8_tc_load_fp8_tile(&As[0][r][c], A_fp8, row0 + r, M, k0_init + c, K);
        fp8_tc_load_fp8_tile(&Bs[0][r][c], W, col0 + r, N, k0_init + c, K);
    }
    asm volatile("cp.async.commit_group;\n");

    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t wm = wid >> 1;
    uint32_t wn = wid & 1u;
    uint32_t m_warp = wm * 32u;
    uint32_t n_warp = wn * 32u;
    uint32_t rb = col0 >> 7;
    const uint8_t* __restrict__ sc_row = scale_inv + (size_t)rb * sc_cols * ((scale_dtype == DTYPE_F32) ? 4u : 2u);

    float acc[2][4][4];
    float blk[2][4][4];
    for (int mi = 0; mi < 2; mi++) {
        for (int ni = 0; ni < 4; ni++) {
            for (int r = 0; r < 4; r++) { acc[mi][ni][r] = 0.0f; blk[mi][ni][r] = 0.0f; }
        }
    }

    uint32_t stage = 0u;
    for (uint32_t kb = sk_id; kb < sc_cols; kb += split_k) {
        uint32_t next_stage = stage ^ 1u;
        uint32_t next_kb = kb + split_k;
        if (next_kb < sc_cols) {
            uint32_t nk = next_kb << 7;
            for (uint32_t p = 0u; p < 4u; p++) {
                uint32_t ch = tid + p * 128u;
                uint32_t r = ch >> 3;
                uint32_t c = (ch & 7u) << 4;
                fp8_tc_load_fp8_tile(&As[next_stage][r][c], A_fp8, row0 + r, M, nk + c, K);
                fp8_tc_load_fp8_tile(&Bs[next_stage][r][c], W, col0 + r, N, nk + c, K);
            }
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();

        for (uint32_t ks = 0u; ks < 4u; ks++) {
            uint32_t ko = ks * 32u;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            for (int mi = 0; mi < 2; mi++) {
                uint32_t mr = m_warp + (uint32_t)mi * 16u + grp;
                a0[mi] = *(const uint32_t*)&As[stage][mr][ko + t4 * 4u];
                a1[mi] = *(const uint32_t*)&As[stage][mr + 8u][ko + t4 * 4u];
                a2[mi] = *(const uint32_t*)&As[stage][mr][ko + 16u + t4 * 4u];
                a3[mi] = *(const uint32_t*)&As[stage][mr + 8u][ko + 16u + t4 * 4u];
            }
            for (int ni = 0; ni < 4; ni++) {
                uint32_t nr = n_warp + (uint32_t)ni * 8u + grp;
                uint32_t b0 = *(const uint32_t*)&Bs[stage][nr][ko + t4 * 4u];
                uint32_t b1 = *(const uint32_t*)&Bs[stage][nr][ko + 16u + t4 * 4u];
                for (int mi = 0; mi < 2; mi++) {
                    fp8_mma_m16n8k32(blk[mi][ni], a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                }
            }
        }

        float wsc = load_elem(sc_row, kb, scale_dtype);
        for (int mi = 0; mi < 2; mi++) {
            uint32_t gm0 = row0 + m_warp + (uint32_t)mi * 16u + grp;
            float asc0 = (gm0 < M) ? A_scales[(size_t)gm0 * sc_cols + kb] : 0.0f;
            float asc1 = (gm0 + 8u < M) ? A_scales[(size_t)(gm0 + 8u) * sc_cols + kb] : 0.0f;
            float s0 = asc0 * wsc;
            float s1 = asc1 * wsc;
            for (int ni = 0; ni < 4; ni++) {
                acc[mi][ni][0] += blk[mi][ni][0] * s0;
                acc[mi][ni][1] += blk[mi][ni][1] * s0;
                acc[mi][ni][2] += blk[mi][ni][2] * s1;
                acc[mi][ni][3] += blk[mi][ni][3] * s1;
                blk[mi][ni][0] = 0.0f;
                blk[mi][ni][1] = 0.0f;
                blk[mi][ni][2] = 0.0f;
                blk[mi][ni][3] = 0.0f;
            }
        }

        if (next_kb < sc_cols) {
            __syncthreads();
        }
        stage = next_stage;
    }
    asm volatile("cp.async.wait_all;\n");

    for (int mi = 0; mi < 2; mi++) {
        uint32_t r0 = row0 + m_warp + (uint32_t)mi * 16u + grp;
        for (int ni = 0; ni < 4; ni++) {
            uint32_t c0 = col0 + n_warp + (uint32_t)ni * 8u + t4 * 2u;
            fp8_tc_store_m16n8(C_f32, C, r0, c0, M, N, split_k, out_dtype, acc[mi][ni]);
        }
    }
#else
    (void)A_fp8; (void)A_scales; (void)W; (void)scale_inv; (void)C_f32; (void)C;
    (void)M; (void)N; (void)K; (void)split_k; (void)scale_dtype; (void)out_dtype;
#endif
}

__device__ __forceinline__ uint32_t fp8_swz64(uint32_t row, uint32_t col_byte) {
    return col_byte ^ (((row >> 1) & 3u) << 4);
}

extern "C" __global__ void quant_gemm_fp8_tc_sm89_128x128(
    const uint8_t* __restrict__ A_fp8,
    const float* __restrict__ A_scales,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ scale_inv,
    float* __restrict__ C_f32,
    uint8_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t split_k,
    int scale_dtype,
    int out_dtype
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t sk_id = blockIdx.z;
    uint32_t sc_cols = K >> 7;
    if (sk_id >= sc_cols) return;
    uint32_t col0 = blockIdx.x * 128u;
    uint32_t row0 = blockIdx.y * 128u;
    if (col0 >= N || row0 >= M) return;

    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;

    __shared__ uint8_t As[2][128][64];
    __shared__ uint8_t Bs[2][128][64];

    for (uint32_t p = 0u; p < 2u; p++) {
        uint32_t ch = tid + p * 256u;
        uint32_t r = ch >> 2;
        uint32_t c16 = (ch & 3u) << 4;
        uint32_t phys = fp8_swz64(r, c16);
        uint32_t k_first = (sk_id << 7) + c16;
        fp8_tc_load_fp8_tile(&As[0][r][phys], A_fp8, row0 + r, M, k_first, K);
        fp8_tc_load_fp8_tile(&Bs[0][r][phys], W, col0 + r, N, k_first, K);
    }
    asm volatile("cp.async.commit_group;\n");

    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t wm = wid >> 1;
    uint32_t wn = wid & 1u;
    uint32_t m_warp = wm * 32u;
    uint32_t n_warp = wn * 64u;
    uint32_t rb = col0 >> 7;
    const uint8_t* __restrict__ sc_row = scale_inv + (size_t)rb * sc_cols * ((scale_dtype == DTYPE_F32) ? 4u : 2u);

    float acc[2][8][4];
    float blk[2][8][4];
    for (int mi = 0; mi < 2; mi++) {
        for (int ni = 0; ni < 8; ni++) {
            for (int r = 0; r < 4; r++) { acc[mi][ni][r] = 0.0f; blk[mi][ni][r] = 0.0f; }
        }
    }

    for (uint32_t kb = sk_id; kb < sc_cols; kb += split_k) {
        uint32_t k0 = kb << 7;
        for (uint32_t p = 0u; p < 2u; p++) {
            uint32_t ch = tid + p * 256u;
            uint32_t r = ch >> 2;
            uint32_t c16 = (ch & 3u) << 4;
            uint32_t phys = fp8_swz64(r, c16);
            uint32_t kb_hi = k0 + 64u + c16;
            fp8_tc_load_fp8_tile(&As[1][r][phys], A_fp8, row0 + r, M, kb_hi, K);
            fp8_tc_load_fp8_tile(&Bs[1][r][phys], W, col0 + r, N, kb_hi, K);
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();

        for (uint32_t ks = 0u; ks < 2u; ks++) {
            uint32_t ko32 = ks * 32u;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            for (int mi = 0; mi < 2; mi++) {
                uint32_t mr = m_warp + (uint32_t)mi * 16u + grp;
                a0[mi] = *(const uint32_t*)&As[0][mr][fp8_swz64(mr, ko32 + t4 * 4u)];
                a1[mi] = *(const uint32_t*)&As[0][mr + 8u][fp8_swz64(mr + 8u, ko32 + t4 * 4u)];
                a2[mi] = *(const uint32_t*)&As[0][mr][fp8_swz64(mr, ko32 + 16u + t4 * 4u)];
                a3[mi] = *(const uint32_t*)&As[0][mr + 8u][fp8_swz64(mr + 8u, ko32 + 16u + t4 * 4u)];
            }
            for (int ni = 0; ni < 8; ni++) {
                uint32_t nr = n_warp + (uint32_t)ni * 8u + grp;
                uint32_t b0 = *(const uint32_t*)&Bs[0][nr][fp8_swz64(nr, ko32 + t4 * 4u)];
                uint32_t b1 = *(const uint32_t*)&Bs[0][nr][fp8_swz64(nr, ko32 + 16u + t4 * 4u)];
                for (int mi = 0; mi < 2; mi++) {
                    fp8_mma_m16n8k32(blk[mi][ni], a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                }
            }
        }
        __syncthreads();

        uint32_t next_kb = kb + split_k;
        if (next_kb < sc_cols) {
            uint32_t nk = next_kb << 7;
            for (uint32_t p = 0u; p < 2u; p++) {
                uint32_t ch = tid + p * 256u;
                uint32_t r = ch >> 2;
                uint32_t c16 = (ch & 3u) << 4;
                uint32_t phys = fp8_swz64(r, c16);
                fp8_tc_load_fp8_tile(&As[0][r][phys], A_fp8, row0 + r, M, nk + c16, K);
                fp8_tc_load_fp8_tile(&Bs[0][r][phys], W, col0 + r, N, nk + c16, K);
            }
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_all;\n");
        }
        __syncthreads();

        for (uint32_t ks = 0u; ks < 2u; ks++) {
            uint32_t ko32 = ks * 32u;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            for (int mi = 0; mi < 2; mi++) {
                uint32_t mr = m_warp + (uint32_t)mi * 16u + grp;
                a0[mi] = *(const uint32_t*)&As[1][mr][fp8_swz64(mr, ko32 + t4 * 4u)];
                a1[mi] = *(const uint32_t*)&As[1][mr + 8u][fp8_swz64(mr + 8u, ko32 + t4 * 4u)];
                a2[mi] = *(const uint32_t*)&As[1][mr][fp8_swz64(mr, ko32 + 16u + t4 * 4u)];
                a3[mi] = *(const uint32_t*)&As[1][mr + 8u][fp8_swz64(mr + 8u, ko32 + 16u + t4 * 4u)];
            }
            for (int ni = 0; ni < 8; ni++) {
                uint32_t nr = n_warp + (uint32_t)ni * 8u + grp;
                uint32_t b0 = *(const uint32_t*)&Bs[1][nr][fp8_swz64(nr, ko32 + t4 * 4u)];
                uint32_t b1 = *(const uint32_t*)&Bs[1][nr][fp8_swz64(nr, ko32 + 16u + t4 * 4u)];
                for (int mi = 0; mi < 2; mi++) {
                    fp8_mma_m16n8k32(blk[mi][ni], a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                }
            }
        }

        float wsc = load_elem(sc_row, kb, scale_dtype);
        for (int mi = 0; mi < 2; mi++) {
            uint32_t gm0 = row0 + m_warp + (uint32_t)mi * 16u + grp;
            float asc0 = (gm0 < M) ? A_scales[(size_t)gm0 * sc_cols + kb] : 0.0f;
            float asc1 = (gm0 + 8u < M) ? A_scales[(size_t)(gm0 + 8u) * sc_cols + kb] : 0.0f;
            float s0 = asc0 * wsc;
            float s1 = asc1 * wsc;
            for (int ni = 0; ni < 8; ni++) {
                acc[mi][ni][0] += blk[mi][ni][0] * s0;
                acc[mi][ni][1] += blk[mi][ni][1] * s0;
                acc[mi][ni][2] += blk[mi][ni][2] * s1;
                acc[mi][ni][3] += blk[mi][ni][3] * s1;
                blk[mi][ni][0] = 0.0f;
                blk[mi][ni][1] = 0.0f;
                blk[mi][ni][2] = 0.0f;
                blk[mi][ni][3] = 0.0f;
            }
        }

        if (next_kb < sc_cols) {
            __syncthreads();
        }
    }

    for (int mi = 0; mi < 2; mi++) {
        uint32_t r0 = row0 + m_warp + (uint32_t)mi * 16u + grp;
        for (int ni = 0; ni < 8; ni++) {
            uint32_t c0 = col0 + n_warp + (uint32_t)ni * 8u + t4 * 2u;
            fp8_tc_store_m16n8(C_f32, C, r0, c0, M, N, split_k, out_dtype, acc[mi][ni]);
        }
    }
#else
    (void)A_fp8; (void)A_scales; (void)W; (void)scale_inv; (void)C_f32; (void)C;
    (void)M; (void)N; (void)K; (void)split_k; (void)scale_dtype; (void)out_dtype;
#endif
}

__device__ __forceinline__ uint64_t wgmma_make_desc_swz128(const void* smem_ptr) {
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    uint64_t desc = ((uint64_t)(addr >> 4) & 0x3FFFull);
    desc |= ((uint64_t)1ull << 16);
    desc |= ((uint64_t)64ull << 32);
    desc |= ((uint64_t)1ull << 62);
    return desc;
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(
    float d[32],
    uint64_t a_desc,
    uint64_t b_desc
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,"
        " %8,  %9,  %10, %11, %12, %13, %14, %15,"
        " %16, %17, %18, %19, %20, %21, %22, %23,"
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, %34, 1, 1;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(a_desc), "l"(b_desc), "n"(SCALE_D)
        : "memory"
    );
#else
    (void)d; (void)a_desc; (void)b_desc;
#endif
}

extern "C" __global__ void quant_gemm_fp8_wgmma_sm90(
    const uint8_t* __restrict__ A_fp8,
    const float* __restrict__ A_scales,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ scale_inv,
    float* __restrict__ C_f32,
    uint8_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t split_k,
    int scale_dtype,
    int out_dtype
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
    uint32_t sk_id = blockIdx.z;
    uint32_t sc_cols = K >> 7;
    if (sk_id >= sc_cols) return;
    uint32_t col0 = blockIdx.x * 64u;
    uint32_t row0 = blockIdx.y * 64u;
    if (col0 >= N || row0 >= M) return;

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;

    __shared__ __align__(1024) uint8_t As[2][64][128];
    __shared__ __align__(1024) uint8_t Bs[2][64][128];

    uint32_t k_first = sk_id << 7;
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; p++) {
        uint32_t ch = tid + p * 128u;
        uint32_t r = ch >> 3;
        uint32_t c16 = (ch & 7u) << 4;
        uint32_t phys = c16 ^ ((r & 7u) << 4);
        fp8_tc_load_fp8_tile(&As[0][r][phys], A_fp8, row0 + r, M, k_first + c16, K);
        fp8_tc_load_fp8_tile(&Bs[0][r][phys], W, col0 + r, N, k_first + c16, K);
    }
    asm volatile("cp.async.commit_group;\n");

    uint32_t rb = col0 >> 7;
    const uint8_t* __restrict__ sc_row = scale_inv + (size_t)rb * sc_cols * ((scale_dtype == DTYPE_F32) ? 4u : 2u);

    float acc[32];
    float blk[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) acc[i] = 0.0f;

    uint64_t a_base0 = wgmma_make_desc_swz128(&As[0][0][0]);
    uint64_t b_base0 = wgmma_make_desc_swz128(&Bs[0][0][0]);
    uint64_t a_base1 = wgmma_make_desc_swz128(&As[1][0][0]);
    uint64_t b_base1 = wgmma_make_desc_swz128(&Bs[1][0][0]);

    uint32_t stage = 0u;
    for (uint32_t kb = sk_id; kb < sc_cols; kb += split_k) {
        uint32_t next_kb = kb + split_k;
        uint32_t next_stage = stage ^ 1u;
        if (next_kb < sc_cols) {
            uint32_t nk = next_kb << 7;
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; p++) {
                uint32_t ch = tid + p * 128u;
                uint32_t r = ch >> 3;
                uint32_t c16 = (ch & 7u) << 4;
                uint32_t phys = c16 ^ ((r & 7u) << 4);
                fp8_tc_load_fp8_tile(&As[next_stage][r][phys], A_fp8, row0 + r, M, nk + c16, K);
                fp8_tc_load_fp8_tile(&Bs[next_stage][r][phys], W, col0 + r, N, nk + c16, K);
            }
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_all;\n");
        }
        __syncthreads();

        uint64_t a_base = (stage == 0u) ? a_base0 : a_base1;
        uint64_t b_base = (stage == 0u) ? b_base0 : b_base1;
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        wgmma_m64n64k32_e4m3<0>(blk, a_base + 0u, b_base + 0u);
        wgmma_m64n64k32_e4m3<1>(blk, a_base + 2u, b_base + 2u);
        wgmma_m64n64k32_e4m3<1>(blk, a_base + 4u, b_base + 4u);
        wgmma_m64n64k32_e4m3<1>(blk, a_base + 6u, b_base + 6u);
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

        float wsc = load_elem(sc_row, kb, scale_dtype);
        uint32_t gm0 = row0 + wid * 16u + grp;
        float asc0 = (gm0 < M) ? A_scales[(size_t)gm0 * sc_cols + kb] : 0.0f;
        float asc1 = (gm0 + 8u < M) ? A_scales[(size_t)(gm0 + 8u) * sc_cols + kb] : 0.0f;
        float s0 = asc0 * wsc;
        float s1 = asc1 * wsc;
        #pragma unroll
        for (int ni = 0; ni < 8; ni++) {
            acc[ni * 4 + 0] += blk[ni * 4 + 0] * s0;
            acc[ni * 4 + 1] += blk[ni * 4 + 1] * s0;
            acc[ni * 4 + 2] += blk[ni * 4 + 2] * s1;
            acc[ni * 4 + 3] += blk[ni * 4 + 3] * s1;
        }
        if (next_kb < sc_cols) __syncthreads();
        stage = next_stage;
    }

    uint32_t r0 = row0 + wid * 16u + grp;
    #pragma unroll
    for (int ni = 0; ni < 8; ni++) {
        uint32_t c0 = col0 + (uint32_t)ni * 8u + t4 * 2u;
        fp8_tc_store_m16n8(C_f32, C, r0, c0, M, N, split_k, out_dtype, &acc[ni * 4]);
    }
#else
    (void)A_fp8; (void)A_scales; (void)W; (void)scale_inv; (void)C_f32; (void)C;
    (void)M; (void)N; (void)K; (void)split_k; (void)scale_dtype; (void)out_dtype;
#endif
}

extern "C" __global__ void quantize_fp8_per_token_kernel(
    const uint8_t* X,
    uint8_t* OutFp8,
    uint8_t* OutScales,
    uint32_t rows,
    uint32_t cols,
    int x_dtype,
    int scale_dtype
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float s_max[8];
    __shared__ float s_sc;
    uint32_t tid = threadIdx.x;
    size_t base = (size_t)r * cols;
    float amax = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        float v = load_elem(X, base + c, x_dtype);
        amax = fmaxf(amax, fabsf(v));
    }
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    if ((tid & 31u) == 0u) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0u) {
        float gmax = 0.0f;
        uint32_t warps = (blockDim.x + 31u) >> 5;
        for (uint32_t w = 0u; w < warps; w++) gmax = fmaxf(gmax, s_max[w]);
        float sc = fmaxf(gmax / 448.0f, 1e-12f);
        s_sc = sc;
        store_elem(OutScales, r, scale_dtype, sc);
    }
    __syncthreads();
    float inv = 1.0f / s_sc;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        OutFp8[base + c] = float_to_fp8_e4m3(load_elem(X, base + c, x_dtype) * inv);
    }
}

extern "C" __global__ void fp8_epilogue_scale_kernel(
    const float* C_f32,
    const uint8_t* AScales,
    const uint8_t* WScaleInv,
    uint8_t* Out,
    uint32_t M,
    uint32_t N,
    uint32_t a_scale_elems,
    uint32_t w_scale_elems,
    int a_sc_dtype,
    int w_sc_dtype,
    int out_dtype
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx >= total) return;
    uint32_t m = (uint32_t)(idx / N);
    uint32_t n = (uint32_t)(idx % N);
    float a_sc = (a_scale_elems == 1u) ? load_elem(AScales, 0u, a_sc_dtype) : load_elem(AScales, m, a_sc_dtype);
    float w_sc = (w_scale_elems == 1u) ? load_elem(WScaleInv, 0u, w_sc_dtype) : load_elem(WScaleInv, n, w_sc_dtype);
    store_elem(Out, (uint32_t)idx, out_dtype, C_f32[idx] * a_sc * w_sc);
}

extern "C" __global__ void matmul_fp8_w8a8_vec1(
    const uint8_t* AFp8,
    const uint8_t* AScales,
    const uint8_t* WFp8,
    const uint8_t* WScaleInv,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t block_rows,
    uint32_t block_cols,
    uint32_t w_scale_elems,
    int a_sc_dtype,
    int w_sc_dtype,
    int out_dtype
) {
    (void)M;
    uint32_t n0 = (blockIdx.x * 4u + threadIdx.y) * 4u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u) < N, has2 = (n0 + 2u) < N, has3 = (n0 + 3u) < N;
    uint32_t lane = threadIdx.x;
    float a_sc = load_elem(AScales, 0u, a_sc_dtype);
    uint32_t k4 = K >> 2;
    const uint32_t* a4 = (const uint32_t*)AFp8;
    const uint32_t* w0 = (const uint32_t*)(WFp8 + (size_t)n0 * K);
    const uint32_t* w1 = (const uint32_t*)(WFp8 + (size_t)(has1 ? n0 + 1u : n0) * K);
    const uint32_t* w2 = (const uint32_t*)(WFp8 + (size_t)(has2 ? n0 + 2u : n0) * K);
    const uint32_t* w3 = (const uint32_t*)(WFp8 + (size_t)(has3 ? n0 + 3u : n0) * K);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    bool block_sc = (block_rows != 0u && block_cols != 0u);
    uint32_t sc_cols = block_sc ? ((K + block_cols - 1u) / block_cols) : 1u;
    uint32_t rb0 = block_sc ? (n0 / block_rows) : 0u;
    uint32_t rb1 = block_sc ? ((has1 ? n0 + 1u : n0) / block_rows) : 0u;
    uint32_t rb2 = block_sc ? ((has2 ? n0 + 2u : n0) / block_rows) : 0u;
    uint32_t rb3 = block_sc ? ((has3 ? n0 + 3u : n0) / block_rows) : 0u;

    if ((K & 3u) == 0u && (!block_sc || (block_cols & 3u) == 0u)) {
        for (uint32_t i = lane; i < k4; i += 32u) {
            uint32_t pa = a4[i];
            float a0 = fp8_e4m3_to_float_lut(pa & 0xFFu);
            float a1 = fp8_e4m3_to_float_lut((pa >> 8) & 0xFFu);
            float a2 = fp8_e4m3_to_float_lut((pa >> 16) & 0xFFu);
            float a3 = fp8_e4m3_to_float_lut(pa >> 24);
            uint32_t cb = block_sc ? ((i * 4u) / block_cols) : 0u;
            uint32_t p0 = w0[i];
            float sc0 = block_sc ? load_elem(WScaleInv, rb0 * sc_cols + cb, w_sc_dtype) : 1.0f;
            s0 += sc0 * (a0 * fp8_e4m3_to_float_lut(p0 & 0xFFu) + a1 * fp8_e4m3_to_float_lut((p0 >> 8) & 0xFFu)
                       + a2 * fp8_e4m3_to_float_lut((p0 >> 16) & 0xFFu) + a3 * fp8_e4m3_to_float_lut(p0 >> 24));
            if (has1) {
                uint32_t p1 = w1[i];
                float sc1 = block_sc ? load_elem(WScaleInv, rb1 * sc_cols + cb, w_sc_dtype) : 1.0f;
                s1 += sc1 * (a0 * fp8_e4m3_to_float_lut(p1 & 0xFFu) + a1 * fp8_e4m3_to_float_lut((p1 >> 8) & 0xFFu)
                           + a2 * fp8_e4m3_to_float_lut((p1 >> 16) & 0xFFu) + a3 * fp8_e4m3_to_float_lut(p1 >> 24));
            }
            if (has2) {
                uint32_t p2 = w2[i];
                float sc2 = block_sc ? load_elem(WScaleInv, rb2 * sc_cols + cb, w_sc_dtype) : 1.0f;
                s2 += sc2 * (a0 * fp8_e4m3_to_float_lut(p2 & 0xFFu) + a1 * fp8_e4m3_to_float_lut((p2 >> 8) & 0xFFu)
                           + a2 * fp8_e4m3_to_float_lut((p2 >> 16) & 0xFFu) + a3 * fp8_e4m3_to_float_lut(p2 >> 24));
            }
            if (has3) {
                uint32_t p3 = w3[i];
                float sc3 = block_sc ? load_elem(WScaleInv, rb3 * sc_cols + cb, w_sc_dtype) : 1.0f;
                s3 += sc3 * (a0 * fp8_e4m3_to_float_lut(p3 & 0xFFu) + a1 * fp8_e4m3_to_float_lut((p3 >> 8) & 0xFFu)
                           + a2 * fp8_e4m3_to_float_lut((p3 >> 16) & 0xFFu) + a3 * fp8_e4m3_to_float_lut(p3 >> 24));
            }
        }
    } else {
        for (uint32_t k = lane; k < K; k += 32u) {
            float va = fp8_e4m3_to_float_lut(AFp8[k]);
            uint32_t cb = block_sc ? (k / block_cols) : 0u;
            s0 += va * fp8_e4m3_to_float_lut(WFp8[(size_t)n0 * K + k]) * (block_sc ? load_elem(WScaleInv, rb0 * sc_cols + cb, w_sc_dtype) : 1.0f);
            if (has1) s1 += va * fp8_e4m3_to_float_lut(WFp8[(size_t)(n0 + 1u) * K + k]) * (block_sc ? load_elem(WScaleInv, rb1 * sc_cols + cb, w_sc_dtype) : 1.0f);
            if (has2) s2 += va * fp8_e4m3_to_float_lut(WFp8[(size_t)(n0 + 2u) * K + k]) * (block_sc ? load_elem(WScaleInv, rb2 * sc_cols + cb, w_sc_dtype) : 1.0f);
            if (has3) s3 += va * fp8_e4m3_to_float_lut(WFp8[(size_t)(n0 + 3u) * K + k]) * (block_sc ? load_elem(WScaleInv, rb3 * sc_cols + cb, w_sc_dtype) : 1.0f);
        }
    }
    float w0s = block_sc ? 1.0f : ((w_scale_elems == 1u) ? load_elem(WScaleInv, 0u, w_sc_dtype) : load_elem(WScaleInv, n0, w_sc_dtype));
    float w1s = block_sc ? 1.0f : ((w_scale_elems == 1u) ? w0s : (has1 ? load_elem(WScaleInv, n0 + 1u, w_sc_dtype) : w0s));
    float w2s = block_sc ? 1.0f : ((w_scale_elems == 1u) ? w0s : (has2 ? load_elem(WScaleInv, n0 + 2u, w_sc_dtype) : w0s));
    float w3s = block_sc ? 1.0f : ((w_scale_elems == 1u) ? w0s : (has3 ? load_elem(WScaleInv, n0 + 3u, w_sc_dtype) : w0s));
    s0 = warp_reduce_sum(s0) * a_sc * w0s;
    s1 = warp_reduce_sum(s1) * a_sc * w1s;
    s2 = warp_reduce_sum(s2) * a_sc * w2s;
    s3 = warp_reduce_sum(s3) * a_sc * w3s;
    if (lane == 0u) {
        store_elem(C, n0, out_dtype, s0);
        if (has1) store_elem(C, n0 + 1u, out_dtype, s1);
        if (has2) store_elem(C, n0 + 2u, out_dtype, s2);
        if (has3) store_elem(C, n0 + 3u, out_dtype, s3);
    }
}

extern "C" __global__ void matmul_fp8_w8a8_batched(
    const uint8_t* AFp8,
    const uint8_t* AScales,
    const uint8_t* WFp8,
    const uint8_t* WScaleInv,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t block_rows,
    uint32_t block_cols,
    uint32_t w_scale_elems,
    int a_sc_dtype,
    int w_sc_dtype,
    int out_dtype
) {
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t m_cap = (M < 8u) ? M : 8u;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    bool block_sc = (block_rows != 0u && block_cols != 0u);
    uint32_t sc_cols = block_sc ? ((K + block_cols - 1u) / block_cols) : 1u;
    uint32_t rb = block_sc ? (n / block_rows) : 0u;
    size_t w_base = (size_t)n * K;

    for (uint32_t k = lane; k < K; k += 32u) {
        float vw = fp8_e4m3_to_float_lut(WFp8[w_base + k]);
        if (block_sc) vw *= load_elem(WScaleInv, rb * sc_cols + (k / block_cols), w_sc_dtype);
        for (uint32_t m = 0u; m < m_cap; m++) acc[m] += fp8_e4m3_to_float_lut(AFp8[(size_t)m * K + k]) * vw;
    }
    float w_sc = block_sc ? 1.0f : ((w_scale_elems == 1u) ? load_elem(WScaleInv, 0u, w_sc_dtype) : load_elem(WScaleInv, n, w_sc_dtype));
    for (uint32_t m = 0u; m < m_cap; m++) {
        float s = warp_reduce_sum(acc[m]) * load_elem(AScales, m, a_sc_dtype) * w_sc;
        if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, s);
    }
}

extern "C" __global__ void matmul_fp8_w8a8_gemm(
    const uint8_t* AFp8,
    const uint8_t* AScales,
    const uint8_t* WFp8,
    const uint8_t* WScaleInv,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t block_rows,
    uint32_t block_cols,
    uint32_t w_scale_elems,
    int a_sc_dtype,
    int w_sc_dtype,
    int out_dtype
) {
    uint32_t row0 = blockIdx.y * 32u;
    uint32_t col0 = blockIdx.x * 32u;
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    bool block_sc = (block_rows != 0u && block_cols != 0u);
    uint32_t sc_cols = block_sc ? ((K + block_cols - 1u) / block_cols) : 1u;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if ((K & 31u) == 0u && (!block_sc || ((block_rows % 8u) == 0u && (block_cols % 32u) == 0u))) {
        __shared__ uint8_t As8[32][36];
        __shared__ uint8_t Bs8[32][36];
        __shared__ float Cs[32][32];
        uint32_t warp_id = tid >> 5;
        uint32_t lane = tid & 31u;
        uint32_t wm = warp_id >> 1; // 0..1 (16 M rows)
        uint32_t wn = warp_id & 1u; // 0..1 (16 N cols -> 2 tiles of m16n8k32)
        uint32_t grp = lane >> 2;
        uint32_t t4 = lane & 3u;
        float acc[2][4];
        for (uint32_t j = 0u; j < 2u; j++)
            for (uint32_t i = 0u; i < 4u; i++) acc[j][i] = 0.0f;

        uint32_t lr = tid >> 2;
        uint32_t lc8 = (tid & 3u) << 3;
        uint32_t gm = row0 + lr;
        uint32_t gn = col0 + lr;

        for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
            for (uint32_t i = 0u; i < 8u; i++) {
                uint32_t gk = k0 + lc8 + i;
                As8[lr][lc8 + i] = (gm < M && gk < K) ? AFp8[(size_t)gm * K + gk] : 0u;
                Bs8[lr][lc8 + i] = (gn < N && gk < K) ? WFp8[(size_t)gn * K + gk] : 0u;
            }
            __syncthreads();

            uint32_t a0 = *(const uint32_t*)&As8[wm * 16u + grp][t4 * 4u];
            uint32_t a1 = *(const uint32_t*)&As8[wm * 16u + grp + 8u][t4 * 4u];
            uint32_t a2 = *(const uint32_t*)&As8[wm * 16u + grp][t4 * 4u + 16u];
            uint32_t a3 = *(const uint32_t*)&As8[wm * 16u + grp + 8u][t4 * 4u + 16u];

            for (uint32_t j = 0u; j < 2u; j++) {
                uint32_t bcol = wn * 16u + j * 8u + grp;
                uint32_t b0 = *(const uint32_t*)&Bs8[bcol][t4 * 4u];
                uint32_t b1 = *(const uint32_t*)&Bs8[bcol][t4 * 4u + 16u];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f)
                );
                float w_sc = block_sc
                    ? load_elem(WScaleInv, ((col0 + wn * 16u + j * 8u) / block_rows) * sc_cols + (k0 / block_cols), w_sc_dtype)
                    : 1.0f;
                acc[j][0] += t0 * w_sc;
                acc[j][1] += t1 * w_sc;
                acc[j][2] += t2 * w_sc;
                acc[j][3] += t3 * w_sc;
            }
            __syncthreads();
        }
        for (uint32_t j = 0u; j < 2u; j++) {
            uint32_t cr0 = wm * 16u + grp;
            uint32_t cr1 = cr0 + 8u;
            uint32_t cc0 = wn * 16u + j * 8u + t4 * 2u;
            Cs[cr0][cc0] = acc[j][0];
            Cs[cr0][cc0 + 1u] = acc[j][1];
            Cs[cr1][cc0] = acc[j][2];
            Cs[cr1][cc0 + 1u] = acc[j][3];
        }
        __syncthreads();
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            uint32_t cr = idx >> 5;
            uint32_t cc = idx & 31u;
            uint32_t r = row0 + cr;
            uint32_t c = col0 + cc;
            if (r < M && c < N) {
                float a_sc = load_elem(AScales, r, a_sc_dtype);
                float w_sc = block_sc ? 1.0f : ((w_scale_elems == 1u) ? load_elem(WScaleInv, 0u, w_sc_dtype) : load_elem(WScaleInv, c, w_sc_dtype));
                store_elem(C, (size_t)r * N + c, out_dtype, Cs[cr][cc] * a_sc * w_sc);
            }
        }
        return;
    }
#endif

    __shared__ float As[32][33];
    __shared__ float Bs[32][33];
    uint32_t lr = tid >> 2;
    uint32_t lc8 = (tid & 3u) << 3;
    uint32_t gm = row0 + lr;
    uint32_t gn = col0 + lr;
    uint32_t rb = block_sc ? (gn / block_rows) : 0u;
    uint32_t out_r = tid >> 2;
    uint32_t out_c = (tid & 3u) << 3;
    float acc[8];
    for (uint32_t i = 0u; i < 8u; i++) acc[i] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        for (uint32_t i = 0u; i < 8u; i++) {
            uint32_t gk = k0 + lc8 + i;
            As[lr][lc8 + i] = (gm < M && gk < K) ? fp8_e4m3_to_float_lut(AFp8[(size_t)gm * K + gk]) : 0.0f;
            if (gn < N && gk < K) {
                float wv = fp8_e4m3_to_float_lut(WFp8[(size_t)gn * K + gk]);
                if (block_sc) wv *= load_elem(WScaleInv, rb * sc_cols + (gk / block_cols), w_sc_dtype);
                Bs[lr][lc8 + i] = wv;
            } else {
                Bs[lr][lc8 + i] = 0.0f;
            }
        }
        __syncthreads();
        for (uint32_t kk = 0u; kk < 32u; kk++) {
            float va = As[out_r][kk];
            for (uint32_t c = 0u; c < 8u; c++) acc[c] += va * Bs[out_c + c][kk];
        }
        __syncthreads();
    }
    uint32_t out_gm = row0 + out_r;
    if (out_gm < M) {
        float a_sc = load_elem(AScales, out_gm, a_sc_dtype);
        for (uint32_t c = 0u; c < 8u; c++) {
            uint32_t out_gn = col0 + out_c + c;
            if (out_gn < N) {
                float w_sc = block_sc ? 1.0f : ((w_scale_elems == 1u) ? load_elem(WScaleInv, 0u, w_sc_dtype) : load_elem(WScaleInv, out_gn, w_sc_dtype));
                store_elem(C, (size_t)out_gm * N + out_gn, out_dtype, acc[c] * a_sc * w_sc);
            }
        }
    }
}

extern "C" __global__ void matmul_fp8_w8a8_kernel(
    const uint8_t* AFp8,
    const uint8_t* AScales,
    const uint8_t* WFp8,
    const uint8_t* WScaleInv,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t block_rows,
    uint32_t block_cols,
    uint32_t w_scale_elems,
    int a_sc_dtype,
    int w_sc_dtype,
    int out_dtype
) {
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (m >= M || n >= N) return;
    uint32_t lane = threadIdx.x;
    float a_sc = load_elem(AScales, m, a_sc_dtype);
    float sum = 0.0f;
    if (block_rows == 0u || block_cols == 0u) {
        float w_sc = (w_scale_elems == 1u) ? load_elem(WScaleInv, 0u, w_sc_dtype) : load_elem(WScaleInv, n, w_sc_dtype);
        for (uint32_t k = lane; k < K; k += 32u) {
            sum += fp8_e4m3_to_float_lut(AFp8[(size_t)m * K + k]) * fp8_e4m3_to_float_lut(WFp8[(size_t)n * K + k]);
        }
        sum = warp_reduce_sum(sum) * a_sc * w_sc;
    } else {
        uint32_t sc_cols = (K + block_cols - 1u) / block_cols;
        uint32_t rb = n / block_rows;
        for (uint32_t k = lane; k < K; k += 32u) {
            float w_sc = load_elem(WScaleInv, rb * sc_cols + (k / block_cols), w_sc_dtype);
            sum += fp8_e4m3_to_float_lut(AFp8[(size_t)m * K + k]) * fp8_e4m3_to_float_lut(WFp8[(size_t)n * K + k]) * w_sc;
        }
        sum = warp_reduce_sum(sum) * a_sc;
    }
    if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, sum);
}

// ============================================================================
// Quantized Embedding Gather Kernels: Grid (nb, num_tokens, 1), Block (32, 1, 1)
// ============================================================================
__device__ __forceinline__ uint32_t cuda_load_tok_id(const uint8_t* ids, uint32_t ti, int ids_dtype) {
    if (ids_dtype == DTYPE_U32) return ((const uint32_t*)ids)[ti];
    if (ids_dtype == DTYPE_I32) return (uint32_t)((const int*)ids)[ti];
    return (uint32_t)((const int64_t*)ids)[ti];
}

extern "C" __global__ void quant_embedding_gather_q4_0(
    const uint8_t* Table,
    const uint8_t* TokenIds,
    uint8_t* Out,
    uint32_t num_tokens,
    uint32_t hidden,
    int ids_dtype,
    int out_dtype
) {
    uint32_t ti = blockIdx.y;
    uint32_t b = blockIdx.x;
    uint32_t nb = hidden / 32u;
    if (ti >= num_tokens || b >= nb) return;
    uint32_t tid = threadIdx.x;
    uint32_t tok = cuda_load_tok_id(TokenIds, ti, ids_dtype);
    const uint8_t* blk = Table + ((size_t)tok * nb + b) * 18u;
    float d = read_f16_unaligned(blk);
    const uint8_t* qs = blk + 2u;
    uint32_t dst_base = ti * hidden + b * 32u;
    if (tid < 16u) {
        uint8_t q = qs[tid];
        store_elem(Out, dst_base + tid, out_dtype, d * (float)((int)(q & 0xFu) - 8));
        store_elem(Out, dst_base + 16u + tid, out_dtype, d * (float)((int)(q >> 4) - 8));
    }
}

extern "C" __global__ void quant_embedding_gather_q8_0(
    const uint8_t* Table,
    const uint8_t* TokenIds,
    uint8_t* Out,
    uint32_t num_tokens,
    uint32_t hidden,
    int ids_dtype,
    int out_dtype
) {
    uint32_t ti = blockIdx.y;
    uint32_t b = blockIdx.x;
    uint32_t nb = hidden / 32u;
    if (ti >= num_tokens || b >= nb) return;
    uint32_t tid = threadIdx.x;
    uint32_t tok = cuda_load_tok_id(TokenIds, ti, ids_dtype);
    const uint8_t* blk = Table + ((size_t)tok * nb + b) * 34u;
    float d = read_f16_unaligned(blk);
    const int8_t* qs = (const int8_t*)(blk + 2u);
    store_elem(Out, ti * hidden + b * 32u + tid, out_dtype, d * (float)qs[tid]);
}

extern "C" __global__ void quant_embedding_gather_q4_k(
    const uint8_t* Table,
    const uint8_t* TokenIds,
    uint8_t* Out,
    uint32_t num_tokens,
    uint32_t hidden,
    int ids_dtype,
    int out_dtype
) {
    uint32_t ti = blockIdx.y;
    uint32_t b = blockIdx.x;
    uint32_t nb = hidden / 256u;
    if (ti >= num_tokens || b >= nb) return;
    uint32_t tid = threadIdx.x;
    uint32_t tok = cuda_load_tok_id(TokenIds, ti, ids_dtype);
    const uint8_t* blk = Table + ((size_t)tok * nb + b) * 144u;
    float d = read_f16_unaligned(blk);
    float dmin = read_f16_unaligned(blk + 2u);
    const uint8_t* scales = blk + 4u;
    const uint8_t* qs = blk + 16u;
    uint32_t chunk = tid >> 3;
    uint32_t il = (tid & 7u) << 2;
    uint8_t sc1, m1, sc2, m2;
    get_scale_min_k4(chunk * 2u, scales, sc1, m1);
    get_scale_min_k4(chunk * 2u + 1u, scales, sc2, m2);
    float d1 = d * (float)sc1, min1 = dmin * (float)m1;
    float d2 = d * (float)sc2, min2 = dmin * (float)m2;
    uint32_t dst_base = ti * hidden + b * 256u + chunk * 64u + il;
    const uint8_t* qp = qs + chunk * 32u + il;
    for (uint32_t i = 0u; i < 4u; i++) {
        uint8_t q = qp[i];
        store_elem(Out, dst_base + i, out_dtype, d1 * (float)(q & 0xFu) - min1);
        store_elem(Out, dst_base + 32u + i, out_dtype, d2 * (float)(q >> 4) - min2);
    }
}

extern "C" __global__ void quant_embedding_gather_q6_k(
    const uint8_t* Table,
    const uint8_t* TokenIds,
    uint8_t* Out,
    uint32_t num_tokens,
    uint32_t hidden,
    int ids_dtype,
    int out_dtype
) {
    uint32_t ti = blockIdx.y;
    uint32_t b = blockIdx.x;
    uint32_t nb = hidden / 256u;
    if (ti >= num_tokens || b >= nb) return;
    uint32_t tid = threadIdx.x;
    uint32_t tok = cuda_load_tok_id(TokenIds, ti, ids_dtype);
    const uint8_t* blk = Table + ((size_t)tok * nb + b) * 210u;
    float d = read_f16_unaligned(blk + 208u);
    uint32_t half_i = tid >> 4;
    uint32_t l0 = (tid & 15u) << 1;
    uint32_t is = l0 >> 4;
    const uint8_t* ql_h = blk + half_i * 64u;
    const uint8_t* qh_h = blk + 128u + half_i * 32u;
    const int8_t* sc_h = (const int8_t*)(blk + 192u + half_i * 8u);
    uint32_t dst_base = ti * hidden + b * 256u + half_i * 128u + l0;
    for (uint32_t i = 0u; i < 2u; i++) {
        uint32_t l = l0 + i;
        uint8_t q_lo0 = ql_h[l], q_lo1 = ql_h[l + 32u], q_hi = qh_h[l];
        int q1 = (int)((q_lo0 & 0xFu) | ((q_hi & 3u) << 4)) - 32;
        int q2 = (int)((q_lo1 & 0xFu) | (((q_hi >> 2) & 3u) << 4)) - 32;
        int q3 = (int)((q_lo0 >> 4)   | (((q_hi >> 4) & 3u) << 4)) - 32;
        int q4 = (int)((q_lo1 >> 4)   | (((q_hi >> 6) & 3u) << 4)) - 32;
        store_elem(Out, dst_base + i, out_dtype, d * (float)sc_h[is] * (float)q1);
        store_elem(Out, dst_base + 32u + i, out_dtype, d * (float)sc_h[is + 2u] * (float)q2);
        store_elem(Out, dst_base + 64u + i, out_dtype, d * (float)sc_h[is + 4u] * (float)q3);
        store_elem(Out, dst_base + 96u + i, out_dtype, d * (float)sc_h[is + 6u] * (float)q4);
    }
}

// ============================================================================
// MLX Affine INT4: qweight [N, K/8] U32 + scales/biases [N, K/gs]
// ============================================================================
extern "C" __global__ void quant_matmul_affine4_m1(
    const uint8_t* A,
    const uint32_t* QWeight,
    const uint8_t* Scales,
    const uint8_t* Biases,
    uint8_t* C,
    uint32_t N,
    uint32_t K,
    uint32_t gs,
    int a_dtype,
    int sc_dtype,
    int bi_dtype,
    int out_dtype
) {
    uint32_t n0 = (blockIdx.x * 4u + threadIdx.y) * 2u;
    if (n0 >= N) return;
    uint32_t n1 = n0 + 1u;
    bool has1 = (n1 < N);
    uint32_t lane = threadIdx.x;
    uint32_t k8 = K >> 3;
    uint32_t ng = K / gs;
    uint32_t wpg = gs >> 3;
    const uint32_t* qw0 = QWeight + (size_t)n0 * k8;
    const uint32_t* qw1 = QWeight + (size_t)(has1 ? n1 : n0) * k8;
    size_t g_base0 = (size_t)n0 * ng;
    size_t g_base1 = (size_t)(has1 ? n1 : n0) * ng;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint32_t w_idx = lane; w_idx < k8; w_idx += 32u) {
        uint32_t k0 = w_idx * 8u;
        float av[8];
        float sa = 0.0f;
        for (uint32_t j = 0u; j < 8u; j++) {
            av[j] = load_elem(A, k0 + j, a_dtype);
            sa += av[j];
        }
        uint32_t g = w_idx / wpg;

        uint32_t wv0 = qw0[w_idx];
        float s0 = load_elem(Scales, g_base0 + g, sc_dtype);
        float b0 = load_elem(Biases, g_base0 + g, bi_dtype);
        float dq0 = 0.0f;
        for (uint32_t j = 0u; j < 8u; j++) {
            dq0 += av[j] * (float)((wv0 >> (j * 4u)) & 0xFu);
        }
        sum0 += s0 * dq0 + b0 * sa;

        if (has1) {
            uint32_t wv1 = qw1[w_idx];
            float s1 = load_elem(Scales, g_base1 + g, sc_dtype);
            float b1 = load_elem(Biases, g_base1 + g, bi_dtype);
            float dq1 = 0.0f;
            for (uint32_t j = 0u; j < 8u; j++) {
                dq1 += av[j] * (float)((wv1 >> (j * 4u)) & 0xFu);
            }
            sum1 += s1 * dq1 + b1 * sa;
        }
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    if (lane == 0u) {
        store_elem(C, n0, out_dtype, sum0);
        if (has1) store_elem(C, n1, out_dtype, sum1);
    }
}

extern "C" __global__ void quant_matmul_affine4_batched(
    const uint8_t* A,
    const uint32_t* QWeight,
    const uint8_t* Scales,
    const uint8_t* Biases,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t gs,
    int a_dtype,
    int sc_dtype,
    int bi_dtype,
    int out_dtype
) {
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t k8 = K >> 3;
    uint32_t ng = K / gs;
    uint32_t wpg = gs >> 3;
    const uint32_t* qw_row = QWeight + (size_t)n * k8;
    size_t g_base = (size_t)n * ng;
    uint32_t m_lim = (M < 8u) ? M : 8u;
    float acc[8];
    for (uint32_t m = 0u; m < 8u; m++) acc[m] = 0.0f;

    for (uint32_t w_idx = lane; w_idx < k8; w_idx += 32u) {
        uint32_t qw = qw_row[w_idx];
        uint32_t g = w_idx / wpg;
        float sc = load_elem(Scales, g_base + g, sc_dtype);
        float bi = load_elem(Biases, g_base + g, bi_dtype);
        uint32_t k0 = w_idx * 8u;
        float wv[8];
        for (uint32_t j = 0u; j < 8u; j++) {
            wv[j] = sc * (float)((qw >> (j * 4u)) & 0xFu) + bi;
        }
        for (uint32_t m = 0u; m < m_lim; m++) {
            size_t ab = (size_t)m * K + k0;
            float s = 0.0f;
            for (uint32_t j = 0u; j < 8u; j++) {
                s += load_elem(A, ab + j, a_dtype) * wv[j];
            }
            acc[m] += s;
        }
    }
    for (uint32_t m = 0u; m < m_lim; m++) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, s);
    }
}

extern "C" __global__ void quant_gemm_affine4(
    const uint8_t* A,
    const uint32_t* QWeight,
    const uint8_t* Scales,
    const uint8_t* Biases,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t gs,
    int a_dtype,
    int sc_dtype,
    int bi_dtype,
    int out_dtype
) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];
    uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    uint32_t row0 = blockIdx.y * 32u;
    uint32_t col0 = blockIdx.x * 32u;
    uint32_t lr = tid >> 2;
    uint32_t lc4 = tid & 3u;
    uint32_t gn = col0 + lr;
    uint32_t k8 = K >> 3;
    uint32_t ng = K / gs;
    bool valid_n = (gn < N);
    const uint32_t* qw_row = valid_n ? (QWeight + (size_t)gn * k8) : QWeight;
    size_t g_base = valid_n ? ((size_t)gn * ng) : 0u;

    uint32_t tm = tid >> 3;
    uint32_t tn = tid & 7u;
    float acc[2][4];
    for (uint32_t im = 0u; im < 2u; im++)
        for (uint32_t in = 0u; in < 4u; in++)
            acc[im][in] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        for (uint32_t s = 0u; s < 8u; s++) {
            uint32_t r = lr + s * 4u;
            uint32_t c = lc4 * 8u;
            uint32_t gr = row0 + r;
            if (r < 32u) {
                for (uint32_t i = 0u; i < 8u; i++) {
                    As[r][c + i] = (gr < M && (k0 + c + i) < K)
                        ? load_elem(A, (size_t)gr * K + k0 + c + i, a_dtype)
                        : 0.0f;
                }
            }
        }
        uint32_t gk = k0 + lc4 * 8u;
        if (valid_n && gk < K) {
            uint32_t g = gk / gs;
            float sc = load_elem(Scales, g_base + g, sc_dtype);
            float bi = load_elem(Biases, g_base + g, bi_dtype);
            uint32_t qw = qw_row[gk >> 3];
            for (uint32_t j = 0u; j < 8u; j++) {
                Bs[lr][lc4 * 8u + j] = sc * (float)((qw >> (j * 4u)) & 0xFu) + bi;
            }
        } else {
            for (uint32_t j = 0u; j < 8u; j++) Bs[lr][lc4 * 8u + j] = 0.0f;
        }
        __syncthreads();
        for (uint32_t ks = 0u; ks < 32u; ks++) {
            float b0 = Bs[tn * 4u + 0u][ks];
            float b1 = Bs[tn * 4u + 1u][ks];
            float b2 = Bs[tn * 4u + 2u][ks];
            float b3 = Bs[tn * 4u + 3u][ks];
            for (uint32_t im = 0u; im < 2u; im++) {
                float a_val = As[tm * 2u + im][ks];
                acc[im][0] += a_val * b0;
                acc[im][1] += a_val * b1;
                acc[im][2] += a_val * b2;
                acc[im][3] += a_val * b3;
            }
        }
        __syncthreads();
    }
    for (uint32_t im = 0u; im < 2u; im++) {
        uint32_t gr = row0 + tm * 2u + im;
        if (gr < M) {
            for (uint32_t in = 0u; in < 4u; in++) {
                uint32_t gc = col0 + tn * 4u + in;
                if (gc < N) store_elem(C, (size_t)gr * N + gc, out_dtype, acc[im][in]);
            }
        }
    }
}

extern "C" __global__ void quant_matmul_affine4(
    const uint8_t* A,
    const uint32_t* QWeight,
    const uint8_t* Scales,
    const uint8_t* Biases,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t gs,
    int a_dtype,
    int sc_dtype,
    int bi_dtype,
    int out_dtype
) {
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (m >= M || n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t k8 = K >> 3;
    uint32_t ng = K / gs;
    uint32_t wpg = gs >> 3;
    const uint32_t* qw_row = QWeight + (size_t)n * k8;
    size_t g_base = (size_t)n * ng;
    size_t a_base = (size_t)m * K;

    float sum = 0.0f;
    for (uint32_t w_idx = lane; w_idx < k8; w_idx += 32u) {
        uint32_t qw = qw_row[w_idx];
        uint32_t g = w_idx / wpg;
        float sc = load_elem(Scales, g_base + g, sc_dtype);
        float bi = load_elem(Biases, g_base + g, bi_dtype);
        uint32_t k0 = w_idx * 8u;
        float dq = 0.0f;
        float sa = 0.0f;
        for (uint32_t j = 0u; j < 8u; j++) {
            float av = load_elem(A, a_base + k0 + j, a_dtype);
            dq += av * (float)((qw >> (j * 4u)) & 0xFu);
            sa += av;
        }
        sum += sc * dq + bi * sa;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, sum);
}

extern "C" __global__ void quant_embedding_gather_affine4(
    const uint32_t* QWeight,
    const uint8_t* Scales,
    const uint8_t* Biases,
    const uint8_t* TokenIds,
    uint8_t* Out,
    uint32_t num_tokens,
    uint32_t hidden,
    uint32_t gs,
    int ids_dtype,
    int sc_dtype,
    int bi_dtype,
    int out_dtype
) {
    uint32_t ti = blockIdx.y;
    uint32_t g = blockIdx.x;
    uint32_t ng = hidden / gs;
    if (ti >= num_tokens || g >= ng) return;
    uint32_t tid = threadIdx.x;
    uint32_t tok = cuda_load_tok_id(TokenIds, ti, ids_dtype);
    uint32_t k8 = hidden >> 3;
    uint32_t wpg = gs >> 3;
    size_t g_idx = (size_t)tok * ng + g;
    float sc = load_elem(Scales, g_idx, sc_dtype);
    float bi = load_elem(Biases, g_idx, bi_dtype);
    const uint32_t* qw_row = QWeight + (size_t)tok * k8 + (size_t)g * wpg;
    size_t dst_base = (size_t)ti * hidden + (size_t)g * gs;
    for (uint32_t wi = tid; wi < wpg; wi += 32u) {
        uint32_t qw = qw_row[wi];
        size_t k0 = dst_base + wi * 8u;
        for (uint32_t j = 0u; j < 8u; j++) {
            store_elem(Out, k0 + j, out_dtype, (float)((qw >> (j * 4u)) & 0xFu) * sc + bi);
        }
    }
}

// ============================================================================
// NVIDIA NVFP4: qdata [N, K/2] U8, block_scales [N, K/16] F8E4M3, scalar tensor_scale
// ============================================================================
extern "C" __global__ void quant_matmul_nvfp4_gemv(
    const uint8_t* A,
    const uint8_t* QData,
    const uint8_t* BlockScales,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float tensor_scale,
    int a_dtype,
    int out_dtype
) {
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (n >= N) return;
    uint32_t lane = threadIdx.x;
    uint32_t nb = K >> 4;
    const uint32_t* qd_row = (const uint32_t*)(QData + (size_t)n * (K >> 1));
    const uint8_t* sc_row = BlockScales + (size_t)n * nb;

    float acc[8];
    uint32_t m_cap = M < 8u ? M : 8u;
    for (uint32_t m = 0u; m < m_cap; m++) acc[m] = 0.0f;

    for (uint32_t b = lane; b < nb; b += 32u) {
        float sc = fp8_e4m3_to_float_lut(sc_row[b]) * tensor_scale;
        uint32_t w0_p = qd_row[b * 2u];
        uint32_t w1_p = qd_row[b * 2u + 1u];
        float w[16];
        for (uint32_t j = 0u; j < 8u; j++) {
            w[j] = sc * CUDA_FP4_E2M1_LUT[(w0_p >> (j * 4u)) & 0xFu];
            w[8u + j] = sc * CUDA_FP4_E2M1_LUT[(w1_p >> (j * 4u)) & 0xFu];
        }
        uint32_t k0 = b * 16u;
        for (uint32_t m = 0u; m < m_cap; m++) {
            size_t a_base = (size_t)m * K + k0;
            float bsum = 0.0f;
            for (uint32_t j = 0u; j < 16u; j++) {
                bsum += load_elem(A, a_base + j, a_dtype) * w[j];
            }
            acc[m] += bsum;
        }
    }
    for (uint32_t m = 0u; m < m_cap; m++) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, s);
    }
}

extern "C" __global__ void quant_matmul_nvfp4(
    const uint8_t* A,
    const uint8_t* QData,
    const uint8_t* BlockScales,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float tensor_scale,
    int a_dtype,
    int out_dtype
) {
    uint32_t m = blockIdx.y;
    uint32_t n = blockIdx.x * 4u + threadIdx.y;
    if (m >= M || n >= N) return;

    uint32_t lane = threadIdx.x;
    uint32_t nb = K / 16u;
    const uint8_t* row_qd = QData + (size_t)n * (K / 2u);
    const uint8_t* row_sc = BlockScales + (size_t)n * nb;
    size_t a_base = (size_t)m * K;

    float sum = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        float sc = fp8_e4m3_to_float_lut(row_sc[b]) * tensor_scale;
        uint32_t base_b = b * 8u;
        size_t base_k = a_base + (size_t)b * 16u;
        float bsum = 0.0f;
        for (uint32_t l = 0u; l < 8u; l++) {
            uint8_t byte_v = row_qd[base_b + l];
            float w0 = CUDA_FP4_E2M1_LUT[byte_v & 0x0Fu];
            float w1 = CUDA_FP4_E2M1_LUT[(byte_v >> 4) & 0x0Fu];
            bsum += load_elem(A, base_k + l * 2u, a_dtype) * w0
                  + load_elem(A, base_k + l * 2u + 1u, a_dtype) * w1;
        }
        sum += bsum * sc;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, sum);
}

extern "C" __global__ void quant_gemm_nvfp4_tc(
    const uint8_t* A,
    const uint8_t* QData,
    const uint8_t* BlockScales,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float tensor_scale,
    int a_dtype,
    int out_dtype
) {
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t row0 = blockIdx.y * 32u;
    uint32_t col0 = blockIdx.x * 32u;
    uint32_t lr = tid >> 2;
    uint32_t lc4 = tid & 3u;
    uint32_t lc8 = lc4 << 3;
    uint32_t gm = row0 + lr;
    uint32_t gn = col0 + lr;
    uint32_t nb = K >> 4;
    const uint32_t* qd_row = (gn < N) ? (const uint32_t*)(QData + (size_t)gn * (K >> 1)) : (const uint32_t*)QData;
    const uint8_t* sc_row = (gn < N) ? (BlockScales + (size_t)gn * nb) : BlockScales;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint16_t As16[32][40];
    __shared__ uint16_t Bs16[32][40];
    __shared__ float Cs32[32][32];
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = warp_id >> 1;
    uint32_t wn = warp_id & 1u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    float c_acc[2][4];
    for (uint32_t j = 0u; j < 2u; j++)
        for (uint32_t i = 0u; i < 4u; i++) c_acc[j][i] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        for (uint32_t i = 0u; i < 8u; i++) {
            uint32_t gk = k0 + lc8 + i;
            float av = (gm < M && gk < K) ? load_elem(A, (size_t)gm * K + gk, a_dtype) : 0.0f;
            As16[lr][lc8 + i] = f32_to_f16_bits(av);
        }
        if (gn < N) {
            uint32_t gk = k0 + lc8;
            float sc = fp8_e4m3_to_float_lut(sc_row[gk >> 4]) * tensor_scale;
            uint32_t p = qd_row[gk >> 3];
            for (uint32_t i = 0u; i < 8u; i++) {
                Bs16[lr][lc8 + i] = f32_to_f16_bits(sc * CUDA_FP4_E2M1_LUT[(p >> (i * 4u)) & 0xFu]);
            }
        } else {
            for (uint32_t i = 0u; i < 8u; i++) Bs16[lr][lc8 + i] = 0u;
        }
        __syncthreads();

        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            uint32_t a0 = *(const uint32_t*)&As16[wm * 16u + grp][kk + t4 * 2u];
            uint32_t a1 = *(const uint32_t*)&As16[wm * 16u + grp + 8u][kk + t4 * 2u];
            uint32_t a2 = *(const uint32_t*)&As16[wm * 16u + grp][kk + t4 * 2u + 8u];
            uint32_t a3 = *(const uint32_t*)&As16[wm * 16u + grp + 8u][kk + t4 * 2u + 8u];
            for (uint32_t j = 0u; j < 2u; j++) {
                uint32_t bcol = wn * 16u + j * 8u + grp;
                uint32_t b0 = *(const uint32_t*)&Bs16[bcol][kk + t4 * 2u];
                uint32_t b1 = *(const uint32_t*)&Bs16[bcol][kk + t4 * 2u + 8u];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(c_acc[j][0]), "=f"(c_acc[j][1]), "=f"(c_acc[j][2]), "=f"(c_acc[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "f"(c_acc[j][0]), "f"(c_acc[j][1]), "f"(c_acc[j][2]), "f"(c_acc[j][3])
                );
            }
        }
        __syncthreads();
    }

    for (uint32_t j = 0u; j < 2u; j++) {
        uint32_t cr0 = wm * 16u + grp;
        uint32_t cr1 = cr0 + 8u;
        uint32_t cc0 = wn * 16u + j * 8u + t4 * 2u;
        Cs32[cr0][cc0] = c_acc[j][0];
        Cs32[cr0][cc0 + 1u] = c_acc[j][1];
        Cs32[cr1][cc0] = c_acc[j][2];
        Cs32[cr1][cc0 + 1u] = c_acc[j][3];
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        uint32_t cr = idx >> 5;
        uint32_t cc = idx & 31u;
        uint32_t r = row0 + cr;
        uint32_t c = col0 + cc;
        if (r < M && c < N) store_elem(C, (size_t)r * N + c, out_dtype, Cs32[cr][cc]);
    }
#else
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];
    uint32_t out_r = tid >> 2;
    uint32_t out_c = (tid & 3u) << 3;
    float acc[8];
    for (uint32_t i = 0u; i < 8u; i++) acc[i] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        for (uint32_t i = 0u; i < 8u; i++) {
            uint32_t gk = k0 + lc8 + i;
            As[lr][lc8 + i] = (gm < M && gk < K) ? load_elem(A, (size_t)gm * K + gk, a_dtype) : 0.0f;
        }
        if (gn < N) {
            uint32_t gk = k0 + lc8;
            float sc = fp8_e4m3_to_float_lut(sc_row[gk >> 4]) * tensor_scale;
            uint32_t p = qd_row[gk >> 3];
            for (uint32_t i = 0u; i < 8u; i++) {
                Bs[lr][lc8 + i] = sc * CUDA_FP4_E2M1_LUT[(p >> (i * 4u)) & 0xFu];
            }
        } else {
            for (uint32_t i = 0u; i < 8u; i++) Bs[lr][lc8 + i] = 0.0f;
        }
        __syncthreads();
        for (uint32_t kk = 0u; kk < 32u; kk++) {
            float va = As[out_r][kk];
            for (uint32_t c = 0u; c < 8u; c++) acc[c] += va * Bs[out_c + c][kk];
        }
        __syncthreads();
    }
    uint32_t out_gm = row0 + out_r;
    if (out_gm < M) {
        for (uint32_t c = 0u; c < 8u; c++) {
            uint32_t out_gn = col0 + out_c + c;
            if (out_gn < N) store_elem(C, (size_t)out_gm * N + out_gn, out_dtype, acc[c]);
        }
    }
#endif
}

// ============================================================================
// Marlin-style W4A16 Tensor-Core GEMM (repack + SM80 m16n8k16 + lop3.b32)
// Supports AWQ (tag=0), GPTQ without g_idx (tag=1), AffineInt4 (tag=2)
// ============================================================================
__device__ __constant__ uint32_t MARLIN_AWQ_COL_TO_NIB[8] = {0u, 4u, 1u, 5u, 2u, 6u, 3u, 7u};

__device__ __forceinline__ uint32_t marlin_load_w4_nibble(
    const uint32_t* qweight,
    uint32_t k_idx,
    uint32_t n_idx,
    uint32_t N,
    uint32_t K,
    uint32_t tag
) {
    if (tag == 0u) {
        uint32_t qw = qweight[(size_t)k_idx * (N >> 3) + (n_idx >> 3)];
        uint32_t sh = MARLIN_AWQ_COL_TO_NIB[n_idx & 7u] * 4u;
        return (qw >> sh) & 0xFu;
    } else if (tag == 1u) {
        uint32_t qw = qweight[(size_t)(k_idx >> 3) * N + n_idx];
        return (qw >> ((k_idx & 7u) * 4u)) & 0xFu;
    } else {
        uint32_t qw = qweight[(size_t)n_idx * (K >> 3) + (k_idx >> 3)];
        return (qw >> ((k_idx & 7u) * 4u)) & 0xFu;
    }
}

extern "C" __global__ void repack_w4_to_marlin_kernel(
    const uint32_t* qweight,
    const uint8_t* scales,
    const uint8_t* aux,
    uint32_t* out_packed,
    uint16_t* out_scales,
    uint16_t* out_offsets,
    uint32_t N,
    uint32_t K,
    uint32_t gs,
    uint32_t tag,
    int sc_dtype,
    int aux_dtype
) {
    uint32_t nb = blockIdx.x;
    uint32_t kb = blockIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t k0 = kb * 16u + t4 * 2u;
    uint32_t n0 = nb * 16u + grp;
    uint32_t n1 = n0 + 8u;

    uint32_t q0 = marlin_load_w4_nibble(qweight, k0 + 0u, n0, N, K, tag);
    uint32_t q1 = marlin_load_w4_nibble(qweight, k0 + 8u, n0, N, K, tag);
    uint32_t q2 = marlin_load_w4_nibble(qweight, k0 + 0u, n1, N, K, tag);
    uint32_t q3 = marlin_load_w4_nibble(qweight, k0 + 8u, n1, N, K, tag);
    uint32_t q4 = marlin_load_w4_nibble(qweight, k0 + 1u, n0, N, K, tag);
    uint32_t q5 = marlin_load_w4_nibble(qweight, k0 + 9u, n0, N, K, tag);
    uint32_t q6 = marlin_load_w4_nibble(qweight, k0 + 1u, n1, N, K, tag);
    uint32_t q7 = marlin_load_w4_nibble(qweight, k0 + 9u, n1, N, K, tag);

    uint32_t packed = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12)
                    | (q4 << 16) | (q5 << 20) | (q6 << 24) | (q7 << 28);
    out_packed[((size_t)kb * (N >> 4) + nb) * 32u + lane] = packed;

    if (((kb * 16u) % gs) == 0u && lane < 16u) {
        uint32_t g = (kb * 16u) / gs;
        uint32_t col = nb * 16u + lane;
        float sc = 0.0f;
        float off = 0.0f;
        if (tag == 0u) {
            const uint32_t* qzeros = (const uint32_t*)aux;
            sc = load_elem(scales, (size_t)g * N + col, sc_dtype);
            uint32_t qz = qzeros[(size_t)g * (N >> 3) + (col >> 3)];
            uint32_t z = (qz >> (MARLIN_AWQ_COL_TO_NIB[col & 7u] * 4u)) & 0xFu;
            off = -(float)z * sc;
        } else if (tag == 1u) {
            const uint32_t* qzeros = (const uint32_t*)aux;
            sc = load_elem(scales, (size_t)g * N + col, sc_dtype);
            uint32_t qz = qzeros[(size_t)g * (N >> 3) + (col >> 3)];
            uint32_t z = ((qz >> ((col & 7u) * 4u)) & 0xFu) + 1u;
            off = -(float)z * sc;
        } else {
            uint32_t ng = K / gs;
            sc = load_elem(scales, (size_t)col * ng + g, sc_dtype);
            off = load_elem(aux, (size_t)col * ng + g, aux_dtype);
        }
        out_scales[(size_t)g * N + col] = f32_to_f16_bits(sc);
        out_offsets[(size_t)g * N + col] = f32_to_f16_bits(off);
    }
}

__device__ __forceinline__ void marlin_load_a_stage(
    uint16_t (*As)[32][24],
    const uint8_t* A,
    uint32_t row0,
    uint32_t kb,
    uint32_t stage,
    uint32_t tid,
    uint32_t M,
    uint32_t K,
    int a_dtype
) {
    uint32_t lr = tid >> 2;
    uint32_t lc4 = (tid & 3u) << 2;
    uint32_t gm = row0 + lr;
    uint32_t gk = kb * 16u + lc4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (a_dtype == DTYPE_F16 && gm < M && (gk + 3u) < K) {
        uint32_t smem_addr = (uint32_t)__cvta_generic_to_shared(&As[stage][lr][lc4]);
        const uint64_t* src = (const uint64_t*)(A + ((size_t)gm * K + gk) * 2u);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(src));
        return;
    }
#endif
    for (uint32_t i = 0u; i < 4u; i++) {
        float av = (gm < M && (gk + i) < K) ? load_elem(A, (size_t)gm * K + gk + i, a_dtype) : 0.0f;
        As[stage][lr][lc4 + i] = f32_to_f16_bits(av);
    }
}

extern "C" __global__ void quant_gemm_marlin_w4a16_kernel(
    const uint8_t* A,
    const uint32_t* packed_w,
    const uint16_t* scales_f16,
    const uint16_t* offsets_f16,
    uint8_t* out_buf,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t gs,
    uint32_t split_k,
    int a_dtype,
    int out_dtype
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint16_t As[2][32][24];
    __shared__ float Cs[32][64];

    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t row0 = blockIdx.y * 32u;
    uint32_t col0 = blockIdx.x * 64u;
    uint32_t sk_idx = blockIdx.z;

    uint32_t k_tiles = K >> 4;
    uint32_t tiles_per_sk = (k_tiles + split_k - 1u) / split_k;
    uint32_t kb_start = sk_idx * tiles_per_sk;
    uint32_t kb_end = min(kb_start + tiles_per_sk, k_tiles);
    if (kb_start >= kb_end) {
        if (split_k > 1u) {
            float* ws = (float*)out_buf;
            for (uint32_t idx = tid; idx < 2048u; idx += 128u) {
                uint32_t cr = idx >> 6;
                uint32_t cc = idx & 63u;
                uint32_t r = row0 + cr;
                uint32_t c = col0 + cc;
                if (r < M && c < N) {
                    ws[((size_t)sk_idx * M + r) * N + c] = 0.0f;
                }
            }
        }
        return;
    }

    uint32_t wm = warp_id >> 1;
    uint32_t wn = warp_id & 1u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t n_blocks = N >> 4;
    uint32_t gs_tiles = gs >> 4;

    float acc[4][4];
    for (uint32_t j = 0u; j < 4u; j++)
        for (uint32_t i = 0u; i < 4u; i++) acc[j][i] = 0.0f;

    marlin_load_a_stage(As, A, row0, kb_start, 0u, tid, M, K, a_dtype);
    asm volatile("cp.async.commit_group;\n");

    uint32_t stage = 0u;
    for (uint32_t kb = kb_start; kb < kb_end; kb++) {
        uint32_t next_stage = stage ^ 1u;
        if (kb + 1u < kb_end) {
            marlin_load_a_stage(As, A, row0, kb + 1u, next_stage, tid, M, K, a_dtype);
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();

        uint32_t a0 = *(const uint32_t*)&As[stage][wm * 16u + grp][t4 * 2u];
        uint32_t a1 = *(const uint32_t*)&As[stage][wm * 16u + grp + 8u][t4 * 2u];
        uint32_t a2 = *(const uint32_t*)&As[stage][wm * 16u + grp][t4 * 2u + 8u];
        uint32_t a3 = *(const uint32_t*)&As[stage][wm * 16u + grp + 8u][t4 * 2u + 8u];

        uint32_t g = kb / gs_tiles;
        uint32_t nb0 = (col0 >> 4) + wn * 2u;

        for (uint32_t nb_off = 0u; nb_off < 2u; nb_off++) {
            uint32_t nb = nb0 + nb_off;
            uint32_t q = packed_w[((size_t)kb * n_blocks + nb) * 32u + lane];
            uint32_t lo0, lo1, hi0, hi1;
            const uint32_t MASK = 0x000F000Fu;
            const uint32_t BIAS = 0x64006400u;
            asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(lo0) : "r"(q), "r"(MASK), "r"(BIAS));
            asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(lo1) : "r"(q >> 4), "r"(MASK), "r"(BIAS));
            asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(hi0) : "r"(q >> 8), "r"(MASK), "r"(BIAS));
            asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(hi1) : "r"(q >> 12), "r"(MASK), "r"(BIAS));
            asm("sub.f16x2 %0, %1, %2;\n" : "=r"(lo0) : "r"(lo0), "r"(BIAS));
            asm("sub.f16x2 %0, %1, %2;\n" : "=r"(lo1) : "r"(lo1), "r"(BIAS));
            asm("sub.f16x2 %0, %1, %2;\n" : "=r"(hi0) : "r"(hi0), "r"(BIAS));
            asm("sub.f16x2 %0, %1, %2;\n" : "=r"(hi1) : "r"(hi1), "r"(BIAS));

            uint32_t col_c0 = nb * 16u + grp;
            uint32_t col_c1 = col_c0 + 8u;
            uint16_t s0_b = scales_f16[(size_t)g * N + col_c0];
            uint16_t o0_b = offsets_f16[(size_t)g * N + col_c0];
            uint16_t s1_b = scales_f16[(size_t)g * N + col_c1];
            uint16_t o1_b = offsets_f16[(size_t)g * N + col_c1];
            uint32_t sc0 = (uint32_t)s0_b | ((uint32_t)s0_b << 16);
            uint32_t of0 = (uint32_t)o0_b | ((uint32_t)o0_b << 16);
            uint32_t sc1 = (uint32_t)s1_b | ((uint32_t)s1_b << 16);
            uint32_t of1 = (uint32_t)o1_b | ((uint32_t)o1_b << 16);

            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(lo0) : "r"(lo0), "r"(sc0), "r"(of0));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(lo1) : "r"(lo1), "r"(sc0), "r"(of0));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(hi0) : "r"(hi0), "r"(sc1), "r"(of1));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(hi1) : "r"(hi1), "r"(sc1), "r"(of1));

            uint32_t j0 = nb_off * 2u;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(acc[j0][0]), "=f"(acc[j0][1]), "=f"(acc[j0][2]), "=f"(acc[j0][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(lo0), "r"(lo1),
                  "f"(acc[j0][0]), "f"(acc[j0][1]), "f"(acc[j0][2]), "f"(acc[j0][3])
            );
            uint32_t j1 = j0 + 1u;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(acc[j1][0]), "=f"(acc[j1][1]), "=f"(acc[j1][2]), "=f"(acc[j1][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(hi0), "r"(hi1),
                  "f"(acc[j1][0]), "f"(acc[j1][1]), "f"(acc[j1][2]), "f"(acc[j1][3])
            );
        }
        __syncthreads();
        stage = next_stage;
    }
    asm volatile("cp.async.wait_all;\n");

    for (uint32_t j = 0u; j < 4u; j++) {
        uint32_t cr0 = wm * 16u + grp;
        uint32_t cr1 = cr0 + 8u;
        uint32_t cc0 = wn * 32u + j * 8u + t4 * 2u;
        Cs[cr0][cc0] = acc[j][0];
        Cs[cr0][cc0 + 1u] = acc[j][1];
        Cs[cr1][cc0] = acc[j][2];
        Cs[cr1][cc0 + 1u] = acc[j][3];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 2048u; idx += 128u) {
        uint32_t cr = idx >> 6;
        uint32_t cc = idx & 63u;
        uint32_t r = row0 + cr;
        uint32_t c = col0 + cc;
        if (r < M && c < N) {
            float val = Cs[cr][cc];
            if (split_k > 1u) {
                float* ws = (float*)out_buf;
                ws[((size_t)sk_idx * M + r) * N + c] = val;
            } else {
                store_elem(out_buf, (size_t)r * N + c, out_dtype, val);
            }
        }
    }
#endif
}

extern "C" __global__ void marlin_splitk_reduce_kernel(
    const float* ws,
    uint8_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t split_k,
    int out_dtype
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = M * N;
    if (idx >= total) return;
    float sum = 0.0f;
    for (uint32_t s = 0u; s < split_k; s++) {
        sum += ws[(size_t)s * total + idx];
    }
    store_elem(C, idx, out_dtype, sum);
}
