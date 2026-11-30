#include "common.h"

struct GemvParams {
    uint M;
    uint N;
    uint K;
    int a_dtype;
    int b_dtype;
    int out_dtype;
};

// Vectorized 4-row-per-simdgroup GEMV for M == 1 (16 output rows per 128-thread TG):
// Grid: (ceil(N / 16), M, 1), Threadgroup: (32, 4, 1).
kernel void gemv_generic(
    device const uchar* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n0 = tgid.x * 16u + tid.y * 4u;
    if (m >= p.M || n0 >= p.N) return;
    uint n1 = n0 + 1u;
    uint n2 = n0 + 2u;
    uint n3 = n0 + 3u;
    bool has1 = (n1 < p.N);
    bool has2 = (n2 < p.N);
    bool has3 = (n3 < p.N);

    uint lane = tid.x;
    uint a_base = m * p.K;
    uint b0_base = n0 * p.K;
    uint b1_base = has1 ? (n1 * p.K) : b0_base;
    uint b2_base = has2 ? (n2 * p.K) : b0_base;
    uint b3_base = has3 ? (n3 * p.K) : b0_base;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    if (p.a_dtype == DTYPE_BF16 && p.b_dtype == DTYPE_BF16 && (p.K & 7u) == 0u) {
        device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A + a_base * 2);
        device const bfloat4* b0 = reinterpret_cast<device const bfloat4*>(B + b0_base * 2);
        device const bfloat4* b1 = reinterpret_cast<device const bfloat4*>(B + b1_base * 2);
        device const bfloat4* b2 = reinterpret_cast<device const bfloat4*>(B + b2_base * 2);
        device const bfloat4* b3 = reinterpret_cast<device const bfloat4*>(B + b3_base * 2);
        uint k4 = p.K >> 2;
        uint i = lane * 2;
        for (; i + 1 < k4; i += 64) {
            float4 va0 = float4(a4[i]);
            float4 va1 = float4(a4[i + 1]);
            sum0 += dot(va0, float4(b0[i])) + dot(va1, float4(b0[i + 1]));
            if (has1) sum1 += dot(va0, float4(b1[i])) + dot(va1, float4(b1[i + 1]));
            if (has2) sum2 += dot(va0, float4(b2[i])) + dot(va1, float4(b2[i + 1]));
            if (has3) sum3 += dot(va0, float4(b3[i])) + dot(va1, float4(b3[i + 1]));
        }
        if (i < k4) {
            float4 va0 = float4(a4[i]);
            sum0 += dot(va0, float4(b0[i]));
            if (has1) sum1 += dot(va0, float4(b1[i]));
            if (has2) sum2 += dot(va0, float4(b2[i]));
            if (has3) sum3 += dot(va0, float4(b3[i]));
        }
    } else if (p.a_dtype == DTYPE_BF16 && p.b_dtype == DTYPE_BF16 && (p.K & 3u) == 0u) {
        device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A + a_base * 2);
        device const bfloat4* b0 = reinterpret_cast<device const bfloat4*>(B + b0_base * 2);
        device const bfloat4* b1 = reinterpret_cast<device const bfloat4*>(B + b1_base * 2);
        device const bfloat4* b2 = reinterpret_cast<device const bfloat4*>(B + b2_base * 2);
        device const bfloat4* b3 = reinterpret_cast<device const bfloat4*>(B + b3_base * 2);
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32) {
            float4 va = float4(a4[i]);
            sum0 += dot(va, float4(b0[i]));
            if (has1) sum1 += dot(va, float4(b1[i]));
            if (has2) sum2 += dot(va, float4(b2[i]));
            if (has3) sum3 += dot(va, float4(b3[i]));
        }
    } else if (p.a_dtype == DTYPE_F16 && p.b_dtype == DTYPE_F16 && (p.K & 7u) == 0u) {
        device const half4* a4 = reinterpret_cast<device const half4*>(A + a_base * 2);
        device const half4* b0 = reinterpret_cast<device const half4*>(B + b0_base * 2);
        device const half4* b1 = reinterpret_cast<device const half4*>(B + b1_base * 2);
        device const half4* b2 = reinterpret_cast<device const half4*>(B + b2_base * 2);
        device const half4* b3 = reinterpret_cast<device const half4*>(B + b3_base * 2);
        uint k4 = p.K >> 2;
        uint i = lane * 2;
        for (; i + 1 < k4; i += 64) {
            float4 va0 = float4(a4[i]);
            float4 va1 = float4(a4[i + 1]);
            sum0 += dot(va0, float4(b0[i])) + dot(va1, float4(b0[i + 1]));
            if (has1) sum1 += dot(va0, float4(b1[i])) + dot(va1, float4(b1[i + 1]));
            if (has2) sum2 += dot(va0, float4(b2[i])) + dot(va1, float4(b2[i + 1]));
            if (has3) sum3 += dot(va0, float4(b3[i])) + dot(va1, float4(b3[i + 1]));
        }
        if (i < k4) {
            float4 va0 = float4(a4[i]);
            sum0 += dot(va0, float4(b0[i]));
            if (has1) sum1 += dot(va0, float4(b1[i]));
            if (has2) sum2 += dot(va0, float4(b2[i]));
            if (has3) sum3 += dot(va0, float4(b3[i]));
        }
    } else if (p.a_dtype == DTYPE_F16 && p.b_dtype == DTYPE_F16 && (p.K & 3u) == 0u) {
        device const half4* a4 = reinterpret_cast<device const half4*>(A + a_base * 2);
        device const half4* b0 = reinterpret_cast<device const half4*>(B + b0_base * 2);
        device const half4* b1 = reinterpret_cast<device const half4*>(B + b1_base * 2);
        device const half4* b2 = reinterpret_cast<device const half4*>(B + b2_base * 2);
        device const half4* b3 = reinterpret_cast<device const half4*>(B + b3_base * 2);
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32) {
            float4 va = float4(a4[i]);
            sum0 += dot(va, float4(b0[i]));
            if (has1) sum1 += dot(va, float4(b1[i]));
            if (has2) sum2 += dot(va, float4(b2[i]));
            if (has3) sum3 += dot(va, float4(b3[i]));
        }
    } else if (p.a_dtype == DTYPE_F32 && p.b_dtype == DTYPE_F32 && (p.K & 3u) == 0u) {
        device const float4* a4 = reinterpret_cast<device const float4*>(A + a_base * 4);
        device const float4* b0 = reinterpret_cast<device const float4*>(B + b0_base * 4);
        device const float4* b1 = reinterpret_cast<device const float4*>(B + b1_base * 4);
        device const float4* b2 = reinterpret_cast<device const float4*>(B + b2_base * 4);
        device const float4* b3 = reinterpret_cast<device const float4*>(B + b3_base * 4);
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32) {
            float4 va = a4[i];
            sum0 += dot(va, b0[i]);
            if (has1) sum1 += dot(va, b1[i]);
            if (has2) sum2 += dot(va, b2[i]);
            if (has3) sum3 += dot(va, b3[i]);
        }
    } else {
        for (uint k = lane; k < p.K; k += 32) {
            float va = load_elem(A, a_base + k, p.a_dtype);
            sum0 += va * load_elem(B, b0_base + k, p.b_dtype);
            if (has1) sum1 += va * load_elem(B, b1_base + k, p.b_dtype);
            if (has2) sum2 += va * load_elem(B, b2_base + k, p.b_dtype);
            if (has3) sum3 += va * load_elem(B, b3_base + k, p.b_dtype);
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);
    if (lane == 0) {
        store_elem(C, m * p.N + n0, p.out_dtype, sum0);
        if (has1) store_elem(C, m * p.N + n1, p.out_dtype, sum1);
        if (has2) store_elem(C, m * p.N + n2, p.out_dtype, sum2);
        if (has3) store_elem(C, m * p.N + n3, p.out_dtype, sum3);
    }
}

template<uint MAX_M>
inline void gemv_batched_impl(
    device const uchar* A,
    device const uchar* B,
    device uchar* C,
    constant GemvParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;

    uint lane = tid.x;
    uint M = min(p.M, MAX_M);
    float acc[MAX_M];
    for (uint m = 0; m < MAX_M; m++) acc[m] = 0.0f;

    if (p.a_dtype == DTYPE_BF16 && p.b_dtype == DTYPE_BF16 && (p.K & 7u) == 0u) {
        device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A);
        device const bfloat4* b4 = reinterpret_cast<device const bfloat4*>(B + (n * p.K) * 2);
        uint k4 = p.K >> 2;
        uint i = lane * 2;
        for (; i + 1 < k4; i += 64) {
            float4 vb0 = float4(b4[i]);
            float4 vb1 = float4(b4[i + 1]);
            for (uint m = 0; m < M; m++) {
                float4 va0 = float4(a4[m * k4 + i]);
                float4 va1 = float4(a4[m * k4 + i + 1]);
                acc[m] += dot(va0, vb0) + dot(va1, vb1);
            }
        }
        if (i < k4) {
            float4 vb0 = float4(b4[i]);
            for (uint m = 0; m < M; m++) {
                acc[m] += dot(float4(a4[m * k4 + i]), vb0);
            }
        }
    } else if (p.a_dtype == DTYPE_BF16 && p.b_dtype == DTYPE_BF16 && (p.K & 3u) == 0u) {
        device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A);
        device const bfloat4* b4 = reinterpret_cast<device const bfloat4*>(B + (n * p.K) * 2);
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32) {
            float4 vb = float4(b4[i]);
            for (uint m = 0; m < M; m++) {
                acc[m] += dot(float4(a4[m * k4 + i]), vb);
            }
        }
    } else if (p.a_dtype == DTYPE_F16 && p.b_dtype == DTYPE_F16 && (p.K & 7u) == 0u) {
        device const half4* a4 = reinterpret_cast<device const half4*>(A);
        device const half4* b4 = reinterpret_cast<device const half4*>(B + (n * p.K) * 2);
        uint k4 = p.K >> 2;
        uint i = lane * 2;
        for (; i + 1 < k4; i += 64) {
            float4 vb0 = float4(b4[i]);
            float4 vb1 = float4(b4[i + 1]);
            for (uint m = 0; m < M; m++) {
                float4 va0 = float4(a4[m * k4 + i]);
                float4 va1 = float4(a4[m * k4 + i + 1]);
                acc[m] += dot(va0, vb0) + dot(va1, vb1);
            }
        }
        if (i < k4) {
            float4 vb0 = float4(b4[i]);
            for (uint m = 0; m < M; m++) {
                acc[m] += dot(float4(a4[m * k4 + i]), vb0);
            }
        }
    } else if (p.a_dtype == DTYPE_F16 && p.b_dtype == DTYPE_F16 && (p.K & 3u) == 0u) {
        device const half4* a4 = reinterpret_cast<device const half4*>(A);
        device const half4* b4 = reinterpret_cast<device const half4*>(B + (n * p.K) * 2);
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32) {
            float4 vb = float4(b4[i]);
            for (uint m = 0; m < M; m++) {
                acc[m] += dot(float4(a4[m * k4 + i]), vb);
            }
        }
    } else if (p.a_dtype == DTYPE_F32 && p.b_dtype == DTYPE_F32 && (p.K & 3u) == 0u) {
        device const float4* a4 = reinterpret_cast<device const float4*>(A);
        device const float4* b4 = reinterpret_cast<device const float4*>(B + (n * p.K) * 4);
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32) {
            float4 vb = b4[i];
            for (uint m = 0; m < M; m++) {
                acc[m] += dot(a4[m * k4 + i], vb);
            }
        }
    } else {
        uint b_base = n * p.K;
        for (uint k = lane; k < p.K; k += 32) {
            float vb = load_elem(B, b_base + k, p.b_dtype);
            for (uint m = 0; m < M; m++) {
                acc[m] += load_elem(A, m * p.K + k, p.a_dtype) * vb;
            }
        }
    }

    for (uint m = 0; m < M; m++) {
        float s = simd_sum(acc[m]);
        if (lane == 0) {
            store_elem(C, m * p.N + n, p.out_dtype, s);
        }
    }
}

kernel void gemv_batched_4(
    device const uchar* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    gemv_batched_impl<4>(A, B, C, p, tgid, tid);
}

kernel void gemv_batched_8(
    device const uchar* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    gemv_batched_impl<8>(A, B, C, p, tgid, tid);
}

kernel void gemv_batched_16(
    device const uchar* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    gemv_batched_impl<16>(A, B, C, p, tgid, tid);
}

// Specialized branch-free M == 1 GEMV for N <= 2048: 2 rows/simdgroup, 2 simdgroups/TG (4 rows/TG).
// Grid: (ceil(N / 4), 1, 1), Threadgroup: (32, 2, 1). Requires (K & 7) == 0.
template<typename ElemT, typename Vec4T>
inline void gemv_m1_smalln_impl(
    device const ElemT* A,
    device const ElemT* B,
    device ElemT* C,
    constant GemvParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n0 = tgid.x * 4u + tid.y * 2u;
    if (n0 >= p.N) return;
    uint lane = tid.x;
    uint k4 = p.K >> 2;
    device const Vec4T* a4 = reinterpret_cast<device const Vec4T*>(A);
    device const Vec4T* b0 = reinterpret_cast<device const Vec4T*>(B + n0 * p.K);

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    if (n0 + 1u < p.N) {
        device const Vec4T* b1 = reinterpret_cast<device const Vec4T*>(B + (n0 + 1u) * p.K);
        for (uint i = lane * 2u; i < k4; i += 64u) {
            float4 va0 = float4(a4[i]);
            float4 va1 = float4(a4[i + 1u]);
            sum0 += dot(va0, float4(b0[i])) + dot(va1, float4(b0[i + 1u]));
            sum1 += dot(va0, float4(b1[i])) + dot(va1, float4(b1[i + 1u]));
        }
        sum0 = simd_sum(sum0);
        sum1 = simd_sum(sum1);
        if (lane == 0u) {
            C[n0] = ElemT(sum0);
            C[n0 + 1u] = ElemT(sum1);
        }
    } else {
        for (uint i = lane * 2u; i < k4; i += 64u) {
            float4 va0 = float4(a4[i]);
            float4 va1 = float4(a4[i + 1u]);
            sum0 += dot(va0, float4(b0[i])) + dot(va1, float4(b0[i + 1u]));
        }
        sum0 = simd_sum(sum0);
        if (lane == 0u) {
            C[n0] = ElemT(sum0);
        }
    }
}

// Specialized branch-free M == 1 GEMV for N > 2048: 4 rows/simdgroup, 2 simdgroups/TG (8 rows/TG).
// Grid: (ceil(N / 8), 1, 1), Threadgroup: (32, 2, 1). Requires (K & 7) == 0.
template<typename ElemT, typename Vec4T>
inline void gemv_m1_largen_impl(
    device const ElemT* A,
    device const ElemT* B,
    device ElemT* C,
    constant GemvParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n0 = tgid.x * 8u + tid.y * 4u;
    if (n0 >= p.N) return;
    uint lane = tid.x;
    uint k4 = p.K >> 2;
    device const Vec4T* a4 = reinterpret_cast<device const Vec4T*>(A);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    if (n0 + 3u < p.N) {
        device const Vec4T* b0 = reinterpret_cast<device const Vec4T*>(B + n0 * p.K);
        device const Vec4T* b1 = reinterpret_cast<device const Vec4T*>(B + (n0 + 1u) * p.K);
        device const Vec4T* b2 = reinterpret_cast<device const Vec4T*>(B + (n0 + 2u) * p.K);
        device const Vec4T* b3 = reinterpret_cast<device const Vec4T*>(B + (n0 + 3u) * p.K);
        for (uint i = lane * 2u; i < k4; i += 64u) {
            float4 va0 = float4(a4[i]);
            float4 va1 = float4(a4[i + 1u]);
            sum0 += dot(va0, float4(b0[i])) + dot(va1, float4(b0[i + 1u]));
            sum1 += dot(va0, float4(b1[i])) + dot(va1, float4(b1[i + 1u]));
            sum2 += dot(va0, float4(b2[i])) + dot(va1, float4(b2[i + 1u]));
            sum3 += dot(va0, float4(b3[i])) + dot(va1, float4(b3[i + 1u]));
        }
        sum0 = simd_sum(sum0);
        sum1 = simd_sum(sum1);
        sum2 = simd_sum(sum2);
        sum3 = simd_sum(sum3);
        if (lane == 0u) {
            C[n0] = ElemT(sum0);
            C[n0 + 1u] = ElemT(sum1);
            C[n0 + 2u] = ElemT(sum2);
            C[n0 + 3u] = ElemT(sum3);
        }
    } else {
        device const Vec4T* b0 = reinterpret_cast<device const Vec4T*>(B + n0 * p.K);
        bool has1 = (n0 + 1u < p.N);
        bool has2 = (n0 + 2u < p.N);
        device const Vec4T* b1 = has1 ? reinterpret_cast<device const Vec4T*>(B + (n0 + 1u) * p.K) : b0;
        device const Vec4T* b2 = has2 ? reinterpret_cast<device const Vec4T*>(B + (n0 + 2u) * p.K) : b0;
        for (uint i = lane * 2u; i < k4; i += 64u) {
            float4 va0 = float4(a4[i]);
            float4 va1 = float4(a4[i + 1u]);
            sum0 += dot(va0, float4(b0[i])) + dot(va1, float4(b0[i + 1u]));
            if (has1) sum1 += dot(va0, float4(b1[i])) + dot(va1, float4(b1[i + 1u]));
            if (has2) sum2 += dot(va0, float4(b2[i])) + dot(va1, float4(b2[i + 1u]));
        }
        sum0 = simd_sum(sum0);
        sum1 = simd_sum(sum1);
        sum2 = simd_sum(sum2);
        if (lane == 0u) {
            C[n0] = ElemT(sum0);
            if (has1) C[n0 + 1u] = ElemT(sum1);
            if (has2) C[n0 + 2u] = ElemT(sum2);
        }
    }
}

kernel void gemv_bf16_m1_smalln(
    device const bfloat* A [[buffer(0)]],
    device const bfloat* B [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    gemv_m1_smalln_impl<bfloat, bfloat4>(A, B, C, p, tgid, tid);
}

kernel void gemv_bf16_m1_largen(
    device const bfloat* A [[buffer(0)]],
    device const bfloat* B [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    gemv_m1_largen_impl<bfloat, bfloat4>(A, B, C, p, tgid, tid);
}

kernel void gemv_f16_m1_smalln(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    gemv_m1_smalln_impl<half, half4>(A, B, C, p, tgid, tid);
}

kernel void gemv_f16_m1_largen(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    gemv_m1_largen_impl<half, half4>(A, B, C, p, tgid, tid);
}
