#include "common.h"

struct QuantParams {
    uint M;
    uint N;
    uint K;
    uint group_size;
    uint block_rows;
    uint block_cols;
    uint scale_elems;
    int a_dtype;
    int scale_dtype;
    int out_dtype;
};

struct QuantEmbedParams {
    uint num_tokens;
    uint hidden;
    int ids_dtype;
    int out_dtype;
};

inline half read_f16_unaligned(device const uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return as_type<half>(bits);
}

inline void get_scale_min_k4(uint j, device const uchar* q, thread uchar& sc, thread uchar& mn) {
    if (j < 4u) {
        sc = q[j] & 63u;
        mn = q[j + 4u] & 63u;
    } else {
        sc = (q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4);
        mn = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4);
    }
}

template<typename ElemT, typename Vec4T>
inline float4 load_a4(device const ElemT* base, uint vec4_idx) {
    device const Vec4T* a4 = reinterpret_cast<device const Vec4T*>(base);
    return float4(a4[vec4_idx]);
}

// ============================================================================
// Q4_0: 18 bytes per 32 weights (4 lanes per block -> 8 weights/lane)
// ============================================================================
template<typename ElemT, typename Vec4T, uint NR>
inline void quant_matmul_q4_0_m1_impl(
    device const ElemT* A,
    device const uchar* W,
    device ElemT* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n0 = (tgid.x * 2u + tid.y) * NR;
    if (n0 >= p.N) return;

    uint lane = tid.x;
    uint nb = p.K >> 5;
    uint row_bytes = nb * 18u;
    uint total_units = nb * 4u;
    uint k4 = p.K >> 2;

    device const uchar* rows[NR];
    float sum[NR];
    bool valid[NR];
    for (uint r = 0u; r < NR; r++) {
        valid[r] = (n0 + r) < p.N;
        rows[r] = W + (valid[r] ? (n0 + r) : n0) * row_bytes;
        sum[r] = 0.0f;
    }

    for (uint u = lane; u < total_units; u += 32u) {
        uint b = u >> 2;
        uint s4 = u & 3u;
        uint base_v4 = b * 8u + s4;
        float4 va0 = load_a4<ElemT, Vec4T>(A, base_v4);
        float4 va1 = load_a4<ElemT, Vec4T>(A, base_v4 + 4u);

        for (uint r = 0u; r < NR; r++) {
            device const uchar* blk = rows[r] + b * 18u;
            float d = float(reinterpret_cast<device const half*>(blk)[0]);
            device const ushort* qs = reinterpret_cast<device const ushort*>(blk + 2u);
            ushort w0 = qs[s4 * 2u];
            ushort w1 = qs[s4 * 2u + 1u];
            float4 q_lo = float4(
                float(int(w0 & 0xFu) - 8),
                float(int((w0 >> 8) & 0xFu) - 8),
                float(int(w1 & 0xFu) - 8),
                float(int((w1 >> 8) & 0xFu) - 8)
            );
            float4 q_hi = float4(
                float(int((w0 >> 4) & 0xFu) - 8),
                float(int((w0 >> 12) & 0xFu) - 8),
                float(int((w1 >> 4) & 0xFu) - 8),
                float(int((w1 >> 12) & 0xFu) - 8)
            );
            sum[r] += d * (dot(va0, q_lo) + dot(va1, q_hi));
        }
    }

    (void)k4;
    for (uint r = 0u; r < NR; r++) {
        float tot = simd_sum(sum[r]);
        if (lane == 0u && valid[r]) {
            C[n0 + r] = ElemT(tot);
        }
    }
}

kernel void quant_matmul_q4_0_m1_f16_r2(
    device const half* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q4_0_m1_impl<half, half4, 2>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q4_0_m1_bf16_r2(
    device const bfloat* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q4_0_m1_impl<bfloat, bfloat4, 2>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q4_0_m1_f32_r2(
    device const float* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q4_0_m1_impl<float, float4, 2>(A, W, C, p, tgid, tid);
}

// Generic / batched Q4_0
template<uint MAX_M>
inline void quant_matmul_q4_0_batched_impl(
    device const uchar* A,
    device const uchar* W,
    device uchar* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K >> 5;
    uint row_bytes = nb * 18u;
    device const uchar* row = W + n * row_bytes;
    uint M = min(p.M, MAX_M);
    float acc[MAX_M];
    for (uint m = 0u; m < MAX_M; m++) acc[m] = 0.0f;

    uint total_units = nb * 4u;
    for (uint u = lane; u < total_units; u += 32u) {
        uint b = u >> 2;
        uint s4 = u & 3u;
        device const uchar* blk = row + b * 18u;
        float d = float(read_f16_unaligned(blk));
        device const ushort* qs = reinterpret_cast<device const ushort*>(blk + 2u);
        ushort w0 = qs[s4 * 2u];
        ushort w1 = qs[s4 * 2u + 1u];
        float4 q_lo = d * float4(
            float(int(w0 & 0xFu) - 8),
            float(int((w0 >> 8) & 0xFu) - 8),
            float(int(w1 & 0xFu) - 8),
            float(int((w1 >> 8) & 0xFu) - 8)
        );
        float4 q_hi = d * float4(
            float(int((w0 >> 4) & 0xFu) - 8),
            float(int((w0 >> 12) & 0xFu) - 8),
            float(int((w1 >> 4) & 0xFu) - 8),
            float(int((w1 >> 12) & 0xFu) - 8)
        );
        uint k_off0 = b * 32u + s4 * 4u;
        uint k_off1 = k_off0 + 16u;
        for (uint m = 0u; m < M; m++) {
            uint a_base = m * p.K;
            float4 va0 = float4(
                load_elem(A, a_base + k_off0, p.a_dtype),
                load_elem(A, a_base + k_off0 + 1u, p.a_dtype),
                load_elem(A, a_base + k_off0 + 2u, p.a_dtype),
                load_elem(A, a_base + k_off0 + 3u, p.a_dtype)
            );
            float4 va1 = float4(
                load_elem(A, a_base + k_off1, p.a_dtype),
                load_elem(A, a_base + k_off1 + 1u, p.a_dtype),
                load_elem(A, a_base + k_off1 + 2u, p.a_dtype),
                load_elem(A, a_base + k_off1 + 3u, p.a_dtype)
            );
            acc[m] += dot(va0, q_lo) + dot(va1, q_hi);
        }
    }
    for (uint m = 0u; m < M; m++) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) store_elem(C, m * p.N + n, p.out_dtype, s);
    }
}

kernel void quant_matmul_q4_0_batched_8(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q4_0_batched_impl<8>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q4_0(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n = tgid.x * 4u + tid.y;
    if (m >= p.M || n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K / 32u;
    uint row_bytes = nb * 18u;
    device const uchar* row = W + n * row_bytes;
    uint a_base = m * p.K;

    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        device const uchar* blk = row + b * 18u;
        float d = float(read_f16_unaligned(blk));
        device const uchar* qs = blk + 2u;
        uint base = a_base + b * 32u;
        float bsum = 0.0f;
        for (uint l = 0u; l < 16u; l++) {
            uchar q = qs[l];
            float q0 = float(int(q & 0xFu) - 8);
            float q1 = float(int((q >> 4) & 0xFu) - 8);
            bsum += load_elem(A, base + l, p.a_dtype) * q0
                  + load_elem(A, base + 16u + l, p.a_dtype) * q1;
        }
        sum += d * bsum;
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

// ============================================================================
// Q4_K: 144 bytes per 256 weights (all 32 lanes cooperate per superblock)
// ============================================================================
template<typename ElemT, typename Vec4T, uint NR>
inline void quant_matmul_q4_k_m1_impl(
    device const ElemT* A,
    device const uchar* W,
    device ElemT* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n0 = (tgid.x * 2u + tid.y) * NR;
    if (n0 >= p.N) return;

    uint lane = tid.x;
    uint nb = p.K >> 8;
    uint row_bytes = nb * 144u;
    uint chunk = lane >> 3;        // 0..3
    uint il = (lane & 7u) << 2;    // 0, 4, ..., 28

    device const uchar* rows[NR];
    float sum[NR];
    bool valid[NR];
    for (uint r = 0u; r < NR; r++) {
        valid[r] = (n0 + r) < p.N;
        rows[r] = W + (valid[r] ? (n0 + r) : n0) * row_bytes;
        sum[r] = 0.0f;
    }

    for (uint b = 0u; b < nb; b++) {
        uint v4_base = (b * 256u + chunk * 64u + il) >> 2;
        float4 va_lo = load_a4<ElemT, Vec4T>(A, v4_base);
        float4 va_hi = load_a4<ElemT, Vec4T>(A, v4_base + 8u); // +32 elems = +8 vec4s
        float sa_lo = va_lo.x + va_lo.y + va_lo.z + va_lo.w;
        float sa_hi = va_hi.x + va_hi.y + va_hi.z + va_hi.w;

        for (uint r = 0u; r < NR; r++) {
            device const uchar* blk = rows[r] + b * 144u;
            half2 dm = reinterpret_cast<device const half2*>(blk)[0];
            float d = float(dm.x);
            float dmin = float(dm.y);
            device const ushort* sc16 = reinterpret_cast<device const ushort*>(blk + 4u);
            uint sc1, m1, sc2, m2;
            if (chunk < 2u) {
                ushort s01 = sc16[chunk];
                ushort m01 = sc16[chunk + 2u];
                sc1 = uint(s01 & 63u);
                sc2 = uint((s01 >> 8) & 63u);
                m1 = uint(m01 & 63u);
                m2 = uint((m01 >> 8) & 63u);
            } else {
                ushort sm = sc16[chunk + 2u];
                ushort hs = sc16[chunk - 2u];
                ushort hm = sc16[chunk];
                sc1 = uint((sm & 0xFu) | (((hs >> 6) & 3u) << 4));
                sc2 = uint(((sm >> 8) & 0xFu) | (((hs >> 14) & 3u) << 4));
                m1 = uint(((sm >> 4) & 0xFu) | (((hm >> 6) & 3u) << 4));
                m2 = uint(((sm >> 12) & 0xFu) | (((hm >> 14) & 3u) << 4));
            }
            float d1 = d * float(sc1);
            float min1 = dmin * float(m1);
            float d2 = d * float(sc2);
            float min2 = dmin * float(m2);

            uint q32 = reinterpret_cast<device const uint*>(blk + 16u + chunk * 32u + il)[0];
            float4 q_lo = float4(
                float(q32 & 0xFu),
                float((q32 >> 8) & 0xFu),
                float((q32 >> 16) & 0xFu),
                float((q32 >> 24) & 0xFu)
            );
            float4 q_hi = float4(
                float((q32 >> 4) & 0xFu),
                float((q32 >> 12) & 0xFu),
                float((q32 >> 20) & 0xFu),
                float((q32 >> 28) & 0xFu)
            );
            sum[r] += d1 * dot(va_lo, q_lo) - min1 * sa_lo
                    + d2 * dot(va_hi, q_hi) - min2 * sa_hi;
        }
    }

    for (uint r = 0u; r < NR; r++) {
        float tot = simd_sum(sum[r]);
        if (lane == 0u && valid[r]) {
            C[n0 + r] = ElemT(tot);
        }
    }
}

// Dedicated FP16-ALU Q4_K M=1 kernel (half4 dot products, FP32 scale & accumulate)
template<uint NR>
inline void quant_matmul_q4_k_m1_f16_impl(
    device const half* A,
    device const uchar* W,
    device half* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n0 = (tgid.x * 2u + tid.y) * NR;
    if (n0 >= p.N) return;

    uint lane = tid.x;
    uint nb = p.K >> 8;
    uint row_bytes = nb * 144u;
    uint chunk = lane >> 3;
    uint il = (lane & 7u) << 2;

    device const uchar* rows[NR];
    float sum[NR];
    bool valid[NR];
    for (uint r = 0u; r < NR; r++) {
        valid[r] = (n0 + r) < p.N;
        rows[r] = W + (valid[r] ? (n0 + r) : n0) * row_bytes;
        sum[r] = 0.0f;
    }

    device const half4* a4 = reinterpret_cast<device const half4*>(A);
    for (uint b = 0u; b < nb; b++) {
        uint v4_base = (b * 256u + chunk * 64u + il) >> 2;
        half4 va_lo = a4[v4_base];
        half4 va_hi = a4[v4_base + 8u];
        float sa_lo = float(va_lo.x + va_lo.y + va_lo.z + va_lo.w);
        float sa_hi = float(va_hi.x + va_hi.y + va_hi.z + va_hi.w);

        for (uint r = 0u; r < NR; r++) {
            device const uchar* blk = rows[r] + b * 144u;
            half2 dm = reinterpret_cast<device const half2*>(blk)[0];
            float d = float(dm.x);
            float dmin = float(dm.y);
            device const ushort* sc16 = reinterpret_cast<device const ushort*>(blk + 4u);
            uint sc1, m1, sc2, m2;
            if (chunk < 2u) {
                ushort s01 = sc16[chunk];
                ushort m01 = sc16[chunk + 2u];
                sc1 = uint(s01 & 63u);
                sc2 = uint((s01 >> 8) & 63u);
                m1 = uint(m01 & 63u);
                m2 = uint((m01 >> 8) & 63u);
            } else {
                ushort sm = sc16[chunk + 2u];
                ushort hs = sc16[chunk - 2u];
                ushort hm = sc16[chunk];
                sc1 = uint((sm & 0xFu) | (((hs >> 6) & 3u) << 4));
                sc2 = uint(((sm >> 8) & 0xFu) | (((hs >> 14) & 3u) << 4));
                m1 = uint(((sm >> 4) & 0xFu) | (((hm >> 6) & 3u) << 4));
                m2 = uint(((sm >> 12) & 0xFu) | (((hm >> 14) & 3u) << 4));
            }
            float d1 = d * float(sc1);
            float min1 = dmin * float(m1);
            float d2 = d * float(sc2);
            float min2 = dmin * float(m2);

            uint q32 = reinterpret_cast<device const uint*>(blk + 16u + chunk * 32u + il)[0];
            half4 q_lo = half4(
                half(q32 & 0xFu),
                half((q32 >> 8) & 0xFu),
                half((q32 >> 16) & 0xFu),
                half((q32 >> 24) & 0xFu)
            );
            half4 q_hi = half4(
                half((q32 >> 4) & 0xFu),
                half((q32 >> 12) & 0xFu),
                half((q32 >> 20) & 0xFu),
                half((q32 >> 28) & 0xFu)
            );
            sum[r] += d1 * float(dot(va_lo, q_lo)) - min1 * sa_lo
                    + d2 * float(dot(va_hi, q_hi)) - min2 * sa_hi;
        }
    }

    for (uint r = 0u; r < NR; r++) {
        float tot = simd_sum(sum[r]);
        if (lane == 0u && valid[r]) {
            C[n0 + r] = half(tot);
        }
    }
}

kernel void quant_matmul_q4_k_m1_f16_r2(
    device const half* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q4_k_m1_f16_impl<2>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q4_k_m1_f16_r4(
    device const half* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q4_k_m1_f16_impl<4>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q4_k_m1_bf16_r2(
    device const bfloat* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q4_k_m1_impl<bfloat, bfloat4, 2>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q4_k_m1_bf16_r4(
    device const bfloat* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q4_k_m1_impl<bfloat, bfloat4, 4>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q4_k_m1_f32_r2(
    device const float* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q4_k_m1_impl<float, float4, 2>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q4_k_m1_f32_r4(
    device const float* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q4_k_m1_impl<float, float4, 4>(A, W, C, p, tgid, tid);
}

template<uint MAX_M>
inline void quant_matmul_q4_k_batched_impl(
    device const uchar* A,
    device const uchar* W,
    device uchar* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K >> 8;
    uint row_bytes = nb * 144u;
    device const uchar* row = W + n * row_bytes;
    uint M = min(p.M, MAX_M);
    float acc[MAX_M];
    for (uint m = 0u; m < MAX_M; m++) acc[m] = 0.0f;

    uint chunk = lane >> 3;
    uint il = (lane & 7u) << 2;
    uint k4 = p.K >> 2;

    for (uint b = 0u; b < nb; b++) {
        device const uchar* blk = row + b * 144u;
        float d = float(reinterpret_cast<device const half*>(blk)[0]);
        float dmin = float(reinterpret_cast<device const half*>(blk)[1]);
        device const uchar* scales = blk + 4u;
        uchar sc1, m1, sc2, m2;
        get_scale_min_k4(chunk * 2u, scales, sc1, m1);
        get_scale_min_k4(chunk * 2u + 1u, scales, sc2, m2);
        float d1 = d * float(sc1);
        float min1 = dmin * float(m1);
        float d2 = d * float(sc2);
        float min2 = dmin * float(m2);
        uint q32 = reinterpret_cast<device const uint*>(blk + 16u + chunk * 32u + il)[0];
        float4 w_lo = d1 * float4(
            float(q32 & 0xFu),
            float((q32 >> 8) & 0xFu),
            float((q32 >> 16) & 0xFu),
            float((q32 >> 24) & 0xFu)
        ) - min1;
        float4 w_hi = d2 * float4(
            float((q32 >> 4) & 0xFu),
            float((q32 >> 12) & 0xFu),
            float((q32 >> 20) & 0xFu),
            float((q32 >> 28) & 0xFu)
        ) - min2;

        uint v4_off = (b * 256u + chunk * 64u + il) >> 2;
        if (p.a_dtype == DTYPE_F16) {
            device const half4* a4 = reinterpret_cast<device const half4*>(A);
            for (uint m = 0u; m < M; m++) {
                uint base4 = m * k4 + v4_off;
                acc[m] += dot(float4(a4[base4]), w_lo) + dot(float4(a4[base4 + 8u]), w_hi);
            }
        } else if (p.a_dtype == DTYPE_BF16) {
            device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A);
            for (uint m = 0u; m < M; m++) {
                uint base4 = m * k4 + v4_off;
                acc[m] += dot(float4(a4[base4]), w_lo) + dot(float4(a4[base4 + 8u]), w_hi);
            }
        } else {
            uint k_off = v4_off * 4u;
            for (uint m = 0u; m < M; m++) {
                uint a_base = m * p.K + k_off;
                float4 va_lo = float4(
                    load_elem(A, a_base, p.a_dtype),
                    load_elem(A, a_base + 1u, p.a_dtype),
                    load_elem(A, a_base + 2u, p.a_dtype),
                    load_elem(A, a_base + 3u, p.a_dtype)
                );
                float4 va_hi = float4(
                    load_elem(A, a_base + 32u, p.a_dtype),
                    load_elem(A, a_base + 33u, p.a_dtype),
                    load_elem(A, a_base + 34u, p.a_dtype),
                    load_elem(A, a_base + 35u, p.a_dtype)
                );
                acc[m] += dot(va_lo, w_lo) + dot(va_hi, w_hi);
            }
        }
    }

    for (uint m = 0u; m < M; m++) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) store_elem(C, m * p.N + n, p.out_dtype, s);
    }
}

kernel void quant_matmul_q4_k_batched_4(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q4_k_batched_impl<4>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q4_k_batched_8(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q4_k_batched_impl<8>(A, W, C, p, tgid, tid);
}

// Zero-spill FP16 M=2..4 fast path: explicit scalar accumulators prevent register spilling
kernel void quant_matmul_q4_k_b4_f16(
    device const half* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K >> 8;
    device const uchar* row = W + n * (nb * 144u);

    uint r1 = min(1u, p.M - 1u);
    uint r2 = min(2u, p.M - 1u);
    uint r3 = min(3u, p.M - 1u);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    uint chunk = lane >> 3;
    uint il = (lane & 7u) << 2;
    uint k4 = p.K >> 2;
    device const half4* a0 = reinterpret_cast<device const half4*>(A);
    device const half4* a1 = a0 + r1 * k4;
    device const half4* a2 = a0 + r2 * k4;
    device const half4* a3 = a0 + r3 * k4;

    for (uint b = 0u; b < nb; b++) {
        device const uchar* blk = row + b * 144u;
        half2 dm = reinterpret_cast<device const half2*>(blk)[0];
        float d = float(dm.x);
        float dmin = float(dm.y);
        device const ushort* sc16 = reinterpret_cast<device const ushort*>(blk + 4u);
        uint sc1, m1, sc2, m2;
        if (chunk < 2u) {
            ushort s01 = sc16[chunk];
            ushort m01 = sc16[chunk + 2u];
            sc1 = uint(s01 & 63u);
            sc2 = uint((s01 >> 8) & 63u);
            m1 = uint(m01 & 63u);
            m2 = uint((m01 >> 8) & 63u);
        } else {
            ushort sm = sc16[chunk + 2u];
            ushort hs = sc16[chunk - 2u];
            ushort hm = sc16[chunk];
            sc1 = uint((sm & 0xFu) | (((hs >> 6) & 3u) << 4));
            sc2 = uint(((sm >> 8) & 0xFu) | (((hs >> 14) & 3u) << 4));
            m1 = uint(((sm >> 4) & 0xFu) | (((hm >> 6) & 3u) << 4));
            m2 = uint(((sm >> 12) & 0xFu) | (((hm >> 14) & 3u) << 4));
        }
        float d1 = d * float(sc1);
        float min1 = dmin * float(m1);
        float d2 = d * float(sc2);
        float min2 = dmin * float(m2);
        uint q32 = reinterpret_cast<device const uint*>(blk + 16u + chunk * 32u + il)[0];
        float4 w_lo = d1 * float4(
            float(q32 & 0xFu),
            float((q32 >> 8) & 0xFu),
            float((q32 >> 16) & 0xFu),
            float((q32 >> 24) & 0xFu)
        ) - min1;
        float4 w_hi = d2 * float4(
            float((q32 >> 4) & 0xFu),
            float((q32 >> 12) & 0xFu),
            float((q32 >> 20) & 0xFu),
            float((q32 >> 28) & 0xFu)
        ) - min2;

        uint v4_off = (b * 256u + chunk * 64u + il) >> 2;
        acc0 += dot(float4(a0[v4_off]), w_lo) + dot(float4(a0[v4_off + 8u]), w_hi);
        acc1 += dot(float4(a1[v4_off]), w_lo) + dot(float4(a1[v4_off + 8u]), w_hi);
        acc2 += dot(float4(a2[v4_off]), w_lo) + dot(float4(a2[v4_off + 8u]), w_hi);
        acc3 += dot(float4(a3[v4_off]), w_lo) + dot(float4(a3[v4_off + 8u]), w_hi);
    }

    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    float s2 = simd_sum(acc2);
    float s3 = simd_sum(acc3);
    if (lane == 0u) {
        C[n] = half(s0);
        if (p.M > 1u) C[p.N + n] = half(s1);
        if (p.M > 2u) C[2u * p.N + n] = half(s2);
        if (p.M > 3u) C[3u * p.N + n] = half(s3);
    }
}

kernel void quant_matmul_q4_k(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n = tgid.x * 4u + tid.y;
    if (m >= p.M || n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K / 256u;
    uint row_bytes = nb * 144u;
    device const uchar* row = W + n * row_bytes;
    uint a_base = m * p.K;

    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        device const uchar* blk = row + b * 144u;
        float d = float(read_f16_unaligned(blk));
        float dmin = float(read_f16_unaligned(blk + 2u));
        device const uchar* scales = blk + 4u;
        device const uchar* qs = blk + 16u;
        uint base = a_base + b * 256u;
        for (uint chunk = 0u; chunk < 4u; chunk++) {
            uchar sc1, m1, sc2, m2;
            get_scale_min_k4(chunk * 2u, scales, sc1, m1);
            get_scale_min_k4(chunk * 2u + 1u, scales, sc2, m2);
            float d1 = d * float(sc1);
            float min1 = dmin * float(m1);
            float d2 = d * float(sc2);
            float min2 = dmin * float(m2);
            device const uchar* qc = qs + chunk * 32u;
            uint a_off = base + chunk * 64u;
            for (uint l = 0u; l < 32u; l++) {
                uchar q = qc[l];
                float v0 = d1 * float(q & 0xFu) - min1;
                float v1 = d2 * float(q >> 4) - min2;
                sum += load_elem(A, a_off + l, p.a_dtype) * v0
                     + load_elem(A, a_off + 32u + l, p.a_dtype) * v1;
            }
        }
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

// ============================================================================
// Q6_K: 210 bytes per 256 weights (2-byte aligned blocks; all 32 lanes cooperate)
// ============================================================================
template<typename ElemT, typename Vec2T, uint NR>
inline void quant_matmul_q6_k_m1_impl(
    device const ElemT* A,
    device const uchar* W,
    device ElemT* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n0 = (tgid.x * 2u + tid.y) * NR;
    if (n0 >= p.N) return;

    uint lane = tid.x;
    uint nb = p.K >> 8;
    uint row_bytes = nb * 210u;
    uint half_i = lane >> 4;        // 0..1
    uint l0 = (lane & 15u) << 1;    // 0, 2, ..., 30
    uint is = l0 >> 4;              // 0 or 1

    device const uchar* rows[NR];
    float sum[NR];
    bool valid[NR];
    for (uint r = 0u; r < NR; r++) {
        valid[r] = (n0 + r) < p.N;
        rows[r] = W + (valid[r] ? (n0 + r) : n0) * row_bytes;
        sum[r] = 0.0f;
    }

    device const Vec2T* a2 = reinterpret_cast<device const Vec2T*>(A);
    for (uint b = 0u; b < nb; b++) {
        uint v2_base = (b * 256u + half_i * 128u + l0) >> 1;
        float2 va0 = float2(a2[v2_base]);
        float2 va1 = float2(a2[v2_base + 16u]); // +32 elems
        float2 va2 = float2(a2[v2_base + 32u]); // +64 elems
        float2 va3 = float2(a2[v2_base + 48u]); // +96 elems

        for (uint r = 0u; r < NR; r++) {
            device const uchar* blk = rows[r] + b * 210u;
            float d = float(reinterpret_cast<device const half*>(blk + 208u)[0]);
            device const uchar* ql_h = blk + half_i * 64u;
            device const uchar* qh_h = blk + 128u + half_i * 32u;
            device const ushort* sc16 = reinterpret_cast<device const ushort*>(blk + 192u + half_i * 8u);
            uint sc_shift = is << 3;

            ushort qlo0 = reinterpret_cast<device const ushort*>(ql_h + l0)[0];
            ushort qlo1 = reinterpret_cast<device const ushort*>(ql_h + l0 + 32u)[0];
            ushort qhi = reinterpret_cast<device const ushort*>(qh_h + l0)[0];

            uchar ql0_a = uchar(qlo0 & 0xFFu);
            uchar ql0_b = uchar(qlo0 >> 8);
            uchar ql1_a = uchar(qlo1 & 0xFFu);
            uchar ql1_b = uchar(qlo1 >> 8);
            uchar qh_a = uchar(qhi & 0xFFu);
            uchar qh_b = uchar(qhi >> 8);

            float2 w0 = float2(
                float(int((ql0_a & 0xFu) | ((qh_a & 3u) << 4)) - 32),
                float(int((ql0_b & 0xFu) | ((qh_b & 3u) << 4)) - 32)
            );
            float2 w1 = float2(
                float(int((ql1_a & 0xFu) | (((qh_a >> 2) & 3u) << 4)) - 32),
                float(int((ql1_b & 0xFu) | (((qh_b >> 2) & 3u) << 4)) - 32)
            );
            float2 w2 = float2(
                float(int((ql0_a >> 4) | (((qh_a >> 4) & 3u) << 4)) - 32),
                float(int((ql0_b >> 4) | (((qh_b >> 4) & 3u) << 4)) - 32)
            );
            float2 w3 = float2(
                float(int((ql1_a >> 4) | (((qh_a >> 6) & 3u) << 4)) - 32),
                float(int((ql1_b >> 4) | (((qh_b >> 6) & 3u) << 4)) - 32)
            );

            float local_s = float(char((sc16[0] >> sc_shift) & 0xFFu)) * dot(va0, w0)
                          + float(char((sc16[1] >> sc_shift) & 0xFFu)) * dot(va1, w1)
                          + float(char((sc16[2] >> sc_shift) & 0xFFu)) * dot(va2, w2)
                          + float(char((sc16[3] >> sc_shift) & 0xFFu)) * dot(va3, w3);
            sum[r] += d * local_s;
        }
    }

    for (uint r = 0u; r < NR; r++) {
        float tot = simd_sum(sum[r]);
        if (lane == 0u && valid[r]) {
            C[n0 + r] = ElemT(tot);
        }
    }
}

// Dedicated FP16-ALU Q6_K M=1 kernel (half2 dot products, FP32 scale & accumulate)
template<uint NR>
inline void quant_matmul_q6_k_m1_f16_impl(
    device const half* A,
    device const uchar* W,
    device half* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n0 = (tgid.x * 2u + tid.y) * NR;
    if (n0 >= p.N) return;

    uint lane = tid.x;
    uint nb = p.K >> 8;
    uint row_bytes = nb * 210u;
    uint half_i = lane >> 4;
    uint l0 = (lane & 15u) << 1;
    uint is = l0 >> 4;
    uint sc_shift = is << 3;

    device const uchar* rows[NR];
    float sum[NR];
    bool valid[NR];
    for (uint r = 0u; r < NR; r++) {
        valid[r] = (n0 + r) < p.N;
        rows[r] = W + (valid[r] ? (n0 + r) : n0) * row_bytes;
        sum[r] = 0.0f;
    }

    device const half2* a2 = reinterpret_cast<device const half2*>(A);
    for (uint b = 0u; b < nb; b++) {
        uint v2_base = (b * 256u + half_i * 128u + l0) >> 1;
        half2 va0 = a2[v2_base];
        half2 va1 = a2[v2_base + 16u];
        half2 va2 = a2[v2_base + 32u];
        half2 va3 = a2[v2_base + 48u];

        for (uint r = 0u; r < NR; r++) {
            device const uchar* blk = rows[r] + b * 210u;
            float d = float(reinterpret_cast<device const half*>(blk + 208u)[0]);
            device const uchar* ql_h = blk + half_i * 64u;
            device const uchar* qh_h = blk + 128u + half_i * 32u;
            device const ushort* sc16 = reinterpret_cast<device const ushort*>(blk + 192u + half_i * 8u);

            ushort qlo0 = reinterpret_cast<device const ushort*>(ql_h + l0)[0];
            ushort qlo1 = reinterpret_cast<device const ushort*>(ql_h + l0 + 32u)[0];
            ushort qhi = reinterpret_cast<device const ushort*>(qh_h + l0)[0];

            uchar ql0_a = uchar(qlo0 & 0xFFu);
            uchar ql0_b = uchar(qlo0 >> 8);
            uchar ql1_a = uchar(qlo1 & 0xFFu);
            uchar ql1_b = uchar(qlo1 >> 8);
            uchar qh_a = uchar(qhi & 0xFFu);
            uchar qh_b = uchar(qhi >> 8);

            half2 w0 = half2(
                half(int((ql0_a & 0xFu) | ((qh_a & 3u) << 4)) - 32),
                half(int((ql0_b & 0xFu) | ((qh_b & 3u) << 4)) - 32)
            );
            half2 w1 = half2(
                half(int((ql1_a & 0xFu) | (((qh_a >> 2) & 3u) << 4)) - 32),
                half(int((ql1_b & 0xFu) | (((qh_b >> 2) & 3u) << 4)) - 32)
            );
            half2 w2 = half2(
                half(int((ql0_a >> 4) | (((qh_a >> 4) & 3u) << 4)) - 32),
                half(int((ql0_b >> 4) | (((qh_b >> 4) & 3u) << 4)) - 32)
            );
            half2 w3 = half2(
                half(int((ql1_a >> 4) | (((qh_a >> 6) & 3u) << 4)) - 32),
                half(int((ql1_b >> 4) | (((qh_b >> 6) & 3u) << 4)) - 32)
            );

            float local_s = float(char((sc16[0] >> sc_shift) & 0xFFu)) * float(dot(va0, w0))
                          + float(char((sc16[1] >> sc_shift) & 0xFFu)) * float(dot(va1, w1))
                          + float(char((sc16[2] >> sc_shift) & 0xFFu)) * float(dot(va2, w2))
                          + float(char((sc16[3] >> sc_shift) & 0xFFu)) * float(dot(va3, w3));
            sum[r] += d * local_s;
        }
    }

    for (uint r = 0u; r < NR; r++) {
        float tot = simd_sum(sum[r]);
        if (lane == 0u && valid[r]) {
            C[n0 + r] = half(tot);
        }
    }
}

kernel void quant_matmul_q6_k_m1_f16_r2(
    device const half* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q6_k_m1_f16_impl<2>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q6_k_m1_f16_r4(
    device const half* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q6_k_m1_f16_impl<4>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q6_k_m1_bf16_r2(
    device const bfloat* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q6_k_m1_impl<bfloat, bfloat2, 2>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q6_k_m1_bf16_r4(
    device const bfloat* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q6_k_m1_impl<bfloat, bfloat2, 4>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q6_k_m1_f32_r2(
    device const float* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q6_k_m1_impl<float, float2, 2>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q6_k_m1_f32_r4(
    device const float* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q6_k_m1_impl<float, float2, 4>(A, W, C, p, tgid, tid);
}

template<uint MAX_M>
inline void quant_matmul_q6_k_batched_impl(
    device const uchar* A,
    device const uchar* W,
    device uchar* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K >> 8;
    uint row_bytes = nb * 210u;
    device const uchar* row = W + n * row_bytes;
    uint M = min(p.M, MAX_M);
    float acc[MAX_M];
    for (uint m = 0u; m < MAX_M; m++) acc[m] = 0.0f;

    uint half_i = lane >> 4;
    uint l0 = (lane & 15u) << 1;
    uint is = l0 >> 4;
    uint k2 = p.K >> 1;

    for (uint b = 0u; b < nb; b++) {
        device const uchar* blk = row + b * 210u;
        float d = float(reinterpret_cast<device const half*>(blk + 208u)[0]);
        device const uchar* ql_h = blk + half_i * 64u;
        device const uchar* qh_h = blk + 128u + half_i * 32u;
        device const char* sc_h = reinterpret_cast<device const char*>(blk + 192u + half_i * 8u);

        ushort qlo0 = reinterpret_cast<device const ushort*>(ql_h + l0)[0];
        ushort qlo1 = reinterpret_cast<device const ushort*>(ql_h + l0 + 32u)[0];
        ushort qhi = reinterpret_cast<device const ushort*>(qh_h + l0)[0];
        uchar ql0_a = uchar(qlo0 & 0xFFu);
        uchar ql0_b = uchar(qlo0 >> 8);
        uchar ql1_a = uchar(qlo1 & 0xFFu);
        uchar ql1_b = uchar(qlo1 >> 8);
        uchar qh_a = uchar(qhi & 0xFFu);
        uchar qh_b = uchar(qhi >> 8);

        float2 w0 = (d * float(sc_h[is])) * float2(
            float(int((ql0_a & 0xFu) | ((qh_a & 3u) << 4)) - 32),
            float(int((ql0_b & 0xFu) | ((qh_b & 3u) << 4)) - 32)
        );
        float2 w1 = (d * float(sc_h[is + 2u])) * float2(
            float(int((ql1_a & 0xFu) | (((qh_a >> 2) & 3u) << 4)) - 32),
            float(int((ql1_b & 0xFu) | (((qh_b >> 2) & 3u) << 4)) - 32)
        );
        float2 w2 = (d * float(sc_h[is + 4u])) * float2(
            float(int((ql0_a >> 4) | (((qh_a >> 4) & 3u) << 4)) - 32),
            float(int((ql0_b >> 4) | (((qh_b >> 4) & 3u) << 4)) - 32)
        );
        float2 w3 = (d * float(sc_h[is + 6u])) * float2(
            float(int((ql1_a >> 4) | (((qh_a >> 6) & 3u) << 4)) - 32),
            float(int((ql1_b >> 4) | (((qh_b >> 6) & 3u) << 4)) - 32)
        );

        uint v2_off = (b * 256u + half_i * 128u + l0) >> 1;
        if (p.a_dtype == DTYPE_F16) {
            device const half2* a2 = reinterpret_cast<device const half2*>(A);
            for (uint m = 0u; m < M; m++) {
                uint base2 = m * k2 + v2_off;
                acc[m] += dot(float2(a2[base2]), w0)
                        + dot(float2(a2[base2 + 16u]), w1)
                        + dot(float2(a2[base2 + 32u]), w2)
                        + dot(float2(a2[base2 + 48u]), w3);
            }
        } else if (p.a_dtype == DTYPE_BF16) {
            device const bfloat2* a2 = reinterpret_cast<device const bfloat2*>(A);
            for (uint m = 0u; m < M; m++) {
                uint base2 = m * k2 + v2_off;
                acc[m] += dot(float2(a2[base2]), w0)
                        + dot(float2(a2[base2 + 16u]), w1)
                        + dot(float2(a2[base2 + 32u]), w2)
                        + dot(float2(a2[base2 + 48u]), w3);
            }
        } else {
            uint a_off = v2_off * 2u;
            for (uint m = 0u; m < M; m++) {
                uint base = m * p.K + a_off;
                acc[m] += load_elem(A, base, p.a_dtype) * w0.x
                        + load_elem(A, base + 1u, p.a_dtype) * w0.y
                        + load_elem(A, base + 32u, p.a_dtype) * w1.x
                        + load_elem(A, base + 33u, p.a_dtype) * w1.y
                        + load_elem(A, base + 64u, p.a_dtype) * w2.x
                        + load_elem(A, base + 65u, p.a_dtype) * w2.y
                        + load_elem(A, base + 96u, p.a_dtype) * w3.x
                        + load_elem(A, base + 97u, p.a_dtype) * w3.y;
            }
        }
    }

    for (uint m = 0u; m < M; m++) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) store_elem(C, m * p.N + n, p.out_dtype, s);
    }
}

kernel void quant_matmul_q6_k_batched_4(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q6_k_batched_impl<4>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q6_k_batched_8(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q6_k_batched_impl<8>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q6_k_b4_f16(
    device const half* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K >> 8;
    device const uchar* row = W + n * (nb * 210u);

    uint r1 = min(1u, p.M - 1u);
    uint r2 = min(2u, p.M - 1u);
    uint r3 = min(3u, p.M - 1u);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    uint half_i = lane >> 4;
    uint l0 = (lane & 15u) << 1;
    uint sc_shift = (l0 >> 4) << 3;
    uint k2 = p.K >> 1;
    device const half2* a0 = reinterpret_cast<device const half2*>(A);
    device const half2* a1 = a0 + r1 * k2;
    device const half2* a2 = a0 + r2 * k2;
    device const half2* a3 = a0 + r3 * k2;

    for (uint b = 0u; b < nb; b++) {
        device const uchar* blk = row + b * 210u;
        float d = float(reinterpret_cast<device const half*>(blk + 208u)[0]);
        device const uchar* ql_h = blk + half_i * 64u;
        device const uchar* qh_h = blk + 128u + half_i * 32u;
        device const ushort* sc16 = reinterpret_cast<device const ushort*>(blk + 192u + half_i * 8u);

        ushort qlo0 = reinterpret_cast<device const ushort*>(ql_h + l0)[0];
        ushort qlo1 = reinterpret_cast<device const ushort*>(ql_h + l0 + 32u)[0];
        ushort qhi = reinterpret_cast<device const ushort*>(qh_h + l0)[0];
        uchar ql0_a = uchar(qlo0 & 0xFFu);
        uchar ql0_b = uchar(qlo0 >> 8);
        uchar ql1_a = uchar(qlo1 & 0xFFu);
        uchar ql1_b = uchar(qlo1 >> 8);
        uchar qh_a = uchar(qhi & 0xFFu);
        uchar qh_b = uchar(qhi >> 8);

        float2 w0 = (d * float(char((sc16[0] >> sc_shift) & 0xFFu))) * float2(
            float(int((ql0_a & 0xFu) | ((qh_a & 3u) << 4)) - 32),
            float(int((ql0_b & 0xFu) | ((qh_b & 3u) << 4)) - 32)
        );
        float2 w1 = (d * float(char((sc16[1] >> sc_shift) & 0xFFu))) * float2(
            float(int((ql1_a & 0xFu) | (((qh_a >> 2) & 3u) << 4)) - 32),
            float(int((ql1_b & 0xFu) | (((qh_b >> 2) & 3u) << 4)) - 32)
        );
        float2 w2 = (d * float(char((sc16[2] >> sc_shift) & 0xFFu))) * float2(
            float(int((ql0_a >> 4) | (((qh_a >> 4) & 3u) << 4)) - 32),
            float(int((ql0_b >> 4) | (((qh_b >> 4) & 3u) << 4)) - 32)
        );
        float2 w3 = (d * float(char((sc16[3] >> sc_shift) & 0xFFu))) * float2(
            float(int((ql1_a >> 4) | (((qh_a >> 6) & 3u) << 4)) - 32),
            float(int((ql1_b >> 4) | (((qh_b >> 6) & 3u) << 4)) - 32)
        );

        uint v2_off = (b * 256u + half_i * 128u + l0) >> 1;
        acc0 += dot(float2(a0[v2_off]), w0) + dot(float2(a0[v2_off + 16u]), w1)
              + dot(float2(a0[v2_off + 32u]), w2) + dot(float2(a0[v2_off + 48u]), w3);
        acc1 += dot(float2(a1[v2_off]), w0) + dot(float2(a1[v2_off + 16u]), w1)
              + dot(float2(a1[v2_off + 32u]), w2) + dot(float2(a1[v2_off + 48u]), w3);
        acc2 += dot(float2(a2[v2_off]), w0) + dot(float2(a2[v2_off + 16u]), w1)
              + dot(float2(a2[v2_off + 32u]), w2) + dot(float2(a2[v2_off + 48u]), w3);
        acc3 += dot(float2(a3[v2_off]), w0) + dot(float2(a3[v2_off + 16u]), w1)
              + dot(float2(a3[v2_off + 32u]), w2) + dot(float2(a3[v2_off + 48u]), w3);
    }

    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    float s2 = simd_sum(acc2);
    float s3 = simd_sum(acc3);
    if (lane == 0u) {
        C[n] = half(s0);
        if (p.M > 1u) C[p.N + n] = half(s1);
        if (p.M > 2u) C[2u * p.N + n] = half(s2);
        if (p.M > 3u) C[3u * p.N + n] = half(s3);
    }
}

kernel void quant_matmul_q6_k(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n = tgid.x * 4u + tid.y;
    if (m >= p.M || n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K / 256u;
    uint row_bytes = nb * 210u;
    device const uchar* row = W + n * row_bytes;
    uint a_base = m * p.K;

    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        device const uchar* blk = row + b * 210u;
        device const uchar* ql = blk;
        device const uchar* qh = blk + 128u;
        device const char* sc = reinterpret_cast<device const char*>(blk + 192u);
        float d = float(read_f16_unaligned(blk + 208u));
        uint base = a_base + b * 256u;
        for (uint h = 0u; h < 2u; h++) {
            device const uchar* ql_h = ql + h * 64u;
            device const uchar* qh_h = qh + h * 32u;
            device const char* sc_h = sc + h * 8u;
            uint a_h = base + h * 128u;
            for (uint l = 0u; l < 32u; l++) {
                uint is = l / 16u;
                uchar q_lo0 = ql_h[l];
                uchar q_lo1 = ql_h[l + 32u];
                uchar q_hi = qh_h[l];
                int q1 = int((q_lo0 & 0xFu) | ((q_hi & 3u) << 4)) - 32;
                int q2 = int((q_lo1 & 0xFu) | (((q_hi >> 2) & 3u) << 4)) - 32;
                int q3 = int((q_lo0 >> 4) | (((q_hi >> 4) & 3u) << 4)) - 32;
                int q4 = int((q_lo1 >> 4) | (((q_hi >> 6) & 3u) << 4)) - 32;
                sum += d * (float(sc_h[is]) * float(q1) * load_elem(A, a_h + l, p.a_dtype)
                          + float(sc_h[is + 2u]) * float(q2) * load_elem(A, a_h + 32u + l, p.a_dtype)
                          + float(sc_h[is + 4u]) * float(q3) * load_elem(A, a_h + 64u + l, p.a_dtype)
                          + float(sc_h[is + 6u]) * float(q4) * load_elem(A, a_h + 96u + l, p.a_dtype));
            }
        }
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

// ============================================================================
// Q8_0: 34 bytes per 32 weights (4 lanes per block -> 8 weights/lane)
// ============================================================================
template<typename ElemT, typename Vec4T, uint NR>
inline void quant_matmul_q8_0_m1_impl(
    device const ElemT* A,
    device const uchar* W,
    device ElemT* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n0 = (tgid.x * 2u + tid.y) * NR;
    if (n0 >= p.N) return;

    uint lane = tid.x;
    uint nb = p.K >> 5;
    uint row_bytes = nb * 34u;
    uint total_units = nb * 4u;

    device const uchar* rows[NR];
    float sum[NR];
    bool valid[NR];
    for (uint r = 0u; r < NR; r++) {
        valid[r] = (n0 + r) < p.N;
        rows[r] = W + (valid[r] ? (n0 + r) : n0) * row_bytes;
        sum[r] = 0.0f;
    }

    for (uint u = lane; u < total_units; u += 32u) {
        uint b = u >> 2;
        uint s4 = u & 3u;
        uint v4_idx = (b * 32u + s4 * 8u) >> 2;
        float4 va0 = load_a4<ElemT, Vec4T>(A, v4_idx);
        float4 va1 = load_a4<ElemT, Vec4T>(A, v4_idx + 1u);

        for (uint r = 0u; r < NR; r++) {
            device const uchar* blk = rows[r] + b * 34u;
            float d = float(reinterpret_cast<device const half*>(blk)[0]);
            device const char* qs = reinterpret_cast<device const char*>(blk + 2u + s4 * 8u);
            float4 w0 = float4(float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3]));
            float4 w1 = float4(float(qs[4]), float(qs[5]), float(qs[6]), float(qs[7]));
            sum[r] += d * (dot(va0, w0) + dot(va1, w1));
        }
    }

    for (uint r = 0u; r < NR; r++) {
        float tot = simd_sum(sum[r]);
        if (lane == 0u && valid[r]) {
            C[n0 + r] = ElemT(tot);
        }
    }
}

kernel void quant_matmul_q8_0_m1_f16_r2(
    device const half* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q8_0_m1_impl<half, half4, 2>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q8_0_m1_bf16_r2(
    device const bfloat* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q8_0_m1_impl<bfloat, bfloat4, 2>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q8_0_m1_f32_r2(
    device const float* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q8_0_m1_impl<float, float4, 2>(A, W, C, p, tgid, tid);
}

template<uint MAX_M>
inline void quant_matmul_q8_0_batched_impl(
    device const uchar* A,
    device const uchar* W,
    device uchar* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K >> 5;
    uint row_bytes = nb * 34u;
    device const uchar* row = W + n * row_bytes;
    uint M = min(p.M, MAX_M);
    float acc[MAX_M];
    for (uint m = 0u; m < MAX_M; m++) acc[m] = 0.0f;

    uint total_units = nb * 4u;
    uint k4 = p.K >> 2;
    for (uint u = lane; u < total_units; u += 32u) {
        uint b = u >> 2;
        uint s4 = u & 3u;
        device const uchar* blk = row + b * 34u;
        float d = float(reinterpret_cast<device const half*>(blk)[0]);
        device const char* qs = reinterpret_cast<device const char*>(blk + 2u + s4 * 8u);
        float4 w0 = d * float4(float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3]));
        float4 w1 = d * float4(float(qs[4]), float(qs[5]), float(qs[6]), float(qs[7]));
        uint v4_off = (b * 32u + s4 * 8u) >> 2;

        if (p.a_dtype == DTYPE_F16) {
            device const half4* a4 = reinterpret_cast<device const half4*>(A);
            for (uint m = 0u; m < M; m++) {
                acc[m] += dot(float4(a4[m * k4 + v4_off]), w0) + dot(float4(a4[m * k4 + v4_off + 1u]), w1);
            }
        } else if (p.a_dtype == DTYPE_BF16) {
            device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A);
            for (uint m = 0u; m < M; m++) {
                acc[m] += dot(float4(a4[m * k4 + v4_off]), w0) + dot(float4(a4[m * k4 + v4_off + 1u]), w1);
            }
        } else {
            uint k_off = v4_off * 4u;
            for (uint m = 0u; m < M; m++) {
                uint ab = m * p.K + k_off;
                float4 va0 = float4(load_elem(A, ab, p.a_dtype), load_elem(A, ab + 1u, p.a_dtype), load_elem(A, ab + 2u, p.a_dtype), load_elem(A, ab + 3u, p.a_dtype));
                float4 va1 = float4(load_elem(A, ab + 4u, p.a_dtype), load_elem(A, ab + 5u, p.a_dtype), load_elem(A, ab + 6u, p.a_dtype), load_elem(A, ab + 7u, p.a_dtype));
                acc[m] += dot(va0, w0) + dot(va1, w1);
            }
        }
    }
    for (uint m = 0u; m < M; m++) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) store_elem(C, m * p.N + n, p.out_dtype, s);
    }
}

kernel void quant_matmul_q8_0_batched_8(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_q8_0_batched_impl<8>(A, W, C, p, tgid, tid);
}

kernel void quant_matmul_q8_0(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n = tgid.x * 4u + tid.y;
    if (m >= p.M || n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K / 32u;
    uint row_bytes = nb * 34u;
    device const uchar* row = W + n * row_bytes;
    uint a_base = m * p.K;

    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        device const uchar* blk = row + b * 34u;
        float d = float(read_f16_unaligned(blk));
        device const char* qs = reinterpret_cast<device const char*>(blk + 2u);
        uint base = a_base + b * 32u;
        float bsum = 0.0f;
        for (uint l = 0u; l < 32u; l++) {
            bsum += load_elem(A, base + l, p.a_dtype) * float(qs[l]);
        }
        sum += d * bsum;
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

// ============================================================================
// AWQ INT4: qweight [K, N/8] U32, qzeros [K/gs, N/8] U32, scales [K/gs, N]
// Coalesced pack_col decode with split-K & hoisted scales/qzeros
// ============================================================================
constant uint AWQ_COL_TO_NIBBLE[8] = {0, 4, 1, 5, 2, 6, 3, 7};

// Grid: (ceil(n8 / 16), 1, 1), TG: (16, 8, 1)
kernel void quant_matmul_awq_m1(
    device const uchar* A [[buffer(0)]],
    device const uint* qweight [[buffer(1)]],
    device const uint* qzeros [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    threadgroup float shared[8u * 16u * 8u];
    uint n8 = p.N >> 3;
    uint pack_col = tgid.x * 16u + tid.x;
    uint k_split = tid.y;
    uint gs = p.group_size;
    uint ng = p.K / gs;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (pack_col < n8) {
        uint col0 = pack_col * 8u;
        for (uint g = k_split; g < ng; g += 8u) {
            uint qz = qzeros[g * n8 + pack_col];
            float sc0 = load_elem(scales, g * p.N + col0, p.scale_dtype);
            float sc1 = load_elem(scales, g * p.N + col0 + 1u, p.scale_dtype);
            float sc2 = load_elem(scales, g * p.N + col0 + 2u, p.scale_dtype);
            float sc3 = load_elem(scales, g * p.N + col0 + 3u, p.scale_dtype);
            float sc4 = load_elem(scales, g * p.N + col0 + 4u, p.scale_dtype);
            float sc5 = load_elem(scales, g * p.N + col0 + 5u, p.scale_dtype);
            float sc6 = load_elem(scales, g * p.N + col0 + 6u, p.scale_dtype);
            float sc7 = load_elem(scales, g * p.N + col0 + 7u, p.scale_dtype);

            float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float g_a_sum = 0.0f;
            uint k_start = g * gs;
            uint k_end = k_start + gs;
            for (uint k = k_start; k < k_end; k++) {
                float va = load_elem(A, k, p.a_dtype);
                uint qw = qweight[k * n8 + pack_col];
                g_a_sum += va;
                g_acc[0] += va * float(qw & 0xFu);
                g_acc[2] += va * float((qw >> 4) & 0xFu);
                g_acc[4] += va * float((qw >> 8) & 0xFu);
                g_acc[6] += va * float((qw >> 12) & 0xFu);
                g_acc[1] += va * float((qw >> 16) & 0xFu);
                g_acc[3] += va * float((qw >> 20) & 0xFu);
                g_acc[5] += va * float((qw >> 24) & 0xFu);
                g_acc[7] += va * float((qw >> 28) & 0xFu);
            }
            acc[0] += sc0 * (g_acc[0] - float(qz & 0xFu) * g_a_sum);
            acc[2] += sc2 * (g_acc[2] - float((qz >> 4) & 0xFu) * g_a_sum);
            acc[4] += sc4 * (g_acc[4] - float((qz >> 8) & 0xFu) * g_a_sum);
            acc[6] += sc6 * (g_acc[6] - float((qz >> 12) & 0xFu) * g_a_sum);
            acc[1] += sc1 * (g_acc[1] - float((qz >> 16) & 0xFu) * g_a_sum);
            acc[3] += sc3 * (g_acc[3] - float((qz >> 20) & 0xFu) * g_a_sum);
            acc[5] += sc5 * (g_acc[5] - float((qz >> 24) & 0xFu) * g_a_sum);
            acc[7] += sc7 * (g_acc[7] - float((qz >> 28) & 0xFu) * g_a_sum);
        }
    }

    uint base_sh = (k_split * 16u + tid.x) * 8u;
    for (uint j = 0u; j < 8u; j++) {
        shared[base_sh + j] = acc[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (pack_col < n8) {
        uint j = tid.y;
        float tot = 0.0f;
        for (uint s = 0u; s < 8u; s++) {
            tot += shared[(s * 16u + tid.x) * 8u + j];
        }
        store_elem(C, pack_col * 8u + j, p.out_dtype, tot);
    }
}

template<uint MAX_M>
inline void quant_matmul_awq_batched_impl(
    device const uchar* A,
    device const uint* qweight,
    device const uint* qzeros,
    device const uchar* scales,
    device uchar* C,
    constant QuantParams& p,
    threadgroup float* shared,
    uint2 tgid,
    uint2 tid
) {
    uint n8 = p.N >> 3;
    uint pack_col = tgid.x * 16u + tid.x;
    uint k_split = tid.y;
    uint M = min(p.M, MAX_M);
    uint gs = p.group_size;
    uint ng = p.K / gs;

    float acc[MAX_M][8];
    for (uint m = 0u; m < MAX_M; m++) {
        for (uint j = 0u; j < 8u; j++) acc[m][j] = 0.0f;
    }

    if (pack_col < n8) {
        uint col0 = pack_col * 8u;
        for (uint g = k_split; g < ng; g += 8u) {
            uint qz = qzeros[g * n8 + pack_col];
            float sc[8];
            for (uint j = 0u; j < 8u; j++) {
                sc[j] = load_elem(scales, g * p.N + col0 + j, p.scale_dtype);
            }
            float z[8] = {
                float(qz & 0xFu),
                float((qz >> 16) & 0xFu),
                float((qz >> 4) & 0xFu),
                float((qz >> 20) & 0xFu),
                float((qz >> 8) & 0xFu),
                float((qz >> 24) & 0xFu),
                float((qz >> 12) & 0xFu),
                float((qz >> 28) & 0xFu)
            };

            uint k_start = g * gs;
            uint k_end = k_start + gs;
            float g_acc[MAX_M][8];
            float g_a_sum[MAX_M];
            for (uint m = 0u; m < M; m++) {
                g_a_sum[m] = 0.0f;
                for (uint j = 0u; j < 8u; j++) g_acc[m][j] = 0.0f;
            }
            for (uint k = k_start; k < k_end; k++) {
                uint qw = qweight[k * n8 + pack_col];
                float w0 = float(qw & 0xFu);
                float w2 = float((qw >> 4) & 0xFu);
                float w4 = float((qw >> 8) & 0xFu);
                float w6 = float((qw >> 12) & 0xFu);
                float w1 = float((qw >> 16) & 0xFu);
                float w3 = float((qw >> 20) & 0xFu);
                float w5 = float((qw >> 24) & 0xFu);
                float w7 = float((qw >> 28) & 0xFu);
                for (uint m = 0u; m < M; m++) {
                    float va = load_elem(A, m * p.K + k, p.a_dtype);
                    g_a_sum[m] += va;
                    g_acc[m][0] += va * w0;
                    g_acc[m][1] += va * w1;
                    g_acc[m][2] += va * w2;
                    g_acc[m][3] += va * w3;
                    g_acc[m][4] += va * w4;
                    g_acc[m][5] += va * w5;
                    g_acc[m][6] += va * w6;
                    g_acc[m][7] += va * w7;
                }
            }
            for (uint m = 0u; m < M; m++) {
                for (uint j = 0u; j < 8u; j++) {
                    acc[m][j] += sc[j] * (g_acc[m][j] - z[j] * g_a_sum[m]);
                }
            }
        }
    }

    for (uint m = 0u; m < M; m++) {
        uint base_sh = (k_split * 16u + tid.x) * 8u;
        for (uint j = 0u; j < 8u; j++) {
            shared[base_sh + j] = acc[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pack_col < n8) {
            uint j = tid.y;
            float tot = 0.0f;
            for (uint s = 0u; s < 8u; s++) {
                tot += shared[(s * 16u + tid.x) * 8u + j];
            }
            store_elem(C, m * p.N + pack_col * 8u + j, p.out_dtype, tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void quant_matmul_awq_batched_4(
    device const uchar* A [[buffer(0)]],
    device const uint* qweight [[buffer(1)]],
    device const uint* qzeros [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    threadgroup float shared[8u * 16u * 8u];
    quant_matmul_awq_batched_impl<4>(A, qweight, qzeros, scales, C, p, shared, tgid, tid);
}

kernel void quant_matmul_awq_batched_8(
    device const uchar* A [[buffer(0)]],
    device const uint* qweight [[buffer(1)]],
    device const uint* qzeros [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    threadgroup float shared[8u * 16u * 8u];
    quant_matmul_awq_batched_impl<8>(A, qweight, qzeros, scales, C, p, shared, tgid, tid);
}

kernel void quant_matmul_awq(
    device const uchar* A [[buffer(0)]],
    device const uint* qweight [[buffer(1)]],
    device const uint* qzeros [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n = tgid.x * 4u + tid.y;
    if (m >= p.M || n >= p.N) return;
    uint lane = tid.x;
    uint n8 = p.N / 8u;
    uint pack_col = n / 8u;
    uint shift = AWQ_COL_TO_NIBBLE[n % 8u] * 4u;
    uint a_base = m * p.K;

    float sum = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        uint g = k / p.group_size;
        int w_val = int((qweight[k * n8 + pack_col] >> shift) & 0xFu);
        int z_val = int((qzeros[g * n8 + pack_col] >> shift) & 0xFu);
        float sc = load_elem(scales, g * p.N + n, p.scale_dtype);
        sum += load_elem(A, a_base + k, p.a_dtype) * (float(w_val - z_val) * sc);
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

// ============================================================================
// GPTQ INT4: qweight [K/8, N] U32, qzeros [K/gs, N/8] U32 (+1), scales [K/gs, N], g_idx optional
// ============================================================================
kernel void quant_matmul_gptq(
    device const uchar* A [[buffer(0)]],
    device const uint* qweight [[buffer(1)]],
    device const uint* qzeros [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device const int* g_idx [[buffer(4)]],
    device uchar* C [[buffer(5)]],
    constant QuantParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n = tgid.x * 4u + tid.y;
    if (m >= p.M || n >= p.N) return;
    uint lane = tid.x;
    uint n8 = p.N / 8u;
    uint pack_col = n / 8u;
    uint col_shift = (n % 8u) * 4u;
    uint a_base = m * p.K;
    bool has_gidx = (p.block_rows != 0u);

    float sum = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        uint g = has_gidx ? uint(g_idx[k]) : (k / p.group_size);
        uint qw = qweight[(k / 8u) * p.N + n];
        int w_val = int((qw >> ((k % 8u) * 4u)) & 0xFu);
        int z_val = int((qzeros[g * n8 + pack_col] >> col_shift) & 0xFu) + 1;
        float sc = load_elem(scales, g * p.N + n, p.scale_dtype);
        sum += load_elem(A, a_base + k, p.a_dtype) * (float(w_val - z_val) * sc);
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

// ============================================================================
// FP8 E4M3FN Weight-Only & W8A8 FP8 (LUT-accelerated decode + batched)
// ============================================================================
kernel void quant_matmul_fp8_vec1(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const uchar* scale_inv [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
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
    uint k4 = p.K >> 2;

    device const uchar4* w0 = reinterpret_cast<device const uchar4*>(W + n0 * p.K);
    device const uchar4* w1 = reinterpret_cast<device const uchar4*>(W + (has1 ? n1 : n0) * p.K);
    device const uchar4* w2 = reinterpret_cast<device const uchar4*>(W + (has2 ? n2 : n0) * p.K);
    device const uchar4* w3 = reinterpret_cast<device const uchar4*>(W + (has3 ? n3 : n0) * p.K);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    if (p.block_rows == 0u || p.block_cols == 0u) {
        if ((p.K & 3u) == 0u && p.a_dtype == DTYPE_BF16) {
            device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A + a_base * 2u);
            for (uint i = lane; i < k4; i += 32u) {
                float4 va = float4(a4[i]);
                sum0 += dot(va, fp8_e4m3_to_float4_lut(w0[i]));
                if (has1) sum1 += dot(va, fp8_e4m3_to_float4_lut(w1[i]));
                if (has2) sum2 += dot(va, fp8_e4m3_to_float4_lut(w2[i]));
                if (has3) sum3 += dot(va, fp8_e4m3_to_float4_lut(w3[i]));
            }
        } else if ((p.K & 3u) == 0u && p.a_dtype == DTYPE_F16) {
            device const half4* a4 = reinterpret_cast<device const half4*>(A + a_base * 2u);
            for (uint i = lane; i < k4; i += 32u) {
                float4 va = float4(a4[i]);
                sum0 += dot(va, fp8_e4m3_to_float4_lut(w0[i]));
                if (has1) sum1 += dot(va, fp8_e4m3_to_float4_lut(w1[i]));
                if (has2) sum2 += dot(va, fp8_e4m3_to_float4_lut(w2[i]));
                if (has3) sum3 += dot(va, fp8_e4m3_to_float4_lut(w3[i]));
            }
        } else if ((p.K & 3u) == 0u && p.a_dtype == DTYPE_F32) {
            device const float4* a4 = reinterpret_cast<device const float4*>(A + a_base * 4u);
            for (uint i = lane; i < k4; i += 32u) {
                float4 va = a4[i];
                sum0 += dot(va, fp8_e4m3_to_float4_lut(w0[i]));
                if (has1) sum1 += dot(va, fp8_e4m3_to_float4_lut(w1[i]));
                if (has2) sum2 += dot(va, fp8_e4m3_to_float4_lut(w2[i]));
                if (has3) sum3 += dot(va, fp8_e4m3_to_float4_lut(w3[i]));
            }
        } else {
            for (uint k = lane; k < p.K; k += 32u) {
                float va = load_elem(A, a_base + k, p.a_dtype);
                sum0 += va * fp8_e4m3_to_float_lut(W[n0 * p.K + k]);
                if (has1) sum1 += va * fp8_e4m3_to_float_lut(W[n1 * p.K + k]);
                if (has2) sum2 += va * fp8_e4m3_to_float_lut(W[n2 * p.K + k]);
                if (has3) sum3 += va * fp8_e4m3_to_float_lut(W[n3 * p.K + k]);
            }
        }
        float sc0 = (p.scale_elems == 1u) ? load_elem(scale_inv, 0u, p.scale_dtype) : load_elem(scale_inv, n0, p.scale_dtype);
        float sc1 = (p.scale_elems == 1u) ? sc0 : (has1 ? load_elem(scale_inv, n1, p.scale_dtype) : sc0);
        float sc2 = (p.scale_elems == 1u) ? sc0 : (has2 ? load_elem(scale_inv, n2, p.scale_dtype) : sc0);
        float sc3 = (p.scale_elems == 1u) ? sc0 : (has3 ? load_elem(scale_inv, n3, p.scale_dtype) : sc0);
        sum0 = simd_sum(sum0) * sc0;
        sum1 = simd_sum(sum1) * sc1;
        sum2 = simd_sum(sum2) * sc2;
        sum3 = simd_sum(sum3) * sc3;
    } else {
        uint sc_cols = (p.K + p.block_cols - 1u) / p.block_cols;
        uint rb0 = n0 / p.block_rows;
        uint rb1 = (has1 ? n1 : n0) / p.block_rows;
        uint rb2 = (has2 ? n2 : n0) / p.block_rows;
        uint rb3 = (has3 ? n3 : n0) / p.block_rows;
        if ((p.K & 3u) == 0u && (p.block_cols & 3u) == 0u && p.a_dtype == DTYPE_F16) {
            device const half4* a4 = reinterpret_cast<device const half4*>(A + a_base * 2u);
            for (uint i = lane; i < k4; i += 32u) {
                uint cb = (i * 4u) / p.block_cols;
                float4 va = float4(a4[i]);
                sum0 += dot(va, fp8_e4m3_to_float4_lut(w0[i])) * load_elem(scale_inv, rb0 * sc_cols + cb, p.scale_dtype);
                if (has1) sum1 += dot(va, fp8_e4m3_to_float4_lut(w1[i])) * load_elem(scale_inv, rb1 * sc_cols + cb, p.scale_dtype);
                if (has2) sum2 += dot(va, fp8_e4m3_to_float4_lut(w2[i])) * load_elem(scale_inv, rb2 * sc_cols + cb, p.scale_dtype);
                if (has3) sum3 += dot(va, fp8_e4m3_to_float4_lut(w3[i])) * load_elem(scale_inv, rb3 * sc_cols + cb, p.scale_dtype);
            }
        } else if ((p.K & 3u) == 0u && (p.block_cols & 3u) == 0u && p.a_dtype == DTYPE_BF16) {
            device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A + a_base * 2u);
            for (uint i = lane; i < k4; i += 32u) {
                uint cb = (i * 4u) / p.block_cols;
                float4 va = float4(a4[i]);
                sum0 += dot(va, fp8_e4m3_to_float4_lut(w0[i])) * load_elem(scale_inv, rb0 * sc_cols + cb, p.scale_dtype);
                if (has1) sum1 += dot(va, fp8_e4m3_to_float4_lut(w1[i])) * load_elem(scale_inv, rb1 * sc_cols + cb, p.scale_dtype);
                if (has2) sum2 += dot(va, fp8_e4m3_to_float4_lut(w2[i])) * load_elem(scale_inv, rb2 * sc_cols + cb, p.scale_dtype);
                if (has3) sum3 += dot(va, fp8_e4m3_to_float4_lut(w3[i])) * load_elem(scale_inv, rb3 * sc_cols + cb, p.scale_dtype);
            }
        } else {
            for (uint k = lane; k < p.K; k += 32u) {
                uint cb = k / p.block_cols;
                float va = load_elem(A, a_base + k, p.a_dtype);
                sum0 += va * fp8_e4m3_to_float_lut(W[n0 * p.K + k]) * load_elem(scale_inv, rb0 * sc_cols + cb, p.scale_dtype);
                if (has1) sum1 += va * fp8_e4m3_to_float_lut(W[n1 * p.K + k]) * load_elem(scale_inv, rb1 * sc_cols + cb, p.scale_dtype);
                if (has2) sum2 += va * fp8_e4m3_to_float_lut(W[n2 * p.K + k]) * load_elem(scale_inv, rb2 * sc_cols + cb, p.scale_dtype);
                if (has3) sum3 += va * fp8_e4m3_to_float_lut(W[n3 * p.K + k]) * load_elem(scale_inv, rb3 * sc_cols + cb, p.scale_dtype);
            }
        }
        sum0 = simd_sum(sum0);
        sum1 = simd_sum(sum1);
        sum2 = simd_sum(sum2);
        sum3 = simd_sum(sum3);
    }

    if (lane == 0u) {
        store_elem(C, m * p.N + n0, p.out_dtype, sum0);
        if (has1) store_elem(C, m * p.N + n1, p.out_dtype, sum1);
        if (has2) store_elem(C, m * p.N + n2, p.out_dtype, sum2);
        if (has3) store_elem(C, m * p.N + n3, p.out_dtype, sum3);
    }
}

template<uint MAX_M>
inline void quant_matmul_fp8_batched_impl(
    device const uchar* A,
    device const uchar* W,
    device const uchar* scale_inv,
    device uchar* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;
    uint lane = tid.x;
    uint M = min(p.M, MAX_M);
    float acc[MAX_M];
    for (uint m = 0u; m < MAX_M; m++) acc[m] = 0.0f;

    device const uchar4* w4 = reinterpret_cast<device const uchar4*>(W + n * p.K);
    uint k4 = p.K >> 2;
    bool block_sc = (p.block_rows != 0u && p.block_cols != 0u);
    uint sc_cols = block_sc ? ((p.K + p.block_cols - 1u) / p.block_cols) : 1u;
    uint rb = block_sc ? (n / p.block_rows) : 0u;

    if ((p.K & 3u) == 0u && (!block_sc || (p.block_cols & 3u) == 0u) && p.a_dtype == DTYPE_BF16) {
        device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A);
        for (uint i = lane; i < k4; i += 32u) {
            float4 vw = fp8_e4m3_to_float4_lut(w4[i]);
            if (block_sc) vw *= load_elem(scale_inv, rb * sc_cols + ((i * 4u) / p.block_cols), p.scale_dtype);
            for (uint m = 0u; m < M; m++) acc[m] += dot(float4(a4[m * k4 + i]), vw);
        }
    } else if ((p.K & 3u) == 0u && (!block_sc || (p.block_cols & 3u) == 0u) && p.a_dtype == DTYPE_F16) {
        device const half4* a4 = reinterpret_cast<device const half4*>(A);
        for (uint i = lane; i < k4; i += 32u) {
            float4 vw = fp8_e4m3_to_float4_lut(w4[i]);
            if (block_sc) vw *= load_elem(scale_inv, rb * sc_cols + ((i * 4u) / p.block_cols), p.scale_dtype);
            for (uint m = 0u; m < M; m++) acc[m] += dot(float4(a4[m * k4 + i]), vw);
        }
    } else {
        uint w_base = n * p.K;
        for (uint k = lane; k < p.K; k += 32u) {
            float vw = fp8_e4m3_to_float_lut(W[w_base + k]);
            if (block_sc) vw *= load_elem(scale_inv, rb * sc_cols + (k / p.block_cols), p.scale_dtype);
            for (uint m = 0u; m < M; m++) acc[m] += load_elem(A, m * p.K + k, p.a_dtype) * vw;
        }
    }

    float sc_row = block_sc ? 1.0f : ((p.scale_elems == 1u) ? load_elem(scale_inv, 0u, p.scale_dtype) : load_elem(scale_inv, n, p.scale_dtype));
    for (uint m = 0u; m < M; m++) {
        float s = simd_sum(acc[m]) * sc_row;
        if (lane == 0u) store_elem(C, m * p.N + n, p.out_dtype, s);
    }
}

kernel void quant_matmul_fp8_batched_4(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const uchar* scale_inv [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_fp8_batched_impl<4>(A, W, scale_inv, C, p, tgid, tid);
}

kernel void quant_matmul_fp8_batched_8(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const uchar* scale_inv [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_fp8_batched_impl<8>(A, W, scale_inv, C, p, tgid, tid);
}

kernel void quant_matmul_fp8_b4_f16(
    device const half* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const uchar* scale_inv [[buffer(2)]],
    device half* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;
    uint lane = tid.x;
    uint k4 = p.K >> 2;
    device const uchar4* w4 = reinterpret_cast<device const uchar4*>(W + n * p.K);

    uint r1 = min(1u, p.M - 1u);
    uint r2 = min(2u, p.M - 1u);
    uint r3 = min(3u, p.M - 1u);
    device const half4* a0 = reinterpret_cast<device const half4*>(A);
    device const half4* a1 = a0 + r1 * k4;
    device const half4* a2 = a0 + r2 * k4;
    device const half4* a3 = a0 + r3 * k4;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    bool block_sc = (p.block_rows != 0u && p.block_cols != 0u);
    if (!block_sc) {
        for (uint i = lane; i < k4; i += 32u) {
            float4 vw = fp8_e4m3_to_float4_lut(w4[i]);
            acc0 += dot(float4(a0[i]), vw);
            acc1 += dot(float4(a1[i]), vw);
            acc2 += dot(float4(a2[i]), vw);
            acc3 += dot(float4(a3[i]), vw);
        }
        float sc = (p.scale_elems == 1u) ? load_elem(scale_inv, 0u, p.scale_dtype) : load_elem(scale_inv, n, p.scale_dtype);
        float s0 = simd_sum(acc0) * sc;
        float s1 = simd_sum(acc1) * sc;
        float s2 = simd_sum(acc2) * sc;
        float s3 = simd_sum(acc3) * sc;
        if (lane == 0u) {
            C[n] = half(s0);
            if (p.M > 1u) C[p.N + n] = half(s1);
            if (p.M > 2u) C[2u * p.N + n] = half(s2);
            if (p.M > 3u) C[3u * p.N + n] = half(s3);
        }
    } else {
        uint sc_cols = (p.K + p.block_cols - 1u) / p.block_cols;
        uint rb = n / p.block_rows;
        if ((p.block_cols & 3u) == 0u) {
            for (uint i = lane; i < k4; i += 32u) {
                float4 vw = fp8_e4m3_to_float4_lut(w4[i]) * load_elem(scale_inv, rb * sc_cols + ((i * 4u) / p.block_cols), p.scale_dtype);
                acc0 += dot(float4(a0[i]), vw);
                acc1 += dot(float4(a1[i]), vw);
                acc2 += dot(float4(a2[i]), vw);
                acc3 += dot(float4(a3[i]), vw);
            }
        } else {
            uint w_base = n * p.K;
            for (uint k = lane; k < p.K; k += 32u) {
                float vw = fp8_e4m3_to_float_lut(W[w_base + k]) * load_elem(scale_inv, rb * sc_cols + (k / p.block_cols), p.scale_dtype);
                acc0 += float(A[k]) * vw;
                acc1 += float(A[r1 * p.K + k]) * vw;
                acc2 += float(A[r2 * p.K + k]) * vw;
                acc3 += float(A[r3 * p.K + k]) * vw;
            }
        }
        float s0 = simd_sum(acc0);
        float s1 = simd_sum(acc1);
        float s2 = simd_sum(acc2);
        float s3 = simd_sum(acc3);
        if (lane == 0u) {
            C[n] = half(s0);
            if (p.M > 1u) C[p.N + n] = half(s1);
            if (p.M > 2u) C[2u * p.N + n] = half(s2);
            if (p.M > 3u) C[3u * p.N + n] = half(s3);
        }
    }
}

struct Fp8QuantParams {
    uint rows;
    uint cols;
    int x_dtype;
    int scale_dtype;
};

// Dynamic per-token FP8 E4M3 quantization: Grid (rows, 1, 1), TG (256, 1, 1)
kernel void quantize_fp8_per_token_kernel(
    device const uchar* X [[buffer(0)]],
    device uchar* OutFp8 [[buffer(1)]],
    device uchar* OutScales [[buffer(2)]],
    constant Fp8QuantParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    threadgroup float shared[32];
    uint base = tgid * p.cols;
    float amax = 0.0f;
    for (uint i = tid; i < p.cols; i += 256u) {
        amax = max(amax, abs(load_elem(X, base + i, p.x_dtype)));
    }
    amax = simd_max(amax);
    if ((tid & 31u) == 0u) shared[tid >> 5] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = simd_max((tid < 8u) ? shared[tid] : 0.0f);
        if (tid == 0u) {
            float sc = max(v / 448.0f, 1e-12f);
            shared[0] = sc;
            store_elem(OutScales, tgid, p.scale_dtype, sc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = 1.0f / shared[0];
    for (uint i = tid; i < p.cols; i += 256u) {
        OutFp8[base + i] = float_to_fp8_e4m3(load_elem(X, base + i, p.x_dtype) * inv);
    }
}

// W8A8 FP8 x FP8 M == 1 (4 output rows per simdgroup = 16 rows/TG)
kernel void matmul_fp8_w8a8_vec1(
    device const uchar* AFp8 [[buffer(0)]],
    device const uchar* AScales [[buffer(1)]],
    device const uchar* WFp8 [[buffer(2)]],
    device const uchar* WScaleInv [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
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
    float a_sc = load_elem(AScales, m, p.a_dtype);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    device const uchar4* a4 = reinterpret_cast<device const uchar4*>(AFp8 + m * p.K);
    device const uchar4* w0 = reinterpret_cast<device const uchar4*>(WFp8 + n0 * p.K);
    device const uchar4* w1 = reinterpret_cast<device const uchar4*>(WFp8 + (has1 ? n1 : n0) * p.K);
    device const uchar4* w2 = reinterpret_cast<device const uchar4*>(WFp8 + (has2 ? n2 : n0) * p.K);
    device const uchar4* w3 = reinterpret_cast<device const uchar4*>(WFp8 + (has3 ? n3 : n0) * p.K);
    uint k4 = p.K >> 2;

    if (p.block_rows == 0u || p.block_cols == 0u) {
        if ((p.K & 3u) == 0u) {
            for (uint i = lane; i < k4; i += 32u) {
                float4 va = fp8_e4m3_to_float4_lut(a4[i]);
                sum0 += dot(va, fp8_e4m3_to_float4_lut(w0[i]));
                if (has1) sum1 += dot(va, fp8_e4m3_to_float4_lut(w1[i]));
                if (has2) sum2 += dot(va, fp8_e4m3_to_float4_lut(w2[i]));
                if (has3) sum3 += dot(va, fp8_e4m3_to_float4_lut(w3[i]));
            }
        } else {
            for (uint k = lane; k < p.K; k += 32u) {
                float va = fp8_e4m3_to_float_lut(AFp8[m * p.K + k]);
                sum0 += va * fp8_e4m3_to_float_lut(WFp8[n0 * p.K + k]);
                if (has1) sum1 += va * fp8_e4m3_to_float_lut(WFp8[n1 * p.K + k]);
                if (has2) sum2 += va * fp8_e4m3_to_float_lut(WFp8[n2 * p.K + k]);
                if (has3) sum3 += va * fp8_e4m3_to_float_lut(WFp8[n3 * p.K + k]);
            }
        }
        float w_sc0 = (p.scale_elems == 1u) ? load_elem(WScaleInv, 0u, p.scale_dtype) : load_elem(WScaleInv, n0, p.scale_dtype);
        float w_sc1 = (p.scale_elems == 1u) ? w_sc0 : (has1 ? load_elem(WScaleInv, n1, p.scale_dtype) : w_sc0);
        float w_sc2 = (p.scale_elems == 1u) ? w_sc0 : (has2 ? load_elem(WScaleInv, n2, p.scale_dtype) : w_sc0);
        float w_sc3 = (p.scale_elems == 1u) ? w_sc0 : (has3 ? load_elem(WScaleInv, n3, p.scale_dtype) : w_sc0);
        sum0 = simd_sum(sum0) * a_sc * w_sc0;
        sum1 = simd_sum(sum1) * a_sc * w_sc1;
        sum2 = simd_sum(sum2) * a_sc * w_sc2;
        sum3 = simd_sum(sum3) * a_sc * w_sc3;
    } else {
        uint sc_cols = (p.K + p.block_cols - 1u) / p.block_cols;
        uint rb0 = n0 / p.block_rows;
        uint rb1 = (has1 ? n1 : n0) / p.block_rows;
        uint rb2 = (has2 ? n2 : n0) / p.block_rows;
        uint rb3 = (has3 ? n3 : n0) / p.block_rows;
        if ((p.K & 3u) == 0u && (p.block_cols & 3u) == 0u) {
            for (uint i = lane; i < k4; i += 32u) {
                uint cb = (i * 4u) / p.block_cols;
                float4 va = fp8_e4m3_to_float4_lut(a4[i]);
                sum0 += dot(va, fp8_e4m3_to_float4_lut(w0[i])) * load_elem(WScaleInv, rb0 * sc_cols + cb, p.scale_dtype);
                if (has1) sum1 += dot(va, fp8_e4m3_to_float4_lut(w1[i])) * load_elem(WScaleInv, rb1 * sc_cols + cb, p.scale_dtype);
                if (has2) sum2 += dot(va, fp8_e4m3_to_float4_lut(w2[i])) * load_elem(WScaleInv, rb2 * sc_cols + cb, p.scale_dtype);
                if (has3) sum3 += dot(va, fp8_e4m3_to_float4_lut(w3[i])) * load_elem(WScaleInv, rb3 * sc_cols + cb, p.scale_dtype);
            }
        } else {
            for (uint k = lane; k < p.K; k += 32u) {
                uint cb = k / p.block_cols;
                float va = fp8_e4m3_to_float_lut(AFp8[m * p.K + k]);
                sum0 += va * fp8_e4m3_to_float_lut(WFp8[n0 * p.K + k]) * load_elem(WScaleInv, rb0 * sc_cols + cb, p.scale_dtype);
                if (has1) sum1 += va * fp8_e4m3_to_float_lut(WFp8[n1 * p.K + k]) * load_elem(WScaleInv, rb1 * sc_cols + cb, p.scale_dtype);
                if (has2) sum2 += va * fp8_e4m3_to_float_lut(WFp8[n2 * p.K + k]) * load_elem(WScaleInv, rb2 * sc_cols + cb, p.scale_dtype);
                if (has3) sum3 += va * fp8_e4m3_to_float_lut(WFp8[n3 * p.K + k]) * load_elem(WScaleInv, rb3 * sc_cols + cb, p.scale_dtype);
            }
        }
        sum0 = simd_sum(sum0) * a_sc;
        sum1 = simd_sum(sum1) * a_sc;
        sum2 = simd_sum(sum2) * a_sc;
        sum3 = simd_sum(sum3) * a_sc;
    }

    if (lane == 0u) {
        store_elem(C, m * p.N + n0, p.out_dtype, sum0);
        if (has1) store_elem(C, m * p.N + n1, p.out_dtype, sum1);
        if (has2) store_elem(C, m * p.N + n2, p.out_dtype, sum2);
        if (has3) store_elem(C, m * p.N + n3, p.out_dtype, sum3);
    }
}

template<uint MAX_M>
inline void matmul_fp8_w8a8_batched_impl(
    device const uchar* AFp8,
    device const uchar* AScales,
    device const uchar* WFp8,
    device const uchar* WScaleInv,
    device uchar* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;
    uint lane = tid.x;
    uint M = min(p.M, MAX_M);
    float acc[MAX_M];
    for (uint m = 0u; m < MAX_M; m++) acc[m] = 0.0f;

    device const uchar4* a4 = reinterpret_cast<device const uchar4*>(AFp8);
    device const uchar4* w4 = reinterpret_cast<device const uchar4*>(WFp8 + n * p.K);
    uint k4 = p.K >> 2;
    bool block_sc = (p.block_rows != 0u && p.block_cols != 0u);
    uint sc_cols = block_sc ? ((p.K + p.block_cols - 1u) / p.block_cols) : 1u;
    uint rb = block_sc ? (n / p.block_rows) : 0u;

    if ((p.K & 3u) == 0u && (!block_sc || (p.block_cols & 3u) == 0u)) {
        for (uint i = lane; i < k4; i += 32u) {
            float4 vw = fp8_e4m3_to_float4_lut(w4[i]);
            if (block_sc) vw *= load_elem(WScaleInv, rb * sc_cols + ((i * 4u) / p.block_cols), p.scale_dtype);
            for (uint m = 0u; m < M; m++) {
                acc[m] += dot(fp8_e4m3_to_float4_lut(a4[m * k4 + i]), vw);
            }
        }
    } else {
        uint w_base = n * p.K;
        for (uint k = lane; k < p.K; k += 32u) {
            float vw = fp8_e4m3_to_float_lut(WFp8[w_base + k]);
            if (block_sc) vw *= load_elem(WScaleInv, rb * sc_cols + (k / p.block_cols), p.scale_dtype);
            for (uint m = 0u; m < M; m++) {
                acc[m] += fp8_e4m3_to_float_lut(AFp8[m * p.K + k]) * vw;
            }
        }
    }

    float w_sc = block_sc ? 1.0f : ((p.scale_elems == 1u) ? load_elem(WScaleInv, 0u, p.scale_dtype) : load_elem(WScaleInv, n, p.scale_dtype));
    for (uint m = 0u; m < M; m++) {
        float a_sc = load_elem(AScales, m, p.a_dtype);
        float s = simd_sum(acc[m]) * a_sc * w_sc;
        if (lane == 0u) store_elem(C, m * p.N + n, p.out_dtype, s);
    }
}

kernel void matmul_fp8_w8a8_batched_4(
    device const uchar* AFp8 [[buffer(0)]],
    device const uchar* AScales [[buffer(1)]],
    device const uchar* WFp8 [[buffer(2)]],
    device const uchar* WScaleInv [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    matmul_fp8_w8a8_batched_impl<4>(AFp8, AScales, WFp8, WScaleInv, C, p, tgid, tid);
}

kernel void matmul_fp8_w8a8_batched_8(
    device const uchar* AFp8 [[buffer(0)]],
    device const uchar* AScales [[buffer(1)]],
    device const uchar* WFp8 [[buffer(2)]],
    device const uchar* WScaleInv [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    matmul_fp8_w8a8_batched_impl<8>(AFp8, AScales, WFp8, WScaleInv, C, p, tgid, tid);
}

// W8A8 FP8 x FP8 matmul fallback: Grid (ceil(N/4), M, 1), TG (32, 4, 1)
kernel void matmul_fp8_w8a8_kernel(
    device const uchar* AFp8 [[buffer(0)]],
    device const uchar* AScales [[buffer(1)]],
    device const uchar* WFp8 [[buffer(2)]],
    device const uchar* WScaleInv [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n = tgid.x * 4u + tid.y;
    if (m >= p.M || n >= p.N) return;
    uint lane = tid.x;
    float a_sc = load_elem(AScales, m, p.a_dtype);
    float sum = 0.0f;
    if (p.block_rows == 0u || p.block_cols == 0u) {
        if ((p.K & 3u) == 0u) {
            device const uchar4* a4 = reinterpret_cast<device const uchar4*>(AFp8 + m * p.K);
            device const uchar4* w4 = reinterpret_cast<device const uchar4*>(WFp8 + n * p.K);
            uint k4 = p.K >> 2;
            for (uint i = lane; i < k4; i += 32u) {
                sum += dot(fp8_e4m3_to_float4_lut(a4[i]), fp8_e4m3_to_float4_lut(w4[i]));
            }
        } else {
            for (uint k = lane; k < p.K; k += 32u) {
                sum += fp8_e4m3_to_float_lut(AFp8[m * p.K + k]) * fp8_e4m3_to_float_lut(WFp8[n * p.K + k]);
            }
        }
        float w_sc = (p.scale_elems == 1u)
            ? load_elem(WScaleInv, 0u, p.scale_dtype)
            : load_elem(WScaleInv, n, p.scale_dtype);
        sum = simd_sum(sum) * a_sc * w_sc;
    } else {
        uint sc_cols = (p.K + p.block_cols - 1u) / p.block_cols;
        uint rb = n / p.block_rows;
        for (uint k = lane; k < p.K; k += 32u) {
            float w_sc = load_elem(WScaleInv, rb * sc_cols + (k / p.block_cols), p.scale_dtype);
            sum += fp8_e4m3_to_float_lut(AFp8[m * p.K + k]) * fp8_e4m3_to_float_lut(WFp8[n * p.K + k]) * w_sc;
        }
        sum = simd_sum(sum) * a_sc;
    }
    if (lane == 0u) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

kernel void quant_matmul_fp8(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const uchar* scale_inv [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n = tgid.x * 4u + tid.y;
    if (m >= p.M || n >= p.N) return;
    uint lane = tid.x;
    uint a_base = m * p.K;
    uint w_base = n * p.K;

    float sum = 0.0f;
    if (p.block_rows == 0u || p.block_cols == 0u) {
        float sc = (p.scale_elems == 1u)
            ? load_elem(scale_inv, 0u, p.scale_dtype)
            : load_elem(scale_inv, n, p.scale_dtype);
        for (uint k = lane; k < p.K; k += 32u) {
            sum += load_elem(A, a_base + k, p.a_dtype) * fp8_e4m3_to_float_lut(W[w_base + k]);
        }
        sum = simd_sum(sum) * sc;
    } else {
        uint sc_cols = (p.K + p.block_cols - 1u) / p.block_cols;
        uint rb = n / p.block_rows;
        for (uint k = lane; k < p.K; k += 32u) {
            uint cb = k / p.block_cols;
            float sc = load_elem(scale_inv, rb * sc_cols + cb, p.scale_dtype);
            sum += load_elem(A, a_base + k, p.a_dtype) * fp8_e4m3_to_float_lut(W[w_base + k]) * sc;
        }
        sum = simd_sum(sum);
    }
    if (lane == 0u) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

// ============================================================================
// OCP MXFP4: blocks [N, K/2] U8 (2 nibbles/byte), scales [N, K/32] U8 (E8M0)
// 4 lanes per 32-weight block -> 1 uint32 (8 contiguous weights) per lane
// ============================================================================
constant float FP4_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float e8m0_to_float(uchar e) {
    if (e == 0u) return as_type<float>(0x00400000u);
    if (e == 255u) return 0.0f;
    return as_type<float>(uint(e) << 23);
}

template<typename ElemT, typename Vec4T, uint NR>
inline void quant_matmul_mxfp4_m1_impl(
    device const ElemT* A,
    device const uchar* Blocks,
    device const uchar* Scales,
    device ElemT* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n0 = (tgid.x * 2u + tid.y) * NR;
    if (n0 >= p.N) return;

    uint lane = tid.x;
    uint nb = p.K >> 5;
    uint k2 = p.K >> 1;
    uint total_units = nb * 4u;

    device const uint* rows_b[NR];
    device const uchar* rows_s[NR];
    float sum[NR];
    bool valid[NR];
    for (uint r = 0u; r < NR; r++) {
        valid[r] = (n0 + r) < p.N;
        uint rn = valid[r] ? (n0 + r) : n0;
        rows_b[r] = reinterpret_cast<device const uint*>(Blocks + rn * k2);
        rows_s[r] = Scales + rn * nb;
        sum[r] = 0.0f;
    }

    for (uint u = lane; u < total_units; u += 32u) {
        uint b = u >> 2;
        uint s4 = u & 3u;
        uint v4_idx = (b * 32u + s4 * 8u) >> 2;
        float4 va0 = load_a4<ElemT, Vec4T>(A, v4_idx);
        float4 va1 = load_a4<ElemT, Vec4T>(A, v4_idx + 1u);

        for (uint r = 0u; r < NR; r++) {
            float sc = e8m0_to_float(rows_s[r][b]);
            uint packed = rows_b[r][b * 4u + s4];
            float4 w0 = float4(
                FP4_E2M1_LUT[packed & 0xFu],
                FP4_E2M1_LUT[(packed >> 4) & 0xFu],
                FP4_E2M1_LUT[(packed >> 8) & 0xFu],
                FP4_E2M1_LUT[(packed >> 12) & 0xFu]
            );
            float4 w1 = float4(
                FP4_E2M1_LUT[(packed >> 16) & 0xFu],
                FP4_E2M1_LUT[(packed >> 20) & 0xFu],
                FP4_E2M1_LUT[(packed >> 24) & 0xFu],
                FP4_E2M1_LUT[(packed >> 28) & 0xFu]
            );
            sum[r] += sc * (dot(va0, w0) + dot(va1, w1));
        }
    }

    for (uint r = 0u; r < NR; r++) {
        float tot = simd_sum(sum[r]);
        if (lane == 0u && valid[r]) {
            C[n0 + r] = ElemT(tot);
        }
    }
}

kernel void quant_matmul_mxfp4_m1_f16_r2(
    device const half* A [[buffer(0)]],
    device const uchar* Blocks [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device half* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_mxfp4_m1_impl<half, half4, 2>(A, Blocks, Scales, C, p, tgid, tid);
}

kernel void quant_matmul_mxfp4_m1_f16_r4(
    device const half* A [[buffer(0)]],
    device const uchar* Blocks [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device half* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_mxfp4_m1_impl<half, half4, 4>(A, Blocks, Scales, C, p, tgid, tid);
}

kernel void quant_matmul_mxfp4_m1_bf16_r2(
    device const bfloat* A [[buffer(0)]],
    device const uchar* Blocks [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_mxfp4_m1_impl<bfloat, bfloat4, 2>(A, Blocks, Scales, C, p, tgid, tid);
}

kernel void quant_matmul_mxfp4_m1_bf16_r4(
    device const bfloat* A [[buffer(0)]],
    device const uchar* Blocks [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_mxfp4_m1_impl<bfloat, bfloat4, 4>(A, Blocks, Scales, C, p, tgid, tid);
}

kernel void quant_matmul_mxfp4_m1_f32_r2(
    device const float* A [[buffer(0)]],
    device const uchar* Blocks [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_mxfp4_m1_impl<float, float4, 2>(A, Blocks, Scales, C, p, tgid, tid);
}

kernel void quant_matmul_mxfp4_m1_f32_r4(
    device const float* A [[buffer(0)]],
    device const uchar* Blocks [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_mxfp4_m1_impl<float, float4, 4>(A, Blocks, Scales, C, p, tgid, tid);
}

template<uint MAX_M>
inline void quant_matmul_mxfp4_batched_impl(
    device const uchar* A,
    device const uchar* Blocks,
    device const uchar* Scales,
    device uchar* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K >> 5;
    uint k2 = p.K >> 1;
    device const uint* row_b = reinterpret_cast<device const uint*>(Blocks + n * k2);
    device const uchar* row_s = Scales + n * nb;
    uint M = min(p.M, MAX_M);
    float acc[MAX_M];
    for (uint m = 0u; m < MAX_M; m++) acc[m] = 0.0f;

    uint total_units = nb * 4u;
    uint k4 = p.K >> 2;
    for (uint u = lane; u < total_units; u += 32u) {
        uint b = u >> 2;
        uint s4 = u & 3u;
        float sc = e8m0_to_float(row_s[b]);
        uint packed = row_b[b * 4u + s4];
        float4 w0 = sc * float4(
            FP4_E2M1_LUT[packed & 0xFu],
            FP4_E2M1_LUT[(packed >> 4) & 0xFu],
            FP4_E2M1_LUT[(packed >> 8) & 0xFu],
            FP4_E2M1_LUT[(packed >> 12) & 0xFu]
        );
        float4 w1 = sc * float4(
            FP4_E2M1_LUT[(packed >> 16) & 0xFu],
            FP4_E2M1_LUT[(packed >> 20) & 0xFu],
            FP4_E2M1_LUT[(packed >> 24) & 0xFu],
            FP4_E2M1_LUT[(packed >> 28) & 0xFu]
        );
        uint v4_off = (b * 32u + s4 * 8u) >> 2;

        if (p.a_dtype == DTYPE_F16) {
            device const half4* a4 = reinterpret_cast<device const half4*>(A);
            for (uint m = 0u; m < M; m++) {
                acc[m] += dot(float4(a4[m * k4 + v4_off]), w0) + dot(float4(a4[m * k4 + v4_off + 1u]), w1);
            }
        } else if (p.a_dtype == DTYPE_BF16) {
            device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A);
            for (uint m = 0u; m < M; m++) {
                acc[m] += dot(float4(a4[m * k4 + v4_off]), w0) + dot(float4(a4[m * k4 + v4_off + 1u]), w1);
            }
        } else {
            uint k_off = v4_off * 4u;
            for (uint m = 0u; m < M; m++) {
                uint ab = m * p.K + k_off;
                float4 va0 = float4(load_elem(A, ab, p.a_dtype), load_elem(A, ab + 1u, p.a_dtype), load_elem(A, ab + 2u, p.a_dtype), load_elem(A, ab + 3u, p.a_dtype));
                float4 va1 = float4(load_elem(A, ab + 4u, p.a_dtype), load_elem(A, ab + 5u, p.a_dtype), load_elem(A, ab + 6u, p.a_dtype), load_elem(A, ab + 7u, p.a_dtype));
                acc[m] += dot(va0, w0) + dot(va1, w1);
            }
        }
    }
    for (uint m = 0u; m < M; m++) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) store_elem(C, m * p.N + n, p.out_dtype, s);
    }
}

kernel void quant_matmul_mxfp4_batched_4(
    device const uchar* A [[buffer(0)]],
    device const uchar* Blocks [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_mxfp4_batched_impl<4>(A, Blocks, Scales, C, p, tgid, tid);
}

kernel void quant_matmul_mxfp4_batched_8(
    device const uchar* A [[buffer(0)]],
    device const uchar* Blocks [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_mxfp4_batched_impl<8>(A, Blocks, Scales, C, p, tgid, tid);
}

kernel void quant_matmul_mxfp4_b4_f16(
    device const half* A [[buffer(0)]],
    device const uchar* Blocks [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device half* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K >> 5;
    uint k2 = p.K >> 1;
    uint k4 = p.K >> 2;
    device const uint* row_b = reinterpret_cast<device const uint*>(Blocks + n * k2);
    device const uchar* row_s = Scales + n * nb;

    uint r1 = min(1u, p.M - 1u);
    uint r2 = min(2u, p.M - 1u);
    uint r3 = min(3u, p.M - 1u);
    device const half4* a0 = reinterpret_cast<device const half4*>(A);
    device const half4* a1 = a0 + r1 * k4;
    device const half4* a2 = a0 + r2 * k4;
    device const half4* a3 = a0 + r3 * k4;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    uint total_units = nb * 4u;
    for (uint u = lane; u < total_units; u += 32u) {
        uint b = u >> 2;
        uint s4 = u & 3u;
        float sc = e8m0_to_float(row_s[b]);
        uint packed = row_b[b * 4u + s4];
        float4 w0 = sc * float4(
            FP4_E2M1_LUT[packed & 0xFu],
            FP4_E2M1_LUT[(packed >> 4) & 0xFu],
            FP4_E2M1_LUT[(packed >> 8) & 0xFu],
            FP4_E2M1_LUT[(packed >> 12) & 0xFu]
        );
        float4 w1 = sc * float4(
            FP4_E2M1_LUT[(packed >> 16) & 0xFu],
            FP4_E2M1_LUT[(packed >> 20) & 0xFu],
            FP4_E2M1_LUT[(packed >> 24) & 0xFu],
            FP4_E2M1_LUT[(packed >> 28) & 0xFu]
        );
        uint v4_off = (b * 32u + s4 * 8u) >> 2;
        acc0 += dot(float4(a0[v4_off]), w0) + dot(float4(a0[v4_off + 1u]), w1);
        acc1 += dot(float4(a1[v4_off]), w0) + dot(float4(a1[v4_off + 1u]), w1);
        acc2 += dot(float4(a2[v4_off]), w0) + dot(float4(a2[v4_off + 1u]), w1);
        acc3 += dot(float4(a3[v4_off]), w0) + dot(float4(a3[v4_off + 1u]), w1);
    }

    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    float s2 = simd_sum(acc2);
    float s3 = simd_sum(acc3);
    if (lane == 0u) {
        C[n] = half(s0);
        if (p.M > 1u) C[p.N + n] = half(s1);
        if (p.M > 2u) C[2u * p.N + n] = half(s2);
        if (p.M > 3u) C[3u * p.N + n] = half(s3);
    }
}

kernel void quant_matmul_mxfp4(
    device const uchar* A [[buffer(0)]],
    device const uchar* Blocks [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n = tgid.x * 4u + tid.y;
    if (m >= p.M || n >= p.N) return;

    uint lane = tid.x;
    uint nb = p.K / 32u;
    device const uchar* row_blk = Blocks + (n * (p.K / 2u));
    device const uchar* row_sc = Scales + (n * nb);
    uint a_base = m * p.K;

    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        float sc = e8m0_to_float(row_sc[b]);
        uint base_b = b * 16u;
        uint base_k = a_base + b * 32u;
        float bsum = 0.0f;
        for (uint l = 0u; l < 16u; l++) {
            uchar byte_v = row_blk[base_b + l];
            float w0 = FP4_E2M1_LUT[byte_v & 0x0Fu];
            float w1 = FP4_E2M1_LUT[(byte_v >> 4) & 0x0Fu];
            bsum += load_elem(A, base_k + l * 2u, p.a_dtype) * w0
                  + load_elem(A, base_k + l * 2u + 1u, p.a_dtype) * w1;
        }
        sum += bsum * sc;
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

// ============================================================================
// Quantized Embedding Gather Kernels: Grid (nb, num_tokens, 1), TG (32, 1, 1)
// ============================================================================
inline uint load_tok_id(device const uchar* ids, uint ti, int ids_dtype) {
    if (ids_dtype == DTYPE_U32) return reinterpret_cast<device const uint*>(ids)[ti];
    if (ids_dtype == DTYPE_I32) return uint(reinterpret_cast<device const int*>(ids)[ti]);
    return uint(reinterpret_cast<device const long*>(ids)[ti]);
}

kernel void quant_embedding_gather_q4_0(
    device const uchar* Table [[buffer(0)]],
    device const uchar* TokenIds [[buffer(1)]],
    device uchar* Out [[buffer(2)]],
    constant QuantEmbedParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint ti = tgid.y;
    uint b = tgid.x;
    uint nb = p.hidden / 32u;
    if (ti >= p.num_tokens || b >= nb) return;
    uint tok = load_tok_id(TokenIds, ti, p.ids_dtype);
    device const uchar* blk = Table + (tok * nb + b) * 18u;
    float d = float(read_f16_unaligned(blk));
    device const uchar* qs = blk + 2u;
    uint dst_base = ti * p.hidden + b * 32u;
    if (tid < 16u) {
        uchar q = qs[tid];
        store_elem(Out, dst_base + tid, p.out_dtype, d * float(int(q & 0xFu) - 8));
        store_elem(Out, dst_base + 16u + tid, p.out_dtype, d * float(int((q >> 4) & 0xFu) - 8));
    }
}

kernel void quant_embedding_gather_q8_0(
    device const uchar* Table [[buffer(0)]],
    device const uchar* TokenIds [[buffer(1)]],
    device uchar* Out [[buffer(2)]],
    constant QuantEmbedParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint ti = tgid.y;
    uint b = tgid.x;
    uint nb = p.hidden / 32u;
    if (ti >= p.num_tokens || b >= nb) return;
    uint tok = load_tok_id(TokenIds, ti, p.ids_dtype);
    device const uchar* blk = Table + (tok * nb + b) * 34u;
    float d = float(read_f16_unaligned(blk));
    device const char* qs = reinterpret_cast<device const char*>(blk + 2u);
    uint dst_base = ti * p.hidden + b * 32u;
    store_elem(Out, dst_base + tid, p.out_dtype, d * float(qs[tid]));
}

kernel void quant_embedding_gather_q4_k(
    device const uchar* Table [[buffer(0)]],
    device const uchar* TokenIds [[buffer(1)]],
    device uchar* Out [[buffer(2)]],
    constant QuantEmbedParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint ti = tgid.y;
    uint b = tgid.x;
    uint nb = p.hidden / 256u;
    if (ti >= p.num_tokens || b >= nb) return;
    uint tok = load_tok_id(TokenIds, ti, p.ids_dtype);
    device const uchar* blk = Table + (tok * nb + b) * 144u;
    float d = float(reinterpret_cast<device const half*>(blk)[0]);
    float dmin = float(reinterpret_cast<device const half*>(blk)[1]);
    device const uchar* scales = blk + 4u;
    device const uchar* qs = blk + 16u;
    uint chunk = tid >> 3;
    uint il = (tid & 7u) << 2;
    uchar sc1, m1, sc2, m2;
    get_scale_min_k4(chunk * 2u, scales, sc1, m1);
    get_scale_min_k4(chunk * 2u + 1u, scales, sc2, m2);
    float d1 = d * float(sc1);
    float min1 = dmin * float(m1);
    float d2 = d * float(sc2);
    float min2 = dmin * float(m2);
    uint dst_base = ti * p.hidden + b * 256u + chunk * 64u + il;
    device const uchar* qp = qs + chunk * 32u + il;
    for (uint i = 0u; i < 4u; i++) {
        uchar q = qp[i];
        store_elem(Out, dst_base + i, p.out_dtype, d1 * float(q & 0xFu) - min1);
        store_elem(Out, dst_base + 32u + i, p.out_dtype, d2 * float(q >> 4) - min2);
    }
}

kernel void quant_embedding_gather_q6_k(
    device const uchar* Table [[buffer(0)]],
    device const uchar* TokenIds [[buffer(1)]],
    device uchar* Out [[buffer(2)]],
    constant QuantEmbedParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint ti = tgid.y;
    uint b = tgid.x;
    uint nb = p.hidden / 256u;
    if (ti >= p.num_tokens || b >= nb) return;
    uint tok = load_tok_id(TokenIds, ti, p.ids_dtype);
    device const uchar* blk = Table + (tok * nb + b) * 210u;
    float d = float(read_f16_unaligned(blk + 208u));
    uint half_i = tid >> 4;
    uint l0 = (tid & 15u) << 1;
    uint is = l0 >> 4;
    device const uchar* ql_h = blk + half_i * 64u;
    device const uchar* qh_h = blk + 128u + half_i * 32u;
    device const char* sc_h = reinterpret_cast<device const char*>(blk + 192u + half_i * 8u);
    uint dst_base = ti * p.hidden + b * 256u + half_i * 128u + l0;
    for (uint i = 0u; i < 2u; i++) {
        uint l = l0 + i;
        uchar q_lo0 = ql_h[l];
        uchar q_lo1 = ql_h[l + 32u];
        uchar q_hi = qh_h[l];
        int q1 = int((q_lo0 & 0xFu) | ((q_hi & 3u) << 4)) - 32;
        int q2 = int((q_lo1 & 0xFu) | (((q_hi >> 2) & 3u) << 4)) - 32;
        int q3 = int((q_lo0 >> 4) | (((q_hi >> 4) & 3u) << 4)) - 32;
        int q4 = int((q_lo1 >> 4) | (((q_hi >> 6) & 3u) << 4)) - 32;
        store_elem(Out, dst_base + i, p.out_dtype, d * float(sc_h[is]) * float(q1));
        store_elem(Out, dst_base + 32u + i, p.out_dtype, d * float(sc_h[is + 2u]) * float(q2));
        store_elem(Out, dst_base + 64u + i, p.out_dtype, d * float(sc_h[is + 4u]) * float(q3));
        store_elem(Out, dst_base + 96u + i, p.out_dtype, d * float(sc_h[is + 6u]) * float(q4));
    }
}

// ============================================================================
// MLX Affine INT4: qweight [N, K/8] U32 + scales/biases [N, K/gs]
// ============================================================================
struct AffineScaleBF16 {
    static inline float load(device const uchar* base, uint idx, int) {
        return float(reinterpret_cast<device const bfloat*>(base)[idx]);
    }
};
struct AffineScaleF16 {
    static inline float load(device const uchar* base, uint idx, int) {
        return float(reinterpret_cast<device const half*>(base)[idx]);
    }
};
struct AffineScaleF32 {
    static inline float load(device const uchar* base, uint idx, int) {
        return reinterpret_cast<device const float*>(base)[idx];
    }
};
struct AffineScaleDyn {
    static inline float load(device const uchar* base, uint idx, int dtype) {
        return load_elem(base, idx, dtype);
    }
};

template<typename ElemT, typename Vec4T, uint NR, typename ScaleL, typename BiasL>
inline void quant_matmul_affine4_m1_loop(
    device const ElemT* A,
    device const uint* QWeight,
    device const uchar* Scales,
    device const uchar* Biases,
    device ElemT* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n0 = (tgid.x * 2u + tid.y) * NR;
    if (n0 >= p.N) return;

    uint lane = tid.x;
    uint k8 = p.K >> 3;
    uint ng = p.K / p.group_size;
    uint wpg = p.group_size >> 3;
    bool wpg_pow2 = (wpg & (wpg - 1u)) == 0u;
    uint wpg_shift = wpg_pow2 ? ctz(wpg) : 0u;

    device const uint* qw_rows[NR];
    uint g_base[NR];
    float sum[NR];
    bool valid[NR];
    for (uint r = 0u; r < NR; r++) {
        valid[r] = (n0 + r) < p.N;
        uint rn = valid[r] ? (n0 + r) : n0;
        qw_rows[r] = QWeight + rn * k8;
        g_base[r] = rn * ng;
        sum[r] = 0.0f;
    }

    for (uint w_idx = lane; w_idx < k8; w_idx += 32u) {
        uint v4 = w_idx << 1;
        float4 va0 = load_a4<ElemT, Vec4T>(A, v4);
        float4 va1 = load_a4<ElemT, Vec4T>(A, v4 + 1u);
        float sa = (va0.x + va0.y + va0.z + va0.w) + (va1.x + va1.y + va1.z + va1.w);
        uint g = wpg_pow2 ? (w_idx >> wpg_shift) : (w_idx / wpg);

        for (uint r = 0u; r < NR; r++) {
            uint qw = qw_rows[r][w_idx];
            uint g_idx = g_base[r] + g;
            float sc = ScaleL::load(Scales, g_idx, p.scale_dtype);
            float bi = BiasL::load(Biases, g_idx, int(p.block_cols));
            float4 q0 = float4(
                float(qw & 0xFu),
                float((qw >> 4) & 0xFu),
                float((qw >> 8) & 0xFu),
                float((qw >> 12) & 0xFu)
            );
            float4 q1 = float4(
                float((qw >> 16) & 0xFu),
                float((qw >> 20) & 0xFu),
                float((qw >> 24) & 0xFu),
                float((qw >> 28) & 0xFu)
            );
            sum[r] += sc * (dot(va0, q0) + dot(va1, q1)) + bi * sa;
        }
    }

    for (uint r = 0u; r < NR; r++) {
        float tot = simd_sum(sum[r]);
        if (lane == 0u && valid[r]) {
            C[n0 + r] = ElemT(tot);
        }
    }
}

template<typename ElemT, typename Vec4T, uint NR>
inline void quant_matmul_affine4_m1_impl(
    device const ElemT* A,
    device const uint* QWeight,
    device const uchar* Scales,
    device const uchar* Biases,
    device ElemT* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    if (p.scale_dtype == DTYPE_BF16 && int(p.block_cols) == DTYPE_BF16) {
        quant_matmul_affine4_m1_loop<ElemT, Vec4T, NR, AffineScaleBF16, AffineScaleBF16>(
            A, QWeight, Scales, Biases, C, p, tgid, tid);
    } else if (p.scale_dtype == DTYPE_F16 && int(p.block_cols) == DTYPE_F16) {
        quant_matmul_affine4_m1_loop<ElemT, Vec4T, NR, AffineScaleF16, AffineScaleF16>(
            A, QWeight, Scales, Biases, C, p, tgid, tid);
    } else if (p.scale_dtype == DTYPE_F32 && int(p.block_cols) == DTYPE_F32) {
        quant_matmul_affine4_m1_loop<ElemT, Vec4T, NR, AffineScaleF32, AffineScaleF32>(
            A, QWeight, Scales, Biases, C, p, tgid, tid);
    } else {
        quant_matmul_affine4_m1_loop<ElemT, Vec4T, NR, AffineScaleDyn, AffineScaleDyn>(
            A, QWeight, Scales, Biases, C, p, tgid, tid);
    }
}

kernel void quant_matmul_affine4_m1_bf16_r2(
    device const bfloat* A [[buffer(0)]],
    device const uint* QWeight [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device const uchar* Biases [[buffer(3)]],
    device bfloat* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_affine4_m1_impl<bfloat, bfloat4, 2>(A, QWeight, Scales, Biases, C, p, tgid, tid);
}

kernel void quant_matmul_affine4_m1_bf16_r4(
    device const bfloat* A [[buffer(0)]],
    device const uint* QWeight [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device const uchar* Biases [[buffer(3)]],
    device bfloat* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_affine4_m1_impl<bfloat, bfloat4, 4>(A, QWeight, Scales, Biases, C, p, tgid, tid);
}

kernel void quant_matmul_affine4_m1_f16_r2(
    device const half* A [[buffer(0)]],
    device const uint* QWeight [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device const uchar* Biases [[buffer(3)]],
    device half* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_affine4_m1_impl<half, half4, 2>(A, QWeight, Scales, Biases, C, p, tgid, tid);
}

kernel void quant_matmul_affine4_m1_f16_r4(
    device const half* A [[buffer(0)]],
    device const uint* QWeight [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device const uchar* Biases [[buffer(3)]],
    device half* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_affine4_m1_impl<half, half4, 4>(A, QWeight, Scales, Biases, C, p, tgid, tid);
}

kernel void quant_matmul_affine4_m1_f32_r2(
    device const float* A [[buffer(0)]],
    device const uint* QWeight [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device const uchar* Biases [[buffer(3)]],
    device float* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_affine4_m1_impl<float, float4, 2>(A, QWeight, Scales, Biases, C, p, tgid, tid);
}

kernel void quant_matmul_affine4_m1_f32_r4(
    device const float* A [[buffer(0)]],
    device const uint* QWeight [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device const uchar* Biases [[buffer(3)]],
    device float* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_affine4_m1_impl<float, float4, 4>(A, QWeight, Scales, Biases, C, p, tgid, tid);
}

template<typename ElemT, typename Vec4T, typename ScaleL, typename BiasL>
inline void quant_matmul_affine4_b4_loop(
    device const ElemT* A,
    device const uint* QWeight,
    device const uchar* Scales,
    device const uchar* Biases,
    device ElemT* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;
    uint lane = tid.x;
    uint k8 = p.K >> 3;
    uint ng = p.K / p.group_size;
    uint wpg = p.group_size >> 3;
    bool wpg_pow2 = (wpg & (wpg - 1u)) == 0u;
    uint wpg_shift = wpg_pow2 ? ctz(wpg) : 0u;
    uint k4 = p.K >> 2;
    device const uint* row_w = QWeight + n * k8;
    uint g_base = n * ng;

    uint r1 = min(1u, p.M - 1u);
    uint r2 = min(2u, p.M - 1u);
    uint r3 = min(3u, p.M - 1u);
    device const Vec4T* a0 = reinterpret_cast<device const Vec4T*>(A);
    device const Vec4T* a1 = a0 + r1 * k4;
    device const Vec4T* a2 = a0 + r2 * k4;
    device const Vec4T* a3 = a0 + r3 * k4;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint w_idx = lane; w_idx < k8; w_idx += 32u) {
        uint qw = row_w[w_idx];
        uint g = wpg_pow2 ? (w_idx >> wpg_shift) : (w_idx / wpg);
        uint g_idx = g_base + g;
        float sc = ScaleL::load(Scales, g_idx, p.scale_dtype);
        float bi = BiasL::load(Biases, g_idx, int(p.block_cols));
        float4 w0 = sc * float4(
            float(qw & 0xFu),
            float((qw >> 4) & 0xFu),
            float((qw >> 8) & 0xFu),
            float((qw >> 12) & 0xFu)
        ) + bi;
        float4 w1 = sc * float4(
            float((qw >> 16) & 0xFu),
            float((qw >> 20) & 0xFu),
            float((qw >> 24) & 0xFu),
            float((qw >> 28) & 0xFu)
        ) + bi;

        uint v4 = w_idx << 1;
        acc0 += dot(float4(a0[v4]), w0) + dot(float4(a0[v4 + 1u]), w1);
        acc1 += dot(float4(a1[v4]), w0) + dot(float4(a1[v4 + 1u]), w1);
        acc2 += dot(float4(a2[v4]), w0) + dot(float4(a2[v4 + 1u]), w1);
        acc3 += dot(float4(a3[v4]), w0) + dot(float4(a3[v4 + 1u]), w1);
    }

    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    float s2 = simd_sum(acc2);
    float s3 = simd_sum(acc3);
    if (lane == 0u) {
        C[n] = ElemT(s0);
        if (p.M > 1u) C[p.N + n] = ElemT(s1);
        if (p.M > 2u) C[2u * p.N + n] = ElemT(s2);
        if (p.M > 3u) C[3u * p.N + n] = ElemT(s3);
    }
}

template<typename ElemT, typename Vec4T>
inline void quant_matmul_affine4_b4_impl(
    device const ElemT* A,
    device const uint* QWeight,
    device const uchar* Scales,
    device const uchar* Biases,
    device ElemT* C,
    constant QuantParams& p,
    uint2 tgid,
    uint2 tid
) {
    if (p.scale_dtype == DTYPE_BF16 && int(p.block_cols) == DTYPE_BF16) {
        quant_matmul_affine4_b4_loop<ElemT, Vec4T, AffineScaleBF16, AffineScaleBF16>(
            A, QWeight, Scales, Biases, C, p, tgid, tid);
    } else if (p.scale_dtype == DTYPE_F16 && int(p.block_cols) == DTYPE_F16) {
        quant_matmul_affine4_b4_loop<ElemT, Vec4T, AffineScaleF16, AffineScaleF16>(
            A, QWeight, Scales, Biases, C, p, tgid, tid);
    } else if (p.scale_dtype == DTYPE_F32 && int(p.block_cols) == DTYPE_F32) {
        quant_matmul_affine4_b4_loop<ElemT, Vec4T, AffineScaleF32, AffineScaleF32>(
            A, QWeight, Scales, Biases, C, p, tgid, tid);
    } else {
        quant_matmul_affine4_b4_loop<ElemT, Vec4T, AffineScaleDyn, AffineScaleDyn>(
            A, QWeight, Scales, Biases, C, p, tgid, tid);
    }
}

kernel void quant_matmul_affine4_b4_bf16(
    device const bfloat* A [[buffer(0)]],
    device const uint* QWeight [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device const uchar* Biases [[buffer(3)]],
    device bfloat* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_affine4_b4_impl<bfloat, bfloat4>(A, QWeight, Scales, Biases, C, p, tgid, tid);
}

kernel void quant_matmul_affine4_b4_f16(
    device const half* A [[buffer(0)]],
    device const uint* QWeight [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device const uchar* Biases [[buffer(3)]],
    device half* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_affine4_b4_impl<half, half4>(A, QWeight, Scales, Biases, C, p, tgid, tid);
}

kernel void quant_matmul_affine4_batched_8(
    device const uchar* A [[buffer(0)]],
    device const uint* QWeight [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device const uchar* Biases [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;
    uint lane = tid.x;
    uint k8 = p.K >> 3;
    uint ng = p.K / p.group_size;
    uint wpg = p.group_size >> 3;
    device const uint* row_w = QWeight + n * k8;
    uint g_base = n * ng;
    uint M = min(p.M, 8u);
    float acc[8];
    for (uint m = 0u; m < 8u; m++) acc[m] = 0.0f;

    uint k4 = p.K >> 2;
    for (uint w_idx = lane; w_idx < k8; w_idx += 32u) {
        uint qw = row_w[w_idx];
        uint g_idx = g_base + (w_idx / wpg);
        float sc = load_elem(Scales, g_idx, p.scale_dtype);
        float bi = load_elem(Biases, g_idx, p.block_cols);
        float4 w0 = sc * float4(
            float(qw & 0xFu),
            float((qw >> 4) & 0xFu),
            float((qw >> 8) & 0xFu),
            float((qw >> 12) & 0xFu)
        ) + bi;
        float4 w1 = sc * float4(
            float((qw >> 16) & 0xFu),
            float((qw >> 20) & 0xFu),
            float((qw >> 24) & 0xFu),
            float((qw >> 28) & 0xFu)
        ) + bi;

        uint v4 = w_idx << 1;
        if (p.a_dtype == DTYPE_BF16) {
            device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A);
            for (uint m = 0u; m < M; m++) {
                acc[m] += dot(float4(a4[m * k4 + v4]), w0) + dot(float4(a4[m * k4 + v4 + 1u]), w1);
            }
        } else if (p.a_dtype == DTYPE_F16) {
            device const half4* a4 = reinterpret_cast<device const half4*>(A);
            for (uint m = 0u; m < M; m++) {
                acc[m] += dot(float4(a4[m * k4 + v4]), w0) + dot(float4(a4[m * k4 + v4 + 1u]), w1);
            }
        } else {
            uint k_off = w_idx * 8u;
            for (uint m = 0u; m < M; m++) {
                uint ab = m * p.K + k_off;
                float4 va0 = float4(load_elem(A, ab, p.a_dtype), load_elem(A, ab + 1u, p.a_dtype), load_elem(A, ab + 2u, p.a_dtype), load_elem(A, ab + 3u, p.a_dtype));
                float4 va1 = float4(load_elem(A, ab + 4u, p.a_dtype), load_elem(A, ab + 5u, p.a_dtype), load_elem(A, ab + 6u, p.a_dtype), load_elem(A, ab + 7u, p.a_dtype));
                acc[m] += dot(va0, w0) + dot(va1, w1);
            }
        }
    }

    for (uint m = 0u; m < M; m++) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) store_elem(C, m * p.N + n, p.out_dtype, s);
    }
}

kernel void quant_matmul_affine4(
    device const uchar* A [[buffer(0)]],
    device const uint* QWeight [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device const uchar* Biases [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n = tgid.x * 4u + tid.y;
    if (m >= p.M || n >= p.N) return;
    uint lane = tid.x;
    uint k8 = p.K >> 3;
    uint ng = p.K / p.group_size;
    uint wpg = p.group_size >> 3;
    device const uint* row_w = QWeight + n * k8;
    uint g_base = n * ng;
    uint a_base = m * p.K;

    float sum = 0.0f;
    for (uint w_idx = lane; w_idx < k8; w_idx += 32u) {
        uint qw = row_w[w_idx];
        uint g_idx = g_base + (w_idx / wpg);
        float sc = load_elem(Scales, g_idx, p.scale_dtype);
        float bi = load_elem(Biases, g_idx, p.block_cols);
        uint k0 = w_idx * 8u;
        float dot_q = 0.0f;
        float sum_a = 0.0f;
        for (uint j = 0u; j < 8u; j++) {
            float av = load_elem(A, a_base + k0 + j, p.a_dtype);
            float q = float((qw >> (j * 4u)) & 0xFu);
            dot_q += av * q;
            sum_a += av;
        }
        sum += sc * dot_q + bi * sum_a;
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

kernel void quant_embedding_gather_affine4(
    device const uint* QWeight [[buffer(0)]],
    device const uchar* Scales [[buffer(1)]],
    device const uchar* Biases [[buffer(2)]],
    device const uchar* TokenIds [[buffer(3)]],
    device uchar* Out [[buffer(4)]],
    constant QuantEmbedParams& p [[buffer(5)]],
    constant QuantParams& qp [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint ti = tgid.y;
    uint g = tgid.x;
    uint gs = qp.group_size;
    uint ng = p.hidden / gs;
    if (ti >= p.num_tokens || g >= ng) return;
    uint tok = load_tok_id(TokenIds, ti, p.ids_dtype);
    uint k8 = p.hidden >> 3;
    uint wpg = gs >> 3;
    uint g_idx = tok * ng + g;
    float sc = load_elem(Scales, g_idx, qp.scale_dtype);
    float bi = load_elem(Biases, g_idx, qp.block_cols);
    device const uint* row_w = QWeight + tok * k8 + g * wpg;
    uint dst_base = ti * p.hidden + g * gs;
    for (uint wi = tid; wi < wpg; wi += 32u) {
        uint qw = row_w[wi];
        uint k0 = dst_base + wi * 8u;
        for (uint j = 0u; j < 8u; j++) {
            float q = float((qw >> (j * 4u)) & 0xFu);
            store_elem(Out, k0 + j, p.out_dtype, q * sc + bi);
        }
    }
}

// ============================================================================
// NVIDIA NVFP4: qdata [N, K/2] U8 (2 nibbles/byte),
//               block_scales [N, K/16] F8E4M3, scalar tensor_scale F32
// ============================================================================
struct NvFp4Params {
    uint M;
    uint N;
    uint K;
    float tensor_scale;
    int a_dtype;
    int out_dtype;
};

inline float fp4_dot_uint_vec4(uint packed, float4 a_lo, float4 a_hi) {
    float4 w_lo = float4(
        FP4_E2M1_LUT[packed & 0xFu],
        FP4_E2M1_LUT[(packed >> 4) & 0xFu],
        FP4_E2M1_LUT[(packed >> 8) & 0xFu],
        FP4_E2M1_LUT[(packed >> 12) & 0xFu]
    );
    float4 w_hi = float4(
        FP4_E2M1_LUT[(packed >> 16) & 0xFu],
        FP4_E2M1_LUT[(packed >> 20) & 0xFu],
        FP4_E2M1_LUT[(packed >> 24) & 0xFu],
        FP4_E2M1_LUT[(packed >> 28) & 0xFu]
    );
    return dot(a_lo, w_lo) + dot(a_hi, w_hi);
}

template<typename ElemT, typename Vec4T>
inline void quant_matmul_nvfp4_m1_r4_impl(
    device const ElemT* A,
    device const uchar* QData,
    device const uchar* BlockScales,
    device ElemT* C,
    constant NvFp4Params& p,
    uint2 tgid,
    uint2 tid
) {
    uint n0 = (tgid.x * 2u + tid.y) * 4u;
    if (n0 >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K >> 4;
    uint k2 = p.K >> 1;

    device const uint* qd0 = reinterpret_cast<device const uint*>(QData + min(n0 + 0u, p.N - 1u) * k2);
    device const uint* qd1 = reinterpret_cast<device const uint*>(QData + min(n0 + 1u, p.N - 1u) * k2);
    device const uint* qd2 = reinterpret_cast<device const uint*>(QData + min(n0 + 2u, p.N - 1u) * k2);
    device const uint* qd3 = reinterpret_cast<device const uint*>(QData + min(n0 + 3u, p.N - 1u) * k2);
    device const uchar* sc0 = BlockScales + min(n0 + 0u, p.N - 1u) * nb;
    device const uchar* sc1 = BlockScales + min(n0 + 1u, p.N - 1u) * nb;
    device const uchar* sc2 = BlockScales + min(n0 + 2u, p.N - 1u) * nb;
    device const uchar* sc3 = BlockScales + min(n0 + 3u, p.N - 1u) * nb;

    device const Vec4T* a4 = reinterpret_cast<device const Vec4T*>(A);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint b = lane; b < nb; b += 32u) {
        uint v_off = b * 4u;
        float4 av0 = float4(a4[v_off + 0u]);
        float4 av1 = float4(a4[v_off + 1u]);
        float4 av2 = float4(a4[v_off + 2u]);
        float4 av3 = float4(a4[v_off + 3u]);

        uint b2 = b * 2u;
        float s0 = fp8_e4m3_to_float(sc0[b]) * p.tensor_scale;
        acc0 += s0 * (fp4_dot_uint_vec4(qd0[b2], av0, av1) + fp4_dot_uint_vec4(qd0[b2 + 1u], av2, av3));
        float s1 = fp8_e4m3_to_float(sc1[b]) * p.tensor_scale;
        acc1 += s1 * (fp4_dot_uint_vec4(qd1[b2], av0, av1) + fp4_dot_uint_vec4(qd1[b2 + 1u], av2, av3));
        float s2 = fp8_e4m3_to_float(sc2[b]) * p.tensor_scale;
        acc2 += s2 * (fp4_dot_uint_vec4(qd2[b2], av0, av1) + fp4_dot_uint_vec4(qd2[b2 + 1u], av2, av3));
        float s3 = fp8_e4m3_to_float(sc3[b]) * p.tensor_scale;
        acc3 += s3 * (fp4_dot_uint_vec4(qd3[b2], av0, av1) + fp4_dot_uint_vec4(qd3[b2 + 1u], av2, av3));
    }

    float sum0 = simd_sum(acc0);
    float sum1 = simd_sum(acc1);
    float sum2 = simd_sum(acc2);
    float sum3 = simd_sum(acc3);
    if (lane == 0u) {
        C[n0] = ElemT(sum0);
        if (n0 + 1u < p.N) C[n0 + 1u] = ElemT(sum1);
        if (n0 + 2u < p.N) C[n0 + 2u] = ElemT(sum2);
        if (n0 + 3u < p.N) C[n0 + 3u] = ElemT(sum3);
    }
}

kernel void quant_matmul_nvfp4_m1_f16_r4(
    device const half* A [[buffer(0)]],
    device const uchar* QData [[buffer(1)]],
    device const uchar* BlockScales [[buffer(2)]],
    device half* C [[buffer(3)]],
    constant NvFp4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_nvfp4_m1_r4_impl<half, half4>(A, QData, BlockScales, C, p, tgid, tid);
}

kernel void quant_matmul_nvfp4_m1_bf16_r4(
    device const bfloat* A [[buffer(0)]],
    device const uchar* QData [[buffer(1)]],
    device const uchar* BlockScales [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant NvFp4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_nvfp4_m1_r4_impl<bfloat, bfloat4>(A, QData, BlockScales, C, p, tgid, tid);
}

kernel void quant_matmul_nvfp4_m1_f32_r4(
    device const float* A [[buffer(0)]],
    device const uchar* QData [[buffer(1)]],
    device const uchar* BlockScales [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant NvFp4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_nvfp4_m1_r4_impl<float, float4>(A, QData, BlockScales, C, p, tgid, tid);
}

kernel void quant_matmul_nvfp4_b4_f16(
    device const half* A [[buffer(0)]],
    device const uchar* QData [[buffer(1)]],
    device const uchar* BlockScales [[buffer(2)]],
    device half* C [[buffer(3)]],
    constant NvFp4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K >> 4;
    uint k2 = p.K >> 1;
    uint k4 = p.K >> 2;
    device const uint* row_qd = reinterpret_cast<device const uint*>(QData + n * k2);
    device const uchar* row_sc = BlockScales + n * nb;

    uint r1 = min(1u, p.M - 1u);
    uint r2 = min(2u, p.M - 1u);
    uint r3 = min(3u, p.M - 1u);
    device const half4* a0 = reinterpret_cast<device const half4*>(A);
    device const half4* a1 = a0 + r1 * k4;
    device const half4* a2 = a0 + r2 * k4;
    device const half4* a3 = a0 + r3 * k4;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint b = lane; b < nb; b += 32u) {
        float sc = fp8_e4m3_to_float(row_sc[b]) * p.tensor_scale;
        uint w0_p = row_qd[b * 2u];
        uint w1_p = row_qd[b * 2u + 1u];
        float4 d0 = sc * float4(
            FP4_E2M1_LUT[w0_p & 0xFu], FP4_E2M1_LUT[(w0_p >> 4) & 0xFu],
            FP4_E2M1_LUT[(w0_p >> 8) & 0xFu], FP4_E2M1_LUT[(w0_p >> 12) & 0xFu]
        );
        float4 d1 = sc * float4(
            FP4_E2M1_LUT[(w0_p >> 16) & 0xFu], FP4_E2M1_LUT[(w0_p >> 20) & 0xFu],
            FP4_E2M1_LUT[(w0_p >> 24) & 0xFu], FP4_E2M1_LUT[(w0_p >> 28) & 0xFu]
        );
        float4 d2 = sc * float4(
            FP4_E2M1_LUT[w1_p & 0xFu], FP4_E2M1_LUT[(w1_p >> 4) & 0xFu],
            FP4_E2M1_LUT[(w1_p >> 8) & 0xFu], FP4_E2M1_LUT[(w1_p >> 12) & 0xFu]
        );
        float4 d3 = sc * float4(
            FP4_E2M1_LUT[(w1_p >> 16) & 0xFu], FP4_E2M1_LUT[(w1_p >> 20) & 0xFu],
            FP4_E2M1_LUT[(w1_p >> 24) & 0xFu], FP4_E2M1_LUT[(w1_p >> 28) & 0xFu]
        );
        uint v_off = b * 4u;
        acc0 += dot(float4(a0[v_off]), d0) + dot(float4(a0[v_off + 1u]), d1)
              + dot(float4(a0[v_off + 2u]), d2) + dot(float4(a0[v_off + 3u]), d3);
        acc1 += dot(float4(a1[v_off]), d0) + dot(float4(a1[v_off + 1u]), d1)
              + dot(float4(a1[v_off + 2u]), d2) + dot(float4(a1[v_off + 3u]), d3);
        acc2 += dot(float4(a2[v_off]), d0) + dot(float4(a2[v_off + 1u]), d1)
              + dot(float4(a2[v_off + 2u]), d2) + dot(float4(a2[v_off + 3u]), d3);
        acc3 += dot(float4(a3[v_off]), d0) + dot(float4(a3[v_off + 1u]), d1)
              + dot(float4(a3[v_off + 2u]), d2) + dot(float4(a3[v_off + 3u]), d3);
    }

    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    float s2 = simd_sum(acc2);
    float s3 = simd_sum(acc3);
    if (lane == 0u) {
        C[n] = half(s0);
        if (p.M > 1u) C[p.N + n] = half(s1);
        if (p.M > 2u) C[2u * p.N + n] = half(s2);
        if (p.M > 3u) C[3u * p.N + n] = half(s3);
    }
}

template<uint MAX_M>
inline void quant_matmul_nvfp4_batched_impl(
    device const uchar* A,
    device const uchar* QData,
    device const uchar* BlockScales,
    device uchar* C,
    constant NvFp4Params& p,
    uint2 tgid,
    uint2 tid
) {
    uint n = tgid.x * 4u + tid.y;
    if (n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K >> 4;
    uint k2 = p.K >> 1;
    device const uint* row_qd = reinterpret_cast<device const uint*>(QData + n * k2);
    device const uchar* row_sc = BlockScales + n * nb;

    float acc[MAX_M];
    for (uint mi = 0u; mi < MAX_M; mi++) acc[mi] = 0.0f;

    for (uint b = lane; b < nb; b += 32u) {
        float sc = fp8_e4m3_to_float(row_sc[b]) * p.tensor_scale;
        uint w0_p = row_qd[b * 2u];
        uint w1_p = row_qd[b * 2u + 1u];
        float w[16];
        for (uint j = 0u; j < 8u; j++) {
            w[j] = sc * FP4_E2M1_LUT[(w0_p >> (j * 4u)) & 0xFu];
            w[8u + j] = sc * FP4_E2M1_LUT[(w1_p >> (j * 4u)) & 0xFu];
        }
        uint k_base = b * 16u;
        for (uint mi = 0u; mi < p.M; mi++) {
            uint a_base = mi * p.K + k_base;
            float bsum = 0.0f;
            for (uint j = 0u; j < 16u; j++) {
                bsum += load_elem(A, a_base + j, p.a_dtype) * w[j];
            }
            acc[mi] += bsum;
        }
    }

    for (uint mi = 0u; mi < p.M; mi++) {
        float s = simd_sum(acc[mi]);
        if (lane == 0u) {
            store_elem(C, mi * p.N + n, p.out_dtype, s);
        }
    }
}

kernel void quant_matmul_nvfp4_batched_4(
    device const uchar* A [[buffer(0)]],
    device const uchar* QData [[buffer(1)]],
    device const uchar* BlockScales [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant NvFp4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_nvfp4_batched_impl<4>(A, QData, BlockScales, C, p, tgid, tid);
}

kernel void quant_matmul_nvfp4_batched_8(
    device const uchar* A [[buffer(0)]],
    device const uchar* QData [[buffer(1)]],
    device const uchar* BlockScales [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant NvFp4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    quant_matmul_nvfp4_batched_impl<8>(A, QData, BlockScales, C, p, tgid, tid);
}

kernel void quant_matmul_nvfp4(
    device const uchar* A [[buffer(0)]],
    device const uchar* QData [[buffer(1)]],
    device const uchar* BlockScales [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant NvFp4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n = tgid.x * 4u + tid.y;
    if (m >= p.M || n >= p.N) return;

    uint lane = tid.x;
    uint nb = p.K / 16u;
    device const uchar* row_qd = QData + (n * (p.K / 2u));
    device const uchar* row_sc = BlockScales + (n * nb);
    uint a_base = m * p.K;

    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        float sc = fp8_e4m3_to_float(row_sc[b]) * p.tensor_scale;
        uint base_b = b * 8u;
        uint base_k = a_base + b * 16u;
        float bsum = 0.0f;
        for (uint l = 0u; l < 8u; l++) {
            uchar byte_v = row_qd[base_b + l];
            float w0 = FP4_E2M1_LUT[byte_v & 0x0Fu];
            float w1 = FP4_E2M1_LUT[(byte_v >> 4) & 0x0Fu];
            bsum += load_elem(A, base_k + l * 2u, p.a_dtype) * w0
                  + load_elem(A, base_k + l * 2u + 1u, p.a_dtype) * w1;
        }
        sum += bsum * sc;
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

// ============================================================================
// Coalesced N-contiguous GPTQ INT4 decode (M=1) & batched (M<=4, M<=8) kernels
// Assumes !has_gidx (sequential groups), group_size % 8 == 0, K % 8 == 0, N % 8 == 0
// ============================================================================
kernel void quant_matmul_gptq_m1(
    device const uchar* A [[buffer(0)]],
    device const uint* qweight [[buffer(1)]],
    device const uint* qzeros [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device const int* g_idx [[buffer(4)]],
    device uchar* C [[buffer(5)]],
    constant QuantParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    (void)g_idx;
    uint n = tgid.x * 32u + tid.x;
    uint ks = tid.y; // 0..7
    bool valid_n = (n < p.N);
    uint n8 = p.N / 8u;
    uint pack_col = n / 8u;
    uint col_shift = (n % 8u) * 4u;
    uint k8_total = p.K / 8u;

    float sum = 0.0f;
    uint prev_g = 0xFFFFFFFFu;
    float sc = 0.0f;
    float zp = 0.0f;

    for (uint k8 = ks; k8 < k8_total; k8 += 8u) {
        uint k_base = k8 * 8u;
        uint g = k_base / p.group_size;
        if (g != prev_g) {
            prev_g = g;
            if (valid_n) {
                sc = load_elem(scales, g * p.N + n, p.scale_dtype);
                uint qz_w = qzeros[g * n8 + pack_col];
                zp = float(int((qz_w >> col_shift) & 0xFu) + 1);
            }
        }
        uint qw = valid_n ? qweight[k8 * p.N + n] : 0u;
        float a0, a1, a2, a3, a4, a5, a6, a7;
        if (p.a_dtype == DTYPE_BF16) {
            device const bfloat4* a4p = reinterpret_cast<device const bfloat4*>(A + k_base * 2u);
            float4 lo = float4(a4p[0]);
            float4 hi = float4(a4p[1]);
            a0 = lo.x; a1 = lo.y; a2 = lo.z; a3 = lo.w;
            a4 = hi.x; a5 = hi.y; a6 = hi.z; a7 = hi.w;
        } else if (p.a_dtype == DTYPE_F16) {
            device const half4* a4p = reinterpret_cast<device const half4*>(A + k_base * 2u);
            float4 lo = float4(a4p[0]);
            float4 hi = float4(a4p[1]);
            a0 = lo.x; a1 = lo.y; a2 = lo.z; a3 = lo.w;
            a4 = hi.x; a5 = hi.y; a6 = hi.z; a7 = hi.w;
        } else {
            a0 = load_elem(A, k_base, p.a_dtype);
            a1 = load_elem(A, k_base + 1u, p.a_dtype);
            a2 = load_elem(A, k_base + 2u, p.a_dtype);
            a3 = load_elem(A, k_base + 3u, p.a_dtype);
            a4 = load_elem(A, k_base + 4u, p.a_dtype);
            a5 = load_elem(A, k_base + 5u, p.a_dtype);
            a6 = load_elem(A, k_base + 6u, p.a_dtype);
            a7 = load_elem(A, k_base + 7u, p.a_dtype);
        }
        float dot_w =
              a0 * (float(qw & 0xFu) - zp)
            + a1 * (float((qw >> 4) & 0xFu) - zp)
            + a2 * (float((qw >> 8) & 0xFu) - zp)
            + a3 * (float((qw >> 12) & 0xFu) - zp)
            + a4 * (float((qw >> 16) & 0xFu) - zp)
            + a5 * (float((qw >> 20) & 0xFu) - zp)
            + a6 * (float((qw >> 24) & 0xFu) - zp)
            + a7 * (float((qw >> 28) & 0xFu) - zp);
        sum += dot_w * sc;
    }

    threadgroup float partial[8u * 32u];
    partial[ks * 32u + tid.x] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0u && valid_n) {
        float tot = partial[tid.x]
                  + partial[32u + tid.x]
                  + partial[64u + tid.x]
                  + partial[96u + tid.x]
                  + partial[128u + tid.x]
                  + partial[160u + tid.x]
                  + partial[192u + tid.x]
                  + partial[224u + tid.x];
        store_elem(C, n, p.out_dtype, tot);
    }
}

template<uint M>
inline void quant_matmul_gptq_batched_impl(
    device const uchar* A,
    device const uint* qweight,
    device const uint* qzeros,
    device const uchar* scales,
    device uchar* C,
    constant QuantParams& p,
    threadgroup float* shared,
    uint2 tgid,
    uint2 tid
) {
    uint n = tgid.x * 32u + tid.x;
    uint ks = tid.y; // 0..3
    bool valid_n = (n < p.N);
    uint n8 = p.N / 8u;
    uint pack_col = n / 8u;
    uint col_shift = (n % 8u) * 4u;
    uint k8_total = p.K / 8u;

    float acc[M];
    for (uint m = 0u; m < M; m++) acc[m] = 0.0f;

    uint prev_g = 0xFFFFFFFFu;
    float sc = 0.0f;
    float zp = 0.0f;

    for (uint k8 = ks; k8 < k8_total; k8 += 4u) {
        uint k_base = k8 * 8u;
        uint g = k_base / p.group_size;
        if (g != prev_g) {
            prev_g = g;
            if (valid_n) {
                sc = load_elem(scales, g * p.N + n, p.scale_dtype);
                uint qz_w = qzeros[g * n8 + pack_col];
                zp = float(int((qz_w >> col_shift) & 0xFu) + 1);
            }
        }
        uint qw = valid_n ? qweight[k8 * p.N + n] : 0u;
        float w0 = (float(qw & 0xFu) - zp) * sc;
        float w1 = (float((qw >> 4) & 0xFu) - zp) * sc;
        float w2 = (float((qw >> 8) & 0xFu) - zp) * sc;
        float w3 = (float((qw >> 12) & 0xFu) - zp) * sc;
        float w4 = (float((qw >> 16) & 0xFu) - zp) * sc;
        float w5 = (float((qw >> 20) & 0xFu) - zp) * sc;
        float w6 = (float((qw >> 24) & 0xFu) - zp) * sc;
        float w7 = (float((qw >> 28) & 0xFu) - zp) * sc;

        for (uint m = 0u; m < M; m++) {
            if (m >= p.M) break;
            uint a_base = m * p.K + k_base;
            if (p.a_dtype == DTYPE_BF16) {
                device const bfloat4* a4p = reinterpret_cast<device const bfloat4*>(A + a_base * 2u);
                float4 lo = float4(a4p[0]);
                float4 hi = float4(a4p[1]);
                acc[m] += lo.x * w0 + lo.y * w1 + lo.z * w2 + lo.w * w3
                        + hi.x * w4 + hi.y * w5 + hi.z * w6 + hi.w * w7;
            } else if (p.a_dtype == DTYPE_F16) {
                device const half4* a4p = reinterpret_cast<device const half4*>(A + a_base * 2u);
                float4 lo = float4(a4p[0]);
                float4 hi = float4(a4p[1]);
                acc[m] += lo.x * w0 + lo.y * w1 + lo.z * w2 + lo.w * w3
                        + hi.x * w4 + hi.y * w5 + hi.z * w6 + hi.w * w7;
            } else {
                acc[m] += load_elem(A, a_base, p.a_dtype) * w0
                        + load_elem(A, a_base + 1u, p.a_dtype) * w1
                        + load_elem(A, a_base + 2u, p.a_dtype) * w2
                        + load_elem(A, a_base + 3u, p.a_dtype) * w3
                        + load_elem(A, a_base + 4u, p.a_dtype) * w4
                        + load_elem(A, a_base + 5u, p.a_dtype) * w5
                        + load_elem(A, a_base + 6u, p.a_dtype) * w6
                        + load_elem(A, a_base + 7u, p.a_dtype) * w7;
            }
        }
    }

    for (uint m = 0u; m < M; m++) {
        if (m >= p.M) break;
        shared[(m * 4u + ks) * 32u + tid.x] = acc[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid_n) {
        for (uint m = ks; m < p.M; m += 4u) {
            uint base_sh = m * 128u + tid.x;
            float tot = shared[base_sh]
                      + shared[base_sh + 32u]
                      + shared[base_sh + 64u]
                      + shared[base_sh + 96u];
            store_elem(C, m * p.N + n, p.out_dtype, tot);
        }
    }
}

kernel void quant_matmul_gptq_batched_4(
    device const uchar* A [[buffer(0)]],
    device const uint* qweight [[buffer(1)]],
    device const uint* qzeros [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device const int* g_idx [[buffer(4)]],
    device uchar* C [[buffer(5)]],
    constant QuantParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    (void)g_idx;
    threadgroup float shared[4u * 4u * 32u];
    quant_matmul_gptq_batched_impl<4>(A, qweight, qzeros, scales, C, p, shared, tgid, tid);
}

kernel void quant_matmul_gptq_batched_8(
    device const uchar* A [[buffer(0)]],
    device const uint* qweight [[buffer(1)]],
    device const uint* qzeros [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device const int* g_idx [[buffer(4)]],
    device uchar* C [[buffer(5)]],
    constant QuantParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    (void)g_idx;
    threadgroup float shared[8u * 4u * 32u];
    quant_matmul_gptq_batched_impl<8>(A, qweight, qzeros, scales, C, p, shared, tgid, tid);
}
