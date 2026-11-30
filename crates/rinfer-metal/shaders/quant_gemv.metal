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

inline half read_f16_unaligned(device const uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return as_type<half>(bits);
}

// Q4_0: 18 bytes per 32 weights
kernel void quant_matmul_q4_0(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n = tgid.x * 4 + tid.y;
    if (m >= p.M || n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K / 32;
    uint row_bytes = nb * 18;
    device const uchar* row = W + n * row_bytes;
    uint a_base = m * p.K;

    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* blk = row + b * 18;
        float d = float(read_f16_unaligned(blk));
        device const uchar* qs = blk + 2;
        uint base = a_base + b * 32;
        float bsum = 0.0f;
        for (uint l = 0; l < 16; l++) {
            uchar q = qs[l];
            float q0 = float(int(q & 0xFu) - 8);
            float q1 = float(int((q >> 4) & 0xFu) - 8);
            bsum += load_elem(A, base + l, p.a_dtype) * q0
                  + load_elem(A, base + 16 + l, p.a_dtype) * q1;
        }
        sum += d * bsum;
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

inline void get_scale_min_k4(uint j, device const uchar* q, thread uchar& sc, thread uchar& mn) {
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Q4_K: 144 bytes per 256 weights
kernel void quant_matmul_q4_k(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n = tgid.x * 4 + tid.y;
    if (m >= p.M || n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K / 256;
    uint row_bytes = nb * 144;
    device const uchar* row = W + n * row_bytes;
    uint a_base = m * p.K;

    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* blk = row + b * 144;
        float d = float(read_f16_unaligned(blk));
        float dmin = float(read_f16_unaligned(blk + 2));
        device const uchar* scales = blk + 4;
        device const uchar* qs = blk + 16;
        uint base = a_base + b * 256;
        for (uint chunk = 0; chunk < 4; chunk++) {
            uchar sc1, m1, sc2, m2;
            get_scale_min_k4(chunk * 2, scales, sc1, m1);
            get_scale_min_k4(chunk * 2 + 1, scales, sc2, m2);
            float d1 = d * float(sc1);
            float min1 = dmin * float(m1);
            float d2 = d * float(sc2);
            float min2 = dmin * float(m2);
            device const uchar* qc = qs + chunk * 32;
            uint a_off = base + chunk * 64;
            for (uint l = 0; l < 32; l++) {
                uchar q = qc[l];
                float v0 = d1 * float(q & 0xFu) - min1;
                float v1 = d2 * float(q >> 4) - min2;
                sum += load_elem(A, a_off + l, p.a_dtype) * v0
                     + load_elem(A, a_off + 32 + l, p.a_dtype) * v1;
            }
        }
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

// Q8_0: 34 bytes per 32 weights
kernel void quant_matmul_q8_0(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n = tgid.x * 4 + tid.y;
    if (m >= p.M || n >= p.N) return;
    uint lane = tid.x;
    uint nb = p.K / 32;
    uint row_bytes = nb * 34;
    device const uchar* row = W + n * row_bytes;
    uint a_base = m * p.K;

    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* blk = row + b * 34;
        float d = float(read_f16_unaligned(blk));
        device const char* qs = reinterpret_cast<device const char*>(blk + 2);
        uint base = a_base + b * 32;
        float bsum = 0.0f;
        for (uint l = 0; l < 32; l++) {
            bsum += load_elem(A, base + l, p.a_dtype) * float(qs[l]);
        }
        sum += d * bsum;
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

constant uint AWQ_COL_TO_NIBBLE[8] = {0, 4, 1, 5, 2, 6, 3, 7};

// AWQ INT4: qweight [K, N/8] U32, qzeros [K/gs, N/8] U32, scales [K/gs, N]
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
    uint n = tgid.x * 4 + tid.y;
    if (m >= p.M || n >= p.N) return;
    uint lane = tid.x;
    uint n8 = p.N / 8;
    uint pack_col = n / 8;
    uint shift = AWQ_COL_TO_NIBBLE[n % 8] * 4;
    uint a_base = m * p.K;

    float sum = 0.0f;
    for (uint k = lane; k < p.K; k += 32) {
        uint g = k / p.group_size;
        int w_val = int((qweight[k * n8 + pack_col] >> shift) & 0xFu);
        int z_val = int((qzeros[g * n8 + pack_col] >> shift) & 0xFu);
        float sc = load_elem(scales, g * p.N + n, p.scale_dtype);
        sum += load_elem(A, a_base + k, p.a_dtype) * (float(w_val - z_val) * sc);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

// GPTQ INT4: qweight [K/8, N] U32, qzeros [K/gs, N/8] U32 (+1), scales [K/gs, N], g_idx optional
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
    uint n = tgid.x * 4 + tid.y;
    if (m >= p.M || n >= p.N) return;
    uint lane = tid.x;
    uint n8 = p.N / 8;
    uint pack_col = n / 8;
    uint col_shift = (n % 8) * 4;
    uint a_base = m * p.K;
    bool has_gidx = (p.block_rows != 0); // reuse block_rows flag for has_gidx

    float sum = 0.0f;
    for (uint k = lane; k < p.K; k += 32) {
        uint g = has_gidx ? uint(g_idx[k]) : (k / p.group_size);
        uint qw = qweight[(k / 8) * p.N + n];
        int w_val = int((qw >> ((k % 8) * 4)) & 0xFu);
        int z_val = int((qzeros[g * n8 + pack_col] >> col_shift) & 0xFu) + 1;
        float sc = load_elem(scales, g * p.N + n, p.scale_dtype);
        sum += load_elem(A, a_base + k, p.a_dtype) * (float(w_val - z_val) * sc);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

// Vectorized FP8 E4M3FN for M == 1 (4 output rows per simdgroup = 16 rows/TG)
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
                sum0 += dot(va, fp8_e4m3_to_float4(w0[i]));
                if (has1) sum1 += dot(va, fp8_e4m3_to_float4(w1[i]));
                if (has2) sum2 += dot(va, fp8_e4m3_to_float4(w2[i]));
                if (has3) sum3 += dot(va, fp8_e4m3_to_float4(w3[i]));
            }
        } else if ((p.K & 3u) == 0u && p.a_dtype == DTYPE_F16) {
            device const half4* a4 = reinterpret_cast<device const half4*>(A + a_base * 2u);
            for (uint i = lane; i < k4; i += 32u) {
                float4 va = float4(a4[i]);
                sum0 += dot(va, fp8_e4m3_to_float4(w0[i]));
                if (has1) sum1 += dot(va, fp8_e4m3_to_float4(w1[i]));
                if (has2) sum2 += dot(va, fp8_e4m3_to_float4(w2[i]));
                if (has3) sum3 += dot(va, fp8_e4m3_to_float4(w3[i]));
            }
        } else if ((p.K & 3u) == 0u && p.a_dtype == DTYPE_F32) {
            device const float4* a4 = reinterpret_cast<device const float4*>(A + a_base * 4u);
            for (uint i = lane; i < k4; i += 32u) {
                float4 va = a4[i];
                sum0 += dot(va, fp8_e4m3_to_float4(w0[i]));
                if (has1) sum1 += dot(va, fp8_e4m3_to_float4(w1[i]));
                if (has2) sum2 += dot(va, fp8_e4m3_to_float4(w2[i]));
                if (has3) sum3 += dot(va, fp8_e4m3_to_float4(w3[i]));
            }
        } else {
            for (uint k = lane; k < p.K; k += 32u) {
                float va = load_elem(A, a_base + k, p.a_dtype);
                sum0 += va * fp8_e4m3_to_float(W[n0 * p.K + k]);
                if (has1) sum1 += va * fp8_e4m3_to_float(W[n1 * p.K + k]);
                if (has2) sum2 += va * fp8_e4m3_to_float(W[n2 * p.K + k]);
                if (has3) sum3 += va * fp8_e4m3_to_float(W[n3 * p.K + k]);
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
        if ((p.K & 3u) == 0u && (p.block_cols & 3u) == 0u && p.a_dtype == DTYPE_BF16) {
            device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A + a_base * 2u);
            for (uint i = lane; i < k4; i += 32u) {
                uint cb = (i * 4u) / p.block_cols;
                float4 va = float4(a4[i]);
                sum0 += dot(va, fp8_e4m3_to_float4(w0[i])) * load_elem(scale_inv, rb0 * sc_cols + cb, p.scale_dtype);
                if (has1) sum1 += dot(va, fp8_e4m3_to_float4(w1[i])) * load_elem(scale_inv, rb1 * sc_cols + cb, p.scale_dtype);
                if (has2) sum2 += dot(va, fp8_e4m3_to_float4(w2[i])) * load_elem(scale_inv, rb2 * sc_cols + cb, p.scale_dtype);
                if (has3) sum3 += dot(va, fp8_e4m3_to_float4(w3[i])) * load_elem(scale_inv, rb3 * sc_cols + cb, p.scale_dtype);
            }
        } else {
            for (uint k = lane; k < p.K; k += 32u) {
                uint cb = k / p.block_cols;
                float va = load_elem(A, a_base + k, p.a_dtype);
                sum0 += va * fp8_e4m3_to_float(W[n0 * p.K + k]) * load_elem(scale_inv, rb0 * sc_cols + cb, p.scale_dtype);
                if (has1) sum1 += va * fp8_e4m3_to_float(W[n1 * p.K + k]) * load_elem(scale_inv, rb1 * sc_cols + cb, p.scale_dtype);
                if (has2) sum2 += va * fp8_e4m3_to_float(W[n2 * p.K + k]) * load_elem(scale_inv, rb2 * sc_cols + cb, p.scale_dtype);
                if (has3) sum3 += va * fp8_e4m3_to_float(W[n3 * p.K + k]) * load_elem(scale_inv, rb3 * sc_cols + cb, p.scale_dtype);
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
            float4 vw = fp8_e4m3_to_float4(w4[i]);
            if (block_sc) vw *= load_elem(scale_inv, rb * sc_cols + ((i * 4u) / p.block_cols), p.scale_dtype);
            for (uint m = 0u; m < M; m++) acc[m] += dot(float4(a4[m * k4 + i]), vw);
        }
    } else if ((p.K & 3u) == 0u && (!block_sc || (p.block_cols & 3u) == 0u) && p.a_dtype == DTYPE_F16) {
        device const half4* a4 = reinterpret_cast<device const half4*>(A);
        for (uint i = lane; i < k4; i += 32u) {
            float4 vw = fp8_e4m3_to_float4(w4[i]);
            if (block_sc) vw *= load_elem(scale_inv, rb * sc_cols + ((i * 4u) / p.block_cols), p.scale_dtype);
            for (uint m = 0u; m < M; m++) acc[m] += dot(float4(a4[m * k4 + i]), vw);
        }
    } else {
        uint w_base = n * p.K;
        for (uint k = lane; k < p.K; k += 32u) {
            float vw = fp8_e4m3_to_float(W[w_base + k]);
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

// W8A8 FP8 x FP8 matmul: Grid (ceil(N/4), M, 1), TG (32, 4, 1)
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
                sum += dot(fp8_e4m3_to_float4(a4[i]), fp8_e4m3_to_float4(w4[i]));
            }
        } else {
            for (uint k = lane; k < p.K; k += 32u) {
                sum += fp8_e4m3_to_float(AFp8[m * p.K + k]) * fp8_e4m3_to_float(WFp8[n * p.K + k]);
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
            sum += fp8_e4m3_to_float(AFp8[m * p.K + k]) * fp8_e4m3_to_float(WFp8[n * p.K + k]) * w_sc;
        }
        sum = simd_sum(sum) * a_sc;
    }
    if (lane == 0u) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

// Legacy FP8 scalar path (kept for direct kernel lookup if needed)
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
    uint n = tgid.x * 4 + tid.y;
    if (m >= p.M || n >= p.N) return;
    uint lane = tid.x;
    uint a_base = m * p.K;
    uint w_base = n * p.K;

    float sum = 0.0f;
    if (p.block_rows == 0 || p.block_cols == 0) {
        float sc = (p.scale_elems == 1)
            ? load_elem(scale_inv, 0, p.scale_dtype)
            : load_elem(scale_inv, n, p.scale_dtype);
        for (uint k = lane; k < p.K; k += 32) {
            sum += load_elem(A, a_base + k, p.a_dtype) * fp8_e4m3_to_float(W[w_base + k]);
        }
        sum = simd_sum(sum) * sc;
    } else {
        uint sc_cols = (p.K + p.block_cols - 1) / p.block_cols;
        uint rb = n / p.block_rows;
        for (uint k = lane; k < p.K; k += 32) {
            uint cb = k / p.block_cols;
            float sc = load_elem(scale_inv, rb * sc_cols + cb, p.scale_dtype);
            sum += load_elem(A, a_base + k, p.a_dtype) * fp8_e4m3_to_float(W[w_base + k]) * sc;
        }
        sum = simd_sum(sum);
    }
    if (lane == 0) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}

constant float FP4_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float e8m0_to_float(uchar e) {
    if (e == 0u) return as_type<float>(0x00400000u);
    if (e == 255u) return 0.0f;
    return as_type<float>(uint(e) << 23);
}

// OCP MXFP4: blocks [N, K/2] U8 (2 nibbles/byte: even/odd cols), scales [N, K/32] U8 (E8M0)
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
