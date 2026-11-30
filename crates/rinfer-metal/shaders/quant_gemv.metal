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

// FP8 E4M3FN: weight [N, K] U8, scale_inv (scalar, [N], or [ceil(N/br), ceil(K/bc)])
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
