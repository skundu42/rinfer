#include "common.cuh"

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
        for (uint32_t m = 0; m < m_cap; m++) {
            acc[m] += load_elem(A, m * K + k, a_dtype) * vb;
        }
    }
    for (uint32_t m = 0; m < m_cap; m++) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0u) {
            store_elem(C, m * N + n, out_dtype, s);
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
        uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = f16_bits_to_f32(d_bits);
        const uint8_t* qs = blk + 2;
        uint32_t base = a_base + b * 32u;
        float bsum = 0.0f;
        for (uint32_t l = 0; l < 16u; l++) {
            uint8_t q = qs[l];
            float q0 = (float)((int)(q & 0xFu) - 8);
            float q1 = (float)((int)((q >> 4) & 0xFu) - 8);
            bsum += load_elem(A, base + l, a_dtype) * q0
                  + load_elem(A, base + 16u + l, a_dtype) * q1;
        }
        sum += d * bsum;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) store_elem(C, m * N + n, out_dtype, sum);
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
        float d = f16_bits_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        float dmin = f16_bits_to_f32((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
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
    if (lane == 0u) store_elem(C, m * N + n, out_dtype, sum);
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
        float d = f16_bits_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        const int8_t* qs = (const int8_t*)(blk + 2);
        uint32_t base = a_base + b * 32u;
        float bsum = 0.0f;
        for (uint32_t l = 0; l < 32u; l++) {
            bsum += load_elem(A, base + l, a_dtype) * (float)qs[l];
        }
        sum += d * bsum;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) store_elem(C, m * N + n, out_dtype, sum);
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
    if (lane == 0u) store_elem(C, m * N + n, out_dtype, sum);
}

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
    if (lane == 0u) store_elem(C, m * N + n, out_dtype, sum);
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
    uint32_t w_base = n * K;

    float sum = 0.0f;
    if (block_rows == 0u || block_cols == 0u) {
        float sc = (scale_elems == 1u) ? load_elem(scale_inv, 0u, scale_dtype) : load_elem(scale_inv, n, scale_dtype);
        for (uint32_t k = lane; k < K; k += 32u) {
            sum += load_elem(A, a_base + k, a_dtype) * fp8_e4m3_to_float(W[w_base + k]);
        }
        sum = warp_reduce_sum(sum) * sc;
    } else {
        uint32_t sc_cols = (K + block_cols - 1u) / block_cols;
        uint32_t rb = n / block_rows;
        for (uint32_t k = lane; k < K; k += 32u) {
            uint32_t cb = k / block_cols;
            float sc = load_elem(scale_inv, rb * sc_cols + cb, scale_dtype);
            sum += load_elem(A, a_base + k, a_dtype) * fp8_e4m3_to_float(W[w_base + k]) * sc;
        }
        sum = warp_reduce_sum(sum);
    }
    if (lane == 0u) store_elem(C, m * N + n, out_dtype, sum);
}

__device__ __forceinline__ float fp4_e2m1_val(uint32_t nib) {
    static const float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 0xFu];
}

__device__ __forceinline__ float e8m0_to_float(uint8_t e) {
    if (e == 0u) return __uint_as_float(0x00400000u);
    if (e == 255u) return 0.0f;
    return __uint_as_float((uint32_t)e << 23);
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
            bsum += load_elem(A, base_k + l * 2u, a_dtype) * fp4_e2m1_val(bv & 0xFu)
                  + load_elem(A, base_k + l * 2u + 1u, a_dtype) * fp4_e2m1_val((bv >> 4) & 0xFu);
        }
        sum += bsum * sc;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) store_elem(C, m * N + n, out_dtype, sum);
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
        for (uint32_t w = 0; w < warps; w++) gmax = fmaxf(gmax, s_max[w]);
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
        float w_sc = (w_scale_elems == 1u)
            ? load_elem(WScaleInv, 0u, w_sc_dtype)
            : load_elem(WScaleInv, n, w_sc_dtype);
        for (uint32_t k = lane; k < K; k += 32u) {
            sum += fp8_e4m3_to_float(AFp8[(size_t)m * K + k]) * fp8_e4m3_to_float(WFp8[(size_t)n * K + k]);
        }
        sum = warp_reduce_sum(sum) * a_sc * w_sc;
    } else {
        uint32_t sc_cols = (K + block_cols - 1u) / block_cols;
        uint32_t rb = n / block_rows;
        for (uint32_t k = lane; k < K; k += 32u) {
            float w_sc = load_elem(WScaleInv, rb * sc_cols + (k / block_cols), w_sc_dtype);
            sum += fp8_e4m3_to_float(AFp8[(size_t)m * K + k]) * fp8_e4m3_to_float(WFp8[(size_t)n * K + k]) * w_sc;
        }
        sum = warp_reduce_sum(sum) * a_sc;
    }
    if (lane == 0u) store_elem(C, (size_t)m * N + n, out_dtype, sum);
}
