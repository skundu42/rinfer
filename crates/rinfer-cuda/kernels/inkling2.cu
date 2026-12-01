#include "common.cuh"

// Branchless FP8 E4M3 -> F32 (handles zero, subnormals, normals, NaN) without __constant__ LUT bank conflicts
__device__ __forceinline__ float ink2_fp8_e4m3_to_float(uint8_t bits) {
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

// Branchless FP4 E2M1 -> F32 ([0, 0.5, 1, 1.5, 2, 3, 4, 6] with sign bit 3)
__device__ __forceinline__ float ink2_fp4_e2m1_to_float(uint32_t q) {
    uint32_t m = q & 7u;
    uint32_t sign = (q & 8u) << 28;
    uint32_t mag = (m < 2u) ? (m ? 0x3F000000u : 0u) : (((126u + (m >> 1)) << 23) | ((m & 1u) << 22));
    return __uint_as_float(mag | sign);
}

// Register-only packed FP4 pair (1 byte = [hi:lo]) -> half2 using PTX prmt.b32.
__device__ __forceinline__ uint32_t ink2_fp4x2_to_half2(uint32_t byte_pair) {
    uint32_t sel = ((byte_pair & 0x07u) << 4) | ((byte_pair & 0x70u) << 8);
    uint32_t mag;
    asm("prmt.b32 %0, %1, %2, %3;\n"
        : "=r"(mag)
        : "r"(0x3E3C3800u), "r"(0x46444240u), "r"(sel));
    uint32_t signs = ((byte_pair & 0x08u) << 12) | ((byte_pair & 0x80u) << 24);
    return mag | signs;
}

__device__ __forceinline__ uint32_t ink2_fp8_to_half2_splat(uint8_t s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t dup = (uint16_t)s | ((uint16_t)s << 8);
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(dup));
    return h2;
#else
    uint16_t h = f32_to_f16_bits(ink2_fp8_e4m3_to_float(s));
    return (uint32_t)h | ((uint32_t)h << 16);
#endif
}

__device__ __forceinline__ uint32_t ink2_fp8x2_to_half2(uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(pair));
    return h2;
#else
    uint16_t lo = f32_to_f16_bits(ink2_fp8_e4m3_to_float((uint8_t)(pair & 0xFFu)));
    uint16_t hi = f32_to_f16_bits(ink2_fp8_e4m3_to_float((uint8_t)(pair >> 8)));
    return (uint32_t)lo | ((uint32_t)hi << 16);
#endif
}

__device__ __forceinline__ uint32_t ink2_bf16x2_to_half2(uint32_t bf2) {
    uint16_t lo = f32_to_f16_bits(bf16_bits_to_f32((uint16_t)(bf2 & 0xFFFFu)));
    uint16_t hi = f32_to_f16_bits(bf16_bits_to_f32((uint16_t)(bf2 >> 16)));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ float ink2_e8m0_to_float(uint8_t e) {
    if (e == 0u) return __uint_as_float(0x00400000u);
    if (e == 255u) return 0.0f;
    return __uint_as_float((uint32_t)e << 23);
}

__device__ __forceinline__ float ink2_softcap(float x, float cap) {
    return cap * tanhf(x / cap);
}

__device__ __forceinline__ void ink2_load_vec8(const uint8_t* ptr, int dt, float out[8]) {
    if (dt == DTYPE_F8E4M3) {
        uint2 raw = *(const uint2*)ptr;
        uint32_t lo = raw.x, hi = raw.y;
        out[0] = ink2_fp8_e4m3_to_float(lo & 0xFFu);
        out[1] = ink2_fp8_e4m3_to_float((lo >> 8) & 0xFFu);
        out[2] = ink2_fp8_e4m3_to_float((lo >> 16) & 0xFFu);
        out[3] = ink2_fp8_e4m3_to_float(lo >> 24);
        out[4] = ink2_fp8_e4m3_to_float(hi & 0xFFu);
        out[5] = ink2_fp8_e4m3_to_float((hi >> 8) & 0xFFu);
        out[6] = ink2_fp8_e4m3_to_float((hi >> 16) & 0xFFu);
        out[7] = ink2_fp8_e4m3_to_float(hi >> 24);
    } else if (dt == DTYPE_F16) {
        uint4 raw = *(const uint4*)ptr;
        const uint16_t* h = (const uint16_t*)&raw;
        for (int i = 0; i < 8; i++) out[i] = f16_bits_to_f32(h[i]);
    } else {
        uint4 raw = *(const uint4*)ptr;
        const uint16_t* h = (const uint16_t*)&raw;
        for (int i = 0; i < 8; i++) out[i] = bf16_bits_to_f32(h[i]);
    }
}

extern "C" __global__ void inkling2_l2_clip_scale_kernel(
    uint8_t* X,
    const uint8_t* Scale,
    const int* Positions,
    uint32_t T,
    uint32_t H,
    uint32_t D,
    uint32_t has_scale,
    uint32_t has_pos,
    float threshold,
    float log_alpha,
    float log_n_floor,
    int x_dt,
    int sc_dt
) {
    uint32_t hi = blockIdx.x;
    uint32_t ti = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (ti >= T || hi >= H) return;

    uint32_t base = (ti * H + hi) * D;
    float norm_sq = 0.0f;
    for (uint32_t d = lane; d < D; d += 32u) {
        float v = load_elem(X, base + d, x_dt);
        if (has_scale != 0u) {
            v *= load_elem(Scale, hi * D + d, sc_dt);
        }
        norm_sq += v * v;
    }
    float total_sq = warp_allreduce_sum(norm_sq);
    float clip = fminf(1.0f, threshold / (sqrtf(total_sq) + 1e-6f));
    float log_tau = 1.0f;
    if (has_pos != 0u) {
        float p = (float)Positions[ti];
        float ratio = fmaxf((p + 1.0f) / log_n_floor, 1.0f);
        log_tau = 1.0f + log_alpha * logf(ratio);
    }
    for (uint32_t d = lane; d < D; d += 32u) {
        float v = load_elem(X, base + d, x_dt);
        if (has_scale != 0u) {
            v *= load_elem(Scale, hi * D + d, sc_dt);
        }
        store_elem(X, base + d, x_dt, (v * clip) * log_tau);
    }
}

extern "C" __global__ void inkling2_unweighted_rmsnorm_kernel(
    const uint8_t* X,
    uint8_t* Out,
    uint32_t rows,
    uint32_t cols,
    float eps,
    int x_dt,
    int out_dt
) {
    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (r >= rows) return;

    uint32_t base = r * cols;
    float sq = 0.0f;
    for (uint32_t c = tid; c < cols; c += 256u) {
        float v = load_elem(X, base + c, x_dt);
        sq += v * v;
    }
    __shared__ float s_sq[8];
    float ws = warp_reduce_sum(sq);
    if ((tid & 31u) == 0u) s_sq[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += s_sq[w];
        s_sq[0] = rsqrtf(tot / (float)cols + eps);
    }
    __syncthreads();
    float inv = s_sq[0];
    for (uint32_t c = tid; c < cols; c += 256u) {
        store_elem(Out, base + c, out_dt, load_elem(X, base + c, x_dt) * inv);
    }
}

extern "C" __global__ void inkling2_kv_norm_and_cache_kernel(
    const uint8_t* K,
    const uint8_t* V,
    uint8_t* KCache,
    uint8_t* VCache,
    const int* SlotMapping,
    uint32_t T,
    uint32_t H_kv,
    uint32_t D,
    uint32_t block_size,
    float qk_thresh,
    float eps,
    float k_inv_scale,
    float v_inv_scale,
    int k_dt,
    int v_dt,
    int cache_dt
) {
    uint32_t hi = blockIdx.x;
    uint32_t ti = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (ti >= T || hi >= H_kv) return;

    int slot = SlotMapping[ti];
    if (slot < 0) return;

    uint32_t blk = (uint32_t)slot / block_size;
    uint32_t off = (uint32_t)slot % block_size;
    size_t src_base = ((size_t)ti * H_kv + hi) * D;
    size_t dst_base = (((size_t)blk * H_kv + hi) * block_size + off) * D;

    if (D <= 256u) {
        float kv[8];
        float vv[8];
        float k_sq = 0.0f;
        float v_sq = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < D) {
                float k0 = load_elem(K, src_base + d, k_dt);
                float v0 = load_elem(V, src_base + d, v_dt);
                kv[i] = k0;
                vv[i] = v0;
                k_sq += k0 * k0;
                v_sq += v0 * v0;
            }
        }
        float k_clip = fminf(1.0f, qk_thresh / (sqrtf(warp_allreduce_sum(k_sq)) + 1e-6f)) * k_inv_scale;
        float v_inv = rsqrtf(warp_allreduce_sum(v_sq) / (float)D + eps) * v_inv_scale;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < D) {
                store_elem(KCache, dst_base + d, cache_dt, kv[i] * k_clip);
                store_elem(VCache, dst_base + d, cache_dt, vv[i] * v_inv);
            }
        }
    } else {
        float k_sq = 0.0f;
        float v_sq = 0.0f;
        for (uint32_t d = lane; d < D; d += 32u) {
            float k0 = load_elem(K, src_base + d, k_dt);
            float v0 = load_elem(V, src_base + d, v_dt);
            k_sq += k0 * k0;
            v_sq += v0 * v0;
        }
        float k_clip = fminf(1.0f, qk_thresh / (sqrtf(warp_allreduce_sum(k_sq)) + 1e-6f)) * k_inv_scale;
        float v_inv = rsqrtf(warp_allreduce_sum(v_sq) / (float)D + eps) * v_inv_scale;
        for (uint32_t d = lane; d < D; d += 32u) {
            float k0 = load_elem(K, src_base + d, k_dt);
            float v0 = load_elem(V, src_base + d, v_dt);
            store_elem(KCache, dst_base + d, cache_dt, k0 * k_clip);
            store_elem(VCache, dst_base + d, cache_dt, v0 * v_inv);
        }
    }
}

extern "C" __global__ void inkling2_sconv_static_decode_kernel(
    const uint8_t* X,
    const uint8_t* Weight,
    float* ConvPool,
    const uint32_t* SeqSlots,
    uint8_t* Out,
    uint32_t num_seqs,
    uint32_t C,
    uint32_t kernel_size,
    int x_dt,
    int w_dt,
    int out_dt
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t s = blockIdx.y;
    if (s >= num_seqs || c >= C) return;

    uint32_t hist = (kernel_size > 0u) ? (kernel_size - 1u) : 0u;
    uint32_t slot = SeqSlots[s];
    float* p = ConvPool + (size_t)(slot * C + c) * hist;
    uint32_t w_base = c * kernel_size;
    float x_curr = load_elem(X, s * C + c, x_dt);
    float conv = 0.0f;
    for (uint32_t i = 0u; i < hist; i++) {
        conv += p[i] * load_elem(Weight, w_base + i, w_dt);
    }
    conv += x_curr * load_elem(Weight, w_base + hist, w_dt);
    if (hist > 0u) {
        for (uint32_t i = 0u; i + 1u < hist; i++) p[i] = p[i + 1u];
        p[hist - 1u] = x_curr;
    }
    float res_scale = rsqrtf((float)kernel_size + 1.0f);
    store_elem(Out, s * C + c, out_dt, (conv + x_curr) * res_scale);
}

extern "C" __global__ void inkling2_sconv_static_prefill_kernel(
    const uint8_t* X,
    const uint8_t* Weight,
    float* ConvPool,
    const uint32_t* SeqSlots,
    const int* QueryStartLoc,
    uint8_t* Out,
    uint32_t num_seqs,
    uint32_t C,
    uint32_t kernel_size,
    int x_dt,
    int w_dt,
    int out_dt
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t s = blockIdx.y;
    if (s >= num_seqs || c >= C) return;

    uint32_t hist = (kernel_size > 0u) ? (kernel_size - 1u) : 0u;
    uint32_t slot = SeqSlots[s];
    float* p = ConvPool + (size_t)(slot * C + c) * hist;
    uint32_t w_base = c * kernel_size;
    float w_reg[8];
    for (uint32_t i = 0u; i < kernel_size && i < 8u; i++) {
        w_reg[i] = load_elem(Weight, w_base + i, w_dt);
    }
    float st[7];
    for (uint32_t i = 0u; i < hist && i < 7u; i++) {
        st[i] = p[i];
    }
    int t0 = QueryStartLoc[s];
    int t1 = QueryStartLoc[s + 1u];
    float res_scale = rsqrtf((float)kernel_size + 1.0f);

    for (int tok = t0; tok < t1; tok++) {
        float x_curr = load_elem(X, (uint32_t)tok * C + c, x_dt);
        float conv = x_curr * w_reg[hist];
        for (uint32_t i = 0u; i < hist; i++) conv += st[i] * w_reg[i];
        if (hist > 0u) {
            for (uint32_t i = 0u; i + 1u < hist; i++) st[i] = st[i + 1u];
            st[hist - 1u] = x_curr;
        }
        store_elem(Out, (uint32_t)tok * C + c, out_dt, (conv + x_curr) * res_scale);
    }
    for (uint32_t i = 0u; i < hist && i < 7u; i++) {
        p[i] = st[i];
    }
}

extern "C" __global__ void inkling2_sconv_static_add_residual_decode_kernel(
    uint8_t* X,
    const uint8_t* Weight,
    float* ConvPool,
    const uint32_t* SeqSlots,
    const uint8_t* ResidualIn,
    float* ResidualF32,
    uint8_t* OutDt,
    uint32_t num_seqs,
    uint32_t C,
    uint32_t kernel_size,
    uint32_t has_res_in,
    uint32_t has_out_dt,
    uint32_t clear_x,
    int x_dt,
    int w_dt,
    int res_in_dt,
    int out_dt
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t s = blockIdx.y;
    if (s >= num_seqs || c >= C) return;

    uint32_t hist = (kernel_size > 0u) ? (kernel_size - 1u) : 0u;
    uint32_t slot = SeqSlots[s];
    float* p = ConvPool + (size_t)(slot * C + c) * hist;
    size_t idx = (size_t)s * C + c;
    float x_curr = load_elem(X, idx, x_dt);
    if (clear_x != 0u && x_dt == DTYPE_F32) {
        ((float*)X)[idx] = 0.0f;
    }
    float conv_out;

    if (kernel_size == 4u && w_dt == DTYPE_F32 && (((uint64_t)Weight & 15u) == 0u)) {
        float4 w = ((const float4*)Weight)[c];
        float p0 = p[0], p1 = p[1], p2 = p[2];
        float conv = p0 * w.x + p1 * w.y + p2 * w.z + x_curr * w.w;
        p[0] = p1;
        p[1] = p2;
        p[2] = x_curr;
        conv_out = (conv + x_curr) * 0.44721359549995793f;
    } else {
        uint32_t w_base = c * kernel_size;
        float conv = 0.0f;
        for (uint32_t i = 0u; i < hist; i++) {
            conv += p[i] * load_elem(Weight, w_base + i, w_dt);
        }
        conv += x_curr * load_elem(Weight, w_base + hist, w_dt);
        if (hist > 0u) {
            for (uint32_t i = 0u; i + 1u < hist; i++) p[i] = p[i + 1u];
            p[hist - 1u] = x_curr;
        }
        float res_scale = rsqrtf((float)kernel_size + 1.0f);
        conv_out = (conv + x_curr) * res_scale;
    }

    float r = (has_res_in != 0u) ? load_elem(ResidualIn, idx, res_in_dt) : ResidualF32[idx];
    float res = r + conv_out;
    ResidualF32[idx] = res;
    if (has_out_dt != 0u) {
        store_elem(OutDt, idx, out_dt, res);
    }
}

extern "C" __global__ void inkling2_sconv_static_add_residual_prefill_kernel(
    uint8_t* X,
    const uint8_t* Weight,
    float* ConvPool,
    const uint32_t* SeqSlots,
    const int* QueryStartLoc,
    const uint8_t* ResidualIn,
    float* ResidualF32,
    uint8_t* OutDt,
    uint32_t num_seqs,
    uint32_t C,
    uint32_t kernel_size,
    uint32_t has_res_in,
    uint32_t has_out_dt,
    uint32_t clear_x,
    int x_dt,
    int w_dt,
    int res_in_dt,
    int out_dt
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t s = blockIdx.y;
    if (s >= num_seqs || c >= C) return;

    uint32_t hist = (kernel_size > 0u) ? (kernel_size - 1u) : 0u;
    uint32_t slot = SeqSlots[s];
    float* p = ConvPool + (size_t)(slot * C + c) * hist;
    uint32_t w_base = c * kernel_size;
    float w_reg[8];
    for (uint32_t i = 0u; i < kernel_size && i < 8u; i++) {
        w_reg[i] = load_elem(Weight, w_base + i, w_dt);
    }
    float st[7];
    for (uint32_t i = 0u; i < hist && i < 7u; i++) {
        st[i] = p[i];
    }
    int t0 = QueryStartLoc[s];
    int t1 = QueryStartLoc[s + 1u];
    float res_scale = rsqrtf((float)kernel_size + 1.0f);

    for (int tok = t0; tok < t1; tok++) {
        size_t idx = (size_t)(uint32_t)tok * C + c;
        float x_curr = load_elem(X, idx, x_dt);
        if (clear_x != 0u && x_dt == DTYPE_F32) {
            ((float*)X)[idx] = 0.0f;
        }
        float conv = x_curr * w_reg[hist];
        for (uint32_t i = 0u; i < hist; i++) conv += st[i] * w_reg[i];
        if (hist > 0u) {
            for (uint32_t i = 0u; i + 1u < hist; i++) st[i] = st[i + 1u];
            st[hist - 1u] = x_curr;
        }
        float conv_out = (conv + x_curr) * res_scale;
        float r = (has_res_in != 0u) ? load_elem(ResidualIn, idx, res_in_dt) : ResidualF32[idx];
        float res = r + conv_out;
        ResidualF32[idx] = res;
        if (has_out_dt != 0u) {
            store_elem(OutDt, idx, out_dt, res);
        }
    }
    for (uint32_t i = 0u; i < hist && i < 7u; i++) {
        p[i] = st[i];
    }
}

extern "C" __global__ void inkling2_sconv_dynamic_decode_kernel(
    const uint8_t* X,
    const uint8_t* StaticW,
    const uint8_t* DynW,
    float* ConvPool,
    const uint32_t* SeqSlots,
    uint8_t* Out,
    uint32_t num_seqs,
    uint32_t C,
    uint32_t num_heads,
    uint32_t kernel_size,
    int x_dt,
    int sw_dt,
    int dw_dt,
    int out_dt
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t s = blockIdx.y;
    if (s >= num_seqs || c >= C) return;

    uint32_t head_dim = C / num_heads;
    uint32_t h = c / head_dim;
    uint32_t hist = (kernel_size > 0u) ? (kernel_size - 1u) : 0u;
    uint32_t slot = SeqSlots[s];
    float* p = ConvPool + (size_t)(slot * C + c) * hist;
    uint32_t dw_base = (s * num_heads + h) * kernel_size;
    float x_curr = load_elem(X, s * C + c, x_dt);

    float w0 = load_elem(StaticW, c, sw_dt) + load_elem(DynW, dw_base, dw_dt);
    float conv = x_curr * w0;
    for (uint32_t lag = 1u; lag < kernel_size; lag++) {
        float w_lag = load_elem(StaticW, lag * C + c, sw_dt) + load_elem(DynW, dw_base + lag, dw_dt);
        conv += p[hist - lag] * w_lag;
    }
    if (hist > 0u) {
        for (uint32_t i = 0u; i + 1u < hist; i++) p[i] = p[i + 1u];
        p[hist - 1u] = x_curr;
    }
    float res_scale = rsqrtf(2.0f * (float)kernel_size + 1.0f);
    store_elem(Out, s * C + c, out_dt, (conv + x_curr) * res_scale);
}

extern "C" __global__ void inkling2_sconv_dynamic_prefill_kernel(
    const uint8_t* X,
    const uint8_t* StaticW,
    const uint8_t* DynW,
    float* ConvPool,
    const uint32_t* SeqSlots,
    const int* QueryStartLoc,
    uint8_t* Out,
    uint32_t num_seqs,
    uint32_t C,
    uint32_t num_heads,
    uint32_t kernel_size,
    int x_dt,
    int sw_dt,
    int dw_dt,
    int out_dt
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t s = blockIdx.y;
    if (s >= num_seqs || c >= C) return;

    uint32_t head_dim = C / num_heads;
    uint32_t h = c / head_dim;
    uint32_t hist = (kernel_size > 0u) ? (kernel_size - 1u) : 0u;
    uint32_t slot = SeqSlots[s];
    float* p = ConvPool + (size_t)(slot * C + c) * hist;
    float sw_reg[8];
    for (uint32_t lag = 0u; lag < kernel_size && lag < 8u; lag++) {
        sw_reg[lag] = load_elem(StaticW, lag * C + c, sw_dt);
    }
    float st[7];
    for (uint32_t i = 0u; i < hist && i < 7u; i++) {
        st[i] = p[i];
    }
    int t0 = QueryStartLoc[s];
    int t1 = QueryStartLoc[s + 1u];
    float res_scale = rsqrtf(2.0f * (float)kernel_size + 1.0f);

    for (int tok = t0; tok < t1; tok++) {
        uint32_t dw_base = ((uint32_t)tok * num_heads + h) * kernel_size;
        float x_curr = load_elem(X, (uint32_t)tok * C + c, x_dt);
        float w0 = sw_reg[0] + load_elem(DynW, dw_base, dw_dt);
        float conv = x_curr * w0;
        for (uint32_t lag = 1u; lag < kernel_size; lag++) {
            float w_lag = sw_reg[lag] + load_elem(DynW, dw_base + lag, dw_dt);
            conv += st[hist - lag] * w_lag;
        }
        if (hist > 0u) {
            for (uint32_t i = 0u; i + 1u < hist; i++) st[i] = st[i + 1u];
            st[hist - 1u] = x_curr;
        }
        store_elem(Out, (uint32_t)tok * C + c, out_dt, (conv + x_curr) * res_scale);
    }
    for (uint32_t i = 0u; i < hist && i < 7u; i++) {
        p[i] = st[i];
    }
}

extern "C" __global__ void inkling2_attn_res_mix_kernel(
    const uint8_t* S0,
    const uint8_t* S1,
    const uint8_t* S2,
    const uint8_t* S3,
    const uint8_t* S4,
    const uint8_t* S5,
    uint32_t state_dts,
    uint32_t K,
    const uint8_t* Queries,
    uint32_t Q,
    uint8_t* Out,
    uint32_t T,
    uint32_t H,
    float eps,
    int q_dt,
    int out_dt
) {
    uint32_t ti = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (ti >= T || K == 0u || Q == 0u) return;

    const uint8_t* S[6] = { S0, S1, S2, S3, S4, S5 };
    __shared__ float s_inv[6];
    __shared__ float s_w[4][6];
    __shared__ float s_red[8];
    float scale = rsqrtf((float)H);
    size_t row_base = (size_t)ti * H;
    bool q_vec4 = (q_dt == DTYPE_F32) && ((H & 3u) == 0u) && (((uint64_t)Queries & 15u) == 0u);

    // Pass 1: compute norm_sq[s] and dot[qi][s] in a single read over each state S[s]
    for (uint32_t s = 0u; s < K; s++) {
        int sdt = (int)((state_dts >> (s * 4u)) & 0xFu);
        float sq = 0.0f;
        float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool s_vec4 = (sdt == DTYPE_F32) && q_vec4 && (((uint64_t)S[s] & 15u) == 0u);
        bool s_bf4 = (sdt == DTYPE_BF16) && q_vec4 && (((uint64_t)S[s] & 7u) == 0u);

        if (s_vec4) {
            uint32_t h4 = H >> 2;
            const float4* sp = (const float4*)((const float*)S[s] + row_base);
            for (uint32_t i = tid; i < h4; i += 256u) {
                float4 sv = sp[i];
                sq += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
                for (uint32_t qi = 0u; qi < Q; qi++) {
                    const float4* qp = (const float4*)((const float*)Queries + (size_t)qi * H);
                    float4 qv = qp[i];
                    dots[qi] += qv.x * sv.x + qv.y * sv.y + qv.z * sv.z + qv.w * sv.w;
                }
            }
        } else if (s_bf4) {
            uint32_t h4 = H >> 2;
            const uint2* sp = (const uint2*)((const uint16_t*)S[s] + row_base);
            for (uint32_t i = tid; i < h4; i += 256u) {
                uint2 raw = sp[i];
                float v0 = bf16_bits_to_f32((uint16_t)(raw.x & 0xFFFFu));
                float v1 = bf16_bits_to_f32((uint16_t)(raw.x >> 16));
                float v2 = bf16_bits_to_f32((uint16_t)(raw.y & 0xFFFFu));
                float v3 = bf16_bits_to_f32((uint16_t)(raw.y >> 16));
                sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                for (uint32_t qi = 0u; qi < Q; qi++) {
                    const float4* qp = (const float4*)((const float*)Queries + (size_t)qi * H);
                    float4 qv = qp[i];
                    dots[qi] += qv.x * v0 + qv.y * v1 + qv.z * v2 + qv.w * v3;
                }
            }
        } else {
            for (uint32_t h = tid; h < H; h += 256u) {
                float v = load_elem(S[s], row_base + h, sdt);
                sq += v * v;
                for (uint32_t qi = 0u; qi < Q; qi++) {
                    dots[qi] += load_elem(Queries, (size_t)qi * H + h, q_dt) * v;
                }
            }
        }

        float ws = warp_reduce_sum(sq);
        if ((tid & 31u) == 0u) s_red[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; w++) tot += s_red[w];
            s_inv[s] = rsqrtf(tot / (float)H + eps);
        }
        __syncthreads();
        float inv_s = s_inv[s];

        for (uint32_t qi = 0u; qi < Q; qi++) {
            float wd = warp_reduce_sum(dots[qi]);
            if ((tid & 31u) == 0u) s_red[tid >> 5] = wd;
            __syncthreads();
            if (tid == 0u) {
                float tot = 0.0f;
                for (int w = 0; w < 8; w++) tot += s_red[w];
                s_w[qi][s] = tot * inv_s * scale;
            }
            __syncthreads();
        }
    }

    if (tid < Q) {
        uint32_t qi = tid;
        float ml = -1e38f;
        for (uint32_t s = 0u; s < K; s++) ml = fmaxf(ml, s_w[qi][s]);
        float se = 0.0f;
        for (uint32_t s = 0u; s < K; s++) {
            float e = expf(s_w[qi][s] - ml);
            s_w[qi][s] = e;
            se += e;
        }
        float ie = 1.0f / se;
        for (uint32_t s = 0u; s < K; s++) s_w[qi][s] *= ie;
    }
    __syncthreads();

    // Pass 2: weighted mix into Out[qi, ti, h]
    for (uint32_t h = tid; h < H; h += 256u) {
        float u[6];
        for (uint32_t s = 0u; s < K; s++) {
            int sdt = (int)((state_dts >> (s * 4u)) & 0xFu);
            u[s] = load_elem(S[s], row_base + h, sdt) * s_inv[s];
        }
        for (uint32_t qi = 0u; qi < Q; qi++) {
            float acc = 0.0f;
            for (uint32_t s = 0u; s < K; s++) acc += s_w[qi][s] * u[s];
            store_elem(Out, ((size_t)qi * T + ti) * H + h, out_dt, acc);
        }
    }
}

extern "C" __global__ void inkling2_dual_rmsnorm_concat_kernel(
    const uint8_t* H_in,
    const uint8_t* M_in,
    uint8_t* OutCat,
    uint32_t T,
    uint32_t H,
    float eps,
    int h_dt,
    int m_dt,
    int out_dt
) {
    uint32_t ti = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (ti >= T) return;

    size_t row = (size_t)ti * H;
    size_t out_row = (size_t)ti * 2u * H;
    float h_sq = 0.0f;
    float m_sq = 0.0f;
    for (uint32_t c = tid; c < H; c += 256u) {
        float hv = load_elem(H_in, row + c, h_dt);
        float mv = load_elem(M_in, row + c, m_dt);
        h_sq += hv * hv;
        m_sq += mv * mv;
    }
    __shared__ float s_h[8], s_m[8];
    float wh = warp_reduce_sum(h_sq);
    float wm = warp_reduce_sum(m_sq);
    if ((tid & 31u) == 0u) {
        s_h[tid >> 5] = wh;
        s_m[tid >> 5] = wm;
    }
    __syncthreads();
    if (tid == 0u) {
        float th = 0.0f, tm = 0.0f;
        for (int w = 0; w < 8; w++) { th += s_h[w]; tm += s_m[w]; }
        s_h[0] = rsqrtf(th / (float)H + eps);
        s_m[0] = rsqrtf(tm / (float)H + eps);
    }
    __syncthreads();
    float ih = s_h[0], im = s_m[0];
    for (uint32_t c = tid; c < H; c += 256u) {
        store_elem(OutCat, out_row + c, out_dt, load_elem(H_in, row + c, h_dt) * ih);
        store_elem(OutCat, out_row + H + c, out_dt, load_elem(M_in, row + c, m_dt) * im);
    }
}

extern "C" __global__ void inkling2_fused_fg_message_gate_kernel(
    const uint8_t* H_in,
    const uint8_t* M_in,
    const uint8_t* Down,
    const uint8_t* ForgetW,
    const uint8_t* GainW,
    uint8_t* Out,
    uint32_t T,
    uint32_t H,
    uint32_t rank,
    int h_dt,
    int m_dt,
    int d_dt,
    int fw_dt,
    int gw_dt,
    int out_dt
) {
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t n = blockIdx.x * 4u + wid;
    uint32_t ti = blockIdx.y;
    if (ti >= T) return;

    __shared__ float s_down[256];
    for (uint32_t r = tid; r < rank; r += 128u) {
        s_down[r] = load_elem(Down, (size_t)ti * rank + r, d_dt);
    }
    __syncthreads();
    if (n >= H) return;

    size_t w_base = (size_t)n * rank;
    float fg = 0.0f, gn = 0.0f;
    if ((fw_dt == DTYPE_BF16 || fw_dt == DTYPE_F16) && gw_dt == fw_dt && (rank & 7u) == 0u
        && (((uint64_t)ForgetW & 15u) == 0u) && (((uint64_t)GainW & 15u) == 0u)) {
        const uint4* f4 = (const uint4*)(ForgetW + w_base * 2u);
        const uint4* g4 = (const uint4*)(GainW + w_base * 2u);
        const float4* d4 = (const float4*)s_down;
        uint32_t r8 = rank >> 3;
        bool is_bf16 = (fw_dt == DTYPE_BF16);
        for (uint32_t i = lane; i < r8; i += 32u) {
            uint4 fv = f4[i], gv = g4[i];
            float4 dv0 = d4[i * 2u], dv1 = d4[i * 2u + 1u];
            const uint16_t* fp = (const uint16_t*)&fv;
            const uint16_t* gp = (const uint16_t*)&gv;
            float d_arr[8] = { dv0.x, dv0.y, dv0.z, dv0.w, dv1.x, dv1.y, dv1.z, dv1.w };
            if (is_bf16) {
                for (int l = 0; l < 8; l++) {
                    fg += d_arr[l] * bf16_bits_to_f32(fp[l]);
                    gn += d_arr[l] * bf16_bits_to_f32(gp[l]);
                }
            } else {
                for (int l = 0; l < 8; l++) {
                    fg += d_arr[l] * f16_bits_to_f32(fp[l]);
                    gn += d_arr[l] * f16_bits_to_f32(gp[l]);
                }
            }
        }
    } else {
        for (uint32_t r = lane; r < rank; r += 32u) {
            float dv = s_down[r];
            fg += dv * load_elem(ForgetW, w_base + r, fw_dt);
            gn += dv * load_elem(GainW, w_base + r, gw_dt);
        }
    }
    fg = warp_reduce_sum(fg);
    gn = warp_reduce_sum(gn);
    if (lane == 0u) {
        size_t idx = (size_t)ti * H + n;
        float hv = load_elem(H_in, idx, h_dt);
        float mv = load_elem(M_in, idx, m_dt);
        store_elem(Out, idx, out_dt, (1.0f - tanhf(fg)) * hv + tanhf(gn) * mv);
    }
}

extern "C" __global__ void inkling2_message_gate_down_kernel(
    const uint8_t* __restrict__ Cat,
    const uint8_t* __restrict__ DownW,
    uint8_t* __restrict__ Out,
    uint32_t T,
    uint32_t K2,
    uint32_t rank,
    int cat_dt,
    int dw_dt,
    int out_dt
) {
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t e = blockIdx.x * 4u + wid;
    uint32_t ti = blockIdx.y;
    if (ti >= T || e >= rank) return;

    float dot = 0.0f;
    if (cat_dt == DTYPE_F32 && (dw_dt == DTYPE_BF16 || dw_dt == DTYPE_F16)
        && (K2 & 7u) == 0u && (((uint64_t)Cat & 15u) == 0u) && (((uint64_t)DownW & 15u) == 0u)) {
        const float4* c4 = (const float4*)(Cat + (size_t)ti * K2 * 4u);
        const uint4* w4 = (const uint4*)(DownW + (size_t)e * K2 * 2u);
        uint32_t k8 = K2 >> 3;
        bool is_bf16 = (dw_dt == DTYPE_BF16);
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint4 raw = w4[i];
            const uint16_t* wp = (const uint16_t*)&raw;
            float4 a0 = c4[i * 2u];
            float4 a1 = c4[i * 2u + 1u];
            if (is_bf16) {
                dot += a0.x * bf16_bits_to_f32(wp[0]) + a0.y * bf16_bits_to_f32(wp[1])
                     + a0.z * bf16_bits_to_f32(wp[2]) + a0.w * bf16_bits_to_f32(wp[3])
                     + a1.x * bf16_bits_to_f32(wp[4]) + a1.y * bf16_bits_to_f32(wp[5])
                     + a1.z * bf16_bits_to_f32(wp[6]) + a1.w * bf16_bits_to_f32(wp[7]);
            } else {
                dot += a0.x * f16_bits_to_f32(wp[0]) + a0.y * f16_bits_to_f32(wp[1])
                     + a0.z * f16_bits_to_f32(wp[2]) + a0.w * f16_bits_to_f32(wp[3])
                     + a1.x * f16_bits_to_f32(wp[4]) + a1.y * f16_bits_to_f32(wp[5])
                     + a1.z * f16_bits_to_f32(wp[6]) + a1.w * f16_bits_to_f32(wp[7]);
            }
        }
    } else {
        size_t c_base = (size_t)ti * K2;
        size_t w_base = (size_t)e * K2;
        for (uint32_t c = lane; c < K2; c += 32u) {
            dot += load_elem(Cat, c_base + c, cat_dt) * load_elem(DownW, w_base + c, dw_dt);
        }
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0u) store_elem(Out, (size_t)ti * rank + e, out_dt, dot);
}

extern "C" __global__ void inkling2_dual_rmsnorm_concat_3_kernel(
    const uint8_t* H0,
    const uint8_t* H1,
    const uint8_t* H2,
    const uint8_t* M0,
    const uint8_t* M1,
    const uint8_t* M2,
    uint8_t* OutCat,
    uint32_t T,
    uint32_t H,
    float eps,
    int h_dt,
    int m_dt,
    int out_dt
) {
    uint32_t ti = blockIdx.x;
    uint32_t g = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (ti >= T || g >= 3u) return;

    const uint8_t* H_in = (g == 0u) ? H0 : ((g == 1u) ? H1 : H2);
    const uint8_t* M_in = (g == 0u) ? M0 : ((g == 1u) ? M1 : M2);
    size_t row = (size_t)ti * H;
    size_t out_row = ((size_t)g * T + ti) * (2u * H);

    float h_sq = 0.0f;
    float m_sq = 0.0f;
    bool vec_f32 = (h_dt == DTYPE_F32 && m_dt == DTYPE_F32 && out_dt == DTYPE_F32 && ((H & 3u) == 0u));
    if (vec_f32) {
        uint32_t h4 = H >> 2;
        const float4* hf = (const float4*)(H_in + row * 4u);
        const float4* mf = (const float4*)(M_in + row * 4u);
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 hv = hf[i];
            float4 mv = mf[i];
            h_sq += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
            m_sq += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
        }
    } else {
        for (uint32_t c = tid; c < H; c += 256u) {
            float hv = load_elem(H_in, row + c, h_dt);
            float mv = load_elem(M_in, row + c, m_dt);
            h_sq += hv * hv;
            m_sq += mv * mv;
        }
    }
    __shared__ float s_h[8], s_m[8];
    float wh = warp_reduce_sum(h_sq);
    float wm = warp_reduce_sum(m_sq);
    if ((tid & 31u) == 0u) {
        s_h[tid >> 5] = wh;
        s_m[tid >> 5] = wm;
    }
    __syncthreads();
    if (tid == 0u) {
        float th = 0.0f, tm = 0.0f;
        for (int w = 0; w < 8; w++) { th += s_h[w]; tm += s_m[w]; }
        s_h[0] = rsqrtf(th / (float)H + eps);
        s_m[0] = rsqrtf(tm / (float)H + eps);
    }
    __syncthreads();
    float ih = s_h[0], im = s_m[0];
    if (vec_f32) {
        uint32_t h4 = H >> 2;
        const float4* hf = (const float4*)(H_in + row * 4u);
        const float4* mf = (const float4*)(M_in + row * 4u);
        float4* oh = (float4*)(OutCat + out_row * 4u);
        float4* om = (float4*)(OutCat + (out_row + H) * 4u);
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 hv = hf[i];
            float4 mv = mf[i];
            oh[i] = make_float4(hv.x * ih, hv.y * ih, hv.z * ih, hv.w * ih);
            om[i] = make_float4(mv.x * im, mv.y * im, mv.z * im, mv.w * im);
        }
    } else {
        for (uint32_t c = tid; c < H; c += 256u) {
            store_elem(OutCat, out_row + c, out_dt, load_elem(H_in, row + c, h_dt) * ih);
            store_elem(OutCat, out_row + H + c, out_dt, load_elem(M_in, row + c, m_dt) * im);
        }
    }
}

extern "C" __global__ void inkling2_message_gate_down_3_kernel(
    const uint8_t* __restrict__ Cat,
    const uint8_t* __restrict__ Dw0,
    const uint8_t* __restrict__ Dw1,
    const uint8_t* __restrict__ Dw2,
    uint8_t* __restrict__ OutDown,
    uint32_t T,
    uint32_t K2,
    uint32_t rank,
    int cat_dt,
    int dw_dt,
    int out_dt
) {
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t e = blockIdx.x * 4u + wid;
    uint32_t ti = blockIdx.y;
    uint32_t g = blockIdx.z;
    if (ti >= T || e >= rank || g >= 3u) return;

    const uint8_t* DownW = (g == 0u) ? Dw0 : ((g == 1u) ? Dw1 : Dw2);
    size_t cat_tok = (size_t)g * T + ti;
    float dot = 0.0f;
    if (cat_dt == DTYPE_F32 && (dw_dt == DTYPE_BF16 || dw_dt == DTYPE_F16)
        && (K2 & 7u) == 0u && (((uint64_t)Cat & 15u) == 0u) && (((uint64_t)DownW & 15u) == 0u)) {
        const float4* c4 = (const float4*)(Cat + cat_tok * K2 * 4u);
        const uint4* w4 = (const uint4*)(DownW + (size_t)e * K2 * 2u);
        uint32_t k8 = K2 >> 3;
        bool is_bf16 = (dw_dt == DTYPE_BF16);
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint4 raw = w4[i];
            const uint16_t* wp = (const uint16_t*)&raw;
            float4 a0 = c4[i * 2u];
            float4 a1 = c4[i * 2u + 1u];
            if (is_bf16) {
                dot += a0.x * bf16_bits_to_f32(wp[0]) + a0.y * bf16_bits_to_f32(wp[1])
                     + a0.z * bf16_bits_to_f32(wp[2]) + a0.w * bf16_bits_to_f32(wp[3])
                     + a1.x * bf16_bits_to_f32(wp[4]) + a1.y * bf16_bits_to_f32(wp[5])
                     + a1.z * bf16_bits_to_f32(wp[6]) + a1.w * bf16_bits_to_f32(wp[7]);
            } else {
                dot += a0.x * f16_bits_to_f32(wp[0]) + a0.y * f16_bits_to_f32(wp[1])
                     + a0.z * f16_bits_to_f32(wp[2]) + a0.w * f16_bits_to_f32(wp[3])
                     + a1.x * f16_bits_to_f32(wp[4]) + a1.y * f16_bits_to_f32(wp[5])
                     + a1.z * f16_bits_to_f32(wp[6]) + a1.w * f16_bits_to_f32(wp[7]);
            }
        }
    } else {
        size_t c_base = cat_tok * K2;
        size_t w_base = (size_t)e * K2;
        for (uint32_t c = lane; c < K2; c += 32u) {
            dot += load_elem(Cat, c_base + c, cat_dt) * load_elem(DownW, w_base + c, dw_dt);
        }
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0u) store_elem(OutDown, cat_tok * rank + e, out_dt, dot);
}

extern "C" __global__ void inkling2_fused_fg_message_gate_3_kernel(
    const uint8_t* H0,
    const uint8_t* H1,
    const uint8_t* H2,
    const uint8_t* M0,
    const uint8_t* M1,
    const uint8_t* M2,
    const uint8_t* Down,
    const uint8_t* Fw0,
    const uint8_t* Fw1,
    const uint8_t* Fw2,
    const uint8_t* Gw0,
    const uint8_t* Gw1,
    const uint8_t* Gw2,
    uint8_t* Out0,
    uint8_t* Out1,
    uint8_t* Out2,
    uint32_t T,
    uint32_t H,
    uint32_t rank,
    int h_dt,
    int m_dt,
    int d_dt,
    int fw_dt,
    int gw_dt,
    int out_dt
) {
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t n = blockIdx.x * 4u + wid;
    uint32_t ti = blockIdx.y;
    uint32_t g = blockIdx.z;
    if (ti >= T || g >= 3u) return;

    __shared__ float s_down[256];
    size_t down_row = ((size_t)g * T + ti) * rank;
    for (uint32_t r = tid; r < rank; r += 128u) {
        s_down[r] = load_elem(Down, down_row + r, d_dt);
    }
    __syncthreads();
    if (n >= H) return;

    const uint8_t* H_in = (g == 0u) ? H0 : ((g == 1u) ? H1 : H2);
    const uint8_t* M_in = (g == 0u) ? M0 : ((g == 1u) ? M1 : M2);
    const uint8_t* ForgetW = (g == 0u) ? Fw0 : ((g == 1u) ? Fw1 : Fw2);
    const uint8_t* GainW = (g == 0u) ? Gw0 : ((g == 1u) ? Gw1 : Gw2);
    uint8_t* Out = (g == 0u) ? Out0 : ((g == 1u) ? Out1 : Out2);

    size_t w_base = (size_t)n * rank;
    float fg = 0.0f, gn = 0.0f;
    if ((fw_dt == DTYPE_BF16 || fw_dt == DTYPE_F16) && gw_dt == fw_dt && (rank & 7u) == 0u
        && (((uint64_t)ForgetW & 15u) == 0u) && (((uint64_t)GainW & 15u) == 0u)) {
        const uint4* f4 = (const uint4*)(ForgetW + w_base * 2u);
        const uint4* g4 = (const uint4*)(GainW + w_base * 2u);
        const float4* d4 = (const float4*)s_down;
        uint32_t r8 = rank >> 3;
        bool is_bf16 = (fw_dt == DTYPE_BF16);
        for (uint32_t i = lane; i < r8; i += 32u) {
            uint4 fv = f4[i], gv = g4[i];
            float4 dv0 = d4[i * 2u], dv1 = d4[i * 2u + 1u];
            const uint16_t* fp = (const uint16_t*)&fv;
            const uint16_t* gp = (const uint16_t*)&gv;
            float d_arr[8] = { dv0.x, dv0.y, dv0.z, dv0.w, dv1.x, dv1.y, dv1.z, dv1.w };
            if (is_bf16) {
                for (int l = 0; l < 8; l++) {
                    fg += d_arr[l] * bf16_bits_to_f32(fp[l]);
                    gn += d_arr[l] * bf16_bits_to_f32(gp[l]);
                }
            } else {
                for (int l = 0; l < 8; l++) {
                    fg += d_arr[l] * f16_bits_to_f32(fp[l]);
                    gn += d_arr[l] * f16_bits_to_f32(gp[l]);
                }
            }
        }
    } else {
        for (uint32_t r = lane; r < rank; r += 32u) {
            float dv = s_down[r];
            fg += dv * load_elem(ForgetW, w_base + r, fw_dt);
            gn += dv * load_elem(GainW, w_base + r, gw_dt);
        }
    }
    fg = warp_reduce_sum(fg);
    gn = warp_reduce_sum(gn);
    if (lane == 0u) {
        size_t idx = (size_t)ti * H + n;
        float hv = load_elem(H_in, idx, h_dt);
        float mv = load_elem(M_in, idx, m_dt);
        store_elem(Out, idx, out_dt, (1.0f - tanhf(fg)) * hv + tanhf(gn) * mv);
    }
}

extern "C" __global__ void inkling2_rmsnorm_3_kernel(
    const uint8_t* X0,
    const uint8_t* X1,
    const uint8_t* X2,
    const uint8_t* W0,
    const uint8_t* W1,
    const uint8_t* W2,
    uint8_t* Out0,
    uint8_t* Out1,
    uint8_t* Out2,
    uint32_t T,
    uint32_t H,
    float eps,
    float offset,
    int x_dt,
    int w_dt,
    int out_dt
) {
    uint32_t ti = blockIdx.x;
    uint32_t g = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (ti >= T || g >= 3u) return;

    const uint8_t* X = (g == 0u) ? X0 : ((g == 1u) ? X1 : X2);
    const uint8_t* W = (g == 0u) ? W0 : ((g == 1u) ? W1 : W2);
    uint8_t* Out = (g == 0u) ? Out0 : ((g == 1u) ? Out1 : Out2);
    size_t row = (size_t)ti * H;

    float sq = 0.0f;
    if (x_dt == DTYPE_F32 && (H & 3u) == 0u) {
        const float4* xf = (const float4*)(X + row * 4u);
        uint32_t h4 = H >> 2;
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 v = xf[i];
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (uint32_t c = tid; c < H; c += 256u) {
            float v = load_elem(X, row + c, x_dt);
            sq += v * v;
        }
    }
    __shared__ float s_sq[8];
    float w_sq = warp_reduce_sum(sq);
    if ((tid & 31u) == 0u) s_sq[tid >> 5] = w_sq;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += s_sq[w];
        s_sq[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float rms = s_sq[0];
    for (uint32_t c = tid; c < H; c += 256u) {
        float xv = load_elem(X, row + c, x_dt);
        float wv = load_elem(W, c, w_dt) + offset;
        store_elem(Out, row + c, out_dt, (xv * rms) * wv);
    }
}

extern "C" __global__ void inkling2_split_qgrs_l2_clip_kernel(
    const uint8_t* QGRS,
    const uint8_t* QScale,
    const uint8_t* RelScale,
    const int* Positions,
    uint8_t* QOut,
    uint8_t* GateOut,
    uint8_t* RelOut,
    uint8_t* SinkOut,
    uint32_t T,
    uint32_t H,
    uint32_t D,
    uint32_t d_rel,
    uint32_t has_pos,
    float qk_thresh,
    float rel_thresh,
    float log_alpha,
    float log_n_floor,
    int in_dt,
    int qs_dt,
    int rs_dt,
    int qo_dt,
    int go_dt,
    int ro_dt,
    int so_dt
) {
    uint32_t hi = blockIdx.x;
    uint32_t ti = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (ti >= T || hi >= H) return;

    uint32_t q_dim = H * D;
    uint32_t r_dim = H * d_rel;
    size_t src_row = (size_t)ti * (2u * q_dim + r_dim + H);

    float log_tau = 1.0f;
    if (has_pos != 0u) {
        float p = (float)Positions[ti];
        float ratio = fmaxf((p + 1.0f) / log_n_floor, 1.0f);
        log_tau = 1.0f + log_alpha * logf(ratio);
    }

    size_t q_off = (size_t)ti * q_dim + hi * D;
    float q_sq = 0.0f;
    float q_vals[8];
    for (uint32_t i = 0u; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        if (d < D) {
            float v = load_elem(QGRS, src_row + hi * D + d, in_dt) * load_elem(QScale, hi * D + d, qs_dt);
            q_vals[i] = v;
            q_sq += v * v;
            store_elem(GateOut, q_off + d, go_dt, load_elem(QGRS, src_row + q_dim + hi * D + d, in_dt));
        } else {
            q_vals[i] = 0.0f;
        }
    }
    float q_clip = fminf(1.0f, qk_thresh / (sqrtf(warp_allreduce_sum(q_sq)) + 1e-6f)) * log_tau;
    for (uint32_t i = 0u; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        if (d < D) {
            store_elem(QOut, q_off + d, qo_dt, q_vals[i] * q_clip);
        }
    }

    float r_sq = 0.0f;
    float r_val = 0.0f;
    if (lane < d_rel) {
        r_val = load_elem(QGRS, src_row + 2u * q_dim + hi * d_rel + lane, in_dt)
              * load_elem(RelScale, hi * d_rel + lane, rs_dt);
        r_sq = r_val * r_val;
    }
    float r_clip = fminf(1.0f, rel_thresh / (sqrtf(warp_allreduce_sum(r_sq)) + 1e-6f)) * log_tau;
    if (lane < d_rel) {
        store_elem(RelOut, (size_t)ti * r_dim + hi * d_rel + lane, ro_dt, r_val * r_clip);
    }
    if (lane == 0u) {
        store_elem(SinkOut, (size_t)ti * H + hi, so_dt, load_elem(QGRS, src_row + 2u * q_dim + r_dim + hi, in_dt));
    }
}

extern "C" __global__ void split_qgate_kv_kernel(
    const uint8_t* Fused,
    uint8_t* QOut,
    uint8_t* GateOut,
    uint8_t* KOut,
    uint8_t* VOut,
    uint32_t T,
    uint32_t q_dim,
    uint32_t head_dim,
    uint32_t kv_dim,
    uint32_t has_kv,
    int in_dt,
    int q_dt,
    int g_dt,
    int k_dt,
    int v_dt
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t per_tok = q_dim + (has_kv ? kv_dim : 0u);
    if (idx >= T * per_tok) return;
    uint32_t ti = idx / per_tok;
    uint32_t c = idx % per_tok;
    uint32_t total_cols = 2u * q_dim + (has_kv ? 2u * kv_dim : 0u);
    size_t src_row = (size_t)ti * total_cols;
    if (c < q_dim) {
        uint32_t hd = (head_dim > 0u) ? head_dim : 1u;
        uint32_t h = c / hd;
        uint32_t d = c - h * hd;
        size_t q_base = src_row + (size_t)h * 2u * hd;
        store_elem(QOut, (size_t)ti * q_dim + c, q_dt, load_elem(Fused, q_base + d, in_dt));
        store_elem(GateOut, (size_t)ti * q_dim + c, g_dt, load_elem(Fused, q_base + hd + d, in_dt));
    } else {
        uint32_t kc = c - q_dim;
        store_elem(KOut, (size_t)ti * kv_dim + kc, k_dt, load_elem(Fused, src_row + 2u * q_dim + kc, in_dt));
        store_elem(VOut, (size_t)ti * kv_dim + kc, v_dt, load_elem(Fused, src_row + 2u * q_dim + kv_dim + kc, in_dt));
    }
}

extern "C" __global__ void inkling2_message_gate_kernel(
    const uint8_t* Hidden,
    const uint8_t* Message,
    const uint8_t* ForgetPre,
    const uint8_t* GainPre,
    uint8_t* Out,
    uint32_t N,
    int h_dt,
    int m_dt,
    int f_dt,
    int g_dt,
    int out_dt
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float hv = load_elem(Hidden, i, h_dt);
    float mv = load_elem(Message, i, m_dt);
    float fg = tanhf(load_elem(ForgetPre, i, f_dt));
    float mg = tanhf(load_elem(GainPre, i, g_dt));
    store_elem(Out, i, out_dt, (1.0f - fg) * hv + mg * mv);
}

extern "C" __global__ void inkling2_sigmoid_mul_kernel(
    const uint8_t* A,
    const uint8_t* Gate,
    uint8_t* Out,
    uint32_t N,
    int a_dt,
    int g_dt,
    int out_dt
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float av = load_elem(A, i, a_dt);
    float gv = load_elem(Gate, i, g_dt);
    float sig = 1.0f / (1.0f + expf(-gv));
    store_elem(Out, i, out_dt, av * sig);
}

extern "C" __global__ void softcap_inplace_kernel(
    uint8_t* X,
    uint32_t N,
    float cap,
    int x_dt
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float v = load_elem(X, i, x_dt);
    store_elem(X, i, x_dt, cap * tanhf(v / cap));
}

// High-speed 4-warp vectorized Inkling-2 PagedAttention decode for head_dim=128, d_rel=16.
extern "C" __global__ void inkling2_paged_attention_decode_d128_vec(
    const uint8_t* Q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const int* context_lens,
    const uint8_t* RelStates,
    const float* RelProjT,
    const uint8_t* Sinks,
    const uint8_t* Gate,
    uint8_t* Out,
    uint32_t num_seqs,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t block_size,
    uint32_t max_num_blocks,
    uint32_t sliding_window,
    uint32_t rel_extent,
    uint32_t has_gate,
    float scale,
    float k_scale,
    float v_scale,
    int q_dtype,
    int kv_dtype,
    int r_dtype,
    int sk_dtype,
    int gate_dtype,
    int out_dtype
) {
    uint32_t qh = blockIdx.x;
    uint32_t seq = blockIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    if (qh >= num_q_heads || seq >= num_seqs) return;

    const uint32_t head_dim = 128u;
    const uint32_t group_lanes = 16u;
    const uint32_t tokens_per_step = 2u;
    uint32_t sub_id = lane >> 4;
    uint32_t sub_lane = lane & 15u;
    uint32_t d_base = sub_lane * 8u;
    uint32_t sub_mask = (sub_id == 0u) ? 0x0000FFFFu : 0xFFFF0000u;
    size_t elem_bytes = (kv_dtype == DTYPE_F8E4M3) ? 1u : 2u;

    uint32_t gqa = num_q_heads / num_kv_heads;
    uint32_t kvh = qh / gqa;
    int raw_ctx = context_lens[seq];
    uint32_t ctx_len = raw_ctx > 0 ? (uint32_t)raw_ctx : 0u;
    uint32_t q_pos = (ctx_len > 0u) ? (ctx_len - 1u) : 0u;
    uint32_t kv_start = (sliding_window > 0u && ctx_len > sliding_window) ? (ctx_len - sliding_window) : 0u;

    uint32_t q_base = (seq * num_q_heads + qh) * head_dim + d_base;
    float q_reg[8];
    float acc[8];
    if ((q_dtype == DTYPE_BF16 || q_dtype == DTYPE_F16 || q_dtype == DTYPE_F8E4M3)
        && (((uint64_t)Q & 15u) == 0u)) {
        size_t q_eb = (q_dtype == DTYPE_F8E4M3) ? 1u : 2u;
        ink2_load_vec8(Q + (size_t)q_base * q_eb, q_dtype, q_reg);
        for (uint32_t i = 0u; i < 8u; i++) acc[i] = 0.0f;
    } else {
        for (uint32_t i = 0u; i < 8u; i++) {
            q_reg[i] = load_elem(Q, q_base + i, q_dtype);
            acc[i] = 0.0f;
        }
    }

    float r_reg = load_elem(RelStates, (seq * num_q_heads + qh) * 16u + sub_lane, r_dtype);
    float sink_logit = load_elem(Sinks, seq * num_q_heads + qh, sk_dtype);

    float max_logit = (wid == 0u && sub_id == 0u) ? sink_logit : -1e38f;
    float exp_sum = (wid == 0u && sub_id == 0u) ? 1.0f : 0.0f;

    const int* seq_bt = block_tables + seq * max_num_blocks;
    uint32_t step_stride = 4u * tokens_per_step;

    for (uint32_t kv_base = kv_start + wid * tokens_per_step; kv_base < ctx_len; kv_base += step_stride) {
        uint32_t kv_pos = kv_base + sub_id;
        if (kv_pos < ctx_len) {
            uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
            uint32_t blk_off = kv_pos % block_size;
            size_t kv_off = ((size_t)((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim + d_base) * elem_bytes;

            float k_vec[8];
            ink2_load_vec8(k_cache + kv_off, kv_dtype, k_vec);
            float pd = 0.0f;
            for (uint32_t i = 0u; i < 8u; i++) pd += q_reg[i] * k_vec[i];
            uint32_t dist = q_pos - kv_pos;
            float pr = (dist < rel_extent) ? (r_reg * RelProjT[dist * 16u + sub_lane]) : 0.0f;
            for (uint32_t off = 8u; off > 0u; off >>= 1) {
                pd += __shfl_xor_sync(sub_mask, pd, off);
                pr += __shfl_xor_sync(sub_mask, pr, off);
            }
            float logit = pd * scale * k_scale + pr;

            float new_max = fmaxf(max_logit, logit);
            float resc = (max_logit > -1e37f) ? expf(max_logit - new_max) : 0.0f;
            float prob = expf(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            max_logit = new_max;

            float v_vec[8];
            ink2_load_vec8(v_cache + kv_off, kv_dtype, v_vec);
            float pv = prob * v_scale;
            for (uint32_t i = 0u; i < 8u; i++) acc[i] = acc[i] * resc + pv * v_vec[i];
        }
    }
    __syncwarp();

    {
        float peer_max = __shfl_xor_sync(0xFFFFFFFFu, max_logit, group_lanes);
        float peer_sum = __shfl_xor_sync(0xFFFFFFFFu, exp_sum, group_lanes);
        float new_max = fmaxf(max_logit, peer_max);
        float w0 = (max_logit > -1e37f) ? expf(max_logit - new_max) : 0.0f;
        float w1 = (peer_max > -1e37f) ? expf(peer_max - new_max) : 0.0f;
        exp_sum = exp_sum * w0 + peer_sum * w1;
        max_logit = new_max;
        for (uint32_t i = 0u; i < 8u; i++) {
            float peer_acc = __shfl_xor_sync(0xFFFFFFFFu, acc[i], group_lanes);
            acc[i] = acc[i] * w0 + peer_acc * w1;
        }
    }

    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_acc[4][128];
    if (lane == 0u) {
        s_max[wid] = max_logit;
        s_sum[wid] = exp_sum;
    }
    if (lane < group_lanes) {
        for (uint32_t i = 0u; i < 8u; i++) {
            s_acc[wid][d_base + i] = acc[i];
        }
    }
    __syncthreads();

    if (wid == 0u && lane < group_lanes) {
        float g_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        float w0 = (s_max[0] > -1e37f) ? expf(s_max[0] - g_max) : 0.0f;
        float w1 = (s_max[1] > -1e37f) ? expf(s_max[1] - g_max) : 0.0f;
        float w2 = (s_max[2] > -1e37f) ? expf(s_max[2] - g_max) : 0.0f;
        float w3 = (s_max[3] > -1e37f) ? expf(s_max[3] - g_max) : 0.0f;
        float g_sum = s_sum[0] * w0 + s_sum[1] * w1 + s_sum[2] * w2 + s_sum[3] * w3;
        float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        for (uint32_t i = 0u; i < 8u; i++) {
            uint32_t d = d_base + i;
            float v = (s_acc[0][d] * w0 + s_acc[1][d] * w1 + s_acc[2][d] * w2 + s_acc[3][d] * w3) * inv;
            if (has_gate != 0u) {
                float gv = load_elem(Gate, q_base + i, gate_dtype);
                v *= 1.0f / (1.0f + expf(-gv));
            }
            store_elem(Out, q_base + i, out_dtype, v);
        }
    }
}

// Generic scalar Inkling-2 PagedAttention decode fallback for any head_dim / d_rel / dtype.
extern "C" __global__ void inkling2_paged_attention_decode_generic(
    const uint8_t* Q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const int* context_lens,
    const uint8_t* RelStates,
    const float* RelProjT,
    const uint8_t* Sinks,
    const uint8_t* Gate,
    uint8_t* Out,
    uint32_t num_seqs,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t max_num_blocks,
    uint32_t sliding_window,
    uint32_t d_rel,
    uint32_t rel_extent,
    uint32_t has_gate,
    float scale,
    float k_scale,
    float v_scale,
    int q_dtype,
    int kv_dtype,
    int r_dtype,
    int sk_dtype,
    int gate_dtype,
    int out_dtype
) {
    uint32_t qh = blockIdx.x;
    uint32_t seq = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (qh >= num_q_heads || seq >= num_seqs) return;

    uint32_t gqa = num_q_heads / num_kv_heads;
    uint32_t kvh = qh / gqa;
    int raw_ctx = context_lens[seq];
    uint32_t ctx_len = raw_ctx > 0 ? (uint32_t)raw_ctx : 0u;
    uint32_t q_pos = (ctx_len > 0u) ? (ctx_len - 1u) : 0u;
    uint32_t kv_start = (sliding_window > 0u && ctx_len > sliding_window) ? (ctx_len - sliding_window) : 0u;

    float q_reg[16];
    float acc[16];
    uint32_t q_base = (seq * num_q_heads + qh) * head_dim;
    for (uint32_t i = 0u; i < 16u; i++) {
        uint32_t d = lane + i * 32u;
        q_reg[i] = (d < head_dim) ? load_elem(Q, q_base + d, q_dtype) : 0.0f;
        acc[i] = 0.0f;
    }
    uint32_t r_base = (seq * num_q_heads + qh) * d_rel;
    float r_reg = (lane < d_rel) ? load_elem(RelStates, r_base + lane, r_dtype) : 0.0f;
    float max_logit = load_elem(Sinks, seq * num_q_heads + qh, sk_dtype);
    float exp_sum = 1.0f;
    const int* seq_bt = block_tables + seq * max_num_blocks;

    for (uint32_t kv_pos = kv_start; kv_pos < ctx_len; kv_pos++) {
        uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
        uint32_t blk_off = kv_pos % block_size;
        uint32_t kv_base = ((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim;
        float pd = 0.0f;
        for (uint32_t i = 0u; i < 16u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) pd += q_reg[i] * load_elem(k_cache, kv_base + d, kv_dtype);
        }
        uint32_t dist = q_pos - kv_pos;
        float pr = (dist < rel_extent && lane < d_rel) ? (r_reg * RelProjT[dist * d_rel + lane]) : 0.0f;
        float dot = warp_allreduce_sum(pd);
        float rel_bias = warp_allreduce_sum(pr);
        float logit = dot * scale * k_scale + rel_bias;

        float nm = fmaxf(max_logit, logit);
        float resc = expf(max_logit - nm);
        float prob = expf(logit - nm);
        exp_sum = exp_sum * resc + prob;
        for (uint32_t i = 0u; i < 16u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) acc[i] = acc[i] * resc + prob * (load_elem(v_cache, kv_base + d, kv_dtype) * v_scale);
        }
        max_logit = nm;
    }

    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    for (uint32_t i = 0u; i < 16u; i++) {
        uint32_t d = lane + i * 32u;
        if (d < head_dim) {
            float v = acc[i] * inv;
            if (has_gate != 0u) {
                float gv = load_elem(Gate, q_base + d, gate_dtype);
                v *= 1.0f / (1.0f + expf(-gv));
            }
            store_elem(Out, q_base + d, out_dtype, v);
        }
    }
}

extern "C" __global__ void inkling2_paged_attention_prefill_kernel(
    const uint8_t* Q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const uint32_t* tok_seq_pos,
    const uint8_t* RelStates,
    const float* RelProjT,
    const uint8_t* Sinks,
    const uint8_t* Gate,
    uint8_t* Out,
    uint32_t total_q,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t max_num_blocks,
    uint32_t sliding_window,
    uint32_t d_rel,
    uint32_t rel_extent,
    uint32_t has_gate,
    float scale,
    float k_scale,
    float v_scale,
    int q_dtype,
    int kv_dtype,
    int r_dtype,
    int sk_dtype,
    int gate_dtype,
    int out_dtype
) {
    uint32_t qh = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (qh >= num_q_heads || tok >= total_q) return;

    uint32_t seq = tok_seq_pos[tok * 2u];
    uint32_t q_pos = tok_seq_pos[tok * 2u + 1u];
    uint32_t kv_end = q_pos + 1u;
    uint32_t kv_start = (sliding_window > 0u && kv_end > sliding_window) ? (kv_end - sliding_window) : 0u;

    uint32_t gqa = num_q_heads / num_kv_heads;
    uint32_t kvh = qh / gqa;
    uint32_t q_base = (tok * num_q_heads + qh) * head_dim;

    float q_reg[16];
    float acc[16];
    for (uint32_t i = 0u; i < 16u; i++) {
        uint32_t d = lane + i * 32u;
        q_reg[i] = (d < head_dim) ? load_elem(Q, q_base + d, q_dtype) : 0.0f;
        acc[i] = 0.0f;
    }

    uint32_t r_base = (tok * num_q_heads + qh) * d_rel;
    float r_reg = (lane < d_rel) ? load_elem(RelStates, r_base + lane, r_dtype) : 0.0f;
    float max_logit = load_elem(Sinks, tok * num_q_heads + qh, sk_dtype);
    float exp_sum = 1.0f;
    const int* seq_bt = block_tables + seq * max_num_blocks;

    for (uint32_t kv_pos = kv_start; kv_pos < kv_end; kv_pos++) {
        uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
        uint32_t blk_off = kv_pos % block_size;
        uint32_t kv_base = ((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim;

        float pd = 0.0f;
        for (uint32_t i = 0u; i < 16u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) pd += q_reg[i] * load_elem(k_cache, kv_base + d, kv_dtype);
        }
        uint32_t dist = q_pos - kv_pos;
        float pr = (dist < rel_extent && lane < d_rel) ? (r_reg * RelProjT[dist * d_rel + lane]) : 0.0f;
        float dot = warp_allreduce_sum(pd);
        float rel_bias = warp_allreduce_sum(pr);
        float logit = dot * scale * k_scale + rel_bias;

        float nm = fmaxf(max_logit, logit);
        float resc = expf(max_logit - nm);
        float prob = expf(logit - nm);
        exp_sum = exp_sum * resc + prob;
        for (uint32_t i = 0u; i < 16u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) acc[i] = acc[i] * resc + prob * (load_elem(v_cache, kv_base + d, kv_dtype) * v_scale);
        }
        max_logit = nm;
    }

    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    for (uint32_t i = 0u; i < 16u; i++) {
        uint32_t d = lane + i * 32u;
        if (d < head_dim) {
            float v = acc[i] * inv;
            if (has_gate != 0u) {
                float gv = load_elem(Gate, q_base + d, gate_dtype);
                v *= 1.0f / (1.0f + expf(-gv));
            }
            store_elem(Out, q_base + d, out_dtype, v);
        }
    }
}

// High-speed 4-warp vectorized Inkling-2 PagedAttention prefill for head_dim=128, d_rel=16.
extern "C" __global__ void inkling2_paged_attention_prefill_d128_vec(
    const uint8_t* Q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const uint32_t* tok_seq_pos,
    const uint8_t* RelStates,
    const float* RelProjT,
    const uint8_t* Sinks,
    const uint8_t* Gate,
    uint8_t* Out,
    uint32_t total_q,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t block_size,
    uint32_t max_num_blocks,
    uint32_t sliding_window,
    uint32_t rel_extent,
    uint32_t has_gate,
    float scale,
    float k_scale,
    float v_scale,
    int q_dtype,
    int kv_dtype,
    int r_dtype,
    int sk_dtype,
    int gate_dtype,
    int out_dtype
) {
    uint32_t qh = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    if (qh >= num_q_heads || tok >= total_q) return;

    const uint32_t head_dim = 128u;
    const uint32_t group_lanes = 16u;
    const uint32_t tokens_per_step = 2u;
    uint32_t sub_id = lane >> 4;
    uint32_t sub_lane = lane & 15u;
    uint32_t d_base = sub_lane * 8u;
    uint32_t sub_mask = (sub_id == 0u) ? 0x0000FFFFu : 0xFFFF0000u;
    size_t elem_bytes = (kv_dtype == DTYPE_F8E4M3) ? 1u : 2u;

    uint32_t seq = tok_seq_pos[tok * 2u];
    uint32_t q_pos = tok_seq_pos[tok * 2u + 1u];
    uint32_t kv_end = q_pos + 1u;
    uint32_t kv_start = (sliding_window > 0u && kv_end > sliding_window) ? (kv_end - sliding_window) : 0u;

    uint32_t gqa = num_q_heads / num_kv_heads;
    uint32_t kvh = qh / gqa;
    uint32_t q_base = (tok * num_q_heads + qh) * head_dim + d_base;

    float q_reg[8];
    float acc[8];
    if ((q_dtype == DTYPE_BF16 || q_dtype == DTYPE_F16 || q_dtype == DTYPE_F8E4M3)
        && (((uint64_t)Q & 15u) == 0u)) {
        size_t q_eb = (q_dtype == DTYPE_F8E4M3) ? 1u : 2u;
        ink2_load_vec8(Q + (size_t)q_base * q_eb, q_dtype, q_reg);
        for (uint32_t i = 0u; i < 8u; i++) acc[i] = 0.0f;
    } else {
        for (uint32_t i = 0u; i < 8u; i++) {
            q_reg[i] = load_elem(Q, q_base + i, q_dtype);
            acc[i] = 0.0f;
        }
    }

    float r_reg = load_elem(RelStates, (tok * num_q_heads + qh) * 16u + sub_lane, r_dtype);
    float sink_logit = load_elem(Sinks, tok * num_q_heads + qh, sk_dtype);

    float max_logit = (wid == 0u && sub_id == 0u) ? sink_logit : -1e38f;
    float exp_sum = (wid == 0u && sub_id == 0u) ? 1.0f : 0.0f;

    const int* seq_bt = block_tables + seq * max_num_blocks;
    uint32_t step_stride = 4u * tokens_per_step;

    for (uint32_t kv_base = kv_start + wid * tokens_per_step; kv_base < kv_end; kv_base += step_stride) {
        uint32_t kv_pos = kv_base + sub_id;
        if (kv_pos < kv_end) {
            uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
            uint32_t blk_off = kv_pos % block_size;
            size_t kv_off = ((size_t)((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim + d_base) * elem_bytes;

            float k_vec[8];
            ink2_load_vec8(k_cache + kv_off, kv_dtype, k_vec);
            float pd = 0.0f;
            for (uint32_t i = 0u; i < 8u; i++) pd += q_reg[i] * k_vec[i];
            uint32_t dist = q_pos - kv_pos;
            float pr = (dist < rel_extent) ? (r_reg * RelProjT[dist * 16u + sub_lane]) : 0.0f;
            for (uint32_t off = 8u; off > 0u; off >>= 1) {
                pd += __shfl_xor_sync(sub_mask, pd, off);
                pr += __shfl_xor_sync(sub_mask, pr, off);
            }
            float logit = pd * scale * k_scale + pr;

            float new_max = fmaxf(max_logit, logit);
            float resc = (max_logit > -1e37f) ? expf(max_logit - new_max) : 0.0f;
            float prob = expf(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            max_logit = new_max;

            float v_vec[8];
            ink2_load_vec8(v_cache + kv_off, kv_dtype, v_vec);
            float pv = prob * v_scale;
            for (uint32_t i = 0u; i < 8u; i++) acc[i] = acc[i] * resc + pv * v_vec[i];
        }
    }
    __syncwarp();

    {
        float peer_max = __shfl_xor_sync(0xFFFFFFFFu, max_logit, group_lanes);
        float peer_sum = __shfl_xor_sync(0xFFFFFFFFu, exp_sum, group_lanes);
        float new_max = fmaxf(max_logit, peer_max);
        float w0 = (max_logit > -1e37f) ? expf(max_logit - new_max) : 0.0f;
        float w1 = (peer_max > -1e37f) ? expf(peer_max - new_max) : 0.0f;
        exp_sum = exp_sum * w0 + peer_sum * w1;
        max_logit = new_max;
        for (uint32_t i = 0u; i < 8u; i++) {
            float peer_acc = __shfl_xor_sync(0xFFFFFFFFu, acc[i], group_lanes);
            acc[i] = acc[i] * w0 + peer_acc * w1;
        }
    }

    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_acc[4][128];
    if (lane == 0u) {
        s_max[wid] = max_logit;
        s_sum[wid] = exp_sum;
    }
    if (lane < group_lanes) {
        for (uint32_t i = 0u; i < 8u; i++) {
            s_acc[wid][d_base + i] = acc[i];
        }
    }
    __syncthreads();

    if (wid == 0u && lane < group_lanes) {
        float g_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        float w0 = (s_max[0] > -1e37f) ? expf(s_max[0] - g_max) : 0.0f;
        float w1 = (s_max[1] > -1e37f) ? expf(s_max[1] - g_max) : 0.0f;
        float w2 = (s_max[2] > -1e37f) ? expf(s_max[2] - g_max) : 0.0f;
        float w3 = (s_max[3] > -1e37f) ? expf(s_max[3] - g_max) : 0.0f;
        float g_sum = s_sum[0] * w0 + s_sum[1] * w1 + s_sum[2] * w2 + s_sum[3] * w3;
        float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        for (uint32_t i = 0u; i < 8u; i++) {
            uint32_t d = d_base + i;
            float v = (s_acc[0][d] * w0 + s_acc[1][d] * w1 + s_acc[2][d] * w2 + s_acc[3][d] * w3) * inv;
            if (has_gate != 0u) {
                float gv = load_elem(Gate, q_base + i, gate_dtype);
                v *= 1.0f / (1.0f + expf(-gv));
            }
            store_elem(Out, q_base + i, out_dtype, v);
        }
    }
}

// ============================================================================
// Inkling-2 MoE NVFP4 (Interleaved Gate+Up + Softcapped SwiGLU & Down+Reduce)
// ============================================================================
extern "C" __global__ void inkling2_moe_nvfp4_gate_up_swiglu_kernel(
    const uint8_t* X,
    const uint8_t* W13QData,
    const uint8_t* W13Scales,
    const float* W13ExpertScales,
    const uint32_t* ExpertIds,
    uint8_t* InterOut,
    uint32_t T,
    uint32_t top_k,
    uint32_t I,
    uint32_t K,
    float gate_softcap,
    float up_softcap,
    int x_dt,
    int inter_dt
) {
    uint32_t j = blockIdx.x * 4u + threadIdx.y;
    uint32_t slot = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (j >= I || slot >= T * top_k) return;

    uint32_t tok = slot / top_k;
    uint32_t eid = ExpertIds[slot];
    float exp_sc = W13ExpertScales[eid];
    uint32_t row_g = eid * (2u * I) + (2u * j);
    uint32_t row_u = row_g + 1u;
    uint32_t nb = K >> 4;
    size_t q_stride = (size_t)(K >> 1);
    const uint32_t* qg = (const uint32_t*)(W13QData + (size_t)row_g * q_stride);
    const uint32_t* qu = (const uint32_t*)(W13QData + (size_t)row_u * q_stride);
    const uint8_t* sg = W13Scales + (size_t)row_g * nb;
    const uint8_t* su = W13Scales + (size_t)row_u * nb;

    const uint8_t* x_row = X + (size_t)tok * K * ((x_dt == DTYPE_F32) ? 4u : 2u);
    bool fast_bf16 = (x_dt == DTYPE_BF16) && (((uint64_t)x_row & 15u) == 0u);
    bool fast_f16 = (x_dt == DTYPE_F16) && (((uint64_t)x_row & 15u) == 0u);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        uint32_t k0 = b * 16u;
        float xv[16];
        if (fast_bf16) {
            const uint4* xp = (const uint4*)(x_row + (size_t)k0 * 2u);
            uint4 r0 = xp[0], r1 = xp[1];
            const uint16_t* h0 = (const uint16_t*)&r0;
            const uint16_t* h1 = (const uint16_t*)&r1;
            for (int l = 0; l < 8; l++) {
                xv[l] = bf16_bits_to_f32(h0[l]);
                xv[8 + l] = bf16_bits_to_f32(h1[l]);
            }
        } else if (fast_f16) {
            const uint4* xp = (const uint4*)(x_row + (size_t)k0 * 2u);
            uint4 r0 = xp[0], r1 = xp[1];
            const uint16_t* h0 = (const uint16_t*)&r0;
            const uint16_t* h1 = (const uint16_t*)&r1;
            for (int l = 0; l < 8; l++) {
                xv[l] = f16_bits_to_f32(h0[l]);
                xv[8 + l] = f16_bits_to_f32(h1[l]);
            }
        } else {
            size_t xb = (size_t)tok * K + k0;
            for (uint32_t l = 0u; l < 16u; l++) xv[l] = load_elem(X, xb + l, x_dt);
        }

        uint32_t g0 = qg[b * 2u], g1 = qg[b * 2u + 1u];
        uint32_t u0 = qu[b * 2u], u1 = qu[b * 2u + 1u];
        float gs = ink2_fp8_e4m3_to_float(sg[b]) * exp_sc;
        float us = ink2_fp8_e4m3_to_float(su[b]) * exp_sc;
        float bg = 0.0f, bu = 0.0f;
        for (int l = 0; l < 8; l++) {
            float xlo = xv[l], xhi = xv[8 + l];
            bg += xlo * ink2_fp4_e2m1_to_float(g0 >> (l * 4))
                + xhi * ink2_fp4_e2m1_to_float(g1 >> (l * 4));
            bu += xlo * ink2_fp4_e2m1_to_float(u0 >> (l * 4))
                + xhi * ink2_fp4_e2m1_to_float(u1 >> (l * 4));
        }
        acc_g += bg * gs;
        acc_u += bu * us;
    }

    float g_tot = warp_reduce_sum(acc_g);
    float u_tot = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        float sig = 1.0f / (1.0f + expf(-g_tot));
        float act = ink2_softcap(g_tot, gate_softcap) * sig * ink2_softcap(u_tot, up_softcap);
        store_elem(InterOut, slot * I + j, inter_dt, act);
    }
}

extern "C" __global__ void inkling2_moe_nvfp4_down_reduce_kernel(
    const uint8_t* InterIn,
    const uint8_t* W2QData,
    const uint8_t* W2Scales,
    const float* W2ExpertScales,
    const uint32_t* ExpertIds,
    const float* Weights,
    uint8_t* Out,
    uint32_t T,
    uint32_t top_k,
    uint32_t H,
    uint32_t I,
    int inter_dt,
    int out_dt
) {
    uint32_t n = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    if (n >= H || tok >= T) return;

    uint32_t nb = I >> 4;
    size_t q_stride = (size_t)(I >> 1);
    float wid_acc = 0.0f;

    for (uint32_t k = wid; k < top_k; k += 8u) {
        uint32_t slot = tok * top_k + k;
        uint32_t eid = ExpertIds[slot];
        float wt = Weights[slot];
        float exp_sc = W2ExpertScales[eid];
        uint32_t row_w = eid * H + n;
        const uint32_t* qw = (const uint32_t*)(W2QData + (size_t)row_w * q_stride);
        const uint8_t* sw = W2Scales + (size_t)row_w * nb;
        const uint8_t* i_row = InterIn + (size_t)slot * I * ((inter_dt == DTYPE_F32) ? 4u : 2u);
        bool fast_f32 = (inter_dt == DTYPE_F32) && (((uint64_t)i_row & 15u) == 0u);
        bool fast_bf16 = (inter_dt == DTYPE_BF16) && (((uint64_t)i_row & 15u) == 0u);

        float dot = 0.0f;
        for (uint32_t b = lane; b < nb; b += 32u) {
            uint32_t k0 = b * 16u;
            float iv[16];
            if (fast_f32) {
                const float4* ip = (const float4*)(i_row + (size_t)k0 * 4u);
                for (int q = 0; q < 4; q++) {
                    float4 r = ip[q];
                    iv[q * 4] = r.x; iv[q * 4 + 1] = r.y; iv[q * 4 + 2] = r.z; iv[q * 4 + 3] = r.w;
                }
            } else if (fast_bf16) {
                const uint4* ip = (const uint4*)(i_row + (size_t)k0 * 2u);
                uint4 r0 = ip[0], r1 = ip[1];
                const uint16_t* h0 = (const uint16_t*)&r0;
                const uint16_t* h1 = (const uint16_t*)&r1;
                for (int l = 0; l < 8; l++) {
                    iv[l] = bf16_bits_to_f32(h0[l]);
                    iv[8 + l] = bf16_bits_to_f32(h1[l]);
                }
            } else {
                size_t ib = (size_t)slot * I + k0;
                for (uint32_t l = 0u; l < 16u; l++) iv[l] = load_elem(InterIn, ib + l, inter_dt);
            }
            uint32_t p0 = qw[b * 2u], p1 = qw[b * 2u + 1u];
            float sc = ink2_fp8_e4m3_to_float(sw[b]) * exp_sc;
            float bs = 0.0f;
            for (int l = 0; l < 8; l++) {
                bs += iv[l] * ink2_fp4_e2m1_to_float(p0 >> (l * 4))
                    + iv[8 + l] * ink2_fp4_e2m1_to_float(p1 >> (l * 4));
            }
            dot += bs * sc;
        }
        wid_acc += wt * warp_reduce_sum(dot);
    }

    __shared__ float s_w[8];
    if (lane == 0u) s_w[wid] = wid_acc;
    __syncthreads();
    if (wid == 0u && lane == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += s_w[w];
        store_elem(Out, (size_t)tok * H + n, out_dt, tot);
    }
}

// ============================================================================
// Fast Small-Batch Decode MoE Kernels (Shared-Memory X/Inter Cache + Vectorized)
// ============================================================================
extern "C" __global__ void inkling2_moe_nvfp4_gate_up_swiglu_fast(
    const uint8_t* X,
    const uint8_t* W13QData,
    const uint8_t* W13Scales,
    const float* W13ExpertScales,
    const uint32_t* ExpertIds,
    uint8_t* InterOut,
    uint32_t T,
    uint32_t top_k,
    uint32_t I,
    uint32_t K,
    float gate_softcap,
    float up_softcap,
    int x_dt,
    int inter_dt
) {
    extern __shared__ float s_x[];
    uint32_t wid = threadIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t tid = wid * 32u + lane;
    uint32_t slot = blockIdx.y;
    if (slot >= T * top_k) return;

    uint32_t tok = slot / top_k;
    for (uint32_t k = tid; k < K; k += 256u) {
        s_x[k] = load_elem(X, (size_t)tok * K + k, x_dt);
    }
    __syncthreads();

    uint32_t j = blockIdx.x * 8u + wid;
    if (j >= I) return;

    uint32_t eid = ExpertIds[slot];
    float exp_sc = W13ExpertScales[eid];
    uint32_t row_g = eid * (2u * I) + (2u * j);
    uint32_t row_u = row_g + 1u;
    uint32_t nb = K >> 4;
    size_t q_stride = (size_t)(K >> 1);
    const uint2* qg = (const uint2*)(W13QData + (size_t)row_g * q_stride);
    const uint2* qu = (const uint2*)(W13QData + (size_t)row_u * q_stride);
    const uint8_t* sg = W13Scales + (size_t)row_g * nb;
    const uint8_t* su = W13Scales + (size_t)row_u * nb;
    const float4* s_x4 = (const float4*)s_x;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        float4 x0 = s_x4[b * 4u + 0u];
        float4 x1 = s_x4[b * 4u + 1u];
        float4 x2 = s_x4[b * 4u + 2u];
        float4 x3 = s_x4[b * 4u + 3u];
        uint2 gp = qg[b];
        uint2 up = qu[b];
        float gs = ink2_fp8_e4m3_to_float(sg[b]) * exp_sc;
        float us = ink2_fp8_e4m3_to_float(su[b]) * exp_sc;
        uint32_t g0 = gp.x, g1 = gp.y;
        uint32_t u0 = up.x, u1 = up.y;

        float bg = x0.x * ink2_fp4_e2m1_to_float(g0)
                 + x0.y * ink2_fp4_e2m1_to_float(g0 >> 4)
                 + x0.z * ink2_fp4_e2m1_to_float(g0 >> 8)
                 + x0.w * ink2_fp4_e2m1_to_float(g0 >> 12)
                 + x1.x * ink2_fp4_e2m1_to_float(g0 >> 16)
                 + x1.y * ink2_fp4_e2m1_to_float(g0 >> 20)
                 + x1.z * ink2_fp4_e2m1_to_float(g0 >> 24)
                 + x1.w * ink2_fp4_e2m1_to_float(g0 >> 28)
                 + x2.x * ink2_fp4_e2m1_to_float(g1)
                 + x2.y * ink2_fp4_e2m1_to_float(g1 >> 4)
                 + x2.z * ink2_fp4_e2m1_to_float(g1 >> 8)
                 + x2.w * ink2_fp4_e2m1_to_float(g1 >> 12)
                 + x3.x * ink2_fp4_e2m1_to_float(g1 >> 16)
                 + x3.y * ink2_fp4_e2m1_to_float(g1 >> 20)
                 + x3.z * ink2_fp4_e2m1_to_float(g1 >> 24)
                 + x3.w * ink2_fp4_e2m1_to_float(g1 >> 28);

        float bu = x0.x * ink2_fp4_e2m1_to_float(u0)
                 + x0.y * ink2_fp4_e2m1_to_float(u0 >> 4)
                 + x0.z * ink2_fp4_e2m1_to_float(u0 >> 8)
                 + x0.w * ink2_fp4_e2m1_to_float(u0 >> 12)
                 + x1.x * ink2_fp4_e2m1_to_float(u0 >> 16)
                 + x1.y * ink2_fp4_e2m1_to_float(u0 >> 20)
                 + x1.z * ink2_fp4_e2m1_to_float(u0 >> 24)
                 + x1.w * ink2_fp4_e2m1_to_float(u0 >> 28)
                 + x2.x * ink2_fp4_e2m1_to_float(u1)
                 + x2.y * ink2_fp4_e2m1_to_float(u1 >> 4)
                 + x2.z * ink2_fp4_e2m1_to_float(u1 >> 8)
                 + x2.w * ink2_fp4_e2m1_to_float(u1 >> 12)
                 + x3.x * ink2_fp4_e2m1_to_float(u1 >> 16)
                 + x3.y * ink2_fp4_e2m1_to_float(u1 >> 20)
                 + x3.z * ink2_fp4_e2m1_to_float(u1 >> 24)
                 + x3.w * ink2_fp4_e2m1_to_float(u1 >> 28);

        acc_g += bg * gs;
        acc_u += bu * us;
    }

    float g_tot = warp_reduce_sum(acc_g);
    float u_tot = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        float sig = 1.0f / (1.0f + expf(-g_tot));
        float act = ink2_softcap(g_tot, gate_softcap) * sig * ink2_softcap(u_tot, up_softcap);
        store_elem(InterOut, (size_t)slot * I + j, inter_dt, act);
    }
}

extern "C" __global__ void inkling2_moe_nvfp4_down_reduce_fast(
    const uint8_t* InterIn,
    const uint8_t* W2QData,
    const uint8_t* W2Scales,
    const float* W2ExpertScales,
    const uint32_t* ExpertIds,
    const float* Weights,
    uint8_t* Out,
    uint32_t T,
    uint32_t top_k,
    uint32_t H,
    uint32_t I,
    int inter_dt,
    int out_dt
) {
    extern __shared__ float s_inter[];
    uint32_t wid = threadIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t tid = wid * 32u + lane;
    uint32_t n = blockIdx.x * 4u + wid;
    uint32_t tok = blockIdx.y;
    if (tok >= T) return;

    uint32_t nb = I >> 4;
    size_t q_stride = (size_t)(I >> 1);
    const float4* si4 = (const float4*)s_inter;
    float out_acc = 0.0f;

    for (uint32_t k = 0u; k < top_k; k++) {
        uint32_t slot = tok * top_k + k;
        for (uint32_t i = tid; i < I; i += 128u) {
            s_inter[i] = load_elem(InterIn, (size_t)slot * I + i, inter_dt);
        }
        __syncthreads();

        if (n < H) {
            uint32_t eid = ExpertIds[slot];
            float wt = Weights[slot];
            float exp_sc = W2ExpertScales[eid];
            uint32_t row_w = eid * H + n;
            const uint2* qw = (const uint2*)(W2QData + (size_t)row_w * q_stride);
            const uint8_t* sw = W2Scales + (size_t)row_w * nb;

            float dot = 0.0f;
            for (uint32_t b = lane; b < nb; b += 32u) {
                float4 i0 = si4[b * 4u + 0u];
                float4 i1 = si4[b * 4u + 1u];
                float4 i2 = si4[b * 4u + 2u];
                float4 i3 = si4[b * 4u + 3u];
                uint2 qp = qw[b];
                float sc = ink2_fp8_e4m3_to_float(sw[b]) * exp_sc;
                uint32_t p0 = qp.x, p1 = qp.y;

                float bs = i0.x * ink2_fp4_e2m1_to_float(p0)
                         + i0.y * ink2_fp4_e2m1_to_float(p0 >> 4)
                         + i0.z * ink2_fp4_e2m1_to_float(p0 >> 8)
                         + i0.w * ink2_fp4_e2m1_to_float(p0 >> 12)
                         + i1.x * ink2_fp4_e2m1_to_float(p0 >> 16)
                         + i1.y * ink2_fp4_e2m1_to_float(p0 >> 20)
                         + i1.z * ink2_fp4_e2m1_to_float(p0 >> 24)
                         + i1.w * ink2_fp4_e2m1_to_float(p0 >> 28)
                         + i2.x * ink2_fp4_e2m1_to_float(p1)
                         + i2.y * ink2_fp4_e2m1_to_float(p1 >> 4)
                         + i2.z * ink2_fp4_e2m1_to_float(p1 >> 8)
                         + i2.w * ink2_fp4_e2m1_to_float(p1 >> 12)
                         + i3.x * ink2_fp4_e2m1_to_float(p1 >> 16)
                         + i3.y * ink2_fp4_e2m1_to_float(p1 >> 20)
                         + i3.z * ink2_fp4_e2m1_to_float(p1 >> 24)
                         + i3.w * ink2_fp4_e2m1_to_float(p1 >> 28);
                dot += bs * sc;
            }
            out_acc += wt * dot;
        }
        __syncthreads();
    }

    float tot = warp_reduce_sum(out_acc);
    if (n < H && lane == 0u) {
        store_elem(Out, (size_t)tok * H + n, out_dt, tot);
    }
}

// ============================================================================
// Inkling-2 MoE MXFP8 (Generic + Fast Small-Batch Decode)
// ============================================================================
extern "C" __global__ void inkling2_moe_mxfp8_gate_up_swiglu_kernel(
    const uint8_t* X,
    const uint8_t* W13Fp8,
    const uint8_t* W13Scales,
    const uint32_t* ExpertIds,
    uint8_t* InterOut,
    uint32_t T,
    uint32_t top_k,
    uint32_t I,
    uint32_t K,
    float gate_softcap,
    float up_softcap,
    int x_dt,
    int inter_dt
) {
    uint32_t j = blockIdx.x * 4u + threadIdx.y;
    uint32_t slot = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (j >= I || slot >= T * top_k) return;

    uint32_t tok = slot / top_k;
    uint32_t eid = ExpertIds[slot];
    uint32_t row_g = eid * (2u * I) + (2u * j);
    uint32_t row_u = row_g + 1u;
    uint32_t nb = K >> 5;
    const uint32_t* wg = (const uint32_t*)(W13Fp8 + (size_t)row_g * K);
    const uint32_t* wu = (const uint32_t*)(W13Fp8 + (size_t)row_u * K);
    const uint8_t* sg = W13Scales + (size_t)row_g * nb;
    const uint8_t* su = W13Scales + (size_t)row_u * nb;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        size_t xb = (size_t)tok * K + b * 32u;
        float gs = ink2_e8m0_to_float(sg[b]);
        float us = ink2_e8m0_to_float(su[b]);
        float bg = 0.0f, bu = 0.0f;
        for (uint32_t w = 0u; w < 8u; w++) {
            uint32_t gp = wg[b * 8u + w];
            uint32_t up = wu[b * 8u + w];
            float x0 = load_elem(X, xb + w * 4u, x_dt);
            float x1 = load_elem(X, xb + w * 4u + 1u, x_dt);
            float x2 = load_elem(X, xb + w * 4u + 2u, x_dt);
            float x3 = load_elem(X, xb + w * 4u + 3u, x_dt);
            bg += x0 * ink2_fp8_e4m3_to_float(gp & 0xFFu)
                + x1 * ink2_fp8_e4m3_to_float((gp >> 8) & 0xFFu)
                + x2 * ink2_fp8_e4m3_to_float((gp >> 16) & 0xFFu)
                + x3 * ink2_fp8_e4m3_to_float(gp >> 24);
            bu += x0 * ink2_fp8_e4m3_to_float(up & 0xFFu)
                + x1 * ink2_fp8_e4m3_to_float((up >> 8) & 0xFFu)
                + x2 * ink2_fp8_e4m3_to_float((up >> 16) & 0xFFu)
                + x3 * ink2_fp8_e4m3_to_float(up >> 24);
        }
        acc_g += bg * gs;
        acc_u += bu * us;
    }

    float g_tot = warp_reduce_sum(acc_g);
    float u_tot = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        float sig = 1.0f / (1.0f + expf(-g_tot));
        float act = ink2_softcap(g_tot, gate_softcap) * sig * ink2_softcap(u_tot, up_softcap);
        store_elem(InterOut, slot * I + j, inter_dt, act);
    }
}

extern "C" __global__ void inkling2_moe_mxfp8_down_reduce_kernel(
    const uint8_t* InterIn,
    const uint8_t* W2Fp8,
    const uint8_t* W2Scales,
    const uint32_t* ExpertIds,
    const float* Weights,
    uint8_t* Out,
    uint32_t T,
    uint32_t top_k,
    uint32_t H,
    uint32_t I,
    int inter_dt,
    int out_dt
) {
    uint32_t n = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    if (n >= H || tok >= T) return;

    uint32_t nb = I >> 5;
    float wid_acc = 0.0f;

    for (uint32_t k = wid; k < top_k; k += 8u) {
        uint32_t slot = tok * top_k + k;
        uint32_t eid = ExpertIds[slot];
        float wt = Weights[slot];
        uint32_t row_w = eid * H + n;
        const uint32_t* wp = (const uint32_t*)(W2Fp8 + (size_t)row_w * I);
        const uint8_t* sw = W2Scales + (size_t)row_w * nb;

        float dot = 0.0f;
        for (uint32_t b = lane; b < nb; b += 32u) {
            size_t ib = (size_t)slot * I + b * 32u;
            float sc = ink2_e8m0_to_float(sw[b]);
            float bs = 0.0f;
            for (uint32_t w = 0u; w < 8u; w++) {
                uint32_t vp = wp[b * 8u + w];
                float i0 = load_elem(InterIn, ib + w * 4u, inter_dt);
                float i1 = load_elem(InterIn, ib + w * 4u + 1u, inter_dt);
                float i2 = load_elem(InterIn, ib + w * 4u + 2u, inter_dt);
                float i3 = load_elem(InterIn, ib + w * 4u + 3u, inter_dt);
                bs += i0 * ink2_fp8_e4m3_to_float(vp & 0xFFu)
                    + i1 * ink2_fp8_e4m3_to_float((vp >> 8) & 0xFFu)
                    + i2 * ink2_fp8_e4m3_to_float((vp >> 16) & 0xFFu)
                    + i3 * ink2_fp8_e4m3_to_float(vp >> 24);
            }
            dot += bs * sc;
        }
        wid_acc += wt * warp_reduce_sum(dot);
    }

    __shared__ float s_w[8];
    if (lane == 0u) s_w[wid] = wid_acc;
    __syncthreads();
    if (wid == 0u && lane == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += s_w[w];
        store_elem(Out, (size_t)tok * H + n, out_dt, tot);
    }
}

__device__ __forceinline__ float ink2_dot4_fp8(float4 x, uint32_t p) {
    uint32_t h0 = ink2_fp8x2_to_half2((uint16_t)(p & 0xFFFFu));
    uint32_t h1 = ink2_fp8x2_to_half2((uint16_t)(p >> 16));
    return x.x * f16_bits_to_f32((uint16_t)(h0 & 0xFFFFu))
         + x.y * f16_bits_to_f32((uint16_t)(h0 >> 16))
         + x.z * f16_bits_to_f32((uint16_t)(h1 & 0xFFFFu))
         + x.w * f16_bits_to_f32((uint16_t)(h1 >> 16));
}

__device__ __forceinline__ float ink2_dot16_fp8_swizzled(
    const float4* sx4,
    uint32_t b,
    uint32_t offset4,
    const uint4* w_vec
) {
    uint4 r = w_vec[0];
    uint32_t sw = b & 7u;
    uint32_t base = b << 3;
    float4 x0 = sx4[base | ((offset4 + 0u) ^ sw)];
    float4 x1 = sx4[base | ((offset4 + 1u) ^ sw)];
    float4 x2 = sx4[base | ((offset4 + 2u) ^ sw)];
    float4 x3 = sx4[base | ((offset4 + 3u) ^ sw)];
    return ink2_dot4_fp8(x0, r.x)
         + ink2_dot4_fp8(x1, r.y)
         + ink2_dot4_fp8(x2, r.z)
         + ink2_dot4_fp8(x3, r.w);
}

__device__ __forceinline__ void ink2_dot16_fp8_pair_swizzled(
    const float4* sx4,
    uint32_t b,
    uint32_t offset4,
    const uint4* wg_vec,
    const uint4* wu_vec,
    float& bg,
    float& bu
) {
    uint4 rg = wg_vec[0];
    uint4 ru = wu_vec[0];
    uint32_t sw = b & 7u;
    uint32_t base = b << 3;
    float4 x0 = sx4[base | ((offset4 + 0u) ^ sw)];
    float4 x1 = sx4[base | ((offset4 + 1u) ^ sw)];
    float4 x2 = sx4[base | ((offset4 + 2u) ^ sw)];
    float4 x3 = sx4[base | ((offset4 + 3u) ^ sw)];
    bg += ink2_dot4_fp8(x0, rg.x)
        + ink2_dot4_fp8(x1, rg.y)
        + ink2_dot4_fp8(x2, rg.z)
        + ink2_dot4_fp8(x3, rg.w);
    bu += ink2_dot4_fp8(x0, ru.x)
        + ink2_dot4_fp8(x1, ru.y)
        + ink2_dot4_fp8(x2, ru.z)
        + ink2_dot4_fp8(x3, ru.w);
}

__device__ __forceinline__ void ink2_load_smem_swizzled_f32(
    float* s_dst,
    const uint8_t* src_row,
    uint32_t K,
    uint32_t tid,
    uint32_t num_threads,
    int dt
) {
    float4* dst4 = (float4*)s_dst;
    if (dt == DTYPE_BF16 && (K & 7u) == 0u && (((uint64_t)src_row & 15u) == 0u)) {
        const uint4* sp = (const uint4*)src_row;
        uint32_t k8 = K >> 3;
        for (uint32_t i = tid; i < k8; i += num_threads) {
            uint4 r = sp[i];
            uint32_t g4 = i * 2u;
            uint32_t b = g4 >> 3;
            uint32_t w0 = g4 & 7u;
            uint32_t sw = b & 7u;
            dst4[(b << 3) | (w0 ^ sw)] = make_float4(
                bf16_bits_to_f32((uint16_t)(r.x & 0xFFFFu)),
                bf16_bits_to_f32((uint16_t)(r.x >> 16)),
                bf16_bits_to_f32((uint16_t)(r.y & 0xFFFFu)),
                bf16_bits_to_f32((uint16_t)(r.y >> 16))
            );
            dst4[(b << 3) | ((w0 + 1u) ^ sw)] = make_float4(
                bf16_bits_to_f32((uint16_t)(r.z & 0xFFFFu)),
                bf16_bits_to_f32((uint16_t)(r.z >> 16)),
                bf16_bits_to_f32((uint16_t)(r.w & 0xFFFFu)),
                bf16_bits_to_f32((uint16_t)(r.w >> 16))
            );
        }
    } else if (dt == DTYPE_F16 && (K & 7u) == 0u && (((uint64_t)src_row & 15u) == 0u)) {
        const uint4* sp = (const uint4*)src_row;
        uint32_t k8 = K >> 3;
        for (uint32_t i = tid; i < k8; i += num_threads) {
            uint4 r = sp[i];
            uint32_t g4 = i * 2u;
            uint32_t b = g4 >> 3;
            uint32_t w0 = g4 & 7u;
            uint32_t sw = b & 7u;
            dst4[(b << 3) | (w0 ^ sw)] = make_float4(
                f16_bits_to_f32((uint16_t)(r.x & 0xFFFFu)),
                f16_bits_to_f32((uint16_t)(r.x >> 16)),
                f16_bits_to_f32((uint16_t)(r.y & 0xFFFFu)),
                f16_bits_to_f32((uint16_t)(r.y >> 16))
            );
            dst4[(b << 3) | ((w0 + 1u) ^ sw)] = make_float4(
                f16_bits_to_f32((uint16_t)(r.z & 0xFFFFu)),
                f16_bits_to_f32((uint16_t)(r.z >> 16)),
                f16_bits_to_f32((uint16_t)(r.w & 0xFFFFu)),
                f16_bits_to_f32((uint16_t)(r.w >> 16))
            );
        }
    } else if (dt == DTYPE_F32 && (K & 3u) == 0u && (((uint64_t)src_row & 15u) == 0u)) {
        const float4* sp = (const float4*)src_row;
        uint32_t k4 = K >> 2;
        for (uint32_t g4 = tid; g4 < k4; g4 += num_threads) {
            uint32_t b = g4 >> 3;
            uint32_t w = g4 & 7u;
            dst4[(b << 3) | (w ^ (b & 7u))] = sp[g4];
        }
    } else {
        for (uint32_t k = tid; k < K; k += num_threads) {
            uint32_t g4 = k >> 2;
            uint32_t b = g4 >> 3;
            uint32_t w = g4 & 7u;
            uint32_t dst_idx = (((b << 3) | (w ^ (b & 7u))) << 2) | (k & 3u);
            s_dst[dst_idx] = load_elem(src_row, k, dt);
        }
    }
}

extern "C" __global__ void inkling2_moe_mxfp8_gate_up_swiglu_fast(
    const uint8_t* X,
    const uint8_t* W13Fp8,
    const uint8_t* W13Scales,
    const uint32_t* ExpertIds,
    uint8_t* InterOut,
    uint32_t T,
    uint32_t top_k,
    uint32_t I,
    uint32_t K,
    float gate_softcap,
    float up_softcap,
    int x_dt,
    int inter_dt
) {
    extern __shared__ float s_x[];
    uint32_t wid = threadIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t tid = wid * 32u + lane;
    uint32_t slot = blockIdx.y;
    if (slot >= T * top_k) return;

    uint32_t tok = slot / top_k;
    size_t x_elem_sz = (x_dt == DTYPE_F32) ? 4u : ((x_dt == DTYPE_F16 || x_dt == DTYPE_BF16) ? 2u : 1u);
    ink2_load_smem_swizzled_f32(s_x, X + (size_t)tok * K * x_elem_sz, K, tid, 256u, x_dt);
    __syncthreads();

    uint32_t j = blockIdx.x * 8u + wid;
    if (j >= I) return;

    uint32_t eid = ExpertIds[slot];
    uint32_t row_g = eid * (2u * I) + (2u * j);
    uint32_t row_u = row_g + 1u;
    uint32_t nb = K >> 5;
    const uint4* wg = (const uint4*)(W13Fp8 + (size_t)row_g * K);
    const uint4* wu = (const uint4*)(W13Fp8 + (size_t)row_u * K);
    const uint8_t* sg = W13Scales + (size_t)row_g * nb;
    const uint8_t* su = W13Scales + (size_t)row_u * nb;
    const float4* s_x4 = (const float4*)s_x;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        float gs = ink2_e8m0_to_float(sg[b]);
        float us = ink2_e8m0_to_float(su[b]);
        float bg = 0.0f;
        float bu = 0.0f;
        ink2_dot16_fp8_pair_swizzled(s_x4, b, 0u, wg + b * 2u, wu + b * 2u, bg, bu);
        ink2_dot16_fp8_pair_swizzled(s_x4, b, 4u, wg + b * 2u + 1u, wu + b * 2u + 1u, bg, bu);
        acc_g += bg * gs;
        acc_u += bu * us;
    }

    float g_tot = warp_reduce_sum(acc_g);
    float u_tot = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        float sig = 1.0f / (1.0f + expf(-g_tot));
        float act = ink2_softcap(g_tot, gate_softcap) * sig * ink2_softcap(u_tot, up_softcap);
        store_elem(InterOut, (size_t)slot * I + j, inter_dt, act);
    }
}

extern "C" __global__ void inkling2_moe_mxfp8_down_reduce_fast(
    const uint8_t* InterIn,
    const uint8_t* W2Fp8,
    const uint8_t* W2Scales,
    const uint32_t* ExpertIds,
    const float* Weights,
    uint8_t* Out,
    uint32_t T,
    uint32_t top_k,
    uint32_t H,
    uint32_t I,
    int inter_dt,
    int out_dt
) {
    extern __shared__ float s_inter[];
    uint32_t wid = threadIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t tid = wid * 32u + lane;
    uint32_t n = blockIdx.x * 4u + wid;
    uint32_t tok = blockIdx.y;
    if (tok >= T) return;

    uint32_t nb = I >> 5;
    const float4* si4 = (const float4*)s_inter;
    size_t i_elem_sz = (inter_dt == DTYPE_F32) ? 4u : ((inter_dt == DTYPE_F16 || inter_dt == DTYPE_BF16) ? 2u : 1u);
    float out_acc = 0.0f;

    for (uint32_t k = 0u; k < top_k; k++) {
        uint32_t slot = tok * top_k + k;
        ink2_load_smem_swizzled_f32(s_inter, InterIn + (size_t)slot * I * i_elem_sz, I, tid, 128u, inter_dt);
        __syncthreads();

        if (n < H) {
            uint32_t eid = ExpertIds[slot];
            float wt = Weights[slot];
            uint32_t row_w = eid * H + n;
            const uint4* wp = (const uint4*)(W2Fp8 + (size_t)row_w * I);
            const uint8_t* sw = W2Scales + (size_t)row_w * nb;

            float dot = 0.0f;
            for (uint32_t b = lane; b < nb; b += 32u) {
                float sc = ink2_e8m0_to_float(sw[b]);
                float bs = ink2_dot16_fp8_swizzled(si4, b, 0u, wp + b * 2u)
                         + ink2_dot16_fp8_swizzled(si4, b, 4u, wp + b * 2u + 1u);
                dot += bs * sc;
            }
            out_acc += wt * dot;
        }
        __syncthreads();
    }

    float tot = warp_reduce_sum(out_acc);
    if (n < H && lane == 0u) {
        store_elem(Out, (size_t)tok * H + n, out_dt, tot);
    }
}

extern "C" __global__ void inkling2_moe_mxfp8_down_reduce_split(
    const uint8_t* InterIn,
    const uint8_t* W2Fp8,
    const uint8_t* W2Scales,
    const uint32_t* ExpertIds,
    const float* Weights,
    float* OutF32,
    uint32_t T,
    uint32_t top_k,
    uint32_t H,
    uint32_t I,
    int inter_dt
) {
    extern __shared__ float s_inter[];
    uint32_t wid = threadIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t tid = wid * 32u + lane;
    uint32_t n = blockIdx.x * 4u + wid;
    uint32_t slot = blockIdx.y;
    if (slot >= T * top_k) return;

    size_t i_elem_sz = (inter_dt == DTYPE_F32) ? 4u : ((inter_dt == DTYPE_F16 || inter_dt == DTYPE_BF16) ? 2u : 1u);
    ink2_load_smem_swizzled_f32(s_inter, InterIn + (size_t)slot * I * i_elem_sz, I, tid, 128u, inter_dt);
    __syncthreads();
    if (n >= H) return;

    uint32_t tok = slot / top_k;
    uint32_t nb = I >> 5;
    const float4* si4 = (const float4*)s_inter;
    uint32_t eid = ExpertIds[slot];
    float wt = Weights[slot];
    uint32_t row_w = eid * H + n;
    const uint4* wp = (const uint4*)(W2Fp8 + (size_t)row_w * I);
    const uint8_t* sw = W2Scales + (size_t)row_w * nb;

    float dot = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        float sc = ink2_e8m0_to_float(sw[b]);
        float bs = ink2_dot16_fp8_swizzled(si4, b, 0u, wp + b * 2u)
                 + ink2_dot16_fp8_swizzled(si4, b, 4u, wp + b * 2u + 1u);
        dot += bs * sc;
    }
    float tot = warp_reduce_sum(dot) * wt;
    if (lane == 0u) {
        atomicAdd(&OutF32[(size_t)tok * H + n], tot);
    }
}

// ============================================================================
// GPU Expert-Grouped Tensor-Core MoE Kernels (T >= 3, CUDA-Graph-safe)
// ============================================================================
extern "C" __global__ void inkling2_moe_group_tokens_kernel(
    const uint32_t* ExpertIds,
    uint32_t* TileExpert,
    uint32_t* TileMStart,
    uint32_t* TileMCount,
    uint32_t* TotalTiles,
    uint32_t* SortedSlots,
    uint32_t total_slots,
    uint32_t num_experts,
    uint32_t bm
) {
    __shared__ uint32_t counts[256];
    __shared__ uint32_t offsets[256];
    __shared__ uint32_t tile_base[256];
    __shared__ uint32_t cursor[256];
    uint32_t tid = threadIdx.x;
    counts[tid] = 0u;
    __syncthreads();

    for (uint32_t s = tid; s < total_slots; s += 256u) {
        uint32_t e = ExpertIds[s];
        if (e < num_experts) atomicAdd(&counts[e], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t off = 0u;
        uint32_t t_off = 0u;
        for (uint32_t e = 0u; e < num_experts; e++) {
            uint32_t c = counts[e];
            offsets[e] = off;
            cursor[e] = off;
            tile_base[e] = t_off;
            off += c;
            if (c > 0u) t_off += (c + bm - 1u) / bm;
        }
        TotalTiles[0] = t_off;
    }
    __syncthreads();

    if (tid < num_experts) {
        uint32_t c = counts[tid];
        if (c > 0u) {
            uint32_t m0 = offsets[tid];
            uint32_t tb = tile_base[tid];
            uint32_t nt = (c + bm - 1u) / bm;
            for (uint32_t ti = 0u; ti < nt; ti++) {
                uint32_t start = m0 + ti * bm;
                uint32_t rem = c - ti * bm;
                TileExpert[tb + ti] = tid;
                TileMStart[tb + ti] = start;
                TileMCount[tb + ti] = (rem < bm) ? rem : bm;
            }
        }
    }

    for (uint32_t s = tid; s < total_slots; s += 256u) {
        uint32_t e = ExpertIds[s];
        if (e < num_experts) {
            uint32_t pos = atomicAdd(&cursor[e], 1u);
            SortedSlots[pos] = s;
        }
    }
}

extern "C" __global__ void inkling2_zero_f32_kernel(float* Buf, uint32_t N) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) Buf[i] = 0.0f;
}

extern "C" __global__ void inkling2_cast_f32_to_out_kernel(
    const float* Src,
    uint8_t* Dst,
    uint32_t N,
    int out_dt
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) store_elem(Dst, i, out_dt, Src[i]);
}

extern "C" __global__ void inkling2_moe_nvfp4_gate_up_grouped_tc_kernel(
    const uint8_t* X,
    const uint8_t* W13QData,
    const uint8_t* W13Scales,
    const float* W13ExpertScales,
    const uint32_t* TileExpert,
    const uint32_t* TileMStart,
    const uint32_t* TileMCount,
    const uint32_t* TotalTiles,
    const uint32_t* SortedSlots,
    uint8_t* InterOut,
    uint32_t top_k,
    uint32_t I,
    uint32_t K,
    float gate_softcap,
    float up_softcap,
    int x_dt,
    int inter_dt
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= TotalTiles[0]) return;

    uint32_t wid = threadIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t tid = wid * 32u + lane;

    uint32_t eid = TileExpert[tile_idx];
    uint32_t m_start = TileMStart[tile_idx];
    uint32_t tile_m = TileMCount[tile_idx];
    float exp_sc = W13ExpertScales[eid];

    __shared__ uint32_t s_slots[16];
    __shared__ uint32_t s_toks[16];
    if (tid < 16u) {
        if (tid < tile_m) {
            uint32_t sl = SortedSlots[m_start + tid];
            s_slots[tid] = sl;
            s_toks[tid] = sl / top_k;
        } else {
            s_slots[tid] = 0u;
            s_toks[tid] = 0u;
        }
    }
    __syncthreads();

    uint32_t j0 = blockIdx.x * 16u;
    uint32_t col0 = j0 * 2u;
    uint32_t nb = K >> 4;
    size_t q_stride = (size_t)(K >> 1);
    uint32_t ar = tid >> 3;
    uint32_t ac4 = (tid & 7u) << 2;
    uint32_t br = tid >> 2;
    uint32_t bc8 = (tid & 3u) << 3;
    uint32_t w_row = eid * (2u * I) + col0 + br;
    bool w_valid = (col0 + br) < (2u * I);
    const uint32_t* qd_row = w_valid ? (const uint32_t*)(W13QData + (size_t)w_row * q_stride) : (const uint32_t*)W13QData;
    const uint8_t* sc_row = w_valid ? (W13Scales + (size_t)w_row * nb) : W13Scales;

    __shared__ uint16_t As16[16][40];
    __shared__ uint16_t Bs16[32][40];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    float c_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        if (ar < tile_m) {
            size_t xb = (size_t)s_toks[ar] * K + k0 + ac4;
            for (uint32_t i = 0u; i < 4u; i++) {
                As16[ar][ac4 + i] = f32_to_f16_bits(load_elem(X, xb + i, x_dt));
            }
        } else {
            for (uint32_t i = 0u; i < 4u; i++) As16[ar][ac4 + i] = 0u;
        }

        if (w_valid) {
            uint32_t gk = k0 + bc8;
            float sc = ink2_fp8_e4m3_to_float(sc_row[gk >> 4]) * exp_sc;
            uint32_t p = qd_row[gk >> 3];
            for (int i = 0; i < 8; i++) {
                Bs16[br][bc8 + i] = f32_to_f16_bits(sc * ink2_fp4_e2m1_to_float(p >> (i * 4)));
            }
        } else {
            for (int i = 0; i < 8; i++) Bs16[br][bc8 + i] = 0u;
        }
        __syncthreads();

        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            uint32_t a0 = *(const uint32_t*)&As16[grp][kk + t4 * 2u];
            uint32_t a1 = *(const uint32_t*)&As16[grp + 8u][kk + t4 * 2u];
            uint32_t a2 = *(const uint32_t*)&As16[grp][kk + t4 * 2u + 8u];
            uint32_t a3 = *(const uint32_t*)&As16[grp + 8u][kk + t4 * 2u + 8u];
            uint32_t bcol = wid * 8u + grp;
            uint32_t b0 = *(const uint32_t*)&Bs16[bcol][kk + t4 * 2u];
            uint32_t b1 = *(const uint32_t*)&Bs16[bcol][kk + t4 * 2u + 8u];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(c_acc[0]), "=f"(c_acc[1]), "=f"(c_acc[2]), "=f"(c_acc[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                  "f"(c_acc[0]), "f"(c_acc[1]), "f"(c_acc[2]), "f"(c_acc[3])
            );
        }
        __syncthreads();
    }

    uint32_t j = j0 + wid * 4u + t4;
    if (j < I) {
        if (grp < tile_m) {
            float sig0 = 1.0f / (1.0f + expf(-c_acc[0]));
            float act0 = ink2_softcap(c_acc[0], gate_softcap) * sig0 * ink2_softcap(c_acc[1], up_softcap);
            store_elem(InterOut, (size_t)s_slots[grp] * I + j, inter_dt, act0);
        }
        if ((grp + 8u) < tile_m) {
            float sig1 = 1.0f / (1.0f + expf(-c_acc[2]));
            float act1 = ink2_softcap(c_acc[2], gate_softcap) * sig1 * ink2_softcap(c_acc[3], up_softcap);
            store_elem(InterOut, (size_t)s_slots[grp + 8u] * I + j, inter_dt, act1);
        }
    }
#else
    uint32_t rm = wid * 4u + (lane >> 3);
    uint32_t jl = j0 + ((lane & 7u) * 2u);
    if (rm < tile_m && jl < I) {
        float g_tot = 0.0f, u_tot = 0.0f;
        uint32_t tok = s_toks[rm];
        for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
            uint32_t b = k0 >> 4;
            uint32_t row_g = eid * (2u * I) + 2u * jl;
            float gs = ink2_fp8_e4m3_to_float(W13Scales[(size_t)row_g * nb + b]) * exp_sc;
            float us = ink2_fp8_e4m3_to_float(W13Scales[(size_t)(row_g + 1u) * nb + b]) * exp_sc;
            const uint32_t* qg = (const uint32_t*)(W13QData + (size_t)row_g * q_stride);
            const uint32_t* qu = (const uint32_t*)(W13QData + (size_t)(row_g + 1u) * q_stride);
            uint32_t g0 = qg[b * 2u], g1 = qg[b * 2u + 1u], u0 = qu[b * 2u], u1 = qu[b * 2u + 1u];
            float bg = 0.0f, bu = 0.0f;
            for (int l = 0; l < 8; l++) {
                float xlo = load_elem(X, (size_t)tok * K + k0 + l, x_dt);
                float xhi = load_elem(X, (size_t)tok * K + k0 + 8 + l, x_dt);
                bg += xlo * ink2_fp4_e2m1_to_float(g0 >> (l * 4)) + xhi * ink2_fp4_e2m1_to_float(g1 >> (l * 4));
                bu += xlo * ink2_fp4_e2m1_to_float(u0 >> (l * 4)) + xhi * ink2_fp4_e2m1_to_float(u1 >> (l * 4));
            }
            g_tot += bg * gs;
            u_tot += bu * us;
        }
        float sig = 1.0f / (1.0f + expf(-g_tot));
        store_elem(InterOut, (size_t)s_slots[rm] * I + jl, inter_dt, ink2_softcap(g_tot, gate_softcap) * sig * ink2_softcap(u_tot, up_softcap));
    }
#endif
}

extern "C" __global__ void inkling2_moe_nvfp4_down_grouped_tc_kernel(
    const uint8_t* InterIn,
    const uint8_t* W2QData,
    const uint8_t* W2Scales,
    const float* W2ExpertScales,
    const float* Weights,
    const uint32_t* TileExpert,
    const uint32_t* TileMStart,
    const uint32_t* TileMCount,
    const uint32_t* TotalTiles,
    const uint32_t* SortedSlots,
    float* OutF32,
    uint32_t top_k,
    uint32_t H,
    uint32_t I,
    int inter_dt
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= TotalTiles[0]) return;

    uint32_t wid = threadIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t tid = wid * 32u + lane;

    uint32_t eid = TileExpert[tile_idx];
    uint32_t m_start = TileMStart[tile_idx];
    uint32_t tile_m = TileMCount[tile_idx];
    float exp_sc = W2ExpertScales[eid];

    __shared__ uint32_t s_slots[16];
    __shared__ uint32_t s_toks[16];
    __shared__ float s_weights[16];
    if (tid < 16u) {
        if (tid < tile_m) {
            uint32_t sl = SortedSlots[m_start + tid];
            s_slots[tid] = sl;
            s_toks[tid] = sl / top_k;
            s_weights[tid] = Weights[sl];
        } else {
            s_slots[tid] = 0u;
            s_toks[tid] = 0u;
            s_weights[tid] = 0.0f;
        }
    }
    __syncthreads();

    uint32_t col0 = blockIdx.x * 32u;
    uint32_t nb = I >> 4;
    size_t q_stride = (size_t)(I >> 1);
    uint32_t ar = tid >> 3;
    uint32_t ac4 = (tid & 7u) << 2;
    uint32_t br = tid >> 2;
    uint32_t bc8 = (tid & 3u) << 3;
    uint32_t w_row = eid * H + col0 + br;
    bool w_valid = (col0 + br) < H;
    const uint32_t* qd_row = w_valid ? (const uint32_t*)(W2QData + (size_t)w_row * q_stride) : (const uint32_t*)W2QData;
    const uint8_t* sc_row = w_valid ? (W2Scales + (size_t)w_row * nb) : W2Scales;

    __shared__ uint16_t As16[16][40];
    __shared__ uint16_t Bs16[32][40];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    float c_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < I; k0 += 32u) {
        if (ar < tile_m) {
            size_t ib = (size_t)s_slots[ar] * I + k0 + ac4;
            for (uint32_t i = 0u; i < 4u; i++) {
                As16[ar][ac4 + i] = f32_to_f16_bits(load_elem(InterIn, ib + i, inter_dt));
            }
        } else {
            for (uint32_t i = 0u; i < 4u; i++) As16[ar][ac4 + i] = 0u;
        }

        if (w_valid) {
            uint32_t gk = k0 + bc8;
            float sc = ink2_fp8_e4m3_to_float(sc_row[gk >> 4]) * exp_sc;
            uint32_t p = qd_row[gk >> 3];
            for (int i = 0; i < 8; i++) {
                Bs16[br][bc8 + i] = f32_to_f16_bits(sc * ink2_fp4_e2m1_to_float(p >> (i * 4)));
            }
        } else {
            for (int i = 0; i < 8; i++) Bs16[br][bc8 + i] = 0u;
        }
        __syncthreads();

        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            uint32_t a0 = *(const uint32_t*)&As16[grp][kk + t4 * 2u];
            uint32_t a1 = *(const uint32_t*)&As16[grp + 8u][kk + t4 * 2u];
            uint32_t a2 = *(const uint32_t*)&As16[grp][kk + t4 * 2u + 8u];
            uint32_t a3 = *(const uint32_t*)&As16[grp + 8u][kk + t4 * 2u + 8u];
            uint32_t bcol = wid * 8u + grp;
            uint32_t b0 = *(const uint32_t*)&Bs16[bcol][kk + t4 * 2u];
            uint32_t b1 = *(const uint32_t*)&Bs16[bcol][kk + t4 * 2u + 8u];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(c_acc[0]), "=f"(c_acc[1]), "=f"(c_acc[2]), "=f"(c_acc[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                  "f"(c_acc[0]), "f"(c_acc[1]), "f"(c_acc[2]), "f"(c_acc[3])
            );
        }
        __syncthreads();
    }

    uint32_t c_even = col0 + wid * 8u + t4 * 2u;
    uint32_t c_odd = c_even + 1u;
    if (grp < tile_m) {
        size_t base = (size_t)s_toks[grp] * H;
        float wt = s_weights[grp];
        if (c_even < H) atomicAdd(&OutF32[base + c_even], c_acc[0] * wt);
        if (c_odd < H) atomicAdd(&OutF32[base + c_odd], c_acc[1] * wt);
    }
    if ((grp + 8u) < tile_m) {
        size_t base = (size_t)s_toks[grp + 8u] * H;
        float wt = s_weights[grp + 8u];
        if (c_even < H) atomicAdd(&OutF32[base + c_even], c_acc[2] * wt);
        if (c_odd < H) atomicAdd(&OutF32[base + c_odd], c_acc[3] * wt);
    }
#else
    if (tid < 32u && (col0 + tid) < H) {
        uint32_t col = col0 + tid;
        const uint32_t* qw = (const uint32_t*)(W2QData + (size_t)(eid * H + col) * q_stride);
        const uint8_t* sw = W2Scales + (size_t)(eid * H + col) * nb;
        for (uint32_t rm = 0u; rm < tile_m; rm++) {
            uint32_t sl = s_slots[rm];
            float dot = 0.0f;
            for (uint32_t b = 0u; b < nb; b++) {
                float sc = ink2_fp8_e4m3_to_float(sw[b]) * exp_sc;
                uint32_t p0 = qw[b * 2u], p1 = qw[b * 2u + 1u];
                float bs = 0.0f;
                for (int l = 0; l < 8; l++) {
                    bs += load_elem(InterIn, (size_t)sl * I + b * 16u + l, inter_dt) * ink2_fp4_e2m1_to_float(p0 >> (l * 4))
                        + load_elem(InterIn, (size_t)sl * I + b * 16u + 8 + l, inter_dt) * ink2_fp4_e2m1_to_float(p1 >> (l * 4));
                }
                dot += bs * sc;
            }
            atomicAdd(&OutF32[(size_t)s_toks[rm] * H + col], dot * s_weights[rm]);
        }
    }
#endif
}

__device__ __forceinline__ void ink2_mxfp8_load_a_tile16x64(
    uint16_t (*As16)[72],
    const uint8_t* Src,
    const uint32_t* s_idxs,
    uint32_t tile_m,
    uint32_t k0,
    uint32_t tid,
    uint32_t K,
    int dt
) {
    uint32_t ar = tid >> 3;
    uint32_t ac8 = (tid & 7u) << 3;
    uint32_t gk = k0 + ac8;
    if (ar < tile_m) {
        if (gk < K) {
            uint32_t idx = s_idxs[ar];
            if (dt == DTYPE_F16 && (K & 7u) == 0u && (((uint64_t)Src & 15u) == 0u)) {
                *(uint4*)&As16[ar][ac8] = *(const uint4*)(Src + ((size_t)idx * K + gk) * 2u);
            } else if (dt == DTYPE_BF16 && (K & 7u) == 0u && (((uint64_t)Src & 15u) == 0u)) {
                uint4 r = *(const uint4*)(Src + ((size_t)idx * K + gk) * 2u);
                *(uint4*)&As16[ar][ac8] = make_uint4(
                    ink2_bf16x2_to_half2(r.x),
                    ink2_bf16x2_to_half2(r.y),
                    ink2_bf16x2_to_half2(r.z),
                    ink2_bf16x2_to_half2(r.w)
                );
            } else {
                for (uint32_t i = 0u; i < 8u; i++) {
                    As16[ar][ac8 + i] = f32_to_f16_bits(load_elem(Src, (size_t)idx * K + gk + i, dt));
                }
            }
        } else {
            *(uint4*)&As16[ar][ac8] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__device__ __forceinline__ void ink2_mxfp8_load_b_tile64x64(
    uint16_t (*Bs16)[72],
    const uint8_t* W_fp8,
    const uint8_t* W_scales,
    uint32_t w_row_base,
    uint32_t col0,
    uint32_t N_total,
    uint32_t k0,
    uint32_t tid,
    uint32_t K,
    uint32_t nb
) {
    uint32_t bc16 = (tid & 3u) << 4;
    uint32_t wgk = k0 + bc16;
    #pragma unroll
    for (uint32_t c = 0u; c < 2u; c++) {
        uint32_t br = (tid >> 2) + c * 32u;
        if ((col0 + br) < N_total && wgk < K) {
            uint32_t w_row = w_row_base + br;
            const uint8_t* row_ptr = W_fp8 + (size_t)w_row * K + wgk;
            uint32_t r0x, r0y, r1x, r1y;
            if ((((uint64_t)row_ptr & 15u) == 0u)) {
                uint4 q = *(const uint4*)row_ptr;
                r0x = q.x; r0y = q.y; r1x = q.z; r1y = q.w;
            } else {
                const uint2* p2 = (const uint2*)row_ptr;
                uint2 a = p2[0], b = p2[1];
                r0x = a.x; r0y = a.y; r1x = b.x; r1y = b.y;
            }
            uint16_t sc16 = f32_to_f16_bits(ink2_e8m0_to_float(W_scales[(size_t)w_row * nb + (wgk >> 5)]));
            uint32_t sc_h2 = (uint32_t)sc16 | ((uint32_t)sc16 << 16);
            uint32_t h0 = ink2_fp8x2_to_half2((uint16_t)(r0x & 0xFFFFu));
            uint32_t h1 = ink2_fp8x2_to_half2((uint16_t)(r0x >> 16));
            uint32_t h2 = ink2_fp8x2_to_half2((uint16_t)(r0y & 0xFFFFu));
            uint32_t h3 = ink2_fp8x2_to_half2((uint16_t)(r0y >> 16));
            uint32_t h4 = ink2_fp8x2_to_half2((uint16_t)(r1x & 0xFFFFu));
            uint32_t h5 = ink2_fp8x2_to_half2((uint16_t)(r1x >> 16));
            uint32_t h6 = ink2_fp8x2_to_half2((uint16_t)(r1y & 0xFFFFu));
            uint32_t h7 = ink2_fp8x2_to_half2((uint16_t)(r1y >> 16));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0) : "r"(h0), "r"(sc_h2));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1) : "r"(h1), "r"(sc_h2));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h2) : "r"(h2), "r"(sc_h2));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h3) : "r"(h3), "r"(sc_h2));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h4) : "r"(h4), "r"(sc_h2));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h5) : "r"(h5), "r"(sc_h2));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h6) : "r"(h6), "r"(sc_h2));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h7) : "r"(h7), "r"(sc_h2));
            *(uint4*)&Bs16[br][bc16] = make_uint4(h0, h1, h2, h3);
            *(uint4*)&Bs16[br][bc16 + 8u] = make_uint4(h4, h5, h6, h7);
        } else {
            *(uint4*)&Bs16[br][bc16] = make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)&Bs16[br][bc16 + 8u] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

extern "C" __global__ void inkling2_moe_mxfp8_gate_up_grouped_tc_kernel(
    const uint8_t* X,
    const uint8_t* W13Fp8,
    const uint8_t* W13Scales,
    const uint32_t* TileExpert,
    const uint32_t* TileMStart,
    const uint32_t* TileMCount,
    const uint32_t* TotalTiles,
    const uint32_t* SortedSlots,
    uint8_t* InterOut,
    uint32_t top_k,
    uint32_t I,
    uint32_t K,
    float gate_softcap,
    float up_softcap,
    int x_dt,
    int inter_dt
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= TotalTiles[0]) return;

    uint32_t wid = threadIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t tid = wid * 32u + lane;

    uint32_t eid = TileExpert[tile_idx];
    uint32_t m_start = TileMStart[tile_idx];
    uint32_t tile_m = TileMCount[tile_idx];

    __shared__ uint32_t s_slots[16];
    __shared__ uint32_t s_toks[16];
    if (tid < 16u) {
        if (tid < tile_m) {
            uint32_t sl = SortedSlots[m_start + tid];
            s_slots[tid] = sl;
            s_toks[tid] = sl / top_k;
        } else {
            s_slots[tid] = 0u;
            s_toks[tid] = 0u;
        }
    }
    __syncthreads();

    uint32_t j0 = blockIdx.x * 32u;
    uint32_t col0 = j0 * 2u;
    uint32_t nb = K >> 5;

    __shared__ uint16_t As16[16][72];
    __shared__ uint16_t Bs16[64][72];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    {
        uint32_t ar = tid >> 3;
        uint32_t ac8 = (tid & 7u) << 3;
        if (ar >= tile_m) {
            *(uint4*)&As16[ar][ac8] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t w_row_base = eid * (2u * I) + col0;

    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        ink2_mxfp8_load_a_tile16x64(As16, X, s_toks, tile_m, k0, tid, K, x_dt);
        ink2_mxfp8_load_b_tile64x64(Bs16, W13Fp8, W13Scales, w_row_base, col0, 2u * I, k0, tid, K, nb);
        __syncthreads();

        for (uint32_t kk = 0u; kk < 64u && (k0 + kk) < K; kk += 16u) {
            uint32_t a0 = *(const uint32_t*)&As16[grp][kk + t4 * 2u];
            uint32_t a1 = (tile_m > 8u) ? *(const uint32_t*)&As16[grp + 8u][kk + t4 * 2u] : 0u;
            uint32_t a2 = *(const uint32_t*)&As16[grp][kk + t4 * 2u + 8u];
            uint32_t a3 = (tile_m > 8u) ? *(const uint32_t*)&As16[grp + 8u][kk + t4 * 2u + 8u] : 0u;

            uint32_t bcol0 = wid * 16u + grp;
            uint32_t b0_0 = *(const uint32_t*)&Bs16[bcol0][kk + t4 * 2u];
            uint32_t b0_1 = *(const uint32_t*)&Bs16[bcol0][kk + t4 * 2u + 8u];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(acc0[0]), "=f"(acc0[1]), "=f"(acc0[2]), "=f"(acc0[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b0_1),
                  "f"(acc0[0]), "f"(acc0[1]), "f"(acc0[2]), "f"(acc0[3])
            );

            uint32_t bcol1 = bcol0 + 8u;
            uint32_t b1_0 = *(const uint32_t*)&Bs16[bcol1][kk + t4 * 2u];
            uint32_t b1_1 = *(const uint32_t*)&Bs16[bcol1][kk + t4 * 2u + 8u];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(acc1[0]), "=f"(acc1[1]), "=f"(acc1[2]), "=f"(acc1[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1),
                  "f"(acc1[0]), "f"(acc1[1]), "f"(acc1[2]), "f"(acc1[3])
            );
        }
        __syncthreads();
    }

    uint32_t j_a = j0 + wid * 8u + t4;
    uint32_t j_b = j_a + 4u;
    if (grp < tile_m) {
        size_t base = (size_t)s_slots[grp] * I;
        if (j_a < I) {
            float sig0 = 1.0f / (1.0f + expf(-acc0[0]));
            float act0 = ink2_softcap(acc0[0], gate_softcap) * sig0 * ink2_softcap(acc0[1], up_softcap);
            store_elem(InterOut, base + j_a, inter_dt, act0);
        }
        if (j_b < I) {
            float sig1 = 1.0f / (1.0f + expf(-acc1[0]));
            float act1 = ink2_softcap(acc1[0], gate_softcap) * sig1 * ink2_softcap(acc1[1], up_softcap);
            store_elem(InterOut, base + j_b, inter_dt, act1);
        }
    }
    if ((grp + 8u) < tile_m) {
        size_t base = (size_t)s_slots[grp + 8u] * I;
        if (j_a < I) {
            float sig0 = 1.0f / (1.0f + expf(-acc0[2]));
            float act0 = ink2_softcap(acc0[2], gate_softcap) * sig0 * ink2_softcap(acc0[3], up_softcap);
            store_elem(InterOut, base + j_a, inter_dt, act0);
        }
        if (j_b < I) {
            float sig1 = 1.0f / (1.0f + expf(-acc1[2]));
            float act1 = ink2_softcap(acc1[2], gate_softcap) * sig1 * ink2_softcap(acc1[3], up_softcap);
            store_elem(InterOut, base + j_b, inter_dt, act1);
        }
    }
#else
    if (tid < 32u && (j0 + tid) < I) {
        uint32_t jl = j0 + tid;
        uint32_t row_g = eid * (2u * I) + 2u * jl;
        const uint32_t* wg = (const uint32_t*)(W13Fp8 + (size_t)row_g * K);
        const uint32_t* wu = (const uint32_t*)(W13Fp8 + (size_t)(row_g + 1u) * K);
        for (uint32_t rm = 0u; rm < tile_m; rm++) {
            float gt = 0.0f, ut = 0.0f;
            for (uint32_t b = 0u; b < nb; b++) {
                float gs = ink2_e8m0_to_float(W13Scales[(size_t)row_g * nb + b]);
                float us = ink2_e8m0_to_float(W13Scales[(size_t)(row_g + 1u) * nb + b]);
                float bg = 0.0f, bu = 0.0f;
                for (uint32_t w = 0u; w < 8u; w++) {
                    uint32_t gp = wg[b * 8u + w], up = wu[b * 8u + w];
                    for (uint32_t q = 0u; q < 4u; q++) {
                        float xv = load_elem(X, (size_t)s_toks[rm] * K + b * 32u + w * 4u + q, x_dt);
                        bg += xv * ink2_fp8_e4m3_to_float((gp >> (q * 8u)) & 0xFFu);
                        bu += xv * ink2_fp8_e4m3_to_float((up >> (q * 8u)) & 0xFFu);
                    }
                }
                gt += bg * gs; ut += bu * us;
            }
            float sig = 1.0f / (1.0f + expf(-gt));
            store_elem(InterOut, (size_t)s_slots[rm] * I + jl, inter_dt, ink2_softcap(gt, gate_softcap) * sig * ink2_softcap(ut, up_softcap));
        }
    }
#endif
}

extern "C" __global__ void inkling2_moe_mxfp8_down_grouped_tc_kernel(
    const uint8_t* InterIn,
    const uint8_t* W2Fp8,
    const uint8_t* W2Scales,
    const float* Weights,
    const uint32_t* TileExpert,
    const uint32_t* TileMStart,
    const uint32_t* TileMCount,
    const uint32_t* TotalTiles,
    const uint32_t* SortedSlots,
    float* OutF32,
    uint32_t top_k,
    uint32_t H,
    uint32_t I,
    int inter_dt
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= TotalTiles[0]) return;

    uint32_t wid = threadIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t tid = wid * 32u + lane;

    uint32_t eid = TileExpert[tile_idx];
    uint32_t m_start = TileMStart[tile_idx];
    uint32_t tile_m = TileMCount[tile_idx];

    __shared__ uint32_t s_slots[16];
    __shared__ uint32_t s_toks[16];
    __shared__ float s_weights[16];
    if (tid < 16u) {
        if (tid < tile_m) {
            uint32_t sl = SortedSlots[m_start + tid];
            s_slots[tid] = sl;
            s_toks[tid] = sl / top_k;
            s_weights[tid] = Weights[sl];
        } else {
            s_slots[tid] = 0u;
            s_toks[tid] = 0u;
            s_weights[tid] = 0.0f;
        }
    }
    __syncthreads();

    uint32_t col0 = blockIdx.x * 64u;
    uint32_t nb = I >> 5;

    __shared__ uint16_t As16[16][72];
    __shared__ uint16_t Bs16[64][72];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    {
        uint32_t ar = tid >> 3;
        uint32_t ac8 = (tid & 7u) << 3;
        if (ar >= tile_m) {
            *(uint4*)&As16[ar][ac8] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t w_row_base = eid * H + col0;

    for (uint32_t k0 = 0u; k0 < I; k0 += 64u) {
        ink2_mxfp8_load_a_tile16x64(As16, InterIn, s_slots, tile_m, k0, tid, I, inter_dt);
        ink2_mxfp8_load_b_tile64x64(Bs16, W2Fp8, W2Scales, w_row_base, col0, H, k0, tid, I, nb);
        __syncthreads();

        for (uint32_t kk = 0u; kk < 64u && (k0 + kk) < I; kk += 16u) {
            uint32_t a0 = *(const uint32_t*)&As16[grp][kk + t4 * 2u];
            uint32_t a1 = (tile_m > 8u) ? *(const uint32_t*)&As16[grp + 8u][kk + t4 * 2u] : 0u;
            uint32_t a2 = *(const uint32_t*)&As16[grp][kk + t4 * 2u + 8u];
            uint32_t a3 = (tile_m > 8u) ? *(const uint32_t*)&As16[grp + 8u][kk + t4 * 2u + 8u] : 0u;

            uint32_t bcol0 = wid * 16u + grp;
            uint32_t b0_0 = *(const uint32_t*)&Bs16[bcol0][kk + t4 * 2u];
            uint32_t b0_1 = *(const uint32_t*)&Bs16[bcol0][kk + t4 * 2u + 8u];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(acc0[0]), "=f"(acc0[1]), "=f"(acc0[2]), "=f"(acc0[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b0_1),
                  "f"(acc0[0]), "f"(acc0[1]), "f"(acc0[2]), "f"(acc0[3])
            );

            uint32_t bcol1 = bcol0 + 8u;
            uint32_t b1_0 = *(const uint32_t*)&Bs16[bcol1][kk + t4 * 2u];
            uint32_t b1_1 = *(const uint32_t*)&Bs16[bcol1][kk + t4 * 2u + 8u];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(acc1[0]), "=f"(acc1[1]), "=f"(acc1[2]), "=f"(acc1[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1),
                  "f"(acc1[0]), "f"(acc1[1]), "f"(acc1[2]), "f"(acc1[3])
            );
        }
        __syncthreads();
    }

    uint32_t c0 = col0 + wid * 16u + t4 * 2u;
    uint32_t c1 = c0 + 8u;
    if (grp < tile_m) {
        size_t base = (size_t)s_toks[grp] * H;
        float wt = s_weights[grp];
        if (c0 < H) atomicAdd(&OutF32[base + c0], acc0[0] * wt);
        if ((c0 + 1u) < H) atomicAdd(&OutF32[base + c0 + 1u], acc0[1] * wt);
        if (c1 < H) atomicAdd(&OutF32[base + c1], acc1[0] * wt);
        if ((c1 + 1u) < H) atomicAdd(&OutF32[base + c1 + 1u], acc1[1] * wt);
    }
    if ((grp + 8u) < tile_m) {
        size_t base = (size_t)s_toks[grp + 8u] * H;
        float wt = s_weights[grp + 8u];
        if (c0 < H) atomicAdd(&OutF32[base + c0], acc0[2] * wt);
        if ((c0 + 1u) < H) atomicAdd(&OutF32[base + c0 + 1u], acc0[3] * wt);
        if (c1 < H) atomicAdd(&OutF32[base + c1], acc1[2] * wt);
        if ((c1 + 1u) < H) atomicAdd(&OutF32[base + c1 + 1u], acc1[3] * wt);
    }
#else
    if (tid < 64u && (col0 + tid) < H) {
        uint32_t col = col0 + tid;
        const uint32_t* wp = (const uint32_t*)(W2Fp8 + (size_t)(eid * H + col) * I);
        for (uint32_t rm = 0u; rm < tile_m; rm++) {
            float dot = 0.0f;
            for (uint32_t b = 0u; b < nb; b++) {
                float sc = ink2_e8m0_to_float(W2Scales[(size_t)(eid * H + col) * nb + b]);
                float bs = 0.0f;
                for (uint32_t w = 0u; w < 8u; w++) {
                    uint32_t vp = wp[b * 8u + w];
                    for (uint32_t q = 0u; q < 4u; q++) {
                        bs += load_elem(InterIn, (size_t)s_slots[rm] * I + b * 32u + w * 4u + q, inter_dt)
                            * ink2_fp8_e4m3_to_float((vp >> (q * 8u)) & 0xFFu);
                    }
                }
                dot += bs * sc;
            }
            atomicAdd(&OutF32[(size_t)s_toks[rm] * H + col], dot * s_weights[rm]);
        }
    }
#endif
}

// ============================================================================
// Marlin-NVFP4 Repack + Split-K Small-Batch Decode + Grouped Tensor-Core
// ============================================================================
extern "C" __global__ void inkling2_cast_to_f16_kernel(
    const uint8_t* __restrict__ Src,
    uint16_t* __restrict__ Dst,
    uint32_t n_elems,
    int src_dt
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (src_dt == DTYPE_BF16 && ((n_elems & 7u) == 0u) && (((uint64_t)Src & 15u) == 0u) && (((uint64_t)Dst & 15u) == 0u)) {
        uint32_t n8 = n_elems >> 3;
        if (tid < n8) {
            uint4 r = ((const uint4*)Src)[tid];
            ((uint4*)Dst)[tid] = make_uint4(
                ink2_bf16x2_to_half2(r.x),
                ink2_bf16x2_to_half2(r.y),
                ink2_bf16x2_to_half2(r.z),
                ink2_bf16x2_to_half2(r.w)
            );
        }
        return;
    }
    if (tid < n_elems) {
        Dst[tid] = f32_to_f16_bits(load_elem(Src, tid, src_dt));
    }
}

extern "C" __global__ void repack_ink2_nvfp4_to_marlin_kernel(
    const uint8_t* QData,
    const uint8_t* Scales,
    uint32_t* OutPacked,
    uint8_t* OutScalesT,
    uint32_t E,
    uint32_t N,
    uint32_t K
) {
    uint32_t nb = blockIdx.x;
    uint32_t kb = blockIdx.y;
    uint32_t eid = blockIdx.z;
    uint32_t lane = threadIdx.x;
    uint32_t k_tiles = gridDim.y;
    uint32_t n_tiles = gridDim.x;
    if (eid >= E || nb >= n_tiles || kb >= k_tiles) return;

    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t k0 = kb * 16u + t4 * 2u;
    uint32_t n0 = nb * 16u + grp;
    uint32_t n1 = n0 + 8u;
    size_t row_bytes = (size_t)(K >> 1);
    const uint8_t* e_qd = QData + (size_t)eid * N * row_bytes;

    uint8_t b0 = e_qd[(size_t)n0 * row_bytes + (k0 >> 1)];
    uint8_t b1 = e_qd[(size_t)n0 * row_bytes + ((k0 + 8u) >> 1)];
    uint8_t b2 = e_qd[(size_t)n1 * row_bytes + (k0 >> 1)];
    uint8_t b3 = e_qd[(size_t)n1 * row_bytes + ((k0 + 8u) >> 1)];
    uint32_t packed = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);

    if ((K & 63u) == 0u) {
        uint32_t kb4_tiles = k_tiles >> 2;
        uint32_t kb4 = kb >> 2;
        uint32_t sub = kb & 3u;
        OutPacked[((((size_t)eid * n_tiles + nb) * kb4_tiles + kb4) * 32u + lane) * 4u + sub] = packed;
        if (lane < 16u) {
            uint32_t col = nb * 16u + lane;
            OutScalesT[((((size_t)eid * n_tiles + nb) * kb4_tiles + kb4) * 16u + lane) * 4u + sub] =
                Scales[((size_t)eid * N + col) * k_tiles + kb];
        }
    } else {
        OutPacked[(((size_t)eid * k_tiles + kb) * n_tiles + nb) * 32u + lane] = packed;
        if (lane < 16u) {
            uint32_t col = nb * 16u + lane;
            OutScalesT[((size_t)eid * k_tiles + kb) * N + col] = Scales[((size_t)eid * N + col) * k_tiles + kb];
        }
    }
}

__device__ __forceinline__ void marlin_load_row_to_f16_smem(
    uint16_t* s_dst,
    const uint8_t* src_row,
    uint32_t K,
    uint32_t tid,
    uint32_t num_threads,
    int dt
) {
    if (dt == DTYPE_F16 && (K & 7u) == 0u && (((uint64_t)src_row & 15u) == 0u)) {
        const uint4* sp = (const uint4*)src_row;
        uint4* dp = (uint4*)s_dst;
        uint32_t k8 = K >> 3;
        for (uint32_t i = tid; i < k8; i += num_threads) dp[i] = sp[i];
    } else if (dt == DTYPE_BF16 && (K & 7u) == 0u && (((uint64_t)src_row & 15u) == 0u)) {
        const uint4* sp = (const uint4*)src_row;
        uint4* dp = (uint4*)s_dst;
        uint32_t k8 = K >> 3;
        for (uint32_t i = tid; i < k8; i += num_threads) {
            uint4 r = sp[i];
            dp[i] = make_uint4(
                ink2_bf16x2_to_half2(r.x),
                ink2_bf16x2_to_half2(r.y),
                ink2_bf16x2_to_half2(r.z),
                ink2_bf16x2_to_half2(r.w)
            );
        }
    } else {
        for (uint32_t k = tid; k < K; k += num_threads) {
            s_dst[k] = f32_to_f16_bits(load_elem(src_row, k, dt));
        }
    }
}

__device__ __forceinline__ void marlin_mma_m1_q4(
    uint4 q_vec,
    uint32_t sc0_pack,
    uint32_t sc1_pack,
    const uint32_t a0[4],
    const uint32_t a2[4],
    float acc0[4],
    float acc1[4]
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t qs[4] = { q_vec.x, q_vec.y, q_vec.z, q_vec.w };
    #pragma unroll
    for (uint32_t sub = 0u; sub < 4u; sub++) {
        uint32_t q = qs[sub];
        uint32_t sc0 = ink2_fp8_to_half2_splat((uint8_t)((sc0_pack >> (sub * 8u)) & 0xFFu));
        uint32_t sc1 = ink2_fp8_to_half2_splat((uint8_t)((sc1_pack >> (sub * 8u)) & 0xFFu));

        uint32_t h0_lo = ink2_fp4x2_to_half2(q & 0xFFu);
        uint32_t h0_hi = ink2_fp4x2_to_half2((q >> 8) & 0xFFu);
        uint32_t h1_lo = ink2_fp4x2_to_half2((q >> 16) & 0xFFu);
        uint32_t h1_hi = ink2_fp4x2_to_half2(q >> 24);
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0_lo) : "r"(h0_lo), "r"(sc0));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0_hi) : "r"(h0_hi), "r"(sc0));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1_lo) : "r"(h1_lo), "r"(sc1));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1_hi) : "r"(h1_hi), "r"(sc1));

        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=f"(acc0[0]), "=f"(acc0[1]), "=f"(acc0[2]), "=f"(acc0[3])
            : "r"(a0[sub]), "r"(0u), "r"(a2[sub]), "r"(0u), "r"(h0_lo), "r"(h0_hi),
              "f"(acc0[0]), "f"(acc0[1]), "f"(acc0[2]), "f"(acc0[3])
        );
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=f"(acc1[0]), "=f"(acc1[1]), "=f"(acc1[2]), "=f"(acc1[3])
            : "r"(a0[sub]), "r"(0u), "r"(a2[sub]), "r"(0u), "r"(h1_lo), "r"(h1_hi),
              "f"(acc1[0]), "f"(acc1[1]), "f"(acc1[2]), "f"(acc1[3])
        );
    }
#endif
}

extern "C" __global__ void inkling2_moe_nvfp4_marlin_gate_up_m1(
    const uint8_t* X,
    const uint32_t* W13Packed,
    const uint8_t* W13ScalesT,
    const float* W13ExpertScales,
    const uint32_t* ExpertIds,
    uint8_t* InterOut,
    uint32_t T,
    uint32_t top_k,
    uint32_t I,
    uint32_t K,
    float gate_softcap,
    float up_softcap,
    int x_dt,
    int inter_dt
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint16_t s_x_f16[];
    __shared__ float s_red[4][64];
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t slot = blockIdx.y;
    if (slot >= T * top_k) return;

    uint32_t tok = slot / top_k;
    size_t x_elem_sz = (x_dt == DTYPE_F32) ? 4u : ((x_dt == DTYPE_F16 || x_dt == DTYPE_BF16) ? 2u : 1u);
    marlin_load_row_to_f16_smem(s_x_f16, X + (size_t)tok * K * x_elem_sz, K, tid, 128u, x_dt);
    __syncthreads();

    uint32_t j0 = blockIdx.x * 32u;
    if (j0 >= I) return;
    uint32_t eid = ExpertIds[slot];
    float exp_sc = W13ExpertScales[eid];
    uint32_t k_tiles = K >> 4;
    uint32_t n_tiles = (2u * I) >> 4;
    uint32_t col0 = j0 * 2u;
    uint32_t nb0 = col0 >> 4;

    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    float acc[8][4];
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
    }

    if ((K & 63u) == 0u) {
        uint32_t kb4_tiles = k_tiles >> 2;
        const uint4* ew4 = (const uint4*)W13Packed + (size_t)eid * n_tiles * kb4_tiles * 32u;
        const uint32_t* es4 = (const uint32_t*)W13ScalesT + (size_t)eid * n_tiles * kb4_tiles * 16u;
        bool valid_nb[4];
        uint4 cur_q[4];
        uint32_t cur_sc0[4], cur_sc1[4];
        #pragma unroll
        for (uint32_t no = 0u; no < 4u; no++) {
            uint32_t nb = nb0 + no;
            valid_nb[no] = (nb < n_tiles) && (wid < kb4_tiles);
            if (valid_nb[no]) {
                cur_q[no] = ew4[((size_t)nb * kb4_tiles + wid) * 32u + lane];
                size_t sc_off = ((size_t)nb * kb4_tiles + wid) * 16u + grp;
                cur_sc0[no] = es4[sc_off];
                cur_sc1[no] = es4[sc_off + 8u];
            }
        }
        for (uint32_t kb4 = wid; kb4 < kb4_tiles; kb4 += 4u) {
            uint32_t next_kb4 = kb4 + 4u;
            uint4 next_q[4];
            uint32_t next_sc0[4], next_sc1[4];
            if (next_kb4 < kb4_tiles) {
                #pragma unroll
                for (uint32_t no = 0u; no < 4u; no++) {
                    if (nb0 + no < n_tiles) {
                        uint32_t nb = nb0 + no;
                        next_q[no] = ew4[((size_t)nb * kb4_tiles + next_kb4) * 32u + lane];
                        size_t sc_off = ((size_t)nb * kb4_tiles + next_kb4) * 16u + grp;
                        next_sc0[no] = es4[sc_off];
                        next_sc1[no] = es4[sc_off + 8u];
                    }
                }
            }
            uint32_t a0[4] = {0u, 0u, 0u, 0u};
            uint32_t a2[4] = {0u, 0u, 0u, 0u};
            if (grp == 0u) {
                uint32_t base_k = kb4 * 64u + t4 * 2u;
                #pragma unroll
                for (uint32_t sub = 0u; sub < 4u; sub++) {
                    a0[sub] = *(const uint32_t*)&s_x_f16[base_k + sub * 16u];
                    a2[sub] = *(const uint32_t*)&s_x_f16[base_k + sub * 16u + 8u];
                }
            }
            #pragma unroll
            for (uint32_t no = 0u; no < 4u; no++) {
                if (nb0 + no < n_tiles) {
                    marlin_mma_m1_q4(cur_q[no], cur_sc0[no], cur_sc1[no], a0, a2, acc[no * 2u], acc[no * 2u + 1u]);
                }
            }
            if (next_kb4 < kb4_tiles) {
                #pragma unroll
                for (uint32_t no = 0u; no < 4u; no++) {
                    cur_q[no] = next_q[no];
                    cur_sc0[no] = next_sc0[no];
                    cur_sc1[no] = next_sc1[no];
                }
            }
        }
    } else {
        const uint32_t* ew = W13Packed + (size_t)eid * k_tiles * n_tiles * 32u;
        const uint8_t* es = W13ScalesT + (size_t)eid * k_tiles * (2u * I);

        for (uint32_t kb = wid; kb < k_tiles; kb += 4u) {
            uint32_t a0 = 0u, a2 = 0u;
            if (grp == 0u) {
                a0 = *(const uint32_t*)&s_x_f16[kb * 16u + t4 * 2u];
                a2 = *(const uint32_t*)&s_x_f16[kb * 16u + 8u + t4 * 2u];
            }
            const uint32_t* kw = ew + (size_t)kb * n_tiles * 32u;
            const uint8_t* ks = es + (size_t)kb * (2u * I);
            #pragma unroll
            for (uint32_t no = 0u; no < 4u; no++) {
                uint32_t nb = nb0 + no;
                if (nb >= n_tiles) break;
                uint32_t q = kw[(size_t)nb * 32u + lane];
                uint32_t c_c0 = nb * 16u + grp;
                uint32_t c_c1 = c_c0 + 8u;
                uint32_t sc0 = ink2_fp8_to_half2_splat(ks[c_c0]);
                uint32_t sc1 = ink2_fp8_to_half2_splat(ks[c_c1]);

                uint32_t h0_lo = ink2_fp4x2_to_half2(q & 0xFFu);
                uint32_t h0_hi = ink2_fp4x2_to_half2((q >> 8) & 0xFFu);
                uint32_t h1_lo = ink2_fp4x2_to_half2((q >> 16) & 0xFFu);
                uint32_t h1_hi = ink2_fp4x2_to_half2(q >> 24);
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0_lo) : "r"(h0_lo), "r"(sc0));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0_hi) : "r"(h0_hi), "r"(sc0));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1_lo) : "r"(h1_lo), "r"(sc1));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1_hi) : "r"(h1_hi), "r"(sc1));

                uint32_t m0 = no * 2u;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(acc[m0][0]), "=f"(acc[m0][1]), "=f"(acc[m0][2]), "=f"(acc[m0][3])
                    : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(h0_lo), "r"(h0_hi),
                      "f"(acc[m0][0]), "f"(acc[m0][1]), "f"(acc[m0][2]), "f"(acc[m0][3])
                );
                uint32_t m1 = m0 + 1u;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(acc[m1][0]), "=f"(acc[m1][1]), "=f"(acc[m1][2]), "=f"(acc[m1][3])
                    : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(h1_lo), "r"(h1_hi),
                      "f"(acc[m1][0]), "f"(acc[m1][1]), "f"(acc[m1][2]), "f"(acc[m1][3])
                );
            }
        }
    }

    if (grp == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; m++) {
            s_red[wid][m * 8u + t4 * 2u] = acc[m][0];
            s_red[wid][m * 8u + t4 * 2u + 1u] = acc[m][1];
        }
    }
    __syncthreads();

    if (wid == 0u) {
        uint32_t j = j0 + lane;
        if (j < I) {
            uint32_t col = lane * 2u;
            float g = (s_red[0][col] + s_red[1][col] + s_red[2][col] + s_red[3][col]) * exp_sc;
            float u = (s_red[0][col + 1u] + s_red[1][col + 1u] + s_red[2][col + 1u] + s_red[3][col + 1u]) * exp_sc;
            float sig = 1.0f / (1.0f + expf(-g));
            float act = ink2_softcap(g, gate_softcap) * sig * ink2_softcap(u, up_softcap);
            store_elem(InterOut, (size_t)slot * I + j, inter_dt, act);
        }
    }
#endif
}

extern "C" __global__ void inkling2_moe_nvfp4_marlin_down_m1(
    const uint8_t* InterIn,
    const uint32_t* W2Packed,
    const uint8_t* W2ScalesT,
    const float* W2ExpertScales,
    const uint32_t* ExpertIds,
    const float* Weights,
    uint8_t* Out,
    uint32_t T,
    uint32_t top_k,
    uint32_t H,
    uint32_t I,
    int inter_dt,
    int out_dt
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint16_t s_inter_f16[];
    __shared__ float s_red[4][16];
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t tok = blockIdx.y;
    uint32_t nb = blockIdx.x;
    uint32_t n0 = nb * 16u;
    if (tok >= T || n0 >= H) return;

    uint32_t k_tiles = I >> 4;
    uint32_t n_tiles = H >> 4;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    float out_acc0[2] = {0.0f, 0.0f};
    float out_acc1[2] = {0.0f, 0.0f};
    size_t i_elem_sz = (inter_dt == DTYPE_F32) ? 4u : ((inter_dt == DTYPE_F16 || inter_dt == DTYPE_BF16) ? 2u : 1u);

    for (uint32_t k = 0u; k < top_k; k++) {
        uint32_t slot = tok * top_k + k;
        marlin_load_row_to_f16_smem(s_inter_f16, InterIn + (size_t)slot * I * i_elem_sz, I, tid, 128u, inter_dt);
        __syncthreads();

        uint32_t eid = ExpertIds[slot];
        float wt_sc = Weights[slot] * W2ExpertScales[eid];
        float ka0[4] = {0,0,0,0};
        float ka1[4] = {0,0,0,0};

        if ((I & 63u) == 0u) {
            uint32_t kb4_tiles = k_tiles >> 2;
            const uint4* ew4 = (const uint4*)W2Packed + ((size_t)eid * n_tiles + nb) * kb4_tiles * 32u;
            const uint32_t* es4 = (const uint32_t*)W2ScalesT + ((size_t)eid * n_tiles + nb) * kb4_tiles * 16u;
            for (uint32_t kb4 = wid; kb4 < kb4_tiles; kb4 += 4u) {
                uint32_t a0[4] = {0u, 0u, 0u, 0u};
                uint32_t a2[4] = {0u, 0u, 0u, 0u};
                if (grp == 0u) {
                    uint32_t base_k = kb4 * 64u + t4 * 2u;
                    #pragma unroll
                    for (uint32_t sub = 0u; sub < 4u; sub++) {
                        a0[sub] = *(const uint32_t*)&s_inter_f16[base_k + sub * 16u];
                        a2[sub] = *(const uint32_t*)&s_inter_f16[base_k + sub * 16u + 8u];
                    }
                }
                uint4 qv = ew4[(size_t)kb4 * 32u + lane];
                uint32_t sc0_pack = es4[(size_t)kb4 * 16u + grp];
                uint32_t sc1_pack = es4[(size_t)kb4 * 16u + grp + 8u];
                marlin_mma_m1_q4(qv, sc0_pack, sc1_pack, a0, a2, ka0, ka1);
            }
        } else {
            const uint32_t* ew = W2Packed + (size_t)eid * k_tiles * n_tiles * 32u;
            const uint8_t* es = W2ScalesT + (size_t)eid * k_tiles * H;

            for (uint32_t kb = wid; kb < k_tiles; kb += 4u) {
                uint32_t a0 = 0u, a2 = 0u;
                if (grp == 0u) {
                    a0 = *(const uint32_t*)&s_inter_f16[kb * 16u + t4 * 2u];
                    a2 = *(const uint32_t*)&s_inter_f16[kb * 16u + 8u + t4 * 2u];
                }
                uint32_t q = ew[((size_t)kb * n_tiles + nb) * 32u + lane];
                const uint8_t* ks = es + (size_t)kb * H;
                uint32_t c_c0 = n0 + grp;
                uint32_t c_c1 = c_c0 + 8u;
                uint32_t sc0 = ink2_fp8_to_half2_splat(ks[c_c0]);
                uint32_t sc1 = ink2_fp8_to_half2_splat(ks[c_c1]);

                uint32_t h0_lo = ink2_fp4x2_to_half2(q & 0xFFu);
                uint32_t h0_hi = ink2_fp4x2_to_half2((q >> 8) & 0xFFu);
                uint32_t h1_lo = ink2_fp4x2_to_half2((q >> 16) & 0xFFu);
                uint32_t h1_hi = ink2_fp4x2_to_half2(q >> 24);
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0_lo) : "r"(h0_lo), "r"(sc0));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0_hi) : "r"(h0_hi), "r"(sc0));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1_lo) : "r"(h1_lo), "r"(sc1));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1_hi) : "r"(h1_hi), "r"(sc1));

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(ka0[0]), "=f"(ka0[1]), "=f"(ka0[2]), "=f"(ka0[3])
                    : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(h0_lo), "r"(h0_hi),
                      "f"(ka0[0]), "f"(ka0[1]), "f"(ka0[2]), "f"(ka0[3])
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(ka1[0]), "=f"(ka1[1]), "=f"(ka1[2]), "=f"(ka1[3])
                    : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(h1_lo), "r"(h1_hi),
                      "f"(ka1[0]), "f"(ka1[1]), "f"(ka1[2]), "f"(ka1[3])
                );
            }
        }
        out_acc0[0] += ka0[0] * wt_sc;
        out_acc0[1] += ka0[1] * wt_sc;
        out_acc1[0] += ka1[0] * wt_sc;
        out_acc1[1] += ka1[1] * wt_sc;
        __syncthreads();
    }

    if (grp == 0u) {
        s_red[wid][t4 * 2u] = out_acc0[0];
        s_red[wid][t4 * 2u + 1u] = out_acc0[1];
        s_red[wid][8u + t4 * 2u] = out_acc1[0];
        s_red[wid][8u + t4 * 2u + 1u] = out_acc1[1];
    }
    __syncthreads();
    if (wid == 0u && lane < 16u) {
        float tot = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
        store_elem(Out, (size_t)tok * H + n0 + lane, out_dt, tot);
    }
#endif
}

extern "C" __global__ void inkling2_moe_nvfp4_marlin_down_m1_split(
    const uint8_t* InterIn,
    const uint32_t* W2Packed,
    const uint8_t* W2ScalesT,
    const float* W2ExpertScales,
    const uint32_t* ExpertIds,
    const float* Weights,
    float* OutF32,
    uint32_t T,
    uint32_t top_k,
    uint32_t H,
    uint32_t I,
    int inter_dt
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint16_t s_inter_f16[];
    __shared__ float s_red[4][64];
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t slot = blockIdx.y;
    uint32_t nb0 = blockIdx.x * 4u;
    uint32_t n0 = nb0 * 16u;
    if (slot >= T * top_k || n0 >= H) return;

    size_t i_elem_sz = (inter_dt == DTYPE_F32) ? 4u : ((inter_dt == DTYPE_F16 || inter_dt == DTYPE_BF16) ? 2u : 1u);
    marlin_load_row_to_f16_smem(s_inter_f16, InterIn + (size_t)slot * I * i_elem_sz, I, tid, 128u, inter_dt);
    __syncthreads();

    uint32_t tok = slot / top_k;
    uint32_t k_tiles = I >> 4;
    uint32_t n_tiles = H >> 4;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t eid = ExpertIds[slot];
    float wt_sc = Weights[slot] * W2ExpertScales[eid];

    float ka0[4][4];
    float ka1[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
        for (int r = 0; r < 4; r++) { ka0[ni][r] = 0.0f; ka1[ni][r] = 0.0f; }
    }

    if ((I & 63u) == 0u) {
        uint32_t kb4_tiles = k_tiles >> 2;
        const uint4* ew4 = (const uint4*)W2Packed + (size_t)eid * n_tiles * kb4_tiles * 32u;
        const uint32_t* es4 = (const uint32_t*)W2ScalesT + (size_t)eid * n_tiles * kb4_tiles * 16u;

        uint4 cur_q[4];
        uint32_t cur_sc0[4], cur_sc1[4];
        if (wid < kb4_tiles) {
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ni++) {
                uint32_t nb = nb0 + ni;
                if (nb < n_tiles) {
                    cur_q[ni] = ew4[((size_t)nb * kb4_tiles + wid) * 32u + lane];
                    size_t sc_off = ((size_t)nb * kb4_tiles + wid) * 16u + grp;
                    cur_sc0[ni] = es4[sc_off];
                    cur_sc1[ni] = es4[sc_off + 8u];
                }
            }
        }
        for (uint32_t kb4 = wid; kb4 < kb4_tiles; kb4 += 4u) {
            uint32_t next_kb4 = kb4 + 4u;
            uint4 next_q[4];
            uint32_t next_sc0[4], next_sc1[4];
            if (next_kb4 < kb4_tiles) {
                #pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ni++) {
                    uint32_t nb = nb0 + ni;
                    if (nb < n_tiles) {
                        next_q[ni] = ew4[((size_t)nb * kb4_tiles + next_kb4) * 32u + lane];
                        size_t sc_off = ((size_t)nb * kb4_tiles + next_kb4) * 16u + grp;
                        next_sc0[ni] = es4[sc_off];
                        next_sc1[ni] = es4[sc_off + 8u];
                    }
                }
            }
            uint32_t a0[4] = {0u, 0u, 0u, 0u};
            uint32_t a2[4] = {0u, 0u, 0u, 0u};
            if (grp == 0u) {
                uint32_t base_k = kb4 * 64u + t4 * 2u;
                #pragma unroll
                for (uint32_t sub = 0u; sub < 4u; sub++) {
                    a0[sub] = *(const uint32_t*)&s_inter_f16[base_k + sub * 16u];
                    a2[sub] = *(const uint32_t*)&s_inter_f16[base_k + sub * 16u + 8u];
                }
            }
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ni++) {
                if (nb0 + ni < n_tiles) {
                    marlin_mma_m1_q4(cur_q[ni], cur_sc0[ni], cur_sc1[ni], a0, a2, ka0[ni], ka1[ni]);
                }
            }
            if (next_kb4 < kb4_tiles) {
                #pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ni++) {
                    cur_q[ni] = next_q[ni];
                    cur_sc0[ni] = next_sc0[ni];
                    cur_sc1[ni] = next_sc1[ni];
                }
            }
        }
    } else {
        const uint32_t* ew = W2Packed + (size_t)eid * k_tiles * n_tiles * 32u;
        const uint8_t* es = W2ScalesT + (size_t)eid * k_tiles * H;

        for (uint32_t kb = wid; kb < k_tiles; kb += 4u) {
            uint32_t a0 = 0u, a2 = 0u;
            if (grp == 0u) {
                a0 = *(const uint32_t*)&s_inter_f16[kb * 16u + t4 * 2u];
                a2 = *(const uint32_t*)&s_inter_f16[kb * 16u + 8u + t4 * 2u];
            }
            const uint8_t* ks = es + (size_t)kb * H;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ni++) {
                uint32_t nb = nb0 + ni;
                if (nb >= n_tiles) break;
                uint32_t q = ew[((size_t)kb * n_tiles + nb) * 32u + lane];
                uint32_t c_c0 = nb * 16u + grp;
                uint32_t c_c1 = c_c0 + 8u;
                uint32_t sc0 = ink2_fp8_to_half2_splat(ks[c_c0]);
                uint32_t sc1 = ink2_fp8_to_half2_splat(ks[c_c1]);

                uint32_t h0_lo = ink2_fp4x2_to_half2(q & 0xFFu);
                uint32_t h0_hi = ink2_fp4x2_to_half2((q >> 8) & 0xFFu);
                uint32_t h1_lo = ink2_fp4x2_to_half2((q >> 16) & 0xFFu);
                uint32_t h1_hi = ink2_fp4x2_to_half2(q >> 24);
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0_lo) : "r"(h0_lo), "r"(sc0));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0_hi) : "r"(h0_hi), "r"(sc0));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1_lo) : "r"(h1_lo), "r"(sc1));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1_hi) : "r"(h1_hi), "r"(sc1));

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(ka0[ni][0]), "=f"(ka0[ni][1]), "=f"(ka0[ni][2]), "=f"(ka0[ni][3])
                    : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(h0_lo), "r"(h0_hi),
                      "f"(ka0[ni][0]), "f"(ka0[ni][1]), "f"(ka0[ni][2]), "f"(ka0[ni][3])
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(ka1[ni][0]), "=f"(ka1[ni][1]), "=f"(ka1[ni][2]), "=f"(ka1[ni][3])
                    : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(h1_lo), "r"(h1_hi),
                      "f"(ka1[ni][0]), "f"(ka1[ni][1]), "f"(ka1[ni][2]), "f"(ka1[ni][3])
                );
            }
        }
    }

    if (grp == 0u) {
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ni++) {
            s_red[wid][ni * 16u + t4 * 2u] = ka0[ni][0];
            s_red[wid][ni * 16u + t4 * 2u + 1u] = ka0[ni][1];
            s_red[wid][ni * 16u + 8u + t4 * 2u] = ka1[ni][0];
            s_red[wid][ni * 16u + 8u + t4 * 2u + 1u] = ka1[ni][1];
        }
    }
    __syncthreads();
    if (lane < 16u) {
        uint32_t col_in_cta = wid * 16u + lane;
        uint32_t col = n0 + col_in_cta;
        if (col < H) {
            float tot = (s_red[0][col_in_cta] + s_red[1][col_in_cta] + s_red[2][col_in_cta] + s_red[3][col_in_cta]) * wt_sc;
            atomicAdd(&OutF32[(size_t)tok * H + col], tot);
        }
    }
#endif
}

extern "C" __global__ void inkling2_moe_nvfp4_marlin_down_m1_n128(
    const uint8_t* InterIn,
    const uint32_t* W2Packed,
    const uint8_t* W2ScalesT,
    const float* W2ExpertScales,
    const uint32_t* ExpertIds,
    const float* Weights,
    float* OutF32,
    uint32_t T,
    uint32_t top_k,
    uint32_t H,
    uint32_t I,
    int inter_dt
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint16_t s_inter_f16[];
    __shared__ float s_red[4][128];
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t slot = blockIdx.y;
    uint32_t nb0 = blockIdx.x * 8u;
    uint32_t n0 = nb0 * 16u;
    if (slot >= T * top_k || n0 >= H) return;

    size_t i_elem_sz = (inter_dt == DTYPE_F32) ? 4u : ((inter_dt == DTYPE_F16 || inter_dt == DTYPE_BF16) ? 2u : 1u);
    marlin_load_row_to_f16_smem(s_inter_f16, InterIn + (size_t)slot * I * i_elem_sz, I, tid, 128u, inter_dt);
    __syncthreads();

    uint32_t tok = slot / top_k;
    uint32_t k_tiles = I >> 4;
    uint32_t n_tiles = H >> 4;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t eid = ExpertIds[slot];
    float wt_sc = Weights[slot] * W2ExpertScales[eid];

    float ka0[8][4];
    float ka1[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ni++) {
        for (int r = 0; r < 4; r++) { ka0[ni][r] = 0.0f; ka1[ni][r] = 0.0f; }
    }

    if ((I & 63u) == 0u) {
        uint32_t kb4_tiles = k_tiles >> 2;
        const uint4* ew4 = (const uint4*)W2Packed + (size_t)eid * n_tiles * kb4_tiles * 32u;
        const uint32_t* es4 = (const uint32_t*)W2ScalesT + (size_t)eid * n_tiles * kb4_tiles * 16u;

        uint4 cur_q[8];
        uint32_t cur_sc0[8], cur_sc1[8];
        if (wid < kb4_tiles) {
            #pragma unroll
            for (uint32_t ni = 0u; ni < 8u; ni++) {
                uint32_t nb = nb0 + ni;
                if (nb < n_tiles) {
                    cur_q[ni] = ew4[((size_t)nb * kb4_tiles + wid) * 32u + lane];
                    size_t sc_off = ((size_t)nb * kb4_tiles + wid) * 16u + grp;
                    cur_sc0[ni] = es4[sc_off];
                    cur_sc1[ni] = es4[sc_off + 8u];
                }
            }
        }
        for (uint32_t kb4 = wid; kb4 < kb4_tiles; kb4 += 4u) {
            uint32_t next_kb4 = kb4 + 4u;
            uint4 next_q[8];
            uint32_t next_sc0[8], next_sc1[8];
            if (next_kb4 < kb4_tiles) {
                #pragma unroll
                for (uint32_t ni = 0u; ni < 8u; ni++) {
                    uint32_t nb = nb0 + ni;
                    if (nb < n_tiles) {
                        next_q[ni] = ew4[((size_t)nb * kb4_tiles + next_kb4) * 32u + lane];
                        size_t sc_off = ((size_t)nb * kb4_tiles + next_kb4) * 16u + grp;
                        next_sc0[ni] = es4[sc_off];
                        next_sc1[ni] = es4[sc_off + 8u];
                    }
                }
            }
            uint32_t a0[4] = {0u, 0u, 0u, 0u};
            uint32_t a2[4] = {0u, 0u, 0u, 0u};
            if (grp == 0u) {
                uint32_t base_k = kb4 * 64u + t4 * 2u;
                #pragma unroll
                for (uint32_t sub = 0u; sub < 4u; sub++) {
                    a0[sub] = *(const uint32_t*)&s_inter_f16[base_k + sub * 16u];
                    a2[sub] = *(const uint32_t*)&s_inter_f16[base_k + sub * 16u + 8u];
                }
            }
            #pragma unroll
            for (uint32_t ni = 0u; ni < 8u; ni++) {
                if (nb0 + ni < n_tiles) {
                    marlin_mma_m1_q4(cur_q[ni], cur_sc0[ni], cur_sc1[ni], a0, a2, ka0[ni], ka1[ni]);
                }
            }
            if (next_kb4 < kb4_tiles) {
                #pragma unroll
                for (uint32_t ni = 0u; ni < 8u; ni++) {
                    cur_q[ni] = next_q[ni];
                    cur_sc0[ni] = next_sc0[ni];
                    cur_sc1[ni] = next_sc1[ni];
                }
            }
        }
    } else {
        const uint32_t* ew = W2Packed + (size_t)eid * k_tiles * n_tiles * 32u;
        const uint8_t* es = W2ScalesT + (size_t)eid * k_tiles * H;

        for (uint32_t kb = wid; kb < k_tiles; kb += 4u) {
            uint32_t a0 = 0u, a2 = 0u;
            if (grp == 0u) {
                a0 = *(const uint32_t*)&s_inter_f16[kb * 16u + t4 * 2u];
                a2 = *(const uint32_t*)&s_inter_f16[kb * 16u + 8u + t4 * 2u];
            }
            const uint8_t* ks = es + (size_t)kb * H;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 8u; ni++) {
                uint32_t nb = nb0 + ni;
                if (nb >= n_tiles) break;
                uint32_t q = ew[((size_t)kb * n_tiles + nb) * 32u + lane];
                uint32_t c_c0 = nb * 16u + grp;
                uint32_t c_c1 = c_c0 + 8u;
                uint32_t sc0 = ink2_fp8_to_half2_splat(ks[c_c0]);
                uint32_t sc1 = ink2_fp8_to_half2_splat(ks[c_c1]);

                uint32_t h0_lo = ink2_fp4x2_to_half2(q & 0xFFu);
                uint32_t h0_hi = ink2_fp4x2_to_half2((q >> 8) & 0xFFu);
                uint32_t h1_lo = ink2_fp4x2_to_half2((q >> 16) & 0xFFu);
                uint32_t h1_hi = ink2_fp4x2_to_half2(q >> 24);
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0_lo) : "r"(h0_lo), "r"(sc0));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0_hi) : "r"(h0_hi), "r"(sc0));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1_lo) : "r"(h1_lo), "r"(sc1));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1_hi) : "r"(h1_hi), "r"(sc1));

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(ka0[ni][0]), "=f"(ka0[ni][1]), "=f"(ka0[ni][2]), "=f"(ka0[ni][3])
                    : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(h0_lo), "r"(h0_hi),
                      "f"(ka0[ni][0]), "f"(ka0[ni][1]), "f"(ka0[ni][2]), "f"(ka0[ni][3])
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(ka1[ni][0]), "=f"(ka1[ni][1]), "=f"(ka1[ni][2]), "=f"(ka1[ni][3])
                    : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(h1_lo), "r"(h1_hi),
                      "f"(ka1[ni][0]), "f"(ka1[ni][1]), "f"(ka1[ni][2]), "f"(ka1[ni][3])
                );
            }
        }
    }

    if (grp == 0u) {
        #pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            s_red[wid][ni * 16u + t4 * 2u] = ka0[ni][0];
            s_red[wid][ni * 16u + t4 * 2u + 1u] = ka0[ni][1];
            s_red[wid][ni * 16u + 8u + t4 * 2u] = ka1[ni][0];
            s_red[wid][ni * 16u + 8u + t4 * 2u + 1u] = ka1[ni][1];
        }
    }
    __syncthreads();
    uint32_t col_in_cta = wid * 32u + lane;
    uint32_t col = n0 + col_in_cta;
    if (col < H) {
        float tot = (s_red[0][col_in_cta] + s_red[1][col_in_cta] + s_red[2][col_in_cta] + s_red[3][col_in_cta]) * wt_sc;
        atomicAdd(&OutF32[(size_t)tok * H + col], tot);
    }
#endif
}

__device__ __forceinline__ void marlin_load_a_tile16x64(
    uint16_t (*As)[16][72],
    const uint8_t* Src,
    const uint32_t* s_idxs,
    uint32_t tile_m,
    uint32_t k0,
    uint32_t stage,
    uint32_t tid,
    uint32_t K,
    int dt
) {
    uint32_t ar = tid >> 3;
    uint32_t ac8 = (tid & 7u) << 3;
    if (ar < tile_m) {
        uint32_t idx = s_idxs[ar];
        uint32_t gk = k0 + ac8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (dt == DTYPE_F16 && ((K & 7u) == 0u) && (((uint64_t)Src & 15u) == 0u)) {
            uint32_t smem_addr = (uint32_t)__cvta_generic_to_shared(&As[stage][ar][ac8]);
            const uint64_t* sp = (const uint64_t*)(Src + ((size_t)idx * K + gk) * 2u);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(sp));
            return;
        }
#endif
        if (dt == DTYPE_BF16 && ((K & 7u) == 0u) && (((uint64_t)Src & 15u) == 0u)) {
            uint4 r = *(const uint4*)(Src + ((size_t)idx * K + gk) * 2u);
            *(uint4*)&As[stage][ar][ac8] = make_uint4(
                ink2_bf16x2_to_half2(r.x),
                ink2_bf16x2_to_half2(r.y),
                ink2_bf16x2_to_half2(r.z),
                ink2_bf16x2_to_half2(r.w)
            );
            return;
        }
        for (uint32_t i = 0u; i < 8u; i++) {
            As[stage][ar][ac8 + i] = f32_to_f16_bits(load_elem(Src, (size_t)idx * K + gk + i, dt));
        }
    }
}

__device__ __forceinline__ void marlin_mma_nb_tile(
    uint32_t q,
    uint32_t sc0,
    uint32_t sc1,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    float acc0[4],
    float acc1[4]
) {
    uint32_t h0_lo = ink2_fp4x2_to_half2(q & 0xFFu);
    uint32_t h0_hi = ink2_fp4x2_to_half2((q >> 8) & 0xFFu);
    uint32_t h1_lo = ink2_fp4x2_to_half2((q >> 16) & 0xFFu);
    uint32_t h1_hi = ink2_fp4x2_to_half2(q >> 24);
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0_lo) : "r"(h0_lo), "r"(sc0));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0_hi) : "r"(h0_hi), "r"(sc0));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1_lo) : "r"(h1_lo), "r"(sc1));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1_hi) : "r"(h1_hi), "r"(sc1));

    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(acc0[0]), "=f"(acc0[1]), "=f"(acc0[2]), "=f"(acc0[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(h0_lo), "r"(h0_hi),
          "f"(acc0[0]), "f"(acc0[1]), "f"(acc0[2]), "f"(acc0[3])
    );
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(acc1[0]), "=f"(acc1[1]), "=f"(acc1[2]), "=f"(acc1[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(h1_lo), "r"(h1_hi),
          "f"(acc1[0]), "f"(acc1[1]), "f"(acc1[2]), "f"(acc1[3])
    );
}

extern "C" __global__ void inkling2_moe_nvfp4_marlin_gate_up_grouped(
    const uint8_t* X,
    const uint32_t* W13Packed,
    const uint8_t* W13ScalesT,
    const float* W13ExpertScales,
    const uint32_t* TileExpert,
    const uint32_t* TileMStart,
    const uint32_t* TileMCount,
    const uint32_t* TotalTiles,
    const uint32_t* SortedSlots,
    uint8_t* InterOut,
    uint32_t top_k,
    uint32_t I,
    uint32_t K,
    float gate_softcap,
    float up_softcap,
    int x_dt,
    int inter_dt
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= TotalTiles[0]) return;

    uint32_t wid = threadIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t tid = wid * 32u + lane;
    uint32_t eid = TileExpert[tile_idx];
    uint32_t m_start = TileMStart[tile_idx];
    uint32_t tile_m = TileMCount[tile_idx];
    float exp_sc = W13ExpertScales[eid];

    __shared__ uint32_t s_slots[16];
    __shared__ uint32_t s_toks[16];
    if (tid < 16u) {
        if (tid < tile_m) {
            uint32_t sl = SortedSlots[m_start + tid];
            s_slots[tid] = sl;
            s_toks[tid] = sl / top_k;
        } else {
            s_slots[tid] = 0u;
            s_toks[tid] = 0u;
        }
    }
    __syncthreads();

    uint32_t j0 = blockIdx.x * 64u;
    uint32_t k_tiles = K >> 4;
    uint32_t n_tiles = (2u * I) >> 4;
    uint32_t nb0 = (j0 >> 3) + wid * 2u;
    bool nb0_valid = nb0 < n_tiles;
    bool nb1_valid = (nb0 + 1u) < n_tiles;

    __shared__ uint16_t As[2][16][72];
    {
        uint32_t ar = tid >> 3;
        uint32_t ac8 = (tid & 7u) << 3;
        if (ar >= tile_m) {
            *(uint4*)&As[0][ar][ac8] = make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)&As[1][ar][ac8] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    float acc[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

    bool k64 = ((K & 63u) == 0u);
    uint32_t kb4_tiles = k_tiles >> 2;
    const uint4* ew4 = (const uint4*)W13Packed + (size_t)eid * n_tiles * kb4_tiles * 32u;
    const uint32_t* es4 = (const uint32_t*)W13ScalesT + (size_t)eid * n_tiles * kb4_tiles * 16u;
    const uint32_t* ew = W13Packed + (size_t)eid * k_tiles * n_tiles * 32u;
    const uint8_t* es = W13ScalesT + (size_t)eid * k_tiles * (2u * I);
    bool use_async = (x_dt == DTYPE_F16) && ((K & 7u) == 0u) && (((uint64_t)X & 15u) == 0u);

    marlin_load_a_tile16x64(As, X, s_toks, tile_m, 0u, 0u, tid, K, x_dt);
    if (use_async) asm volatile("cp.async.commit_group;\n");

    uint4 q0v = make_uint4(0u, 0u, 0u, 0u);
    uint4 q1v = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sc0_pack = 0u, sc1_pack = 0u, sc2_pack = 0u, sc3_pack = 0u;
    if (k64 && K > 0u && nb0_valid) {
        q0v = ew4[(size_t)nb0 * kb4_tiles * 32u + lane];
        size_t sc_off0 = (size_t)nb0 * kb4_tiles * 16u + grp;
        sc0_pack = es4[sc_off0];
        sc1_pack = es4[sc_off0 + 8u];
        if (nb1_valid) {
            q1v = ew4[(size_t)(nb0 + 1u) * kb4_tiles * 32u + lane];
            size_t sc_off1 = (size_t)(nb0 + 1u) * kb4_tiles * 16u + grp;
            sc2_pack = es4[sc_off1];
            sc3_pack = es4[sc_off1 + 8u];
        }
    }

    uint32_t stage = 0u;
    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        uint32_t next_stage = stage ^ 1u;
        if (k0 + 64u < K) {
            marlin_load_a_tile16x64(As, X, s_toks, tile_m, k0 + 64u, next_stage, tid, K, x_dt);
        }
        if (use_async) {
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 1;\n");
        }
        __syncthreads();

        if (k64) {
            uint32_t kb4 = k0 >> 6;
            bool has_next = (k0 + 64u < K);
            uint4 next_q0v = make_uint4(0u, 0u, 0u, 0u);
            uint4 next_q1v = make_uint4(0u, 0u, 0u, 0u);
            uint32_t next_sc0 = 0u, next_sc1 = 0u, next_sc2 = 0u, next_sc3 = 0u;
            if (has_next && nb0_valid) {
                uint32_t kb4_next = kb4 + 1u;
                next_q0v = ew4[((size_t)nb0 * kb4_tiles + kb4_next) * 32u + lane];
                size_t sc_off0 = ((size_t)nb0 * kb4_tiles + kb4_next) * 16u + grp;
                next_sc0 = es4[sc_off0];
                next_sc1 = es4[sc_off0 + 8u];
                if (nb1_valid) {
                    next_q1v = ew4[((size_t)(nb0 + 1u) * kb4_tiles + kb4_next) * 32u + lane];
                    size_t sc_off1 = ((size_t)(nb0 + 1u) * kb4_tiles + kb4_next) * 16u + grp;
                    next_sc2 = es4[sc_off1];
                    next_sc3 = es4[sc_off1 + 8u];
                }
            }
            uint32_t q0_arr[4] = { q0v.x, q0v.y, q0v.z, q0v.w };
            uint32_t q1_arr[4] = { q1v.x, q1v.y, q1v.z, q1v.w };
            #pragma unroll
            for (uint32_t ks_i = 0u; ks_i < 4u; ks_i++) {
                uint32_t ko = ks_i * 16u;
                uint32_t a0 = *(const uint32_t*)&As[stage][grp][ko + t4 * 2u];
                uint32_t a1 = (tile_m > 8u) ? *(const uint32_t*)&As[stage][grp + 8u][ko + t4 * 2u] : 0u;
                uint32_t a2 = *(const uint32_t*)&As[stage][grp][ko + t4 * 2u + 8u];
                uint32_t a3 = (tile_m > 8u) ? *(const uint32_t*)&As[stage][grp + 8u][ko + t4 * 2u + 8u] : 0u;
                if (nb0_valid) {
                    uint32_t sc0_0 = ink2_fp8_to_half2_splat((uint8_t)((sc0_pack >> (ks_i * 8u)) & 0xFFu));
                    uint32_t sc0_1 = ink2_fp8_to_half2_splat((uint8_t)((sc1_pack >> (ks_i * 8u)) & 0xFFu));
                    marlin_mma_nb_tile(q0_arr[ks_i], sc0_0, sc0_1, a0, a1, a2, a3, acc[0], acc[1]);
                    if (nb1_valid) {
                        uint32_t sc1_0 = ink2_fp8_to_half2_splat((uint8_t)((sc2_pack >> (ks_i * 8u)) & 0xFFu));
                        uint32_t sc1_1 = ink2_fp8_to_half2_splat((uint8_t)((sc3_pack >> (ks_i * 8u)) & 0xFFu));
                        marlin_mma_nb_tile(q1_arr[ks_i], sc1_0, sc1_1, a0, a1, a2, a3, acc[2], acc[3]);
                    }
                }
            }
            if (has_next) {
                q0v = next_q0v;
                q1v = next_q1v;
                sc0_pack = next_sc0;
                sc1_pack = next_sc1;
                sc2_pack = next_sc2;
                sc3_pack = next_sc3;
            }
        } else {
            uint32_t kb_base = k0 >> 4;
            for (uint32_t ks_i = 0u; ks_i < 4u; ks_i++) {
                uint32_t kb = kb_base + ks_i;
                uint32_t ko = ks_i * 16u;
                uint32_t a0 = *(const uint32_t*)&As[stage][grp][ko + t4 * 2u];
                uint32_t a1 = (tile_m > 8u) ? *(const uint32_t*)&As[stage][grp + 8u][ko + t4 * 2u] : 0u;
                uint32_t a2 = *(const uint32_t*)&As[stage][grp][ko + t4 * 2u + 8u];
                uint32_t a3 = (tile_m > 8u) ? *(const uint32_t*)&As[stage][grp + 8u][ko + t4 * 2u + 8u] : 0u;

                if (nb0_valid) {
                    const uint32_t* kw = ew + (size_t)kb * n_tiles * 32u;
                    const uint8_t* ks = es + (size_t)kb * (2u * I);
                    uint32_t q0 = kw[(size_t)nb0 * 32u + lane];
                    uint32_t c0_0 = nb0 * 16u + grp;
                    uint32_t sc0_0 = ink2_fp8_to_half2_splat(ks[c0_0]);
                    uint32_t sc0_1 = ink2_fp8_to_half2_splat(ks[c0_0 + 8u]);

                    uint32_t q1 = 0u, sc1_0 = 0u, sc1_1 = 0u;
                    if (nb1_valid) {
                        q1 = kw[(size_t)(nb0 + 1u) * 32u + lane];
                        uint32_t c1_0 = (nb0 + 1u) * 16u + grp;
                        sc1_0 = ink2_fp8_to_half2_splat(ks[c1_0]);
                        sc1_1 = ink2_fp8_to_half2_splat(ks[c1_0 + 8u]);
                    }

                    marlin_mma_nb_tile(q0, sc0_0, sc0_1, a0, a1, a2, a3, acc[0], acc[1]);
                    if (nb1_valid) {
                        marlin_mma_nb_tile(q1, sc1_0, sc1_1, a0, a1, a2, a3, acc[2], acc[3]);
                    }
                }
            }
        }
        __syncthreads();
        stage = next_stage;
    }
    if (use_async) asm volatile("cp.async.wait_all;\n");

    if (nb0_valid) {
        uint32_t j_a = j0 + wid * 16u + t4;
        if (grp < tile_m) {
            size_t base = (size_t)s_slots[grp] * I;
            #pragma unroll
            for (uint32_t m = 0u; m < 4u; m++) {
                if (m >= 2u && !nb1_valid) break;
                uint32_t j = j_a + m * 4u;
                if (j < I) {
                    float g = acc[m][0] * exp_sc, u = acc[m][1] * exp_sc;
                    store_elem(InterOut, base + j, inter_dt, ink2_softcap(g, gate_softcap) * (1.0f / (1.0f + expf(-g))) * ink2_softcap(u, up_softcap));
                }
            }
        }
        if ((grp + 8u) < tile_m) {
            size_t base = (size_t)s_slots[grp + 8u] * I;
            #pragma unroll
            for (uint32_t m = 0u; m < 4u; m++) {
                if (m >= 2u && !nb1_valid) break;
                uint32_t j = j_a + m * 4u;
                if (j < I) {
                    float g = acc[m][2] * exp_sc, u = acc[m][3] * exp_sc;
                    store_elem(InterOut, base + j, inter_dt, ink2_softcap(g, gate_softcap) * (1.0f / (1.0f + expf(-g))) * ink2_softcap(u, up_softcap));
                }
            }
        }
    }
#endif
}

extern "C" __global__ void inkling2_moe_nvfp4_marlin_down_grouped(
    const uint8_t* InterIn,
    const uint32_t* W2Packed,
    const uint8_t* W2ScalesT,
    const float* W2ExpertScales,
    const float* Weights,
    const uint32_t* TileExpert,
    const uint32_t* TileMStart,
    const uint32_t* TileMCount,
    const uint32_t* TotalTiles,
    const uint32_t* SortedSlots,
    float* OutF32,
    uint32_t top_k,
    uint32_t H,
    uint32_t I,
    int inter_dt
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= TotalTiles[0]) return;

    uint32_t wid = threadIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t tid = wid * 32u + lane;
    uint32_t eid = TileExpert[tile_idx];
    uint32_t m_start = TileMStart[tile_idx];
    uint32_t tile_m = TileMCount[tile_idx];
    float exp_sc = W2ExpertScales[eid];

    __shared__ uint32_t s_slots[16];
    __shared__ uint32_t s_toks[16];
    __shared__ float s_weights[16];
    if (tid < 16u) {
        if (tid < tile_m) {
            uint32_t sl = SortedSlots[m_start + tid];
            s_slots[tid] = sl;
            s_toks[tid] = sl / top_k;
            s_weights[tid] = Weights[sl] * exp_sc;
        } else {
            s_slots[tid] = 0u;
            s_toks[tid] = 0u;
            s_weights[tid] = 0.0f;
        }
    }
    __syncthreads();

    uint32_t col0 = blockIdx.x * 128u;
    uint32_t k_tiles = I >> 4;
    uint32_t n_tiles = H >> 4;
    uint32_t nb0 = (col0 >> 4) + wid * 2u;
    bool nb0_valid = nb0 < n_tiles;
    bool nb1_valid = (nb0 + 1u) < n_tiles;

    __shared__ uint16_t As[2][16][72];
    {
        uint32_t ar = tid >> 3;
        uint32_t ac8 = (tid & 7u) << 3;
        if (ar >= tile_m) {
            *(uint4*)&As[0][ar][ac8] = make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)&As[1][ar][ac8] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    float acc[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

    bool k64 = ((I & 63u) == 0u);
    uint32_t kb4_tiles = k_tiles >> 2;
    const uint4* ew4 = (const uint4*)W2Packed + (size_t)eid * n_tiles * kb4_tiles * 32u;
    const uint32_t* es4 = (const uint32_t*)W2ScalesT + (size_t)eid * n_tiles * kb4_tiles * 16u;
    const uint32_t* ew = W2Packed + (size_t)eid * k_tiles * n_tiles * 32u;
    const uint8_t* es = W2ScalesT + (size_t)eid * k_tiles * H;
    bool use_async = (inter_dt == DTYPE_F16) && ((I & 7u) == 0u) && (((uint64_t)InterIn & 15u) == 0u);

    marlin_load_a_tile16x64(As, InterIn, s_slots, tile_m, 0u, 0u, tid, I, inter_dt);
    if (use_async) asm volatile("cp.async.commit_group;\n");

    uint4 d_q0v = make_uint4(0u, 0u, 0u, 0u);
    uint4 d_q1v = make_uint4(0u, 0u, 0u, 0u);
    uint32_t d_sc0_pack = 0u, d_sc1_pack = 0u, d_sc2_pack = 0u, d_sc3_pack = 0u;
    if (k64 && I > 0u && nb0_valid) {
        d_q0v = ew4[(size_t)nb0 * kb4_tiles * 32u + lane];
        size_t sc_off0 = (size_t)nb0 * kb4_tiles * 16u + grp;
        d_sc0_pack = es4[sc_off0];
        d_sc1_pack = es4[sc_off0 + 8u];
        if (nb1_valid) {
            d_q1v = ew4[(size_t)(nb0 + 1u) * kb4_tiles * 32u + lane];
            size_t sc_off1 = (size_t)(nb0 + 1u) * kb4_tiles * 16u + grp;
            d_sc2_pack = es4[sc_off1];
            d_sc3_pack = es4[sc_off1 + 8u];
        }
    }

    uint32_t stage = 0u;
    for (uint32_t k0 = 0u; k0 < I; k0 += 64u) {
        uint32_t next_stage = stage ^ 1u;
        if (k0 + 64u < I) {
            marlin_load_a_tile16x64(As, InterIn, s_slots, tile_m, k0 + 64u, next_stage, tid, I, inter_dt);
        }
        if (use_async) {
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 1;\n");
        }
        __syncthreads();

        if (k64) {
            uint32_t kb4 = k0 >> 6;
            bool has_next = (k0 + 64u < I);
            uint4 next_q0v = make_uint4(0u, 0u, 0u, 0u);
            uint4 next_q1v = make_uint4(0u, 0u, 0u, 0u);
            uint32_t next_sc0 = 0u, next_sc1 = 0u, next_sc2 = 0u, next_sc3 = 0u;
            if (has_next && nb0_valid) {
                uint32_t kb4_next = kb4 + 1u;
                next_q0v = ew4[((size_t)nb0 * kb4_tiles + kb4_next) * 32u + lane];
                size_t sc_off0 = ((size_t)nb0 * kb4_tiles + kb4_next) * 16u + grp;
                next_sc0 = es4[sc_off0];
                next_sc1 = es4[sc_off0 + 8u];
                if (nb1_valid) {
                    next_q1v = ew4[((size_t)(nb0 + 1u) * kb4_tiles + kb4_next) * 32u + lane];
                    size_t sc_off1 = ((size_t)(nb0 + 1u) * kb4_tiles + kb4_next) * 16u + grp;
                    next_sc2 = es4[sc_off1];
                    next_sc3 = es4[sc_off1 + 8u];
                }
            }
            uint32_t q0_arr[4] = { d_q0v.x, d_q0v.y, d_q0v.z, d_q0v.w };
            uint32_t q1_arr[4] = { d_q1v.x, d_q1v.y, d_q1v.z, d_q1v.w };
            #pragma unroll
            for (uint32_t ks_i = 0u; ks_i < 4u; ks_i++) {
                uint32_t ko = ks_i * 16u;
                uint32_t a0 = *(const uint32_t*)&As[stage][grp][ko + t4 * 2u];
                uint32_t a1 = (tile_m > 8u) ? *(const uint32_t*)&As[stage][grp + 8u][ko + t4 * 2u] : 0u;
                uint32_t a2 = *(const uint32_t*)&As[stage][grp][ko + t4 * 2u + 8u];
                uint32_t a3 = (tile_m > 8u) ? *(const uint32_t*)&As[stage][grp + 8u][ko + t4 * 2u + 8u] : 0u;
                if (nb0_valid) {
                    uint32_t sc0_0 = ink2_fp8_to_half2_splat((uint8_t)((d_sc0_pack >> (ks_i * 8u)) & 0xFFu));
                    uint32_t sc0_1 = ink2_fp8_to_half2_splat((uint8_t)((d_sc1_pack >> (ks_i * 8u)) & 0xFFu));
                    marlin_mma_nb_tile(q0_arr[ks_i], sc0_0, sc0_1, a0, a1, a2, a3, acc[0], acc[1]);
                    if (nb1_valid) {
                        uint32_t sc1_0 = ink2_fp8_to_half2_splat((uint8_t)((d_sc2_pack >> (ks_i * 8u)) & 0xFFu));
                        uint32_t sc1_1 = ink2_fp8_to_half2_splat((uint8_t)((d_sc3_pack >> (ks_i * 8u)) & 0xFFu));
                        marlin_mma_nb_tile(q1_arr[ks_i], sc1_0, sc1_1, a0, a1, a2, a3, acc[2], acc[3]);
                    }
                }
            }
            if (has_next) {
                d_q0v = next_q0v;
                d_q1v = next_q1v;
                d_sc0_pack = next_sc0;
                d_sc1_pack = next_sc1;
                d_sc2_pack = next_sc2;
                d_sc3_pack = next_sc3;
            }
        } else {
            uint32_t kb_base = k0 >> 4;
            for (uint32_t ks_i = 0u; ks_i < 4u; ks_i++) {
                uint32_t kb = kb_base + ks_i;
                uint32_t ko = ks_i * 16u;
                uint32_t a0 = *(const uint32_t*)&As[stage][grp][ko + t4 * 2u];
                uint32_t a1 = (tile_m > 8u) ? *(const uint32_t*)&As[stage][grp + 8u][ko + t4 * 2u] : 0u;
                uint32_t a2 = *(const uint32_t*)&As[stage][grp][ko + t4 * 2u + 8u];
                uint32_t a3 = (tile_m > 8u) ? *(const uint32_t*)&As[stage][grp + 8u][ko + t4 * 2u + 8u] : 0u;

                if (nb0_valid) {
                    const uint32_t* kw = ew + (size_t)kb * n_tiles * 32u;
                    const uint8_t* ks = es + (size_t)kb * H;
                    uint32_t q0 = kw[(size_t)nb0 * 32u + lane];
                    uint32_t c0_0 = nb0 * 16u + grp;
                    uint32_t sc0_0 = ink2_fp8_to_half2_splat(ks[c0_0]);
                    uint32_t sc0_1 = ink2_fp8_to_half2_splat(ks[c0_0 + 8u]);

                    uint32_t q1 = 0u, sc1_0 = 0u, sc1_1 = 0u;
                    if (nb1_valid) {
                        q1 = kw[(size_t)(nb0 + 1u) * 32u + lane];
                        uint32_t c1_0 = (nb0 + 1u) * 16u + grp;
                        sc1_0 = ink2_fp8_to_half2_splat(ks[c1_0]);
                        sc1_1 = ink2_fp8_to_half2_splat(ks[c1_0 + 8u]);
                    }

                    marlin_mma_nb_tile(q0, sc0_0, sc0_1, a0, a1, a2, a3, acc[0], acc[1]);
                    if (nb1_valid) {
                        marlin_mma_nb_tile(q1, sc1_0, sc1_1, a0, a1, a2, a3, acc[2], acc[3]);
                    }
                }
            }
        }
        __syncthreads();
        stage = next_stage;
    }
    if (use_async) asm volatile("cp.async.wait_all;\n");

    if (nb0_valid) {
        uint32_t c_base = nb0 * 16u + t4 * 2u;
        if (grp < tile_m) {
            size_t base = (size_t)s_toks[grp] * H;
            float wt = s_weights[grp];
            atomicAdd(&OutF32[base + c_base], acc[0][0] * wt);
            atomicAdd(&OutF32[base + c_base + 1u], acc[0][1] * wt);
            atomicAdd(&OutF32[base + c_base + 8u], acc[1][0] * wt);
            atomicAdd(&OutF32[base + c_base + 9u], acc[1][1] * wt);
            if (nb1_valid) {
                atomicAdd(&OutF32[base + c_base + 16u], acc[2][0] * wt);
                atomicAdd(&OutF32[base + c_base + 17u], acc[2][1] * wt);
                atomicAdd(&OutF32[base + c_base + 24u], acc[3][0] * wt);
                atomicAdd(&OutF32[base + c_base + 25u], acc[3][1] * wt);
            }
        }
        if ((grp + 8u) < tile_m) {
            size_t base = (size_t)s_toks[grp + 8u] * H;
            float wt = s_weights[grp + 8u];
            atomicAdd(&OutF32[base + c_base], acc[0][2] * wt);
            atomicAdd(&OutF32[base + c_base + 1u], acc[0][3] * wt);
            atomicAdd(&OutF32[base + c_base + 8u], acc[1][2] * wt);
            atomicAdd(&OutF32[base + c_base + 9u], acc[1][3] * wt);
            if (nb1_valid) {
                atomicAdd(&OutF32[base + c_base + 16u], acc[2][2] * wt);
                atomicAdd(&OutF32[base + c_base + 17u], acc[2][3] * wt);
                atomicAdd(&OutF32[base + c_base + 24u], acc[3][2] * wt);
                atomicAdd(&OutF32[base + c_base + 25u], acc[3][3] * wt);
            }
        }
    }
#endif
}

// ============================================================================
// Inkling-2 Fused Router+TopK, Multi-CTA Router GEMV, Message Gate, AttnRes+RMSNorm
// ============================================================================
extern "C" __global__ void inkling2_router_gemv_kernel(
    const uint8_t* __restrict__ X,
    const uint8_t* __restrict__ GateW,
    float* __restrict__ OutLogits,
    uint32_t T,
    uint32_t H,
    uint32_t E,
    int x_dt,
    int gw_dt
) {
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    uint32_t e = blockIdx.x;
    uint32_t ti = blockIdx.y;
    if (ti >= T || e >= E) return;

    size_t x_eb = (x_dt == DTYPE_F32) ? 4u : ((x_dt == DTYPE_F16 || x_dt == DTYPE_BF16) ? 2u : 1u);
    size_t gw_eb = (gw_dt == DTYPE_F32) ? 4u : ((gw_dt == DTYPE_F16 || gw_dt == DTYPE_BF16) ? 2u : 1u);
    const uint8_t* xr = X + (size_t)ti * H * x_eb;
    const uint8_t* gwr = GateW + (size_t)e * H * gw_eb;

    float dot = 0.0f;
    bool vec_w = (gw_dt == DTYPE_BF16 || gw_dt == DTYPE_F16) && (H & 7u) == 0u && (((uint64_t)gwr & 15u) == 0u);
    if (vec_w && (x_dt == DTYPE_BF16 || x_dt == DTYPE_F16) && (((uint64_t)xr & 15u) == 0u)) {
        uint32_t h8 = H >> 3;
        const uint4* x4 = (const uint4*)xr;
        const uint4* w4 = (const uint4*)gwr;
        bool x_bf16 = (x_dt == DTYPE_BF16);
        bool w_bf16 = (gw_dt == DTYPE_BF16);
        for (uint32_t i = tid; i < h8; i += 128u) {
            uint4 xv = x4[i], wv = w4[i];
            const uint16_t* xp = (const uint16_t*)&xv;
            const uint16_t* wp = (const uint16_t*)&wv;
            for (int j = 0; j < 8; j++) {
                float xf = x_bf16 ? bf16_bits_to_f32(xp[j]) : f16_bits_to_f32(xp[j]);
                float wf = w_bf16 ? bf16_bits_to_f32(wp[j]) : f16_bits_to_f32(wp[j]);
                dot += xf * wf;
            }
        }
    } else if (vec_w && x_dt == DTYPE_F32 && (((uint64_t)xr & 15u) == 0u)) {
        uint32_t h8 = H >> 3;
        const float4* x4 = (const float4*)xr;
        const uint4* w4 = (const uint4*)gwr;
        bool w_bf16 = (gw_dt == DTYPE_BF16);
        for (uint32_t i = tid; i < h8; i += 128u) {
            uint4 wv = w4[i];
            const uint16_t* wp = (const uint16_t*)&wv;
            float4 a0 = x4[i * 2u];
            float4 a1 = x4[i * 2u + 1u];
            if (w_bf16) {
                dot += a0.x * bf16_bits_to_f32(wp[0]) + a0.y * bf16_bits_to_f32(wp[1])
                     + a0.z * bf16_bits_to_f32(wp[2]) + a0.w * bf16_bits_to_f32(wp[3])
                     + a1.x * bf16_bits_to_f32(wp[4]) + a1.y * bf16_bits_to_f32(wp[5])
                     + a1.z * bf16_bits_to_f32(wp[6]) + a1.w * bf16_bits_to_f32(wp[7]);
            } else {
                dot += a0.x * f16_bits_to_f32(wp[0]) + a0.y * f16_bits_to_f32(wp[1])
                     + a0.z * f16_bits_to_f32(wp[2]) + a0.w * f16_bits_to_f32(wp[3])
                     + a1.x * f16_bits_to_f32(wp[4]) + a1.y * f16_bits_to_f32(wp[5])
                     + a1.z * f16_bits_to_f32(wp[6]) + a1.w * f16_bits_to_f32(wp[7]);
            }
        }
    } else if (x_dt == DTYPE_F32 && gw_dt == DTYPE_F32 && (H & 3u) == 0u
               && (((uint64_t)xr & 15u) == 0u) && (((uint64_t)gwr & 15u) == 0u)) {
        uint32_t h4 = H >> 2;
        const float4* x4 = (const float4*)xr;
        const float4* w4 = (const float4*)gwr;
        for (uint32_t i = tid; i < h4; i += 128u) {
            float4 a = x4[i], w = w4[i];
            dot += a.x * w.x + a.y * w.y + a.z * w.z + a.w * w.w;
        }
    } else {
        for (uint32_t c = tid; c < H; c += 128u) {
            dot += load_elem(xr, c, x_dt) * load_elem(gwr, c, gw_dt);
        }
    }

    dot = warp_reduce_sum(dot);
    __shared__ float s_sum[4];
    if (lane == 0u) s_sum[wid] = dot;
    __syncthreads();
    if (wid == 0u && lane == 0u) {
        OutLogits[(size_t)ti * E + e] = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
    }
}

extern "C" __global__ void inkling2_router_topk_fused_kernel(
    const uint8_t* X,
    const uint8_t* GateW,
    const uint8_t* GateBias,
    uint32_t* OutIds,
    float* OutWeights,
    uint32_t T,
    uint32_t H,
    uint32_t E,
    uint32_t top_k,
    uint32_t has_bias,
    uint32_t norm_topk_prob,
    uint32_t use_sigmoid,
    float route_scale,
    int x_dt,
    int gw_dt,
    int gb_dt
) {
    extern __shared__ float s_x[];
    __shared__ float s_probs[256];
    __shared__ float s_sel[256];
    __shared__ uint8_t s_used[256];

    uint32_t ti = blockIdx.x;
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    if (ti >= T || E == 0u || E > 256u) return;

    size_t x_eb = (x_dt == DTYPE_F32) ? 4u : ((x_dt == DTYPE_F16 || x_dt == DTYPE_BF16) ? 2u : 1u);
    const uint8_t* xr = X + (size_t)ti * H * x_eb;
    if ((x_dt == DTYPE_BF16 || x_dt == DTYPE_F16) && (H & 7u) == 0u && (((uint64_t)xr & 15u) == 0u)) {
        uint32_t h8 = H >> 3;
        const uint4* x4 = (const uint4*)xr;
        for (uint32_t i = tid; i < h8; i += 512u) {
            uint4 raw = x4[i];
            const uint16_t* h = (const uint16_t*)&raw;
            uint32_t base = i * 8u;
            if (x_dt == DTYPE_BF16) {
                for (uint32_t j = 0u; j < 8u; j++) s_x[base + j] = bf16_bits_to_f32(h[j]);
            } else {
                for (uint32_t j = 0u; j < 8u; j++) s_x[base + j] = f16_bits_to_f32(h[j]);
            }
        }
    } else if (x_dt == DTYPE_F32 && (H & 3u) == 0u && (((uint64_t)xr & 15u) == 0u)) {
        uint32_t h4 = H >> 2;
        const float4* x4 = (const float4*)xr;
        float4* sx4 = (float4*)s_x;
        for (uint32_t i = tid; i < h4; i += 512u) {
            sx4[i] = x4[i];
        }
    } else {
        for (uint32_t c = tid; c < H; c += 512u) {
            s_x[c] = load_elem(xr, c, x_dt);
        }
    }
    if (tid < E) s_used[tid] = 0u;
    __syncthreads();

    size_t gw_eb = (gw_dt == DTYPE_F32) ? 4u : ((gw_dt == DTYPE_F16 || gw_dt == DTYPE_BF16) ? 2u : 1u);
    bool gw_vec4 = (gw_dt == DTYPE_F32) && ((H & 3u) == 0u) && (((uint64_t)GateW & 15u) == 0u);
    for (uint32_t e = wid; e < E; e += 16u) {
        float dot = 0.0f;
        if (gw_vec4) {
            uint32_t h4 = H >> 2;
            const float4* gwp = (const float4*)((const float*)GateW + (size_t)e * H);
            const float4* sx4 = (const float4*)s_x;
            for (uint32_t i = lane; i < h4; i += 32u) {
                float4 w = gwp[i];
                float4 a = sx4[i];
                dot += w.x * a.x + w.y * a.y + w.z * a.z + w.w * a.w;
            }
        } else {
            const uint8_t* gwr = GateW + (size_t)e * H * gw_eb;
            for (uint32_t c = lane; c < H; c += 32u) {
                dot += load_elem(gwr, c, gw_dt) * s_x[c];
            }
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0u) {
            if (use_sigmoid != 0u) {
                float prob = 1.0f / (1.0f + expf(-dot));
                float bias = (has_bias != 0u) ? load_elem(GateBias, e, gb_dt) : 0.0f;
                s_probs[e] = prob;
                s_sel[e] = prob + bias;
            } else {
                s_probs[e] = dot;
            }
        }
    }
    __syncthreads();

    if (use_sigmoid == 0u && wid == 0u) {
        float max_l = -3.4e38f;
        for (uint32_t e = lane; e < E; e += 32u) {
            max_l = fmaxf(max_l, s_probs[e]);
        }
        for (int off = 16; off > 0; off >>= 1) {
            max_l = fmaxf(max_l, __shfl_xor_sync(0xFFFFFFFFu, max_l, off));
        }
        float sum_e = 0.0f;
        for (uint32_t e = lane; e < E; e += 32u) {
            float ev = expf(s_probs[e] - max_l);
            s_probs[e] = ev;
            sum_e += ev;
        }
        for (int off = 16; off > 0; off >>= 1) {
            sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
        }
        float inv_e = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (uint32_t e = lane; e < E; e += 32u) {
            float prob = s_probs[e] * inv_e;
            float bias = (has_bias != 0u) ? load_elem(GateBias, e, gb_dt) : 0.0f;
            s_probs[e] = prob;
            s_sel[e] = prob + bias;
        }
        __syncwarp();
    }

    if (wid == 0u) {
        float sel_w[16];
        float sum_w = 0.0f;
        uint32_t k_max = (top_k < E) ? top_k : E;
        for (uint32_t k = 0u; k < top_k; k++) {
            float best_v = -3.4e38f;
            int best_i = 0x7fffffff;
            for (uint32_t e = lane; e < E; e += 32u) {
                if (s_used[e] == 0u) {
                    float v = s_sel[e];
                    if (v > best_v) {
                        best_v = v;
                        best_i = (int)e;
                    }
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
                int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0u) {
                uint32_t pick = (k < k_max && best_i >= 0 && (uint32_t)best_i < E) ? (uint32_t)best_i : 0u;
                OutIds[(size_t)ti * top_k + k] = pick;
                float wv = (k < k_max) ? s_probs[pick] : 0.0f;
                if (k < 16u) sel_w[k] = wv;
                sum_w += wv;
                if (k < k_max) s_used[pick] = 1u;
            }
            __syncwarp();
        }
        if (lane == 0u) {
            float scale_out = (norm_topk_prob != 0u && sum_w > 0.0f) ? (route_scale / sum_w) : route_scale;
            for (uint32_t k = 0u; k < top_k; k++) {
                float wv = (k < 16u) ? sel_w[k] : s_probs[OutIds[(size_t)ti * top_k + k]];
                OutWeights[(size_t)ti * top_k + k] = wv * scale_out;
            }
        }
    }
}

extern "C" __global__ void inkling2_message_gate_fused_kernel(
    const uint8_t* H_in,
    const uint8_t* M_in,
    const uint8_t* DownW,
    const uint8_t* ForgetW,
    const uint8_t* GainW,
    uint8_t* Out,
    uint32_t T,
    uint32_t H,
    uint32_t rank,
    float eps,
    int h_dt,
    int m_dt,
    int dw_dt,
    int fw_dt,
    int gw_dt,
    int out_dt
) {
    extern __shared__ float smem[];
    float* s_cat = smem;
    float* s_down = smem + 2u * H;
    __shared__ float s_h_red[32];
    __shared__ float s_m_red[32];

    uint32_t ti = blockIdx.x;
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    if (ti >= T || H == 0u) return;

    size_t h_eb = (h_dt == DTYPE_F32) ? 4u : ((h_dt == DTYPE_F16 || h_dt == DTYPE_BF16) ? 2u : 1u);
    size_t m_eb = (m_dt == DTYPE_F32) ? 4u : ((m_dt == DTYPE_F16 || m_dt == DTYPE_BF16) ? 2u : 1u);
    size_t o_eb = (out_dt == DTYPE_F32) ? 4u : ((out_dt == DTYPE_F16 || out_dt == DTYPE_BF16) ? 2u : 1u);
    const uint8_t* hr = H_in + (size_t)ti * H * h_eb;
    const uint8_t* mr = M_in + (size_t)ti * H * m_eb;
    uint8_t* orow = Out + (size_t)ti * H * o_eb;

    float h_sq = 0.0f;
    float m_sq = 0.0f;
    for (uint32_t c = tid; c < H; c += 1024u) {
        float hv = load_elem(hr, c, h_dt);
        float mv = load_elem(mr, c, m_dt);
        s_cat[c] = hv;
        s_cat[H + c] = mv;
        h_sq += hv * hv;
        m_sq += mv * mv;
    }
    h_sq = warp_reduce_sum(h_sq);
    m_sq = warp_reduce_sum(m_sq);
    if (lane == 0u) {
        s_h_red[wid] = h_sq;
        s_m_red[wid] = m_sq;
    }
    __syncthreads();

    if (wid == 0u) {
        float ht = warp_reduce_sum(s_h_red[lane]);
        float mt = warp_reduce_sum(s_m_red[lane]);
        if (lane == 0u) {
            s_h_red[0] = rsqrtf(ht / (float)H + eps);
            s_m_red[0] = rsqrtf(mt / (float)H + eps);
        }
    }
    __syncthreads();

    float h_inv = s_h_red[0];
    float m_inv = s_m_red[0];
    for (uint32_t c = tid; c < H; c += 1024u) {
        s_cat[c] *= h_inv;
        s_cat[H + c] *= m_inv;
    }
    __syncthreads();

    uint32_t two_h = 2u * H;
    size_t dw_eb = (dw_dt == DTYPE_F32) ? 4u : ((dw_dt == DTYPE_F16 || dw_dt == DTYPE_BF16) ? 2u : 1u);
    bool dw_vec8 = (dw_dt == DTYPE_BF16 || dw_dt == DTYPE_F16) && ((two_h & 7u) == 0u) && (((uint64_t)DownW & 15u) == 0u);
    bool dw_vec4 = (dw_dt == DTYPE_F32) && ((two_h & 3u) == 0u) && (((uint64_t)DownW & 15u) == 0u);
    for (uint32_t r = wid; r < rank; r += 32u) {
        float dot = 0.0f;
        if (dw_vec8) {
            uint32_t c8_n = two_h >> 3;
            const uint4* wp = (const uint4*)(DownW + (size_t)r * two_h * 2u);
            const float4* sc4 = (const float4*)s_cat;
            for (uint32_t i = lane; i < c8_n; i += 32u) {
                uint4 raw = wp[i];
                const uint16_t* h = (const uint16_t*)&raw;
                float4 a0 = sc4[i * 2u];
                float4 a1 = sc4[i * 2u + 1u];
                if (dw_dt == DTYPE_BF16) {
                    dot += a0.x * bf16_bits_to_f32(h[0]) + a0.y * bf16_bits_to_f32(h[1])
                         + a0.z * bf16_bits_to_f32(h[2]) + a0.w * bf16_bits_to_f32(h[3])
                         + a1.x * bf16_bits_to_f32(h[4]) + a1.y * bf16_bits_to_f32(h[5])
                         + a1.z * bf16_bits_to_f32(h[6]) + a1.w * bf16_bits_to_f32(h[7]);
                } else {
                    dot += a0.x * f16_bits_to_f32(h[0]) + a0.y * f16_bits_to_f32(h[1])
                         + a0.z * f16_bits_to_f32(h[2]) + a0.w * f16_bits_to_f32(h[3])
                         + a1.x * f16_bits_to_f32(h[4]) + a1.y * f16_bits_to_f32(h[5])
                         + a1.z * f16_bits_to_f32(h[6]) + a1.w * f16_bits_to_f32(h[7]);
                }
            }
        } else if (dw_vec4) {
            uint32_t c4_n = two_h >> 2;
            const float4* wp = (const float4*)((const float*)DownW + (size_t)r * two_h);
            const float4* sc4 = (const float4*)s_cat;
            for (uint32_t i = lane; i < c4_n; i += 32u) {
                float4 w = wp[i];
                float4 a = sc4[i];
                dot += w.x * a.x + w.y * a.y + w.z * a.z + w.w * a.w;
            }
        } else {
            const uint8_t* dwr = DownW + (size_t)r * two_h * dw_eb;
            for (uint32_t c = lane; c < two_h; c += 32u) {
                dot += load_elem(dwr, c, dw_dt) * s_cat[c];
            }
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0u) s_down[r] = dot;
    }
    __syncthreads();

    bool fg_vec8 = (fw_dt == DTYPE_BF16 || fw_dt == DTYPE_F16)
        && (gw_dt == fw_dt)
        && ((rank & 7u) == 0u)
        && (((uint64_t)ForgetW & 15u) == 0u)
        && (((uint64_t)GainW & 15u) == 0u);
    if (fg_vec8) {
        uint32_t r8_n = rank >> 3;
        uint32_t sub_id = lane >> 3;
        uint32_t sub_lane = lane & 7u;
        for (uint32_t n = wid * 4u + sub_id; n < H; n += 128u) {
            const uint4* fwp = (const uint4*)(ForgetW + (size_t)n * rank * 2u);
            const uint4* gwp = (const uint4*)(GainW + (size_t)n * rank * 2u);
            float fg = 0.0f;
            float gn = 0.0f;
            for (uint32_t i = sub_lane; i < r8_n; i += 8u) {
                uint4 fraw = fwp[i];
                uint4 graw = gwp[i];
                const uint16_t* fh = (const uint16_t*)&fraw;
                const uint16_t* gh = (const uint16_t*)&graw;
                float4 d0 = *(const float4*)&s_down[i * 8u];
                float4 d1 = *(const float4*)&s_down[i * 8u + 4u];
                if (fw_dt == DTYPE_BF16) {
                    fg += d0.x * bf16_bits_to_f32(fh[0]) + d0.y * bf16_bits_to_f32(fh[1])
                        + d0.z * bf16_bits_to_f32(fh[2]) + d0.w * bf16_bits_to_f32(fh[3])
                        + d1.x * bf16_bits_to_f32(fh[4]) + d1.y * bf16_bits_to_f32(fh[5])
                        + d1.z * bf16_bits_to_f32(fh[6]) + d1.w * bf16_bits_to_f32(fh[7]);
                    gn += d0.x * bf16_bits_to_f32(gh[0]) + d0.y * bf16_bits_to_f32(gh[1])
                        + d0.z * bf16_bits_to_f32(gh[2]) + d0.w * bf16_bits_to_f32(gh[3])
                        + d1.x * bf16_bits_to_f32(gh[4]) + d1.y * bf16_bits_to_f32(gh[5])
                        + d1.z * bf16_bits_to_f32(gh[6]) + d1.w * bf16_bits_to_f32(gh[7]);
                } else {
                    fg += d0.x * f16_bits_to_f32(fh[0]) + d0.y * f16_bits_to_f32(fh[1])
                        + d0.z * f16_bits_to_f32(fh[2]) + d0.w * f16_bits_to_f32(fh[3])
                        + d1.x * f16_bits_to_f32(fh[4]) + d1.y * f16_bits_to_f32(fh[5])
                        + d1.z * f16_bits_to_f32(fh[6]) + d1.w * f16_bits_to_f32(fh[7]);
                    gn += d0.x * f16_bits_to_f32(gh[0]) + d0.y * f16_bits_to_f32(gh[1])
                        + d0.z * f16_bits_to_f32(gh[2]) + d0.w * f16_bits_to_f32(gh[3])
                        + d1.x * f16_bits_to_f32(gh[4]) + d1.y * f16_bits_to_f32(gh[5])
                        + d1.z * f16_bits_to_f32(gh[6]) + d1.w * f16_bits_to_f32(gh[7]);
                }
            }
            for (int off = 4; off > 0; off >>= 1) {
                fg += __shfl_down_sync(0xFFFFFFFFu, fg, off, 8);
                gn += __shfl_down_sync(0xFFFFFFFFu, gn, off, 8);
            }
            if (sub_lane == 0u) {
                float hv = load_elem(hr, n, h_dt);
                float mv = load_elem(mr, n, m_dt);
                store_elem(orow, n, out_dt, (1.0f - tanhf(fg)) * hv + tanhf(gn) * mv);
            }
        }
    } else {
        size_t fw_eb = (fw_dt == DTYPE_F32) ? 4u : ((fw_dt == DTYPE_F16 || fw_dt == DTYPE_BF16) ? 2u : 1u);
        size_t gw_eb = (gw_dt == DTYPE_F32) ? 4u : ((gw_dt == DTYPE_F16 || gw_dt == DTYPE_BF16) ? 2u : 1u);
        for (uint32_t n = wid; n < H; n += 32u) {
            const uint8_t* fwr = ForgetW + (size_t)n * rank * fw_eb;
            const uint8_t* gwr = GainW + (size_t)n * rank * gw_eb;
            float fg = 0.0f;
            float gn = 0.0f;
            for (uint32_t r = lane; r < rank; r += 32u) {
                float d = s_down[r];
                fg += d * load_elem(fwr, r, fw_dt);
                gn += d * load_elem(gwr, r, gw_dt);
            }
            fg = warp_reduce_sum(fg);
            gn = warp_reduce_sum(gn);
            if (lane == 0u) {
                float hv = load_elem(hr, n, h_dt);
                float mv = load_elem(mr, n, m_dt);
                store_elem(orow, n, out_dt, (1.0f - tanhf(fg)) * hv + tanhf(gn) * mv);
            }
        }
    }
}

extern "C" __global__ void inkling2_attn_res_mix_rmsnorm_kernel(
    const uint8_t* S0,
    const uint8_t* S1,
    const uint8_t* S2,
    const uint8_t* S3,
    const uint8_t* S4,
    const uint8_t* S5,
    uint32_t state_dts,
    uint32_t K,
    const uint8_t* Queries,
    uint32_t Q,
    const uint8_t* Nw0,
    const uint8_t* Nw1,
    const uint8_t* Nw2,
    const uint8_t* Nw3,
    uint32_t nw_dts,
    uint8_t* Out0,
    uint8_t* Out1,
    uint8_t* Out2,
    uint8_t* Out3,
    uint32_t out_dts,
    uint32_t T,
    uint32_t H,
    float eps,
    int q_dt
) {
    extern __shared__ float s_mix[];
    __shared__ float s_inv[6];
    __shared__ float s_w[4][6];
    __shared__ float s_norm_inv[4];
    __shared__ float s_red[8];

    uint32_t ti = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (ti >= T || K == 0u || Q == 0u) return;

    const uint8_t* S[6] = { S0, S1, S2, S3, S4, S5 };
    const uint8_t* Nw[4] = { Nw0, Nw1, Nw2, Nw3 };
    uint8_t* Outs[4] = { Out0, Out1, Out2, Out3 };
    float scale = rsqrtf((float)H);
    size_t row_base = (size_t)ti * H;
    bool q_vec4 = (q_dt == DTYPE_F32) && ((H & 3u) == 0u) && (((uint64_t)Queries & 15u) == 0u);

    for (uint32_t s = 0u; s < K; s++) {
        int sdt = (int)((state_dts >> (s * 4u)) & 0xFu);
        float sq = 0.0f;
        float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool s_vec4 = (sdt == DTYPE_F32) && q_vec4 && (((uint64_t)S[s] & 15u) == 0u);
        bool s_bf4 = (sdt == DTYPE_BF16) && q_vec4 && (((uint64_t)S[s] & 7u) == 0u);

        if (s_vec4) {
            uint32_t h4 = H >> 2;
            const float4* sp = (const float4*)((const float*)S[s] + row_base);
            for (uint32_t i = tid; i < h4; i += 256u) {
                float4 sv = sp[i];
                sq += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
                for (uint32_t qi = 0u; qi < Q; qi++) {
                    const float4* qp = (const float4*)((const float*)Queries + (size_t)qi * H);
                    float4 qv = qp[i];
                    dots[qi] += qv.x * sv.x + qv.y * sv.y + qv.z * sv.z + qv.w * sv.w;
                }
            }
        } else if (s_bf4) {
            uint32_t h4 = H >> 2;
            const uint2* sp = (const uint2*)((const uint16_t*)S[s] + row_base);
            for (uint32_t i = tid; i < h4; i += 256u) {
                uint2 raw = sp[i];
                float v0 = bf16_bits_to_f32((uint16_t)(raw.x & 0xFFFFu));
                float v1 = bf16_bits_to_f32((uint16_t)(raw.x >> 16));
                float v2 = bf16_bits_to_f32((uint16_t)(raw.y & 0xFFFFu));
                float v3 = bf16_bits_to_f32((uint16_t)(raw.y >> 16));
                sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                for (uint32_t qi = 0u; qi < Q; qi++) {
                    const float4* qp = (const float4*)((const float*)Queries + (size_t)qi * H);
                    float4 qv = qp[i];
                    dots[qi] += qv.x * v0 + qv.y * v1 + qv.z * v2 + qv.w * v3;
                }
            }
        } else {
            size_t s_eb = (sdt == DTYPE_F32) ? 4u : ((sdt == DTYPE_F16 || sdt == DTYPE_BF16) ? 2u : 1u);
            const uint8_t* sr = S[s] + row_base * s_eb;
            for (uint32_t h = tid; h < H; h += 256u) {
                float v = load_elem(sr, h, sdt);
                sq += v * v;
                for (uint32_t qi = 0u; qi < Q; qi++) {
                    dots[qi] += load_elem(Queries, (uint32_t)((size_t)qi * H + h), q_dt) * v;
                }
            }
        }

        float ws = warp_reduce_sum(sq);
        if ((tid & 31u) == 0u) s_red[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; w++) tot += s_red[w];
            s_inv[s] = rsqrtf(tot / (float)H + eps);
        }
        __syncthreads();
        float inv_s = s_inv[s];

        for (uint32_t qi = 0u; qi < Q; qi++) {
            float wd = warp_reduce_sum(dots[qi]);
            if ((tid & 31u) == 0u) s_red[tid >> 5] = wd;
            __syncthreads();
            if (tid == 0u) {
                float tot = 0.0f;
                for (int w = 0; w < 8; w++) tot += s_red[w];
                s_w[qi][s] = tot * inv_s * scale;
            }
            __syncthreads();
        }
    }

    if (tid < Q) {
        uint32_t qi = tid;
        float ml = -1e38f;
        for (uint32_t s = 0u; s < K; s++) ml = fmaxf(ml, s_w[qi][s]);
        float se = 0.0f;
        for (uint32_t s = 0u; s < K; s++) {
            float e = expf(s_w[qi][s] - ml);
            s_w[qi][s] = e;
            se += e;
        }
        float ie = 1.0f / se;
        for (uint32_t s = 0u; s < K; s++) s_w[qi][s] *= ie;
    }
    __syncthreads();

    float norm_sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool p2_vec4 = ((H & 3u) == 0u);
    if (p2_vec4) {
        for (uint32_t s = 0u; s < K; s++) {
            int sdt = (int)((state_dts >> (s * 4u)) & 0xFu);
            if (!((sdt == DTYPE_F32 && (((uint64_t)S[s] & 15u) == 0u))
                  || (sdt == DTYPE_BF16 && (((uint64_t)S[s] & 7u) == 0u)))) {
                p2_vec4 = false;
                break;
            }
        }
    }
    if (p2_vec4) {
        uint32_t h4 = H >> 2;
        for (uint32_t i = tid; i < h4; i += 256u) {
            float u0[6], u1[6], u2[6], u3[6];
            for (uint32_t s = 0u; s < K; s++) {
                int sdt = (int)((state_dts >> (s * 4u)) & 0xFu);
                float is = s_inv[s];
                if (sdt == DTYPE_F32) {
                    float4 sv = ((const float4*)((const float*)S[s] + row_base))[i];
                    u0[s] = sv.x * is; u1[s] = sv.y * is; u2[s] = sv.z * is; u3[s] = sv.w * is;
                } else {
                    uint2 raw = ((const uint2*)((const uint16_t*)S[s] + row_base))[i];
                    u0[s] = bf16_bits_to_f32((uint16_t)(raw.x & 0xFFFFu)) * is;
                    u1[s] = bf16_bits_to_f32((uint16_t)(raw.x >> 16)) * is;
                    u2[s] = bf16_bits_to_f32((uint16_t)(raw.y & 0xFFFFu)) * is;
                    u3[s] = bf16_bits_to_f32((uint16_t)(raw.y >> 16)) * is;
                }
            }
            for (uint32_t qi = 0u; qi < Q; qi++) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t s = 0u; s < K; s++) {
                    float w = s_w[qi][s];
                    a0 += w * u0[s]; a1 += w * u1[s]; a2 += w * u2[s]; a3 += w * u3[s];
                }
                ((float4*)(s_mix + (size_t)qi * H))[i] = make_float4(a0, a1, a2, a3);
                norm_sq[qi] += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
            }
        }
    } else {
        for (uint32_t h = tid; h < H; h += 256u) {
            float u[6];
            for (uint32_t s = 0u; s < K; s++) {
                int sdt = (int)((state_dts >> (s * 4u)) & 0xFu);
                size_t s_eb = (sdt == DTYPE_F32) ? 4u : ((sdt == DTYPE_F16 || sdt == DTYPE_BF16) ? 2u : 1u);
                u[s] = load_elem(S[s] + row_base * s_eb, h, sdt) * s_inv[s];
            }
            for (uint32_t qi = 0u; qi < Q; qi++) {
                float acc = 0.0f;
                for (uint32_t s = 0u; s < K; s++) acc += s_w[qi][s] * u[s];
                s_mix[(size_t)qi * H + h] = acc;
                norm_sq[qi] += acc * acc;
            }
        }
    }
    for (uint32_t qi = 0u; qi < Q; qi++) {
        float ws = warp_reduce_sum(norm_sq[qi]);
        if ((tid & 31u) == 0u) s_red[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; w++) tot += s_red[w];
            s_norm_inv[qi] = rsqrtf(tot / (float)H + eps);
        }
        __syncthreads();
    }

    for (uint32_t qi = 0u; qi < Q; qi++) {
        int nw_dt = (int)((nw_dts >> (qi * 4u)) & 0xFu);
        int odt = (int)((out_dts >> (qi * 4u)) & 0xFu);
        size_t o_eb = (odt == DTYPE_F32) ? 4u : ((odt == DTYPE_F16 || odt == DTYPE_BF16) ? 2u : 1u);
        uint8_t* orow = Outs[qi] + row_base * o_eb;
        const uint8_t* nwr = Nw[qi];
        float ni = s_norm_inv[qi];
        const float* mix_row = s_mix + (size_t)qi * H;
        if (((H & 3u) == 0u)
            && ((nw_dt == DTYPE_BF16 && (((uint64_t)nwr & 7u) == 0u))
                || (nw_dt == DTYPE_F32 && (((uint64_t)nwr & 15u) == 0u)))
            && ((odt == DTYPE_BF16 && (((uint64_t)orow & 7u) == 0u))
                || (odt == DTYPE_F32 && (((uint64_t)orow & 15u) == 0u)))) {
            uint32_t h4 = H >> 2;
            const float4* mp4 = (const float4*)mix_row;
            for (uint32_t i = tid; i < h4; i += 256u) {
                float4 mv = mp4[i];
                float4 wv;
                if (nw_dt == DTYPE_F32) {
                    wv = ((const float4*)nwr)[i];
                } else {
                    uint2 raw = ((const uint2*)nwr)[i];
                    wv = make_float4(
                        bf16_bits_to_f32((uint16_t)(raw.x & 0xFFFFu)),
                        bf16_bits_to_f32((uint16_t)(raw.x >> 16)),
                        bf16_bits_to_f32((uint16_t)(raw.y & 0xFFFFu)),
                        bf16_bits_to_f32((uint16_t)(raw.y >> 16))
                    );
                }
                float r0 = mv.x * ni * wv.x, r1 = mv.y * ni * wv.y;
                float r2 = mv.z * ni * wv.z, r3 = mv.w * ni * wv.w;
                if (odt == DTYPE_F32) {
                    ((float4*)orow)[i] = make_float4(r0, r1, r2, r3);
                } else {
                    uint32_t lo = (uint32_t)f32_to_bf16_bits(r0) | ((uint32_t)f32_to_bf16_bits(r1) << 16);
                    uint32_t hi = (uint32_t)f32_to_bf16_bits(r2) | ((uint32_t)f32_to_bf16_bits(r3) << 16);
                    ((uint2*)orow)[i] = make_uint2(lo, hi);
                }
            }
        } else {
            for (uint32_t h = tid; h < H; h += 256u) {
                float v = mix_row[h] * ni * load_elem(nwr, h, nw_dt);
                store_elem(orow, h, odt, v);
            }
        }
    }
}

extern "C" __global__ void inkling2_attn_res_msg_gate_rmsnorm_kernel(
    const uint8_t* S0,
    const uint8_t* S1,
    const uint8_t* S2,
    const uint8_t* S3,
    const uint8_t* S4,
    const uint8_t* S5,
    uint32_t state_dts,
    uint32_t K,
    const uint8_t* Queries,
    uint32_t has_queries,
    uint32_t shared_res_q,
    uint32_t Q,
    int q_dt,
    const uint8_t* M0,
    const uint8_t* M1,
    const uint8_t* M2,
    uint32_t m_dts,
    const uint8_t* Dw0,
    const uint8_t* Dw1,
    const uint8_t* Dw2,
    uint32_t dw_dts,
    const uint8_t* Fw0,
    const uint8_t* Fw1,
    const uint8_t* Fw2,
    uint32_t fw_dts,
    const uint8_t* Gw0,
    const uint8_t* Gw1,
    const uint8_t* Gw2,
    uint32_t gw_dts,
    const uint8_t* Nw0,
    const uint8_t* Nw1,
    const uint8_t* Nw2,
    uint32_t nw_dts,
    uint8_t* Out0,
    uint8_t* Out1,
    uint8_t* Out2,
    uint32_t out_dts,
    uint32_t T,
    uint32_t H,
    uint32_t rank,
    float eps
) {
    extern __shared__ float smem[];
    float* s_h = smem;
    float* s_m = smem + H;
    float* s_down = smem + 2u * H;
    __shared__ float s_inv[6];
    __shared__ float s_w[6];
    __shared__ float s_red0[16];
    __shared__ float s_red1[16];
    __shared__ float s_h_inv;
    __shared__ float s_m_inv;
    __shared__ float s_out_inv;

    uint32_t ti = blockIdx.x;
    uint32_t qi = blockIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t wid = threadIdx.y;
    uint32_t tid = wid * 32u + lane;
    if (ti >= T || qi >= Q || K == 0u || H == 0u) return;

    const uint8_t* S[6] = { S0, S1, S2, S3, S4, S5 };
    const uint8_t* Ms[3] = { M0, M1, M2 };
    const uint8_t* Dws[3] = { Dw0, Dw1, Dw2 };
    const uint8_t* Fws[3] = { Fw0, Fw1, Fw2 };
    const uint8_t* Gws[3] = { Gw0, Gw1, Gw2 };
    const uint8_t* Nws[3] = { Nw0, Nw1, Nw2 };
    uint8_t* Outs[3] = { Out0, Out1, Out2 };

    size_t row_base = (size_t)ti * H;
    int m_dt = (int)((m_dts >> (qi * 4u)) & 0xFu);
    size_t m_eb = (m_dt == DTYPE_F32) ? 4u : ((m_dt == DTYPE_F16 || m_dt == DTYPE_BF16) ? 2u : 1u);
    const uint8_t* mr = Ms[qi] + row_base * m_eb;

    if (has_queries != 0u) {
        uint32_t q_idx = (shared_res_q != 0u) ? 0u : qi;
        float scale = rsqrtf((float)H);
        bool q_vec4 = (q_dt == DTYPE_F32) && ((H & 3u) == 0u) && (((uint64_t)Queries & 15u) == 0u);
        for (uint32_t s = 0u; s < K; s++) {
            int sdt = (int)((state_dts >> (s * 4u)) & 0xFu);
            float sq = 0.0f;
            float dot = 0.0f;
            if (sdt == DTYPE_F32 && q_vec4 && (((uint64_t)S[s] & 15u) == 0u)) {
                uint32_t h4 = H >> 2;
                const float4* sp = (const float4*)((const float*)S[s] + row_base);
                const float4* qp = (const float4*)((const float*)Queries + (size_t)q_idx * H);
                for (uint32_t i = tid; i < h4; i += 512u) {
                    float4 sv = sp[i];
                    float4 qv = qp[i];
                    sq += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
                    dot += qv.x * sv.x + qv.y * sv.y + qv.z * sv.z + qv.w * sv.w;
                }
            } else if (sdt == DTYPE_BF16 && q_vec4 && (((uint64_t)S[s] & 7u) == 0u)) {
                uint32_t h4 = H >> 2;
                const uint2* sp = (const uint2*)((const uint16_t*)S[s] + row_base);
                const float4* qp = (const float4*)((const float*)Queries + (size_t)q_idx * H);
                for (uint32_t i = tid; i < h4; i += 512u) {
                    uint2 raw = sp[i];
                    float4 qv = qp[i];
                    float v0 = bf16_bits_to_f32((uint16_t)(raw.x & 0xFFFFu));
                    float v1 = bf16_bits_to_f32((uint16_t)(raw.x >> 16));
                    float v2 = bf16_bits_to_f32((uint16_t)(raw.y & 0xFFFFu));
                    float v3 = bf16_bits_to_f32((uint16_t)(raw.y >> 16));
                    sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                    dot += qv.x * v0 + qv.y * v1 + qv.z * v2 + qv.w * v3;
                }
            } else {
                size_t s_eb = (sdt == DTYPE_F32) ? 4u : ((sdt == DTYPE_F16 || sdt == DTYPE_BF16) ? 2u : 1u);
                const uint8_t* sr = S[s] + row_base * s_eb;
                for (uint32_t c = tid; c < H; c += 512u) {
                    float v = load_elem(sr, c, sdt);
                    sq += v * v;
                    dot += load_elem(Queries, (uint32_t)((size_t)q_idx * H + c), q_dt) * v;
                }
            }
            float w_sq = warp_reduce_sum(sq);
            float w_dt = warp_reduce_sum(dot);
            if (lane == 0u) {
                s_red0[wid] = w_sq;
                s_red1[wid] = w_dt;
            }
            __syncthreads();
            if (tid == 0u) {
                float t_sq = 0.0f, t_dt = 0.0f;
                for (int w = 0; w < 16; w++) { t_sq += s_red0[w]; t_dt += s_red1[w]; }
                float inv_s = rsqrtf(t_sq / (float)H + eps);
                s_inv[s] = inv_s;
                s_w[s] = t_dt * inv_s * scale;
            }
            __syncthreads();
        }
        if (tid == 0u) {
            float ml = -1e38f;
            for (uint32_t s = 0u; s < K; s++) ml = fmaxf(ml, s_w[s]);
            float se = 0.0f;
            for (uint32_t s = 0u; s < K; s++) {
                float e = expf(s_w[s] - ml);
                s_w[s] = e;
                se += e;
            }
            float ie = 1.0f / se;
            for (uint32_t s = 0u; s < K; s++) s_w[s] *= ie;
        }
        __syncthreads();

        float h_sq = 0.0f, m_sq = 0.0f;
        for (uint32_t c = tid; c < H; c += 512u) {
            float hv = 0.0f;
            for (uint32_t s = 0u; s < K; s++) {
                int sdt = (int)((state_dts >> (s * 4u)) & 0xFu);
                size_t s_eb = (sdt == DTYPE_F32) ? 4u : ((sdt == DTYPE_F16 || sdt == DTYPE_BF16) ? 2u : 1u);
                hv += s_w[s] * (load_elem(S[s] + row_base * s_eb, c, sdt) * s_inv[s]);
            }
            float mv = load_elem(mr, c, m_dt);
            s_h[c] = hv;
            s_m[c] = mv;
            h_sq += hv * hv;
            m_sq += mv * mv;
        }
        float wh = warp_reduce_sum(h_sq);
        float wm = warp_reduce_sum(m_sq);
        if (lane == 0u) {
            s_red0[wid] = wh;
            s_red1[wid] = wm;
        }
        __syncthreads();
        if (tid == 0u) {
            float th = 0.0f, tm = 0.0f;
            for (int w = 0; w < 16; w++) { th += s_red0[w]; tm += s_red1[w]; }
            s_h_inv = rsqrtf(th / (float)H + eps);
            s_m_inv = rsqrtf(tm / (float)H + eps);
        }
        __syncthreads();
    } else {
        int s0_dt = (int)(state_dts & 0xFu);
        size_t s0_eb = (s0_dt == DTYPE_F32) ? 4u : ((s0_dt == DTYPE_F16 || s0_dt == DTYPE_BF16) ? 2u : 1u);
        const uint8_t* s0r = S0 + row_base * s0_eb;
        float h_sq = 0.0f, m_sq = 0.0f;
        for (uint32_t c = tid; c < H; c += 512u) {
            float hv = load_elem(s0r, c, s0_dt);
            float mv = load_elem(mr, c, m_dt);
            s_h[c] = hv;
            s_m[c] = mv;
            h_sq += hv * hv;
            m_sq += mv * mv;
        }
        float wh = warp_reduce_sum(h_sq);
        float wm = warp_reduce_sum(m_sq);
        if (lane == 0u) {
            s_red0[wid] = wh;
            s_red1[wid] = wm;
        }
        __syncthreads();
        if (tid == 0u) {
            float th = 0.0f, tm = 0.0f;
            for (int w = 0; w < 16; w++) { th += s_red0[w]; tm += s_red1[w]; }
            s_h_inv = rsqrtf(th / (float)H + eps);
            s_m_inv = rsqrtf(tm / (float)H + eps);
        }
        __syncthreads();
    }

    float h_inv = s_h_inv;
    float m_inv = s_m_inv;
    const uint8_t* DownW = Dws[qi];
    int dw_dt = (int)((dw_dts >> (qi * 4u)) & 0xFu);
    uint32_t two_h = 2u * H;
    size_t dw_eb = (dw_dt == DTYPE_F32) ? 4u : ((dw_dt == DTYPE_F16 || dw_dt == DTYPE_BF16) ? 2u : 1u);
    bool dw_vec8 = (dw_dt == DTYPE_BF16 || dw_dt == DTYPE_F16) && ((H & 7u) == 0u) && (((uint64_t)DownW & 15u) == 0u);
    bool dw_vec4 = (dw_dt == DTYPE_F32) && ((H & 3u) == 0u) && (((uint64_t)DownW & 15u) == 0u);
    for (uint32_t r = wid; r < rank; r += 16u) {
        float dh = 0.0f, dm = 0.0f;
        if (dw_vec8) {
            uint32_t h8 = H >> 3;
            const uint4* wph = (const uint4*)(DownW + (size_t)r * two_h * 2u);
            const uint4* wpm = (const uint4*)(DownW + ((size_t)r * two_h + H) * 2u);
            const float4* sh4 = (const float4*)s_h;
            const float4* sm4 = (const float4*)s_m;
            bool is_bf = (dw_dt == DTYPE_BF16);
            for (uint32_t i = lane; i < h8; i += 32u) {
                uint4 rh = wph[i], rm = wpm[i];
                const uint16_t* ph = (const uint16_t*)&rh;
                const uint16_t* pm = (const uint16_t*)&rm;
                float4 h0 = sh4[i * 2u], h1 = sh4[i * 2u + 1u];
                float4 m0 = sm4[i * 2u], m1 = sm4[i * 2u + 1u];
                if (is_bf) {
                    dh += h0.x * bf16_bits_to_f32(ph[0]) + h0.y * bf16_bits_to_f32(ph[1])
                        + h0.z * bf16_bits_to_f32(ph[2]) + h0.w * bf16_bits_to_f32(ph[3])
                        + h1.x * bf16_bits_to_f32(ph[4]) + h1.y * bf16_bits_to_f32(ph[5])
                        + h1.z * bf16_bits_to_f32(ph[6]) + h1.w * bf16_bits_to_f32(ph[7]);
                    dm += m0.x * bf16_bits_to_f32(pm[0]) + m0.y * bf16_bits_to_f32(pm[1])
                        + m0.z * bf16_bits_to_f32(pm[2]) + m0.w * bf16_bits_to_f32(pm[3])
                        + m1.x * bf16_bits_to_f32(pm[4]) + m1.y * bf16_bits_to_f32(pm[5])
                        + m1.z * bf16_bits_to_f32(pm[6]) + m1.w * bf16_bits_to_f32(pm[7]);
                } else {
                    dh += h0.x * f16_bits_to_f32(ph[0]) + h0.y * f16_bits_to_f32(ph[1])
                        + h0.z * f16_bits_to_f32(ph[2]) + h0.w * f16_bits_to_f32(ph[3])
                        + h1.x * f16_bits_to_f32(ph[4]) + h1.y * f16_bits_to_f32(ph[5])
                        + h1.z * f16_bits_to_f32(ph[6]) + h1.w * f16_bits_to_f32(ph[7]);
                    dm += m0.x * f16_bits_to_f32(pm[0]) + m0.y * f16_bits_to_f32(pm[1])
                        + m0.z * f16_bits_to_f32(pm[2]) + m0.w * f16_bits_to_f32(pm[3])
                        + m1.x * f16_bits_to_f32(pm[4]) + m1.y * f16_bits_to_f32(pm[5])
                        + m1.z * f16_bits_to_f32(pm[6]) + m1.w * f16_bits_to_f32(pm[7]);
                }
            }
        } else if (dw_vec4) {
            uint32_t h4 = H >> 2;
            const float4* wph = (const float4*)((const float*)DownW + (size_t)r * two_h);
            const float4* wpm = (const float4*)((const float*)DownW + (size_t)r * two_h + H);
            const float4* sh4 = (const float4*)s_h;
            const float4* sm4 = (const float4*)s_m;
            for (uint32_t i = lane; i < h4; i += 32u) {
                float4 wh4 = wph[i], wm4 = wpm[i];
                float4 hv4 = sh4[i], mv4 = sm4[i];
                dh += wh4.x * hv4.x + wh4.y * hv4.y + wh4.z * hv4.z + wh4.w * hv4.w;
                dm += wm4.x * mv4.x + wm4.y * mv4.y + wm4.z * mv4.z + wm4.w * mv4.w;
            }
        } else {
            const uint8_t* dwr = DownW + (size_t)r * two_h * dw_eb;
            for (uint32_t c = lane; c < H; c += 32u) {
                dh += load_elem(dwr, c, dw_dt) * s_h[c];
                dm += load_elem(dwr, H + c, dw_dt) * s_m[c];
            }
        }
        dh = warp_reduce_sum(dh);
        dm = warp_reduce_sum(dm);
        if (lane == 0u) s_down[r] = dh * h_inv + dm * m_inv;
    }
    __syncthreads();

    const uint8_t* ForgetW = Fws[qi];
    const uint8_t* GainW = Gws[qi];
    int fw_dt = (int)((fw_dts >> (qi * 4u)) & 0xFu);
    int gw_dt = (int)((gw_dts >> (qi * 4u)) & 0xFu);
    bool fg_vec8 = (fw_dt == DTYPE_BF16 || fw_dt == DTYPE_F16)
        && (gw_dt == fw_dt)
        && ((rank & 7u) == 0u)
        && (((uint64_t)ForgetW & 15u) == 0u)
        && (((uint64_t)GainW & 15u) == 0u);
    float out_sq = 0.0f;
    if (fg_vec8) {
        uint32_t r8_n = rank >> 3;
        uint32_t sub_id = lane >> 3;
        uint32_t sub_lane = lane & 7u;
        for (uint32_t n = wid * 4u + sub_id; n < H; n += 64u) {
            const uint4* fwp = (const uint4*)(ForgetW + (size_t)n * rank * 2u);
            const uint4* gwp = (const uint4*)(GainW + (size_t)n * rank * 2u);
            float fg = 0.0f, gn = 0.0f;
            for (uint32_t i = sub_lane; i < r8_n; i += 8u) {
                uint4 fraw = fwp[i], graw = gwp[i];
                const uint16_t* fh = (const uint16_t*)&fraw;
                const uint16_t* gh = (const uint16_t*)&graw;
                float4 d0 = *(const float4*)&s_down[i * 8u];
                float4 d1 = *(const float4*)&s_down[i * 8u + 4u];
                if (fw_dt == DTYPE_BF16) {
                    fg += d0.x * bf16_bits_to_f32(fh[0]) + d0.y * bf16_bits_to_f32(fh[1])
                        + d0.z * bf16_bits_to_f32(fh[2]) + d0.w * bf16_bits_to_f32(fh[3])
                        + d1.x * bf16_bits_to_f32(fh[4]) + d1.y * bf16_bits_to_f32(fh[5])
                        + d1.z * bf16_bits_to_f32(fh[6]) + d1.w * bf16_bits_to_f32(fh[7]);
                    gn += d0.x * bf16_bits_to_f32(gh[0]) + d0.y * bf16_bits_to_f32(gh[1])
                        + d0.z * bf16_bits_to_f32(gh[2]) + d0.w * bf16_bits_to_f32(gh[3])
                        + d1.x * bf16_bits_to_f32(gh[4]) + d1.y * bf16_bits_to_f32(gh[5])
                        + d1.z * bf16_bits_to_f32(gh[6]) + d1.w * bf16_bits_to_f32(gh[7]);
                } else {
                    fg += d0.x * f16_bits_to_f32(fh[0]) + d0.y * f16_bits_to_f32(fh[1])
                        + d0.z * f16_bits_to_f32(fh[2]) + d0.w * f16_bits_to_f32(fh[3])
                        + d1.x * f16_bits_to_f32(fh[4]) + d1.y * f16_bits_to_f32(fh[5])
                        + d1.z * f16_bits_to_f32(fh[6]) + d1.w * f16_bits_to_f32(fh[7]);
                    gn += d0.x * f16_bits_to_f32(gh[0]) + d0.y * f16_bits_to_f32(gh[1])
                        + d0.z * f16_bits_to_f32(gh[2]) + d0.w * f16_bits_to_f32(gh[3])
                        + d1.x * f16_bits_to_f32(gh[4]) + d1.y * f16_bits_to_f32(gh[5])
                        + d1.z * f16_bits_to_f32(gh[6]) + d1.w * f16_bits_to_f32(gh[7]);
                }
            }
            for (int off = 4; off > 0; off >>= 1) {
                fg += __shfl_down_sync(0xFFFFFFFFu, fg, off, 8);
                gn += __shfl_down_sync(0xFFFFFFFFu, gn, off, 8);
            }
            if (sub_lane == 0u) {
                float gv = (1.0f - tanhf(fg)) * s_h[n] + tanhf(gn) * s_m[n];
                s_h[n] = gv;
                out_sq += gv * gv;
            }
        }
    } else {
        size_t fw_eb = (fw_dt == DTYPE_F32) ? 4u : ((fw_dt == DTYPE_F16 || fw_dt == DTYPE_BF16) ? 2u : 1u);
        size_t gw_eb = (gw_dt == DTYPE_F32) ? 4u : ((gw_dt == DTYPE_F16 || gw_dt == DTYPE_BF16) ? 2u : 1u);
        for (uint32_t n = wid; n < H; n += 16u) {
            const uint8_t* fwr = ForgetW + (size_t)n * rank * fw_eb;
            const uint8_t* gwr = GainW + (size_t)n * rank * gw_eb;
            float fg = 0.0f, gn = 0.0f;
            for (uint32_t r = lane; r < rank; r += 32u) {
                float d = s_down[r];
                fg += d * load_elem(fwr, r, fw_dt);
                gn += d * load_elem(gwr, r, gw_dt);
            }
            fg = warp_reduce_sum(fg);
            gn = warp_reduce_sum(gn);
            if (lane == 0u) {
                float gv = (1.0f - tanhf(fg)) * s_h[n] + tanhf(gn) * s_m[n];
                s_h[n] = gv;
                out_sq += gv * gv;
            }
        }
    }

    float wo = warp_reduce_sum(out_sq);
    if (lane == 0u) s_red0[wid] = wo;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 16; w++) tot += s_red0[w];
        s_out_inv = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();

    float ni = s_out_inv;
    const uint8_t* nwr = Nws[qi];
    int nw_dt = (int)((nw_dts >> (qi * 4u)) & 0xFu);
    int odt = (int)((out_dts >> (qi * 4u)) & 0xFu);
    size_t o_eb = (odt == DTYPE_F32) ? 4u : ((odt == DTYPE_F16 || odt == DTYPE_BF16) ? 2u : 1u);
    uint8_t* orow = Outs[qi] + row_base * o_eb;
    if (((H & 3u) == 0u)
        && ((nw_dt == DTYPE_BF16 && (((uint64_t)nwr & 7u) == 0u))
            || (nw_dt == DTYPE_F32 && (((uint64_t)nwr & 15u) == 0u)))
        && ((odt == DTYPE_BF16 && (((uint64_t)orow & 7u) == 0u))
            || (odt == DTYPE_F32 && (((uint64_t)orow & 15u) == 0u)))) {
        uint32_t h4 = H >> 2;
        const float4* sh4 = (const float4*)s_h;
        for (uint32_t i = tid; i < h4; i += 512u) {
            float4 mv = sh4[i];
            float4 wv;
            if (nw_dt == DTYPE_F32) {
                wv = ((const float4*)nwr)[i];
            } else {
                uint2 raw = ((const uint2*)nwr)[i];
                wv = make_float4(
                    bf16_bits_to_f32((uint16_t)(raw.x & 0xFFFFu)),
                    bf16_bits_to_f32((uint16_t)(raw.x >> 16)),
                    bf16_bits_to_f32((uint16_t)(raw.y & 0xFFFFu)),
                    bf16_bits_to_f32((uint16_t)(raw.y >> 16))
                );
            }
            float r0 = mv.x * ni * wv.x, r1 = mv.y * ni * wv.y;
            float r2 = mv.z * ni * wv.z, r3 = mv.w * ni * wv.w;
            if (odt == DTYPE_F32) {
                ((float4*)orow)[i] = make_float4(r0, r1, r2, r3);
            } else {
                uint32_t lo = (uint32_t)f32_to_bf16_bits(r0) | ((uint32_t)f32_to_bf16_bits(r1) << 16);
                uint32_t hi = (uint32_t)f32_to_bf16_bits(r2) | ((uint32_t)f32_to_bf16_bits(r3) << 16);
                ((uint2*)orow)[i] = make_uint2(lo, hi);
            }
        }
    } else {
        for (uint32_t c = tid; c < H; c += 512u) {
            store_elem(orow, c, odt, s_h[c] * ni * load_elem(nwr, c, nw_dt));
        }
    }
}

extern "C" __global__ void inkling2_kv_sconv_norm_cache_decode_kernel(
    const uint8_t* KProj,
    const uint8_t* VProj,
    const uint8_t* KStaticW,
    const uint8_t* KDynW,
    const uint8_t* VStaticW,
    const uint8_t* VDynW,
    uint32_t k_is_dyn,
    uint32_t v_is_dyn,
    float* KConvPool,
    float* VConvPool,
    const uint32_t* SeqSlots,
    uint8_t* KCache,
    uint8_t* VCache,
    const int* SlotMapping,
    uint32_t num_seqs,
    uint32_t H_kv,
    uint32_t D,
    uint32_t kernel_size,
    uint32_t block_size,
    float qk_thresh,
    float eps,
    float k_inv_scale,
    float v_inv_scale,
    int kp_dt,
    int vp_dt,
    int ksw_dt,
    int kdw_dt,
    int vsw_dt,
    int vdw_dt,
    int cache_dt
) {
    uint32_t hi = blockIdx.x;
    uint32_t s = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (s >= num_seqs || hi >= H_kv || D > 256u) return;

    uint32_t C = H_kv * D;
    uint32_t hist = (kernel_size > 0u) ? (kernel_size - 1u) : 0u;
    uint32_t conv_slot = SeqSlots[s];
    uint32_t dw_base = (s * H_kv + hi) * kernel_size;
    float res_static = rsqrtf((float)kernel_size + 1.0f);
    float res_dyn = rsqrtf(2.0f * (float)kernel_size + 1.0f);

    float kv[8];
    float vv[8];
    float k_sq = 0.0f;
    float v_sq = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        if (d < D) {
            uint32_t c = hi * D + d;
            float kx = load_elem(KProj, s * C + c, kp_dt);
            float* kp = KConvPool + (size_t)(conv_slot * C + c) * hist;
            float k_out;
            if (k_is_dyn != 0u) {
                float w0 = load_elem(KStaticW, c, ksw_dt) + load_elem(KDynW, dw_base, kdw_dt);
                float conv = kx * w0;
                for (uint32_t lag = 1u; lag < kernel_size; lag++) {
                    float wl = load_elem(KStaticW, lag * C + c, ksw_dt) + load_elem(KDynW, dw_base + lag, kdw_dt);
                    conv += kp[hist - lag] * wl;
                }
                if (hist > 0u) {
                    for (uint32_t k = 0u; k + 1u < hist; k++) kp[k] = kp[k + 1u];
                    kp[hist - 1u] = kx;
                }
                k_out = (conv + kx) * res_dyn;
            } else {
                uint32_t w_base = c * kernel_size;
                float conv = 0.0f;
                for (uint32_t k = 0u; k < hist; k++) {
                    conv += kp[k] * load_elem(KStaticW, w_base + k, ksw_dt);
                }
                conv += kx * load_elem(KStaticW, w_base + hist, ksw_dt);
                if (hist > 0u) {
                    for (uint32_t k = 0u; k + 1u < hist; k++) kp[k] = kp[k + 1u];
                    kp[hist - 1u] = kx;
                }
                k_out = (conv + kx) * res_static;
            }

            float vx = load_elem(VProj, s * C + c, vp_dt);
            float* vp = VConvPool + (size_t)(conv_slot * C + c) * hist;
            float v_out;
            if (v_is_dyn != 0u) {
                float w0 = load_elem(VStaticW, c, vsw_dt) + load_elem(VDynW, dw_base, vdw_dt);
                float conv = vx * w0;
                for (uint32_t lag = 1u; lag < kernel_size; lag++) {
                    float wl = load_elem(VStaticW, lag * C + c, vsw_dt) + load_elem(VDynW, dw_base + lag, vdw_dt);
                    conv += vp[hist - lag] * wl;
                }
                if (hist > 0u) {
                    for (uint32_t k = 0u; k + 1u < hist; k++) vp[k] = vp[k + 1u];
                    vp[hist - 1u] = vx;
                }
                v_out = (conv + vx) * res_dyn;
            } else {
                uint32_t w_base = c * kernel_size;
                float conv = 0.0f;
                for (uint32_t k = 0u; k < hist; k++) {
                    conv += vp[k] * load_elem(VStaticW, w_base + k, vsw_dt);
                }
                conv += vx * load_elem(VStaticW, w_base + hist, vsw_dt);
                if (hist > 0u) {
                    for (uint32_t k = 0u; k + 1u < hist; k++) vp[k] = vp[k + 1u];
                    vp[hist - 1u] = vx;
                }
                v_out = (conv + vx) * res_static;
            }

            kv[i] = k_out;
            vv[i] = v_out;
            k_sq += k_out * k_out;
            v_sq += v_out * v_out;
        }
    }

    int slot_kv = SlotMapping[s];
    if (slot_kv < 0) return;

    float k_clip = fminf(1.0f, qk_thresh / (sqrtf(warp_allreduce_sum(k_sq)) + 1e-6f)) * k_inv_scale;
    float v_inv = rsqrtf(warp_allreduce_sum(v_sq) / (float)D + eps) * v_inv_scale;

    uint32_t blk = (uint32_t)slot_kv / block_size;
    uint32_t off = (uint32_t)slot_kv % block_size;
    size_t dst_base = (((size_t)blk * H_kv + hi) * block_size + off) * D;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        if (d < D) {
            store_elem(KCache, dst_base + d, cache_dt, kv[i] * k_clip);
            store_elem(VCache, dst_base + d, cache_dt, vv[i] * v_inv);
        }
    }
}
