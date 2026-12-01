#include "common.cuh"

__device__ __forceinline__ int read_pos(const uint8_t* p, uint32_t idx, int dt) {
    if (dt == DTYPE_I32 || dt == DTYPE_U32) return ((const int*)p)[idx];
    return (int)((const int64_t*)p)[idx];
}

extern "C" __global__ void embedding_gather_kernel(
    const uint8_t* Table,
    const uint8_t* Ids,
    uint8_t* Out,
    uint32_t num_tokens,
    uint32_t hidden,
    int tbl_dtype,
    int ids_dtype,
    int out_dtype
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t t = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= hidden || t >= num_tokens) return;
    uint32_t tid = (uint32_t)read_pos(Ids, t, ids_dtype);
    store_elem(Out, t * hidden + d, out_dtype, load_elem(Table, tid * hidden + d, tbl_dtype));
}

__device__ __forceinline__ void load_vec8_norm(const uint8_t* ptr, int dt, float* out) {
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    if (dt == DTYPE_BF16) {
        out[0] = __uint_as_float(raw.x << 16);
        out[1] = __uint_as_float(raw.x & 0xFFFF0000u);
        out[2] = __uint_as_float(raw.y << 16);
        out[3] = __uint_as_float(raw.y & 0xFFFF0000u);
        out[4] = __uint_as_float(raw.z << 16);
        out[5] = __uint_as_float(raw.z & 0xFFFF0000u);
        out[6] = __uint_as_float(raw.w << 16);
        out[7] = __uint_as_float(raw.w & 0xFFFF0000u);
    } else {
        out[0] = f16_bits_to_f32((uint16_t)(raw.x & 0xFFFFu));
        out[1] = f16_bits_to_f32((uint16_t)(raw.x >> 16));
        out[2] = f16_bits_to_f32((uint16_t)(raw.y & 0xFFFFu));
        out[3] = f16_bits_to_f32((uint16_t)(raw.y >> 16));
        out[4] = f16_bits_to_f32((uint16_t)(raw.z & 0xFFFFu));
        out[5] = f16_bits_to_f32((uint16_t)(raw.z >> 16));
        out[6] = f16_bits_to_f32((uint16_t)(raw.w & 0xFFFFu));
        out[7] = f16_bits_to_f32((uint16_t)(raw.w >> 16));
    }
}

__device__ __forceinline__ void store_vec8_norm(uint8_t* ptr, int dt, const float* v) {
    uint4 raw;
    if (dt == DTYPE_BF16) {
        raw.x = (uint32_t)f32_to_bf16_bits(v[0]) | ((uint32_t)f32_to_bf16_bits(v[1]) << 16);
        raw.y = (uint32_t)f32_to_bf16_bits(v[2]) | ((uint32_t)f32_to_bf16_bits(v[3]) << 16);
        raw.z = (uint32_t)f32_to_bf16_bits(v[4]) | ((uint32_t)f32_to_bf16_bits(v[5]) << 16);
        raw.w = (uint32_t)f32_to_bf16_bits(v[6]) | ((uint32_t)f32_to_bf16_bits(v[7]) << 16);
    } else {
        raw.x = (uint32_t)f32_to_f16_bits(v[0]) | ((uint32_t)f32_to_f16_bits(v[1]) << 16);
        raw.y = (uint32_t)f32_to_f16_bits(v[2]) | ((uint32_t)f32_to_f16_bits(v[3]) << 16);
        raw.z = (uint32_t)f32_to_f16_bits(v[4]) | ((uint32_t)f32_to_f16_bits(v[5]) << 16);
        raw.w = (uint32_t)f32_to_f16_bits(v[6]) | ((uint32_t)f32_to_f16_bits(v[7]) << 16);
    }
    *reinterpret_cast<uint4*>(ptr) = raw;
}

extern "C" __global__ void rmsnorm_kernel(
    const uint8_t* X,
    const uint8_t* W,
    uint8_t* Out,
    uint32_t rows,
    uint32_t hidden,
    float eps,
    float offset,
    int x_dtype,
    int w_dtype,
    int out_dtype
) {
    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (r >= rows) return;
    __shared__ float shared[32];
    size_t base = (size_t)r * hidden;

    bool vec_ok = (x_dtype == out_dtype) && (w_dtype == x_dtype)
        && (x_dtype == DTYPE_F16 || x_dtype == DTYPE_BF16)
        && ((hidden & 7u) == 0u)
        && ((((size_t)X | (size_t)W | (size_t)Out) & 15u) == 0u);

    if (vec_ok) {
        uint32_t h8 = hidden >> 3;
        const uint8_t* x_row = X + base * 2u;
        uint8_t* o_row = Out + base * 2u;
        float ss = 0.0f;
        for (uint32_t i8 = tid; i8 < h8; i8 += blockDim.x) {
            float xv[8];
            load_vec8_norm(x_row + (size_t)i8 * 16u, x_dtype, xv);
            for (uint32_t j = 0u; j < 8u; j++) ss += xv[j] * xv[j];
        }
        ss = warp_reduce_sum(ss);
        if ((tid & 31u) == 0u) shared[tid >> 5] = ss;
        __syncthreads();
        if (tid < 32u) {
            float v = (tid < (blockDim.x >> 5)) ? shared[tid] : 0.0f;
            v = warp_reduce_sum(v);
            if (tid == 0u) shared[0] = rsqrtf(v / (float)hidden + eps);
        }
        __syncthreads();
        float inv_rms = shared[0];
        for (uint32_t i8 = tid; i8 < h8; i8 += blockDim.x) {
            float xv[8];
            float wv[8];
            load_vec8_norm(x_row + (size_t)i8 * 16u, x_dtype, xv);
            load_vec8_norm(W + (size_t)i8 * 16u, w_dtype, wv);
            for (uint32_t j = 0u; j < 8u; j++) xv[j] = xv[j] * inv_rms * (wv[j] + offset);
            store_vec8_norm(o_row + (size_t)i8 * 16u, out_dtype, xv);
        }
        return;
    }

    float ss = 0.0f;
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        float v = load_elem(X, base + i, x_dtype);
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31u) == 0u) shared[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32u) {
        float v = (tid < (blockDim.x >> 5)) ? shared[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0u) shared[0] = rsqrtf(v / (float)hidden + eps);
    }
    __syncthreads();
    float inv_rms = shared[0];

    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        float x = load_elem(X, base + i, x_dtype);
        float w = load_elem(W, i, w_dtype) + offset;
        store_elem(Out, base + i, out_dtype, x * inv_rms * w);
    }
}

extern "C" __global__ void add_rmsnorm_kernel(
    uint8_t* X,
    const uint8_t* R,
    const uint8_t* W,
    uint8_t* NormOut,
    uint32_t rows,
    uint32_t hidden,
    float eps,
    float offset,
    int x_dtype,
    int r_dtype,
    int w_dtype,
    int out_dtype
) {
    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (r >= rows) return;
    __shared__ float shared[32];
    size_t base = (size_t)r * hidden;

    bool vec_ok = (x_dtype == r_dtype) && (x_dtype == w_dtype) && (x_dtype == out_dtype)
        && (x_dtype == DTYPE_F16 || x_dtype == DTYPE_BF16)
        && ((hidden & 7u) == 0u)
        && ((((size_t)X | (size_t)R | (size_t)W | (size_t)NormOut) & 15u) == 0u);

    if (vec_ok) {
        uint32_t h8 = hidden >> 3;
        uint8_t* x_row = X + base * 2u;
        const uint8_t* r_row = R + base * 2u;
        uint8_t* o_row = NormOut + base * 2u;
        float ss = 0.0f;
        if (h8 <= blockDim.x * 4u) {
            float reg[4][8];
            uint32_t c = 0u;
            for (uint32_t i8 = tid; i8 < h8; i8 += blockDim.x, c++) {
                float xv[8], rv[8];
                load_vec8_norm(x_row + (size_t)i8 * 16u, x_dtype, xv);
                load_vec8_norm(r_row + (size_t)i8 * 16u, r_dtype, rv);
                for (uint32_t j = 0u; j < 8u; j++) {
                    float s = xv[j] + rv[j];
                    reg[c][j] = s;
                    ss += s * s;
                }
                store_vec8_norm(x_row + (size_t)i8 * 16u, x_dtype, reg[c]);
            }
            ss = warp_reduce_sum(ss);
            if ((tid & 31u) == 0u) shared[tid >> 5] = ss;
            __syncthreads();
            if (tid < 32u) {
                float v = (tid < (blockDim.x >> 5)) ? shared[tid] : 0.0f;
                v = warp_reduce_sum(v);
                if (tid == 0u) shared[0] = rsqrtf(v / (float)hidden + eps);
            }
            __syncthreads();
            float inv_rms = shared[0];
            c = 0u;
            for (uint32_t i8 = tid; i8 < h8; i8 += blockDim.x, c++) {
                float wv[8], ov[8];
                load_vec8_norm(W + (size_t)i8 * 16u, w_dtype, wv);
                for (uint32_t j = 0u; j < 8u; j++) ov[j] = reg[c][j] * inv_rms * (wv[j] + offset);
                store_vec8_norm(o_row + (size_t)i8 * 16u, out_dtype, ov);
            }
        } else {
            for (uint32_t i8 = tid; i8 < h8; i8 += blockDim.x) {
                float xv[8], rv[8];
                load_vec8_norm(x_row + (size_t)i8 * 16u, x_dtype, xv);
                load_vec8_norm(r_row + (size_t)i8 * 16u, r_dtype, rv);
                for (uint32_t j = 0u; j < 8u; j++) {
                    xv[j] += rv[j];
                    ss += xv[j] * xv[j];
                }
                store_vec8_norm(x_row + (size_t)i8 * 16u, x_dtype, xv);
            }
            ss = warp_reduce_sum(ss);
            if ((tid & 31u) == 0u) shared[tid >> 5] = ss;
            __syncthreads();
            if (tid < 32u) {
                float v = (tid < (blockDim.x >> 5)) ? shared[tid] : 0.0f;
                v = warp_reduce_sum(v);
                if (tid == 0u) shared[0] = rsqrtf(v / (float)hidden + eps);
            }
            __syncthreads();
            float inv_rms = shared[0];
            for (uint32_t i8 = tid; i8 < h8; i8 += blockDim.x) {
                float xv[8], wv[8];
                load_vec8_norm(x_row + (size_t)i8 * 16u, x_dtype, xv);
                load_vec8_norm(W + (size_t)i8 * 16u, w_dtype, wv);
                for (uint32_t j = 0u; j < 8u; j++) xv[j] = xv[j] * inv_rms * (wv[j] + offset);
                store_vec8_norm(o_row + (size_t)i8 * 16u, out_dtype, xv);
            }
        }
        return;
    }

    float ss = 0.0f;
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        float v = load_elem(X, base + i, x_dtype) + load_elem(R, base + i, r_dtype);
        store_elem(X, base + i, x_dtype, v);
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31u) == 0u) shared[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32u) {
        float v = (tid < (blockDim.x >> 5)) ? shared[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0u) shared[0] = rsqrtf(v / (float)hidden + eps);
    }
    __syncthreads();
    float inv_rms = shared[0];

    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        float x = load_elem(X, base + i, x_dtype);
        float w = load_elem(W, i, w_dtype) + offset;
        store_elem(NormOut, base + i, out_dtype, x * inv_rms * w);
    }
}

__device__ __forceinline__ void compute_inv_freq(
    uint32_t p_idx,
    uint32_t rotary_dim,
    float theta,
    uint32_t scaling_kind,
    float factor,
    float low_freq_factor,
    float high_freq_factor,
    float orig_max_pos,
    float beta_fast,
    float beta_slow,
    float attn_factor,
    float& inv_freq,
    float& mscale
) {
    float base_f = 1.0f / powf(theta, (float)(2u * p_idx) / (float)rotary_dim);
    mscale = 1.0f;
    if (scaling_kind == 1u) {
        inv_freq = base_f / factor;
    } else if (scaling_kind == 2u) {
        float wavelen = 6.28318530718f / base_f;
        float high_w = orig_max_pos / high_freq_factor;
        float low_w = orig_max_pos / low_freq_factor;
        if (wavelen < high_w) {
            inv_freq = base_f;
        } else if (wavelen > low_w) {
            inv_freq = base_f / factor;
        } else {
            float sm = (orig_max_pos / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
            inv_freq = (1.0f - sm) * base_f / factor + sm * base_f;
        }
    } else if (scaling_kind == 3u) {
        float low = floorf(fmaxf(0.0f, (float)rotary_dim * logf(orig_max_pos / (beta_fast * 6.28318530718f)) / (2.0f * logf(theta))));
        float high = ceilf(fminf((float)(rotary_dim - 1u), (float)rotary_dim * logf(orig_max_pos / (beta_slow * 6.28318530718f)) / (2.0f * logf(theta))));
        float ramp = (fabsf(high - low) < 1e-6f) ? 0.0f : fminf(fmaxf(((float)p_idx - low) / (high - low), 0.0f), 1.0f);
        inv_freq = base_f * ((1.0f - ramp) / factor + ramp);
        mscale = attn_factor;
    } else {
        inv_freq = base_f;
    }
}

extern "C" __global__ void qk_norm_rope_kernel(
    uint8_t* X,
    const uint8_t* norm_w,
    const uint8_t* positions,
    uint32_t num_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t rotary_dim,
    float theta,
    float eps,
    uint32_t style,
    uint32_t has_norm,
    int x_dtype,
    int norm_dtype,
    int pos_dtype,
    uint32_t scaling_kind,
    float factor,
    float low_freq_factor,
    float high_freq_factor,
    float orig_max_pos,
    float beta_fast,
    float beta_slow,
    float attn_factor
) {
    uint32_t h = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (h >= num_heads || tok >= num_tokens) return;

    __shared__ float vals[512];
    uint32_t base = (tok * num_heads + h) * head_dim;
    float pos = (float)read_pos(positions, tok, pos_dtype);

    float ss = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        float v = load_elem(X, base + d, x_dtype);
        vals[d] = v;
        ss += v * v;
    }
    if (has_norm) {
        ss = warp_broadcast(warp_reduce_sum(ss), 0);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            vals[d] = vals[d] * inv * load_elem(norm_w, d, norm_dtype);
        }
    }
    __syncwarp();

    uint32_t half_rot = rotary_dim >> 1;
    for (uint32_t pr = lane; pr < half_rot; pr += 32u) {
        float inv_f = 1.0f;
        float mscale = 1.0f;
        compute_inv_freq(
            pr, rotary_dim, theta, scaling_kind, factor, low_freq_factor,
            high_freq_factor, orig_max_pos, beta_fast, beta_slow, attn_factor,
            inv_f, mscale
        );
        float angle = pos * inv_f;
        float s = sinf(angle);
        float c = cosf(angle);
        uint32_t i0 = (style == 0u) ? pr : (2u * pr);
        uint32_t i1 = (style == 0u) ? (pr + half_rot) : (2u * pr + 1u);
        float x0 = vals[i0];
        float x1 = vals[i1];
        vals[i0] = (x0 * c - x1 * s) * mscale;
        vals[i1] = (x0 * s + x1 * c) * mscale;
    }
    __syncwarp();

    for (uint32_t d = lane; d < head_dim; d += 32u) {
        store_elem(X, base + d, x_dtype, vals[d]);
    }
}

extern "C" __global__ void fused_qkv_norm_rope_cache_kernel(
    const uint8_t* Qkv,
    const uint8_t* q_norm_w,
    const uint8_t* k_norm_w,
    const uint8_t* positions,
    const int* slot_mapping,
    uint8_t* Q_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    uint32_t num_tokens,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t block_size,
    float theta,
    float eps,
    uint32_t style,
    uint32_t has_q_norm,
    uint32_t has_k_norm,
    float temp_scale,
    float floor_scale,
    float k_inv_scale,
    float v_inv_scale,
    int qkv_dtype,
    int q_out_dtype,
    int cache_dtype,
    int q_norm_dtype,
    int k_norm_dtype,
    int pos_dtype,
    uint32_t scaling_kind,
    float factor,
    float low_freq_factor,
    float high_freq_factor,
    float orig_max_pos,
    float beta_fast,
    float beta_slow,
    float attn_factor
) {
    uint32_t h = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t total_heads = num_q_heads + 2u * num_kv_heads;
    if (h >= total_heads || tok >= num_tokens) return;

    uint32_t qkv_stride = total_heads * head_dim;
    uint32_t src_base = tok * qkv_stride + h * head_dim;

    if (h >= num_q_heads + num_kv_heads) {
        int slot = slot_mapping[tok];
        if (slot < 0) return;
        uint32_t kvh = h - num_q_heads - num_kv_heads;
        uint32_t blk = (uint32_t)slot / block_size;
        uint32_t off = (uint32_t)slot % block_size;
        uint32_t dst_base = ((blk * num_kv_heads + kvh) * block_size + off) * head_dim;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float vv = load_elem(Qkv, src_base + d, qkv_dtype) * v_inv_scale;
            store_elem(v_cache, dst_base + d, cache_dtype, vv);
        }
        return;
    }

    bool is_q = (h < num_q_heads);
    int slot = is_q ? 0 : slot_mapping[tok];
    if (!is_q && slot < 0) return;

    float pos = (float)read_pos(positions, tok, pos_dtype);
    __shared__ float vals[512];
    float ss = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        float v = load_elem(Qkv, src_base + d, qkv_dtype);
        vals[d] = v;
        ss += v * v;
    }
    uint32_t has_norm = is_q ? has_q_norm : has_k_norm;
    if (has_norm != 0u) {
        const uint8_t* nw = is_q ? q_norm_w : k_norm_w;
        int ndt = is_q ? q_norm_dtype : k_norm_dtype;
        ss = warp_broadcast(warp_reduce_sum(ss), 0);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            vals[d] = vals[d] * inv * load_elem(nw, d, ndt);
        }
    }
    __syncwarp();

    uint32_t half_rot = rotary_dim >> 1;
    for (uint32_t pr = lane; pr < half_rot; pr += 32u) {
        float inv_f = 1.0f;
        float mscale = 1.0f;
        compute_inv_freq(
            pr, rotary_dim, theta, scaling_kind, factor, low_freq_factor,
            high_freq_factor, orig_max_pos, beta_fast, beta_slow, attn_factor,
            inv_f, mscale
        );
        float angle = pos * inv_f;
        float s = sinf(angle);
        float c = cosf(angle);
        uint32_t i0 = (style == 0u) ? pr : (2u * pr);
        uint32_t i1 = (style == 0u) ? (pr + half_rot) : (2u * pr + 1u);
        float x0 = vals[i0];
        float x1 = vals[i1];
        vals[i0] = (x0 * c - x1 * s) * mscale;
        vals[i1] = (x0 * s + x1 * c) * mscale;
    }
    __syncwarp();

    if (is_q) {
        float mult = 1.0f;
        if (temp_scale > 0.0f) {
            float inner = fmaxf(1.0f, floorf((pos + 1.0f) / floor_scale));
            mult = 1.0f + temp_scale * fmaxf(0.0f, logf(inner));
        }
        uint32_t dst_base = (tok * num_q_heads + h) * head_dim;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            store_elem(Q_out, dst_base + d, q_out_dtype, vals[d] * mult);
        }
    } else {
        uint32_t kvh = h - num_q_heads;
        uint32_t blk = (uint32_t)slot / block_size;
        uint32_t off = (uint32_t)slot % block_size;
        uint32_t dst_base = ((blk * num_kv_heads + kvh) * block_size + off) * head_dim;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            store_elem(k_cache, dst_base + d, cache_dtype, vals[d] * k_inv_scale);
        }
    }
}

extern "C" __global__ void mrope_kernel(
    uint8_t* X,
    const uint8_t* norm_w,
    const uint8_t* positions_3d,
    uint32_t num_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t rotary_dim,
    float theta,
    float eps,
    uint32_t sec0,
    uint32_t sec1,
    uint32_t interleaved,
    uint32_t has_norm,
    int x_dtype,
    int norm_dtype,
    int pos_dtype
) {
    uint32_t h = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (h >= num_heads || tok >= num_tokens) return;

    __shared__ float vals[512];
    uint32_t base = (tok * num_heads + h) * head_dim;
    float pt = (float)read_pos(positions_3d, tok, pos_dtype);
    float ph = (float)read_pos(positions_3d, num_tokens + tok, pos_dtype);
    float pw = (float)read_pos(positions_3d, 2u * num_tokens + tok, pos_dtype);

    float ss = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        float v = load_elem(X, base + d, x_dtype);
        vals[d] = v;
        ss += v * v;
    }
    if (has_norm) {
        ss = warp_broadcast(warp_reduce_sum(ss), 0);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            vals[d] = vals[d] * inv * load_elem(norm_w, d, norm_dtype);
        }
    }
    __syncwarp();

    uint32_t half_rot = rotary_dim >> 1;
    for (uint32_t pr = lane; pr < half_rot; pr += 32u) {
        uint32_t axis = interleaved ? (pr % 3u) : ((pr < sec0) ? 0u : ((pr < sec0 + sec1) ? 1u : 2u));
        float pos = (axis == 0u) ? pt : ((axis == 1u) ? ph : pw);
        float inv_f = 1.0f / powf(theta, (float)(2u * pr) / (float)rotary_dim);
        float angle = pos * inv_f;
        float s = sinf(angle);
        float c = cosf(angle);
        float x0 = vals[pr];
        float x1 = vals[pr + half_rot];
        vals[pr] = x0 * c - x1 * s;
        vals[pr + half_rot] = x0 * s + x1 * c;
    }
    __syncwarp();

    for (uint32_t d = lane; d < head_dim; d += 32u) {
        store_elem(X, base + d, x_dtype, vals[d]);
    }
}

extern "C" __global__ void silu_mul_kernel(
    const uint8_t* In,
    uint8_t* Out,
    uint32_t rows,
    uint32_t inter,
    int in_dtype,
    int out_dtype
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= inter || r >= rows) return;
    uint32_t base = r * (inter * 2u);
    float g = load_elem(In, base + i, in_dtype);
    float u = load_elem(In, base + inter + i, in_dtype);
    store_elem(Out, r * inter + i, out_dtype, (g / (1.0f + expf(-g))) * u);
}

extern "C" __global__ void silu_mul_vec8_kernel(
    const uint8_t* In,
    uint8_t* Out,
    uint32_t rows,
    uint32_t inter,
    int dt
) {
    uint32_t i8 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t inter8 = inter >> 3;
    if (r >= rows || i8 >= inter8) return;
    size_t in_g_off = ((size_t)r * (inter * 2u) + (size_t)i8 * 8u) * 2u;
    size_t in_u_off = in_g_off + (size_t)inter * 2u;
    size_t out_off = ((size_t)r * inter + (size_t)i8 * 8u) * 2u;
    float gv[8], uv[8];
    load_vec8_norm(In + in_g_off, dt, gv);
    load_vec8_norm(In + in_u_off, dt, uv);
    for (uint32_t j = 0u; j < 8u; j++) {
        float g = gv[j];
        gv[j] = (g / (1.0f + expf(-g))) * uv[j];
    }
    store_vec8_norm(Out + out_off, dt, gv);
}

extern "C" __global__ void gelu_mul_kernel(
    const uint8_t* In,
    uint8_t* Out,
    uint32_t rows,
    uint32_t inter,
    int in_dtype,
    int out_dtype
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= inter || r >= rows) return;
    uint32_t base = r * (inter * 2u);
    float g = load_elem(In, base + i, in_dtype);
    float u = load_elem(In, base + inter + i, in_dtype);
    float gelu = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)));
    store_elem(Out, r * inter + i, out_dtype, gelu * u);
}

extern "C" __global__ void add_inplace_kernel(uint8_t* A, const uint8_t* B, uint32_t n, int a_dt, int b_dt) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) store_elem(A, i, a_dt, load_elem(A, i, a_dt) + load_elem(B, i, b_dt));
}

extern "C" __global__ void add_bias_inplace_kernel(uint8_t* A, const uint8_t* B, uint32_t n, uint32_t cols, int a_dt, int b_dt) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) store_elem(A, i, a_dt, load_elem(A, i, a_dt) + load_elem(B, i % cols, b_dt));
}

extern "C" __global__ void scale_inplace_kernel(uint8_t* A, uint32_t n, float scale, int a_dt) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) store_elem(A, i, a_dt, load_elem(A, i, a_dt) * scale);
}

extern "C" __global__ void cast_dtype_kernel(const uint8_t* S, uint8_t* D, uint32_t n, int s_dt, int d_dt) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) store_elem(D, i, d_dt, load_elem(S, i, s_dt));
}

extern "C" __global__ void gelu_inplace_kernel(uint8_t* X, uint32_t n, uint32_t approx_tanh, int dt) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = load_elem(X, i, dt);
    float o = approx_tanh
        ? (0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))))
        : (0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
    store_elem(X, i, dt, o);
}

extern "C" __global__ void silu_inplace_kernel(uint8_t* X, uint32_t n, int dt) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = load_elem(X, i, dt);
    store_elem(X, i, dt, v / (1.0f + expf(-v)));
}

extern "C" __global__ void layer_norm_kernel(
    const uint8_t* X, const uint8_t* W, const uint8_t* B, uint8_t* Out,
    uint32_t rows, uint32_t hidden, float eps, uint32_t has_w, uint32_t has_b,
    int x_dt, int w_dt, int b_dt, int o_dt
) {
    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (r >= rows) return;
    __shared__ float ss_arr[32];
    __shared__ float sq_arr[32];
    uint32_t base = r * hidden;
    float s = 0.0f, sq = 0.0f;
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        float v = load_elem(X, base + i, x_dt);
        s += v; sq += v * v;
    }
    s = warp_reduce_sum(s);
    sq = warp_reduce_sum(sq);
    if ((tid & 31u) == 0u) { ss_arr[tid >> 5] = s; sq_arr[tid >> 5] = sq; }
    __syncthreads();
    if (tid < 32u) {
        float ts = warp_reduce_sum((tid < (blockDim.x >> 5)) ? ss_arr[tid] : 0.0f);
        float tsq = warp_reduce_sum((tid < (blockDim.x >> 5)) ? sq_arr[tid] : 0.0f);
        if (tid == 0u) {
            float m = ts / (float)hidden;
            float var = fmaxf(tsq / (float)hidden - m * m, 0.0f);
            ss_arr[0] = m;
            sq_arr[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mean = ss_arr[0], inv = sq_arr[0];
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        float v = (load_elem(X, base + i, x_dt) - mean) * inv;
        if (has_w) v *= load_elem(W, i, w_dt);
        if (has_b) v += load_elem(B, i, b_dt);
        store_elem(Out, base + i, o_dt, v);
    }
}

extern "C" __global__ void group_norm_kernel(
    const uint8_t* X, const uint8_t* W, const uint8_t* B, uint8_t* Out,
    uint32_t batch, uint32_t channels, uint32_t num_groups, uint32_t hw,
    float eps, uint32_t has_w, uint32_t has_b,
    int x_dt, int w_dt, int b_dt, int o_dt
) {
    uint32_t bg = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t bi = bg / num_groups;
    uint32_t gi = bg % num_groups;
    if (bi >= batch) return;
    uint32_t c_per_g = channels / num_groups;
    uint32_t c_start = gi * c_per_g;
    uint32_t grp_elems = c_per_g * hw;
    uint32_t x_base = (bi * channels + c_start) * hw;

    __shared__ float ss_arr[32];
    __shared__ float sq_arr[32];
    float s = 0.0f, sq = 0.0f;
    for (uint32_t i = tid; i < grp_elems; i += blockDim.x) {
        float v = load_elem(X, x_base + i, x_dt);
        s += v; sq += v * v;
    }
    s = warp_reduce_sum(s);
    sq = warp_reduce_sum(sq);
    if ((tid & 31u) == 0u) { ss_arr[tid >> 5] = s; sq_arr[tid >> 5] = sq; }
    __syncthreads();
    if (tid < 32u) {
        float ts = warp_reduce_sum((tid < (blockDim.x >> 5)) ? ss_arr[tid] : 0.0f);
        float tsq = warp_reduce_sum((tid < (blockDim.x >> 5)) ? sq_arr[tid] : 0.0f);
        if (tid == 0u) {
            float m = ts / (float)grp_elems;
            float var = fmaxf(tsq / (float)grp_elems - m * m, 0.0f);
            ss_arr[0] = m;
            sq_arr[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mean = ss_arr[0], inv = sq_arr[0];
    for (uint32_t i = tid; i < grp_elems; i += blockDim.x) {
        uint32_t ch = c_start + (i / hw);
        float v = (load_elem(X, x_base + i, x_dt) - mean) * inv;
        if (has_w) v *= load_elem(W, ch, w_dt);
        if (has_b) v += load_elem(B, ch, b_dt);
        store_elem(Out, x_base + i, o_dt, v);
    }
}

extern "C" __global__ void ada_ln_zero_kernel(
    const uint8_t* X, const uint8_t* Shift, const uint8_t* Scale, uint8_t* Out,
    uint32_t rows, uint32_t hidden, float eps,
    int x_dt, int sh_dt, int sc_dt, int o_dt
) {
    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (r >= rows) return;
    __shared__ float ss_arr[32];
    __shared__ float sq_arr[32];
    uint32_t base = r * hidden;
    float s = 0.0f, sq = 0.0f;
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        float v = load_elem(X, base + i, x_dt);
        s += v; sq += v * v;
    }
    s = warp_reduce_sum(s);
    sq = warp_reduce_sum(sq);
    if ((tid & 31u) == 0u) { ss_arr[tid >> 5] = s; sq_arr[tid >> 5] = sq; }
    __syncthreads();
    if (tid < 32u) {
        float ts = warp_reduce_sum((tid < (blockDim.x >> 5)) ? ss_arr[tid] : 0.0f);
        float tsq = warp_reduce_sum((tid < (blockDim.x >> 5)) ? sq_arr[tid] : 0.0f);
        if (tid == 0u) {
            float m = ts / (float)hidden;
            float var = fmaxf(tsq / (float)hidden - m * m, 0.0f);
            ss_arr[0] = m;
            sq_arr[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mean = ss_arr[0], inv = sq_arr[0];
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        float n = (load_elem(X, base + i, x_dt) - mean) * inv;
        float sc = load_elem(Scale, i, sc_dt);
        float sh = load_elem(Shift, i, sh_dt);
        store_elem(Out, base + i, o_dt, n * (1.0f + sc) + sh);
    }
}

extern "C" __global__ void conv2d_kernel(
    const uint8_t* Input, const uint8_t* Weight, const uint8_t* Bias, uint8_t* Out,
    uint32_t batch, uint32_t cin, uint32_t h, uint32_t w,
    uint32_t cout, uint32_t kh, uint32_t kw, uint32_t oh, uint32_t ow,
    uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw, uint32_t dh, uint32_t dw,
    uint32_t groups, uint32_t has_bias,
    int in_dt, int w_dt, int b_dt, int o_dt
) {
    uint32_t ox = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t oy = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t bc = blockIdx.z;
    if (ox >= ow || oy >= oh || bc >= batch * cout) return;
    uint32_t bi = bc / cout;
    uint32_t co = bc % cout;
    uint32_t cout_g = cout / groups;
    uint32_t cin_g = cin / groups;
    uint32_t cin_start = (co / cout_g) * cin_g;
    float sum = has_bias ? load_elem(Bias, co, b_dt) : 0.0f;
    for (uint32_t ci = 0; ci < cin_g; ci++) {
        uint32_t ic = cin_start + ci;
        for (uint32_t ky = 0; ky < kh; ky++) {
            int iy = (int)(oy * sh + ky * dh) - (int)ph;
            if (iy < 0 || iy >= (int)h) continue;
            for (uint32_t kx = 0; kx < kw; kx++) {
                int ix = (int)(ox * sw + kx * dw) - (int)pw;
                if (ix < 0 || ix >= (int)w) continue;
                sum += load_elem(Input, ((bi * cin + ic) * h + (uint32_t)iy) * w + (uint32_t)ix, in_dt)
                     * load_elem(Weight, ((co * cin_g + ci) * kh + ky) * kw + kx, w_dt);
            }
        }
    }
    store_elem(Out, (bc * oh + oy) * ow + ox, o_dt, sum);
}

extern "C" __global__ void upsample_nearest_2x_kernel(
    const uint8_t* Input, uint8_t* Out,
    uint32_t bc_total, uint32_t h, uint32_t w, uint32_t oh, uint32_t ow,
    int in_dt, int o_dt
) {
    uint32_t ox = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t oy = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t bc = blockIdx.z;
    if (ox >= ow || oy >= oh || bc >= bc_total) return;
    store_elem(Out, (bc * oh + oy) * ow + ox, o_dt, load_elem(Input, (bc * h + (oy >> 1)) * w + (ox >> 1), in_dt));
}

extern "C" __global__ void split_qkv_kernel(
    const uint8_t* Qkv, uint8_t* Q, uint8_t* K, uint8_t* V,
    uint32_t t, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim, uint32_t elem_bytes
) {
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t row = blockIdx.y;
    uint32_t total = q_dim + k_dim + v_dim;
    if (row >= t || col >= total) return;
    uint32_t src_elem = row * total + col;
    if (elem_bytes == 2u) {
        uint16_t val = reinterpret_cast<const uint16_t*>(Qkv)[src_elem];
        if (col < q_dim) reinterpret_cast<uint16_t*>(Q)[row * q_dim + col] = val;
        else if (col < q_dim + k_dim) reinterpret_cast<uint16_t*>(K)[row * k_dim + (col - q_dim)] = val;
        else reinterpret_cast<uint16_t*>(V)[row * v_dim + (col - q_dim - k_dim)] = val;
    } else if (elem_bytes == 4u) {
        uint32_t val = reinterpret_cast<const uint32_t*>(Qkv)[src_elem];
        if (col < q_dim) reinterpret_cast<uint32_t*>(Q)[row * q_dim + col] = val;
        else if (col < q_dim + k_dim) reinterpret_cast<uint32_t*>(K)[row * k_dim + (col - q_dim)] = val;
        else reinterpret_cast<uint32_t*>(V)[row * v_dim + (col - q_dim - k_dim)] = val;
    } else {
        const uint8_t* sp = Qkv + (size_t)src_elem * elem_bytes;
        uint8_t* dp = (col < q_dim)
            ? (Q + ((size_t)row * q_dim + col) * elem_bytes)
            : (col < q_dim + k_dim)
                ? (K + ((size_t)row * k_dim + (col - q_dim)) * elem_bytes)
                : (V + ((size_t)row * v_dim + (col - q_dim - k_dim)) * elem_bytes);
        for (uint32_t b = 0; b < elem_bytes; b++) dp[b] = sp[b];
    }
}

extern "C" __global__ void concat_last_dim_kernel(
    const uint8_t* A, const uint8_t* B, uint8_t* Out,
    uint32_t t, uint32_t d0, uint32_t d1, uint32_t elem_bytes
) {
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t row = blockIdx.y;
    uint32_t total = d0 + d1;
    if (row >= t || col >= total) return;
    uint32_t dst_elem = row * total + col;
    if (elem_bytes == 2u) {
        uint16_t val = (col < d0)
            ? reinterpret_cast<const uint16_t*>(A)[row * d0 + col]
            : reinterpret_cast<const uint16_t*>(B)[row * d1 + (col - d0)];
        reinterpret_cast<uint16_t*>(Out)[dst_elem] = val;
    } else if (elem_bytes == 4u) {
        uint32_t val = (col < d0)
            ? reinterpret_cast<const uint32_t*>(A)[row * d0 + col]
            : reinterpret_cast<const uint32_t*>(B)[row * d1 + (col - d0)];
        reinterpret_cast<uint32_t*>(Out)[dst_elem] = val;
    } else {
        const uint8_t* sp = (col < d0)
            ? (A + ((size_t)row * d0 + col) * elem_bytes)
            : (B + ((size_t)row * d1 + (col - d0)) * elem_bytes);
        uint8_t* dp = Out + (size_t)dst_elem * elem_bytes;
        for (uint32_t b = 0; b < elem_bytes; b++) dp[b] = sp[b];
    }
}

extern "C" __global__ void select_rows_kernel(
    const uint8_t* Src, const uint8_t* Indices, uint8_t* Out,
    uint32_t num_out, uint32_t hidden, uint32_t elem_bytes, int idx_dt
) {
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t out_row = blockIdx.y;
    if (out_row >= num_out || col >= hidden) return;
    int src_row = (idx_dt == DTYPE_U32)
        ? (int)reinterpret_cast<const uint32_t*>(Indices)[out_row]
        : reinterpret_cast<const int*>(Indices)[out_row];
    if (src_row < 0) return;
    size_t src_elem = (size_t)src_row * hidden + col;
    size_t dst_elem = (size_t)out_row * hidden + col;
    if (elem_bytes == 2u) {
        reinterpret_cast<uint16_t*>(Out)[dst_elem] = reinterpret_cast<const uint16_t*>(Src)[src_elem];
    } else if (elem_bytes == 4u) {
        reinterpret_cast<uint32_t*>(Out)[dst_elem] = reinterpret_cast<const uint32_t*>(Src)[src_elem];
    } else {
        for (uint32_t b = 0; b < elem_bytes; b++) {
            Out[dst_elem * elem_bytes + b] = Src[src_elem * elem_bytes + b];
        }
    }
}

extern "C" __global__ void argmax_rows_kernel(
    const uint8_t* Logits, uint32_t* OutIds, uint32_t rows, uint32_t cols, int logits_dt
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float s_val[32];
    __shared__ uint32_t s_idx[32];
    uint32_t tid = threadIdx.x;
    size_t base = (size_t)r * cols;
    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;

    if ((logits_dt == DTYPE_F16 || logits_dt == DTYPE_BF16) && ((((size_t)Logits + base * 2u) & 15u) == 0u)) {
        uint32_t c8_end = cols >> 3;
        const uint8_t* row_p = Logits + base * 2u;
        for (uint32_t c8 = tid; c8 < c8_end; c8 += blockDim.x) {
            float vv[8];
            load_vec8_norm(row_p + (size_t)c8 * 16u, logits_dt, vv);
            uint32_t base_c = c8 << 3;
            for (uint32_t j = 0u; j < 8u; j++) {
                float v = vv[j];
                uint32_t ci = base_c + j;
                if (v > best_v || (v == best_v && ci < best_i)) { best_v = v; best_i = ci; }
            }
        }
        for (uint32_t c = (c8_end << 3) + tid; c < cols; c += blockDim.x) {
            float v = load_elem(Logits, base + c, logits_dt);
            if (v > best_v || (v == best_v && c < best_i)) { best_v = v; best_i = c; }
        }
    } else {
        for (uint32_t c = tid; c < cols; c += blockDim.x) {
            float v = load_elem(Logits, base + c, logits_dt);
            if (v > best_v) { best_v = v; best_i = c; }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, best_v, off);
        uint32_t oi = __shfl_xor_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if ((tid & 31u) == 0u) { s_val[tid >> 5] = best_v; s_idx[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float bv = -3.402823466e+38f;
        uint32_t bi = 0u;
        uint32_t warps = (blockDim.x + 31u) >> 5;
        for (uint32_t w = 0; w < warps; w++) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
                bv = s_val[w];
                bi = s_idx[w];
            }
        }
        OutIds[r] = bi;
    }
}

extern "C" __global__ void scatter_add_weighted_kernel(
    const uint8_t* Src,
    const uint8_t* Indices,
    const uint8_t* Weights,
    uint8_t* Dst,
    uint32_t num_rows,
    uint32_t hidden,
    uint32_t dst_rows,
    int src_dt,
    int idx_dt,
    int w_dt,
    int dst_dt
) {
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= num_rows || col >= hidden) return;
    int dst_row = (idx_dt == DTYPE_U32)
        ? (int)reinterpret_cast<const uint32_t*>(Indices)[r]
        : reinterpret_cast<const int*>(Indices)[r];
    if (dst_row < 0 || (uint32_t)dst_row >= dst_rows) return;
    float w = load_elem(Weights, r, w_dt);
    float s = load_elem(Src, (size_t)r * hidden + col, src_dt);
    size_t d_idx = (size_t)dst_row * hidden + col;
    float cur = load_elem(Dst, d_idx, dst_dt);
    store_elem(Dst, d_idx, dst_dt, cur + w * s);
}

extern "C" __global__ void batched_head_matmul_kernel(
    const uint8_t* A,
    const uint8_t* W,
    uint8_t* Out,
    uint32_t t,
    uint32_t h,
    uint32_t d_in,
    uint32_t d_out,
    int a_dt,
    int w_dt,
    int out_dt
) {
    uint32_t o = blockIdx.x * blockDim.y + threadIdx.y;
    uint32_t th = blockIdx.y;
    if (o >= d_out || th >= t * h) return;
    uint32_t hi = th % h;
    uint32_t a_base = th * d_in;
    uint32_t w_base = (hi * d_out + o) * d_in;
    float acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < d_in; i += 32u) {
        acc += load_elem(A, a_base + i, a_dt) * load_elem(W, w_base + i, w_dt);
    }
    float tot = warp_reduce_sum(acc);
    if (threadIdx.x == 0u) {
        store_elem(Out, th * d_out + o, out_dt, tot);
    }
}

extern "C" __global__ void moe_topk_route_kernel(
    const uint8_t* Logits,
    const uint8_t* Bias,
    uint32_t* OutIds,
    float* OutWeights,
    uint32_t t,
    uint32_t ne,
    uint32_t top_k,
    uint32_t is_sigmoid,
    uint32_t norm_topk_prob,
    uint32_t has_bias,
    float scaling_factor,
    int logits_dt,
    int bias_dt
) {
    uint32_t ti = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (ti >= t || ne == 0u) return;

    __shared__ float scores[512];
    __shared__ float sel_scores[512];
    __shared__ float s_reduce[2];
    uint32_t n = (ne < 512u) ? ne : 512u;
    uint32_t base = ti * ne;

    float local_max = -1e38f;
    for (uint32_t e = tid; e < n; e += 64u) {
        float v = load_elem(Logits, base + e, logits_dt);
        scores[e] = v;
        if (v > local_max) local_max = v;
    }
    float mv = warp_allreduce_max(local_max);
    if ((tid & 31u) == 0u) s_reduce[tid >> 5] = mv;
    __syncthreads();
    float row_max = fmaxf(s_reduce[0], s_reduce[1]);

    float local_sum = 0.0f;
    if (is_sigmoid != 0u) {
        for (uint32_t e = tid; e < n; e += 64u) {
            scores[e] = 1.0f / (1.0f + expf(-scores[e]));
        }
    } else {
        for (uint32_t e = tid; e < n; e += 64u) {
            float ev = expf(scores[e] - row_max);
            scores[e] = ev;
            local_sum += ev;
        }
    }
    float sm = warp_allreduce_sum(local_sum);
    if ((tid & 31u) == 0u) s_reduce[tid >> 5] = sm;
    __syncthreads();
    float inv_sum = 1.0f / fmaxf(s_reduce[0] + s_reduce[1], 1e-12f);

    for (uint32_t e = tid; e < n; e += 64u) {
        float prob = (is_sigmoid != 0u) ? scores[e] : (scores[e] * inv_sum);
        scores[e] = prob;
        float corr = (has_bias != 0u) ? load_elem(Bias, e, bias_dt) : 0.0f;
        sel_scores[e] = prob + corr;
    }
    __syncthreads();

    if (tid == 0u) {
        float w_sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; k++) {
            float best_sel = -1e38f;
            uint32_t best_e = 0u;
            for (uint32_t e = 0u; e < n; e++) {
                float sv = sel_scores[e];
                if (sv > best_sel) {
                    best_sel = sv;
                    best_e = e;
                }
            }
            float rw = scores[best_e];
            OutIds[ti * top_k + k] = best_e;
            OutWeights[ti * top_k + k] = rw;
            w_sum += rw;
            sel_scores[best_e] = -1e38f;
        }
        float norm_inv = (norm_topk_prob != 0u) ? (1.0f / fmaxf(w_sum, 1e-12f)) : 1.0f;
        for (uint32_t k = 0u; k < top_k; k++) {
            OutWeights[ti * top_k + k] *= norm_inv * scaling_factor;
        }
    }
}

extern "C" __global__ void moe_grouped_gemm_kernel(
    const uint8_t* X,
    const uint8_t* W,
    const uint32_t* ExpertIds,
    uint8_t* Out,
    uint32_t t,
    uint32_t top_k,
    uint32_t e_local,
    uint32_t ep_start,
    uint32_t n,
    uint32_t k,
    uint32_t is_first_stage,
    int x_dt,
    int w_dt,
    int out_dt
) {
    uint32_t col = blockIdx.x * blockDim.y + threadIdx.y;
    uint32_t slot = blockIdx.y;
    if (col >= n || slot >= t * top_k) return;

    uint32_t eid = ExpertIds[slot];
    if (eid < ep_start || eid >= ep_start + e_local) {
        if (threadIdx.x == 0u) {
            store_elem(Out, slot * n + col, out_dt, 0.0f);
        }
        return;
    }
    uint32_t local_e = eid - ep_start;
    uint32_t x_row = (is_first_stage != 0u) ? (slot / top_k) : slot;
    uint32_t x_base = x_row * k;
    uint32_t w_base = (local_e * n + col) * k;

    float acc = 0.0f;
    for (uint32_t ki = threadIdx.x; ki < k; ki += 32u) {
        acc += load_elem(X, x_base + ki, x_dt) * load_elem(W, w_base + ki, w_dt);
    }
    float tot = warp_reduce_sum(acc);
    if (threadIdx.x == 0u) {
        store_elem(Out, slot * n + col, out_dt, tot);
    }
}

extern "C" __global__ void silu_mul_clamped_kernel(
    const uint8_t* GateUp,
    uint8_t* Out,
    uint32_t rows,
    uint32_t inter,
    float limit,
    int in_dt,
    int out_dt
) {
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows || col >= inter) return;
    uint32_t base = row * 2u * inter;
    float gv = fminf(load_elem(GateUp, base + col, in_dt), limit);
    float uv = fminf(fmaxf(load_elem(GateUp, base + inter + col, in_dt), -limit), limit);
    float sg = gv / (1.0f + expf(-gv));
    store_elem(Out, row * inter + col, out_dt, sg * (uv + 1.0f));
}

extern "C" __global__ void moe_weighted_reduce_kernel(
    const uint8_t* Src,
    const float* Weights,
    const uint32_t* ExpertIds,
    uint8_t* Out,
    uint32_t t,
    uint32_t top_k,
    uint32_t hidden,
    uint32_t ep_start,
    uint32_t ep_end,
    int src_dt,
    int out_dt
) {
    uint32_t hi = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ti = blockIdx.y * blockDim.y + threadIdx.y;
    if (ti >= t || hi >= hidden) return;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < top_k; k++) {
        uint32_t slot = ti * top_k + k;
        uint32_t eid = ExpertIds[slot];
        if (eid >= ep_start && eid < ep_end) {
            acc += Weights[slot] * load_elem(Src, slot * hidden + hi, src_dt);
        }
    }
    store_elem(Out, ti * hidden + hi, out_dt, acc);
}

extern "C" __global__ void sigmoid_gate_add_kernel(
    const uint8_t* Src,
    const uint8_t* Gate,
    uint8_t* Dst,
    uint32_t t,
    uint32_t hidden,
    int src_dt,
    int gate_dt,
    int dst_dt
) {
    uint32_t hi = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ti = blockIdx.y * blockDim.y + threadIdx.y;
    if (ti >= t || hi >= hidden) return;
    float gv = load_elem(Gate, ti, gate_dt);
    float gw = 1.0f / (1.0f + expf(-gv));
    uint32_t idx = ti * hidden + hi;
    float cur = load_elem(Dst, idx, dst_dt);
    float sv = load_elem(Src, idx, src_dt);
    store_elem(Dst, idx, dst_dt, cur + gw * sv);
}

extern "C" __global__ void conv1d_silu_step_kernel(
    const uint8_t* In,
    const uint8_t* ConvW,
    float* ConvState,
    float* ConvOut,
    uint32_t s,
    uint32_t in_stride,
    uint32_t in_col_offset,
    uint32_t conv_dim,
    uint32_t d_conv,
    int in_dt,
    int cw_dt
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    uint32_t hist = (d_conv > 0u) ? (d_conv - 1u) : 0u;
    float state_local[8];
    uint32_t state_base = c * ((hist > 0u) ? hist : 1u);
    for (uint32_t k = 0u; k < hist && k < 8u; k++) {
        state_local[k] = ConvState[state_base + k];
    }
    uint32_t w_base = c * d_conv;
    float w_local[9];
    for (uint32_t k = 0u; k < d_conv && k < 9u; k++) {
        w_local[k] = load_elem(ConvW, w_base + k, cw_dt);
    }

    for (uint32_t ti = 0u; ti < s; ti++) {
        float xc = load_elem(In, ti * in_stride + in_col_offset + c, in_dt);
        float acc = 0.0f;
        for (uint32_t k = 0u; k < hist && k < 8u; k++) {
            acc += state_local[k] * w_local[k];
        }
        acc += xc * w_local[hist];
        ConvOut[ti * conv_dim + c] = acc / (1.0f + expf(-acc));
        if (hist > 0u) {
            for (uint32_t k = 0u; k + 1u < hist && k < 7u; k++) {
                state_local[k] = state_local[k + 1u];
            }
            state_local[hist - 1u] = xc;
        }
    }
    for (uint32_t k = 0u; k < hist && k < 8u; k++) {
        ConvState[state_base + k] = state_local[k];
    }
}

extern "C" __global__ void mamba2_ssm_heads_kernel(
    const uint8_t* Proj,
    const float* ConvOut,
    const float* ALog,
    const float* DSkip,
    const float* DtBias,
    float* SsmState,
    uint8_t* Out,
    uint32_t s,
    uint32_t in_dim,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t d_state,
    uint32_t n_groups,
    uint32_t conv_dim,
    int proj_dt,
    int out_dt
) {
    uint32_t h = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (h >= num_heads) return;
    uint32_t d_inner = num_heads * head_dim;
    uint32_t d_bc = n_groups * d_state;
    uint32_t grp = h * n_groups / ((num_heads > 0u) ? num_heads : 1u);
    float neg_exp_a = -expf(ALog[h]);
    float d_val = DSkip[h];
    float dt_b = DtBias[h];
    uint32_t st_head_base = h * head_dim * d_state;

    for (uint32_t ti = 0u; ti < s; ti++) {
        uint32_t base = ti * in_dim;
        uint32_t co_base = ti * conv_dim;
        float dt_raw = load_elem(Proj, base + d_inner + conv_dim + h, proj_dt);
        float dt_x = dt_raw + dt_b;
        float dt_val = (dt_x > 20.0f) ? dt_x : logf(1.0f + expf(dt_x));
        float da = expf(neg_exp_a * dt_val);

        for (uint32_t pv = lane; pv < head_dim; pv += 32u) {
            float xp = ConvOut[co_base + h * head_dim + pv];
            float y_acc = d_val * xp;
            uint32_t row_base = st_head_base + pv * d_state;
            for (uint32_t si = 0u; si < d_state; si++) {
                float b_s = ConvOut[co_base + d_inner + grp * d_state + si];
                float c_s = ConvOut[co_base + d_inner + d_bc + grp * d_state + si];
                float ns = da * SsmState[row_base + si] + dt_val * b_s * xp;
                SsmState[row_base + si] = ns;
                y_acc += ns * c_s;
            }
            float zv = load_elem(Proj, base + h * head_dim + pv, proj_dt);
            float z_silu = zv / (1.0f + expf(-zv));
            store_elem(Out, ti * d_inner + h * head_dim + pv, out_dt, y_acc * z_silu);
        }
    }
}

extern "C" __global__ void gdn_recurrent_kernel(
    const float* ConvOut,
    const uint8_t* Z,
    const uint8_t* A,
    const uint8_t* B,
    const float* ALog,
    const float* DtBias,
    const float* NormW,
    float* SState,
    uint8_t* Out,
    uint32_t s,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t k_head_dim,
    uint32_t v_head_dim,
    uint32_t conv_dim,
    int z_dt,
    int a_dt,
    int b_dt,
    int out_dt
) {
    uint32_t vh = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (vh >= num_v_heads) return;
    uint32_t key_dim = num_k_heads * k_head_dim;
    uint32_t val_dim = num_v_heads * v_head_dim;
    uint32_t kh = vh * num_k_heads / ((num_v_heads > 0u) ? num_v_heads : 1u);
    float scale = 1.0f / sqrtf((float)k_head_dim);
    float neg_exp_a = -expf(ALog[vh]);
    float dt_b = DtBias[vh];
    uint32_t s_base = vh * k_head_dim * v_head_dim;

    __shared__ float tg_q[256];
    __shared__ float tg_k[256];

    for (uint32_t ti = 0u; ti < s; ti++) {
        uint32_t co_base = ti * conv_dim;
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (uint32_t kd = lane; kd < k_head_dim; kd += 32u) {
            float qv = ConvOut[co_base + kh * k_head_dim + kd];
            float kv = ConvOut[co_base + key_dim + kh * k_head_dim + kd];
            tg_q[kd] = qv;
            tg_k[kd] = kv;
            q_ss += qv * qv;
            k_ss += kv * kv;
        }
        q_ss = warp_allreduce_sum(q_ss) + 1e-12f;
        k_ss = warp_allreduce_sum(k_ss) + 1e-12f;
        float q_inv = scale / sqrtf(q_ss);
        float k_inv = 1.0f / sqrtf(k_ss);
        for (uint32_t kd = lane; kd < k_head_dim; kd += 32u) {
            tg_q[kd] *= q_inv;
            tg_k[kd] *= k_inv;
        }
        __syncthreads();

        float av = load_elem(A, ti * num_v_heads + vh, a_dt);
        float bv = load_elem(B, ti * num_v_heads + vh, b_dt);
        float sp_x = av + dt_b;
        float dt_val = (sp_x > 20.0f) ? sp_x : logf(1.0f + expf(sp_x));
        float g = expf(neg_exp_a * dt_val);
        float beta = 1.0f / (1.0f + expf(-bv));

        float o_col[8];
        float o_ss = 0.0f;
        uint32_t n_v = (v_head_dim + 31u) >> 5;
        if (n_v > 8u) n_v = 8u;

        for (uint32_t iv = 0u; iv < n_v; iv++) {
            uint32_t vd = lane + iv * 32u;
            if (vd < v_head_dim) {
                float pred = 0.0f;
                for (uint32_t kd = 0u; kd < k_head_dim; kd++) {
                    uint32_t idx = s_base + kd * v_head_dim + vd;
                    float sv = SState[idx] * g;
                    SState[idx] = sv;
                    pred += sv * tg_k[kd];
                }
                float delta = beta * (ConvOut[co_base + 2u * key_dim + vh * v_head_dim + vd] - pred);
                float ov = 0.0f;
                for (uint32_t kd = 0u; kd < k_head_dim; kd++) {
                    uint32_t idx = s_base + kd * v_head_dim + vd;
                    float nv = SState[idx] + tg_k[kd] * delta;
                    SState[idx] = nv;
                    ov += nv * tg_q[kd];
                }
                o_col[iv] = ov;
                o_ss += ov * ov;
            } else {
                o_col[iv] = 0.0f;
            }
        }
        o_ss = warp_allreduce_sum(o_ss);
        float rms_inv = 1.0f / sqrtf(o_ss / (float)v_head_dim + 1e-6f);
        uint32_t dst_base = ti * val_dim + vh * v_head_dim;
        for (uint32_t iv = 0u; iv < n_v; iv++) {
            uint32_t vd = lane + iv * 32u;
            if (vd < v_head_dim) {
                float zv = load_elem(Z, dst_base + vd, z_dt);
                float z_silu = zv / (1.0f + expf(-zv));
                float gated = (o_col[iv] * rms_inv * NormW[vd]) * z_silu;
                store_elem(Out, dst_base + vd, out_dt, gated);
            }
        }
    }
}

extern "C" __global__ void gdn_conv1d_silu_decode_k4_kernel(
    const uint8_t* __restrict__ QKVZ,
    const uint8_t* __restrict__ ConvW,
    float* __restrict__ ConvPool,
    float* __restrict__ ConvOut,
    const uint32_t* __restrict__ SeqSlots,
    uint32_t num_seqs,
    uint32_t conv_dim,
    uint32_t qkvz_stride,
    int in_dt,
    int cw_dt
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t seq = blockIdx.y;
    if (c >= conv_dim || seq >= num_seqs) return;

    uint32_t slot = SeqSlots[seq];
    size_t st_base = ((size_t)slot * conv_dim + c) * 3u;
    float s0 = ConvPool[st_base + 0u];
    float s1 = ConvPool[st_base + 1u];
    float s2 = ConvPool[st_base + 2u];

    float w0, w1, w2, w3;
    if (cw_dt == DTYPE_F32 && (((uint64_t)ConvW & 15u) == 0u)) {
        float4 wv = ((const float4*)ConvW)[c];
        w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
    } else {
        size_t wb = (size_t)c * 4u;
        w0 = load_elem(ConvW, wb + 0u, cw_dt);
        w1 = load_elem(ConvW, wb + 1u, cw_dt);
        w2 = load_elem(ConvW, wb + 2u, cw_dt);
        w3 = load_elem(ConvW, wb + 3u, cw_dt);
    }

    size_t in_esz = (in_dt == DTYPE_F32) ? 4u : ((in_dt == DTYPE_F8E4M3) ? 1u : 2u);
    float xc = load_elem(QKVZ + ((size_t)seq * qkvz_stride) * in_esz, c, in_dt);
    float acc = s0 * w0 + s1 * w1 + s2 * w2 + xc * w3;
    ConvOut[(size_t)seq * conv_dim + c] = acc / (1.0f + expf(-acc));
    ConvPool[st_base + 0u] = s1;
    ConvPool[st_base + 1u] = s2;
    ConvPool[st_base + 2u] = xc;
}

extern "C" __global__ void gdn_conv1d_silu_batched_kernel(
    const uint8_t* QKVZ,
    const uint8_t* ConvW,
    float* ConvPool,
    float* ConvOut,
    const uint32_t* SeqSlots,
    const int* QSL,
    uint32_t num_seqs,
    uint32_t conv_dim,
    uint32_t qkvz_stride,
    uint32_t d_conv,
    uint32_t has_qsl,
    int in_dt,
    int cw_dt
) {
    uint32_t block_c = blockIdx.x * blockDim.x;
    uint32_t c = block_c + threadIdx.x;
    uint32_t seq = blockIdx.y;
    if (seq >= num_seqs) return;

    uint32_t slot = SeqSlots[seq];
    uint32_t t0 = has_qsl ? (uint32_t)QSL[seq] : seq;
    uint32_t t1 = has_qsl ? (uint32_t)QSL[seq + 1u] : (seq + 1u);
    uint32_t hist = (d_conv > 0u) ? (d_conv - 1u) : 0u;
    uint32_t hist_stride = (hist > 0u) ? hist : 1u;
    uint32_t c_count = (conv_dim > block_c) ? (conv_dim - block_c) : 0u;
    if (c_count > blockDim.x) c_count = blockDim.x;
    uint32_t h_eff = (hist < 8u) ? hist : 8u;
    uint32_t d_eff = (d_conv < 9u) ? d_conv : 9u;

    __shared__ float s_conv_buf[256 * 9];

    float w_local[9];
    if (d_conv <= 9u) {
        size_t cw_esz = (cw_dt == DTYPE_F32) ? 4u : ((cw_dt == DTYPE_F8E4M3) ? 1u : 2u);
        const uint8_t* cw_block_ptr = ConvW + ((size_t)block_c * d_conv) * cw_esz;
        uint32_t w_total = c_count * d_conv;
        for (uint32_t idx = threadIdx.x; idx < w_total; idx += blockDim.x) {
            s_conv_buf[idx] = load_elem(cw_block_ptr, idx, cw_dt);
        }
        __syncthreads();
        if (c < conv_dim) {
            for (uint32_t k = 0u; k < d_eff; k++) {
                w_local[k] = s_conv_buf[threadIdx.x * d_conv + k];
            }
        }
        __syncthreads();
    } else if (c < conv_dim) {
        for (uint32_t k = 0u; k < d_eff; k++) {
            w_local[k] = load_elem(ConvW, c * d_conv + k, cw_dt);
        }
    }

    float state_local[8];
    if (hist > 0u && hist <= 8u) {
        size_t pool_block_base = ((size_t)slot * conv_dim + block_c) * hist_stride;
        uint32_t p_total = c_count * hist;
        for (uint32_t idx = threadIdx.x; idx < p_total; idx += blockDim.x) {
            s_conv_buf[idx] = ConvPool[pool_block_base + idx];
        }
        __syncthreads();
        if (c < conv_dim) {
            for (uint32_t k = 0u; k < h_eff; k++) {
                state_local[k] = s_conv_buf[threadIdx.x * hist + k];
            }
        }
    } else if (c < conv_dim && hist > 0u) {
        size_t state_base = ((size_t)slot * conv_dim + c) * hist_stride;
        for (uint32_t k = 0u; k < h_eff; k++) {
            state_local[k] = ConvPool[state_base + k];
        }
    }

    if (c < conv_dim) {
        size_t in_esz = (in_dt == DTYPE_F32) ? 4u : ((in_dt == DTYPE_F8E4M3) ? 1u : 2u);
        for (uint32_t ti = t0; ti < t1; ti++) {
            const uint8_t* qkvz_row = QKVZ + ((size_t)ti * qkvz_stride) * in_esz;
            float xc = load_elem(qkvz_row, c, in_dt);
            float acc = 0.0f;
            for (uint32_t k = 0u; k < h_eff; k++) {
                acc += state_local[k] * w_local[k];
            }
            if (hist < 9u) {
                acc += xc * w_local[hist];
            }
            ConvOut[(size_t)ti * conv_dim + c] = acc / (1.0f + expf(-acc));
            if (hist > 0u) {
                for (uint32_t k = 0u; k + 1u < h_eff; k++) {
                    state_local[k] = state_local[k + 1u];
                }
                if (hist <= 8u) {
                    state_local[hist - 1u] = xc;
                }
            }
        }
    }

    if (hist > 0u && hist <= 8u && t0 < t1) {
        __syncthreads();
        if (c < conv_dim) {
            for (uint32_t k = 0u; k < h_eff; k++) {
                s_conv_buf[threadIdx.x * hist + k] = state_local[k];
            }
        }
        __syncthreads();
        size_t pool_block_base = ((size_t)slot * conv_dim + block_c) * hist_stride;
        uint32_t p_total = c_count * hist;
        for (uint32_t idx = threadIdx.x; idx < p_total; idx += blockDim.x) {
            ConvPool[pool_block_base + idx] = s_conv_buf[idx];
        }
    } else if (c < conv_dim && hist > 0u && t0 < t1) {
        size_t state_base = ((size_t)slot * conv_dim + c) * hist_stride;
        for (uint32_t k = 0u; k < h_eff; k++) {
            ConvPool[state_base + k] = state_local[k];
        }
    }
}

extern "C" __global__ void gdn_recurrent_batched_d128_warp_v_kernel(
    const float* __restrict__ ConvOut,
    const uint8_t* __restrict__ AB,
    const float* __restrict__ ALog,
    const float* __restrict__ DtBias,
    float* __restrict__ SPool,
    float* __restrict__ OutF32,
    const uint32_t* __restrict__ SeqSlots,
    const int* __restrict__ QSL,
    uint32_t num_seqs,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t conv_dim,
    uint32_t has_qsl,
    int ab_dt
) {
    uint32_t vh = blockIdx.x >> 4;
    uint32_t v0 = (blockIdx.x & 15u) * 8u;
    uint32_t seq = blockIdx.y;
    uint32_t wid = threadIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t tid = wid * 32u + lane;
    if (vh >= num_v_heads || seq >= num_seqs) return;

    uint32_t t0 = has_qsl ? (uint32_t)QSL[seq] : seq;
    uint32_t t1 = has_qsl ? (uint32_t)QSL[seq + 1u] : (seq + 1u);
    if (t0 >= t1) return;

    uint32_t slot = SeqSlots[seq];
    uint32_t key_dim = num_k_heads * 128u;
    uint32_t val_dim = num_v_heads * 128u;
    uint32_t ab_stride = 2u * num_v_heads;
    uint32_t kh = vh * num_k_heads / ((num_v_heads > 0u) ? num_v_heads : 1u);
    size_t ab_esz = (ab_dt == DTYPE_F32) ? 4u : ((ab_dt == DTYPE_F8E4M3) ? 1u : 2u);
    float q_scale = 0.08838834764831844f;
    float neg_exp_a = -expf(ALog[vh]);
    float dt_b = DtBias[vh];

    float* s_mat = SPool + ((size_t)slot * num_v_heads + vh) * 16384u;
    __shared__ float s_tmp[128][9];
    uint32_t vc_load = tid & 7u;
    uint32_t k_load = tid >> 3;
    for (uint32_t p = 0u; p < 4u; p++) {
        uint32_t k = k_load + p * 32u;
        s_tmp[k][vc_load] = s_mat[(size_t)k * 128u + v0 + vc_load];
    }
    __syncthreads();

    float s0 = s_tmp[lane][wid];
    float s1 = s_tmp[lane + 32u][wid];
    float s2 = s_tmp[lane + 64u][wid];
    float s3 = s_tmp[lane + 96u][wid];

    __shared__ float s_q[16][128];
    __shared__ float s_k[16][128];
    __shared__ float s_v[16][8];
    __shared__ float s_g[16];
    __shared__ float s_beta[16];

    for (uint32_t t_chunk = t0; t_chunk < t1; t_chunk += 16u) {
        uint32_t c_len = t1 - t_chunk;
        if (c_len > 16u) c_len = 16u;

        for (uint32_t c = wid; c < c_len; c += 8u) {
            size_t co_base = (size_t)(t_chunk + c) * conv_dim;
            const float* q_ptr = ConvOut + co_base + (size_t)kh * 128u;
            const float* k_ptr = ConvOut + co_base + (size_t)key_dim + (size_t)kh * 128u;

            float q0 = q_ptr[lane], q1 = q_ptr[lane + 32u], q2 = q_ptr[lane + 64u], q3 = q_ptr[lane + 96u];
            float k0 = k_ptr[lane], k1 = k_ptr[lane + 32u], k2 = k_ptr[lane + 64u], k3 = k_ptr[lane + 96u];

            float q_inv = rsqrtf(warp_allreduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + 1e-12f) * q_scale;
            float k_inv = rsqrtf(warp_allreduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + 1e-12f);

            s_q[c][lane]       = q0 * q_inv; s_q[c][lane + 32u] = q1 * q_inv;
            s_q[c][lane + 64u] = q2 * q_inv; s_q[c][lane + 96u] = q3 * q_inv;
            s_k[c][lane]       = k0 * k_inv; s_k[c][lane + 32u] = k1 * k_inv;
            s_k[c][lane + 64u] = k2 * k_inv; s_k[c][lane + 96u] = k3 * k_inv;
        }
        for (uint32_t idx = tid; idx < c_len * 8u; idx += 256u) {
            uint32_t c = idx >> 3;
            uint32_t vc = idx & 7u;
            size_t co_base = (size_t)(t_chunk + c) * conv_dim;
            s_v[c][vc] = ConvOut[co_base + 2u * (size_t)key_dim + (size_t)vh * 128u + v0 + vc];
        }
        if (tid < c_len) {
            const uint8_t* ab_row = AB + ((size_t)(t_chunk + tid) * ab_stride) * ab_esz;
            float av = load_elem(ab_row, vh, ab_dt);
            float bv = load_elem(ab_row, num_v_heads + vh, ab_dt);
            float sp_x = av + dt_b;
            float dt_val = (sp_x > 20.0f) ? sp_x : logf(1.0f + expf(sp_x));
            s_g[tid] = expf(neg_exp_a * dt_val);
            s_beta[tid] = 1.0f / (1.0f + expf(-bv));
        }
        __syncthreads();

        for (uint32_t c = 0u; c < c_len; c++) {
            float g = s_g[c];
            float beta = s_beta[c];
            float k0 = s_k[c][lane], k1 = s_k[c][lane + 32u], k2 = s_k[c][lane + 64u], k3 = s_k[c][lane + 96u];
            float q0 = s_q[c][lane], q1 = s_q[c][lane + 32u], q2 = s_q[c][lane + 64u], q3 = s_q[c][lane + 96u];

            s0 *= g; s1 *= g; s2 *= g; s3 *= g;
            float pred = warp_allreduce_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
            float delta = beta * (s_v[c][wid] - pred);
            s0 += k0 * delta; s1 += k1 * delta; s2 += k2 * delta; s3 += k3 * delta;
            float ov = warp_allreduce_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3);
            if (lane == 0u) {
                OutF32[(size_t)(t_chunk + c) * val_dim + (size_t)vh * 128u + v0 + wid] = ov;
            }
        }
        if (t_chunk + 16u < t1) __syncthreads();
    }

    __syncthreads();
    s_tmp[lane][wid]       = s0;
    s_tmp[lane + 32u][wid] = s1;
    s_tmp[lane + 64u][wid] = s2;
    s_tmp[lane + 96u][wid] = s3;
    __syncthreads();
    for (uint32_t p = 0u; p < 4u; p++) {
        uint32_t k = k_load + p * 32u;
        s_mat[(size_t)k * 128u + v0 + vc_load] = s_tmp[k][vc_load];
    }
}

extern "C" __global__ void gdn_recurrent_batched_d128_vtiled_kernel(
    const float* ConvOut,
    const uint8_t* AB,
    const float* ALog,
    const float* DtBias,
    float* SPool,
    float* OutF32,
    const uint32_t* SeqSlots,
    const int* QSL,
    uint32_t num_seqs,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t conv_dim,
    uint32_t has_qsl,
    int ab_dt
) {
    uint32_t vh = blockIdx.x >> 2;
    uint32_t v_tile = blockIdx.x & 3u;
    uint32_t seq = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (vh >= num_v_heads || seq >= num_seqs) return;

    uint32_t t0 = has_qsl ? (uint32_t)QSL[seq] : seq;
    uint32_t t1 = has_qsl ? (uint32_t)QSL[seq + 1u] : (seq + 1u);
    if (t0 >= t1) return;

    uint32_t slot = SeqSlots[seq];
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t vd = v_tile * 32u + lane;
    uint32_t k_off = wid * 32u;

    uint32_t key_dim = num_k_heads * 128u;
    uint32_t val_dim = num_v_heads * 128u;
    uint32_t ab_stride = 2u * num_v_heads;
    uint32_t kh = vh * num_k_heads / ((num_v_heads > 0u) ? num_v_heads : 1u);
    size_t ab_esz = (ab_dt == DTYPE_F32) ? 4u : ((ab_dt == DTYPE_F8E4M3) ? 1u : 2u);
    float q_scale = 0.08838834764831844f; // 1.0f / sqrtf(128.0f)
    float neg_exp_a = -expf(ALog[vh]);
    float dt_b = DtBias[vh];

    float* s_mat = SPool + ((size_t)slot * num_v_heads + vh) * 16384u;
    float s_reg[32];
    #pragma unroll
    for (uint32_t k = 0u; k < 32u; k++) {
        s_reg[k] = s_mat[(size_t)(k_off + k) * 128u + vd];
    }

    __shared__ float s_q[16][128];
    __shared__ float s_k[16][128];
    __shared__ float s_v[16][32];
    __shared__ float s_g[16];
    __shared__ float s_beta[16];
    __shared__ float s_reduce_pred[4][32];
    __shared__ float s_reduce_ov[4][32];
    __shared__ float s_delta[32];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];

    if (has_qsl && (t1 - t0) >= 8u) {
        for (uint32_t t_chunk = t0; t_chunk < t1; t_chunk += 16u) {
            uint32_t c_len = t1 - t_chunk;
            if (c_len > 16u) c_len = 16u;

            for (uint32_t c = wid; c < c_len; c += 4u) {
                size_t co_base = (size_t)(t_chunk + c) * conv_dim;
                const float* q_ptr = ConvOut + co_base + (size_t)kh * 128u;
                const float* k_ptr = ConvOut + co_base + (size_t)key_dim + (size_t)kh * 128u;

                float q0 = q_ptr[lane];
                float q1 = q_ptr[lane + 32u];
                float q2 = q_ptr[lane + 64u];
                float q3 = q_ptr[lane + 96u];
                float k0 = k_ptr[lane];
                float k1 = k_ptr[lane + 32u];
                float k2 = k_ptr[lane + 64u];
                float k3 = k_ptr[lane + 96u];

                float q_ss = warp_allreduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + 1e-12f;
                float k_ss = warp_allreduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + 1e-12f;
                float q_inv = rsqrtf(q_ss) * q_scale;
                float k_inv = rsqrtf(k_ss);

                s_q[c][lane]       = q0 * q_inv;
                s_q[c][lane + 32u] = q1 * q_inv;
                s_q[c][lane + 64u] = q2 * q_inv;
                s_q[c][lane + 96u] = q3 * q_inv;
                s_k[c][lane]       = k0 * k_inv;
                s_k[c][lane + 32u] = k1 * k_inv;
                s_k[c][lane + 64u] = k2 * k_inv;
                s_k[c][lane + 96u] = k3 * k_inv;

                s_v[c][lane] = ConvOut[co_base + 2u * (size_t)key_dim + (size_t)vh * 128u + vd];
            }

            if (tid < c_len) {
                const uint8_t* ab_row = AB + ((size_t)(t_chunk + tid) * ab_stride) * ab_esz;
                float av = load_elem(ab_row, vh, ab_dt);
                float bv = load_elem(ab_row, num_v_heads + vh, ab_dt);
                float sp_x = av + dt_b;
                float dt_val = (sp_x > 20.0f) ? sp_x : logf(1.0f + expf(sp_x));
                s_g[tid] = expf(neg_exp_a * dt_val);
                s_beta[tid] = 1.0f / (1.0f + expf(-bv));
            }
            __syncthreads();

            for (uint32_t c = 0u; c < c_len; c++) {
                float g = s_g[c];
                float beta = s_beta[c];

                float pred_p = 0.0f;
                #pragma unroll
                for (uint32_t k = 0u; k < 32u; k++) {
                    float sv = s_reg[k] * g;
                    s_reg[k] = sv;
                    pred_p += sv * s_k[c][k_off + k];
                }
                s_reduce_pred[wid][lane] = pred_p;
                __syncthreads();

                if (wid == 0u) {
                    float pred = s_reduce_pred[0][lane] + s_reduce_pred[1][lane] + s_reduce_pred[2][lane] + s_reduce_pred[3][lane];
                    s_delta[lane] = beta * (s_v[c][lane] - pred);
                }
                __syncthreads();

                float delta = s_delta[lane];
                float ov_p = 0.0f;
                #pragma unroll
                for (uint32_t k = 0u; k < 32u; k++) {
                    float nv = s_reg[k] + s_k[c][k_off + k] * delta;
                    s_reg[k] = nv;
                    ov_p += nv * s_q[c][k_off + k];
                }
                s_reduce_ov[wid][lane] = ov_p;
                __syncthreads();

                if (wid == 0u) {
                    float ov = s_reduce_ov[0][lane] + s_reduce_ov[1][lane] + s_reduce_ov[2][lane] + s_reduce_ov[3][lane];
                    OutF32[(size_t)(t_chunk + c) * val_dim + (size_t)vh * 128u + vd] = ov;
                }
            }
            __syncthreads();
        }
    } else {
        for (uint32_t ti = t0; ti < t1; ti++) {
            size_t co_base = (size_t)ti * conv_dim;
            float q_raw = ConvOut[co_base + (size_t)kh * 128u + tid];
            float k_raw = ConvOut[co_base + (size_t)key_dim + (size_t)kh * 128u + tid];
            float w_qss = warp_allreduce_sum(q_raw * q_raw);
            float w_kss = warp_allreduce_sum(k_raw * k_raw);
            if (lane == 0u) {
                s_red_q[wid] = w_qss;
                s_red_k[wid] = w_kss;
            }
            if (tid == 0u) {
                const uint8_t* ab_row = AB + ((size_t)ti * ab_stride) * ab_esz;
                float av = load_elem(ab_row, vh, ab_dt);
                float bv = load_elem(ab_row, num_v_heads + vh, ab_dt);
                float sp_x = av + dt_b;
                float dt_val = (sp_x > 20.0f) ? sp_x : logf(1.0f + expf(sp_x));
                s_g[0] = expf(neg_exp_a * dt_val);
                s_beta[0] = 1.0f / (1.0f + expf(-bv));
            }
            __syncthreads();

            float q_tot = s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3] + 1e-12f;
            float k_tot = s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3] + 1e-12f;
            s_q[0][tid] = q_raw * (rsqrtf(q_tot) * q_scale);
            s_k[0][tid] = k_raw * rsqrtf(k_tot);
            float g = s_g[0];
            float beta = s_beta[0];
            __syncthreads();

            float pred_p = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 32u; k++) {
                float sv = s_reg[k] * g;
                s_reg[k] = sv;
                pred_p += sv * s_k[0][k_off + k];
            }
            s_reduce_pred[wid][lane] = pred_p;
            __syncthreads();

            if (wid == 0u) {
                float v_val = ConvOut[co_base + 2u * (size_t)key_dim + (size_t)vh * 128u + vd];
                float pred = s_reduce_pred[0][lane] + s_reduce_pred[1][lane] + s_reduce_pred[2][lane] + s_reduce_pred[3][lane];
                s_delta[lane] = beta * (v_val - pred);
            }
            __syncthreads();

            float delta = s_delta[lane];
            float ov_p = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 32u; k++) {
                float nv = s_reg[k] + s_k[0][k_off + k] * delta;
                s_reg[k] = nv;
                ov_p += nv * s_q[0][k_off + k];
            }
            s_reduce_ov[wid][lane] = ov_p;
            __syncthreads();

            if (wid == 0u) {
                float ov = s_reduce_ov[0][lane] + s_reduce_ov[1][lane] + s_reduce_ov[2][lane] + s_reduce_ov[3][lane];
                OutF32[(size_t)ti * val_dim + (size_t)vh * 128u + vd] = ov;
            }
        }
    }

    #pragma unroll
    for (uint32_t k = 0u; k < 32u; k++) {
        s_mat[(size_t)(k_off + k) * 128u + vd] = s_reg[k];
    }
}

extern "C" __global__ void gdn_recurrent_decode_d128_vtiled_kernel(
    const float* __restrict__ ConvOut,
    const uint8_t* __restrict__ AB,
    const float* __restrict__ ALog,
    const float* __restrict__ DtBias,
    float* __restrict__ SPool,
    float* __restrict__ OutF32,
    const uint32_t* __restrict__ SeqSlots,
    uint32_t num_seqs,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t conv_dim,
    int ab_dt
) {
    uint32_t vh = blockIdx.x >> 2;
    uint32_t v_tile = blockIdx.x & 3u;
    uint32_t seq = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (vh >= num_v_heads || seq >= num_seqs) return;

    uint32_t slot = SeqSlots[seq];
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t vd = v_tile * 32u + lane;
    uint32_t k_off = wid * 32u;

    uint32_t key_dim = num_k_heads * 128u;
    uint32_t val_dim = num_v_heads * 128u;
    uint32_t ab_stride = 2u * num_v_heads;
    uint32_t kh = vh * num_k_heads / ((num_v_heads > 0u) ? num_v_heads : 1u);
    size_t ab_esz = (ab_dt == DTYPE_F32) ? 4u : ((ab_dt == DTYPE_F8E4M3) ? 1u : 2u);
    float q_scale = 0.08838834764831844f;
    float neg_exp_a = -expf(ALog[vh]);
    float dt_b = DtBias[vh];

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_reduce[4][32];
    __shared__ float s_delta[32];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_g;
    __shared__ float s_beta;

    size_t co_base = (size_t)seq * conv_dim;
    float q_raw = ConvOut[co_base + (size_t)kh * 128u + tid];
    float k_raw = ConvOut[co_base + (size_t)key_dim + (size_t)kh * 128u + tid];
    float w_qss = warp_allreduce_sum(q_raw * q_raw);
    float w_kss = warp_allreduce_sum(k_raw * k_raw);
    if (lane == 0u) {
        s_red_q[wid] = w_qss;
        s_red_k[wid] = w_kss;
    }
    if (tid == 0u) {
        const uint8_t* ab_row = AB + ((size_t)seq * ab_stride) * ab_esz;
        float av = load_elem(ab_row, vh, ab_dt);
        float bv = load_elem(ab_row, num_v_heads + vh, ab_dt);
        float sp_x = av + dt_b;
        float dt_val = (sp_x > 20.0f) ? sp_x : logf(1.0f + expf(sp_x));
        s_g = expf(neg_exp_a * dt_val);
        s_beta = 1.0f / (1.0f + expf(-bv));
    }
    __syncthreads();

    float q_tot = s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3] + 1e-12f;
    float k_tot = s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3] + 1e-12f;
    s_q[tid] = q_raw * (rsqrtf(q_tot) * q_scale);
    s_k[tid] = k_raw * rsqrtf(k_tot);
    float g = s_g;
    float beta = s_beta;
    __syncthreads();

    float* s_mat = SPool + ((size_t)slot * num_v_heads + vh) * 16384u;
    float s_reg[32];
    float pred_p = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 32u; k++) {
        float sv = s_mat[(size_t)(k_off + k) * 128u + vd] * g;
        s_reg[k] = sv;
        pred_p += sv * s_k[k_off + k];
    }
    s_reduce[wid][lane] = pred_p;
    __syncthreads();

    if (wid == 0u) {
        float v_val = ConvOut[co_base + 2u * (size_t)key_dim + (size_t)vh * 128u + vd];
        float pred = s_reduce[0][lane] + s_reduce[1][lane] + s_reduce[2][lane] + s_reduce[3][lane];
        s_delta[lane] = beta * (v_val - pred);
    }
    __syncthreads();

    float delta = s_delta[lane];
    float ov_p = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 32u; k++) {
        float nv = s_reg[k] + s_k[k_off + k] * delta;
        s_mat[(size_t)(k_off + k) * 128u + vd] = nv;
        ov_p += nv * s_q[k_off + k];
    }
    s_reduce[wid][lane] = ov_p;
    __syncthreads();

    if (wid == 0u) {
        float ov = s_reduce[0][lane] + s_reduce[1][lane] + s_reduce[2][lane] + s_reduce[3][lane];
        OutF32[(size_t)seq * val_dim + (size_t)vh * 128u + vd] = ov;
    }
}

extern "C" __global__ void gdn_rmsnorm_silu_gate_kernel(
    const float* OF32,
    const uint8_t* QKVZ,
    const float* NormW,
    uint8_t* Out,
    uint32_t num_tokens,
    uint32_t num_v_heads,
    uint32_t conv_dim,
    int qkvz_dt,
    int out_dt
) {
    uint32_t vh = blockIdx.x;
    uint32_t ti = blockIdx.y;
    uint32_t vd = threadIdx.x;
    if (vh >= num_v_heads || ti >= num_tokens || vd >= 128u) return;

    uint32_t wid = vd >> 5;
    uint32_t lane = vd & 31u;
    uint32_t val_dim = num_v_heads * 128u;
    uint32_t qkvz_stride = conv_dim + val_dim;

    float ov = OF32[(size_t)ti * val_dim + (size_t)vh * 128u + vd];
    float w_ss = warp_allreduce_sum(ov * ov);
    __shared__ float s_red[4];
    if (lane == 0u) {
        s_red[wid] = w_ss;
    }
    __syncthreads();

    float o_ss = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    float rms_inv = rsqrtf(o_ss * 0.0078125f + 1e-6f);

    size_t q_esz = (qkvz_dt == DTYPE_F32) ? 4u : ((qkvz_dt == DTYPE_F8E4M3) ? 1u : 2u);
    size_t o_esz = (out_dt == DTYPE_F32) ? 4u : ((out_dt == DTYPE_F8E4M3) ? 1u : 2u);
    const uint8_t* z_row = QKVZ + ((size_t)ti * qkvz_stride + conv_dim + (size_t)vh * 128u) * q_esz;
    uint8_t* out_row = Out + ((size_t)ti * val_dim + (size_t)vh * 128u) * o_esz;
    float zv = load_elem(z_row, vd, qkvz_dt);
    float z_silu = zv / (1.0f + expf(-zv));
    float nw = NormW[vd];
    store_elem(out_row, vd, out_dt, (ov * rms_inv * nw) * z_silu);
}

extern "C" __global__ void gdn_recurrent_batched_d128_kernel(
    const float* ConvOut,
    const uint8_t* QKVZ,
    const uint8_t* AB,
    const float* ALog,
    const float* DtBias,
    const float* NormW,
    float* SPool,
    uint8_t* Out,
    const uint32_t* SeqSlots,
    const int* QSL,
    uint32_t num_seqs,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t conv_dim,
    uint32_t has_qsl,
    int qkvz_dt,
    int ab_dt,
    int out_dt
) {
    uint32_t vh = blockIdx.x;
    uint32_t seq = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (vh >= num_v_heads || seq >= num_seqs) return;

    uint32_t slot = SeqSlots[seq];
    uint32_t t0 = has_qsl ? (uint32_t)QSL[seq] : seq;
    uint32_t t1 = has_qsl ? (uint32_t)QSL[seq + 1u] : (seq + 1u);
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t vd = tid & 127u;
    uint32_t khalf = tid >> 7;
    uint32_t k_off = khalf * 64u;

    uint32_t key_dim = num_k_heads * 128u;
    uint32_t val_dim = num_v_heads * 128u;
    uint32_t qkvz_stride = conv_dim + val_dim;
    uint32_t ab_stride = 2u * num_v_heads;
    uint32_t kh = vh * num_k_heads / ((num_v_heads > 0u) ? num_v_heads : 1u);
    float q_scale = 0.08838834764831844f; // 1.0f / sqrtf(128.0f)
    float neg_exp_a = -expf(ALog[vh]);
    float dt_b = DtBias[vh];
    float nw = NormW[vd];

    float* s_mat = SPool + ((size_t)slot * num_v_heads + vh) * 16384u;
    float s_reg[64];
    #pragma unroll 4
    for (uint32_t k = 0u; k < 64u; k++) {
        s_reg[k] = s_mat[(size_t)(k_off + k) * 128u + vd];
    }

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_half[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_red_o[4];

    for (uint32_t ti = t0; ti < t1; ti++) {
        size_t co_base = (size_t)ti * conv_dim;
        float q_raw = 0.0f;
        float k_raw = 0.0f;
        if (tid < 128u) {
            q_raw = ConvOut[co_base + (size_t)kh * 128u + tid];
            k_raw = ConvOut[co_base + (size_t)key_dim + (size_t)kh * 128u + tid];
        }
        float w_qss = warp_allreduce_sum(q_raw * q_raw);
        float w_kss = warp_allreduce_sum(k_raw * k_raw);
        if (lane == 0u && wid < 4u) {
            s_red_q[wid] = w_qss;
            s_red_k[wid] = w_kss;
        }
        __syncthreads();

        if (tid < 128u) {
            float q_tot = s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3] + 1e-12f;
            float k_tot = s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3] + 1e-12f;
            s_q[tid] = q_raw * (rsqrtf(q_tot) * q_scale);
            s_k[tid] = k_raw * rsqrtf(k_tot);
        }
        __syncthreads();

        float av = load_elem(AB, (size_t)ti * ab_stride + vh, ab_dt);
        float bv = load_elem(AB, (size_t)ti * ab_stride + num_v_heads + vh, ab_dt);
        float sp_x = av + dt_b;
        float dt_val = (sp_x > 20.0f) ? sp_x : logf(1.0f + expf(sp_x));
        float g = expf(neg_exp_a * dt_val);
        float beta = 1.0f / (1.0f + expf(-bv));

        float pred_h = 0.0f;
        #pragma unroll 4
        for (uint32_t k = 0u; k < 64u; k++) {
            float sv = s_reg[k] * g;
            s_reg[k] = sv;
            pred_h += sv * s_k[k_off + k];
        }
        if (khalf == 1u) {
            s_half[vd] = pred_h;
        }
        __syncthreads();

        if (khalf == 0u) {
            float v_val = ConvOut[co_base + 2u * (size_t)key_dim + (size_t)vh * 128u + vd];
            s_half[vd] = beta * (v_val - (pred_h + s_half[vd]));
        }
        __syncthreads();

        float delta = s_half[vd];
        float ov_h = 0.0f;
        #pragma unroll 4
        for (uint32_t k = 0u; k < 64u; k++) {
            float nv = s_reg[k] + s_k[k_off + k] * delta;
            s_reg[k] = nv;
            ov_h += nv * s_q[k_off + k];
        }
        if (khalf == 1u) {
            s_half[vd] = ov_h;
        }
        __syncthreads();

        float ov = 0.0f;
        float o_sq = 0.0f;
        if (khalf == 0u) {
            ov = ov_h + s_half[vd];
            o_sq = ov * ov;
        }
        float w_oss = warp_allreduce_sum(o_sq);
        if (khalf == 0u && lane == 0u) {
            s_red_o[wid] = w_oss;
        }
        __syncthreads();

        if (khalf == 0u) {
            float o_ss = s_red_o[0] + s_red_o[1] + s_red_o[2] + s_red_o[3];
            float rms_inv = rsqrtf(o_ss * 0.0078125f + 1e-6f);
            float zv = load_elem(QKVZ, (size_t)ti * qkvz_stride + conv_dim + (size_t)vh * 128u + vd, qkvz_dt);
            float z_silu = zv / (1.0f + expf(-zv));
            store_elem(Out, (size_t)ti * val_dim + (size_t)vh * 128u + vd, out_dt, (ov * rms_inv * nw) * z_silu);
        }
        __syncthreads();
    }

    #pragma unroll 4
    for (uint32_t k = 0u; k < 64u; k++) {
        s_mat[(size_t)(k_off + k) * 128u + vd] = s_reg[k];
    }
}

extern "C" __global__ void gdn_recurrent_batched_generic_kernel(
    const float* ConvOut,
    const uint8_t* QKVZ,
    const uint8_t* AB,
    const float* ALog,
    const float* DtBias,
    const float* NormW,
    float* SPool,
    uint8_t* Out,
    const uint32_t* SeqSlots,
    const int* QSL,
    uint32_t num_seqs,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t k_head_dim,
    uint32_t v_head_dim,
    uint32_t conv_dim,
    uint32_t has_qsl,
    int qkvz_dt,
    int ab_dt,
    int out_dt
) {
    uint32_t vh = blockIdx.x;
    uint32_t seq = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (vh >= num_v_heads || seq >= num_seqs) return;

    uint32_t slot = SeqSlots[seq];
    uint32_t t0 = has_qsl ? (uint32_t)QSL[seq] : seq;
    uint32_t t1 = has_qsl ? (uint32_t)QSL[seq + 1u] : (seq + 1u);
    uint32_t key_dim = num_k_heads * k_head_dim;
    uint32_t val_dim = num_v_heads * v_head_dim;
    uint32_t qkvz_stride = conv_dim + val_dim;
    uint32_t ab_stride = 2u * num_v_heads;
    uint32_t kh = vh * num_k_heads / ((num_v_heads > 0u) ? num_v_heads : 1u);
    float scale = 1.0f / sqrtf((float)k_head_dim);
    float neg_exp_a = -expf(ALog[vh]);
    float dt_b = DtBias[vh];
    size_t s_base = ((size_t)slot * num_v_heads + vh) * k_head_dim * v_head_dim;

    __shared__ float tg_q[256];
    __shared__ float tg_k[256];

    for (uint32_t ti = t0; ti < t1; ti++) {
        size_t co_base = (size_t)ti * conv_dim;
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (uint32_t kd = lane; kd < k_head_dim; kd += 32u) {
            float qv = ConvOut[co_base + kh * k_head_dim + kd];
            float kv = ConvOut[co_base + key_dim + kh * k_head_dim + kd];
            tg_q[kd] = qv;
            tg_k[kd] = kv;
            q_ss += qv * qv;
            k_ss += kv * kv;
        }
        q_ss = warp_allreduce_sum(q_ss) + 1e-12f;
        k_ss = warp_allreduce_sum(k_ss) + 1e-12f;
        float q_inv = scale / sqrtf(q_ss);
        float k_inv = 1.0f / sqrtf(k_ss);
        for (uint32_t kd = lane; kd < k_head_dim; kd += 32u) {
            tg_q[kd] *= q_inv;
            tg_k[kd] *= k_inv;
        }
        __syncthreads();

        float av = load_elem(AB, (size_t)ti * ab_stride + vh, ab_dt);
        float bv = load_elem(AB, (size_t)ti * ab_stride + num_v_heads + vh, ab_dt);
        float sp_x = av + dt_b;
        float dt_val = (sp_x > 20.0f) ? sp_x : logf(1.0f + expf(sp_x));
        float g = expf(neg_exp_a * dt_val);
        float beta = 1.0f / (1.0f + expf(-bv));

        float o_col[8];
        float o_ss = 0.0f;
        uint32_t n_v = (v_head_dim + 31u) >> 5;
        if (n_v > 8u) n_v = 8u;

        for (uint32_t iv = 0u; iv < n_v; iv++) {
            uint32_t vd = lane + iv * 32u;
            if (vd < v_head_dim) {
                float pred = 0.0f;
                for (uint32_t kd = 0u; kd < k_head_dim; kd++) {
                    size_t idx = s_base + (size_t)kd * v_head_dim + vd;
                    float sv = SPool[idx] * g;
                    SPool[idx] = sv;
                    pred += sv * tg_k[kd];
                }
                float delta = beta * (ConvOut[co_base + 2u * key_dim + vh * v_head_dim + vd] - pred);
                float ov = 0.0f;
                for (uint32_t kd = 0u; kd < k_head_dim; kd++) {
                    size_t idx = s_base + (size_t)kd * v_head_dim + vd;
                    float nv = SPool[idx] + tg_k[kd] * delta;
                    SPool[idx] = nv;
                    ov += nv * tg_q[kd];
                }
                o_col[iv] = ov;
                o_ss += ov * ov;
            } else {
                o_col[iv] = 0.0f;
            }
        }
        o_ss = warp_allreduce_sum(o_ss);
        float rms_inv = 1.0f / sqrtf(o_ss / (float)v_head_dim + 1e-6f);
        size_t dst_base = (size_t)ti * val_dim + vh * v_head_dim;
        size_t z_base = (size_t)ti * qkvz_stride + conv_dim + vh * v_head_dim;
        for (uint32_t iv = 0u; iv < n_v; iv++) {
            uint32_t vd = lane + iv * 32u;
            if (vd < v_head_dim) {
                float zv = load_elem(QKVZ, z_base + vd, qkvz_dt);
                float z_silu = zv / (1.0f + expf(-zv));
                float gated = (o_col[iv] * rms_inv * NormW[vd]) * z_silu;
                store_elem(Out, dst_base + vd, out_dt, gated);
            }
        }
    }
}

extern "C" __global__ void lightning_linear_attn_kernel(
    const uint8_t* Qkvg,
    const float* Slopes,
    const float* NormW,
    float* SState,
    uint8_t* Out,
    uint32_t s,
    uint32_t num_heads,
    uint32_t head_dim,
    int qkvg_dt,
    int out_dt
) {
    uint32_t h = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (h >= num_heads) return;
    uint32_t dim = num_heads * head_dim;
    uint32_t ho = h * head_dim;
    float decay = expf(-Slopes[h]);
    float scale = 1.0f / sqrtf((float)head_dim);
    uint32_t s_base = h * head_dim * head_dim;
    __shared__ float tg_k[256];
    __shared__ float tg_q[256];

    for (uint32_t ti = 0u; ti < s; ti++) {
        uint32_t base = ti * 4u * dim;
        for (uint32_t kd = lane; kd < head_dim; kd += 32u) {
            float kv = load_elem(Qkvg, base + dim + ho + kd, qkvg_dt);
            float qv = load_elem(Qkvg, base + ho + kd, qkvg_dt);
            tg_k[kd] = kv / (1.0f + expf(-kv));
            tg_q[kd] = (qv / (1.0f + expf(-qv))) * scale;
        }
        __syncthreads();

        float o_col[8];
        float o_ss = 0.0f;
        uint32_t n_v = (head_dim + 31u) >> 5;
        if (n_v > 8u) n_v = 8u;

        for (uint32_t iv = 0u; iv < n_v; iv++) {
            uint32_t vd = lane + iv * 32u;
            if (vd < head_dim) {
                float vv = load_elem(Qkvg, base + 2u * dim + ho + vd, qkvg_dt);
                float ov = 0.0f;
                for (uint32_t kd = 0u; kd < head_dim; kd++) {
                    uint32_t idx = s_base + kd * head_dim + vd;
                    float nv = decay * SState[idx] + tg_k[kd] * vv;
                    SState[idx] = nv;
                    ov += nv * tg_q[kd];
                }
                o_col[iv] = ov;
                o_ss += ov * ov;
            } else {
                o_col[iv] = 0.0f;
            }
        }
        o_ss = warp_allreduce_sum(o_ss);
        float inv = 1.0f / sqrtf(o_ss / (float)head_dim + 1e-6f);
        for (uint32_t iv = 0u; iv < n_v; iv++) {
            uint32_t vd = lane + iv * 32u;
            if (vd < head_dim) {
                float gv = load_elem(Qkvg, base + 3u * dim + ho + vd, qkvg_dt);
                float g_sig = 1.0f / (1.0f + expf(-gv));
                store_elem(Out, ti * dim + ho + vd, out_dt, o_col[iv] * inv * NormW[vd] * g_sig);
            }
        }
    }
}

extern "C" __global__ void apply_sampling_penalties_kernel(
    uint8_t* Logits,
    const uint32_t* HistTokens,
    const uint32_t* HistCounts,
    const float* RepPenalties,
    const float* FreqPenalties,
    const float* PresPenalties,
    uint32_t batch_size,
    uint32_t vocab_size,
    uint32_t hist_stride,
    int logits_dt
) {
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (b >= batch_size) return;
    float rep = RepPenalties[b];
    float freq = FreqPenalties[b];
    float pres = PresPenalties[b];
    bool apply_rep = fabsf(rep - 1.0f) >= 1e-6f;
    if (!apply_rep && freq == 0.0f && pres == 0.0f) return;

    uint32_t hbase = b * hist_stride;
    uint32_t lbase = b * vocab_size;
    for (uint32_t i = tid; i < hist_stride; i += 256u) {
        uint32_t cnt = HistCounts[hbase + i];
        if (cnt == 0u) continue;
        uint32_t tok = HistTokens[hbase + i];
        if (tok >= vocab_size) continue;
        float v = load_elem(Logits, lbase + tok, logits_dt);
        if (apply_rep) {
            v = (v > 0.0f) ? (v / rep) : (v * rep);
        }
        v -= freq * (float)cnt + pres;
        store_elem(Logits, lbase + tok, logits_dt, v);
    }
}

extern "C" __global__ void apply_token_bitmask_kernel(
    uint8_t* Logits,
    const uint32_t* Bitmask,
    uint32_t batch_size,
    uint32_t vocab_size,
    uint32_t mask_words,
    int logits_dt
) {
    uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (b >= batch_size || v >= vocab_size) return;
    uint32_t w = Bitmask[b * mask_words + (v >> 5)];
    if (((w >> (v & 31u)) & 1u) == 0u) {
        store_elem(Logits, b * vocab_size + v, logits_dt, __uint_as_float(0xFF800000u));
    }
}

__device__ __forceinline__ int cuda_isfinite_f32(float x) {
    return ((__float_as_uint(x) & 0x7F800000u) != 0x7F800000u);
}

__device__ __forceinline__ uint32_t cuda_float_to_ord(float x) {
    if (!cuda_isfinite_f32(x)) {
        return (!isnan(x) && x > 0.0f) ? 0xFFFFFFFFu : 0u;
    }
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float splitmix64_f32_cuda(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return (float)((uint32_t)(x >> 40)) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ uint32_t warp_incl_sum_u32(uint32_t v, uint32_t lane) {
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= (uint32_t)off) v += n;
    }
    return v;
}

__device__ __forceinline__ float warp_incl_sum_f32(float v, uint32_t lane) {
    for (int off = 1; off < 32; off <<= 1) {
        float n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= (uint32_t)off) v += n;
    }
    return v;
}

extern "C" __global__ void sample_logits_kernel(
    const uint8_t* Logits,
    const float* Temps,
    const uint32_t* TopKs,
    const float* TopPs,
    const float* MinPs,
    const uint64_t* Seeds,
    uint32_t* OutTokens,
    uint32_t batch_size,
    uint32_t vocab_size,
    int logits_dt
) {
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (b >= batch_size) return;
    uint32_t row_off = b * vocab_size;
    float neg_inf = __uint_as_float(0xFF800000u);

    __shared__ float warp_max_v[8];
    __shared__ uint32_t warp_max_i[8];
    __shared__ uint32_t hist[256];
    __shared__ uint32_t scan_sum_u[8];
    __shared__ uint32_t scan_excl_u[8];
    __shared__ float scan_sum_f[8];
    __shared__ float scan_excl_f[8];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_rem;
    __shared__ uint32_t sh_last_cnt;
    __shared__ uint32_t sh_tie_v;
    __shared__ uint32_t sh_picked;
    __shared__ float sh_scalar;

    float local_max = neg_inf;
    uint32_t local_idx = 0u;
    for (uint32_t v = tid; v < vocab_size; v += 256u) {
        float val = load_elem(Logits, row_off + v, logits_dt);
        if (val > local_max || (val == local_max && v < local_idx)) {
            local_max = val;
            local_idx = v;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, local_max, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, local_idx, off);
        if (ov > local_max || (ov == local_max && oi < local_idx)) {
            local_max = ov;
            local_idx = oi;
        }
    }
    if ((tid & 31u) == 0u) {
        warp_max_v[tid >> 5] = local_max;
        warp_max_i[tid >> 5] = local_idx;
    }
    __syncthreads();
    if (tid < 32u) {
        float mv = (tid < 8u) ? warp_max_v[tid] : neg_inf;
        uint32_t mi = (tid < 8u) ? warp_max_i[tid] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, mv, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) {
                mv = ov;
                mi = oi;
            }
        }
        if (tid == 0u) {
            sh_scalar = mv;
            sh_picked = mi;
        }
    }
    __syncthreads();

    float max_val = sh_scalar;
    uint32_t max_idx = sh_picked;
    float temp = Temps[b];
    if (temp <= 0.0f || !cuda_isfinite_f32(max_val)) {
        if (tid == 0u) OutTokens[b] = max_idx;
        return;
    }

    float inv_temp = 1.0f / fmaxf(temp, 1e-5f);
    float scaled_max = max_val * inv_temp;
    uint32_t top_k = TopKs[b];
    float top_p = TopPs[b];
    float min_p = MinPs[b];

    uint32_t top_k_ord = 1u;
    uint32_t top_k_max_v = 0xFFFFFFFFu;
    if (top_k > 0u && top_k < vocab_size) {
        if (tid == 0u) {
            sh_prefix = 0u;
            sh_rem = top_k;
        }
        __syncthreads();
        for (uint32_t s = 0u; s < 4u; s++) {
            uint32_t shift = 24u - s * 8u;
            uint32_t pref = sh_prefix;
            hist[tid] = 0u;
            __syncthreads();
            for (uint32_t v = tid; v < vocab_size; v += 256u) {
                float l = load_elem(Logits, row_off + v, logits_dt) * inv_temp;
                uint32_t ord = cuda_float_to_ord(l);
                if (s == 0u || (ord >> (shift + 8u)) == pref) {
                    atomicAdd(&hist[(ord >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t rem = sh_rem;
                uint32_t chosen = 0u;
                for (int bin = 255; bin >= 0; bin--) {
                    uint32_t c = hist[bin];
                    if (c < rem) {
                        rem -= c;
                    } else {
                        chosen = (uint32_t)bin;
                        sh_last_cnt = c;
                        break;
                    }
                }
                sh_prefix = (pref << 8u) | chosen;
                sh_rem = rem;
            }
            __syncthreads();
        }
        top_k_ord = sh_prefix > 1u ? sh_prefix : 1u;
        uint32_t rem = sh_rem;
        uint32_t last_cnt = sh_last_cnt;
        if (last_cnt > rem && top_k_ord > 1u) {
            if (tid == 0u) sh_tie_v = 0xFFFFFFFFu;
            __syncthreads();
            uint32_t seen = 0u;
            for (uint32_t base = 0u; base < vocab_size; base += 256u) {
                uint32_t v = base + tid;
                uint32_t is_tie = 0u;
                if (v < vocab_size) {
                    float l = load_elem(Logits, row_off + v, logits_dt) * inv_temp;
                    is_tie = (cuda_float_to_ord(l) == top_k_ord) ? 1u : 0u;
                }
                uint32_t ws = warp_incl_sum_u32(is_tie, tid & 31u);
                if ((tid & 31u) == 31u) scan_sum_u[tid >> 5] = ws;
                __syncthreads();
                if (tid < 32u) {
                    uint32_t w = (tid < 8u) ? scan_sum_u[tid] : 0u;
                    uint32_t wi = warp_incl_sum_u32(w, tid);
                    if (tid < 8u) scan_excl_u[tid] = wi - w;
                }
                __syncthreads();
                uint32_t idx = seen + ws + scan_excl_u[tid >> 5];
                if (is_tie != 0u && idx == rem) {
                    sh_tie_v = v;
                }
                uint32_t step_tot = scan_excl_u[7] + scan_sum_u[7];
                __syncthreads();
                if (sh_tie_v != 0xFFFFFFFFu) {
                    top_k_max_v = sh_tie_v;
                    break;
                }
                seen += step_tot;
            }
        }
    }

    uint32_t min_p_ord = 1u;
    if (min_p > 0.0f) {
        uint32_t mo = cuda_float_to_ord(scaled_max + logf(min_p));
        min_p_ord = mo > 1u ? mo : 1u;
    }
    uint32_t base_ord = top_k_ord > min_p_ord ? top_k_ord : min_p_ord;
    uint32_t base_max_v = (base_ord == top_k_ord) ? top_k_max_v : 0xFFFFFFFFu;

    float lsum = 0.0f;
    for (uint32_t v = tid; v < vocab_size; v += 256u) {
        float l = load_elem(Logits, row_off + v, logits_dt) * inv_temp;
        uint32_t ord = cuda_float_to_ord(l);
        if (ord > base_ord || (ord == base_ord && v <= base_max_v)) {
            lsum += expf(l - scaled_max);
        }
    }
    lsum = warp_reduce_sum(lsum);
    if ((tid & 31u) == 0u) scan_sum_f[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32u) {
        float s = (tid < 8u) ? scan_sum_f[tid] : 0.0f;
        s = warp_reduce_sum(s);
        if (tid == 0u) sh_scalar = s;
    }
    __syncthreads();
    float sum_exp = sh_scalar;
    if (sum_exp <= 0.0f || !cuda_isfinite_f32(sum_exp)) {
        if (tid == 0u) OutTokens[b] = max_idx;
        return;
    }

    uint32_t final_ord = base_ord;
    uint32_t final_max_v = base_max_v;
    float kept_sum = sum_exp;
    if (top_p > 0.0f && top_p < 1.0f) {
        float scale_q = (float)(1u << 28) / fmaxf(sum_exp, 1e-12f);
        if (tid == 0u) {
            sh_prefix = 0u;
            sh_rem = 0u;
        }
        __syncthreads();
        for (uint32_t s = 0u; s < 4u; s++) {
            uint32_t shift = 24u - s * 8u;
            uint32_t pref = sh_prefix;
            hist[tid] = 0u;
            __syncthreads();
            for (uint32_t v = tid; v < vocab_size; v += 256u) {
                float l = load_elem(Logits, row_off + v, logits_dt) * inv_temp;
                uint32_t ord = cuda_float_to_ord(l);
                if (ord > base_ord || (ord == base_ord && v <= base_max_v)) {
                    if (s == 0u || (ord >> (shift + 8u)) == pref) {
                        uint32_t q = (uint32_t)(expf(l - scaled_max) * scale_q + 0.5f);
                        atomicAdd(&hist[(ord >> shift) & 0xFFu], q > 1u ? q : 1u);
                    }
                }
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t rem = sh_rem;
                if (s == 0u) {
                    uint32_t tot_q = 0u;
                    for (int bin = 0; bin < 256; bin++) tot_q += hist[bin];
                    uint32_t cq = (uint32_t)ceilf(top_p * (float)tot_q);
                    rem = cq > 1u ? cq : 1u;
                }
                uint32_t chosen = 0u;
                uint32_t last_q = 1u;
                for (int bin = 255; bin >= 0; bin--) {
                    uint32_t qv = hist[bin];
                    if (qv < rem) {
                        rem -= qv;
                    } else {
                        chosen = (uint32_t)bin;
                        last_q = qv;
                        break;
                    }
                }
                sh_prefix = (pref << 8u) | chosen;
                sh_rem = rem;
                sh_last_cnt = last_q;
            }
            __syncthreads();
        }
        uint32_t top_p_ord = sh_prefix > base_ord ? sh_prefix : base_ord;
        if (top_p_ord > base_ord) {
            final_ord = top_p_ord;
            final_max_v = 0xFFFFFFFFu;
        }
        uint32_t rem_q = sh_rem;
        uint32_t last_q = sh_last_cnt;
        if (last_q > rem_q && top_p_ord > 1u) {
            uint32_t lcnt = 0u;
            for (uint32_t v = tid; v < vocab_size; v += 256u) {
                float l = load_elem(Logits, row_off + v, logits_dt) * inv_temp;
                uint32_t ord = cuda_float_to_ord(l);
                if (ord == final_ord && v <= final_max_v) lcnt++;
            }
            for (int off = 16; off > 0; off >>= 1) lcnt += __shfl_down_sync(0xFFFFFFFFu, lcnt, off);
            if ((tid & 31u) == 0u) scan_sum_u[tid >> 5] = lcnt;
            __syncthreads();
            if (tid < 32u) {
                uint32_t w = (tid < 8u) ? scan_sum_u[tid] : 0u;
                for (int off = 4; off > 0; off >>= 1) w += __shfl_down_sync(0xFFFFFFFFu, w, off);
                if (tid == 0u) sh_last_cnt = w;
            }
            __syncthreads();
            uint32_t n_ties = sh_last_cnt;
            if (n_ties > 1u) {
                uint32_t per_q = (last_q / n_ties) > 1u ? (last_q / n_ties) : 1u;
                uint32_t keep_ties = (rem_q + per_q - 1u) / per_q;
                if (keep_ties < 1u) keep_ties = 1u;
                if (keep_ties < n_ties) {
                    if (tid == 0u) sh_tie_v = 0xFFFFFFFFu;
                    __syncthreads();
                    uint32_t seen = 0u;
                    for (uint32_t base = 0u; base < vocab_size; base += 256u) {
                        uint32_t v = base + tid;
                        uint32_t is_tie = 0u;
                        if (v < vocab_size && v <= final_max_v) {
                            float l = load_elem(Logits, row_off + v, logits_dt) * inv_temp;
                            is_tie = (cuda_float_to_ord(l) == final_ord) ? 1u : 0u;
                        }
                        uint32_t ws = warp_incl_sum_u32(is_tie, tid & 31u);
                        if ((tid & 31u) == 31u) scan_sum_u[tid >> 5] = ws;
                        __syncthreads();
                        if (tid < 32u) {
                            uint32_t w = (tid < 8u) ? scan_sum_u[tid] : 0u;
                            uint32_t wi = warp_incl_sum_u32(w, tid);
                            if (tid < 8u) scan_excl_u[tid] = wi - w;
                        }
                        __syncthreads();
                        uint32_t idx = seen + ws + scan_excl_u[tid >> 5];
                        if (is_tie != 0u && idx == keep_ties) sh_tie_v = v;
                        uint32_t step_tot = scan_excl_u[7] + scan_sum_u[7];
                        __syncthreads();
                        if (sh_tie_v != 0xFFFFFFFFu) {
                            final_max_v = sh_tie_v;
                            break;
                        }
                        seen += step_tot;
                    }
                }
            }
        }
        float ks = 0.0f;
        for (uint32_t v = tid; v < vocab_size; v += 256u) {
            float l = load_elem(Logits, row_off + v, logits_dt) * inv_temp;
            uint32_t ord = cuda_float_to_ord(l);
            if (ord > final_ord || (ord == final_ord && v <= final_max_v)) {
                ks += expf(l - scaled_max);
            }
        }
        ks = warp_reduce_sum(ks);
        if ((tid & 31u) == 0u) scan_sum_f[tid >> 5] = ks;
        __syncthreads();
        if (tid < 32u) {
            float s = (tid < 8u) ? scan_sum_f[tid] : 0.0f;
            s = warp_reduce_sum(s);
            if (tid == 0u) sh_scalar = s;
        }
        __syncthreads();
        kept_sum = fmaxf(sh_scalar, 1e-12f);
    }

    float target = splitmix64_f32_cuda(Seeds[b]) * kept_sum;
    if (tid == 0u) sh_picked = max_idx;
    __syncthreads();
    float running = 0.0f;
    for (uint32_t base = 0u; base < vocab_size; base += 256u) {
        uint32_t v = base + tid;
        float pv = 0.0f;
        if (v < vocab_size) {
            float l = load_elem(Logits, row_off + v, logits_dt) * inv_temp;
            uint32_t ord = cuda_float_to_ord(l);
            if (ord > final_ord || (ord == final_ord && v <= final_max_v)) {
                pv = expf(l - scaled_max);
            }
        }
        float ws = warp_incl_sum_f32(pv, tid & 31u);
        if ((tid & 31u) == 31u) scan_sum_f[tid >> 5] = ws;
        __syncthreads();
        if (tid < 32u) {
            float w = (tid < 8u) ? scan_sum_f[tid] : 0.0f;
            float wi = warp_incl_sum_f32(w, tid);
            if (tid < 8u) scan_excl_f[tid] = wi - w;
        }
        __syncthreads();
        float chunk_tot = scan_excl_f[7] + scan_sum_f[7];
        if (running + chunk_tot >= target) {
            float inc = running + ws + scan_excl_f[tid >> 5];
            float prev = inc - pv;
            uint32_t crossed = (pv > 0.0f && prev <= target && inc >= target) ? v : 0xFFFFFFFFu;
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t oc = __shfl_down_sync(0xFFFFFFFFu, crossed, off);
                if (oc < crossed) crossed = oc;
            }
            if ((tid & 31u) == 0u) scan_sum_u[tid >> 5] = crossed;
            __syncthreads();
            if (tid == 0u) {
                uint32_t best = 0xFFFFFFFFu;
                for (uint32_t w = 0u; w < 8u; w++) {
                    if (scan_sum_u[w] < best) best = scan_sum_u[w];
                }
                if (best != 0xFFFFFFFFu) sh_picked = best;
            }
            __syncthreads();
            break;
        }
        __syncthreads();
        running += chunk_tot;
    }
    if (tid == 0u) OutTokens[b] = sh_picked;
}

// ============================================================================
// FlashInfer-Style Split-V + Candidate-Sort / Gumbel-Max Sampling (V >= 8192)
// ============================================================================
#define CUDA_SPLITV_MAX_CAND 2048u

__device__ __forceinline__ float splitmix64_open01_cuda(uint64_t x) {
    float u = splitmix64_f32_cuda(x);
    return fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
}

extern "C" __global__ void sample_splitv_stats_kernel(
    const uint8_t* Logits,
    const float* Temps,
    float* StatsF,
    uint32_t* StatsU,
    uint32_t* RowMeta,
    uint32_t batch_size,
    uint32_t vocab_size,
    uint32_t chunk_size,
    uint32_t num_chunks,
    int logits_dt
) {
    uint32_t c = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (b >= batch_size || c >= num_chunks) return;

    if (c == 0u && tid == 0u) {
        RowMeta[b * 2u] = 0u;
        RowMeta[b * 2u + 1u] = 0u;
    }

    uint32_t row_off = b * vocab_size;
    uint32_t c_start = c * chunk_size;
    uint32_t c_end = min(c_start + chunk_size, vocab_size);
    float temp = Temps[b];
    float inv_temp = (temp > 0.0f) ? (1.0f / fmaxf(temp, 1e-5f)) : 1.0f;
    float neg_inf = __uint_as_float(0xFF800000u);

    float lm = neg_inf;
    uint32_t li = 0u;
    float ls = 0.0f;
    for (uint32_t v = c_start + tid; v < c_end; v += 256u) {
        float x = load_elem(Logits, row_off + v, logits_dt) * inv_temp;
        if (cuda_isfinite_f32(x)) {
            if (x > lm) {
                ls = cuda_isfinite_f32(lm) ? (ls * expf(lm - x) + 1.0f) : 1.0f;
                lm = x;
                li = v;
            } else {
                if (x == lm && v < li) li = v;
                ls += expf(x - lm);
            }
        }
    }

    __shared__ float wm[8];
    __shared__ uint32_t wi[8];
    __shared__ float ws[8];

    float m_cur = lm;
    uint32_t i_cur = li;
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xFFFFFFFFu, m_cur, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, i_cur, off);
        if (om > m_cur || (om == m_cur && oi < i_cur)) {
            m_cur = om;
            i_cur = oi;
        }
    }
    float sg_max = __shfl_sync(0xFFFFFFFFu, m_cur, 0);
    float sg_sum = warp_reduce_sum(cuda_isfinite_f32(lm) ? ls * expf(lm - sg_max) : 0.0f);
    if ((tid & 31u) == 0u) {
        uint32_t sg = tid >> 5;
        wm[sg] = sg_max;
        wi[sg] = i_cur;
        ws[sg] = sg_sum;
    }
    __syncthreads();

    if (tid < 32u) {
        float mv = (tid < 8u) ? wm[tid] : neg_inf;
        uint32_t mi = (tid < 8u) ? wi[tid] : 0u;
        float sv = (tid < 8u) ? ws[tid] : 0.0f;
        float mm = mv;
        uint32_t mii = mi;
        for (int off = 4; off > 0; off >>= 1) {
            float om = __shfl_down_sync(0xFFFFFFFFu, mm, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, mii, off);
            if (om > mm || (om == mm && oi < mii)) {
                mm = om;
                mii = oi;
            }
        }
        float gm = __shfl_sync(0xFFFFFFFFu, mm, 0);
        uint32_t gi = __shfl_sync(0xFFFFFFFFu, mii, 0);
        float gs = warp_reduce_sum(cuda_isfinite_f32(mv) ? sv * expf(mv - gm) : 0.0f);
        if (tid == 0u) {
            uint32_t slot = b * num_chunks + c;
            StatsF[slot * 3u] = gm;
            StatsF[slot * 3u + 1u] = gs;
            StatsF[slot * 3u + 2u] = neg_inf;
            StatsU[slot * 2u] = gi;
            StatsU[slot * 2u + 1u] = gi;
        }
    }
}

extern "C" __global__ void sample_splitv_compact_kernel(
    const uint8_t* Logits,
    const float* Temps,
    const float* MinPs,
    const uint64_t* Seeds,
    float* StatsF,
    uint32_t* StatsU,
    uint32_t* RowMeta,
    float* CandLogits,
    uint32_t* CandIds,
    uint32_t* OutTokens,
    uint32_t batch_size,
    uint32_t vocab_size,
    uint32_t chunk_size,
    uint32_t num_chunks,
    int logits_dt
) {
    uint32_t c = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (b >= batch_size || c >= num_chunks) return;

    float neg_inf = __uint_as_float(0xFF800000u);
    __shared__ float tg_row_max;
    __shared__ uint32_t tg_row_idx;
    __shared__ float tg_row_sum;
    __shared__ float warp_f[8];
    __shared__ float warp_g[8];
    __shared__ uint32_t warp_u[8];

    float cm = neg_inf;
    uint32_t ci = 0u;
    float cs = 0.0f;
    if (tid < num_chunks) {
        uint32_t slot = b * num_chunks + tid;
        cm = StatsF[slot * 3u];
        cs = StatsF[slot * 3u + 1u];
        ci = StatsU[slot * 2u];
    }
    float wm = cm;
    uint32_t wi = ci;
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xFFFFFFFFu, wm, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
        if (om > wm || (om == wm && oi < wi)) {
            wm = om;
            wi = oi;
        }
    }
    float sm_sg = __shfl_sync(0xFFFFFFFFu, wm, 0);
    float ss_sg = warp_reduce_sum(cuda_isfinite_f32(cm) ? cs * expf(cm - sm_sg) : 0.0f);
    if ((tid & 31u) == 0u && tid < 64u) {
        uint32_t sg = tid >> 5;
        warp_f[sg] = sm_sg;
        warp_u[sg] = wi;
        warp_f[sg + 4u] = ss_sg;
    }
    __syncthreads();
    if (tid == 0u) {
        float m0 = warp_f[0]; uint32_t i0 = warp_u[0]; float s0 = warp_f[4];
        if (num_chunks > 32u) {
            float m1 = warp_f[1]; uint32_t i1 = warp_u[1]; float s1 = warp_f[5];
            if (m1 > m0 || (m1 == m0 && i1 < i0)) {
                tg_row_max = m1; tg_row_idx = i1;
                tg_row_sum = s1 + (cuda_isfinite_f32(m0) ? s0 * expf(m0 - m1) : 0.0f);
            } else {
                tg_row_max = m0; tg_row_idx = i0;
                tg_row_sum = s0 + (cuda_isfinite_f32(m1) ? s1 * expf(m1 - m0) : 0.0f);
            }
        } else {
            tg_row_max = m0; tg_row_idx = i0; tg_row_sum = s0;
        }
    }
    __syncthreads();

    float row_max = tg_row_max;
    uint32_t row_idx = tg_row_idx;
    float row_sum = tg_row_sum;
    float temp = Temps[b];
    if (temp <= 0.0f || !cuda_isfinite_f32(row_max) || row_sum <= 0.0f) {
        if (c == 0u && tid == 0u) OutTokens[b] = row_idx;
        return;
    }

    float inv_temp = 1.0f / fmaxf(temp, 1e-5f);
    float p_max = 1.0f / row_sum;
    float min_p = MinPs[b];
    float min_p_thresh = (min_p > 0.0f) ? (min_p * p_max) : 0.0f;
    float compact_p = fmaxf(min_p_thresh, 1e-4f);
    float log_compact = row_max + logf(fmaxf(compact_p * row_sum, 1e-30f));
    float log_minp = (min_p_thresh > 0.0f) ? (row_max + logf(fmaxf(min_p_thresh * row_sum, 1e-30f))) : -1e30f;

    uint64_t seed = Seeds[b];
    uint32_t row_off = b * vocab_size;
    uint32_t c_start = c * chunk_size;
    uint32_t c_end = min(c_start + chunk_size, vocab_size);
    uint32_t cand_base = b * CUDA_SPLITV_MAX_CAND;

    float local_kept = 0.0f;
    float best_g = neg_inf;
    uint32_t best_gi = row_idx;

    for (uint32_t v = c_start + tid; v < c_end; v += 256u) {
        float l = load_elem(Logits, row_off + v, logits_dt) * inv_temp;
        if (cuda_isfinite_f32(l)) {
            if (l >= log_compact) {
                local_kept += expf(l - row_max) * p_max;
                uint32_t dst = atomicAdd(&RowMeta[b * 2u], 1u);
                if (dst < CUDA_SPLITV_MAX_CAND) {
                    CandLogits[cand_base + dst] = l;
                    CandIds[cand_base + dst] = v;
                }
            }
            if (l >= log_minp) {
                float u = splitmix64_open01_cuda(seed ^ ((uint64_t)v * 0x9E3779B97F4A7C15ULL));
                float g = l - logf(-logf(u));
                if (g > best_g || (g == best_g && v < best_gi)) {
                    best_g = g;
                    best_gi = v;
                }
            }
        }
    }

    float sg_kept = warp_reduce_sum(local_kept);
    float mg = best_g;
    uint32_t mgi = best_gi;
    for (int off = 16; off > 0; off >>= 1) {
        float og = __shfl_down_sync(0xFFFFFFFFu, mg, off);
        uint32_t ogi = __shfl_down_sync(0xFFFFFFFFu, mgi, off);
        if (og > mg || (og == mg && ogi < mgi)) {
            mg = og;
            mgi = ogi;
        }
    }
    if ((tid & 31u) == 0u) {
        uint32_t sg = tid >> 5;
        warp_f[sg] = sg_kept;
        warp_g[sg] = mg;
        warp_u[sg] = mgi;
    }
    __syncthreads();
    if (tid < 32u) {
        float kv = (tid < 8u) ? warp_f[tid] : 0.0f;
        float tot_kept = warp_reduce_sum(kv);
        float gv = (tid < 8u) ? warp_g[tid] : neg_inf;
        uint32_t gi = (tid < 8u) ? warp_u[tid] : row_idx;
        for (int off = 4; off > 0; off >>= 1) {
            float og = __shfl_down_sync(0xFFFFFFFFu, gv, off);
            uint32_t ogi = __shfl_down_sync(0xFFFFFFFFu, gi, off);
            if (og > gv || (og == gv && ogi < gi)) {
                gv = og;
                gi = ogi;
            }
        }
        if (tid == 0u) {
            uint32_t slot = b * num_chunks + c;
            StatsF[slot * 3u + 2u] = gv;
            StatsU[slot * 2u + 1u] = gi;
            if (tot_kept > 0.0f) {
                atomicAdd(reinterpret_cast<float*>(&RowMeta[b * 2u + 1u]), tot_kept);
            }
        }
    }
}

extern "C" __global__ void sample_splitv_finalize_kernel(
    const float* Temps,
    const uint32_t* TopKs,
    const float* TopPs,
    const float* MinPs,
    const uint64_t* Seeds,
    const float* StatsF,
    const uint32_t* StatsU,
    const uint32_t* RowMeta,
    const float* CandLogits,
    const uint32_t* CandIds,
    uint32_t* OutTokens,
    uint32_t batch_size,
    uint32_t vocab_size,
    uint32_t num_chunks
) {
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (b >= batch_size) return;

    float neg_inf = __uint_as_float(0xFF800000u);
    __shared__ float cand_l[CUDA_SPLITV_MAX_CAND];
    __shared__ uint32_t cand_i[CUDA_SPLITV_MAX_CAND];
    __shared__ float wf[8];
    __shared__ uint32_t wu[8];
    __shared__ float scan_sum[8];
    __shared__ float scan_excl[8];
    __shared__ float tg_rmax;
    __shared__ float tg_rsum;
    __shared__ uint32_t tg_ridx;
    __shared__ uint32_t tg_cut;

    float cm = neg_inf;
    uint32_t ci = 0u;
    float cs = 0.0f;
    float cg = neg_inf;
    uint32_t cgi = 0u;
    if (tid < num_chunks) {
        uint32_t slot = b * num_chunks + tid;
        cm = StatsF[slot * 3u];
        cs = StatsF[slot * 3u + 1u];
        cg = StatsF[slot * 3u + 2u];
        ci = StatsU[slot * 2u];
        cgi = StatsU[slot * 2u + 1u];
    }
    float wm = cm;
    uint32_t wi = ci;
    float wg = cg;
    uint32_t wgi = cgi;
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xFFFFFFFFu, wm, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
        if (om > wm || (om == wm && oi < wi)) {
            wm = om; wi = oi;
        }
        float og = __shfl_down_sync(0xFFFFFFFFu, wg, off);
        uint32_t ogi = __shfl_down_sync(0xFFFFFFFFu, wgi, off);
        if (og > wg || (og == wg && ogi < wgi)) {
            wg = og; wgi = ogi;
        }
    }
    float sm_sg = __shfl_sync(0xFFFFFFFFu, wm, 0);
    float ss_sg = warp_reduce_sum(cuda_isfinite_f32(cm) ? cs * expf(cm - sm_sg) : 0.0f);
    if ((tid & 31u) == 0u && tid < 64u) {
        uint32_t sg = tid >> 5;
        wf[sg] = sm_sg;
        wu[sg] = wi;
        wf[sg + 2u] = ss_sg;
        wf[sg + 4u] = wg;
        wu[sg + 4u] = wgi;
    }
    __syncthreads();
    if (tid == 0u) {
        float m0 = wf[0]; uint32_t i0 = wu[0]; float s0 = wf[2];
        if (num_chunks > 32u) {
            float m1 = wf[1]; uint32_t i1 = wu[1]; float s1 = wf[3];
            if (m1 > m0 || (m1 == m0 && i1 < i0)) {
                tg_rmax = m1; tg_ridx = i1;
                tg_rsum = s1 + (cuda_isfinite_f32(m0) ? s0 * expf(m0 - m1) : 0.0f);
            } else {
                tg_rmax = m0; tg_ridx = i0;
                tg_rsum = s0 + (cuda_isfinite_f32(m1) ? s1 * expf(m1 - m0) : 0.0f);
            }
        } else {
            tg_rmax = m0; tg_ridx = i0; tg_rsum = s0;
        }
    }
    __syncthreads();

    float row_max = tg_rmax;
    uint32_t row_idx = tg_ridx;
    float row_sum = tg_rsum;
    float temp = Temps[b];
    if (temp <= 0.0f || !cuda_isfinite_f32(row_max) || row_sum <= 0.0f) {
        return;
    }

    uint32_t top_k = TopKs[b];
    float top_p = TopPs[b];
    float min_p = MinPs[b];
    uint32_t cnt = RowMeta[b * 2u];
    float kept_prob = __uint_as_float(RowMeta[b * 2u + 1u]);

    bool cand_complete = (cnt > 0u && cnt <= CUDA_SPLITV_MAX_CAND)
        && (top_p <= 0.0f || top_p >= 1.0f || kept_prob >= top_p)
        && (top_k == 0u || top_k >= vocab_size || cnt >= top_k);

    if (!cand_complete) {
        if (tid == 0u) {
            float gbest = wf[4];
            uint32_t gidx = wu[4];
            if (num_chunks > 32u && (wf[5] > gbest || (wf[5] == gbest && wu[5] < gidx))) {
                gbest = wf[5];
                gidx = wu[5];
            }
            OutTokens[b] = cuda_isfinite_f32(gbest) ? gidx : row_idx;
        }
        return;
    }

    uint32_t n_pad = 256u;
    while (n_pad < cnt) n_pad <<= 1u;
    uint32_t cand_base = b * CUDA_SPLITV_MAX_CAND;
    for (uint32_t i = tid; i < n_pad; i += 256u) {
        if (i < cnt) {
            cand_l[i] = CandLogits[cand_base + i];
            cand_i[i] = CandIds[cand_base + i];
        } else {
            cand_l[i] = neg_inf;
            cand_i[i] = 0xFFFFFFFFu;
        }
    }
    __syncthreads();

    for (uint32_t k = 2u; k <= n_pad; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint32_t i = tid; i < n_pad; i += 256u) {
                uint32_t ixj = i ^ j;
                if (ixj > i) {
                    float la = cand_l[i];
                    uint32_t ia = cand_i[i];
                    float lb = cand_l[ixj];
                    uint32_t ib = cand_i[ixj];
                    bool gt = (la > lb) || (la == lb && ia < ib);
                    bool dir_desc = ((i & k) == 0u);
                    if (dir_desc ? !gt : gt) {
                        cand_l[i] = lb; cand_i[i] = ib;
                        cand_l[ixj] = la; cand_i[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    uint32_t keep = (top_k > 0u && top_k < cnt) ? top_k : cnt;
    float m0 = cand_l[0];
    float ksum = 0.0f;
    for (uint32_t i = tid; i < keep; i += 256u) {
        float w = expf(cand_l[i] - m0);
        cand_l[i] = w;
        ksum += w;
    }
    ksum = warp_reduce_sum(ksum);
    if ((tid & 31u) == 0u) scan_sum[tid >> 5] = ksum;
    __syncthreads();
    if (tid == 0u) {
        float s = 0.0f;
        for (uint32_t w = 0u; w < 8u; w++) s += scan_sum[w];
        float denom = (top_k > 0u && top_k < vocab_size) ? s : row_sum;
        tg_rsum = fmaxf(denom, 1e-12f);
        tg_cut = keep;
    }
    __syncthreads();

    float denom = tg_rsum;
    float p_thresh = (min_p > 0.0f) ? (min_p / denom) : 0.0f;
    if (min_p > 0.0f || (top_p > 0.0f && top_p < 1.0f)) {
        if (tid == 0u) tg_cut = keep;
        __syncthreads();
        if (min_p > 0.0f) {
            uint32_t first_drop = keep;
            for (uint32_t i = tid; i < keep; i += 256u) {
                float pi = cand_l[i] / denom;
                if (pi < p_thresh) {
                    uint32_t clamped = max(i, 1u);
                    if (clamped < first_drop) first_drop = clamped;
                    break;
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t od = __shfl_down_sync(0xFFFFFFFFu, first_drop, off);
                if (od < first_drop) first_drop = od;
            }
            if ((tid & 31u) == 0u) wu[tid >> 5] = first_drop;
            __syncthreads();
            if (tid == 0u) {
                uint32_t mn = keep;
                for (uint32_t w = 0u; w < 8u; w++) {
                    if (wu[w] < mn) mn = wu[w];
                }
                tg_cut = mn;
            }
            __syncthreads();
            keep = tg_cut;
        }
        if (top_p > 0.0f && top_p < 1.0f) {
            float running_p = 0.0f;
            uint32_t cut_p = keep;
            for (uint32_t base = 0u; base < keep; base += 256u) {
                uint32_t i = base + tid;
                float pi = (i < keep) ? (cand_l[i] / denom) : 0.0f;
                float ws = warp_incl_sum_f32(pi, tid & 31u);
                if ((tid & 31u) == 31u) scan_sum[tid >> 5] = ws;
                __syncthreads();
                if (tid < 32u) {
                    float w = (tid < 8u) ? scan_sum[tid] : 0.0f;
                    float wi = warp_incl_sum_f32(w, tid);
                    if (tid < 8u) scan_excl[tid] = wi - w;
                }
                __syncthreads();
                float inc = running_p + ws + scan_excl[tid >> 5];
                uint32_t hit = (i < keep && inc >= top_p) ? (i + 1u) : keep;
                for (int off = 16; off > 0; off >>= 1) {
                    uint32_t oh = __shfl_down_sync(0xFFFFFFFFu, hit, off);
                    if (oh < hit) hit = oh;
                }
                if ((tid & 31u) == 0u) wu[tid >> 5] = hit;
                __syncthreads();
                if (tid == 0u) {
                    uint32_t mn = keep;
                    for (uint32_t w = 0u; w < 8u; w++) {
                        if (wu[w] < mn) mn = wu[w];
                    }
                    tg_cut = mn;
                }
                __syncthreads();
                cut_p = tg_cut;
                running_p += scan_excl[7] + scan_sum[7];
                if (cut_p < keep || running_p >= top_p) break;
            }
            keep = max(cut_p, 1u);
        }
    }

    float kept_sum_w = 0.0f;
    for (uint32_t i = tid; i < keep; i += 256u) kept_sum_w += cand_l[i];
    kept_sum_w = warp_reduce_sum(kept_sum_w);
    if ((tid & 31u) == 0u) scan_sum[tid >> 5] = kept_sum_w;
    __syncthreads();
    if (tid == 0u) {
        float s = 0.0f;
        for (uint32_t w = 0u; w < 8u; w++) s += scan_sum[w];
        tg_rsum = fmaxf(s, 1e-12f);
        wu[0] = cand_i[0];
    }
    __syncthreads();

    float target = splitmix64_f32_cuda(Seeds[b]) * tg_rsum;
    float running = 0.0f;
    uint32_t picked = wu[0];
    for (uint32_t base = 0u; base < keep; base += 256u) {
        uint32_t i = base + tid;
        float wv = (i < keep) ? cand_l[i] : 0.0f;
        float ws = warp_incl_sum_f32(wv, tid & 31u);
        if ((tid & 31u) == 31u) scan_sum[tid >> 5] = ws;
        __syncthreads();
        if (tid < 32u) {
            float w = (tid < 8u) ? scan_sum[tid] : 0.0f;
            float wi = warp_incl_sum_f32(w, tid);
            if (tid < 8u) scan_excl[tid] = wi - w;
        }
        __syncthreads();
        float ctot = scan_excl[7] + scan_sum[7];
        if (running + ctot >= target) {
            float inc = running + ws + scan_excl[tid >> 5];
            float prev = inc - wv;
            uint32_t crossed = (wv > 0.0f && prev <= target && inc >= target) ? i : 0xFFFFFFFFu;
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t oc = __shfl_down_sync(0xFFFFFFFFu, crossed, off);
                if (oc < crossed) crossed = oc;
            }
            if ((tid & 31u) == 0u) wu[tid >> 5] = crossed;
            __syncthreads();
            if (tid == 0u) {
                uint32_t mn = 0xFFFFFFFFu;
                for (uint32_t w = 0u; w < 8u; w++) {
                    if (wu[w] < mn) mn = wu[w];
                }
                OutTokens[b] = (mn != 0xFFFFFFFFu) ? cand_i[mn] : cand_i[0];
            }
            return;
        }
        __syncthreads();
        running += ctot;
    }
    if (tid == 0u) OutTokens[b] = picked;
}
