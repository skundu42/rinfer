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
    uint32_t base = r * hidden;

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
    uint32_t base = r * hidden;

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
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];
    uint32_t tid = threadIdx.x;
    size_t base = (size_t)r * cols;
    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        float v = load_elem(Logits, base + c, logits_dt);
        if (v > best_v) { best_v = v; best_i = c; }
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
