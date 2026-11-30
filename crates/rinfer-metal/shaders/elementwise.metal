#include "common.h"

struct NormParams {
    uint rows;
    uint hidden;
    float eps;
    float offset;
    int x_dtype;
    int r_dtype;
    int w_dtype;
    int b_dtype;
    int out_dtype;
    uint has_weight;
    uint has_bias;
};

// Grid: (rows, 1, 1), Threadgroup: (256, 1, 1)
kernel void rmsnorm_kernel(
    device const uchar* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* Out [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    threadgroup float shared[32];
    uint base = tgid * p.hidden;

    float ss = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256) {
        float v = load_elem(X, base + i, p.x_dtype);
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) shared[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared[0];

    for (uint i = tid; i < p.hidden; i += 256) {
        float x = load_elem(X, base + i, p.x_dtype);
        float w = load_elem(W, i, p.w_dtype) + p.offset;
        store_elem(Out, base + i, p.out_dtype, x * inv_rms * w);
    }
}

kernel void add_rmsnorm_kernel(
    device uchar* X [[buffer(0)]],
    device const uchar* R [[buffer(1)]],
    device const uchar* W [[buffer(2)]],
    device uchar* NormOut [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    threadgroup float shared[32];
    uint base = tgid * p.hidden;

    float ss = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256) {
        float v = load_elem(X, base + i, p.x_dtype) + load_elem(R, base + i, p.r_dtype);
        store_elem(X, base + i, p.x_dtype, v);
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) shared[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared[0];

    for (uint i = tid; i < p.hidden; i += 256) {
        float x = load_elem(X, base + i, p.x_dtype);
        float w = load_elem(W, i, p.w_dtype) + p.offset;
        store_elem(NormOut, base + i, p.out_dtype, x * inv_rms * w);
    }
}

kernel void rmsnorm_f16_kernel(
    device const half4* X4 [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device half4* Out4 [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    threadgroup float shared[32];
    uint hidden4 = p.hidden >> 2;
    uint base4 = tgid * hidden4;
    float ss = 0.0f;

    if (hidden4 <= 1024u) {
        float4 cached[4];
        for (uint u = 0u; u < 4u; u++) {
            uint i4 = tid + u * 256u;
            if (i4 < hidden4) {
                float4 v = float4(X4[base4 + i4]);
                cached[u] = v;
                ss += dot(v, v);
            } else {
                cached[u] = float4(0.0f);
            }
        }
        ss = simd_sum(ss);
        if ((tid & 31u) == 0u) shared[tid >> 5] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float v = simd_sum((tid < 8u) ? shared[tid] : 0.0f);
            if (tid == 0u) shared[0] = rsqrt(v / float(p.hidden) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = shared[0];
        bool w_f32 = (p.w_dtype == DTYPE_F32);
        device const float4* wf4 = reinterpret_cast<device const float4*>(W);
        device const half4* wh4 = reinterpret_cast<device const half4*>(W);
        for (uint u = 0u; u < 4u; u++) {
            uint i4 = tid + u * 256u;
            if (i4 < hidden4) {
                float4 w = (w_f32 ? wf4[i4] : float4(wh4[i4])) + p.offset;
                Out4[base4 + i4] = half4(cached[u] * inv_rms * w);
            }
        }
    } else {
        for (uint i4 = tid; i4 < hidden4; i4 += 256u) {
            float4 v = float4(X4[base4 + i4]);
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if ((tid & 31u) == 0u) shared[tid >> 5] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float v = simd_sum((tid < 8u) ? shared[tid] : 0.0f);
            if (tid == 0u) shared[0] = rsqrt(v / float(p.hidden) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = shared[0];
        bool w_f32 = (p.w_dtype == DTYPE_F32);
        device const float4* wf4 = reinterpret_cast<device const float4*>(W);
        device const half4* wh4 = reinterpret_cast<device const half4*>(W);
        for (uint i4 = tid; i4 < hidden4; i4 += 256u) {
            float4 v = float4(X4[base4 + i4]);
            float4 w = (w_f32 ? wf4[i4] : float4(wh4[i4])) + p.offset;
            Out4[base4 + i4] = half4(v * inv_rms * w);
        }
    }
}

kernel void add_rmsnorm_f16_kernel(
    device half4* X4 [[buffer(0)]],
    device const half4* R4 [[buffer(1)]],
    device const uchar* W [[buffer(2)]],
    device half4* NormOut4 [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    threadgroup float shared[32];
    uint hidden4 = p.hidden >> 2;
    uint base4 = tgid * hidden4;
    float ss = 0.0f;

    if (hidden4 <= 1024u) {
        float4 cached[4];
        for (uint u = 0u; u < 4u; u++) {
            uint i4 = tid + u * 256u;
            if (i4 < hidden4) {
                float4 v = float4(X4[base4 + i4]) + float4(R4[base4 + i4]);
                X4[base4 + i4] = half4(v);
                cached[u] = v;
                ss += dot(v, v);
            } else {
                cached[u] = float4(0.0f);
            }
        }
        ss = simd_sum(ss);
        if ((tid & 31u) == 0u) shared[tid >> 5] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float v = simd_sum((tid < 8u) ? shared[tid] : 0.0f);
            if (tid == 0u) shared[0] = rsqrt(v / float(p.hidden) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = shared[0];
        bool w_f32 = (p.w_dtype == DTYPE_F32);
        device const float4* wf4 = reinterpret_cast<device const float4*>(W);
        device const half4* wh4 = reinterpret_cast<device const half4*>(W);
        for (uint u = 0u; u < 4u; u++) {
            uint i4 = tid + u * 256u;
            if (i4 < hidden4) {
                float4 w = (w_f32 ? wf4[i4] : float4(wh4[i4])) + p.offset;
                NormOut4[base4 + i4] = half4(cached[u] * inv_rms * w);
            }
        }
    } else {
        for (uint i4 = tid; i4 < hidden4; i4 += 256u) {
            float4 v = float4(X4[base4 + i4]) + float4(R4[base4 + i4]);
            X4[base4 + i4] = half4(v);
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if ((tid & 31u) == 0u) shared[tid >> 5] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float v = simd_sum((tid < 8u) ? shared[tid] : 0.0f);
            if (tid == 0u) shared[0] = rsqrt(v / float(p.hidden) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = shared[0];
        bool w_f32 = (p.w_dtype == DTYPE_F32);
        device const float4* wf4 = reinterpret_cast<device const float4*>(W);
        device const half4* wh4 = reinterpret_cast<device const half4*>(W);
        for (uint i4 = tid; i4 < hidden4; i4 += 256u) {
            float4 v = float4(X4[base4 + i4]);
            float4 w = (w_f32 ? wf4[i4] : float4(wh4[i4])) + p.offset;
            NormOut4[base4 + i4] = half4(v * inv_rms * w);
        }
    }
}

kernel void rmsnorm_bf16_kernel(
    device const bfloat4* X4 [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device bfloat4* Out4 [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    threadgroup float shared[32];
    uint hidden4 = p.hidden >> 2;
    uint base4 = tgid * hidden4;
    float ss = 0.0f;

    if (hidden4 <= 1024u) {
        float4 cached[4];
        for (uint u = 0u; u < 4u; u++) {
            uint i4 = tid + u * 256u;
            if (i4 < hidden4) {
                float4 v = float4(X4[base4 + i4]);
                cached[u] = v;
                ss += dot(v, v);
            } else {
                cached[u] = float4(0.0f);
            }
        }
        ss = simd_sum(ss);
        if ((tid & 31u) == 0u) shared[tid >> 5] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float v = simd_sum((tid < 8u) ? shared[tid] : 0.0f);
            if (tid == 0u) shared[0] = rsqrt(v / float(p.hidden) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = shared[0];
        bool w_f32 = (p.w_dtype == DTYPE_F32);
        device const float4* wf4 = reinterpret_cast<device const float4*>(W);
        device const bfloat4* wb4 = reinterpret_cast<device const bfloat4*>(W);
        for (uint u = 0u; u < 4u; u++) {
            uint i4 = tid + u * 256u;
            if (i4 < hidden4) {
                float4 w = (w_f32 ? wf4[i4] : float4(wb4[i4])) + p.offset;
                Out4[base4 + i4] = bfloat4(cached[u] * inv_rms * w);
            }
        }
    } else {
        for (uint i4 = tid; i4 < hidden4; i4 += 256u) {
            float4 v = float4(X4[base4 + i4]);
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if ((tid & 31u) == 0u) shared[tid >> 5] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float v = simd_sum((tid < 8u) ? shared[tid] : 0.0f);
            if (tid == 0u) shared[0] = rsqrt(v / float(p.hidden) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = shared[0];
        bool w_f32 = (p.w_dtype == DTYPE_F32);
        device const float4* wf4 = reinterpret_cast<device const float4*>(W);
        device const bfloat4* wb4 = reinterpret_cast<device const bfloat4*>(W);
        for (uint i4 = tid; i4 < hidden4; i4 += 256u) {
            float4 v = float4(X4[base4 + i4]);
            float4 w = (w_f32 ? wf4[i4] : float4(wb4[i4])) + p.offset;
            Out4[base4 + i4] = bfloat4(v * inv_rms * w);
        }
    }
}

kernel void add_rmsnorm_bf16_kernel(
    device bfloat4* X4 [[buffer(0)]],
    device const bfloat4* R4 [[buffer(1)]],
    device const uchar* W [[buffer(2)]],
    device bfloat4* NormOut4 [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    threadgroup float shared[32];
    uint hidden4 = p.hidden >> 2;
    uint base4 = tgid * hidden4;
    float ss = 0.0f;

    if (hidden4 <= 1024u) {
        float4 cached[4];
        for (uint u = 0u; u < 4u; u++) {
            uint i4 = tid + u * 256u;
            if (i4 < hidden4) {
                float4 v = float4(X4[base4 + i4]) + float4(R4[base4 + i4]);
                bfloat4 bv = bfloat4(v);
                X4[base4 + i4] = bv;
                cached[u] = float4(bv);
                ss += dot(v, v);
            } else {
                cached[u] = float4(0.0f);
            }
        }
        ss = simd_sum(ss);
        if ((tid & 31u) == 0u) shared[tid >> 5] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float v = simd_sum((tid < 8u) ? shared[tid] : 0.0f);
            if (tid == 0u) shared[0] = rsqrt(v / float(p.hidden) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = shared[0];
        bool w_f32 = (p.w_dtype == DTYPE_F32);
        device const float4* wf4 = reinterpret_cast<device const float4*>(W);
        device const bfloat4* wb4 = reinterpret_cast<device const bfloat4*>(W);
        for (uint u = 0u; u < 4u; u++) {
            uint i4 = tid + u * 256u;
            if (i4 < hidden4) {
                float4 w = (w_f32 ? wf4[i4] : float4(wb4[i4])) + p.offset;
                NormOut4[base4 + i4] = bfloat4(cached[u] * inv_rms * w);
            }
        }
    } else {
        for (uint i4 = tid; i4 < hidden4; i4 += 256u) {
            float4 v = float4(X4[base4 + i4]) + float4(R4[base4 + i4]);
            X4[base4 + i4] = bfloat4(v);
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if ((tid & 31u) == 0u) shared[tid >> 5] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float v = simd_sum((tid < 8u) ? shared[tid] : 0.0f);
            if (tid == 0u) shared[0] = rsqrt(v / float(p.hidden) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = shared[0];
        bool w_f32 = (p.w_dtype == DTYPE_F32);
        device const float4* wf4 = reinterpret_cast<device const float4*>(W);
        device const bfloat4* wb4 = reinterpret_cast<device const bfloat4*>(W);
        for (uint i4 = tid; i4 < hidden4; i4 += 256u) {
            float4 v = float4(X4[base4 + i4]);
            float4 w = (w_f32 ? wf4[i4] : float4(wb4[i4])) + p.offset;
            NormOut4[base4 + i4] = bfloat4(v * inv_rms * w);
        }
    }
}

kernel void layer_norm_kernel(
    device const uchar* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const uchar* B [[buffer(2)]],
    device uchar* Out [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    threadgroup float shared_sum[32];
    threadgroup float shared_sq[32];
    uint base = tgid * p.hidden;

    float s = 0.0f;
    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256) {
        float v = load_elem(X, base + i, p.x_dtype);
        s += v;
        sq += v * v;
    }
    s = simd_sum(s);
    sq = simd_sum(sq);
    if ((tid & 31u) == 0u) {
        shared_sum[tid >> 5] = s;
        shared_sq[tid >> 5] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float ts = simd_sum((tid < 8u) ? shared_sum[tid] : 0.0f);
        float tsq = simd_sum((tid < 8u) ? shared_sq[tid] : 0.0f);
        if (tid == 0u) {
            float mean = ts / float(p.hidden);
            float var = max(tsq / float(p.hidden) - mean * mean, 0.0f);
            shared_sum[0] = mean;
            shared_sq[0] = rsqrt(var + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = shared_sum[0];
    float inv = shared_sq[0];

    for (uint i = tid; i < p.hidden; i += 256) {
        float v = (load_elem(X, base + i, p.x_dtype) - mean) * inv;
        if (p.has_weight) v *= load_elem(W, i, p.w_dtype);
        if (p.has_bias) v += load_elem(B, i, p.b_dtype);
        store_elem(Out, base + i, p.out_dtype, v);
    }
}

struct GroupNormParams {
    uint batch;
    uint channels;
    uint num_groups;
    uint hw;
    float eps;
    int x_dtype;
    int w_dtype;
    int b_dtype;
    int out_dtype;
    uint has_weight;
    uint has_bias;
};

// Grid: (batch * num_groups, 1, 1), Threadgroup: (256, 1, 1)
kernel void group_norm_kernel(
    device const uchar* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const uchar* B [[buffer(2)]],
    device uchar* Out [[buffer(3)]],
    constant GroupNormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint bi = tgid / p.num_groups;
    uint gi = tgid % p.num_groups;
    if (bi >= p.batch) return;

    uint c_per_g = p.channels / p.num_groups;
    uint c_start = gi * c_per_g;
    uint group_elems = c_per_g * p.hw;
    uint x_base = (bi * p.channels + c_start) * p.hw;

    threadgroup float shared_s[32];
    threadgroup float shared_sq[32];

    float s = 0.0f;
    float sq = 0.0f;
    for (uint i = tid; i < group_elems; i += 256) {
        float v = load_elem(X, x_base + i, p.x_dtype);
        s += v;
        sq += v * v;
    }
    s = simd_sum(s);
    sq = simd_sum(sq);
    if ((tid & 31u) == 0u) {
        shared_s[tid >> 5] = s;
        shared_sq[tid >> 5] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float ts = simd_sum((tid < 8u) ? shared_s[tid] : 0.0f);
        float tsq = simd_sum((tid < 8u) ? shared_sq[tid] : 0.0f);
        if (tid == 0u) {
            float mean = ts / float(group_elems);
            float var = max(tsq / float(group_elems) - mean * mean, 0.0f);
            shared_s[0] = mean;
            shared_sq[0] = rsqrt(var + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = shared_s[0];
    float inv = shared_sq[0];

    for (uint i = tid; i < group_elems; i += 256) {
        uint ch = c_start + (i / p.hw);
        float v = (load_elem(X, x_base + i, p.x_dtype) - mean) * inv;
        if (p.has_weight) v *= load_elem(W, ch, p.w_dtype);
        if (p.has_bias) v += load_elem(B, ch, p.b_dtype);
        store_elem(Out, x_base + i, p.out_dtype, v);
    }
}

struct AdaLnParams {
    uint rows;
    uint hidden;
    float eps;
    int x_dtype;
    int sh_dtype;
    int sc_dtype;
    int out_dtype;
};

kernel void ada_ln_zero_kernel(
    device const uchar* X [[buffer(0)]],
    device const uchar* Shift [[buffer(1)]],
    device const uchar* Scale [[buffer(2)]],
    device uchar* Out [[buffer(3)]],
    constant AdaLnParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    threadgroup float shared_s[32];
    threadgroup float shared_sq[32];
    uint base = tgid * p.hidden;

    float s = 0.0f;
    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256) {
        float v = load_elem(X, base + i, p.x_dtype);
        s += v;
        sq += v * v;
    }
    s = simd_sum(s);
    sq = simd_sum(sq);
    if ((tid & 31u) == 0u) {
        shared_s[tid >> 5] = s;
        shared_sq[tid >> 5] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float ts = simd_sum((tid < 8u) ? shared_s[tid] : 0.0f);
        float tsq = simd_sum((tid < 8u) ? shared_sq[tid] : 0.0f);
        if (tid == 0u) {
            float mean = ts / float(p.hidden);
            float var = max(tsq / float(p.hidden) - mean * mean, 0.0f);
            shared_s[0] = mean;
            shared_sq[0] = rsqrt(var + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = shared_s[0];
    float inv = shared_sq[0];

    for (uint i = tid; i < p.hidden; i += 256) {
        float n = (load_elem(X, base + i, p.x_dtype) - mean) * inv;
        float sc = load_elem(Scale, i, p.sc_dtype);
        float sh = load_elem(Shift, i, p.sh_dtype);
        store_elem(Out, base + i, p.out_dtype, n * (1.0f + sc) + sh);
    }
}

struct RopeParams {
    uint num_tokens;
    uint num_heads;
    uint head_dim;
    uint rotary_dim;
    float theta;
    float eps;
    uint style;       // 0 = NeoX, 1 = GptJ
    uint has_norm;
    int x_dtype;
    int norm_dtype;
    int pos_dtype;
    // Scaling
    uint scaling_kind; // 0=None, 1=Linear, 2=Llama3, 3=YaRN
    float factor;
    float low_freq_factor;
    float high_freq_factor;
    float orig_max_pos;
    float beta_fast;
    float beta_slow;
    float attn_factor;
    // MRope
    uint sec0;
    uint sec1;
    uint sec2;
    uint interleaved;
};

inline void compute_inv_freq(uint p_idx, constant RopeParams& p, thread float& inv_freq, thread float& mscale) {
    float base_f = 1.0f / pow(p.theta, float(2 * p_idx) / float(p.rotary_dim));
    mscale = 1.0f;
    if (p.scaling_kind == 1u) {
        inv_freq = base_f / p.factor;
    } else if (p.scaling_kind == 2u) {
        float wavelen = 6.28318530718f / base_f;
        float high_w = p.orig_max_pos / p.high_freq_factor;
        float low_w = p.orig_max_pos / p.low_freq_factor;
        if (wavelen < high_w) inv_freq = base_f;
        else if (wavelen > low_w) inv_freq = base_f / p.factor;
        else {
            float sm = (p.orig_max_pos / wavelen - p.low_freq_factor) / (p.high_freq_factor - p.low_freq_factor);
            inv_freq = (1.0f - sm) * base_f / p.factor + sm * base_f;
        }
    } else if (p.scaling_kind == 3u) {
        float low = floor(max(0.0f, float(p.rotary_dim) * log(p.orig_max_pos / (p.beta_fast * 6.28318530718f)) / (2.0f * log(p.theta))));
        float high = ceil(min(float(p.rotary_dim - 1), float(p.rotary_dim) * log(p.orig_max_pos / (p.beta_slow * 6.28318530718f)) / (2.0f * log(p.theta))));
        float ramp = (abs(high - low) < 1e-6f) ? 0.0f : clamp((float(p_idx) - low) / (high - low), 0.0f, 1.0f);
        inv_freq = base_f * ((1.0f - ramp) / p.factor + ramp);
        mscale = p.attn_factor;
    } else {
        inv_freq = base_f;
    }
}

inline int read_pos_i32(device const uchar* pos, uint idx, int pos_dtype) {
    if (pos_dtype == DTYPE_I32 || pos_dtype == DTYPE_U32) {
        return reinterpret_cast<device const int*>(pos)[idx];
    }
    return int(reinterpret_cast<device const long*>(pos)[idx]);
}

// 1 threadgroup (32 lanes) per (token, head). Grid: (num_heads, num_tokens, 1)
kernel void qk_norm_rope_kernel(
    device uchar* X [[buffer(0)]],
    device const uchar* norm_w [[buffer(1)]],
    device const uchar* positions [[buffer(2)]],
    constant RopeParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint tok = tgid.y;
    if (h >= p.num_heads || tok >= p.num_tokens) return;

    uint base = (tok * p.num_heads + h) * p.head_dim;
    float pos = float(read_pos_i32(positions, tok, p.pos_dtype));

    threadgroup float vals[256];
    float ss = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32) {
        float v = load_elem(X, base + d, p.x_dtype);
        vals[d] = v;
        ss += v * v;
    }
    if (p.has_norm) {
        ss = simd_sum(ss);
        float inv = rsqrt(ss / float(p.head_dim) + p.eps);
        for (uint d = lane; d < p.head_dim; d += 32) {
            vals[d] = vals[d] * inv * load_elem(norm_w, d, p.norm_dtype);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = p.rotary_dim >> 1;
    for (uint pr = lane; pr < half_rot; pr += 32) {
        float inv_f, mscale;
        compute_inv_freq(pr, p, inv_f, mscale);
        float angle = pos * inv_f;
        float s = sin(angle);
        float c = cos(angle);
        uint i0 = (p.style == 0u) ? pr : (2 * pr);
        uint i1 = (p.style == 0u) ? (pr + half_rot) : (2 * pr + 1);
        float x0 = vals[i0];
        float x1 = vals[i1];
        vals[i0] = (x0 * c - x1 * s) * mscale;
        vals[i1] = (x0 * s + x1 * c) * mscale;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = lane; d < p.head_dim; d += 32) {
        store_elem(X, base + d, p.x_dtype, vals[d]);
    }
}

struct FusedQkvCacheParams {
    uint num_tokens;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint block_size;
    uint has_q_norm;
    uint has_k_norm;
    float temp_scale;
    float floor_scale;
    float k_inv_scale;
    float v_inv_scale;
    int qkv_dtype;
    int q_out_dtype;
    int cache_dtype;
    int q_norm_dtype;
    int k_norm_dtype;
    int pos_dtype;
};

// Grid: (num_q_heads + 2 * num_kv_heads, num_tokens, 1), TG: (32, 1, 1)
kernel void fused_qkv_norm_rope_cache_kernel(
    device const uchar* Qkv [[buffer(0)]],
    device const uchar* q_norm_w [[buffer(1)]],
    device const uchar* k_norm_w [[buffer(2)]],
    device const uchar* positions [[buffer(3)]],
    device const int* slot_mapping [[buffer(4)]],
    device uchar* Q_out [[buffer(5)]],
    device uchar* k_cache [[buffer(6)]],
    device uchar* v_cache [[buffer(7)]],
    constant RopeParams& rp [[buffer(8)]],
    constant FusedQkvCacheParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint tok = tgid.y;
    uint total_heads = p.num_q_heads + 2u * p.num_kv_heads;
    if (h >= total_heads || tok >= p.num_tokens) return;

    uint qkv_stride = total_heads * p.head_dim;
    uint src_base = tok * qkv_stride + h * p.head_dim;

    if (h >= p.num_q_heads + p.num_kv_heads) {
        int slot = slot_mapping[tok];
        if (slot < 0) return;
        uint kvh = h - p.num_q_heads - p.num_kv_heads;
        uint blk = uint(slot) / p.block_size;
        uint off = uint(slot) % p.block_size;
        uint dst_base = ((blk * p.num_kv_heads + kvh) * p.block_size + off) * p.head_dim;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float vv = load_elem(Qkv, src_base + d, p.qkv_dtype) * p.v_inv_scale;
            store_elem(v_cache, dst_base + d, p.cache_dtype, vv);
        }
        return;
    }

    bool is_q = (h < p.num_q_heads);
    int slot = is_q ? 0 : slot_mapping[tok];
    if (!is_q && slot < 0) return;

    float pos = float(read_pos_i32(positions, tok, p.pos_dtype));
    threadgroup float vals[256];
    float ss = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = load_elem(Qkv, src_base + d, p.qkv_dtype);
        vals[d] = v;
        ss += v * v;
    }
    uint has_norm = is_q ? p.has_q_norm : p.has_k_norm;
    if (has_norm != 0u) {
        device const uchar* nw = is_q ? q_norm_w : k_norm_w;
        int ndt = is_q ? p.q_norm_dtype : p.k_norm_dtype;
        ss = simd_sum(ss);
        float inv = rsqrt(ss / float(p.head_dim) + rp.eps);
        for (uint d = lane; d < p.head_dim; d += 32u) {
            vals[d] = vals[d] * inv * load_elem(nw, d, ndt);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = rp.rotary_dim >> 1;
    for (uint pr = lane; pr < half_rot; pr += 32u) {
        float inv_f, mscale;
        compute_inv_freq(pr, rp, inv_f, mscale);
        float angle = pos * inv_f;
        float s = sin(angle);
        float c = cos(angle);
        uint i0 = (rp.style == 0u) ? pr : (2u * pr);
        uint i1 = (rp.style == 0u) ? (pr + half_rot) : (2u * pr + 1u);
        float x0 = vals[i0];
        float x1 = vals[i1];
        vals[i0] = (x0 * c - x1 * s) * mscale;
        vals[i1] = (x0 * s + x1 * c) * mscale;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (is_q) {
        float mult = 1.0f;
        if (p.temp_scale > 0.0f) {
            float inner = max(1.0f, floor((pos + 1.0f) / p.floor_scale));
            mult = 1.0f + p.temp_scale * max(0.0f, log(inner));
        }
        uint dst_base = (tok * p.num_q_heads + h) * p.head_dim;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            store_elem(Q_out, dst_base + d, p.q_out_dtype, vals[d] * mult);
        }
    } else {
        uint kvh = h - p.num_q_heads;
        uint blk = uint(slot) / p.block_size;
        uint off = uint(slot) % p.block_size;
        uint dst_base = ((blk * p.num_kv_heads + kvh) * p.block_size + off) * p.head_dim;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            store_elem(k_cache, dst_base + d, p.cache_dtype, vals[d] * p.k_inv_scale);
        }
    }
}

kernel void mrope_kernel(
    device uchar* X [[buffer(0)]],
    device const uchar* norm_w [[buffer(1)]],
    device const uchar* positions_3d [[buffer(2)]],
    constant RopeParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint tok = tgid.y;
    if (h >= p.num_heads || tok >= p.num_tokens) return;

    uint base = (tok * p.num_heads + h) * p.head_dim;
    float pt = float(read_pos_i32(positions_3d, tok, p.pos_dtype));
    float ph = float(read_pos_i32(positions_3d, p.num_tokens + tok, p.pos_dtype));
    float pw = float(read_pos_i32(positions_3d, 2 * p.num_tokens + tok, p.pos_dtype));

    threadgroup float vals[256];
    float ss = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32) {
        float v = load_elem(X, base + d, p.x_dtype);
        vals[d] = v;
        ss += v * v;
    }
    if (p.has_norm) {
        ss = simd_sum(ss);
        float inv = rsqrt(ss / float(p.head_dim) + p.eps);
        for (uint d = lane; d < p.head_dim; d += 32) {
            vals[d] = vals[d] * inv * load_elem(norm_w, d, p.norm_dtype);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = p.rotary_dim >> 1;
    for (uint pr = lane; pr < half_rot; pr += 32) {
        uint axis = (p.interleaved != 0u) ? (pr % 3u)
            : ((pr < p.sec0) ? 0u : ((pr < p.sec0 + p.sec1) ? 1u : 2u));
        float pos = (axis == 0u) ? pt : ((axis == 1u) ? ph : pw);
        float inv_f = 1.0f / pow(p.theta, float(2 * pr) / float(p.rotary_dim));
        float angle = pos * inv_f;
        float s = sin(angle);
        float c = cos(angle);
        float x0 = vals[pr];
        float x1 = vals[pr + half_rot];
        vals[pr] = x0 * c - x1 * s;
        vals[pr + half_rot] = x0 * s + x1 * c;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = lane; d < p.head_dim; d += 32) {
        store_elem(X, base + d, p.x_dtype, vals[d]);
    }
}

struct ActMulParams {
    uint rows;
    uint inter;
    int in_dtype;
    int out_dtype;
};

kernel void silu_mul_kernel(
    device const uchar* In [[buffer(0)]],
    device uchar* Out [[buffer(1)]],
    constant ActMulParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint r = gid.y;
    if (i >= p.inter || r >= p.rows) return;
    uint base = r * (p.inter * 2);
    float g = load_elem(In, base + i, p.in_dtype);
    float u = load_elem(In, base + p.inter + i, p.in_dtype);
    float silu = g / (1.0f + exp(-g));
    store_elem(Out, r * p.inter + i, p.out_dtype, silu * u);
}

kernel void gelu_mul_kernel(
    device const uchar* In [[buffer(0)]],
    device uchar* Out [[buffer(1)]],
    constant ActMulParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint r = gid.y;
    if (i >= p.inter || r >= p.rows) return;
    uint base = r * (p.inter * 2);
    float g = load_elem(In, base + i, p.in_dtype);
    float u = load_elem(In, base + p.inter + i, p.in_dtype);
    store_elem(Out, r * p.inter + i, p.out_dtype, gelu_tanh_f(g) * u);
}

// Vectorized 1D SiLU(gate) * up kernel: eliminates idle threads on rows == 1.
kernel void silu_mul_1d_kernel(
    device const uchar* In [[buffer(0)]],
    device uchar* Out [[buffer(1)]],
    constant ActMulParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.in_dtype == DTYPE_BF16 && p.out_dtype == DTYPE_BF16 && (p.inter & 3u) == 0u) {
        uint inter4 = p.inter >> 2;
        uint total4 = p.rows * inter4;
        if (gid >= total4) return;
        uint r = gid / inter4;
        uint i4 = gid - r * inter4;
        uint in_base4 = r * (inter4 * 2u);
        device const bfloat4* in4 = reinterpret_cast<device const bfloat4*>(In);
        float4 g = float4(in4[in_base4 + i4]);
        float4 u = float4(in4[in_base4 + inter4 + i4]);
        float4 s = (g / (1.0f + exp(-g))) * u;
        reinterpret_cast<device bfloat4*>(Out)[gid] = bfloat4(s);
        return;
    }
    if (p.in_dtype == DTYPE_F16 && p.out_dtype == DTYPE_F16 && (p.inter & 3u) == 0u) {
        uint inter4 = p.inter >> 2;
        uint total4 = p.rows * inter4;
        if (gid >= total4) return;
        uint r = gid / inter4;
        uint i4 = gid - r * inter4;
        uint in_base4 = r * (inter4 * 2u);
        device const half4* in4 = reinterpret_cast<device const half4*>(In);
        float4 g = float4(in4[in_base4 + i4]);
        float4 u = float4(in4[in_base4 + inter4 + i4]);
        float4 s = (g / (1.0f + exp(-g))) * u;
        reinterpret_cast<device half4*>(Out)[gid] = half4(s);
        return;
    }
    uint total = p.rows * p.inter;
    if (gid >= total) return;
    uint r = gid / p.inter;
    uint i = gid - r * p.inter;
    uint base = r * (p.inter * 2u);
    float g = load_elem(In, base + i, p.in_dtype);
    float u = load_elem(In, base + p.inter + i, p.in_dtype);
    store_elem(Out, gid, p.out_dtype, (g / (1.0f + exp(-g))) * u);
}

// Vectorized 1D GELU_tanh(gate) * up kernel.
kernel void gelu_mul_1d_kernel(
    device const uchar* In [[buffer(0)]],
    device uchar* Out [[buffer(1)]],
    constant ActMulParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.in_dtype == DTYPE_BF16 && p.out_dtype == DTYPE_BF16 && (p.inter & 3u) == 0u) {
        uint inter4 = p.inter >> 2;
        uint total4 = p.rows * inter4;
        if (gid >= total4) return;
        uint r = gid / inter4;
        uint i4 = gid - r * inter4;
        uint in_base4 = r * (inter4 * 2u);
        device const bfloat4* in4 = reinterpret_cast<device const bfloat4*>(In);
        float4 g = float4(in4[in_base4 + i4]);
        float4 u = float4(in4[in_base4 + inter4 + i4]);
        float4 o = float4(gelu_tanh_f(g.x), gelu_tanh_f(g.y), gelu_tanh_f(g.z), gelu_tanh_f(g.w)) * u;
        reinterpret_cast<device bfloat4*>(Out)[gid] = bfloat4(o);
        return;
    }
    if (p.in_dtype == DTYPE_F16 && p.out_dtype == DTYPE_F16 && (p.inter & 3u) == 0u) {
        uint inter4 = p.inter >> 2;
        uint total4 = p.rows * inter4;
        if (gid >= total4) return;
        uint r = gid / inter4;
        uint i4 = gid - r * inter4;
        uint in_base4 = r * (inter4 * 2u);
        device const half4* in4 = reinterpret_cast<device const half4*>(In);
        float4 g = float4(in4[in_base4 + i4]);
        float4 u = float4(in4[in_base4 + inter4 + i4]);
        float4 o = float4(gelu_tanh_f(g.x), gelu_tanh_f(g.y), gelu_tanh_f(g.z), gelu_tanh_f(g.w)) * u;
        reinterpret_cast<device half4*>(Out)[gid] = half4(o);
        return;
    }
    uint total = p.rows * p.inter;
    if (gid >= total) return;
    uint r = gid / p.inter;
    uint i = gid - r * p.inter;
    uint base = r * (p.inter * 2u);
    float g = load_elem(In, base + i, p.in_dtype);
    float u = load_elem(In, base + p.inter + i, p.in_dtype);
    store_elem(Out, gid, p.out_dtype, gelu_tanh_f(g) * u);
}

struct EmbedParams {
    uint num_tokens;
    uint hidden;
    int tbl_dtype;
    int ids_dtype;
    int out_dtype;
};

kernel void embedding_gather_kernel(
    device const uchar* Table [[buffer(0)]],
    device const uchar* Ids [[buffer(1)]],
    device uchar* Out [[buffer(2)]],
    constant EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.hidden || t >= p.num_tokens) return;
    uint tid = uint(read_pos_i32(Ids, t, p.ids_dtype));
    float v = load_elem(Table, tid * p.hidden + d, p.tbl_dtype);
    store_elem(Out, t * p.hidden + d, p.out_dtype, v);
}

struct ElemParams {
    uint count;
    uint cols;
    float scalar;
    uint mode;
    int a_dtype;
    int b_dtype;
};

kernel void add_inplace_kernel(
    device uchar* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float v = load_elem(A, gid, p.a_dtype) + load_elem(B, gid, p.b_dtype);
    store_elem(A, gid, p.a_dtype, v);
}

kernel void add_bias_inplace_kernel(
    device uchar* A [[buffer(0)]],
    device const uchar* Bias [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    uint col = gid % p.cols;
    float v = load_elem(A, gid, p.a_dtype) + load_elem(Bias, col, p.b_dtype);
    store_elem(A, gid, p.a_dtype, v);
}

kernel void scale_inplace_kernel(
    device uchar* A [[buffer(0)]],
    constant ElemParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    store_elem(A, gid, p.a_dtype, load_elem(A, gid, p.a_dtype) * p.scalar);
}

kernel void cast_dtype_kernel(
    device const uchar* Src [[buffer(0)]],
    device uchar* Dst [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    store_elem(Dst, gid, p.b_dtype, load_elem(Src, gid, p.a_dtype));
}

kernel void gelu_inplace_kernel(
    device uchar* X [[buffer(0)]],
    constant ElemParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float v = load_elem(X, gid, p.a_dtype);
    float o = (p.mode != 0u) ? gelu_tanh_f(v) : gelu_exact_f(v);
    store_elem(X, gid, p.a_dtype, o);
}

kernel void silu_inplace_kernel(
    device uchar* X [[buffer(0)]],
    constant ElemParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float v = load_elem(X, gid, p.a_dtype);
    store_elem(X, gid, p.a_dtype, v / (1.0f + exp(-v)));
}

struct Conv2dParamsGpu {
    uint batch;
    uint cin;
    uint h;
    uint w;
    uint cout;
    uint kh;
    uint kw;
    uint oh;
    uint ow;
    uint stride_h;
    uint stride_w;
    uint pad_h;
    uint pad_w;
    uint dil_h;
    uint dil_w;
    uint groups;
    uint has_bias;
    int in_dtype;
    int w_dtype;
    int b_dtype;
    int out_dtype;
};

kernel void conv2d_kernel(
    device const uchar* Input [[buffer(0)]],
    device const uchar* Weight [[buffer(1)]],
    device const uchar* Bias [[buffer(2)]],
    device uchar* Out [[buffer(3)]],
    constant Conv2dParamsGpu& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint ox = gid.x;
    uint oy = gid.y;
    uint bc = gid.z;
    if (ox >= p.ow || oy >= p.oh || bc >= p.batch * p.cout) return;

    uint bi = bc / p.cout;
    uint co = bc % p.cout;
    uint cout_g = p.cout / p.groups;
    uint cin_g = p.cin / p.groups;
    uint grp = co / cout_g;
    uint cin_start = grp * cin_g;

    float sum = p.has_bias ? load_elem(Bias, co, p.b_dtype) : 0.0f;
    for (uint ci = 0; ci < cin_g; ci++) {
        uint ic = cin_start + ci;
        for (uint ky = 0; ky < p.kh; ky++) {
            int iy = int(oy * p.stride_h + ky * p.dil_h) - int(p.pad_h);
            if (iy < 0 || iy >= int(p.h)) continue;
            for (uint kx = 0; kx < p.kw; kx++) {
                int ix = int(ox * p.stride_w + kx * p.dil_w) - int(p.pad_w);
                if (ix < 0 || ix >= int(p.w)) continue;
                uint in_idx = ((bi * p.cin + ic) * p.h + uint(iy)) * p.w + uint(ix);
                uint w_idx = ((co * cin_g + ci) * p.kh + ky) * p.kw + kx;
                sum += load_elem(Input, in_idx, p.in_dtype) * load_elem(Weight, w_idx, p.w_dtype);
            }
        }
    }
    uint out_idx = (bc * p.oh + oy) * p.ow + ox;
    store_elem(Out, out_idx, p.out_dtype, sum);
}

struct UpsampleParams {
    uint bc_total;
    uint h;
    uint w;
    uint oh;
    uint ow;
    int in_dtype;
    int out_dtype;
};

kernel void upsample_nearest_2x_kernel(
    device const uchar* Input [[buffer(0)]],
    device uchar* Out [[buffer(1)]],
    constant UpsampleParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint ox = gid.x;
    uint oy = gid.y;
    uint bc = gid.z;
    if (ox >= p.ow || oy >= p.oh || bc >= p.bc_total) return;
    uint iy = oy >> 1;
    uint ix = ox >> 1;
    float v = load_elem(Input, (bc * p.h + iy) * p.w + ix, p.in_dtype);
    store_elem(Out, (bc * p.oh + oy) * p.ow + ox, p.out_dtype, v);
}

struct CopyBytesParams {
    ulong num_bytes;
};

kernel void copy_bytes_kernel(
    device const uchar* Src [[buffer(0)]],
    device uchar* Dst [[buffer(1)]],
    constant CopyBytesParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    bool aligned16 = ((ulong(Src) & 15ul) == 0ul) && ((ulong(Dst) & 15ul) == 0ul);
    if (aligned16) {
        ulong n16 = p.num_bytes >> 4;
        if (ulong(gid) < n16) {
            reinterpret_cast<device uint4*>(Dst)[gid] = reinterpret_cast<device const uint4*>(Src)[gid];
            return;
        }
        ulong tail_idx = n16 * 16ul + ulong(gid) - n16;
        if (gid >= n16 && tail_idx < p.num_bytes) {
            Dst[tail_idx] = Src[tail_idx];
        }
    } else if (ulong(gid) < p.num_bytes) {
        Dst[gid] = Src[gid];
    }
}

struct SplitQkvParams {
    uint t;
    uint q_dim;
    uint k_dim;
    uint v_dim;
    uint elem_bytes;
};

kernel void split_qkv_kernel(
    device const uchar* Qkv [[buffer(0)]],
    device uchar* Q [[buffer(1)]],
    device uchar* K [[buffer(2)]],
    device uchar* V [[buffer(3)]],
    constant SplitQkvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    uint total = p.q_dim + p.k_dim + p.v_dim;
    if (row >= p.t || col >= total) return;

    uint src_elem = row * total + col;
    if (p.elem_bytes == 2u) {
        ushort val = reinterpret_cast<device const ushort*>(Qkv)[src_elem];
        if (col < p.q_dim) {
            reinterpret_cast<device ushort*>(Q)[row * p.q_dim + col] = val;
        } else if (col < p.q_dim + p.k_dim) {
            reinterpret_cast<device ushort*>(K)[row * p.k_dim + (col - p.q_dim)] = val;
        } else {
            reinterpret_cast<device ushort*>(V)[row * p.v_dim + (col - p.q_dim - p.k_dim)] = val;
        }
    } else if (p.elem_bytes == 4u) {
        uint val = reinterpret_cast<device const uint*>(Qkv)[src_elem];
        if (col < p.q_dim) {
            reinterpret_cast<device uint*>(Q)[row * p.q_dim + col] = val;
        } else if (col < p.q_dim + p.k_dim) {
            reinterpret_cast<device uint*>(K)[row * p.k_dim + (col - p.q_dim)] = val;
        } else {
            reinterpret_cast<device uint*>(V)[row * p.v_dim + (col - p.q_dim - p.k_dim)] = val;
        }
    } else {
        device const uchar* sp = Qkv + src_elem * p.elem_bytes;
        device uchar* dp;
        if (col < p.q_dim) {
            dp = Q + (row * p.q_dim + col) * p.elem_bytes;
        } else if (col < p.q_dim + p.k_dim) {
            dp = K + (row * p.k_dim + (col - p.q_dim)) * p.elem_bytes;
        } else {
            dp = V + (row * p.v_dim + (col - p.q_dim - p.k_dim)) * p.elem_bytes;
        }
        for (uint b = 0; b < p.elem_bytes; b++) dp[b] = sp[b];
    }
}

struct ConcatLastDimParams {
    uint t;
    uint d0;
    uint d1;
    uint elem_bytes;
};

kernel void concat_last_dim_kernel(
    device const uchar* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device uchar* Out [[buffer(2)]],
    constant ConcatLastDimParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    uint total = p.d0 + p.d1;
    if (row >= p.t || col >= total) return;

    uint dst_elem = row * total + col;
    if (p.elem_bytes == 2u) {
        ushort val = (col < p.d0)
            ? reinterpret_cast<device const ushort*>(A)[row * p.d0 + col]
            : reinterpret_cast<device const ushort*>(B)[row * p.d1 + (col - p.d0)];
        reinterpret_cast<device ushort*>(Out)[dst_elem] = val;
    } else if (p.elem_bytes == 4u) {
        uint val = (col < p.d0)
            ? reinterpret_cast<device const uint*>(A)[row * p.d0 + col]
            : reinterpret_cast<device const uint*>(B)[row * p.d1 + (col - p.d0)];
        reinterpret_cast<device uint*>(Out)[dst_elem] = val;
    } else {
        device const uchar* sp = (col < p.d0)
            ? (A + (row * p.d0 + col) * p.elem_bytes)
            : (B + (row * p.d1 + (col - p.d0)) * p.elem_bytes);
        device uchar* dp = Out + dst_elem * p.elem_bytes;
        for (uint b = 0; b < p.elem_bytes; b++) dp[b] = sp[b];
    }
}

struct SelectRowsParams {
    uint num_out;
    uint hidden;
    uint elem_bytes;
    int idx_dtype;
};

kernel void select_rows_kernel(
    device const uchar* Src [[buffer(0)]],
    device const uchar* Indices [[buffer(1)]],
    device uchar* Out [[buffer(2)]],
    constant SelectRowsParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint out_row = gid.y;
    if (out_row >= p.num_out || col >= p.hidden) return;
    int src_row = (p.idx_dtype == DTYPE_U32)
        ? int(reinterpret_cast<device const uint*>(Indices)[out_row])
        : reinterpret_cast<device const int*>(Indices)[out_row];
    if (src_row < 0) return;

    uint src_elem = uint(src_row) * p.hidden + col;
    uint dst_elem = out_row * p.hidden + col;
    if (p.elem_bytes == 2u) {
        reinterpret_cast<device ushort*>(Out)[dst_elem] = reinterpret_cast<device const ushort*>(Src)[src_elem];
    } else if (p.elem_bytes == 4u) {
        reinterpret_cast<device uint*>(Out)[dst_elem] = reinterpret_cast<device const uint*>(Src)[src_elem];
    } else {
        for (uint b = 0; b < p.elem_bytes; b++) {
            Out[dst_elem * p.elem_bytes + b] = Src[src_elem * p.elem_bytes + b];
        }
    }
}

struct ArgmaxRowsParams {
    uint rows;
    uint cols;
    int logits_dtype;
};

kernel void argmax_rows_kernel(
    device const uchar* Logits [[buffer(0)]],
    device uint* OutIds [[buffer(1)]],
    constant ArgmaxRowsParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    threadgroup float s_val[8];
    threadgroup uint s_idx[8];

    uint base = tgid * p.cols;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint c = tid; c < p.cols; c += 256u) {
        float v = load_elem(Logits, base + c, p.logits_dtype);
        if (v > best_v) {
            best_v = v;
            best_i = c;
        }
    }

    float max_v = simd_max(best_v);
    uint cand_i = (best_v == max_v) ? best_i : 0xffffffffu;
    uint win_i = simd_min(cand_i);
    if ((tid & 31u) == 0u) {
        s_val[tid >> 5] = max_v;
        s_idx[tid >> 5] = win_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        float v = (tid < 8u) ? s_val[tid] : -INFINITY;
        uint ix = (tid < 8u) ? s_idx[tid] : 0xffffffffu;
        float gm = simd_max(v);
        uint gi = simd_min((v == gm) ? ix : 0xffffffffu);
        if (tid == 0u) {
            OutIds[tgid] = gi;
        }
    }
}

// Two-stage vectorized multi-TG argmax for large vocabularies (e.g. 151,936 logits).
// Grid: (num_parts, rows, 1), Threadgroup: (256, 1, 1), where num_parts = 64.
kernel void argmax_rows_part_kernel(
    device const uchar* Logits [[buffer(0)]],
    device float* PartVals [[buffer(1)]],
    device uint* PartIds [[buffer(2)]],
    constant ArgmaxRowsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 ngroups [[threadgroups_per_grid]]
) {
    uint part = tgid.x;
    uint row = tgid.y;
    uint num_parts = ngroups.x;
    if (row >= p.rows || part >= num_parts) return;

    uint cols_per_part = (p.cols + num_parts - 1u) / num_parts;
    // Align chunk boundaries to 4 elements for vectorized loads
    cols_per_part = (cols_per_part + 3u) & ~3u;
    uint c_start = min(part * cols_per_part, p.cols);
    uint c_end = min(c_start + cols_per_part, p.cols);

    float best_v = -INFINITY;
    uint best_i = 0xffffffffu;
    uint base = row * p.cols;

    if (p.logits_dtype == DTYPE_BF16 && (base & 3u) == 0u) {
        uint c_vec_end = c_start + ((c_end - c_start) & ~3u);
        device const bfloat4* lp4 = reinterpret_cast<device const bfloat4*>(Logits + base * 2u);
        for (uint c = c_start + tid * 4u; c < c_vec_end; c += 1024u) {
            float4 v4 = float4(lp4[c >> 2]);
            if (v4.x > best_v) { best_v = v4.x; best_i = c; }
            if (v4.y > best_v) { best_v = v4.y; best_i = c + 1u; }
            if (v4.z > best_v) { best_v = v4.z; best_i = c + 2u; }
            if (v4.w > best_v) { best_v = v4.w; best_i = c + 3u; }
        }
        for (uint c = c_vec_end + tid; c < c_end; c += 256u) {
            float v = float(reinterpret_cast<device const bfloat*>(Logits)[base + c]);
            if (v > best_v) { best_v = v; best_i = c; }
        }
    } else if (p.logits_dtype == DTYPE_F16 && (base & 3u) == 0u) {
        uint c_vec_end = c_start + ((c_end - c_start) & ~3u);
        device const half4* lp4 = reinterpret_cast<device const half4*>(Logits + base * 2u);
        for (uint c = c_start + tid * 4u; c < c_vec_end; c += 1024u) {
            float4 v4 = float4(lp4[c >> 2]);
            if (v4.x > best_v) { best_v = v4.x; best_i = c; }
            if (v4.y > best_v) { best_v = v4.y; best_i = c + 1u; }
            if (v4.z > best_v) { best_v = v4.z; best_i = c + 2u; }
            if (v4.w > best_v) { best_v = v4.w; best_i = c + 3u; }
        }
        for (uint c = c_vec_end + tid; c < c_end; c += 256u) {
            float v = float(reinterpret_cast<device const half*>(Logits)[base + c]);
            if (v > best_v) { best_v = v; best_i = c; }
        }
    } else {
        for (uint c = c_start + tid; c < c_end; c += 256u) {
            float v = load_elem(Logits, base + c, p.logits_dtype);
            if (v > best_v) { best_v = v; best_i = c; }
        }
    }

    threadgroup float s_val[8];
    threadgroup uint s_idx[8];
    float max_v = simd_max(best_v);
    uint cand_i = (best_v == max_v) ? best_i : 0xffffffffu;
    uint win_i = simd_min(cand_i);
    if ((tid & 31u) == 0u) {
        s_val[tid >> 5] = max_v;
        s_idx[tid >> 5] = win_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        float v = (tid < 8u) ? s_val[tid] : -INFINITY;
        uint ix = (tid < 8u) ? s_idx[tid] : 0xffffffffu;
        float gm = simd_max(v);
        uint gi = simd_min((v == gm) ? ix : 0xffffffffu);
        if (tid == 0u) {
            uint dst = row * num_parts + part;
            PartVals[dst] = gm;
            PartIds[dst] = gi;
        }
    }
}

// Reduce partial maxima across num_parts = 64 partitions.
// Grid: (rows, 1, 1), Threadgroup: (64, 1, 1). Param p.cols passes num_parts.
kernel void argmax_rows_reduce_kernel(
    device const float* PartVals [[buffer(0)]],
    device const uint* PartIds [[buffer(1)]],
    device uint* OutIds [[buffer(2)]],
    constant ArgmaxRowsParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid;
    if (row >= p.rows) return;
    uint num_parts = p.cols;
    uint base = row * num_parts;

    float v = (tid < num_parts) ? PartVals[base + tid] : -INFINITY;
    uint ix = (tid < num_parts) ? PartIds[base + tid] : 0xffffffffu;

    threadgroup float s_val[2];
    threadgroup uint s_idx[2];
    float mv = simd_max(v);
    uint wi = simd_min((v == mv) ? ix : 0xffffffffu);
    if ((tid & 31u) == 0u) {
        s_val[tid >> 5] = mv;
        s_idx[tid >> 5] = wi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gm = max(s_val[0], s_val[1]);
        uint gi = 0xffffffffu;
        if (s_val[0] == gm) gi = min(gi, s_idx[0]);
        if (s_val[1] == gm) gi = min(gi, s_idx[1]);
        OutIds[row] = (gi == 0xffffffffu) ? 0u : gi;
    }
}

struct ZeroBytesParams {
    ulong num_bytes;
};

kernel void zero_bytes_kernel(
    device uchar* Dst [[buffer(0)]],
    constant ZeroBytesParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((ulong(Dst) & 15ul) == 0ul) {
        ulong num_16 = p.num_bytes >> 4;
        if (ulong(gid) < num_16) {
            reinterpret_cast<device uint4*>(Dst)[gid] = uint4(0u);
        } else {
            ulong tail = num_16 * 16ul + (ulong(gid) - num_16);
            if (tail < p.num_bytes) {
                Dst[tail] = 0u;
            }
        }
    } else if (ulong(gid) < p.num_bytes) {
        Dst[gid] = 0u;
    }
}

struct ScatterAddWeightedParams {
    uint num_rows;
    uint hidden;
    uint dst_rows;
    int src_dtype;
    int idx_dtype;
    int w_dtype;
    int dst_dtype;
};

kernel void scatter_add_weighted_kernel(
    device const uchar* Src [[buffer(0)]],
    device const uchar* Indices [[buffer(1)]],
    device const uchar* Weights [[buffer(2)]],
    device uchar* Dst [[buffer(3)]],
    constant ScatterAddWeightedParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint r = gid.y;
    if (r >= p.num_rows || col >= p.hidden) return;
    int dst_row = (p.idx_dtype == DTYPE_U32)
        ? int(reinterpret_cast<device const uint*>(Indices)[r])
        : reinterpret_cast<device const int*>(Indices)[r];
    if (dst_row < 0 || uint(dst_row) >= p.dst_rows) return;
    float w = load_elem(Weights, r, p.w_dtype);
    float s = load_elem(Src, r * p.hidden + col, p.src_dtype);
    uint d_idx = uint(dst_row) * p.hidden + col;
    float cur = load_elem(Dst, d_idx, p.dst_dtype);
    store_elem(Dst, d_idx, p.dst_dtype, cur + w * s);
}

// ============================================================================
// Phase 1: Batched Head Matmul, MoE Routing/Grouped GEMM/Reduce, Mamba-2 & Linear Attn
// ============================================================================

struct BatchedHeadMatmulParams {
    uint t;
    uint h;
    uint d_in;
    uint d_out;
    int a_dtype;
    int w_dtype;
    int out_dtype;
};

// Grid: (d_out.div_ceil(8), t * h, 1), TG: (32, 8, 1)
kernel void batched_head_matmul_kernel(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* Out [[buffer(2)]],
    constant BatchedHeadMatmulParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint o = tgid.x * 8u + tid.y;
    uint th = tgid.y;
    if (o >= p.d_out || th >= p.t * p.h) return;
    uint hi = th % p.h;
    uint a_base = th * p.d_in;
    uint w_base = (hi * p.d_out + o) * p.d_in;
    float acc = 0.0f;
    for (uint i = tid.x; i < p.d_in; i += 32u) {
        acc += load_elem(A, a_base + i, p.a_dtype) * load_elem(W, w_base + i, p.w_dtype);
    }
    float tot = simd_sum(acc);
    if (tid.x == 0u) {
        store_elem(Out, th * p.d_out + o, p.out_dtype, tot);
    }
}

struct MoeRouteParams {
    uint t;
    uint ne;
    uint top_k;
    uint is_sigmoid;
    uint norm_topk_prob;
    uint has_bias;
    float scaling_factor;
    int logits_dtype;
    int bias_dtype;
};

// Grid: (t, 1, 1), TG: (64, 1, 1)
kernel void moe_topk_route_kernel(
    device const uchar* Logits [[buffer(0)]],
    device const uchar* Bias [[buffer(1)]],
    device uint* OutIds [[buffer(2)]],
    device float* OutWeights [[buffer(3)]],
    constant MoeRouteParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint ti = tgid;
    if (ti >= p.t || p.ne == 0u) return;

    threadgroup float scores[512];
    threadgroup float sel_scores[512];
    uint n = min(p.ne, 512u);
    uint base = ti * p.ne;

    float local_max = -INFINITY;
    for (uint e = tid; e < n; e += 64u) {
        float v = load_elem(Logits, base + e, p.logits_dtype);
        scores[e] = v;
        if (v > local_max) local_max = v;
    }
    threadgroup float s_max[2];
    float mv = simd_max(local_max);
    if ((tid & 31u) == 0u) s_max[tid >> 5] = mv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = max(s_max[0], s_max[1]);

    float local_sum = 0.0f;
    if (p.is_sigmoid != 0u) {
        for (uint e = tid; e < n; e += 64u) {
            float sc = 1.0f / (1.0f + exp(-scores[e]));
            scores[e] = sc;
        }
    } else {
        for (uint e = tid; e < n; e += 64u) {
            float ev = exp(scores[e] - row_max);
            scores[e] = ev;
            local_sum += ev;
        }
    }
    threadgroup float s_sum[2];
    float sm = simd_sum(local_sum);
    if ((tid & 31u) == 0u) s_sum[tid >> 5] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = 1.0f / max(s_sum[0] + s_sum[1], 1e-12f);

    for (uint e = tid; e < n; e += 64u) {
        float prob = (p.is_sigmoid != 0u) ? scores[e] : (scores[e] * inv_sum);
        scores[e] = prob;
        float corr = (p.has_bias != 0u) ? load_elem(Bias, e, p.bias_dtype) : 0.0f;
        sel_scores[e] = prob + corr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float w_sum = 0.0f;
        for (uint k = 0u; k < p.top_k; k++) {
            float best_sel = -INFINITY;
            uint best_e = 0u;
            for (uint e = 0u; e < n; e++) {
                float sv = sel_scores[e];
                if (sv > best_sel) {
                    best_sel = sv;
                    best_e = e;
                }
            }
            float rw = scores[best_e];
            OutIds[ti * p.top_k + k] = best_e;
            OutWeights[ti * p.top_k + k] = rw;
            w_sum += rw;
            sel_scores[best_e] = -INFINITY;
        }
        float norm_inv = (p.norm_topk_prob != 0u) ? (1.0f / max(w_sum, 1e-12f)) : 1.0f;
        for (uint k = 0u; k < p.top_k; k++) {
            OutWeights[ti * p.top_k + k] *= norm_inv * p.scaling_factor;
        }
    }
}

struct MoeGroupedGemmParams {
    uint t;
    uint top_k;
    uint e_local;
    uint ep_start;
    uint n;
    uint k;
    uint is_first_stage;
    int x_dtype;
    int w_dtype;
    int out_dtype;
};

// Grid: (n.div_ceil(8), t * top_k, 1), TG: (32, 8, 1)
kernel void moe_grouped_gemm_kernel(
    device const uchar* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const uint* ExpertIds [[buffer(2)]],
    device uchar* Out [[buffer(3)]],
    constant MoeGroupedGemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint col = tgid.x * 8u + tid.y;
    uint slot = tgid.y;
    if (col >= p.n || slot >= p.t * p.top_k) return;

    uint eid = ExpertIds[slot];
    if (eid < p.ep_start || eid >= p.ep_start + p.e_local) {
        if (tid.x == 0u) {
            store_elem(Out, slot * p.n + col, p.out_dtype, 0.0f);
        }
        return;
    }
    uint local_e = eid - p.ep_start;
    uint x_row = (p.is_first_stage != 0u) ? (slot / p.top_k) : slot;
    uint x_base = x_row * p.k;
    uint w_base = (local_e * p.n + col) * p.k;

    float acc = 0.0f;
    for (uint ki = tid.x; ki < p.k; ki += 32u) {
        acc += load_elem(X, x_base + ki, p.x_dtype) * load_elem(W, w_base + ki, p.w_dtype);
    }
    float tot = simd_sum(acc);
    if (tid.x == 0u) {
        store_elem(Out, slot * p.n + col, p.out_dtype, tot);
    }
}

struct SiluClampedParams {
    uint rows;
    uint inter;
    float limit;
    int in_dtype;
    int out_dtype;
};

kernel void silu_mul_clamped_kernel(
    device const uchar* GateUp [[buffer(0)]],
    device uchar* Out [[buffer(1)]],
    constant SiluClampedParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.rows || col >= p.inter) return;
    uint base = row * 2u * p.inter;
    float gv = min(load_elem(GateUp, base + col, p.in_dtype), p.limit);
    float uv = clamp(load_elem(GateUp, base + p.inter + col, p.in_dtype), -p.limit, p.limit);
    float sg = gv / (1.0f + exp(-gv));
    store_elem(Out, row * p.inter + col, p.out_dtype, sg * (uv + 1.0f));
}

struct MoeWeightedReduceParams {
    uint t;
    uint top_k;
    uint hidden;
    uint ep_start;
    uint ep_end;
    int src_dtype;
    int out_dtype;
};

kernel void moe_weighted_reduce_kernel(
    device const uchar* Src [[buffer(0)]],
    device const float* Weights [[buffer(1)]],
    device const uint* ExpertIds [[buffer(2)]],
    device uchar* Out [[buffer(3)]],
    constant MoeWeightedReduceParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint hi = gid.x;
    uint ti = gid.y;
    if (ti >= p.t || hi >= p.hidden) return;
    float acc = 0.0f;
    for (uint k = 0u; k < p.top_k; k++) {
        uint slot = ti * p.top_k + k;
        uint eid = ExpertIds[slot];
        if (eid >= p.ep_start && eid < p.ep_end) {
            acc += Weights[slot] * load_elem(Src, slot * p.hidden + hi, p.src_dtype);
        }
    }
    store_elem(Out, ti * p.hidden + hi, p.out_dtype, acc);
}

struct SigmoidGateAddParams {
    uint t;
    uint hidden;
    int src_dtype;
    int gate_dtype;
    int dst_dtype;
};

kernel void sigmoid_gate_add_kernel(
    device const uchar* Src [[buffer(0)]],
    device const uchar* Gate [[buffer(1)]],
    device uchar* Dst [[buffer(2)]],
    constant SigmoidGateAddParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint hi = gid.x;
    uint ti = gid.y;
    if (ti >= p.t || hi >= p.hidden) return;
    float gv = load_elem(Gate, ti, p.gate_dtype);
    float gw = 1.0f / (1.0f + exp(-gv));
    uint idx = ti * p.hidden + hi;
    float cur = load_elem(Dst, idx, p.dst_dtype);
    float sv = load_elem(Src, idx, p.src_dtype);
    store_elem(Dst, idx, p.dst_dtype, cur + gw * sv);
}

struct ConvSiluStepParams {
    uint s;
    uint in_stride;
    uint in_col_offset;
    uint conv_dim;
    uint d_conv;
    int in_dtype;
    int cw_dtype;
};

kernel void conv1d_silu_step_kernel(
    device const uchar* In [[buffer(0)]],
    device const uchar* ConvW [[buffer(1)]],
    device float* ConvState [[buffer(2)]],
    device float* ConvOut [[buffer(3)]],
    constant ConvSiluStepParams& p [[buffer(4)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.conv_dim) return;
    uint hist = (p.d_conv > 0u) ? (p.d_conv - 1u) : 0u;
    float state_local[8];
    uint state_base = c * max(hist, 1u);
    for (uint k = 0u; k < hist && k < 8u; k++) {
        state_local[k] = ConvState[state_base + k];
    }
    uint w_base = c * p.d_conv;
    float w_local[9];
    for (uint k = 0u; k < p.d_conv && k < 9u; k++) {
        w_local[k] = load_elem(ConvW, w_base + k, p.cw_dtype);
    }

    for (uint ti = 0u; ti < p.s; ti++) {
        float xc = load_elem(In, ti * p.in_stride + p.in_col_offset + c, p.in_dtype);
        float acc = 0.0f;
        for (uint k = 0u; k < hist && k < 8u; k++) {
            acc += state_local[k] * w_local[k];
        }
        acc += xc * w_local[hist];
        ConvOut[ti * p.conv_dim + c] = acc / (1.0f + exp(-acc));
        if (hist > 0u) {
            for (uint k = 0u; k + 1u < hist && k < 7u; k++) {
                state_local[k] = state_local[k + 1u];
            }
            state_local[hist - 1u] = xc;
        }
    }
    for (uint k = 0u; k < hist && k < 8u; k++) {
        ConvState[state_base + k] = state_local[k];
    }
}

struct Mamba2SsmParams {
    uint s;
    uint in_dim;
    uint num_heads;
    uint head_dim;
    uint d_state;
    uint n_groups;
    uint conv_dim;
    int proj_dtype;
    int out_dtype;
};

// Grid: (num_heads, 1, 1), TG: (32, 1, 1)
kernel void mamba2_ssm_heads_kernel(
    device const uchar* Proj [[buffer(0)]],
    device const float* ConvOut [[buffer(1)]],
    device const float* ALog [[buffer(2)]],
    device const float* DSkip [[buffer(3)]],
    device const float* DtBias [[buffer(4)]],
    device float* SsmState [[buffer(5)]],
    device uchar* Out [[buffer(6)]],
    constant Mamba2SsmParams& p [[buffer(7)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    if (h >= p.num_heads) return;
    uint d_inner = p.num_heads * p.head_dim;
    uint d_bc = p.n_groups * p.d_state;
    uint grp = h * p.n_groups / max(p.num_heads, 1u);
    float neg_exp_a = -exp(ALog[h]);
    float d_val = DSkip[h];
    float dt_b = DtBias[h];
    uint st_head_base = h * p.head_dim * p.d_state;

    for (uint ti = 0u; ti < p.s; ti++) {
        uint base = ti * p.in_dim;
        uint co_base = ti * p.conv_dim;
        float dt_raw = load_elem(Proj, base + d_inner + p.conv_dim + h, p.proj_dtype);
        float dt_x = dt_raw + dt_b;
        float dt_val = (dt_x > 20.0f) ? dt_x : log(1.0f + exp(dt_x));
        float da = exp(neg_exp_a * dt_val);

        for (uint pv = lane; pv < p.head_dim; pv += 32u) {
            float xp = ConvOut[co_base + h * p.head_dim + pv];
            float y_acc = d_val * xp;
            uint row_base = st_head_base + pv * p.d_state;
            for (uint si = 0u; si < p.d_state; si++) {
                float b_s = ConvOut[co_base + d_inner + grp * p.d_state + si];
                float c_s = ConvOut[co_base + d_inner + d_bc + grp * p.d_state + si];
                float ns = da * SsmState[row_base + si] + dt_val * b_s * xp;
                SsmState[row_base + si] = ns;
                y_acc += ns * c_s;
            }
            float zv = load_elem(Proj, base + h * p.head_dim + pv, p.proj_dtype);
            float z_silu = zv / (1.0f + exp(-zv));
            store_elem(Out, ti * d_inner + h * p.head_dim + pv, p.out_dtype, y_acc * z_silu);
        }
    }
}

struct GdnRecurrentParams {
    uint s;
    uint num_k_heads;
    uint num_v_heads;
    uint k_head_dim;
    uint v_head_dim;
    uint conv_dim;
    int z_dtype;
    int a_dtype;
    int b_dtype;
    int out_dtype;
};

// Grid: (num_v_heads, 1, 1), TG: (32, 1, 1)
kernel void gdn_recurrent_kernel(
    device const float* ConvOut [[buffer(0)]],
    device const uchar* Z [[buffer(1)]],
    device const uchar* A [[buffer(2)]],
    device const uchar* B [[buffer(3)]],
    device const float* ALog [[buffer(4)]],
    device const float* DtBias [[buffer(5)]],
    device const float* NormW [[buffer(6)]],
    device float* SState [[buffer(7)]],
    device uchar* Out [[buffer(8)]],
    constant GdnRecurrentParams& p [[buffer(9)]],
    uint vh [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    if (vh >= p.num_v_heads) return;
    uint key_dim = p.num_k_heads * p.k_head_dim;
    uint val_dim = p.num_v_heads * p.v_head_dim;
    uint kh = vh * p.num_k_heads / max(p.num_v_heads, 1u);
    float scale = 1.0f / sqrt(float(p.k_head_dim));
    float neg_exp_a = -exp(ALog[vh]);
    float dt_b = DtBias[vh];
    uint s_base = vh * p.k_head_dim * p.v_head_dim;

    threadgroup float tg_q[256];
    threadgroup float tg_k[256];

    for (uint ti = 0u; ti < p.s; ti++) {
        uint co_base = ti * p.conv_dim;
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (uint kd = lane; kd < p.k_head_dim; kd += 32u) {
            float qv = ConvOut[co_base + kh * p.k_head_dim + kd];
            float kv = ConvOut[co_base + key_dim + kh * p.k_head_dim + kd];
            tg_q[kd] = qv;
            tg_k[kd] = kv;
            q_ss += qv * qv;
            k_ss += kv * kv;
        }
        q_ss = simd_sum(q_ss) + 1e-12f;
        k_ss = simd_sum(k_ss) + 1e-12f;
        float q_inv = scale / sqrt(q_ss);
        float k_inv = 1.0f / sqrt(k_ss);
        for (uint kd = lane; kd < p.k_head_dim; kd += 32u) {
            tg_q[kd] *= q_inv;
            tg_k[kd] *= k_inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float av = load_elem(A, ti * p.num_v_heads + vh, p.a_dtype);
        float bv = load_elem(B, ti * p.num_v_heads + vh, p.b_dtype);
        float sp_x = av + dt_b;
        float dt_val = (sp_x > 20.0f) ? sp_x : log(1.0f + exp(sp_x));
        float g = exp(neg_exp_a * dt_val);
        float beta = 1.0f / (1.0f + exp(-bv));

        float o_col[8];
        float o_ss = 0.0f;
        uint n_v = (p.v_head_dim + 31u) >> 5;
        if (n_v > 8u) n_v = 8u;

        for (uint iv = 0u; iv < n_v; iv++) {
            uint vd = lane + iv * 32u;
            if (vd < p.v_head_dim) {
                float pred = 0.0f;
                for (uint kd = 0u; kd < p.k_head_dim; kd++) {
                    uint idx = s_base + kd * p.v_head_dim + vd;
                    float sv = SState[idx] * g;
                    SState[idx] = sv;
                    pred += sv * tg_k[kd];
                }
                float delta = beta * (ConvOut[co_base + 2u * key_dim + vh * p.v_head_dim + vd] - pred);
                float ov = 0.0f;
                for (uint kd = 0u; kd < p.k_head_dim; kd++) {
                    uint idx = s_base + kd * p.v_head_dim + vd;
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
        o_ss = simd_sum(o_ss);
        float rms_inv = 1.0f / sqrt(o_ss / float(p.v_head_dim) + 1e-6f);
        uint dst_base = ti * val_dim + vh * p.v_head_dim;
        for (uint iv = 0u; iv < n_v; iv++) {
            uint vd = lane + iv * 32u;
            if (vd < p.v_head_dim) {
                float zv = load_elem(Z, dst_base + vd, p.z_dtype);
                float z_silu = zv / (1.0f + exp(-zv));
                float gated = (o_col[iv] * rms_inv * NormW[vd]) * z_silu;
                store_elem(Out, dst_base + vd, p.out_dtype, gated);
            }
        }
    }
}

struct LightningLinearParams {
    uint s;
    uint num_heads;
    uint head_dim;
    int qkvg_dtype;
    int out_dtype;
};

// Grid: (num_heads, 1, 1), TG: (32, 1, 1)
kernel void lightning_linear_attn_kernel(
    device const uchar* Qkvg [[buffer(0)]],
    device const float* Slopes [[buffer(1)]],
    device const float* NormW [[buffer(2)]],
    device float* SState [[buffer(3)]],
    device uchar* Out [[buffer(4)]],
    constant LightningLinearParams& p [[buffer(5)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    if (h >= p.num_heads) return;
    uint dim = p.num_heads * p.head_dim;
    uint ho = h * p.head_dim;
    float decay = exp(-Slopes[h]);
    float scale = 1.0f / sqrt(float(p.head_dim));
    uint s_base = h * p.head_dim * p.head_dim;
    threadgroup float tg_k[256];
    threadgroup float tg_q[256];

    for (uint ti = 0u; ti < p.s; ti++) {
        uint base = ti * 4u * dim;
        for (uint kd = lane; kd < p.head_dim; kd += 32u) {
            float kv = load_elem(Qkvg, base + dim + ho + kd, p.qkvg_dtype);
            float qv = load_elem(Qkvg, base + ho + kd, p.qkvg_dtype);
            tg_k[kd] = kv / (1.0f + exp(-kv));
            tg_q[kd] = (qv / (1.0f + exp(-qv))) * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float o_col[8];
        float o_ss = 0.0f;
        uint n_v = (p.head_dim + 31u) >> 5;
        if (n_v > 8u) n_v = 8u;

        for (uint iv = 0u; iv < n_v; iv++) {
            uint vd = lane + iv * 32u;
            if (vd < p.head_dim) {
                float vv = load_elem(Qkvg, base + 2u * dim + ho + vd, p.qkvg_dtype);
                float ov = 0.0f;
                for (uint kd = 0u; kd < p.head_dim; kd++) {
                    uint idx = s_base + kd * p.head_dim + vd;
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
        o_ss = simd_sum(o_ss);
        float inv = 1.0f / sqrt(o_ss / float(p.head_dim) + 1e-6f);
        for (uint iv = 0u; iv < n_v; iv++) {
            uint vd = lane + iv * 32u;
            if (vd < p.head_dim) {
                float gv = load_elem(Qkvg, base + 3u * dim + ho + vd, p.qkvg_dtype);
                float g_sig = 1.0f / (1.0f + exp(-gv));
                store_elem(Out, ti * dim + ho + vd, p.out_dtype, o_col[iv] * inv * NormW[vd] * g_sig);
            }
        }
    }
}

struct SamplingPenaltyParams {
    uint batch_size;
    uint vocab_size;
    uint hist_stride;
    int logits_dtype;
};

// Grid: (batch_size, 1, 1), TG: (256, 1, 1)
kernel void apply_sampling_penalties_kernel(
    device uchar* Logits [[buffer(0)]],
    device const uint* HistTokens [[buffer(1)]],
    device const uint* HistCounts [[buffer(2)]],
    device const float* RepPenalties [[buffer(3)]],
    device const float* FreqPenalties [[buffer(4)]],
    device const float* PresPenalties [[buffer(5)]],
    constant SamplingPenaltyParams& p [[buffer(6)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (b >= p.batch_size) return;
    float rep = RepPenalties[b];
    float freq = FreqPenalties[b];
    float pres = PresPenalties[b];
    bool apply_rep = abs(rep - 1.0f) >= 1e-6f;
    if (!apply_rep && freq == 0.0f && pres == 0.0f) return;

    uint hbase = b * p.hist_stride;
    uint lbase = b * p.vocab_size;
    for (uint i = tid; i < p.hist_stride; i += 256u) {
        uint cnt = HistCounts[hbase + i];
        if (cnt == 0u) continue;
        uint tok = HistTokens[hbase + i];
        if (tok >= p.vocab_size) continue;
        float v = load_elem(Logits, lbase + tok, p.logits_dtype);
        if (apply_rep) {
            v = (v > 0.0f) ? (v / rep) : (v * rep);
        }
        v -= freq * float(cnt) + pres;
        store_elem(Logits, lbase + tok, p.logits_dtype, v);
    }
}

struct TokenBitmaskParams {
    uint batch_size;
    uint vocab_size;
    uint mask_words;
    int logits_dtype;
};

// Grid: (ceil(vocab_size / 256), batch_size, 1), TG: (256, 1, 1)
kernel void apply_token_bitmask_kernel(
    device uchar* Logits [[buffer(0)]],
    device const uint* Bitmask [[buffer(1)]],
    constant TokenBitmaskParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint v = gid.x;
    uint b = gid.y;
    if (b >= p.batch_size || v >= p.vocab_size) return;
    uint w = Bitmask[b * p.mask_words + (v >> 5)];
    if (((w >> (v & 31u)) & 1u) == 0u) {
        store_elem(Logits, b * p.vocab_size + v, p.logits_dtype, -INFINITY);
    }
}

struct SampleLogitsParams {
    uint batch_size;
    uint vocab_size;
    int logits_dtype;
};

inline uint float_to_ord(float x) {
    if (!isfinite(x)) return (x > 0.0f && !isnan(x)) ? 0xFFFFFFFFu : 0u;
    uint u = as_type<uint>(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline float splitmix64_f32_metal(ulong x) {
    x += 0x9E3779B97F4A7C15UL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
    x ^= x >> 31;
    return float(uint(x >> 40)) * (1.0f / 16777216.0f);
}

// Grid: (batch_size, 1, 1), TG: (256, 1, 1)
kernel void sample_logits_kernel(
    device const uchar* Logits [[buffer(0)]],
    device const float* Temps [[buffer(1)]],
    device const uint* TopKs [[buffer(2)]],
    device const float* TopPs [[buffer(3)]],
    device const float* MinPs [[buffer(4)]],
    device const ulong* Seeds [[buffer(5)]],
    device uint* OutTokens [[buffer(6)]],
    constant SampleLogitsParams& p [[buffer(7)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (b >= p.batch_size) return;
    uint row_off = b * p.vocab_size;

    threadgroup float warp_max_v[8];
    threadgroup uint warp_max_i[8];
    threadgroup atomic_uint hist[256];
    threadgroup uint scan_sum_u[8];
    threadgroup uint scan_excl_u[8];
    threadgroup float scan_sum_f[8];
    threadgroup float scan_excl_f[8];
    threadgroup uint sh_prefix;
    threadgroup uint sh_rem;
    threadgroup uint sh_last_cnt;
    threadgroup uint sh_tie_v;
    threadgroup uint sh_picked;
    threadgroup float sh_scalar;

    // 1. Parallel argmax (shared by greedy and stochastic scaled max)
    float local_max = -INFINITY;
    uint local_idx = 0u;
    for (uint v = tid; v < p.vocab_size; v += 256u) {
        float val = load_elem(Logits, row_off + v, p.logits_dtype);
        if (val > local_max || (val == local_max && v < local_idx)) {
            local_max = val;
            local_idx = v;
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(local_max, off);
        uint oi = simd_shuffle_down(local_idx, off);
        if (ov > local_max || (ov == local_max && oi < local_idx)) {
            local_max = ov;
            local_idx = oi;
        }
    }
    if ((tid & 31u) == 0u) {
        warp_max_v[tid >> 5] = local_max;
        warp_max_i[tid >> 5] = local_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float mv = (tid < 8u) ? warp_max_v[tid] : -INFINITY;
        uint mi = (tid < 8u) ? warp_max_i[tid] : 0u;
        for (ushort off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(mv, off);
            uint oi = simd_shuffle_down(mi, off);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float max_val = sh_scalar;
    uint max_idx = sh_picked;
    float temp = Temps[b];
    if (temp <= 0.0f || !isfinite(max_val)) {
        if (tid == 0u) OutTokens[b] = max_idx;
        return;
    }

    float inv_temp = 1.0f / max(temp, 1e-5f);
    float scaled_max = max_val * inv_temp;
    uint top_k = TopKs[b];
    float top_p = TopPs[b];
    float min_p = MinPs[b];

    // 2. Top-K threshold via 4-pass 8-bit radix histogram
    uint top_k_ord = 1u;
    uint top_k_max_v = 0xFFFFFFFFu;
    if (top_k > 0u && top_k < p.vocab_size) {
        if (tid == 0u) {
            sh_prefix = 0u;
            sh_rem = top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < 4u; s++) {
            uint shift = 24u - s * 8u;
            uint pref = sh_prefix;
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint v = tid; v < p.vocab_size; v += 256u) {
                float l = load_elem(Logits, row_off + v, p.logits_dtype) * inv_temp;
                uint ord = float_to_ord(l);
                if (s == 0u || (ord >> (shift + 8u)) == pref) {
                    atomic_fetch_add_explicit(&hist[(ord >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint rem = sh_rem;
                uint chosen = 0u;
                for (int bin = 255; bin >= 0; bin--) {
                    uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                    if (c < rem) {
                        rem -= c;
                    } else {
                        chosen = uint(bin);
                        sh_last_cnt = c;
                        break;
                    }
                }
                sh_prefix = (pref << 8u) | chosen;
                sh_rem = rem;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        top_k_ord = max(sh_prefix, 1u);
        uint rem = sh_rem;
        uint last_cnt = sh_last_cnt;
        if (last_cnt > rem && top_k_ord > 1u) {
            if (tid == 0u) sh_tie_v = 0xFFFFFFFFu;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint seen = 0u;
            for (uint base = 0u; base < p.vocab_size; base += 256u) {
                uint v = base + tid;
                uint is_tie = 0u;
                if (v < p.vocab_size) {
                    float l = load_elem(Logits, row_off + v, p.logits_dtype) * inv_temp;
                    is_tie = (float_to_ord(l) == top_k_ord) ? 1u : 0u;
                }
                uint ws = simd_prefix_inclusive_sum(is_tie);
                if ((tid & 31u) == 31u) scan_sum_u[tid >> 5] = ws;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 32u) {
                    uint w = (tid < 8u) ? scan_sum_u[tid] : 0u;
                    uint ex = simd_prefix_exclusive_sum(w);
                    if (tid < 8u) scan_excl_u[tid] = ex;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint idx = seen + ws + scan_excl_u[tid >> 5];
                if (is_tie != 0u && idx == rem) {
                    sh_tie_v = v;
                }
                uint step_tot = scan_excl_u[7] + scan_sum_u[7];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sh_tie_v != 0xFFFFFFFFu) {
                    top_k_max_v = sh_tie_v;
                    break;
                }
                seen += step_tot;
            }
        }
    }

    // 3. Min-P cutoff
    uint min_p_ord = 1u;
    if (min_p > 0.0f) {
        min_p_ord = max(float_to_ord(scaled_max + log(min_p)), 1u);
    }
    uint base_ord = max(top_k_ord, min_p_ord);
    uint base_max_v = (base_ord == top_k_ord) ? top_k_max_v : 0xFFFFFFFFu;

    // 4. Sum kept exponentials
    float lsum = 0.0f;
    for (uint v = tid; v < p.vocab_size; v += 256u) {
        float l = load_elem(Logits, row_off + v, p.logits_dtype) * inv_temp;
        uint ord = float_to_ord(l);
        if (ord > base_ord || (ord == base_ord && v <= base_max_v)) {
            lsum += exp(l - scaled_max);
        }
    }
    lsum = simd_sum(lsum);
    if ((tid & 31u) == 0u) scan_sum_f[tid >> 5] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float s = (tid < 8u) ? scan_sum_f[tid] : 0.0f;
        s = simd_sum(s);
        if (tid == 0u) sh_scalar = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_exp = sh_scalar;
    if (sum_exp <= 0.0f || !isfinite(sum_exp)) {
        if (tid == 0u) OutTokens[b] = max_idx;
        return;
    }

    // 5. Top-P cutoff via 4-pass 8-bit fixed-point probability radix histogram
    uint final_ord = base_ord;
    uint final_max_v = base_max_v;
    float kept_sum = sum_exp;
    if (top_p > 0.0f && top_p < 1.0f) {
        float scale_q = float(1u << 28) / max(sum_exp, 1e-12f);
        if (tid == 0u) {
            sh_prefix = 0u;
            sh_rem = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < 4u; s++) {
            uint shift = 24u - s * 8u;
            uint pref = sh_prefix;
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint v = tid; v < p.vocab_size; v += 256u) {
                float l = load_elem(Logits, row_off + v, p.logits_dtype) * inv_temp;
                uint ord = float_to_ord(l);
                if (ord > base_ord || (ord == base_ord && v <= base_max_v)) {
                    if (s == 0u || (ord >> (shift + 8u)) == pref) {
                        uint q = uint(exp(l - scaled_max) * scale_q + 0.5f);
                        atomic_fetch_add_explicit(&hist[(ord >> shift) & 0xFFu], max(q, 1u), memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint rem = sh_rem;
                if (s == 0u) {
                    uint tot_q = 0u;
                    for (int bin = 0; bin < 256; bin++) {
                        tot_q += atomic_load_explicit(&hist[bin], memory_order_relaxed);
                    }
                    rem = max(uint(ceil(top_p * float(tot_q))), 1u);
                }
                uint chosen = 0u;
                uint last_q = 1u;
                for (int bin = 255; bin >= 0; bin--) {
                    uint qv = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                    if (qv < rem) {
                        rem -= qv;
                    } else {
                        chosen = uint(bin);
                        last_q = qv;
                        break;
                    }
                }
                sh_prefix = (pref << 8u) | chosen;
                sh_rem = rem;
                sh_last_cnt = last_q;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint top_p_ord = max(sh_prefix, base_ord);
        if (top_p_ord > base_ord) {
            final_ord = top_p_ord;
            final_max_v = 0xFFFFFFFFu;
        }
        // Handle ties at final_ord
        uint rem_q = sh_rem;
        uint last_q = sh_last_cnt;
        if (last_q > rem_q && top_p_ord > 1u) {
            // Count how many tokens have ord == final_ord to derive tie count
            uint lcnt = 0u;
            for (uint v = tid; v < p.vocab_size; v += 256u) {
                float l = load_elem(Logits, row_off + v, p.logits_dtype) * inv_temp;
                uint ord = float_to_ord(l);
                if (ord == final_ord && v <= final_max_v) lcnt++;
            }
            lcnt = simd_sum(lcnt);
            if ((tid & 31u) == 0u) scan_sum_u[tid >> 5] = lcnt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 32u) {
                uint w = (tid < 8u) ? scan_sum_u[tid] : 0u;
                uint tot = simd_sum(w);
                if (tid == 0u) sh_last_cnt = tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_ties = sh_last_cnt;
            if (n_ties > 1u) {
                uint per_q = max(last_q / n_ties, 1u);
                uint keep_ties = max((rem_q + per_q - 1u) / per_q, 1u);
                if (keep_ties < n_ties) {
                    if (tid == 0u) sh_tie_v = 0xFFFFFFFFu;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint seen = 0u;
                    for (uint base = 0u; base < p.vocab_size; base += 256u) {
                        uint v = base + tid;
                        uint is_tie = 0u;
                        if (v < p.vocab_size && v <= final_max_v) {
                            float l = load_elem(Logits, row_off + v, p.logits_dtype) * inv_temp;
                            is_tie = (float_to_ord(l) == final_ord) ? 1u : 0u;
                        }
                        uint ws = simd_prefix_inclusive_sum(is_tie);
                        if ((tid & 31u) == 31u) scan_sum_u[tid >> 5] = ws;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tid < 32u) {
                            uint w = (tid < 8u) ? scan_sum_u[tid] : 0u;
                            uint ex = simd_prefix_exclusive_sum(w);
                            if (tid < 8u) scan_excl_u[tid] = ex;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        uint idx = seen + ws + scan_excl_u[tid >> 5];
                        if (is_tie != 0u && idx == keep_ties) {
                            sh_tie_v = v;
                        }
                        uint step_tot = scan_excl_u[7] + scan_sum_u[7];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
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
        for (uint v = tid; v < p.vocab_size; v += 256u) {
            float l = load_elem(Logits, row_off + v, p.logits_dtype) * inv_temp;
            uint ord = float_to_ord(l);
            if (ord > final_ord || (ord == final_ord && v <= final_max_v)) {
                ks += exp(l - scaled_max);
            }
        }
        ks = simd_sum(ks);
        if ((tid & 31u) == 0u) scan_sum_f[tid >> 5] = ks;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float s = (tid < 8u) ? scan_sum_f[tid] : 0.0f;
            s = simd_sum(s);
            if (tid == 0u) sh_scalar = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kept_sum = max(sh_scalar, 1e-12f);
    }

    // 6. Parallel multinomial draw via 256-wide chunk prefix scan
    float target = splitmix64_f32_metal(Seeds[b]) * kept_sum;
    if (tid == 0u) sh_picked = max_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float running = 0.0f;
    for (uint base = 0u; base < p.vocab_size; base += 256u) {
        uint v = base + tid;
        float pv = 0.0f;
        if (v < p.vocab_size) {
            float l = load_elem(Logits, row_off + v, p.logits_dtype) * inv_temp;
            uint ord = float_to_ord(l);
            if (ord > final_ord || (ord == final_ord && v <= final_max_v)) {
                pv = exp(l - scaled_max);
            }
        }
        float ws = simd_prefix_inclusive_sum(pv);
        if ((tid & 31u) == 31u) scan_sum_f[tid >> 5] = ws;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float w = (tid < 8u) ? scan_sum_f[tid] : 0.0f;
            float ex = simd_prefix_exclusive_sum(w);
            if (tid < 8u) scan_excl_f[tid] = ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float chunk_tot = scan_excl_f[7] + scan_sum_f[7];
        if (running + chunk_tot >= target) {
            float inc = running + ws + scan_excl_f[tid >> 5];
            float prev = inc - pv;
            uint crossed = (pv > 0.0f && prev <= target && inc >= target) ? v : 0xFFFFFFFFu;
            for (ushort off = 16; off > 0; off >>= 1) {
                crossed = min(crossed, simd_shuffle_down(crossed, off));
            }
            if ((tid & 31u) == 0u) scan_sum_u[tid >> 5] = crossed;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint best = 0xFFFFFFFFu;
                for (uint w = 0u; w < 8u; w++) {
                    best = min(best, scan_sum_u[w]);
                }
                if (best != 0xFFFFFFFFu) sh_picked = best;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        running += chunk_tot;
    }
    if (tid == 0u) {
        OutTokens[b] = sh_picked;
    }
}

// ============================================================================
// FlashInfer-Style Split-V + Rejection/Candidate-Sort Sampling (V >= 8192)
// ============================================================================
struct SplitVSampleParams {
    uint batch_size;
    uint vocab_size;
    uint chunk_size;
    uint num_chunks;
    int logits_dtype;
};

constant uint SPLITV_MAX_CAND = 2048u;

inline float splitmix64_open01_metal(ulong x) {
    float u = splitmix64_f32_metal(x);
    return clamp(u, 1e-7f, 1.0f - 1e-7f);
}

// Grid: (num_chunks, batch_size, 1), TG: (256, 1, 1)
// Stats layout per (b, c): slot = b * num_chunks + c
//   stats_f [3 slots per (b,c)]: [0]=max, [1]=sum, [2]=gumbel_v
//   stats_u [2 slots per (b,c)]: [0]=argmax, [1]=gumbel_i
//   row_meta [2 u32 per b]: [0]=cand_cnt, [1]=kept_sum_bits
kernel void sample_splitv_stats_kernel(
    device const uchar* Logits [[buffer(0)]],
    device const float* Temps [[buffer(1)]],
    device float* StatsF [[buffer(2)]],
    device uint* StatsU [[buffer(3)]],
    device atomic_uint* RowMeta [[buffer(4)]],
    constant SplitVSampleParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x;
    uint b = tgid.y;
    if (b >= p.batch_size || c >= p.num_chunks) return;

    if (c == 0u && tid == 0u) {
        atomic_store_explicit(&RowMeta[b * 2u], 0u, memory_order_relaxed);
        atomic_store_explicit(&RowMeta[b * 2u + 1u], 0u, memory_order_relaxed);
    }

    uint row_off = b * p.vocab_size;
    uint c_start = c * p.chunk_size;
    uint c_end = min(c_start + p.chunk_size, p.vocab_size);
    float temp = Temps[b];
    float inv_temp = (temp > 0.0f) ? (1.0f / max(temp, 1e-5f)) : 1.0f;

    float lm = -INFINITY;
    uint li = 0u;
    float ls = 0.0f;
    for (uint v = c_start + tid; v < c_end; v += 256u) {
        float x = load_elem(Logits, row_off + v, p.logits_dtype) * inv_temp;
        if (isfinite(x)) {
            if (x > lm) {
                ls = ls * exp(lm - x) + 1.0f;
                lm = x;
                li = v;
            } else {
                if (x == lm && v < li) li = v;
                ls += exp(x - lm);
            }
        }
    }

    threadgroup float wm[8];
    threadgroup uint wi[8];
    threadgroup float ws[8];

    float m_cur = lm;
    uint i_cur = li;
    for (ushort off = 16; off > 0; off >>= 1) {
        float om = simd_shuffle_down(m_cur, off);
        uint oi = simd_shuffle_down(i_cur, off);
        if (om > m_cur || (om == m_cur && oi < i_cur)) {
            m_cur = om;
            i_cur = oi;
        }
    }
    float sg_max = simd_broadcast(m_cur, 0);
    float sg_sum = simd_sum(isfinite(lm) ? ls * exp(lm - sg_max) : 0.0f);
    if ((tid & 31u) == 0u) {
        uint sg = tid >> 5;
        wm[sg] = sg_max;
        wi[sg] = i_cur;
        ws[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        float mv = (tid < 8u) ? wm[tid] : -INFINITY;
        uint mi = (tid < 8u) ? wi[tid] : 0u;
        float sv = (tid < 8u) ? ws[tid] : 0.0f;
        float mm = mv;
        uint mii = mi;
        for (ushort off = 4; off > 0; off >>= 1) {
            float om = simd_shuffle_down(mm, off);
            uint oi = simd_shuffle_down(mii, off);
            if (om > mm || (om == mm && oi < mii)) {
                mm = om;
                mii = oi;
            }
        }
        float gm = simd_broadcast(mm, 0);
        uint gi = simd_broadcast(mii, 0);
        float gs = simd_sum(isfinite(mv) ? sv * exp(mv - gm) : 0.0f);
        if (tid == 0u) {
            uint slot = b * p.num_chunks + c;
            StatsF[slot * 3u] = gm;
            StatsF[slot * 3u + 1u] = gs;
            StatsF[slot * 3u + 2u] = -INFINITY;
            StatsU[slot * 2u] = gi;
            StatsU[slot * 2u + 1u] = gi;
        }
    }
}

// Grid: (num_chunks, batch_size, 1), TG: (256, 1, 1)
kernel void sample_splitv_compact_kernel(
    device const uchar* Logits [[buffer(0)]],
    device const float* Temps [[buffer(1)]],
    device const float* MinPs [[buffer(2)]],
    device const ulong* Seeds [[buffer(3)]],
    device float* StatsF [[buffer(4)]],
    device uint* StatsU [[buffer(5)]],
    device atomic_uint* RowMeta [[buffer(6)]],
    device float* CandLogits [[buffer(7)]],
    device uint* CandIds [[buffer(8)]],
    device uint* OutTokens [[buffer(9)]],
    constant SplitVSampleParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x;
    uint b = tgid.y;
    if (b >= p.batch_size || c >= p.num_chunks) return;

    threadgroup float tg_row_max;
    threadgroup uint tg_row_idx;
    threadgroup float tg_row_sum;
    threadgroup float warp_f[8];
    threadgroup float warp_g[8];
    threadgroup uint warp_u[8];

    // Reduce <= 64 chunks in first 64 lanes across 2 simdgroups
    float cm = -INFINITY;
    uint ci = 0u;
    float cs = 0.0f;
    if (tid < p.num_chunks) {
        uint slot = b * p.num_chunks + tid;
        cm = StatsF[slot * 3u];
        cs = StatsF[slot * 3u + 1u];
        ci = StatsU[slot * 2u];
    }
    float wm = cm;
    uint wi = ci;
    for (ushort off = 16; off > 0; off >>= 1) {
        float om = simd_shuffle_down(wm, off);
        uint oi = simd_shuffle_down(wi, off);
        if (om > wm || (om == wm && oi < wi)) {
            wm = om;
            wi = oi;
        }
    }
    float sm_sg = simd_broadcast(wm, 0);
    float ss_sg = simd_sum(isfinite(cm) ? cs * exp(cm - sm_sg) : 0.0f);
    if ((tid & 31u) == 0u && tid < 64u) {
        uint sg = tid >> 5;
        warp_f[sg] = sm_sg;
        warp_u[sg] = wi;
        warp_f[sg + 4u] = ss_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m0 = warp_f[0];
        uint i0 = warp_u[0];
        float s0 = warp_f[4];
        if (p.num_chunks > 32u) {
            float m1 = warp_f[1];
            uint i1 = warp_u[1];
            float s1 = warp_f[5];
            if (m1 > m0 || (m1 == m0 && i1 < i0)) {
                tg_row_max = m1;
                tg_row_idx = i1;
                tg_row_sum = s1 + (isfinite(m0) ? s0 * exp(m0 - m1) : 0.0f);
            } else {
                tg_row_max = m0;
                tg_row_idx = i0;
                tg_row_sum = s0 + (isfinite(m1) ? s1 * exp(m1 - m0) : 0.0f);
            }
        } else {
            tg_row_max = m0;
            tg_row_idx = i0;
            tg_row_sum = s0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_max = tg_row_max;
    uint row_idx = tg_row_idx;
    float row_sum = tg_row_sum;
    float temp = Temps[b];
    if (temp <= 0.0f || !isfinite(row_max) || row_sum <= 0.0f) {
        if (c == 0u && tid == 0u) OutTokens[b] = row_idx;
        return;
    }

    float inv_temp = 1.0f / max(temp, 1e-5f);
    float p_max = 1.0f / row_sum;
    float min_p = MinPs[b];
    float min_p_thresh = (min_p > 0.0f) ? (min_p * p_max) : 0.0f;
    float compact_p = max(min_p_thresh, 1e-4f);
    float log_compact = row_max + log(max(compact_p * row_sum, 1e-30f));
    float log_minp = (min_p_thresh > 0.0f) ? (row_max + log(max(min_p_thresh * row_sum, 1e-30f))) : -1e30f;

    ulong seed = Seeds[b];
    uint row_off = b * p.vocab_size;
    uint c_start = c * p.chunk_size;
    uint c_end = min(c_start + p.chunk_size, p.vocab_size);
    uint cand_base = b * SPLITV_MAX_CAND;

    float local_kept = 0.0f;
    float best_g = -INFINITY;
    uint best_gi = row_idx;

    for (uint v = c_start + tid; v < c_end; v += 256u) {
        float l = load_elem(Logits, row_off + v, p.logits_dtype) * inv_temp;
        if (isfinite(l)) {
            if (l >= log_compact) {
                float pv = exp(l - row_max) * p_max;
                local_kept += pv;
                uint dst = atomic_fetch_add_explicit(&RowMeta[b * 2u], 1u, memory_order_relaxed);
                if (dst < SPLITV_MAX_CAND) {
                    CandLogits[cand_base + dst] = l;
                    CandIds[cand_base + dst] = v;
                }
            }
            if (l >= log_minp) {
                float u = splitmix64_open01_metal(seed ^ (ulong(v) * 0x9E3779B97F4A7C15UL));
                float g = l - log(-log(u));
                if (g > best_g || (g == best_g && v < best_gi)) {
                    best_g = g;
                    best_gi = v;
                }
            }
        }
    }

    float sg_kept = simd_sum(local_kept);
    float mg = best_g;
    uint mgi = best_gi;
    for (ushort off = 16; off > 0; off >>= 1) {
        float og = simd_shuffle_down(mg, off);
        uint ogi = simd_shuffle_down(mgi, off);
        if (og > mg || (og == mg && ogi < mgi)) {
            mg = og;
            mgi = ogi;
        }
    }
    if ((tid & 31u) == 0u) {
        uint sg = tid >> 5;
        warp_f[sg] = sg_kept;
        warp_g[sg] = mg;
        warp_u[sg] = mgi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float kv = (tid < 8u) ? warp_f[tid] : 0.0f;
        float tot_kept = simd_sum(kv);
        float gv = (tid < 8u) ? warp_g[tid] : -INFINITY;
        uint gi = (tid < 8u) ? warp_u[tid] : row_idx;
        for (ushort off = 4; off > 0; off >>= 1) {
            float og = simd_shuffle_down(gv, off);
            uint ogi = simd_shuffle_down(gi, off);
            if (og > gv || (og == gv && ogi < gi)) {
                gv = og;
                gi = ogi;
            }
        }
        if (tid == 0u) {
            uint slot = b * p.num_chunks + c;
            StatsF[slot * 3u + 2u] = gv;
            StatsU[slot * 2u + 1u] = gi;
            if (tot_kept > 0.0f) {
                uint old_u = atomic_load_explicit(&RowMeta[b * 2u + 1u], memory_order_relaxed);
                while (true) {
                    uint new_u = as_type<uint>(as_type<float>(old_u) + tot_kept);
                    if (atomic_compare_exchange_weak_explicit(
                        &RowMeta[b * 2u + 1u], &old_u, new_u, memory_order_relaxed, memory_order_relaxed
                    )) {
                        break;
                    }
                }
            }
        }
    }
}

// Grid: (batch_size, 1, 1), TG: (256, 1, 1)
kernel void sample_splitv_finalize_kernel(
    device const float* Temps [[buffer(0)]],
    device const uint* TopKs [[buffer(1)]],
    device const float* TopPs [[buffer(2)]],
    device const float* MinPs [[buffer(3)]],
    device const ulong* Seeds [[buffer(4)]],
    device const float* StatsF [[buffer(5)]],
    device const uint* StatsU [[buffer(6)]],
    device const uint* RowMeta [[buffer(7)]],
    device const float* CandLogits [[buffer(8)]],
    device const uint* CandIds [[buffer(9)]],
    device uint* OutTokens [[buffer(10)]],
    constant SplitVSampleParams& p [[buffer(11)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (b >= p.batch_size) return;

    threadgroup float cand_l[SPLITV_MAX_CAND];
    threadgroup uint cand_i[SPLITV_MAX_CAND];
    threadgroup float wf[8];
    threadgroup uint wu[8];
    threadgroup float scan_sum[8];
    threadgroup float scan_excl[8];
    threadgroup float tg_rmax;
    threadgroup float tg_rsum;
    threadgroup uint tg_ridx;
    threadgroup uint tg_cut;

    float cm = -INFINITY;
    uint ci = 0u;
    float cs = 0.0f;
    float cg = -INFINITY;
    uint cgi = 0u;
    if (tid < p.num_chunks) {
        uint slot = b * p.num_chunks + tid;
        cm = StatsF[slot * 3u];
        cs = StatsF[slot * 3u + 1u];
        cg = StatsF[slot * 3u + 2u];
        ci = StatsU[slot * 2u];
        cgi = StatsU[slot * 2u + 1u];
    }
    float wm = cm;
    uint wi = ci;
    float wg = cg;
    uint wgi = cgi;
    for (ushort off = 16; off > 0; off >>= 1) {
        float om = simd_shuffle_down(wm, off);
        uint oi = simd_shuffle_down(wi, off);
        if (om > wm || (om == wm && oi < wi)) {
            wm = om;
            wi = oi;
        }
        float og = simd_shuffle_down(wg, off);
        uint ogi = simd_shuffle_down(wgi, off);
        if (og > wg || (og == wg && ogi < wgi)) {
            wg = og;
            wgi = ogi;
        }
    }
    float sm_sg = simd_broadcast(wm, 0);
    float ss_sg = simd_sum(isfinite(cm) ? cs * exp(cm - sm_sg) : 0.0f);
    if ((tid & 31u) == 0u && tid < 64u) {
        uint sg = tid >> 5;
        wf[sg] = sm_sg;
        wu[sg] = wi;
        wf[sg + 2u] = ss_sg;
        wf[sg + 4u] = wg;
        wu[sg + 4u] = wgi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m0 = wf[0]; uint i0 = wu[0]; float s0 = wf[2];
        if (p.num_chunks > 32u) {
            float m1 = wf[1]; uint i1 = wu[1]; float s1 = wf[3];
            if (m1 > m0 || (m1 == m0 && i1 < i0)) {
                tg_rmax = m1; tg_ridx = i1;
                tg_rsum = s1 + (isfinite(m0) ? s0 * exp(m0 - m1) : 0.0f);
            } else {
                tg_rmax = m0; tg_ridx = i0;
                tg_rsum = s0 + (isfinite(m1) ? s1 * exp(m1 - m0) : 0.0f);
            }
        } else {
            tg_rmax = m0; tg_ridx = i0; tg_rsum = s0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_max = tg_rmax;
    uint row_idx = tg_ridx;
    float row_sum = tg_rsum;
    float temp = Temps[b];
    if (temp <= 0.0f || !isfinite(row_max) || row_sum <= 0.0f) {
        return;
    }

    uint top_k = TopKs[b];
    float top_p = TopPs[b];
    float min_p = MinPs[b];
    uint cnt = RowMeta[b * 2u];
    float kept_prob = as_type<float>(RowMeta[b * 2u + 1u]);

    bool cand_complete = (cnt > 0u && cnt <= SPLITV_MAX_CAND)
        && (top_p <= 0.0f || top_p >= 1.0f || kept_prob >= top_p)
        && (top_k == 0u || top_k >= p.vocab_size || cnt >= top_k);

    if (!cand_complete) {
        if (tid == 0u) {
            float gbest = wf[4];
            uint gidx = wu[4];
            if (p.num_chunks > 32u && (wf[5] > gbest || (wf[5] == gbest && wu[5] < gidx))) {
                gbest = wf[5];
                gidx = wu[5];
            }
            OutTokens[b] = isfinite(gbest) ? gidx : row_idx;
        }
        return;
    }

    uint n_pad = 256u;
    while (n_pad < cnt) n_pad <<= 1u;
    uint cand_base = b * SPLITV_MAX_CAND;
    for (uint i = tid; i < n_pad; i += 256u) {
        if (i < cnt) {
            cand_l[i] = CandLogits[cand_base + i];
            cand_i[i] = CandIds[cand_base + i];
        } else {
            cand_l[i] = -INFINITY;
            cand_i[i] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= n_pad; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint i = tid; i < n_pad; i += 256u) {
                uint ixj = i ^ j;
                if (ixj > i) {
                    float la = cand_l[i];
                    uint ia = cand_i[i];
                    float lb = cand_l[ixj];
                    uint ib = cand_i[ixj];
                    bool gt = (la > lb) || (la == lb && ia < ib);
                    bool dir_desc = ((i & k) == 0u);
                    if (dir_desc ? !gt : gt) {
                        cand_l[i] = lb; cand_i[i] = ib;
                        cand_l[ixj] = la; cand_i[ixj] = ia;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint keep = (top_k > 0u && top_k < cnt) ? top_k : cnt;
    float m0 = cand_l[0];
    float ksum = 0.0f;
    for (uint i = tid; i < keep; i += 256u) {
        float w = exp(cand_l[i] - m0);
        cand_l[i] = w;
        ksum += w;
    }
    ksum = simd_sum(ksum);
    if ((tid & 31u) == 0u) scan_sum[tid >> 5] = ksum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s = 0.0f;
        for (uint w = 0u; w < 8u; w++) s += scan_sum[w];
        float denom = (top_k > 0u && top_k < p.vocab_size) ? s : row_sum;
        tg_rsum = max(denom, 1e-12f);
        tg_cut = keep;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float denom = tg_rsum;
    float p_thresh = (min_p > 0.0f) ? (min_p / denom) : 0.0f;
    // Apply min_p & top_p truncation across sorted descending probabilities
    if (min_p > 0.0f || (top_p > 0.0f && top_p < 1.0f)) {
        if (tid == 0u) tg_cut = keep;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (min_p > 0.0f) {
            uint first_drop = keep;
            for (uint i = tid; i < keep; i += 256u) {
                float pi = cand_l[i] / denom;
                if (pi < p_thresh) {
                    first_drop = min(first_drop, max(i, 1u));
                    break;
                }
            }
            for (ushort off = 16; off > 0; off >>= 1) first_drop = min(first_drop, simd_shuffle_down(first_drop, off));
            if ((tid & 31u) == 0u) wu[tid >> 5] = first_drop;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint mn = keep;
                for (uint w = 0u; w < 8u; w++) mn = min(mn, wu[w]);
                tg_cut = mn;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            keep = tg_cut;
        }
        if (top_p > 0.0f && top_p < 1.0f) {
            float running_p = 0.0f;
            uint cut_p = keep;
            for (uint base = 0u; base < keep; base += 256u) {
                uint i = base + tid;
                float pi = (i < keep) ? (cand_l[i] / denom) : 0.0f;
                float ws = simd_prefix_inclusive_sum(pi);
                if ((tid & 31u) == 31u) scan_sum[tid >> 5] = ws;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 32u) {
                    float w = (tid < 8u) ? scan_sum[tid] : 0.0f;
                    float ex = simd_prefix_exclusive_sum(w);
                    if (tid < 8u) scan_excl[tid] = ex;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float inc = running_p + ws + scan_excl[tid >> 5];
                uint hit = (i < keep && inc >= top_p) ? (i + 1u) : keep;
                for (ushort off = 16; off > 0; off >>= 1) hit = min(hit, simd_shuffle_down(hit, off));
                if ((tid & 31u) == 0u) wu[tid >> 5] = hit;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint mn = keep;
                    for (uint w = 0u; w < 8u; w++) mn = min(mn, wu[w]);
                    tg_cut = mn;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                cut_p = tg_cut;
                running_p += scan_excl[7] + scan_sum[7];
                if (cut_p < keep || running_p >= top_p) break;
            }
            keep = max(cut_p, 1u);
        }
    }

    float kept_sum_w = 0.0f;
    for (uint i = tid; i < keep; i += 256u) kept_sum_w += cand_l[i];
    kept_sum_w = simd_sum(kept_sum_w);
    if ((tid & 31u) == 0u) scan_sum[tid >> 5] = kept_sum_w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s = 0.0f;
        for (uint w = 0u; w < 8u; w++) s += scan_sum[w];
        tg_rsum = max(s, 1e-12f);
        wu[0] = cand_i[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float target = splitmix64_f32_metal(Seeds[b]) * tg_rsum;
    float running = 0.0f;
    uint picked = wu[0];
    for (uint base = 0u; base < keep; base += 256u) {
        uint i = base + tid;
        float wv = (i < keep) ? cand_l[i] : 0.0f;
        float ws = simd_prefix_inclusive_sum(wv);
        if ((tid & 31u) == 31u) scan_sum[tid >> 5] = ws;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float w = (tid < 8u) ? scan_sum[tid] : 0.0f;
            float ex = simd_prefix_exclusive_sum(w);
            if (tid < 8u) scan_excl[tid] = ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ctot = scan_excl[7] + scan_sum[7];
        if (running + ctot >= target) {
            float inc = running + ws + scan_excl[tid >> 5];
            float prev = inc - wv;
            uint crossed = (wv > 0.0f && prev <= target && inc >= target) ? i : 0xFFFFFFFFu;
            for (ushort off = 16; off > 0; off >>= 1) crossed = min(crossed, simd_shuffle_down(crossed, off));
            if ((tid & 31u) == 0u) wu[tid >> 5] = crossed;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint mn = 0xFFFFFFFFu;
                for (uint w = 0u; w < 8u; w++) mn = min(mn, wu[w]);
                if (mn != 0xFFFFFFFFu) OutTokens[b] = cand_i[mn];
                else OutTokens[b] = cand_i[0];
            }
            return;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        running += ctot;
    }
    if (tid == 0u) OutTokens[b] = picked;
}
