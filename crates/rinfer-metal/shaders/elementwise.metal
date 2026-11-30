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
