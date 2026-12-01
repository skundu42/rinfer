#include "common.cuh"

__device__ __constant__ uint16_t INKLING2_FP8_E4M3_HALF_BITS[256] = {
    0x0000u, 0x1800u, 0x1C00u, 0x1E00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u, 0x2400u, 0x2480u, 0x2500u, 0x2580u, 0x2600u, 0x2680u, 0x2700u, 0x2780u,
    0x2800u, 0x2880u, 0x2900u, 0x2980u, 0x2A00u, 0x2A80u, 0x2B00u, 0x2B80u, 0x2C00u, 0x2C80u, 0x2D00u, 0x2D80u, 0x2E00u, 0x2E80u, 0x2F00u, 0x2F80u,
    0x3000u, 0x3080u, 0x3100u, 0x3180u, 0x3200u, 0x3280u, 0x3300u, 0x3380u, 0x3400u, 0x3480u, 0x3500u, 0x3580u, 0x3600u, 0x3680u, 0x3700u, 0x3780u,
    0x3800u, 0x3880u, 0x3900u, 0x3980u, 0x3A00u, 0x3A80u, 0x3B00u, 0x3B80u, 0x3C00u, 0x3C80u, 0x3D00u, 0x3D80u, 0x3E00u, 0x3E80u, 0x3F00u, 0x3F80u,
    0x4000u, 0x4080u, 0x4100u, 0x4180u, 0x4200u, 0x4280u, 0x4300u, 0x4380u, 0x4400u, 0x4480u, 0x4500u, 0x4580u, 0x4600u, 0x4680u, 0x4700u, 0x4780u,
    0x4800u, 0x4880u, 0x4900u, 0x4980u, 0x4A00u, 0x4A80u, 0x4B00u, 0x4B80u, 0x4C00u, 0x4C80u, 0x4D00u, 0x4D80u, 0x4E00u, 0x4E80u, 0x4F00u, 0x4F80u,
    0x5000u, 0x5080u, 0x5100u, 0x5180u, 0x5200u, 0x5280u, 0x5300u, 0x5380u, 0x5400u, 0x5480u, 0x5500u, 0x5580u, 0x5600u, 0x5680u, 0x5700u, 0x5780u,
    0x5800u, 0x5880u, 0x5900u, 0x5980u, 0x5A00u, 0x5A80u, 0x5B00u, 0x5B80u, 0x5C00u, 0x5C80u, 0x5D00u, 0x5D80u, 0x5E00u, 0x5E80u, 0x5F00u, 0x7E00u,
    0x8000u, 0x9800u, 0x9C00u, 0x9E00u, 0xA000u, 0xA100u, 0xA200u, 0xA300u, 0xA400u, 0xA480u, 0xA500u, 0xA580u, 0xA600u, 0xA680u, 0xA700u, 0xA780u,
    0xA800u, 0xA880u, 0xA900u, 0xA980u, 0xAA00u, 0xAA80u, 0xAB00u, 0xAB80u, 0xAC00u, 0xAC80u, 0xAD00u, 0xAD80u, 0xAE00u, 0xAE80u, 0xAF00u, 0xAF80u,
    0xB000u, 0xB080u, 0xB100u, 0xB180u, 0xB200u, 0xB280u, 0xB300u, 0xB380u, 0xB400u, 0xB480u, 0xB500u, 0xB580u, 0xB600u, 0xB680u, 0xB700u, 0xB780u,
    0xB800u, 0xB880u, 0xB900u, 0xB980u, 0xBA00u, 0xBA80u, 0xBB00u, 0xBB80u, 0xBC00u, 0xBC80u, 0xBD00u, 0xBD80u, 0xBE00u, 0xBE80u, 0xBF00u, 0xBF80u,
    0xC000u, 0xC080u, 0xC100u, 0xC180u, 0xC200u, 0xC280u, 0xC300u, 0xC380u, 0xC400u, 0xC480u, 0xC500u, 0xC580u, 0xC600u, 0xC680u, 0xC700u, 0xC780u,
    0xC800u, 0xC880u, 0xC900u, 0xC980u, 0xCA00u, 0xCA80u, 0xCB00u, 0xCB80u, 0xCC00u, 0xCC80u, 0xCD00u, 0xCD80u, 0xCE00u, 0xCE80u, 0xCF00u, 0xCF80u,
    0xD000u, 0xD080u, 0xD100u, 0xD180u, 0xD200u, 0xD280u, 0xD300u, 0xD380u, 0xD400u, 0xD480u, 0xD500u, 0xD580u, 0xD600u, 0xD680u, 0xD700u, 0xD780u,
    0xD800u, 0xD880u, 0xD900u, 0xD980u, 0xDA00u, 0xDA80u, 0xDB00u, 0xDB80u, 0xDC00u, 0xDC80u, 0xDD00u, 0xDD80u, 0xDE00u, 0xDE80u, 0xDF00u, 0x7E00u
};

__device__ __constant__ float INKLING2_FP4_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float ink2_fp8_e4m3_to_float(uint8_t bits) {
    return f16_bits_to_f32(INKLING2_FP8_E4M3_HALF_BITS[bits]);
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

    // 1. Compute unweighted RMSNorm inverse for each state s in 0..K
    for (uint32_t s = 0u; s < K; s++) {
        int sdt = (int)((state_dts >> (s * 4u)) & 0xFu);
        float sq = 0.0f;
        size_t row_base = (size_t)ti * H;
        for (uint32_t h = tid; h < H; h += 256u) {
            float v = load_elem(S[s], row_base + h, sdt);
            sq += v * v;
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
    }

    // 2. For each query q, compute softmax weights over the K normalized states
    for (uint32_t qi = 0u; qi < Q; qi++) {
        size_t q_base = (size_t)qi * H;
        for (uint32_t s = 0u; s < K; s++) {
            int sdt = (int)((state_dts >> (s * 4u)) & 0xFu);
            size_t row_base = (size_t)ti * H;
            float dot = 0.0f;
            for (uint32_t h = tid; h < H; h += 256u) {
                dot += load_elem(Queries, q_base + h, q_dt) * load_elem(S[s], row_base + h, sdt);
            }
            float ws = warp_reduce_sum(dot);
            if ((tid & 31u) == 0u) s_red[tid >> 5] = ws;
            __syncthreads();
            if (tid == 0u) {
                float tot = 0.0f;
                for (int w = 0; w < 8; w++) tot += s_red[w];
                s_w[qi][s] = tot * s_inv[s] * scale;
            }
            __syncthreads();
        }
        if (tid == 0u) {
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
    }

    // 3. Weighted mix into Out[qi, ti, h]
    size_t row_base = (size_t)ti * H;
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
    uint8_t* Out,
    uint32_t num_seqs,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t block_size,
    uint32_t max_num_blocks,
    uint32_t sliding_window,
    uint32_t rel_extent,
    float scale,
    float k_scale,
    float v_scale,
    int q_dtype,
    int kv_dtype,
    int r_dtype,
    int sk_dtype,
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
    for (uint32_t i = 0u; i < 8u; i++) {
        q_reg[i] = load_elem(Q, q_base + i, q_dtype);
        acc[i] = 0.0f;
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
            float v = s_acc[0][d] * w0 + s_acc[1][d] * w1 + s_acc[2][d] * w2 + s_acc[3][d] * w3;
            store_elem(Out, q_base + i, out_dtype, v * inv);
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
    float scale,
    float k_scale,
    float v_scale,
    int q_dtype,
    int kv_dtype,
    int r_dtype,
    int sk_dtype,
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
        if (d < head_dim) store_elem(Out, q_base + d, out_dtype, acc[i] * inv);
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
    float scale,
    float k_scale,
    float v_scale,
    int q_dtype,
    int kv_dtype,
    int r_dtype,
    int sk_dtype,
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
        if (d < head_dim) store_elem(Out, q_base + d, out_dtype, acc[i] * inv);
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
            bg += xlo * INKLING2_FP4_E2M1_LUT[(g0 >> (l * 4)) & 0xFu]
                + xhi * INKLING2_FP4_E2M1_LUT[(g1 >> (l * 4)) & 0xFu];
            bu += xlo * INKLING2_FP4_E2M1_LUT[(u0 >> (l * 4)) & 0xFu]
                + xhi * INKLING2_FP4_E2M1_LUT[(u1 >> (l * 4)) & 0xFu];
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
                bs += iv[l] * INKLING2_FP4_E2M1_LUT[(p0 >> (l * 4)) & 0xFu]
                    + iv[8 + l] * INKLING2_FP4_E2M1_LUT[(p1 >> (l * 4)) & 0xFu];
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
// Inkling-2 MoE MXFP8 (Interleaved Gate+Up + Softcapped SwiGLU & Down+Reduce)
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
