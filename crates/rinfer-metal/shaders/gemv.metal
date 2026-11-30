#include "common.h"

struct GemvParams {
    uint M;
    uint N;
    uint K;
    int a_dtype;
    int b_dtype;
    int out_dtype;
};

// Vectorized GEMV for decode / small M (M <= 4):
// 4 simdgroups per threadgroup (128 threads), 1 simdgroup (32 lanes) per output row n.
// Grid: (ceil(N / 4), M, 1), Threadgroup: (32, 4, 1).
kernel void gemv_generic(
    device const uchar* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint m = tgid.y;
    uint n = tgid.x * 4 + tid.y;
    if (m >= p.M || n >= p.N) return;

    uint lane = tid.x;
    uint a_base = m * p.K;
    uint b_base = n * p.K;

    float sum = 0.0f;
    // Fast vec4 path when types are homogeneous and K divisible by 4
    if (p.a_dtype == DTYPE_BF16 && p.b_dtype == DTYPE_BF16 && (p.K & 3u) == 0u) {
        device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(A + a_base * 2);
        device const bfloat4* b4 = reinterpret_cast<device const bfloat4*>(B + b_base * 2);
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32) {
            float4 va = float4(a4[i]);
            float4 vb = float4(b4[i]);
            sum += dot(va, vb);
        }
    } else if (p.a_dtype == DTYPE_F16 && p.b_dtype == DTYPE_F16 && (p.K & 3u) == 0u) {
        device const half4* a4 = reinterpret_cast<device const half4*>(A + a_base * 2);
        device const half4* b4 = reinterpret_cast<device const half4*>(B + b_base * 2);
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32) {
            float4 va = float4(a4[i]);
            float4 vb = float4(b4[i]);
            sum += dot(va, vb);
        }
    } else if (p.a_dtype == DTYPE_F32 && p.b_dtype == DTYPE_F32 && (p.K & 3u) == 0u) {
        device const float4* a4 = reinterpret_cast<device const float4*>(A + a_base * 4);
        device const float4* b4 = reinterpret_cast<device const float4*>(B + b_base * 4);
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32) {
            sum += dot(a4[i], b4[i]);
        }
    } else {
        for (uint k = lane; k < p.K; k += 32) {
            sum += load_elem(A, a_base + k, p.a_dtype) * load_elem(B, b_base + k, p.b_dtype);
        }
    }

    sum = simd_sum(sum);
    if (lane == 0) {
        store_elem(C, m * p.N + n, p.out_dtype, sum);
    }
}
