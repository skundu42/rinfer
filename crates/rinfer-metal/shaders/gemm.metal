#include "common.h"

struct GemmParams {
    uint M;
    uint N;
    uint K;
    int a_dtype;
    int b_dtype;
    int out_dtype;
};

// Hardware simdgroup_matrix 32x32 tiled GEMM: C[M, N] = A[M, K] * B[N, K]^T
// Threadgroup: 128 threads (4 simdgroups, 2x2 layout of 16x16 tiles).
constant uint BM = 32;
constant uint BN = 32;
constant uint BK = 32;
constant uint PAD = 4; // 32 + 4 = 36 stride to avoid bank conflicts

template<typename TA, typename TB>
inline void gemm_tiled_impl(
    device const TA* A,
    device const TB* B,
    device uchar* C,
    constant GemmParams& p,
    threadgroup float* As,
    threadgroup float* Bs,
    threadgroup float* Cs,
    uint2 tgid,
    uint tid_in_tg,
    uint sg_id
) {
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;

    uint sg_m = sg_id >> 1; // 0 or 1
    uint sg_n = sg_id & 1u; // 0 or 1

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++) {
        for (uint j = 0; j < 2; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        // Cooperatively load BM*BK = 1024 elems with 128 threads -> 8 elems/thread
        for (uint idx = tid_in_tg; idx < BM * BK; idx += 128) {
            uint lr = idx / BK;
            uint lc = idx % BK;
            uint gr = row0 + lr;
            uint gc = k0 + lc;
            float val = (gr < p.M && gc < p.K) ? float(A[gr * p.K + gc]) : 0.0f;
            As[lr * (BK + PAD) + lc] = val;
        }
        // Cooperatively load BN*BK = 1024 elems from B[N, K]
        for (uint idx = tid_in_tg; idx < BN * BK; idx += 128) {
            uint lr = idx / BK;
            uint lc = idx % BK;
            uint gn = col0 + lr;
            uint gk = k0 + lc;
            float val = (gn < p.N && gk < p.K) ? float(B[gn * p.K + gk]) : 0.0f;
            Bs[lr * (BK + PAD) + lc] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_float8x8 ma[2];
            simdgroup_float8x8 mb[2];
            for (uint im = 0; im < 2; im++) {
                uint ar = sg_m * 16 + im * 8;
                simdgroup_load(ma[im], &As[ar * (BK + PAD) + ks], BK + PAD, ulong2(0, 0), false);
            }
            for (uint in = 0; in < 2; in++) {
                uint bn = sg_n * 16 + in * 8;
                // B tile is stored [N, K]; transpose=true loads [K, N] slice!
                simdgroup_load(mb[in], &Bs[bn * (BK + PAD) + ks], BK + PAD, ulong2(0, 0), true);
            }
            for (uint im = 0; im < 2; im++) {
                for (uint in = 0; in < 2; in++) {
                    simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store accumulators to threadgroup staging tile, then bounds-checked global write
    for (uint im = 0; im < 2; im++) {
        for (uint in = 0; in < 2; in++) {
            uint cr = sg_m * 16 + im * 8;
            uint cc = sg_n * 16 + in * 8;
            simdgroup_store(acc[im][in], &Cs[cr * BN + cc], BN, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid_in_tg; idx < BM * BN; idx += 128) {
        uint lr = idx / BN;
        uint lc = idx % BN;
        uint gr = row0 + lr;
        uint gc = col0 + lc;
        if (gr < p.M && gc < p.N) {
            store_elem(C, gr * p.N + gc, p.out_dtype, Cs[idx]);
        }
    }
}

kernel void gemm_f32_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[BM * (BK + PAD)];
    threadgroup float Bs[BN * (BK + PAD)];
    threadgroup float Cs[BM * BN];
    gemm_tiled_impl(A, B, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void gemm_f16_f16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[BM * (BK + PAD)];
    threadgroup float Bs[BN * (BK + PAD)];
    threadgroup float Cs[BM * BN];
    gemm_tiled_impl(A, B, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void gemm_bf16_bf16(
    device const bfloat* A [[buffer(0)]],
    device const bfloat* B [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[BM * (BK + PAD)];
    threadgroup float Bs[BN * (BK + PAD)];
    threadgroup float Cs[BM * BN];
    gemm_tiled_impl(A, B, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

// Generic mixed-dtype GEMM fallback (handles mixed A/B dtypes)
kernel void gemm_mixed(
    device const uchar* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[BM * (BK + PAD)];
    threadgroup float Bs[BN * (BK + PAD)];
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        for (uint idx = tid_in_tg; idx < BM * BK; idx += 128) {
            uint lr = idx / BK;
            uint lc = idx % BK;
            uint gr = row0 + lr;
            uint gc = k0 + lc;
            As[lr * (BK + PAD) + lc] = (gr < p.M && gc < p.K) ? load_elem(A, gr * p.K + gc, p.a_dtype) : 0.0f;
        }
        for (uint idx = tid_in_tg; idx < BN * BK; idx += 128) {
            uint lr = idx / BK;
            uint lc = idx % BK;
            uint gn = col0 + lr;
            uint gk = k0 + lc;
            Bs[lr * (BK + PAD) + lc] = (gn < p.N && gk < p.K) ? load_elem(B, gn * p.K + gk, p.b_dtype) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_float8x8 ma[2];
            simdgroup_float8x8 mb[2];
            for (uint im = 0; im < 2; im++)
                simdgroup_load(ma[im], &As[(sg_m * 16 + im * 8) * (BK + PAD) + ks], BK + PAD, ulong2(0, 0), false);
            for (uint in = 0; in < 2; in++)
                simdgroup_load(mb[in], &Bs[(sg_n * 16 + in * 8) * (BK + PAD) + ks], BK + PAD, ulong2(0, 0), true);
            for (uint im = 0; im < 2; im++)
                for (uint in = 0; in < 2; in++)
                    simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[BM * BN];
    for (uint im = 0; im < 2; im++)
        for (uint in = 0; in < 2; in++)
            simdgroup_store(acc[im][in], &Cs[(sg_m * 16 + im * 8) * BN + (sg_n * 16 + in * 8)], BN, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid_in_tg; idx < BM * BN; idx += 128) {
        uint lr = idx / BN;
        uint lc = idx % BN;
        uint gr = row0 + lr;
        uint gc = col0 + lc;
        if (gr < p.M && gc < p.N) {
            store_elem(C, gr * p.N + gc, p.out_dtype, Cs[idx]);
        }
    }
}
