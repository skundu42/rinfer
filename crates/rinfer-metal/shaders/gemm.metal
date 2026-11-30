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
// Threadgroup: 128 threads (4 simdgroups, 2x2 layout; each simdgroup computes 16x16 = 2x2 tiles of 8x8).
constant uint BM = 32;
constant uint BN = 32;
constant uint BK = 32;
constant uint PAD = 8; // 32 + 8 = 40 stride (16-byte aligned for 16-bit & 32-bit tiles)

template<typename ElemT, typename SgMat>
inline void gemm_native_impl(
    device const ElemT* A,
    device const ElemT* B,
    device uchar* C,
    constant GemmParams& p,
    threadgroup ElemT* As,
    threadgroup ElemT* Bs,
    threadgroup float* Cs,
    uint2 tgid,
    uint tid_in_tg,
    uint sg_id
) {
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;

    uint sg_m = sg_id >> 1; // 0..1 -> 16 rows
    uint sg_n = sg_id & 1u; // 0..1 -> 16 cols

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++) {
        for (uint j = 0; j < 2; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        for (uint idx = tid_in_tg; idx < BM * BK; idx += 128) {
            uint lr = idx / BK;
            uint lc = idx % BK;
            uint gr = row0 + lr;
            uint gc = k0 + lc;
            As[lr * (BK + PAD) + lc] = (gr < p.M && gc < p.K) ? A[gr * p.K + gc] : ElemT(0.0f);
        }
        for (uint idx = tid_in_tg; idx < BN * BK; idx += 128) {
            uint lr = idx / BK;
            uint lc = idx % BK;
            uint gn = col0 + lr;
            uint gk = k0 + lc;
            Bs[lr * (BK + PAD) + lc] = (gn < p.N && gk < p.K) ? B[gn * p.K + gk] : ElemT(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < BK; ks += 8) {
            SgMat ma[2];
            SgMat mb[2];
            for (uint im = 0; im < 2; im++) {
                uint ar = sg_m * 16 + im * 8;
                simdgroup_load(ma[im], &As[ar * (BK + PAD) + ks], BK + PAD, ulong2(0, 0), false);
            }
            for (uint in = 0; in < 2; in++) {
                uint bn = sg_n * 16 + in * 8;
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
    gemm_native_impl<float, simdgroup_float8x8>(A, B, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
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
    threadgroup half As[BM * (BK + PAD)];
    threadgroup half Bs[BN * (BK + PAD)];
    threadgroup float Cs[BM * BN];
    gemm_native_impl<half, simdgroup_half8x8>(A, B, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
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
    threadgroup bfloat As[BM * (BK + PAD)];
    threadgroup bfloat Bs[BN * (BK + PAD)];
    threadgroup float Cs[BM * BN];
    gemm_native_impl<bfloat, simdgroup_bfloat8x8>(A, B, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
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

// High-throughput vectorized 64x64x32 simdgroup_matrix GEMM for (K & 3) == 0.
// Threadgroup: 128 threads (4 simdgroups in 2x2: each handles 32x32 = 4x4 of 8x8).
// Stages 16 rows at a time in Cs[16 * 64] so total threadgroup memory is 14 KiB (< 16 KiB).
template<typename ElemT, typename Vec4T, typename SgMat>
inline void gemm_vec_64x64_impl(
    device const ElemT* A,
    device const ElemT* B,
    device ElemT* C,
    constant GemmParams& p,
    threadgroup ElemT* As,
    threadgroup ElemT* Bs,
    threadgroup float* Cs,
    uint2 tgid,
    uint tid_in_tg,
    uint sg_id
) {
    const uint BM64 = 64u;
    const uint BN64 = 64u;
    const uint BK32 = 32u;
    const uint STRIDE = 40u; // 32 + 8 padding

    uint row0 = tgid.y * BM64;
    uint col0 = tgid.x * BN64;
    uint sg_m = sg_id >> 1; // 0..1 -> 32 M rows
    uint sg_n = sg_id & 1u; // 0..1 -> 32 N cols

    simdgroup_float8x8 acc[4][4];
    for (uint im = 0; im < 4; im++) {
        for (uint in = 0; in < 4; in++) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint k4_total = p.K >> 2;
    device const Vec4T* A4 = reinterpret_cast<device const Vec4T*>(A);
    device const Vec4T* B4 = reinterpret_cast<device const Vec4T*>(B);

    for (uint k0 = 0; k0 < p.K; k0 += BK32) {
        uint k0_4 = k0 >> 2;
        for (uint s = 0; s < 4u; s++) {
            uint v_idx = tid_in_tg + s * 128u;
            uint lr = v_idx >> 3;
            uint lc4 = v_idx & 7u;
            uint gr = row0 + lr;
            uint gc4 = k0_4 + lc4;
            Vec4T v = (gr < p.M && gc4 < k4_total) ? A4[gr * k4_total + gc4] : Vec4T(ElemT(0.0f));
            threadgroup Vec4T* dst = reinterpret_cast<threadgroup Vec4T*>(&As[lr * STRIDE + lc4 * 4u]);
            *dst = v;
        }
        for (uint s = 0; s < 4u; s++) {
            uint v_idx = tid_in_tg + s * 128u;
            uint lr = v_idx >> 3;
            uint lc4 = v_idx & 7u;
            uint gn = col0 + lr;
            uint gk4 = k0_4 + lc4;
            Vec4T v = (gn < p.N && gk4 < k4_total) ? B4[gn * k4_total + gk4] : Vec4T(ElemT(0.0f));
            threadgroup Vec4T* dst = reinterpret_cast<threadgroup Vec4T*>(&Bs[lr * STRIDE + lc4 * 4u]);
            *dst = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < BK32; ks += 8u) {
            SgMat ma[4];
            SgMat mb[4];
            for (uint im = 0; im < 4u; im++) {
                uint ar = sg_m * 32u + im * 8u;
                simdgroup_load(ma[im], &As[ar * STRIDE + ks], STRIDE, ulong2(0, 0), false);
            }
            for (uint in = 0; in < 4u; in++) {
                uint bn = sg_n * 32u + in * 8u;
                simdgroup_load(mb[in], &Bs[bn * STRIDE + ks], STRIDE, ulong2(0, 0), true);
            }
            for (uint im = 0; im < 4u; im++) {
                for (uint in = 0; in < 4u; in++) {
                    simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint im = 0; im < 4u; im++) {
        for (uint in = 0; in < 4u; in++) {
            uint cr = sg_m * 8u;
            uint cc = sg_n * 32u + in * 8u;
            simdgroup_store(acc[im][in], &Cs[cr * BN64 + cc], BN64, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid_in_tg; idx < 16u * BN64; idx += 128u) {
            uint cs_r = idx >> 6;
            uint lc = idx & 63u;
            uint sg_part = cs_r >> 3;
            uint lr_in_8 = cs_r & 7u;
            uint gr = row0 + sg_part * 32u + im * 8u + lr_in_8;
            uint gc = col0 + lc;
            if (gr < p.M && gc < p.N) {
                C[gr * p.N + gc] = ElemT(Cs[idx]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Tailored 32x64x32 simdgroup_matrix GEMM for 16 < M <= 48 (zero wasted M-tile work).
template<typename ElemT, typename Vec4T, typename SgMat>
inline void gemm_vec_32x64_impl(
    device const ElemT* A,
    device const ElemT* B,
    device ElemT* C,
    constant GemmParams& p,
    threadgroup ElemT* As,
    threadgroup ElemT* Bs,
    threadgroup float* Cs,
    uint2 tgid,
    uint tid_in_tg,
    uint sg_id
) {
    const uint BM32 = 32u;
    const uint BN64 = 64u;
    const uint BK32 = 32u;
    const uint STRIDE = 40u;

    uint row0 = tgid.y * BM32;
    uint col0 = tgid.x * BN64;
    uint sg_m = sg_id >> 1; // 0..1 -> 16 M rows
    uint sg_n = sg_id & 1u; // 0..1 -> 32 N cols

    simdgroup_float8x8 acc[2][4];
    for (uint im = 0; im < 2u; im++) {
        for (uint in = 0; in < 4u; in++) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint k4_total = p.K >> 2;
    device const Vec4T* A4 = reinterpret_cast<device const Vec4T*>(A);
    device const Vec4T* B4 = reinterpret_cast<device const Vec4T*>(B);

    for (uint k0 = 0; k0 < p.K; k0 += BK32) {
        uint k0_4 = k0 >> 2;
        for (uint s = 0; s < 2u; s++) {
            uint v_idx = tid_in_tg + s * 128u;
            uint lr = v_idx >> 3;
            uint lc4 = v_idx & 7u;
            uint gr = row0 + lr;
            uint gc4 = k0_4 + lc4;
            Vec4T v = (gr < p.M && gc4 < k4_total) ? A4[gr * k4_total + gc4] : Vec4T(ElemT(0.0f));
            threadgroup Vec4T* dst = reinterpret_cast<threadgroup Vec4T*>(&As[lr * STRIDE + lc4 * 4u]);
            *dst = v;
        }
        for (uint s = 0; s < 4u; s++) {
            uint v_idx = tid_in_tg + s * 128u;
            uint lr = v_idx >> 3;
            uint lc4 = v_idx & 7u;
            uint gn = col0 + lr;
            uint gk4 = k0_4 + lc4;
            Vec4T v = (gn < p.N && gk4 < k4_total) ? B4[gn * k4_total + gk4] : Vec4T(ElemT(0.0f));
            threadgroup Vec4T* dst = reinterpret_cast<threadgroup Vec4T*>(&Bs[lr * STRIDE + lc4 * 4u]);
            *dst = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < BK32; ks += 8u) {
            SgMat ma[2];
            SgMat mb[4];
            for (uint im = 0; im < 2u; im++) {
                uint ar = sg_m * 16u + im * 8u;
                simdgroup_load(ma[im], &As[ar * STRIDE + ks], STRIDE, ulong2(0, 0), false);
            }
            for (uint in = 0; in < 4u; in++) {
                uint bn = sg_n * 32u + in * 8u;
                simdgroup_load(mb[in], &Bs[bn * STRIDE + ks], STRIDE, ulong2(0, 0), true);
            }
            for (uint im = 0; im < 2u; im++) {
                for (uint in = 0; in < 4u; in++) {
                    simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint im = 0; im < 2u; im++) {
        for (uint in = 0; in < 4u; in++) {
            uint cr = sg_m * 8u;
            uint cc = sg_n * 32u + in * 8u;
            simdgroup_store(acc[im][in], &Cs[cr * BN64 + cc], BN64, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid_in_tg; idx < 16u * BN64; idx += 128u) {
            uint cs_r = idx >> 6;
            uint lc = idx & 63u;
            uint sg_part = cs_r >> 3;
            uint lr_in_8 = cs_r & 7u;
            uint gr = row0 + sg_part * 16u + im * 8u + lr_in_8;
            uint gc = col0 + lc;
            if (gr < p.M && gc < p.N) {
                C[gr * p.N + gc] = ElemT(Cs[idx]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void gemm_bf16_64x64(
    device const bfloat* A [[buffer(0)]],
    device const bfloat* B [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[64u * 40u];
    threadgroup bfloat Bs[64u * 40u];
    threadgroup float Cs[16u * 64u];
    gemm_vec_64x64_impl<bfloat, bfloat4, simdgroup_bfloat8x8>(A, B, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void gemm_bf16_32x64(
    device const bfloat* A [[buffer(0)]],
    device const bfloat* B [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[32u * 40u];
    threadgroup bfloat Bs[64u * 40u];
    threadgroup float Cs[16u * 64u];
    gemm_vec_32x64_impl<bfloat, bfloat4, simdgroup_bfloat8x8>(A, B, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void gemm_f16_64x64(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[64u * 40u];
    threadgroup half Bs[64u * 40u];
    threadgroup float Cs[16u * 64u];
    gemm_vec_64x64_impl<half, half4, simdgroup_half8x8>(A, B, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void gemm_f16_32x64(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[32u * 40u];
    threadgroup half Bs[64u * 40u];
    threadgroup float Cs[16u * 64u];
    gemm_vec_32x64_impl<half, half4, simdgroup_half8x8>(A, B, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}
