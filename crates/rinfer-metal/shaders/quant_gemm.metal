#include "common.h"

struct QuantParams {
    uint M;
    uint N;
    uint K;
    uint group_size;
    uint block_rows;
    uint block_cols;
    uint scale_elems;
    int a_dtype;
    int scale_dtype;
    int out_dtype;
};

constant uint QBM = 32u;
constant uint QBN = 32u;
constant uint QBK = 32u;
constant uint QSTRIDE = 40u;

inline half read_f16_unaligned_gemm(device const uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return as_type<half>(bits);
}

inline void get_scale_min_k4_gemm(uint j, device const uchar* q, thread uchar& sc, thread uchar& mn) {
    if (j < 4u) {
        sc = q[j] & 63u;
        mn = q[j + 4u] & 63u;
    } else {
        sc = (q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4);
        mn = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4);
    }
}

template<typename ElemT>
inline void load_a_tile_32x32(
    device const uchar* A,
    uint row0,
    uint k0,
    uint M,
    uint K,
    int a_dtype,
    threadgroup ElemT* As,
    uint tid_in_tg
) {
    // 128 threads load 32x32 = 1024 elements -> 8 contiguous elements per thread
    uint lr = tid_in_tg >> 2;
    uint lc = (tid_in_tg & 3u) << 3;
    uint gr = row0 + lr;
    uint gc = k0 + lc;
    threadgroup ElemT* dst = &As[lr * QSTRIDE + lc];
    if (gr < M && gc + 7u < K) {
        if (a_dtype == DTYPE_F16) {
            device const half4* ap = reinterpret_cast<device const half4*>(A + (gr * K + gc) * 2u);
            half4 v0 = ap[0];
            half4 v1 = ap[1];
            dst[0] = ElemT(v0.x); dst[1] = ElemT(v0.y); dst[2] = ElemT(v0.z); dst[3] = ElemT(v0.w);
            dst[4] = ElemT(v1.x); dst[5] = ElemT(v1.y); dst[6] = ElemT(v1.z); dst[7] = ElemT(v1.w);
            return;
        } else if (a_dtype == DTYPE_BF16) {
            device const bfloat4* ap = reinterpret_cast<device const bfloat4*>(A + (gr * K + gc) * 2u);
            bfloat4 v0 = ap[0];
            bfloat4 v1 = ap[1];
            dst[0] = ElemT(v0.x); dst[1] = ElemT(v0.y); dst[2] = ElemT(v0.z); dst[3] = ElemT(v0.w);
            dst[4] = ElemT(v1.x); dst[5] = ElemT(v1.y); dst[6] = ElemT(v1.z); dst[7] = ElemT(v1.w);
            return;
        }
    }
    for (uint i = 0u; i < 8u; i++) {
        dst[i] = (gr < M && (gc + i) < K) ? ElemT(load_elem(A, gr * K + gc + i, a_dtype)) : ElemT(0.0f);
    }
}

template<typename SgMat, typename ElemT>
inline void sg_mma_step_trans_b(
    threadgroup ElemT* As,
    threadgroup ElemT* Bs,
    thread simdgroup_float8x8 (&acc)[2][2],
    uint sg_m,
    uint sg_n
) {
    for (uint ks = 0u; ks < QBK; ks += 8u) {
        SgMat ma[2];
        SgMat mb[2];
        for (uint im = 0u; im < 2u; im++) {
            simdgroup_load(ma[im], &As[(sg_m * 16u + im * 8u) * QSTRIDE + ks], QSTRIDE, ulong2(0, 0), false);
        }
        for (uint in = 0u; in < 2u; in++) {
            simdgroup_load(mb[in], &Bs[(sg_n * 16u + in * 8u) * QSTRIDE + ks], QSTRIDE, ulong2(0, 0), true);
        }
        for (uint im = 0u; im < 2u; im++) {
            for (uint in = 0u; in < 2u; in++) {
                simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
            }
        }
    }
}

template<typename SgMat, typename ElemT>
inline void sg_mma_step_direct_b(
    threadgroup ElemT* As,
    threadgroup ElemT* Bs,
    thread simdgroup_float8x8 (&acc)[2][2],
    uint sg_m,
    uint sg_n
) {
    for (uint ks = 0u; ks < QBK; ks += 8u) {
        SgMat ma[2];
        SgMat mb[2];
        for (uint im = 0u; im < 2u; im++) {
            simdgroup_load(ma[im], &As[(sg_m * 16u + im * 8u) * QSTRIDE + ks], QSTRIDE, ulong2(0, 0), false);
        }
        for (uint in = 0u; in < 2u; in++) {
            simdgroup_load(mb[in], &Bs[ks * QSTRIDE + (sg_n * 16u + in * 8u)], QSTRIDE, ulong2(0, 0), false);
        }
        for (uint im = 0u; im < 2u; im++) {
            for (uint in = 0u; in < 2u; in++) {
                simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
            }
        }
    }
}

inline void store_c_tile_32x32(
    thread simdgroup_float8x8 (&acc)[2][2],
    threadgroup float* Cs,
    device uchar* C,
    uint row0,
    uint col0,
    uint M,
    uint N,
    int out_dtype,
    uint tid_in_tg,
    uint sg_id
) {
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    for (uint im = 0u; im < 2u; im++) {
        for (uint in = 0u; in < 2u; in++) {
            simdgroup_store(
                acc[im][in],
                &Cs[(sg_m * 16u + im * 8u) * QBN + (sg_n * 16u + in * 8u)],
                QBN,
                ulong2(0, 0),
                false
            );
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid_in_tg; idx < QBM * QBN; idx += 128u) {
        uint lr = idx / QBN;
        uint lc = idx % QBN;
        uint gr = row0 + lr;
        uint gc = col0 + lc;
        if (gr < M && gc < N) {
            store_elem(C, gr * N + gc, out_dtype, Cs[idx]);
        }
    }
}

// ============================================================================
// Q4_K simdgroup_matrix 32x32x32 GEMM
// ============================================================================
template<typename ElemT, typename SgMat>
inline void quant_gemm_q4_k_impl(
    device const uchar* A,
    device const uchar* W,
    device uchar* C,
    constant QuantParams& p,
    threadgroup ElemT* As,
    threadgroup ElemT* Bs,
    threadgroup float* Cs,
    uint2 tgid,
    uint tid_in_tg,
    uint sg_id
) {
    uint row0 = tgid.y * QBM;
    uint col0 = tgid.x * QBN;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint lr = tid_in_tg >> 2;
    uint lc4 = tid_in_tg & 3u;
    uint gn = col0 + lr;
    uint nb = p.K >> 8;
    uint row_bytes = nb * 144u;
    device const uchar* w_row = (gn < p.N) ? (W + gn * row_bytes) : W;

    simdgroup_float8x8 acc[2][2];
    for (uint im = 0u; im < 2u; im++)
        for (uint in = 0u; in < 2u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint b = 0u; b < nb; b++) {
        device const uchar* blk = w_row + b * 144u;
        float d = (gn < p.N) ? float(reinterpret_cast<device const half*>(blk)[0]) : 0.0f;
        float dmin = (gn < p.N) ? float(reinterpret_cast<device const half*>(blk)[1]) : 0.0f;
        device const uchar* scales = blk + 4u;
        device const uchar* qs = blk + 16u;

        for (uint sub = 0u; sub < 8u; sub++) {
            uint chunk = sub >> 1;
            uint is_hi = sub & 1u;
            uint k0 = b * 256u + sub * 32u;

            load_a_tile_32x32<ElemT>(A, row0, k0, p.M, p.K, p.a_dtype, As, tid_in_tg);

            threadgroup ElemT* b_dst = &Bs[lr * QSTRIDE + lc4 * 8u];
            if (gn < p.N) {
                uchar sc, mn;
                get_scale_min_k4_gemm(sub, scales, sc, mn);
                float d_eff = d * float(sc);
                float m_eff = dmin * float(mn);
                device const uint* qp = reinterpret_cast<device const uint*>(qs + chunk * 32u + lc4 * 8u);
                uint q0 = qp[0];
                uint q1 = qp[1];
                uint shift_hi = is_hi * 4u;
                b_dst[0] = ElemT(d_eff * float((q0 >> shift_hi) & 0xFu) - m_eff);
                b_dst[1] = ElemT(d_eff * float((q0 >> (8u + shift_hi)) & 0xFu) - m_eff);
                b_dst[2] = ElemT(d_eff * float((q0 >> (16u + shift_hi)) & 0xFu) - m_eff);
                b_dst[3] = ElemT(d_eff * float((q0 >> (24u + shift_hi)) & 0xFu) - m_eff);
                b_dst[4] = ElemT(d_eff * float((q1 >> shift_hi) & 0xFu) - m_eff);
                b_dst[5] = ElemT(d_eff * float((q1 >> (8u + shift_hi)) & 0xFu) - m_eff);
                b_dst[6] = ElemT(d_eff * float((q1 >> (16u + shift_hi)) & 0xFu) - m_eff);
                b_dst[7] = ElemT(d_eff * float((q1 >> (24u + shift_hi)) & 0xFu) - m_eff);
            } else {
                for (uint i = 0u; i < 8u; i++) b_dst[i] = ElemT(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sg_mma_step_trans_b<SgMat, ElemT>(As, Bs, acc, sg_m, sg_n);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    store_c_tile_32x32(acc, Cs, C, row0, col0, p.M, p.N, p.out_dtype, tid_in_tg, sg_id);
}

kernel void quant_gemm_q4_k_f16(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM * QSTRIDE];
    threadgroup half Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_q4_k_impl<half, simdgroup_half8x8>(A, W, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void quant_gemm_q4_k_bf16(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[QBM * QSTRIDE];
    threadgroup bfloat Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_q4_k_impl<bfloat, simdgroup_bfloat8x8>(A, W, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void quant_gemm_q4_k_f32(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[QBM * QSTRIDE];
    threadgroup float Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_q4_k_impl<float, simdgroup_float8x8>(A, W, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

// ============================================================================
// Q6_K simdgroup_matrix 32x32x32 GEMM
// ============================================================================
template<typename ElemT, typename SgMat>
inline void quant_gemm_q6_k_impl(
    device const uchar* A,
    device const uchar* W,
    device uchar* C,
    constant QuantParams& p,
    threadgroup ElemT* As,
    threadgroup ElemT* Bs,
    threadgroup float* Cs,
    uint2 tgid,
    uint tid_in_tg,
    uint sg_id
) {
    uint row0 = tgid.y * QBM;
    uint col0 = tgid.x * QBN;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint lr = tid_in_tg >> 2;
    uint lc4 = tid_in_tg & 3u;
    uint gn = col0 + lr;
    uint nb = p.K >> 8;
    uint row_bytes = nb * 210u;
    device const uchar* w_row = (gn < p.N) ? (W + gn * row_bytes) : W;

    simdgroup_float8x8 acc[2][2];
    for (uint im = 0u; im < 2u; im++)
        for (uint in = 0u; in < 2u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint is = lc4 >> 1; // 0 for l in 0..15, 1 for l in 16..31
    uint l0 = lc4 << 3;

    for (uint b = 0u; b < nb; b++) {
        device const uchar* blk = w_row + b * 210u;
        float d = (gn < p.N) ? float(read_f16_unaligned_gemm(blk + 208u)) : 0.0f;

        for (uint sub = 0u; sub < 8u; sub++) {
            uint half_i = sub >> 2;
            uint qtr = sub & 3u;
            uint k0 = b * 256u + sub * 32u;

            load_a_tile_32x32<ElemT>(A, row0, k0, p.M, p.K, p.a_dtype, As, tid_in_tg);

            threadgroup ElemT* b_dst = &Bs[lr * QSTRIDE + l0];
            if (gn < p.N) {
                device const uchar* ql_h = blk + half_i * 64u + (qtr & 1u) * 32u;
                device const uchar* qh_h = blk + 128u + half_i * 32u;
                device const char* sc_h = reinterpret_cast<device const char*>(blk + 192u + half_i * 8u);
                float d_sc = d * float(sc_h[is + qtr * 2u]);
                uint ql_shift = (qtr >= 2u) ? 4u : 0u;
                uint qh_shift = qtr * 2u;
                for (uint i = 0u; i < 8u; i++) {
                    uint l = l0 + i;
                    int q = int(((ql_h[l] >> ql_shift) & 0xFu) | (((qh_h[l] >> qh_shift) & 3u) << 4)) - 32;
                    b_dst[i] = ElemT(d_sc * float(q));
                }
            } else {
                for (uint i = 0u; i < 8u; i++) b_dst[i] = ElemT(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sg_mma_step_trans_b<SgMat, ElemT>(As, Bs, acc, sg_m, sg_n);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    store_c_tile_32x32(acc, Cs, C, row0, col0, p.M, p.N, p.out_dtype, tid_in_tg, sg_id);
}

kernel void quant_gemm_q6_k_f16(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM * QSTRIDE];
    threadgroup half Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_q6_k_impl<half, simdgroup_half8x8>(A, W, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void quant_gemm_q6_k_bf16(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[QBM * QSTRIDE];
    threadgroup bfloat Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_q6_k_impl<bfloat, simdgroup_bfloat8x8>(A, W, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void quant_gemm_q6_k_f32(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[QBM * QSTRIDE];
    threadgroup float Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_q6_k_impl<float, simdgroup_float8x8>(A, W, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

// ============================================================================
// Q4_0 & Q8_0 simdgroup_matrix 32x32x32 GEMM (FP16 staging -> FP32 accumulate)
// ============================================================================
kernel void quant_gemm_q4_0(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM * QSTRIDE];
    threadgroup half Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    uint row0 = tgid.y * QBM;
    uint col0 = tgid.x * QBN;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint lr = tid_in_tg >> 2;
    uint lc4 = tid_in_tg & 3u;
    uint gn = col0 + lr;
    uint nb = p.K >> 5;
    device const uchar* w_row = (gn < p.N) ? (W + gn * nb * 18u) : W;

    simdgroup_float8x8 acc[2][2];
    for (uint im = 0u; im < 2u; im++)
        for (uint in = 0u; in < 2u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint b = 0u; b < nb; b++) {
        uint k0 = b * 32u;
        load_a_tile_32x32<half>(A, row0, k0, p.M, p.K, p.a_dtype, As, tid_in_tg);
        threadgroup half* b_row = &Bs[lr * QSTRIDE];
        if (gn < p.N) {
            device const uchar* blk = w_row + b * 18u;
            float d = float(read_f16_unaligned_gemm(blk));
            device const uchar* qs = blk + 2u;
            uint l0 = lc4 * 4u;
            for (uint i = 0u; i < 4u; i++) {
                uchar q = qs[l0 + i];
                b_row[l0 + i] = half(d * float(int(q & 0xFu) - 8));
                b_row[16u + l0 + i] = half(d * float(int((q >> 4) & 0xFu) - 8));
            }
        } else {
            for (uint i = 0u; i < 4u; i++) {
                b_row[lc4 * 4u + i] = half(0.0f);
                b_row[16u + lc4 * 4u + i] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sg_mma_step_trans_b<simdgroup_half8x8, half>(As, Bs, acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    store_c_tile_32x32(acc, Cs, C, row0, col0, p.M, p.N, p.out_dtype, tid_in_tg, sg_id);
}

kernel void quant_gemm_q8_0(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM * QSTRIDE];
    threadgroup half Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    uint row0 = tgid.y * QBM;
    uint col0 = tgid.x * QBN;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint lr = tid_in_tg >> 2;
    uint lc4 = tid_in_tg & 3u;
    uint gn = col0 + lr;
    uint nb = p.K >> 5;
    device const uchar* w_row = (gn < p.N) ? (W + gn * nb * 34u) : W;

    simdgroup_float8x8 acc[2][2];
    for (uint im = 0u; im < 2u; im++)
        for (uint in = 0u; in < 2u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint b = 0u; b < nb; b++) {
        uint k0 = b * 32u;
        load_a_tile_32x32<half>(A, row0, k0, p.M, p.K, p.a_dtype, As, tid_in_tg);
        threadgroup half* b_dst = &Bs[lr * QSTRIDE + lc4 * 8u];
        if (gn < p.N) {
            device const uchar* blk = w_row + b * 34u;
            float d = float(read_f16_unaligned_gemm(blk));
            device const char* qs = reinterpret_cast<device const char*>(blk + 2u + lc4 * 8u);
            for (uint i = 0u; i < 8u; i++) {
                b_dst[i] = half(d * float(qs[i]));
            }
        } else {
            for (uint i = 0u; i < 8u; i++) b_dst[i] = half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sg_mma_step_trans_b<simdgroup_half8x8, half>(As, Bs, acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    store_c_tile_32x32(acc, Cs, C, row0, col0, p.M, p.N, p.out_dtype, tid_in_tg, sg_id);
}

// ============================================================================
// MXFP4 simdgroup_matrix 32x32x32 GEMM (BK=32 matches 32-weight MXFP4 block)
// ============================================================================
constant float GEMM_FP4_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float gemm_e8m0_to_float(uchar e) {
    if (e == 0u) return as_type<float>(0x00400000u);
    if (e == 255u) return 0.0f;
    return as_type<float>(uint(e) << 23);
}

template<typename ElemT, typename SgMat>
inline void quant_gemm_mxfp4_impl(
    device const uchar* A,
    device const uchar* Blocks,
    device const uchar* Scales,
    device uchar* C,
    constant QuantParams& p,
    threadgroup ElemT* As,
    threadgroup ElemT* Bs,
    threadgroup float* Cs,
    uint2 tgid,
    uint tid_in_tg,
    uint sg_id
) {
    uint row0 = tgid.y * QBM;
    uint col0 = tgid.x * QBN;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint lr = tid_in_tg >> 2;
    uint lc4 = tid_in_tg & 3u;
    uint gn = col0 + lr;
    uint nb = p.K >> 5;
    uint k2 = p.K >> 1;
    device const uint* b_row = (gn < p.N) ? reinterpret_cast<device const uint*>(Blocks + gn * k2) : reinterpret_cast<device const uint*>(Blocks);
    device const uchar* s_row = (gn < p.N) ? (Scales + gn * nb) : Scales;

    simdgroup_float8x8 acc[2][2];
    for (uint im = 0u; im < 2u; im++)
        for (uint in = 0u; in < 2u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint b = 0u; b < nb; b++) {
        uint k0 = b * 32u;
        load_a_tile_32x32<ElemT>(A, row0, k0, p.M, p.K, p.a_dtype, As, tid_in_tg);
        threadgroup ElemT* b_dst = &Bs[lr * QSTRIDE + lc4 * 8u];
        if (gn < p.N) {
            float sc = gemm_e8m0_to_float(s_row[b]);
            uint packed = b_row[b * 4u + lc4];
            b_dst[0] = ElemT(sc * GEMM_FP4_E2M1_LUT[packed & 0xFu]);
            b_dst[1] = ElemT(sc * GEMM_FP4_E2M1_LUT[(packed >> 4) & 0xFu]);
            b_dst[2] = ElemT(sc * GEMM_FP4_E2M1_LUT[(packed >> 8) & 0xFu]);
            b_dst[3] = ElemT(sc * GEMM_FP4_E2M1_LUT[(packed >> 12) & 0xFu]);
            b_dst[4] = ElemT(sc * GEMM_FP4_E2M1_LUT[(packed >> 16) & 0xFu]);
            b_dst[5] = ElemT(sc * GEMM_FP4_E2M1_LUT[(packed >> 20) & 0xFu]);
            b_dst[6] = ElemT(sc * GEMM_FP4_E2M1_LUT[(packed >> 24) & 0xFu]);
            b_dst[7] = ElemT(sc * GEMM_FP4_E2M1_LUT[(packed >> 28) & 0xFu]);
        } else {
            for (uint i = 0u; i < 8u; i++) b_dst[i] = ElemT(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sg_mma_step_trans_b<SgMat, ElemT>(As, Bs, acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    store_c_tile_32x32(acc, Cs, C, row0, col0, p.M, p.N, p.out_dtype, tid_in_tg, sg_id);
}

kernel void quant_gemm_mxfp4_f16(
    device const uchar* A [[buffer(0)]],
    device const uchar* Blocks [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM * QSTRIDE];
    threadgroup half Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_mxfp4_impl<half, simdgroup_half8x8>(A, Blocks, Scales, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void quant_gemm_mxfp4_bf16(
    device const uchar* A [[buffer(0)]],
    device const uchar* Blocks [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[QBM * QSTRIDE];
    threadgroup bfloat Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_mxfp4_impl<bfloat, simdgroup_bfloat8x8>(A, Blocks, Scales, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void quant_gemm_mxfp4_f32(
    device const uchar* A [[buffer(0)]],
    device const uchar* Blocks [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[QBM * QSTRIDE];
    threadgroup float Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_mxfp4_impl<float, simdgroup_float8x8>(A, Blocks, Scales, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

// ============================================================================
// AWQ INT4 simdgroup_matrix 32x32x32 GEMM (direct [BK, BN+8] staging, no B transpose)
// ============================================================================
template<typename ElemT, typename SgMat>
inline void quant_gemm_awq_impl(
    device const uchar* A,
    device const uint* qweight,
    device const uint* qzeros,
    device const uchar* scales,
    device uchar* C,
    constant QuantParams& p,
    threadgroup ElemT* As,
    threadgroup ElemT* Bs,
    threadgroup float* Cs,
    uint2 tgid,
    uint tid_in_tg,
    uint sg_id
) {
    uint row0 = tgid.y * QBM;
    uint col0 = tgid.x * QBN;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint n8 = p.N >> 3;
    uint lk = tid_in_tg >> 2;         // 0..31 (K within tile)
    uint lp = tid_in_tg & 3u;          // 0..3 (pack_col within 32-wide BN tile)
    uint pack_col = (col0 >> 3) + lp;

    simdgroup_float8x8 acc[2][2];
    for (uint im = 0u; im < 2u; im++)
        for (uint in = 0u; in < 2u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += QBK) {
        load_a_tile_32x32<ElemT>(A, row0, k0, p.M, p.K, p.a_dtype, As, tid_in_tg);

        uint gk = k0 + lk;
        threadgroup ElemT* b_dst = &Bs[lk * QSTRIDE + lp * 8u];
        if (gk < p.K && pack_col < n8) {
            uint g = gk / p.group_size;
            uint qw = qweight[gk * n8 + pack_col];
            uint qz = qzeros[g * n8 + pack_col];
            uint cbase = g * p.N + pack_col * 8u;
            b_dst[0] = ElemT(float(int(qw & 0xFu) - int(qz & 0xFu)) * load_elem(scales, cbase, p.scale_dtype));
            b_dst[2] = ElemT(float(int((qw >> 4) & 0xFu) - int((qz >> 4) & 0xFu)) * load_elem(scales, cbase + 2u, p.scale_dtype));
            b_dst[4] = ElemT(float(int((qw >> 8) & 0xFu) - int((qz >> 8) & 0xFu)) * load_elem(scales, cbase + 4u, p.scale_dtype));
            b_dst[6] = ElemT(float(int((qw >> 12) & 0xFu) - int((qz >> 12) & 0xFu)) * load_elem(scales, cbase + 6u, p.scale_dtype));
            b_dst[1] = ElemT(float(int((qw >> 16) & 0xFu) - int((qz >> 16) & 0xFu)) * load_elem(scales, cbase + 1u, p.scale_dtype));
            b_dst[3] = ElemT(float(int((qw >> 20) & 0xFu) - int((qz >> 20) & 0xFu)) * load_elem(scales, cbase + 3u, p.scale_dtype));
            b_dst[5] = ElemT(float(int((qw >> 24) & 0xFu) - int((qz >> 24) & 0xFu)) * load_elem(scales, cbase + 5u, p.scale_dtype));
            b_dst[7] = ElemT(float(int((qw >> 28) & 0xFu) - int((qz >> 28) & 0xFu)) * load_elem(scales, cbase + 7u, p.scale_dtype));
        } else {
            for (uint i = 0u; i < 8u; i++) b_dst[i] = ElemT(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sg_mma_step_direct_b<SgMat, ElemT>(As, Bs, acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    store_c_tile_32x32(acc, Cs, C, row0, col0, p.M, p.N, p.out_dtype, tid_in_tg, sg_id);
}

kernel void quant_gemm_awq_f16(
    device const uchar* A [[buffer(0)]],
    device const uint* qweight [[buffer(1)]],
    device const uint* qzeros [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM * QSTRIDE];
    threadgroup half Bs[QBK * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_awq_impl<half, simdgroup_half8x8>(A, qweight, qzeros, scales, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void quant_gemm_awq_bf16(
    device const uchar* A [[buffer(0)]],
    device const uint* qweight [[buffer(1)]],
    device const uint* qzeros [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[QBM * QSTRIDE];
    threadgroup bfloat Bs[QBK * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_awq_impl<bfloat, simdgroup_bfloat8x8>(A, qweight, qzeros, scales, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void quant_gemm_awq_f32(
    device const uchar* A [[buffer(0)]],
    device const uint* qweight [[buffer(1)]],
    device const uint* qzeros [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[QBM * QSTRIDE];
    threadgroup float Bs[QBK * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_awq_impl<float, simdgroup_float8x8>(A, qweight, qzeros, scales, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

// ============================================================================
// FP8 E4M3FN Weight-Only & W8A8 FP8 simdgroup_matrix 32x32x32 GEMM
// ============================================================================
kernel void quant_gemm_fp8(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const uchar* scale_inv [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM * QSTRIDE];
    threadgroup half Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    uint row0 = tgid.y * QBM;
    uint col0 = tgid.x * QBN;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint lr = tid_in_tg >> 2;
    uint lc = (tid_in_tg & 3u) << 3;
    uint gn = col0 + lr;
    bool block_sc = (p.block_rows != 0u && p.block_cols != 0u);
    uint sc_cols = block_sc ? ((p.K + p.block_cols - 1u) / p.block_cols) : 1u;
    uint rb = block_sc ? (gn / p.block_rows) : 0u;

    simdgroup_float8x8 acc[2][2];
    for (uint im = 0u; im < 2u; im++)
        for (uint in = 0u; in < 2u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += QBK) {
        load_a_tile_32x32<half>(A, row0, k0, p.M, p.K, p.a_dtype, As, tid_in_tg);
        uint gk = k0 + lc;
        threadgroup half* b_dst = &Bs[lr * QSTRIDE + lc];
        if (!block_sc) {
            for (uint i = 0u; i < 8u; i++) {
                b_dst[i] = (gn < p.N && (gk + i) < p.K) ? fp8_e4m3_to_half_lut(W[gn * p.K + gk + i]) : half(0.0f);
            }
        } else {
            for (uint i = 0u; i < 8u; i++) {
                if (gn < p.N && (gk + i) < p.K) {
                    float sc = load_elem(scale_inv, rb * sc_cols + ((gk + i) / p.block_cols), p.scale_dtype);
                    b_dst[i] = half(fp8_e4m3_to_float_lut(W[gn * p.K + gk + i]) * sc);
                } else {
                    b_dst[i] = half(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sg_mma_step_trans_b<simdgroup_half8x8, half>(As, Bs, acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint im = 0u; im < 2u; im++)
        for (uint in = 0u; in < 2u; in++)
            simdgroup_store(
                acc[im][in],
                &Cs[(sg_m * 16u + im * 8u) * QBN + (sg_n * 16u + in * 8u)],
                QBN,
                ulong2(0, 0),
                false
            );
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid_in_tg; idx < QBM * QBN; idx += 128u) {
        uint cr = idx / QBN;
        uint cc = idx % QBN;
        uint gr = row0 + cr;
        uint gc = col0 + cc;
        if (gr < p.M && gc < p.N) {
            float v = Cs[idx];
            if (!block_sc) {
                float w_sc = (p.scale_elems == 1u)
                    ? load_elem(scale_inv, 0u, p.scale_dtype)
                    : load_elem(scale_inv, gc, p.scale_dtype);
                v *= w_sc;
            }
            store_elem(C, gr * p.N + gc, p.out_dtype, v);
        }
    }
}

kernel void matmul_fp8_w8a8_gemm(
    device const uchar* AFp8 [[buffer(0)]],
    device const uchar* AScales [[buffer(1)]],
    device const uchar* WFp8 [[buffer(2)]],
    device const uchar* WScaleInv [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM * QSTRIDE];
    threadgroup half Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    uint row0 = tgid.y * QBM;
    uint col0 = tgid.x * QBN;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint lr = tid_in_tg >> 2;
    uint lc = (tid_in_tg & 3u) << 3;
    uint gr = row0 + lr;
    uint gn = col0 + lr;
    bool block_sc = (p.block_rows != 0u && p.block_cols != 0u);
    uint sc_cols = block_sc ? ((p.K + p.block_cols - 1u) / p.block_cols) : 1u;
    uint rb = block_sc ? (gn / p.block_rows) : 0u;

    simdgroup_float8x8 acc[2][2];
    for (uint im = 0u; im < 2u; im++)
        for (uint in = 0u; in < 2u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += QBK) {
        uint gk = k0 + lc;
        threadgroup half* a_dst = &As[lr * QSTRIDE + lc];
        threadgroup half* b_dst = &Bs[lr * QSTRIDE + lc];
        for (uint i = 0u; i < 8u; i++) {
            a_dst[i] = (gr < p.M && (gk + i) < p.K)
                ? fp8_e4m3_to_half_lut(AFp8[gr * p.K + gk + i])
                : half(0.0f);
            if (gn < p.N && (gk + i) < p.K) {
                if (!block_sc) {
                    b_dst[i] = fp8_e4m3_to_half_lut(WFp8[gn * p.K + gk + i]);
                } else {
                    float w_sc = load_elem(WScaleInv, rb * sc_cols + ((gk + i) / p.block_cols), p.scale_dtype);
                    b_dst[i] = half(fp8_e4m3_to_float_lut(WFp8[gn * p.K + gk + i]) * w_sc);
                }
            } else {
                b_dst[i] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sg_mma_step_trans_b<simdgroup_half8x8, half>(As, Bs, acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint im = 0u; im < 2u; im++)
        for (uint in = 0u; in < 2u; in++)
            simdgroup_store(
                acc[im][in],
                &Cs[(sg_m * 16u + im * 8u) * QBN + (sg_n * 16u + in * 8u)],
                QBN,
                ulong2(0, 0),
                false
            );
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid_in_tg; idx < QBM * QBN; idx += 128u) {
        uint cr = idx / QBN;
        uint cc = idx % QBN;
        uint row_m = row0 + cr;
        uint col_n = col0 + cc;
        if (row_m < p.M && col_n < p.N) {
            float a_sc = load_elem(AScales, row_m, p.a_dtype);
            float w_sc = block_sc
                ? 1.0f
                : ((p.scale_elems == 1u)
                    ? load_elem(WScaleInv, 0u, p.scale_dtype)
                    : load_elem(WScaleInv, col_n, p.scale_dtype));
            store_elem(C, row_m * p.N + col_n, p.out_dtype, Cs[idx] * a_sc * w_sc);
        }
    }
}

// ============================================================================
// High-Throughput 32x64x32 (9<=M<=48) & 64x64x32 (M>48) FP16 Quantized GEMMs
// ============================================================================
constant uint QBM64 = 64u;
constant uint QBN64 = 64u;
constant uint QSTRIDE64 = 40u;

inline void load_a_tile_64x32_f16(
    device const uchar* A,
    uint row0,
    uint k0,
    uint M,
    uint K,
    threadgroup half* As,
    uint tid_in_tg
) {
    uint k4_total = K >> 2;
    uint k0_4 = k0 >> 2;
    device const half4* A4 = reinterpret_cast<device const half4*>(A);
    if ((K & 3u) == 0u && k0 + 32u <= K) {
        for (uint s = 0u; s < 4u; s++) {
            uint v_idx = tid_in_tg + s * 128u;
            uint lr = v_idx >> 3;
            uint lc4 = v_idx & 7u;
            uint gr = row0 + lr;
            half4 v = (gr < M) ? A4[gr * k4_total + k0_4 + lc4] : half4(half(0.0f));
            *reinterpret_cast<threadgroup half4*>(&As[lr * QSTRIDE64 + lc4 * 4u]) = v;
        }
    } else {
        device const half* Ah = reinterpret_cast<device const half*>(A);
        for (uint s = 0u; s < 4u; s++) {
            uint v_idx = tid_in_tg + s * 128u;
            uint lr = v_idx >> 3;
            uint lc = (v_idx & 7u) << 2;
            uint gr = row0 + lr;
            uint gk = k0 + lc;
            threadgroup half* dst = &As[lr * QSTRIDE64 + lc];
            for (uint i = 0u; i < 4u; i++) {
                dst[i] = (gr < M && (gk + i) < K) ? Ah[gr * K + gk + i] : half(0.0f);
            }
        }
    }
}

inline void load_a_tile_32x32_f16(
    device const uchar* A,
    uint row0,
    uint k0,
    uint M,
    uint K,
    threadgroup half* As,
    uint tid_in_tg
) {
    uint k4_total = K >> 2;
    uint k0_4 = k0 >> 2;
    device const half4* A4 = reinterpret_cast<device const half4*>(A);
    for (uint s = 0u; s < 2u; s++) {
        uint v_idx = tid_in_tg + s * 128u;
        uint lr = v_idx >> 3;
        uint lc4 = v_idx & 7u;
        uint gr = row0 + lr;
        half4 v = (gr < M && (k0_4 + lc4) < k4_total) ? A4[gr * k4_total + k0_4 + lc4] : half4(half(0.0f));
        *reinterpret_cast<threadgroup half4*>(&As[lr * QSTRIDE64 + lc4 * 4u]) = v;
    }
}

template<uint TM>
inline void sg_mma_step_n64_trans_b(
    threadgroup half* As,
    threadgroup half* Bs,
    thread simdgroup_float8x8 (&acc)[TM][4],
    uint sg_m,
    uint sg_n
) {
    for (uint ks = 0u; ks < 32u; ks += 8u) {
        simdgroup_half8x8 ma[TM];
        simdgroup_half8x8 mb[4];
        for (uint im = 0u; im < TM; im++) {
            uint ar = sg_m * (TM * 8u) + im * 8u;
            simdgroup_load(ma[im], &As[ar * QSTRIDE64 + ks], QSTRIDE64, ulong2(0, 0), false);
        }
        for (uint in = 0u; in < 4u; in++) {
            uint bn = sg_n * 32u + in * 8u;
            simdgroup_load(mb[in], &Bs[bn * QSTRIDE64 + ks], QSTRIDE64, ulong2(0, 0), true);
        }
        for (uint im = 0u; im < TM; im++) {
            for (uint in = 0u; in < 4u; in++) {
                simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
            }
        }
    }
}

template<uint TM>
inline void store_c_tile_n64(
    thread simdgroup_float8x8 (&acc)[TM][4],
    threadgroup float* Cs,
    device uchar* C,
    uint row0,
    uint col0,
    uint M,
    uint N,
    int out_dtype,
    uint tid_in_tg,
    uint sg_id
) {
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint m_stride = TM * 8u;
    for (uint im = 0u; im < TM; im++) {
        for (uint in = 0u; in < 4u; in++) {
            uint cr = sg_m * 8u;
            uint cc = sg_n * 32u + in * 8u;
            simdgroup_store(acc[im][in], &Cs[cr * QBN64 + cc], QBN64, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid_in_tg; idx < 16u * QBN64; idx += 128u) {
            uint cs_r = idx >> 6;
            uint lc = idx & 63u;
            uint sg_part = cs_r >> 3;
            uint lr_in_8 = cs_r & 7u;
            uint gr = row0 + sg_part * m_stride + im * 8u + lr_in_8;
            uint gc = col0 + lc;
            if (gr < M && gc < N) {
                store_elem(C, gr * N + gc, out_dtype, Cs[idx]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Q4_K: single uint4 load per chunk serves both k0 (low nibbles) and k0+32 (high nibbles)
template<uint BM_T, uint TM>
inline void quant_gemm_q4_k_n64_f16_impl(
    device const uchar* A,
    device const uchar* W,
    device uchar* C,
    constant QuantParams& p,
    threadgroup half* As,
    threadgroup half* Bs,
    threadgroup float* Cs,
    uint2 tgid,
    uint tid_in_tg,
    uint sg_id
) {
    uint row0 = tgid.y * BM_T;
    uint col0 = tgid.x * QBN64;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint lr = tid_in_tg >> 1;   // 0..63
    uint lc = tid_in_tg & 1u;   // 0..1 (16 weights/thread)
    uint gn = col0 + lr;
    uint nb = p.K >> 8;
    bool valid_n = (gn < p.N);
    device const uchar* w_row = valid_n ? (W + gn * (nb * 144u)) : W;

    simdgroup_float8x8 acc[TM][4];
    for (uint im = 0u; im < TM; im++)
        for (uint in = 0u; in < 4u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint b = 0u; b < nb; b++) {
        device const uchar* blk = w_row + b * 144u;
        float d = 0.0f;
        float dmin = 0.0f;
        device const uchar* scales = blk + 4u;
        device const uchar* qs = blk + 16u;
        if (valid_n) {
            half2 dm = reinterpret_cast<device const half2*>(blk)[0];
            d = float(dm.x);
            dmin = float(dm.y);
        }

        for (uint chunk = 0u; chunk < 4u; chunk++) {
            uint k0 = b * 256u + chunk * 64u;
            uint4 qv = uint4(0u);
            float d1 = 0.0f, m1 = 0.0f, d2 = 0.0f, m2 = 0.0f;
            if (valid_n) {
                uchar sc1, mn1, sc2, mn2;
                get_scale_min_k4_gemm(chunk * 2u, scales, sc1, mn1);
                get_scale_min_k4_gemm(chunk * 2u + 1u, scales, sc2, mn2);
                d1 = d * float(sc1);
                m1 = dmin * float(mn1);
                d2 = d * float(sc2);
                m2 = dmin * float(mn2);
                qv = reinterpret_cast<device const uint4*>(qs + chunk * 32u + lc * 16u)[0];
            }

            if (BM_T == 64u) {
                load_a_tile_64x32_f16(A, row0, k0, p.M, p.K, As, tid_in_tg);
            } else {
                load_a_tile_32x32_f16(A, row0, k0, p.M, p.K, As, tid_in_tg);
            }
            threadgroup half* b_dst = &Bs[lr * QSTRIDE64 + lc * 16u];
            if (valid_n) {
                uint qwords[4] = { qv.x, qv.y, qv.z, qv.w };
                for (uint w = 0u; w < 4u; w++) {
                    uint qw = qwords[w];
                    uint o = w * 4u;
                    b_dst[o + 0u] = half(d1 * float(qw & 0xFu) - m1);
                    b_dst[o + 1u] = half(d1 * float((qw >> 8) & 0xFu) - m1);
                    b_dst[o + 2u] = half(d1 * float((qw >> 16) & 0xFu) - m1);
                    b_dst[o + 3u] = half(d1 * float((qw >> 24) & 0xFu) - m1);
                }
            } else {
                for (uint i = 0u; i < 16u; i++) b_dst[i] = half(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sg_mma_step_n64_trans_b<TM>(As, Bs, acc, sg_m, sg_n);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (BM_T == 64u) {
                load_a_tile_64x32_f16(A, row0, k0 + 32u, p.M, p.K, As, tid_in_tg);
            } else {
                load_a_tile_32x32_f16(A, row0, k0 + 32u, p.M, p.K, As, tid_in_tg);
            }
            if (valid_n) {
                uint qwords[4] = { qv.x, qv.y, qv.z, qv.w };
                for (uint w = 0u; w < 4u; w++) {
                    uint qw = qwords[w];
                    uint o = w * 4u;
                    b_dst[o + 0u] = half(d2 * float((qw >> 4) & 0xFu) - m2);
                    b_dst[o + 1u] = half(d2 * float((qw >> 12) & 0xFu) - m2);
                    b_dst[o + 2u] = half(d2 * float((qw >> 20) & 0xFu) - m2);
                    b_dst[o + 3u] = half(d2 * float((qw >> 28) & 0xFu) - m2);
                }
            } else {
                for (uint i = 0u; i < 16u; i++) b_dst[i] = half(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sg_mma_step_n64_trans_b<TM>(As, Bs, acc, sg_m, sg_n);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    store_c_tile_n64<TM>(acc, Cs, C, row0, col0, p.M, p.N, p.out_dtype, tid_in_tg, sg_id);
}

kernel void quant_gemm_q4_k_32x64_f16(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM * QSTRIDE64];
    threadgroup half Bs[QBN64 * QSTRIDE64];
    threadgroup float Cs[16u * QBN64];
    quant_gemm_q4_k_n64_f16_impl<32u, 2u>(A, W, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void quant_gemm_q4_k_64x64_f16(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM64 * QSTRIDE64];
    threadgroup half Bs[QBN64 * QSTRIDE64];
    threadgroup float Cs[16u * QBN64];
    quant_gemm_q4_k_n64_f16_impl<64u, 4u>(A, W, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

// Q6_K: single ushort[8] loads per half_i=0..1 serve all 4 qtr steps from registers
template<uint BM_T, uint TM>
inline void quant_gemm_q6_k_n64_f16_impl(
    device const uchar* A,
    device const uchar* W,
    device uchar* C,
    constant QuantParams& p,
    threadgroup half* As,
    threadgroup half* Bs,
    threadgroup float* Cs,
    uint2 tgid,
    uint tid_in_tg,
    uint sg_id
) {
    uint row0 = tgid.y * BM_T;
    uint col0 = tgid.x * QBN64;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint lr = tid_in_tg >> 1;
    uint lc = tid_in_tg & 1u;
    uint l0 = lc * 16u;
    uint gn = col0 + lr;
    uint nb = p.K >> 8;
    bool valid_n = (gn < p.N);
    device const uchar* w_row = valid_n ? (W + gn * (nb * 210u)) : W;

    simdgroup_float8x8 acc[TM][4];
    for (uint im = 0u; im < TM; im++)
        for (uint in = 0u; in < 4u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint b = 0u; b < nb; b++) {
        device const uchar* blk = w_row + b * 210u;
        float d = valid_n ? float(read_f16_unaligned_gemm(blk + 208u)) : 0.0f;

        for (uint half_i = 0u; half_i < 2u; half_i++) {
            ushort ql0[8];
            ushort ql1[8];
            ushort qh[8];
            ushort sc_w[4];
            if (valid_n) {
                device const ushort* p_ql0 = reinterpret_cast<device const ushort*>(blk + half_i * 64u + l0);
                device const ushort* p_ql1 = reinterpret_cast<device const ushort*>(blk + half_i * 64u + 32u + l0);
                device const ushort* p_qh = reinterpret_cast<device const ushort*>(blk + 128u + half_i * 32u + l0);
                device const ushort* p_sc = reinterpret_cast<device const ushort*>(blk + 192u + half_i * 8u);
                for (uint w = 0u; w < 8u; w++) {
                    ql0[w] = p_ql0[w];
                    ql1[w] = p_ql1[w];
                    qh[w] = p_qh[w];
                }
                for (uint s = 0u; s < 4u; s++) {
                    sc_w[s] = p_sc[s];
                }
            }

            uint sc_shift = lc << 3;
            for (uint qtr = 0u; qtr < 4u; qtr++) {
                uint k0 = b * 256u + (half_i * 4u + qtr) * 32u;
                if (BM_T == 64u) {
                    load_a_tile_64x32_f16(A, row0, k0, p.M, p.K, As, tid_in_tg);
                } else {
                    load_a_tile_32x32_f16(A, row0, k0, p.M, p.K, As, tid_in_tg);
                }

                threadgroup half* b_dst = &Bs[lr * QSTRIDE64 + l0];
                if (valid_n) {
                    float d_sc = d * float(char((sc_w[qtr] >> sc_shift) & 0xFFu));
                    uint ql_shift = (qtr >= 2u) ? 4u : 0u;
                    uint qh_shift = qtr * 2u;
                    bool use_ql1 = ((qtr & 1u) != 0u);
                    for (uint w = 0u; w < 8u; w++) {
                        ushort qlp = use_ql1 ? ql1[w] : ql0[w];
                        ushort qhp = qh[w];
                        uchar ql_a = uchar((qlp & 0xFFu) >> ql_shift) & 0xFu;
                        uchar ql_b = uchar((qlp >> 8) >> ql_shift) & 0xFu;
                        uchar qh_a = uchar((qhp & 0xFFu) >> qh_shift) & 3u;
                        uchar qh_b = uchar((qhp >> 8) >> qh_shift) & 3u;
                        int q_a = int(ql_a | (qh_a << 4)) - 32;
                        int q_b = int(ql_b | (qh_b << 4)) - 32;
                        b_dst[w * 2u] = half(d_sc * float(q_a));
                        b_dst[w * 2u + 1u] = half(d_sc * float(q_b));
                    }
                } else {
                    for (uint i = 0u; i < 16u; i++) b_dst[i] = half(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                sg_mma_step_n64_trans_b<TM>(As, Bs, acc, sg_m, sg_n);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    store_c_tile_n64<TM>(acc, Cs, C, row0, col0, p.M, p.N, p.out_dtype, tid_in_tg, sg_id);
}

kernel void quant_gemm_q6_k_32x64_f16(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM * QSTRIDE64];
    threadgroup half Bs[QBN64 * QSTRIDE64];
    threadgroup float Cs[16u * QBN64];
    quant_gemm_q6_k_n64_f16_impl<32u, 2u>(A, W, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void quant_gemm_q6_k_64x64_f16(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device uchar* C [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM64 * QSTRIDE64];
    threadgroup half Bs[QBN64 * QSTRIDE64];
    threadgroup float Cs[16u * QBN64];
    quant_gemm_q6_k_n64_f16_impl<64u, 4u>(A, W, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void quant_gemm_mxfp4_64x64_f16(
    device const uchar* A [[buffer(0)]],
    device const uchar* Blocks [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM64 * QSTRIDE64];
    threadgroup half Bs[QBN64 * QSTRIDE64];
    threadgroup float Cs[16u * QBN64];
    uint row0 = tgid.y * QBM64;
    uint col0 = tgid.x * QBN64;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint lr = tid_in_tg >> 1;
    uint lc = tid_in_tg & 1u;
    uint gn = col0 + lr;
    uint nb = p.K >> 5;
    uint k2 = p.K >> 1;
    bool valid_n = (gn < p.N);
    device const uint* b_row = valid_n ? reinterpret_cast<device const uint*>(Blocks + gn * k2) : reinterpret_cast<device const uint*>(Blocks);
    device const uchar* s_row = valid_n ? (Scales + gn * nb) : Scales;

    simdgroup_float8x8 acc[4][4];
    for (uint im = 0u; im < 4u; im++)
        for (uint in = 0u; in < 4u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint b = 0u; b < nb; b++) {
        uint k0 = b * 32u;
        load_a_tile_64x32_f16(A, row0, k0, p.M, p.K, As, tid_in_tg);
        threadgroup half* b_dst = &Bs[lr * QSTRIDE64 + lc * 16u];
        if (valid_n) {
            float sc = gemm_e8m0_to_float(s_row[b]);
            uint p0 = b_row[b * 4u + lc * 2u];
            uint p1 = b_row[b * 4u + lc * 2u + 1u];
            for (uint i = 0u; i < 8u; i++) {
                b_dst[i] = half(sc * GEMM_FP4_E2M1_LUT[(p0 >> (i * 4u)) & 0xFu]);
                b_dst[8u + i] = half(sc * GEMM_FP4_E2M1_LUT[(p1 >> (i * 4u)) & 0xFu]);
            }
        } else {
            for (uint i = 0u; i < 16u; i++) b_dst[i] = half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sg_mma_step_n64_trans_b<4u>(As, Bs, acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    store_c_tile_n64<4u>(acc, Cs, C, row0, col0, p.M, p.N, p.out_dtype, tid_in_tg, sg_id);
}

kernel void quant_gemm_fp8_64x64_f16(
    device const uchar* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const uchar* scale_inv [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant QuantParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM64 * QSTRIDE64];
    threadgroup half Bs[QBN64 * QSTRIDE64];
    threadgroup float Cs[16u * QBN64];
    uint row0 = tgid.y * QBM64;
    uint col0 = tgid.x * QBN64;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint lr = tid_in_tg >> 1;
    uint lc = tid_in_tg & 1u;
    uint gn = col0 + lr;
    bool valid_n = (gn < p.N);
    bool block_sc = (p.block_rows != 0u && p.block_cols != 0u);
    uint sc_cols = block_sc ? ((p.K + p.block_cols - 1u) / p.block_cols) : 1u;
    uint rb = block_sc ? (gn / p.block_rows) : 0u;

    simdgroup_float8x8 acc[4][4];
    for (uint im = 0u; im < 4u; im++)
        for (uint in = 0u; in < 4u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        load_a_tile_64x32_f16(A, row0, k0, p.M, p.K, As, tid_in_tg);
        uint gk = k0 + lc * 16u;
        threadgroup half* b_dst = &Bs[lr * QSTRIDE64 + lc * 16u];
        if (!block_sc) {
            for (uint i = 0u; i < 16u; i++) {
                b_dst[i] = (valid_n && (gk + i) < p.K) ? fp8_e4m3_to_half_lut(W[gn * p.K + gk + i]) : half(0.0f);
            }
        } else {
            for (uint i = 0u; i < 16u; i++) {
                if (valid_n && (gk + i) < p.K) {
                    float sc = load_elem(scale_inv, rb * sc_cols + ((gk + i) / p.block_cols), p.scale_dtype);
                    b_dst[i] = half(fp8_e4m3_to_float_lut(W[gn * p.K + gk + i]) * sc);
                } else {
                    b_dst[i] = half(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sg_mma_step_n64_trans_b<4u>(As, Bs, acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint im = 0u; im < 4u; im++) {
        for (uint in = 0u; in < 4u; in++) {
            uint cr = sg_m * 8u;
            uint cc = sg_n * 32u + in * 8u;
            simdgroup_store(acc[im][in], &Cs[cr * QBN64 + cc], QBN64, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid_in_tg; idx < 16u * QBN64; idx += 128u) {
            uint cs_r = idx >> 6;
            uint lc_out = idx & 63u;
            uint sg_part = cs_r >> 3;
            uint lr_in_8 = cs_r & 7u;
            uint gr = row0 + sg_part * 32u + im * 8u + lr_in_8;
            uint gc = col0 + lc_out;
            if (gr < p.M && gc < p.N) {
                float v = Cs[idx];
                if (!block_sc) {
                    float w_sc = (p.scale_elems == 1u)
                        ? load_elem(scale_inv, 0u, p.scale_dtype)
                        : load_elem(scale_inv, gc, p.scale_dtype);
                    v *= w_sc;
                }
                store_elem(C, gr * p.N + gc, p.out_dtype, v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// MLX Affine INT4 simdgroup_matrix 32x64x32, 64x64x32 & 32x32x32 GEMM
// ============================================================================
template<typename ElemT, typename Vec4T>
inline void load_a_tile_64x32_gen(
    device const uchar* A,
    uint row0,
    uint k0,
    uint M,
    uint K,
    threadgroup ElemT* As,
    uint tid_in_tg
) {
    uint k4_total = K >> 2;
    uint k0_4 = k0 >> 2;
    device const Vec4T* A4 = reinterpret_cast<device const Vec4T*>(A);
    if ((K & 3u) == 0u && k0 + 32u <= K) {
        for (uint s = 0u; s < 4u; s++) {
            uint v_idx = tid_in_tg + s * 128u;
            uint lr = v_idx >> 3;
            uint lc4 = v_idx & 7u;
            uint gr = row0 + lr;
            Vec4T v = (gr < M) ? A4[gr * k4_total + k0_4 + lc4] : Vec4T(ElemT(0.0f));
            *reinterpret_cast<threadgroup Vec4T*>(&As[lr * QSTRIDE64 + lc4 * 4u]) = v;
        }
    } else {
        device const ElemT* Ah = reinterpret_cast<device const ElemT*>(A);
        for (uint s = 0u; s < 4u; s++) {
            uint v_idx = tid_in_tg + s * 128u;
            uint lr = v_idx >> 3;
            uint lc = (v_idx & 7u) << 2;
            uint gr = row0 + lr;
            uint gk = k0 + lc;
            threadgroup ElemT* dst = &As[lr * QSTRIDE64 + lc];
            for (uint i = 0u; i < 4u; i++) {
                dst[i] = (gr < M && (gk + i) < K) ? Ah[gr * K + gk + i] : ElemT(0.0f);
            }
        }
    }
}

template<typename ElemT, typename Vec4T>
inline void load_a_tile_32x32_gen(
    device const uchar* A,
    uint row0,
    uint k0,
    uint M,
    uint K,
    threadgroup ElemT* As,
    uint tid_in_tg
) {
    uint k4_total = K >> 2;
    uint k0_4 = k0 >> 2;
    device const Vec4T* A4 = reinterpret_cast<device const Vec4T*>(A);
    for (uint s = 0u; s < 2u; s++) {
        uint v_idx = tid_in_tg + s * 128u;
        uint lr = v_idx >> 3;
        uint lc4 = v_idx & 7u;
        uint gr = row0 + lr;
        Vec4T v = (gr < M && (k0_4 + lc4) < k4_total) ? A4[gr * k4_total + k0_4 + lc4] : Vec4T(ElemT(0.0f));
        *reinterpret_cast<threadgroup Vec4T*>(&As[lr * QSTRIDE64 + lc4 * 4u]) = v;
    }
}

template<typename ElemT, typename SgMat, uint TM>
inline void sg_mma_step_n64_trans_b_gen(
    threadgroup ElemT* As,
    threadgroup ElemT* Bs,
    thread simdgroup_float8x8 (&acc)[TM][4],
    uint sg_m,
    uint sg_n
) {
    for (uint ks = 0u; ks < 32u; ks += 8u) {
        SgMat ma[TM];
        SgMat mb[4];
        for (uint im = 0u; im < TM; im++) {
            uint ar = sg_m * (TM * 8u) + im * 8u;
            simdgroup_load(ma[im], &As[ar * QSTRIDE64 + ks], QSTRIDE64, ulong2(0, 0), false);
        }
        for (uint in = 0u; in < 4u; in++) {
            uint bn = sg_n * 32u + in * 8u;
            simdgroup_load(mb[in], &Bs[bn * QSTRIDE64 + ks], QSTRIDE64, ulong2(0, 0), true);
        }
        for (uint im = 0u; im < TM; im++) {
            for (uint in = 0u; in < 4u; in++) {
                simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
            }
        }
    }
}

template<typename ElemT, typename Vec4T, typename SgMat, uint BM_T, uint TM>
inline void quant_gemm_affine4_n64_impl(
    device const uchar* A,
    device const uint* QWeight,
    device const uchar* Scales,
    device const uchar* Biases,
    device uchar* C,
    constant QuantParams& p,
    threadgroup ElemT* As,
    threadgroup ElemT* Bs,
    threadgroup float* Cs,
    uint2 tgid,
    uint tid_in_tg,
    uint sg_id
) {
    uint row0 = tgid.y * BM_T;
    uint col0 = tgid.x * QBN64;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint lr = tid_in_tg >> 1;   // 0..63
    uint lc = tid_in_tg & 1u;   // 0..1 (16 weights/thread = 2 uint words)
    uint gn = col0 + lr;
    uint k8 = p.K >> 3;
    uint ng = p.K / p.group_size;
    bool valid_n = (gn < p.N);
    device const uint* qw_row = valid_n ? (QWeight + gn * k8) : QWeight;
    uint g_base = valid_n ? (gn * ng) : 0u;

    simdgroup_float8x8 acc[TM][4];
    for (uint im = 0u; im < TM; im++)
        for (uint in = 0u; in < 4u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (BM_T == 64u) {
            load_a_tile_64x32_gen<ElemT, Vec4T>(A, row0, k0, p.M, p.K, As, tid_in_tg);
        } else {
            load_a_tile_32x32_gen<ElemT, Vec4T>(A, row0, k0, p.M, p.K, As, tid_in_tg);
        }
        threadgroup ElemT* b_dst = &Bs[lr * QSTRIDE64 + lc * 16u];
        if (valid_n) {
            uint gk = k0 + lc * 16u;
            uint g_idx = g_base + (gk / p.group_size);
            float sc = load_elem(Scales, g_idx, p.scale_dtype);
            float bi = load_elem(Biases, g_idx, p.block_cols);
            uint w_off = (k0 >> 3) + lc * 2u;
            uint qw0 = qw_row[w_off];
            uint qw1 = qw_row[w_off + 1u];
            for (uint j = 0u; j < 8u; j++) {
                b_dst[j] = ElemT(sc * float((qw0 >> (j * 4u)) & 0xFu) + bi);
                b_dst[8u + j] = ElemT(sc * float((qw1 >> (j * 4u)) & 0xFu) + bi);
            }
        } else {
            for (uint i = 0u; i < 16u; i++) b_dst[i] = ElemT(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sg_mma_step_n64_trans_b_gen<ElemT, SgMat, TM>(As, Bs, acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    store_c_tile_n64<TM>(acc, Cs, C, row0, col0, p.M, p.N, p.out_dtype, tid_in_tg, sg_id);
}

kernel void quant_gemm_affine4_32x64_bf16(
    device const uchar* A [[buffer(0)]],
    device const uint* QWeight [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device const uchar* Biases [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[QBM * QSTRIDE64];
    threadgroup bfloat Bs[QBN64 * QSTRIDE64];
    threadgroup float Cs[16u * QBN64];
    quant_gemm_affine4_n64_impl<bfloat, bfloat4, simdgroup_bfloat8x8, 32u, 2u>(
        A, QWeight, Scales, Biases, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id
    );
}

kernel void quant_gemm_affine4_64x64_bf16(
    device const uchar* A [[buffer(0)]],
    device const uint* QWeight [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device const uchar* Biases [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[QBM64 * QSTRIDE64];
    threadgroup bfloat Bs[QBN64 * QSTRIDE64];
    threadgroup float Cs[16u * QBN64];
    quant_gemm_affine4_n64_impl<bfloat, bfloat4, simdgroup_bfloat8x8, 64u, 4u>(
        A, QWeight, Scales, Biases, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id
    );
}

kernel void quant_gemm_affine4_32x64_f16(
    device const uchar* A [[buffer(0)]],
    device const uint* QWeight [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device const uchar* Biases [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM * QSTRIDE64];
    threadgroup half Bs[QBN64 * QSTRIDE64];
    threadgroup float Cs[16u * QBN64];
    quant_gemm_affine4_n64_impl<half, half4, simdgroup_half8x8, 32u, 2u>(
        A, QWeight, Scales, Biases, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id
    );
}

kernel void quant_gemm_affine4_64x64_f16(
    device const uchar* A [[buffer(0)]],
    device const uint* QWeight [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device const uchar* Biases [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM64 * QSTRIDE64];
    threadgroup half Bs[QBN64 * QSTRIDE64];
    threadgroup float Cs[16u * QBN64];
    quant_gemm_affine4_n64_impl<half, half4, simdgroup_half8x8, 64u, 4u>(
        A, QWeight, Scales, Biases, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id
    );
}

kernel void quant_gemm_affine4_f32(
    device const uchar* A [[buffer(0)]],
    device const uint* QWeight [[buffer(1)]],
    device const uchar* Scales [[buffer(2)]],
    device const uchar* Biases [[buffer(3)]],
    device uchar* C [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[QBM * QSTRIDE];
    threadgroup float Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    uint row0 = tgid.y * QBM;
    uint col0 = tgid.x * QBN;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint lr = tid_in_tg >> 2;
    uint lc4 = tid_in_tg & 3u;
    uint gn = col0 + lr;
    uint k8 = p.K >> 3;
    uint ng = p.K / p.group_size;
    bool valid_n = (gn < p.N);
    device const uint* qw_row = valid_n ? (QWeight + gn * k8) : QWeight;
    uint g_base = valid_n ? (gn * ng) : 0u;

    simdgroup_float8x8 acc[2][2];
    for (uint im = 0u; im < 2u; im++)
        for (uint in = 0u; in < 2u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += QBK) {
        load_a_tile_32x32<float>(A, row0, k0, p.M, p.K, p.a_dtype, As, tid_in_tg);
        threadgroup float* b_dst = &Bs[lr * QSTRIDE + lc4 * 8u];
        if (valid_n) {
            uint gk = k0 + lc4 * 8u;
            uint g_idx = g_base + (gk / p.group_size);
            float sc = load_elem(Scales, g_idx, p.scale_dtype);
            float bi = load_elem(Biases, g_idx, p.block_cols);
            uint qw = qw_row[gk >> 3];
            for (uint j = 0u; j < 8u; j++) {
                b_dst[j] = sc * float((qw >> (j * 4u)) & 0xFu) + bi;
            }
        } else {
            for (uint j = 0u; j < 8u; j++) b_dst[j] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sg_mma_step_trans_b<simdgroup_float8x8, float>(As, Bs, acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    store_c_tile_32x32(acc, Cs, C, row0, col0, p.M, p.N, p.out_dtype, tid_in_tg, sg_id);
}

// ============================================================================
// NVIDIA NVFP4 simdgroup_matrix 32x32x32 GEMM (16-weight FP8-E4M3 sub-blocks)
// ============================================================================
struct NvFp4Params {
    uint M;
    uint N;
    uint K;
    float tensor_scale;
    int a_dtype;
    int out_dtype;
};

template<typename ElemT, typename SgMat>
inline void quant_gemm_nvfp4_impl(
    device const uchar* A,
    device const uchar* QData,
    device const uchar* BlockScales,
    device uchar* C,
    constant NvFp4Params& p,
    threadgroup ElemT* As,
    threadgroup ElemT* Bs,
    threadgroup float* Cs,
    uint2 tgid,
    uint tid_in_tg,
    uint sg_id
) {
    uint row0 = tgid.y * QBM;
    uint col0 = tgid.x * QBN;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint lr = tid_in_tg >> 2;
    uint lc4 = tid_in_tg & 3u;
    uint gn = col0 + lr;
    uint nb = p.K >> 4;
    uint k2 = p.K >> 1;
    bool valid_n = (gn < p.N);
    device const uint* qd_row = valid_n ? reinterpret_cast<device const uint*>(QData + gn * k2) : reinterpret_cast<device const uint*>(QData);
    device const uchar* sc_row = valid_n ? (BlockScales + gn * nb) : BlockScales;

    simdgroup_float8x8 acc[2][2];
    for (uint im = 0u; im < 2u; im++)
        for (uint in = 0u; in < 2u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += QBK) {
        load_a_tile_32x32<ElemT>(A, row0, k0, p.M, p.K, p.a_dtype, As, tid_in_tg);
        threadgroup ElemT* b_dst = &Bs[lr * QSTRIDE + lc4 * 8u];
        if (valid_n) {
            uint gk = k0 + lc4 * 8u;
            uint b_idx = gk >> 4;
            float sc = fp8_e4m3_to_float(sc_row[b_idx]) * p.tensor_scale;
            uint packed = qd_row[gk >> 3];
            b_dst[0] = ElemT(sc * GEMM_FP4_E2M1_LUT[packed & 0xFu]);
            b_dst[1] = ElemT(sc * GEMM_FP4_E2M1_LUT[(packed >> 4) & 0xFu]);
            b_dst[2] = ElemT(sc * GEMM_FP4_E2M1_LUT[(packed >> 8) & 0xFu]);
            b_dst[3] = ElemT(sc * GEMM_FP4_E2M1_LUT[(packed >> 12) & 0xFu]);
            b_dst[4] = ElemT(sc * GEMM_FP4_E2M1_LUT[(packed >> 16) & 0xFu]);
            b_dst[5] = ElemT(sc * GEMM_FP4_E2M1_LUT[(packed >> 20) & 0xFu]);
            b_dst[6] = ElemT(sc * GEMM_FP4_E2M1_LUT[(packed >> 24) & 0xFu]);
            b_dst[7] = ElemT(sc * GEMM_FP4_E2M1_LUT[(packed >> 28) & 0xFu]);
        } else {
            for (uint i = 0u; i < 8u; i++) b_dst[i] = ElemT(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sg_mma_step_trans_b<SgMat, ElemT>(As, Bs, acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    store_c_tile_32x32(acc, Cs, C, row0, col0, p.M, p.N, p.out_dtype, tid_in_tg, sg_id);
}

kernel void quant_gemm_nvfp4_f16(
    device const uchar* A [[buffer(0)]],
    device const uchar* QData [[buffer(1)]],
    device const uchar* BlockScales [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant NvFp4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM * QSTRIDE];
    threadgroup half Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_nvfp4_impl<half, simdgroup_half8x8>(A, QData, BlockScales, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void quant_gemm_nvfp4_bf16(
    device const uchar* A [[buffer(0)]],
    device const uchar* QData [[buffer(1)]],
    device const uchar* BlockScales [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant NvFp4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[QBM * QSTRIDE];
    threadgroup bfloat Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_nvfp4_impl<bfloat, simdgroup_bfloat8x8>(A, QData, BlockScales, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void quant_gemm_nvfp4_f32(
    device const uchar* A [[buffer(0)]],
    device const uchar* QData [[buffer(1)]],
    device const uchar* BlockScales [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant NvFp4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[QBM * QSTRIDE];
    threadgroup float Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_nvfp4_impl<float, simdgroup_float8x8>(A, QData, BlockScales, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

// ============================================================================
// High-Throughput 64x64x32 FP16 NVFP4 simdgroup_matrix GEMM
// ============================================================================
kernel void quant_gemm_nvfp4_64x64_f16(
    device const uchar* A [[buffer(0)]],
    device const uchar* QData [[buffer(1)]],
    device const uchar* BlockScales [[buffer(2)]],
    device uchar* C [[buffer(3)]],
    constant NvFp4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM64 * QSTRIDE64];
    threadgroup half Bs[QBN64 * QSTRIDE64];
    threadgroup float Cs[16u * QBN64];
    uint row0 = tgid.y * QBM64;
    uint col0 = tgid.x * QBN64;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint lr = tid_in_tg >> 1;
    uint lc = tid_in_tg & 1u;
    uint gn = col0 + lr;
    uint nb = p.K >> 4;
    uint k2 = p.K >> 1;
    bool valid_n = (gn < p.N);
    device const uint* qd_row = valid_n
        ? reinterpret_cast<device const uint*>(QData + gn * k2)
        : reinterpret_cast<device const uint*>(QData);
    device const uchar* sc_row = valid_n ? (BlockScales + gn * nb) : BlockScales;

    simdgroup_float8x8 acc[4][4];
    for (uint im = 0u; im < 4u; im++)
        for (uint in = 0u; in < 4u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += QBK) {
        load_a_tile_64x32_f16(A, row0, k0, p.M, p.K, As, tid_in_tg);
        threadgroup half* b_dst = &Bs[lr * QSTRIDE64 + lc * 16u];
        if (valid_n) {
            uint b_idx = (k0 >> 4) + lc;
            float sc = fp8_e4m3_to_float(sc_row[b_idx]) * p.tensor_scale;
            uint w_base = (k0 >> 3) + lc * 2u;
            uint pk0 = qd_row[w_base];
            uint pk1 = qd_row[w_base + 1u];
            b_dst[0]  = half(sc * GEMM_FP4_E2M1_LUT[pk0 & 0xFu]);
            b_dst[1]  = half(sc * GEMM_FP4_E2M1_LUT[(pk0 >> 4) & 0xFu]);
            b_dst[2]  = half(sc * GEMM_FP4_E2M1_LUT[(pk0 >> 8) & 0xFu]);
            b_dst[3]  = half(sc * GEMM_FP4_E2M1_LUT[(pk0 >> 12) & 0xFu]);
            b_dst[4]  = half(sc * GEMM_FP4_E2M1_LUT[(pk0 >> 16) & 0xFu]);
            b_dst[5]  = half(sc * GEMM_FP4_E2M1_LUT[(pk0 >> 20) & 0xFu]);
            b_dst[6]  = half(sc * GEMM_FP4_E2M1_LUT[(pk0 >> 24) & 0xFu]);
            b_dst[7]  = half(sc * GEMM_FP4_E2M1_LUT[(pk0 >> 28) & 0xFu]);
            b_dst[8]  = half(sc * GEMM_FP4_E2M1_LUT[pk1 & 0xFu]);
            b_dst[9]  = half(sc * GEMM_FP4_E2M1_LUT[(pk1 >> 4) & 0xFu]);
            b_dst[10] = half(sc * GEMM_FP4_E2M1_LUT[(pk1 >> 8) & 0xFu]);
            b_dst[11] = half(sc * GEMM_FP4_E2M1_LUT[(pk1 >> 12) & 0xFu]);
            b_dst[12] = half(sc * GEMM_FP4_E2M1_LUT[(pk1 >> 16) & 0xFu]);
            b_dst[13] = half(sc * GEMM_FP4_E2M1_LUT[(pk1 >> 20) & 0xFu]);
            b_dst[14] = half(sc * GEMM_FP4_E2M1_LUT[(pk1 >> 24) & 0xFu]);
            b_dst[15] = half(sc * GEMM_FP4_E2M1_LUT[(pk1 >> 28) & 0xFu]);
        } else {
            for (uint i = 0u; i < 16u; i++) b_dst[i] = half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sg_mma_step_n64_trans_b<4u>(As, Bs, acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    store_c_tile_n64<4u>(acc, Cs, C, row0, col0, p.M, p.N, p.out_dtype, tid_in_tg, sg_id);
}

// ============================================================================
// GPTQ INT4 simdgroup_matrix 32x32x32 GEMM (coalesced N-contiguous loads)
// ============================================================================
template<typename ElemT, typename SgMat>
inline void quant_gemm_gptq_impl(
    device const uchar* A,
    device const uint* qweight,
    device const uint* qzeros,
    device const uchar* scales,
    device const int* g_idx,
    device uchar* C,
    constant QuantParams& p,
    threadgroup ElemT* As,
    threadgroup ElemT* Bs,
    threadgroup float* Cs,
    uint2 tgid,
    uint tid_in_tg,
    uint sg_id
) {
    uint row0 = tgid.y * QBM;
    uint col0 = tgid.x * QBN;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;

    // Coalesced N-contiguous mapping: all 32 lanes of each warp read adjacent N
    uint k8_loc = tid_in_tg >> 5;   // 0..3
    uint n_loc = tid_in_tg & 31u;   // 0..31
    uint gn = col0 + n_loc;
    bool valid_n = (gn < p.N);
    uint n8 = p.N >> 3;
    uint pack_col = gn >> 3;
    uint col_shift = (gn & 7u) * 4u;
    bool has_gidx = (p.block_rows != 0u);
    bool fast_group = (!has_gidx && (p.group_size & 7u) == 0u);

    simdgroup_float8x8 acc[2][2];
    for (uint im = 0u; im < 2u; im++)
        for (uint in = 0u; in < 2u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += QBK) {
        load_a_tile_32x32<ElemT>(A, row0, k0, p.M, p.K, p.a_dtype, As, tid_in_tg);
        threadgroup ElemT* b_dst = &Bs[n_loc * QSTRIDE + k8_loc * 8u];
        if (valid_n) {
            uint gk0 = k0 + k8_loc * 8u;
            uint qw = qweight[(gk0 >> 3) * p.N + gn];
            if (fast_group) {
                uint g = gk0 / p.group_size;
                float sc = load_elem(scales, g * p.N + gn, p.scale_dtype);
                int z_val = int((qzeros[g * n8 + pack_col] >> col_shift) & 0xFu) + 1;
                b_dst[0] = ElemT(float(int(qw & 0xFu) - z_val) * sc);
                b_dst[1] = ElemT(float(int((qw >> 4) & 0xFu) - z_val) * sc);
                b_dst[2] = ElemT(float(int((qw >> 8) & 0xFu) - z_val) * sc);
                b_dst[3] = ElemT(float(int((qw >> 12) & 0xFu) - z_val) * sc);
                b_dst[4] = ElemT(float(int((qw >> 16) & 0xFu) - z_val) * sc);
                b_dst[5] = ElemT(float(int((qw >> 20) & 0xFu) - z_val) * sc);
                b_dst[6] = ElemT(float(int((qw >> 24) & 0xFu) - z_val) * sc);
                b_dst[7] = ElemT(float(int((qw >> 28) & 0xFu) - z_val) * sc);
            } else {
                for (uint i = 0u; i < 8u; i++) {
                    uint gk = gk0 + i;
                    uint g = has_gidx ? uint(g_idx[gk]) : (gk / p.group_size);
                    float sc = load_elem(scales, g * p.N + gn, p.scale_dtype);
                    int z_val = int((qzeros[g * n8 + pack_col] >> col_shift) & 0xFu) + 1;
                    int w_val = int((qw >> (i * 4u)) & 0xFu);
                    b_dst[i] = ElemT(float(w_val - z_val) * sc);
                }
            }
        } else {
            for (uint i = 0u; i < 8u; i++) b_dst[i] = ElemT(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sg_mma_step_trans_b<SgMat, ElemT>(As, Bs, acc, sg_m, sg_n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    store_c_tile_32x32(acc, Cs, C, row0, col0, p.M, p.N, p.out_dtype, tid_in_tg, sg_id);
}

kernel void quant_gemm_gptq_f16(
    device const uchar* A [[buffer(0)]],
    device const uint* qweight [[buffer(1)]],
    device const uint* qzeros [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device const int* g_idx [[buffer(4)]],
    device uchar* C [[buffer(5)]],
    constant QuantParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[QBM * QSTRIDE];
    threadgroup half Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_gptq_impl<half, simdgroup_half8x8>(
        A, qweight, qzeros, scales, g_idx, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}

kernel void quant_gemm_gptq_f32(
    device const uchar* A [[buffer(0)]],
    device const uint* qweight [[buffer(1)]],
    device const uint* qzeros [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device const int* g_idx [[buffer(4)]],
    device uchar* C [[buffer(5)]],
    constant QuantParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[QBM * QSTRIDE];
    threadgroup float Bs[QBN * QSTRIDE];
    threadgroup float Cs[QBM * QBN];
    quant_gemm_gptq_impl<float, simdgroup_float8x8>(
        A, qweight, qzeros, scales, g_idx, C, p, As, Bs, Cs, tgid, tid_in_tg, sg_id);
}
