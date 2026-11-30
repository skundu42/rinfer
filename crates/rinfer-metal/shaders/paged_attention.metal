#include "common.h"

struct ReshapeCacheParams {
    uint num_tokens;
    uint num_kv_heads;
    uint head_dim;
    uint block_size;
    int kv_src_dtype;
    int cache_dtype;
    float k_inv_scale;
    float v_inv_scale;
};

kernel void reshape_and_cache(
    device const uchar* K [[buffer(0)]],
    device const uchar* V [[buffer(1)]],
    device uchar* k_cache [[buffer(2)]],
    device uchar* v_cache [[buffer(3)]],
    device const int* slot_mapping [[buffer(4)]],
    constant ReshapeCacheParams& p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (d >= p.head_dim || h >= p.num_kv_heads || t >= p.num_tokens) return;

    int slot = slot_mapping[t];
    if (slot < 0) return;

    uint blk = uint(slot) / p.block_size;
    uint off = uint(slot) % p.block_size;
    uint src_idx = (t * p.num_kv_heads + h) * p.head_dim + d;
    uint dst_idx = ((blk * p.num_kv_heads + h) * p.block_size + off) * p.head_dim + d;

    float kv = load_elem(K, src_idx, p.kv_src_dtype) * p.k_inv_scale;
    float vv = load_elem(V, src_idx, p.kv_src_dtype) * p.v_inv_scale;
    store_elem(k_cache, dst_idx, p.cache_dtype, kv);
    store_elem(v_cache, dst_idx, p.cache_dtype, vv);
}

struct CopyBlocksParams {
    uint num_pairs;
    uint block_bytes;
};

kernel void copy_blocks(
    device uchar* buf [[buffer(0)]],
    device const uint2* pairs [[buffer(1)]],
    constant CopyBlocksParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint byte_idx = gid.x;
    uint pair_idx = gid.y;
    if (byte_idx >= p.block_bytes || pair_idx >= p.num_pairs) return;
    uint2 pr = pairs[pair_idx];
    buf[pr.y * p.block_bytes + byte_idx] = buf[pr.x * p.block_bytes + byte_idx];
}

struct PagedAttnParams {
    uint num_seqs;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint block_size;
    uint max_num_blocks;
    uint sliding_window; // 0 = disabled
    float scale;
    float logit_softcap; // 0.0 = disabled
    float k_scale;
    float v_scale;
    int q_dtype;
    int kv_dtype;
    int out_dtype;
    uint partition_size;
    uint max_num_partitions;
};

// PagedAttention v1 (1 threadgroup of 32 threads per (seq, q_head)):
// Grid: (num_q_heads, num_seqs, 1), Threadgroup: (32, 1, 1).
kernel void paged_attention_v1(
    device const uchar* Q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_tables [[buffer(3)]],
    device const int* context_lens [[buffer(4)]],
    device uchar* Out [[buffer(5)]],
    constant PagedAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint qh = tgid.x;
    uint seq = tgid.y;
    if (qh >= p.num_q_heads || seq >= p.num_seqs) return;

    uint gqa = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / gqa;
    uint ctx_len = uint(max(context_lens[seq], 0));
    uint kv_start = (p.sliding_window > 0 && ctx_len > p.sliding_window) ? (ctx_len - p.sliding_window) : 0;

    uint q_base = (seq * p.num_q_heads + qh) * p.head_dim;
    device const int* seq_bt = block_tables + seq * p.max_num_blocks;

    float max_logit = -INFINITY;
    float exp_sum = 0.0f;

    if (p.kv_dtype == DTYPE_BF16 && p.head_dim <= 128u && (p.head_dim & 3u) == 0u) {
        uint hd4 = p.head_dim >> 2;
        bool active_lane = (lane < hd4);
        float4 q4 = float4(0.0f);
        if (active_lane) {
            if (p.q_dtype == DTYPE_BF16) {
                q4 = float4(reinterpret_cast<device const bfloat4*>(Q + q_base * 2u)[lane]);
            } else if (p.q_dtype == DTYPE_F16) {
                q4 = float4(reinterpret_cast<device const half4*>(Q + q_base * 2u)[lane]);
            } else {
                uint d0 = lane * 4u;
                q4 = float4(
                    load_elem(Q, q_base + d0, p.q_dtype),
                    load_elem(Q, q_base + d0 + 1u, p.q_dtype),
                    load_elem(Q, q_base + d0 + 2u, p.q_dtype),
                    load_elem(Q, q_base + d0 + 3u, p.q_dtype)
                );
            }
        }
        float4 acc4 = float4(0.0f);
        device const bfloat4* kc4 = reinterpret_cast<device const bfloat4*>(k_cache);
        device const bfloat4* vc4 = reinterpret_cast<device const bfloat4*>(v_cache);
        for (uint kv_pos = kv_start; kv_pos < ctx_len; kv_pos++) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base4 = (((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim) >> 2;
            float pd = active_lane ? dot(q4, float4(kc4[kv_base4 + lane])) : 0.0f;
            float logit = simd_sum(pd) * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);
            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            if (active_lane) {
                acc4 = acc4 * resc + prob * (float4(vc4[kv_base4 + lane]) * p.v_scale);
            }
            max_logit = new_max;
        }
        float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
        if (active_lane) {
            float4 outv = acc4 * inv;
            if (p.out_dtype == DTYPE_BF16) {
                reinterpret_cast<device bfloat4*>(Out + q_base * 2u)[lane] = bfloat4(outv);
            } else {
                uint d0 = lane * 4u;
                store_elem(Out, q_base + d0, p.out_dtype, outv.x);
                store_elem(Out, q_base + d0 + 1u, p.out_dtype, outv.y);
                store_elem(Out, q_base + d0 + 2u, p.out_dtype, outv.z);
                store_elem(Out, q_base + d0 + 3u, p.out_dtype, outv.w);
            }
        }
        return;
    } else if (p.kv_dtype == DTYPE_F16 && p.head_dim <= 128u && (p.head_dim & 3u) == 0u) {
        uint hd4 = p.head_dim >> 2;
        bool active_lane = (lane < hd4);
        float4 q4 = float4(0.0f);
        if (active_lane) {
            if (p.q_dtype == DTYPE_F16) {
                q4 = float4(reinterpret_cast<device const half4*>(Q + q_base * 2u)[lane]);
            } else if (p.q_dtype == DTYPE_BF16) {
                q4 = float4(reinterpret_cast<device const bfloat4*>(Q + q_base * 2u)[lane]);
            } else {
                uint d0 = lane * 4u;
                q4 = float4(
                    load_elem(Q, q_base + d0, p.q_dtype),
                    load_elem(Q, q_base + d0 + 1u, p.q_dtype),
                    load_elem(Q, q_base + d0 + 2u, p.q_dtype),
                    load_elem(Q, q_base + d0 + 3u, p.q_dtype)
                );
            }
        }
        float4 acc4 = float4(0.0f);
        device const half4* kc4 = reinterpret_cast<device const half4*>(k_cache);
        device const half4* vc4 = reinterpret_cast<device const half4*>(v_cache);
        for (uint kv_pos = kv_start; kv_pos < ctx_len; kv_pos++) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base4 = (((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim) >> 2;
            float pd = active_lane ? dot(q4, float4(kc4[kv_base4 + lane])) : 0.0f;
            float logit = simd_sum(pd) * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);
            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            if (active_lane) {
                acc4 = acc4 * resc + prob * (float4(vc4[kv_base4 + lane]) * p.v_scale);
            }
            max_logit = new_max;
        }
        float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
        if (active_lane) {
            float4 outv = acc4 * inv;
            if (p.out_dtype == DTYPE_F16) {
                reinterpret_cast<device half4*>(Out + q_base * 2u)[lane] = half4(outv);
            } else {
                uint d0 = lane * 4u;
                store_elem(Out, q_base + d0, p.out_dtype, outv.x);
                store_elem(Out, q_base + d0 + 1u, p.out_dtype, outv.y);
                store_elem(Out, q_base + d0 + 2u, p.out_dtype, outv.z);
                store_elem(Out, q_base + d0 + 3u, p.out_dtype, outv.w);
            }
        }
        return;
    }

    // Generic path supports head_dim up to 512 (n_iters <= 16 elements per lane across 32 lanes)
    uint n_iters = (p.head_dim + 31u) >> 5;
    float q_reg[16];
    float acc[16];
    for (uint i = 0; i < n_iters; i++) {
        uint d = lane + i * 32;
        q_reg[i] = (d < p.head_dim) ? load_elem(Q, q_base + d, p.q_dtype) : 0.0f;
        acc[i] = 0.0f;
    }

    if (p.kv_dtype == DTYPE_BF16) {
        device const bfloat* kc_bf = reinterpret_cast<device const bfloat*>(k_cache);
        device const bfloat* vc_bf = reinterpret_cast<device const bfloat*>(v_cache);
        for (uint kv_pos = kv_start; kv_pos < ctx_len; kv_pos++) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base = ((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim;

            float partial_dot = 0.0f;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) partial_dot += q_reg[i] * float(kc_bf[kv_base + d]);
            }
            float logit = simd_sum(partial_dot) * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);

            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) acc[i] = acc[i] * resc + prob * (float(vc_bf[kv_base + d]) * p.v_scale);
            }
            max_logit = new_max;
        }
    } else if (p.kv_dtype == DTYPE_F16) {
        device const half* kc_f16 = reinterpret_cast<device const half*>(k_cache);
        device const half* vc_f16 = reinterpret_cast<device const half*>(v_cache);
        for (uint kv_pos = kv_start; kv_pos < ctx_len; kv_pos++) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base = ((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim;

            float partial_dot = 0.0f;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) partial_dot += q_reg[i] * float(kc_f16[kv_base + d]);
            }
            float logit = simd_sum(partial_dot) * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);

            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) acc[i] = acc[i] * resc + prob * (float(vc_f16[kv_base + d]) * p.v_scale);
            }
            max_logit = new_max;
        }
    } else {
        for (uint kv_pos = kv_start; kv_pos < ctx_len; kv_pos++) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base = ((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim;

            float partial_dot = 0.0f;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) {
                    partial_dot += q_reg[i] * load_elem(k_cache, kv_base + d, p.kv_dtype);
                }
            }
            float dot = simd_sum(partial_dot);
            float logit = dot * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) {
                logit = p.logit_softcap * tanh(logit / p.logit_softcap);
            }

            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) {
                    float vv = load_elem(v_cache, kv_base + d, p.kv_dtype) * p.v_scale;
                    acc[i] = acc[i] * resc + prob * vv;
                }
            }
            max_logit = new_max;
        }
    }

    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    for (uint i = 0; i < n_iters; i++) {
        uint d = lane + i * 32;
        if (d < p.head_dim) {
            store_elem(Out, q_base + d, p.out_dtype, acc[i] * inv);
        }
    }
}

// High-occupancy 4-simdgroup single-dispatch decode attention (128 threads per (q_head, seq)).
// Grid: (num_q_heads, num_seqs, 1), Threadgroup: (128, 1, 1).
// Supports BF16/F16 KV cache with head_dim <= 128 && (head_dim & 3) == 0.
kernel void paged_attention_v1_4sg(
    device const uchar* Q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_tables [[buffer(3)]],
    device const int* context_lens [[buffer(4)]],
    device uchar* Out [[buffer(5)]],
    constant PagedAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint qh = tgid.x;
    uint seq = tgid.y;
    if (qh >= p.num_q_heads || seq >= p.num_seqs) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint gqa = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / gqa;
    uint ctx_len = uint(max(context_lens[seq], 0));
    uint kv_start = (p.sliding_window > 0 && ctx_len > p.sliding_window) ? (ctx_len - p.sliding_window) : 0;

    uint hd4 = p.head_dim >> 2;
    bool active_lane = (lane < hd4);
    uint q_base = (seq * p.num_q_heads + qh) * p.head_dim;

    float4 q4 = float4(0.0f);
    if (active_lane) {
        if (p.q_dtype == DTYPE_BF16) {
            q4 = float4(reinterpret_cast<device const bfloat4*>(Q + q_base * 2u)[lane]);
        } else if (p.q_dtype == DTYPE_F16) {
            q4 = float4(reinterpret_cast<device const half4*>(Q + q_base * 2u)[lane]);
        } else {
            uint d0 = lane * 4u;
            q4 = float4(
                load_elem(Q, q_base + d0, p.q_dtype),
                load_elem(Q, q_base + d0 + 1u, p.q_dtype),
                load_elem(Q, q_base + d0 + 2u, p.q_dtype),
                load_elem(Q, q_base + d0 + 3u, p.q_dtype)
            );
        }
    }

    float max_logit = -INFINITY;
    float exp_sum = 0.0f;
    float4 acc4 = float4(0.0f);
    device const int* seq_bt = block_tables + seq * p.max_num_blocks;

    if (p.kv_dtype == DTYPE_BF16) {
        device const bfloat4* kc4 = reinterpret_cast<device const bfloat4*>(k_cache);
        device const bfloat4* vc4 = reinterpret_cast<device const bfloat4*>(v_cache);
        for (uint kv_pos = kv_start + sg; kv_pos < ctx_len; kv_pos += 4u) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base4 = (((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim) >> 2;
            float pd = active_lane ? dot(q4, float4(kc4[kv_base4 + lane])) : 0.0f;
            float logit = simd_sum(pd) * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);
            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            if (active_lane) {
                acc4 = acc4 * resc + prob * (float4(vc4[kv_base4 + lane]) * p.v_scale);
            }
            max_logit = new_max;
        }
    } else {
        device const half4* kc4 = reinterpret_cast<device const half4*>(k_cache);
        device const half4* vc4 = reinterpret_cast<device const half4*>(v_cache);
        for (uint kv_pos = kv_start + sg; kv_pos < ctx_len; kv_pos += 4u) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base4 = (((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim) >> 2;
            float pd = active_lane ? dot(q4, float4(kc4[kv_base4 + lane])) : 0.0f;
            float logit = simd_sum(pd) * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);
            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            if (active_lane) {
                acc4 = acc4 * resc + prob * (float4(vc4[kv_base4 + lane]) * p.v_scale);
            }
            max_logit = new_max;
        }
    }

    threadgroup float sg_max[4];
    threadgroup float sg_sum[4];
    threadgroup float4 sg_acc[4 * 32];

    if (lane == 0u) {
        sg_max[sg] = max_logit;
        sg_sum[sg] = exp_sum;
    }
    if (active_lane) {
        sg_acc[sg * 32u + lane] = acc4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
        float w0 = isfinite(sg_max[0]) ? exp(sg_max[0] - gm) : 0.0f;
        float w1 = isfinite(sg_max[1]) ? exp(sg_max[1] - gm) : 0.0f;
        float w2 = isfinite(sg_max[2]) ? exp(sg_max[2] - gm) : 0.0f;
        float w3 = isfinite(sg_max[3]) ? exp(sg_max[3] - gm) : 0.0f;
        float total_sum = sg_sum[0] * w0 + sg_sum[1] * w1 + sg_sum[2] * w2 + sg_sum[3] * w3;
        float inv = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
        if (active_lane) {
            float4 outv = (
                sg_acc[0u * 32u + lane] * w0
                + sg_acc[1u * 32u + lane] * w1
                + sg_acc[2u * 32u + lane] * w2
                + sg_acc[3u * 32u + lane] * w3
            ) * inv;
            if (p.out_dtype == DTYPE_BF16) {
                reinterpret_cast<device bfloat4*>(Out + q_base * 2u)[lane] = bfloat4(outv);
            } else if (p.out_dtype == DTYPE_F16) {
                reinterpret_cast<device half4*>(Out + q_base * 2u)[lane] = half4(outv);
            } else {
                uint d0 = lane * 4u;
                store_elem(Out, q_base + d0, p.out_dtype, outv.x);
                store_elem(Out, q_base + d0 + 1u, p.out_dtype, outv.y);
                store_elem(Out, q_base + d0 + 2u, p.out_dtype, outv.z);
                store_elem(Out, q_base + d0 + 3u, p.out_dtype, outv.w);
            }
        }
    }
}

// PagedAttention v2 (split-KV over PARTITION_SIZE=512 token chunks):
// Grid: (num_q_heads, num_seqs, max_num_partitions), Threadgroup: (32, 1, 1)
kernel void paged_attention_v2(
    device const uchar* Q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_tables [[buffer(3)]],
    device const int* context_lens [[buffer(4)]],
    device float* tmp_out [[buffer(5)]],     // [num_seqs, num_q_heads, max_parts, head_dim]
    device float* tmp_max [[buffer(6)]],     // [num_seqs, num_q_heads, max_parts]
    device float* tmp_sum [[buffer(7)]],     // [num_seqs, num_q_heads, max_parts]
    constant PagedAttnParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint qh = tgid.x;
    uint seq = tgid.y;
    uint part = tgid.z;
    if (qh >= p.num_q_heads || seq >= p.num_seqs || part >= p.max_num_partitions) return;

    uint ctx_len = uint(max(context_lens[seq], 0));
    uint kv_start_global = (p.sliding_window > 0 && ctx_len > p.sliding_window) ? (ctx_len - p.sliding_window) : 0;
    uint part_start = max(part * p.partition_size, kv_start_global);
    uint part_end = min((part + 1) * p.partition_size, ctx_len);

    uint meta_idx = (seq * p.num_q_heads + qh) * p.max_num_partitions + part;
    if (part_start >= part_end) {
        if (lane == 0) {
            tmp_max[meta_idx] = -INFINITY;
            tmp_sum[meta_idx] = 0.0f;
        }
        return;
    }

    uint gqa = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / gqa;
    uint q_base = (seq * p.num_q_heads + qh) * p.head_dim;

    float max_logit = -INFINITY;
    float exp_sum = 0.0f;
    device const int* seq_bt = block_tables + seq * p.max_num_blocks;

    if (p.kv_dtype == DTYPE_BF16 && p.head_dim <= 128u && (p.head_dim & 3u) == 0u) {
        uint hd4 = p.head_dim >> 2;
        bool active_lane = (lane < hd4);
        float4 q4 = float4(0.0f);
        if (active_lane) {
            if (p.q_dtype == DTYPE_BF16) {
                q4 = float4(reinterpret_cast<device const bfloat4*>(Q + q_base * 2u)[lane]);
            } else if (p.q_dtype == DTYPE_F16) {
                q4 = float4(reinterpret_cast<device const half4*>(Q + q_base * 2u)[lane]);
            } else {
                uint d0 = lane * 4u;
                q4 = float4(
                    load_elem(Q, q_base + d0, p.q_dtype),
                    load_elem(Q, q_base + d0 + 1u, p.q_dtype),
                    load_elem(Q, q_base + d0 + 2u, p.q_dtype),
                    load_elem(Q, q_base + d0 + 3u, p.q_dtype)
                );
            }
        }
        float4 acc4 = float4(0.0f);
        device const bfloat4* kc4 = reinterpret_cast<device const bfloat4*>(k_cache);
        device const bfloat4* vc4 = reinterpret_cast<device const bfloat4*>(v_cache);
        for (uint kv_pos = part_start; kv_pos < part_end; kv_pos++) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base4 = (((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim) >> 2;
            float pd = active_lane ? dot(q4, float4(kc4[kv_base4 + lane])) : 0.0f;
            float logit = simd_sum(pd) * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);
            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            if (active_lane) {
                acc4 = acc4 * resc + prob * (float4(vc4[kv_base4 + lane]) * p.v_scale);
            }
            max_logit = new_max;
        }
        if (lane == 0u) {
            tmp_max[meta_idx] = max_logit;
            tmp_sum[meta_idx] = exp_sum;
        }
        uint out_base = meta_idx * p.head_dim;
        float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
        if (active_lane) {
            uint d0 = lane * 4u;
            float4 outv = acc4 * inv;
            tmp_out[out_base + d0] = outv.x;
            tmp_out[out_base + d0 + 1u] = outv.y;
            tmp_out[out_base + d0 + 2u] = outv.z;
            tmp_out[out_base + d0 + 3u] = outv.w;
        }
        return;
    } else if (p.kv_dtype == DTYPE_F16 && p.head_dim <= 128u && (p.head_dim & 3u) == 0u) {
        uint hd4 = p.head_dim >> 2;
        bool active_lane = (lane < hd4);
        float4 q4 = float4(0.0f);
        if (active_lane) {
            if (p.q_dtype == DTYPE_F16) {
                q4 = float4(reinterpret_cast<device const half4*>(Q + q_base * 2u)[lane]);
            } else if (p.q_dtype == DTYPE_BF16) {
                q4 = float4(reinterpret_cast<device const bfloat4*>(Q + q_base * 2u)[lane]);
            } else {
                uint d0 = lane * 4u;
                q4 = float4(
                    load_elem(Q, q_base + d0, p.q_dtype),
                    load_elem(Q, q_base + d0 + 1u, p.q_dtype),
                    load_elem(Q, q_base + d0 + 2u, p.q_dtype),
                    load_elem(Q, q_base + d0 + 3u, p.q_dtype)
                );
            }
        }
        float4 acc4 = float4(0.0f);
        device const half4* kc4 = reinterpret_cast<device const half4*>(k_cache);
        device const half4* vc4 = reinterpret_cast<device const half4*>(v_cache);
        for (uint kv_pos = part_start; kv_pos < part_end; kv_pos++) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base4 = (((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim) >> 2;
            float pd = active_lane ? dot(q4, float4(kc4[kv_base4 + lane])) : 0.0f;
            float logit = simd_sum(pd) * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);
            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            if (active_lane) {
                acc4 = acc4 * resc + prob * (float4(vc4[kv_base4 + lane]) * p.v_scale);
            }
            max_logit = new_max;
        }
        if (lane == 0u) {
            tmp_max[meta_idx] = max_logit;
            tmp_sum[meta_idx] = exp_sum;
        }
        uint out_base = meta_idx * p.head_dim;
        float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
        if (active_lane) {
            uint d0 = lane * 4u;
            float4 outv = acc4 * inv;
            tmp_out[out_base + d0] = outv.x;
            tmp_out[out_base + d0 + 1u] = outv.y;
            tmp_out[out_base + d0 + 2u] = outv.z;
            tmp_out[out_base + d0 + 3u] = outv.w;
        }
        return;
    }

    uint n_iters = (p.head_dim + 31u) >> 5;
    float q_reg[16];
    float acc[16];
    for (uint i = 0; i < n_iters; i++) {
        uint d = lane + i * 32;
        q_reg[i] = (d < p.head_dim) ? load_elem(Q, q_base + d, p.q_dtype) : 0.0f;
        acc[i] = 0.0f;
    }

    if (p.kv_dtype == DTYPE_BF16) {
        device const bfloat* kc_bf = reinterpret_cast<device const bfloat*>(k_cache);
        device const bfloat* vc_bf = reinterpret_cast<device const bfloat*>(v_cache);
        for (uint kv_pos = part_start; kv_pos < part_end; kv_pos++) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base = ((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim;

            float partial_dot = 0.0f;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) partial_dot += q_reg[i] * float(kc_bf[kv_base + d]);
            }
            float logit = simd_sum(partial_dot) * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);

            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) acc[i] = acc[i] * resc + prob * (float(vc_bf[kv_base + d]) * p.v_scale);
            }
            max_logit = new_max;
        }
    } else if (p.kv_dtype == DTYPE_F16) {
        device const half* kc_f16 = reinterpret_cast<device const half*>(k_cache);
        device const half* vc_f16 = reinterpret_cast<device const half*>(v_cache);
        for (uint kv_pos = part_start; kv_pos < part_end; kv_pos++) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base = ((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim;

            float partial_dot = 0.0f;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) partial_dot += q_reg[i] * float(kc_f16[kv_base + d]);
            }
            float logit = simd_sum(partial_dot) * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);

            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) acc[i] = acc[i] * resc + prob * (float(vc_f16[kv_base + d]) * p.v_scale);
            }
            max_logit = new_max;
        }
    } else {
        for (uint kv_pos = part_start; kv_pos < part_end; kv_pos++) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base = ((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim;

            float partial_dot = 0.0f;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) partial_dot += q_reg[i] * load_elem(k_cache, kv_base + d, p.kv_dtype);
            }
            float logit = simd_sum(partial_dot) * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);

            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) {
                    float vv = load_elem(v_cache, kv_base + d, p.kv_dtype) * p.v_scale;
                    acc[i] = acc[i] * resc + prob * vv;
                }
            }
            max_logit = new_max;
        }
    }

    if (lane == 0) {
        tmp_max[meta_idx] = max_logit;
        tmp_sum[meta_idx] = exp_sum;
    }
    uint out_base = meta_idx * p.head_dim;
    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    for (uint i = 0; i < n_iters; i++) {
        uint d = lane + i * 32;
        if (d < p.head_dim) tmp_out[out_base + d] = acc[i] * inv;
    }
}

// Reduction for PagedAttention v2:
// Grid: (num_q_heads, num_seqs, 1), Threadgroup: (min(head_dim, 256), 1, 1) -> use 32 lanes
kernel void paged_attention_v2_reduce(
    device const float* tmp_out [[buffer(0)]],
    device const float* tmp_max [[buffer(1)]],
    device const float* tmp_sum [[buffer(2)]],
    device const int* context_lens [[buffer(3)]],
    device uchar* Out [[buffer(4)]],
    constant PagedAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint qh = tgid.x;
    uint seq = tgid.y;
    if (qh >= p.num_q_heads || seq >= p.num_seqs) return;

    uint ctx_len = uint(max(context_lens[seq], 0));
    uint num_parts = (ctx_len + p.partition_size - 1) / p.partition_size;
    num_parts = min(num_parts, p.max_num_partitions);

    uint meta_base = (seq * p.num_q_heads + qh) * p.max_num_partitions;
    float global_max = -INFINITY;
    for (uint pt = 0; pt < num_parts; pt++) {
        global_max = max(global_max, tmp_max[meta_base + pt]);
    }
    float global_sum = 0.0f;
    for (uint pt = 0; pt < num_parts; pt++) {
        float s = tmp_sum[meta_base + pt];
        if (s > 0.0f) {
            global_sum += s * exp(tmp_max[meta_base + pt] - global_max);
        }
    }

    uint n_iters = (p.head_dim + 31u) >> 5;
    uint out_base = (seq * p.num_q_heads + qh) * p.head_dim;
    for (uint i = 0; i < n_iters; i++) {
        uint d = lane + i * 32;
        if (d < p.head_dim) {
            float acc = 0.0f;
            for (uint pt = 0; pt < num_parts; pt++) {
                float s = tmp_sum[meta_base + pt];
                if (s > 0.0f) {
                    float w = s * exp(tmp_max[meta_base + pt] - global_max);
                    acc += w * tmp_out[(meta_base + pt) * p.head_dim + d];
                }
            }
            float val = (global_sum > 0.0f) ? (acc / global_sum) : 0.0f;
            store_elem(Out, out_base + d, p.out_dtype, val);
        }
    }
}

// Tiled FlashPagedAttention prefill for head_dim <= 128 && (head_dim % 4) == 0:
// BQ = 8 query tokens per threadgroup (256 threads = 8 simdgroups), BKV = 16 KV tokens cached in shared mem.
// Grid: (num_q_heads, ceil(total_q / 8), 1), Threadgroup: (256, 1, 1).
// p.partition_size carries total_q.
kernel void paged_attention_prefill_flash(
    device const uchar* Q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_tables [[buffer(3)]],
    device const int* query_start_loc [[buffer(4)]],
    device const int* seq_lens [[buffer(5)]],
    device uchar* Out [[buffer(6)]],
    constant PagedAttnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint qh = tgid.x;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint total_q = p.partition_size;
    uint tok = tgid.y * 8u + sg;
    if (qh >= p.num_q_heads) return;

    threadgroup float K_tile[16 * 128];
    threadgroup float V_tile[16 * 128];
    threadgroup uint tg_seq[8];
    threadgroup uint tg_qpos[8];

    bool active = (tok < total_q);
    uint seq = 0u;
    uint q_pos = 0u;
    if (active) {
        for (uint s = 0u; s < p.num_seqs; s++) {
            uint q0 = uint(query_start_loc[s]);
            uint q1 = uint(query_start_loc[s + 1u]);
            if (tok >= q0 && tok < q1) {
                uint q_len = q1 - q0;
                uint prefix_len = uint(seq_lens[s]) - q_len;
                seq = s;
                q_pos = prefix_len + (tok - q0);
                break;
            }
        }
    }
    if (lane == 0u) {
        tg_seq[sg] = active ? seq : 0xFFFFFFFFu;
        tg_qpos[sg] = q_pos;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint s0 = tg_seq[0];
    bool uniform_seq = (s0 != 0xFFFFFFFFu);
    uint min_qpos = tg_qpos[0];
    uint max_qpos = tg_qpos[0];
    for (uint i = 1u; i < 8u; i++) {
        uint si = tg_seq[i];
        if (si != 0xFFFFFFFFu) {
            if (si != s0) uniform_seq = false;
            min_qpos = min(min_qpos, tg_qpos[i]);
            max_qpos = max(max_qpos, tg_qpos[i]);
        }
    }

    uint gqa = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / gqa;
    uint hd = p.head_dim;
    uint hd4 = hd >> 2;
    bool active_lane = active && (lane < hd4);
    uint q_base = (tok * p.num_q_heads + qh) * hd;

    float4 q4 = float4(0.0f);
    if (active_lane) {
        if (p.q_dtype == DTYPE_BF16) {
            q4 = float4(reinterpret_cast<device const bfloat4*>(Q + q_base * 2u)[lane]);
        } else if (p.q_dtype == DTYPE_F16) {
            q4 = float4(reinterpret_cast<device const half4*>(Q + q_base * 2u)[lane]);
        } else {
            uint d0 = lane * 4u;
            q4 = float4(
                load_elem(Q, q_base + d0, p.q_dtype),
                load_elem(Q, q_base + d0 + 1u, p.q_dtype),
                load_elem(Q, q_base + d0 + 2u, p.q_dtype),
                load_elem(Q, q_base + d0 + 3u, p.q_dtype)
            );
        }
    }
    float4 acc4 = float4(0.0f);
    float max_logit = -INFINITY;
    float exp_sum = 0.0f;
    uint my_kv_end = active ? (q_pos + 1u) : 0u;
    uint my_kv_start = (p.sliding_window > 0u && my_kv_end > p.sliding_window) ? (my_kv_end - p.sliding_window) : 0u;

    if (uniform_seq) {
        uint global_end = max_qpos + 1u;
        uint global_start = (p.sliding_window > 0u && (min_qpos + 1u) > p.sliding_window)
            ? (min_qpos + 1u - p.sliding_window)
            : 0u;
        device const int* seq_bt = block_tables + s0 * p.max_num_blocks;
        for (uint tile_start = global_start; tile_start < global_end; tile_start += 16u) {
            uint tile_len = min(16u, global_end - tile_start);
            if (p.kv_dtype == DTYPE_BF16) {
                uint total_vecs = tile_len * hd4;
                device const bfloat4* kc4 = reinterpret_cast<device const bfloat4*>(k_cache);
                device const bfloat4* vc4 = reinterpret_cast<device const bfloat4*>(v_cache);
                for (uint idx = tid; idx < total_vecs; idx += 256u) {
                    uint kt = idx / hd4;
                    uint kd4 = idx - kt * hd4;
                    uint kv_pos = tile_start + kt;
                    uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
                    uint blk_off = kv_pos % p.block_size;
                    uint kv_base4 = (((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * hd) >> 2;
                    float4 kv4 = float4(kc4[kv_base4 + kd4]);
                    float4 vv4 = float4(vc4[kv_base4 + kd4]) * p.v_scale;
                    uint dst = kt * 128u + kd4 * 4u;
                    K_tile[dst] = kv4.x;
                    K_tile[dst + 1u] = kv4.y;
                    K_tile[dst + 2u] = kv4.z;
                    K_tile[dst + 3u] = kv4.w;
                    V_tile[dst] = vv4.x;
                    V_tile[dst + 1u] = vv4.y;
                    V_tile[dst + 2u] = vv4.z;
                    V_tile[dst + 3u] = vv4.w;
                }
            } else if (p.kv_dtype == DTYPE_F16) {
                uint total_vecs = tile_len * hd4;
                device const half4* kc4 = reinterpret_cast<device const half4*>(k_cache);
                device const half4* vc4 = reinterpret_cast<device const half4*>(v_cache);
                for (uint idx = tid; idx < total_vecs; idx += 256u) {
                    uint kt = idx / hd4;
                    uint kd4 = idx - kt * hd4;
                    uint kv_pos = tile_start + kt;
                    uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
                    uint blk_off = kv_pos % p.block_size;
                    uint kv_base4 = (((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * hd) >> 2;
                    float4 kv4 = float4(kc4[kv_base4 + kd4]);
                    float4 vv4 = float4(vc4[kv_base4 + kd4]) * p.v_scale;
                    uint dst = kt * 128u + kd4 * 4u;
                    K_tile[dst] = kv4.x;
                    K_tile[dst + 1u] = kv4.y;
                    K_tile[dst + 2u] = kv4.z;
                    K_tile[dst + 3u] = kv4.w;
                    V_tile[dst] = vv4.x;
                    V_tile[dst + 1u] = vv4.y;
                    V_tile[dst + 2u] = vv4.z;
                    V_tile[dst + 3u] = vv4.w;
                }
            } else {
                uint total_elems = tile_len * hd;
                for (uint idx = tid; idx < total_elems; idx += 256u) {
                    uint kt = idx / hd;
                    uint kd = idx - kt * hd;
                    uint kv_pos = tile_start + kt;
                    uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
                    uint blk_off = kv_pos % p.block_size;
                    uint kv_base = ((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * hd;
                    K_tile[kt * 128u + kd] = load_elem(k_cache, kv_base + kd, p.kv_dtype);
                    V_tile[kt * 128u + kd] = load_elem(v_cache, kv_base + kd, p.kv_dtype) * p.v_scale;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {
                for (uint kt = 0u; kt < tile_len; kt++) {
                    uint kv_pos = tile_start + kt;
                    if (kv_pos < my_kv_start || kv_pos >= my_kv_end) continue;
                    uint k_off = kt * 128u + lane * 4u;
                    float pd = active_lane
                        ? dot(q4, float4(K_tile[k_off], K_tile[k_off + 1u], K_tile[k_off + 2u], K_tile[k_off + 3u]))
                        : 0.0f;
                    float logit = simd_sum(pd) * p.scale * p.k_scale;
                    if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);
                    float new_max = max(max_logit, logit);
                    float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
                    float prob = exp(logit - new_max);
                    exp_sum = exp_sum * resc + prob;
                    if (active_lane) {
                        float4 vv = float4(V_tile[k_off], V_tile[k_off + 1u], V_tile[k_off + 2u], V_tile[k_off + 3u]);
                        acc4 = acc4 * resc + prob * vv;
                    }
                    max_logit = new_max;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (active) {
        device const int* seq_bt = block_tables + seq * p.max_num_blocks;
        for (uint kv_pos = my_kv_start; kv_pos < my_kv_end; kv_pos++) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base = ((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * hd;
            float pd = 0.0f;
            if (active_lane) {
                uint d0 = lane * 4u;
                float4 kv4 = float4(
                    load_elem(k_cache, kv_base + d0, p.kv_dtype),
                    load_elem(k_cache, kv_base + d0 + 1u, p.kv_dtype),
                    load_elem(k_cache, kv_base + d0 + 2u, p.kv_dtype),
                    load_elem(k_cache, kv_base + d0 + 3u, p.kv_dtype)
                );
                pd = dot(q4, kv4);
            }
            float logit = simd_sum(pd) * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);
            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            if (active_lane) {
                uint d0 = lane * 4u;
                float4 vv4 = float4(
                    load_elem(v_cache, kv_base + d0, p.kv_dtype),
                    load_elem(v_cache, kv_base + d0 + 1u, p.kv_dtype),
                    load_elem(v_cache, kv_base + d0 + 2u, p.kv_dtype),
                    load_elem(v_cache, kv_base + d0 + 3u, p.kv_dtype)
                ) * p.v_scale;
                acc4 = acc4 * resc + prob * vv4;
            }
            max_logit = new_max;
        }
    }

    if (active_lane) {
        float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
        uint d0 = lane * 4u;
        float4 outv = acc4 * inv;
        store_elem(Out, q_base + d0, p.out_dtype, outv.x);
        store_elem(Out, q_base + d0 + 1u, p.out_dtype, outv.y);
        store_elem(Out, q_base + d0 + 2u, p.out_dtype, outv.z);
        store_elem(Out, q_base + d0 + 3u, p.out_dtype, outv.w);
    }
}

// Causal paged prefill attention:
// tok_seq_pos buffer packs uint2(seq_idx, abs_q_pos) per query token [total_q]
// Grid: (num_q_heads, total_q, 1), Threadgroup: (32, 1, 1)
kernel void paged_attention_prefill(
    device const uchar* Q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_tables [[buffer(3)]],
    device const uint2* tok_seq_pos [[buffer(4)]],
    device uchar* Out [[buffer(5)]],
    constant PagedAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint qh = tgid.x;
    uint tok = tgid.y;
    if (qh >= p.num_q_heads) return;

    uint2 sp = tok_seq_pos[tok];
    uint seq = sp.x;
    uint q_pos = sp.y;
    uint kv_end = q_pos + 1;
    uint kv_start = (p.sliding_window > 0 && kv_end > p.sliding_window) ? (kv_end - p.sliding_window) : 0;

    uint gqa = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / gqa;
    uint q_base = (tok * p.num_q_heads + qh) * p.head_dim;

    uint n_iters = (p.head_dim + 31u) >> 5;
    float q_reg[16];
    float acc[16];
    for (uint i = 0; i < n_iters; i++) {
        uint d = lane + i * 32;
        q_reg[i] = (d < p.head_dim) ? load_elem(Q, q_base + d, p.q_dtype) : 0.0f;
        acc[i] = 0.0f;
    }

    float max_logit = -INFINITY;
    float exp_sum = 0.0f;
    device const int* seq_bt = block_tables + seq * p.max_num_blocks;

    if (p.kv_dtype == DTYPE_BF16) {
        device const bfloat* kc_bf = reinterpret_cast<device const bfloat*>(k_cache);
        device const bfloat* vc_bf = reinterpret_cast<device const bfloat*>(v_cache);
        for (uint kv_pos = kv_start; kv_pos < kv_end; kv_pos++) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base = ((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim;

            float partial_dot = 0.0f;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) partial_dot += q_reg[i] * float(kc_bf[kv_base + d]);
            }
            float logit = simd_sum(partial_dot) * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);

            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) acc[i] = acc[i] * resc + prob * (float(vc_bf[kv_base + d]) * p.v_scale);
            }
            max_logit = new_max;
        }
    } else if (p.kv_dtype == DTYPE_F16) {
        device const half* kc_f16 = reinterpret_cast<device const half*>(k_cache);
        device const half* vc_f16 = reinterpret_cast<device const half*>(v_cache);
        for (uint kv_pos = kv_start; kv_pos < kv_end; kv_pos++) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base = ((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim;

            float partial_dot = 0.0f;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) partial_dot += q_reg[i] * float(kc_f16[kv_base + d]);
            }
            float logit = simd_sum(partial_dot) * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);

            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) acc[i] = acc[i] * resc + prob * (float(vc_f16[kv_base + d]) * p.v_scale);
            }
            max_logit = new_max;
        }
    } else {
        for (uint kv_pos = kv_start; kv_pos < kv_end; kv_pos++) {
            uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
            uint blk_off = kv_pos % p.block_size;
            uint kv_base = ((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim;

            float partial_dot = 0.0f;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) partial_dot += q_reg[i] * load_elem(k_cache, kv_base + d, p.kv_dtype);
            }
            float logit = simd_sum(partial_dot) * p.scale * p.k_scale;
            if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);

            float new_max = max(max_logit, logit);
            float resc = isfinite(max_logit) ? exp(max_logit - new_max) : 0.0f;
            float prob = exp(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            for (uint i = 0; i < n_iters; i++) {
                uint d = lane + i * 32;
                if (d < p.head_dim) {
                    float vv = load_elem(v_cache, kv_base + d, p.kv_dtype) * p.v_scale;
                    acc[i] = acc[i] * resc + prob * vv;
                }
            }
            max_logit = new_max;
        }
    }

    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    for (uint i = 0; i < n_iters; i++) {
        uint d = lane + i * 32;
        if (d < p.head_dim) store_elem(Out, q_base + d, p.out_dtype, acc[i] * inv);
    }
}

struct FullAttnParams {
    uint batch;
    uint sq;
    uint skv;
    uint hq;
    uint hkv;
    uint head_dim;
    float scale;
    uint is_causal;
    int q_dtype;
    int k_dtype;
    int v_dtype;
    int out_dtype;
};

// Grid: (hq, sq, batch), Threadgroup: (32, 1, 1)
kernel void full_attention(
    device const uchar* Q [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device uchar* Out [[buffer(3)]],
    constant FullAttnParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint qh = tgid.x;
    uint qi = tgid.y;
    uint bi = tgid.z;
    if (qh >= p.hq || qi >= p.sq || bi >= p.batch) return;

    uint gqa = p.hq / p.hkv;
    uint kvh = qh / gqa;
    uint kv_limit = (p.is_causal != 0) ? min(qi + 1, p.skv) : p.skv;
    uint q_base = ((bi * p.sq + qi) * p.hq + qh) * p.head_dim;

    uint n_iters = (p.head_dim + 31u) >> 5;
    float q_reg[16];
    float acc[16];
    for (uint i = 0; i < n_iters; i++) {
        uint d = lane + i * 32;
        q_reg[i] = (d < p.head_dim) ? load_elem(Q, q_base + d, p.q_dtype) : 0.0f;
        acc[i] = 0.0f;
    }

    float max_l = -INFINITY;
    float sum_e = 0.0f;
    for (uint kvi = 0; kvi < kv_limit; kvi++) {
        uint k_base = ((bi * p.skv + kvi) * p.hkv + kvh) * p.head_dim;
        float pd = 0.0f;
        for (uint i = 0; i < n_iters; i++) {
            uint d = lane + i * 32;
            if (d < p.head_dim) pd += q_reg[i] * load_elem(K, k_base + d, p.k_dtype);
        }
        float l = simd_sum(pd) * p.scale;
        float nm = max(max_l, l);
        float resc = isfinite(max_l) ? exp(max_l - nm) : 0.0f;
        float pr = exp(l - nm);
        sum_e = sum_e * resc + pr;
        for (uint i = 0; i < n_iters; i++) {
            uint d = lane + i * 32;
            if (d < p.head_dim) acc[i] = acc[i] * resc + pr * load_elem(V, k_base + d, p.v_dtype);
        }
        max_l = nm;
    }
    float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (uint i = 0; i < n_iters; i++) {
        uint d = lane + i * 32;
        if (d < p.head_dim) store_elem(Out, q_base + d, p.out_dtype, acc[i] * inv);
    }
}

struct MlaCacheParams {
    uint num_tokens;
    uint r;
    uint d_rope;
    uint block_size;
    float inv_scale;
    int c_dtype;
    int p_dtype;
    int lc_dtype;
};

kernel void mla_cache_latent_kernel(
    device const uchar* C_kv [[buffer(0)]],
    device const uchar* K_pe [[buffer(1)]],
    device uchar* LatentCache [[buffer(2)]],
    device const int* SlotMap [[buffer(3)]],
    constant MlaCacheParams& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint ti = gid.x;
    if (ti >= p.num_tokens) return;
    int slot = SlotMap[ti];
    if (slot < 0) return;
    uint lat_dim = p.r + p.d_rope;
    uint blk = uint(slot) / p.block_size;
    uint off = uint(slot) % p.block_size;
    uint dst_base = (blk * p.block_size + off) * lat_dim;

    for (uint d = tid; d < p.r; d += 256u) {
        float v = load_elem(C_kv, ti * p.r + d, p.c_dtype) * p.inv_scale;
        store_elem(LatentCache, dst_base + d, p.lc_dtype, v);
    }
    for (uint d = tid; d < p.d_rope; d += 256u) {
        float v = load_elem(K_pe, ti * p.d_rope + d, p.p_dtype) * p.inv_scale;
        store_elem(LatentCache, dst_base + p.r + d, p.lc_dtype, v);
    }
}

struct MlaAttnParams {
    uint num_seqs;
    uint num_heads;
    uint r;
    uint d_rope;
    uint block_size;
    uint max_num_blocks;
    uint is_prefill;
    float scale;
    float k_scale;
    int qa_dtype;
    int qp_dtype;
    int lc_dtype;
    int out_dtype;
};

kernel void mla_paged_attention_kernel(
    device const uchar* Q_abs [[buffer(0)]],
    device const uchar* Q_pe [[buffer(1)]],
    device const uchar* LatentCache [[buffer(2)]],
    device const int* BlockTables [[buffer(3)]],
    device const int* MetaA [[buffer(4)]],
    device const int* MetaB [[buffer(5)]],
    device uchar* Out [[buffer(6)]],
    constant MlaAttnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint tok = tgid.y;
    if (h >= p.num_heads) return;

    uint seq = tok;
    uint kv_end = 0u;
    if (p.is_prefill != 0u) {
        bool found = false;
        for (uint s = 0u; s < p.num_seqs; s++) {
            uint q0 = uint(MetaA[s]);
            uint q1 = uint(MetaA[s + 1u]);
            if (tok >= q0 && tok < q1) {
                uint q_len = q1 - q0;
                uint prefix_len = uint(MetaB[s]) - q_len;
                seq = s;
                kv_end = prefix_len + (tok - q0) + 1u;
                found = true;
                break;
            }
        }
        if (!found) return;
    } else {
        if (tok >= p.num_seqs) return;
        int cl = MetaA[tok];
        kv_end = cl > 0 ? uint(cl) : 0u;
    }

    uint lat_dim = p.r + p.d_rope;
    uint qa_base = (tok * p.num_heads + h) * p.r;
    uint qp_base = (tok * p.num_heads + h) * p.d_rope;

    float qa_reg[8];
    float acc[8];
    float qp_reg[2];
    uint n_r = (p.r + 127u) >> 7;
    if (n_r > 8u) n_r = 8u;
    uint n_p = (p.d_rope + 127u) >> 7;
    if (n_p > 2u) n_p = 2u;

    for (uint i = 0u; i < n_r; i++) {
        uint d = tid + i * 128u;
        qa_reg[i] = (d < p.r) ? load_elem(Q_abs, qa_base + d, p.qa_dtype) : 0.0f;
        acc[i] = 0.0f;
    }
    for (uint i = 0u; i < n_p; i++) {
        uint d = tid + i * 128u;
        qp_reg[i] = (d < p.d_rope) ? load_elem(Q_pe, qp_base + d, p.qp_dtype) : 0.0f;
    }

    threadgroup float sg_sum[4];
    float max_logit = -INFINITY;
    float exp_sum = 0.0f;
    device const int* seq_bt = BlockTables + seq * p.max_num_blocks;
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    for (uint kv_pos = 0u; kv_pos < kv_end; kv_pos++) {
        uint phys_blk = uint(seq_bt[kv_pos / p.block_size]);
        uint blk_off = kv_pos % p.block_size;
        uint lc_base = (phys_blk * p.block_size + blk_off) * lat_dim;

        float lv_reg[8];
        float pd = 0.0f;
        for (uint i = 0u; i < n_r; i++) {
            uint d = tid + i * 128u;
            if (d < p.r) {
                float lv = load_elem(LatentCache, lc_base + d, p.lc_dtype);
                lv_reg[i] = lv;
                pd += qa_reg[i] * lv;
            } else {
                lv_reg[i] = 0.0f;
            }
        }
        for (uint i = 0u; i < n_p; i++) {
            uint d = tid + i * 128u;
            if (d < p.d_rope) {
                pd += qp_reg[i] * load_elem(LatentCache, lc_base + p.r + d, p.lc_dtype);
            }
        }
        float sp = simd_sum(pd);
        if (lane == 0u) sg_sum[sg] = sp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            sg_sum[0] = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float logit = sg_sum[0] * p.scale * p.k_scale;
        float nm = max(max_logit, logit);
        float resc = isfinite(max_logit) ? exp(max_logit - nm) : 0.0f;
        float prob = exp(logit - nm);
        exp_sum = exp_sum * resc + prob;
        for (uint i = 0u; i < n_r; i++) {
            acc[i] = acc[i] * resc + prob * (lv_reg[i] * p.k_scale);
        }
        max_logit = nm;
    }

    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    uint out_base = (tok * p.num_heads + h) * p.r;
    for (uint i = 0u; i < n_r; i++) {
        uint d = tid + i * 128u;
        if (d < p.r) {
            store_elem(Out, out_base + d, p.out_dtype, acc[i] * inv);
        }
    }
}

struct PagedAttnTreeParams {
    uint n_tree;
    uint prefix_len;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint block_size;
    uint mask_words;
    uint sliding_window;
    float scale;
    float logit_softcap;
    float k_scale;
    float v_scale;
    int q_dtype;
    int kv_dtype;
    int out_dtype;
};

// Grid: (num_q_heads, n_tree, 1), TG: (32, 1, 1)
kernel void paged_attention_tree_kernel(
    device const uchar* Q [[buffer(0)]],
    device const uchar* K_cache [[buffer(1)]],
    device const uchar* V_cache [[buffer(2)]],
    device const int* BlockTables [[buffer(3)]],
    device const uint* TreeMask [[buffer(4)]],
    device uchar* Out [[buffer(5)]],
    constant PagedAttnTreeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint qh = tgid.x;
    uint qi = tgid.y;
    if (qh >= p.num_q_heads || qi >= p.n_tree) return;
    uint gqa_ratio = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / gqa_ratio;
    uint q_base = (qi * p.num_q_heads + qh) * p.head_dim;

    float q_reg[16];
    float acc[16];
    uint n_iters = (p.head_dim + 31u) >> 5;
    if (n_iters > 16u) n_iters = 16u;
    for (uint i = 0u; i < n_iters; i++) {
        uint d = lane + i * 32u;
        q_reg[i] = (d < p.head_dim) ? load_elem(Q, q_base + d, p.q_dtype) : 0.0f;
        acc[i] = 0.0f;
    }

    uint kv_start = (p.sliding_window > 0u && p.prefix_len > p.sliding_window)
        ? (p.prefix_len - p.sliding_window) : 0u;
    uint prefix_span = p.prefix_len - kv_start;
    uint total_scan = prefix_span + p.n_tree;
    device const uint* m_row = TreeMask + qi * p.mask_words;

    float max_logit = -INFINITY;
    float exp_sum = 0.0f;

    for (uint s = 0u; s < total_scan; s++) {
        uint kv_pos;
        if (s < prefix_span) {
            kv_pos = kv_start + s;
        } else {
            uint j = s - prefix_span;
            if (((m_row[j >> 5] >> (j & 31u)) & 1u) == 0u) continue;
            kv_pos = p.prefix_len + j;
        }
        uint phys_blk = uint(BlockTables[kv_pos / p.block_size]);
        uint blk_off = kv_pos % p.block_size;
        uint kv_base = ((phys_blk * p.num_kv_heads + kvh) * p.block_size + blk_off) * p.head_dim;

        float pd = 0.0f;
        for (uint i = 0u; i < n_iters; i++) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) pd += q_reg[i] * load_elem(K_cache, kv_base + d, p.kv_dtype);
        }
        float logit = simd_sum(pd) * p.scale * p.k_scale;
        if (p.logit_softcap > 0.0f) logit = p.logit_softcap * tanh(logit / p.logit_softcap);

        float nm = max(max_logit, logit);
        float resc = isfinite(max_logit) ? exp(max_logit - nm) : 0.0f;
        float prob = exp(logit - nm);
        exp_sum = exp_sum * resc + prob;
        for (uint i = 0u; i < n_iters; i++) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) {
                float vv = load_elem(V_cache, kv_base + d, p.kv_dtype) * p.v_scale;
                acc[i] = acc[i] * resc + prob * vv;
            }
        }
        max_logit = nm;
    }

    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    for (uint i = 0u; i < n_iters; i++) {
        uint d = lane + i * 32u;
        if (d < p.head_dim) store_elem(Out, q_base + d, p.out_dtype, acc[i] * inv);
    }
}

struct KvSlotTransferParams {
    uint num_slots;
    uint num_kv_heads;
    uint block_size;
    uint row_bytes;
    uint dir;
};

// Grid: (num_slots, num_kv_heads, 1), TG: (128, 1, 1)
kernel void kv_slot_transfer_kernel(
    device uchar* Cache [[buffer(0)]],
    device uchar* Staging [[buffer(1)]],
    device const int* Slots [[buffer(2)]],
    constant KvSlotTransferParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint si = tgid.x;
    uint h = tgid.y;
    if (si >= p.num_slots || h >= p.num_kv_heads) return;
    int slot = Slots[si];
    if (slot < 0) return;
    uint blk = uint(slot) / p.block_size;
    uint off = uint(slot) % p.block_size;
    uint c_off = ((blk * p.num_kv_heads + h) * p.block_size + off) * p.row_bytes;
    uint t_off = (si * p.num_kv_heads + h) * p.row_bytes;
    for (uint b = tid; b < p.row_bytes; b += 128u) {
        if (p.dir == 0u) {
            Staging[t_off + b] = Cache[c_off + b];
        } else {
            Cache[c_off + b] = Staging[t_off + b];
        }
    }
}
