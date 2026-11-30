#include "common.cuh"

extern "C" __global__ void reshape_and_cache(
    const uint8_t* K,
    const uint8_t* V,
    uint8_t* k_cache,
    uint8_t* v_cache,
    const int* slot_mapping,
    uint32_t num_tokens,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    int kv_src_dtype,
    int cache_dtype,
    float k_inv_scale,
    float v_inv_scale
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t t = blockIdx.z;
    if (d >= head_dim || h >= num_kv_heads || t >= num_tokens) return;
    int slot = slot_mapping[t];
    if (slot < 0) return;

    uint32_t blk = (uint32_t)slot / block_size;
    uint32_t off = (uint32_t)slot % block_size;
    uint32_t src_idx = (t * num_kv_heads + h) * head_dim + d;
    uint32_t dst_idx = ((blk * num_kv_heads + h) * block_size + off) * head_dim + d;
    store_elem(k_cache, dst_idx, cache_dtype, load_elem(K, src_idx, kv_src_dtype) * k_inv_scale);
    store_elem(v_cache, dst_idx, cache_dtype, load_elem(V, src_idx, kv_src_dtype) * v_inv_scale);
}

extern "C" __global__ void copy_blocks(
    uint8_t* buf,
    const uint32_t* pairs,
    uint32_t num_pairs,
    uint32_t block_bytes
) {
    uint32_t byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t pair_idx = blockIdx.y;
    if (byte_idx >= block_bytes || pair_idx >= num_pairs) return;
    uint32_t src = pairs[pair_idx * 2u];
    uint32_t dst = pairs[pair_idx * 2u + 1u];
    buf[dst * block_bytes + byte_idx] = buf[src * block_bytes + byte_idx];
}

extern "C" __global__ void paged_attention_v1(
    const uint8_t* Q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const int* context_lens,
    uint8_t* Out,
    uint32_t num_seqs,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t max_num_blocks,
    uint32_t sliding_window,
    float scale,
    float logit_softcap,
    float k_scale,
    float v_scale,
    int q_dtype,
    int kv_dtype,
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
    uint32_t kv_start = (sliding_window > 0u && ctx_len > sliding_window) ? (ctx_len - sliding_window) : 0u;

    float q_reg[8];
    float acc[8];
    uint32_t q_base = (seq * num_q_heads + qh) * head_dim;
    for (uint32_t i = 0; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        q_reg[i] = (d < head_dim) ? load_elem(Q, q_base + d, q_dtype) : 0.0f;
        acc[i] = 0.0f;
    }

    float max_logit = -1e38f;
    float exp_sum = 0.0f;
    const int* seq_bt = block_tables + seq * max_num_blocks;

    for (uint32_t kv_pos = kv_start; kv_pos < ctx_len; kv_pos++) {
        uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
        uint32_t blk_off = kv_pos % block_size;
        uint32_t kv_base = ((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim;

        float pd = 0.0f;
        for (uint32_t i = 0; i < 8u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) pd += q_reg[i] * load_elem(k_cache, kv_base + d, kv_dtype);
        }
        float dot = warp_broadcast(warp_reduce_sum(pd), 0);
        float logit = dot * scale * k_scale;
        if (logit_softcap > 0.0f) logit = logit_softcap * tanhf(logit / logit_softcap);

        float new_max = fmaxf(max_logit, logit);
        float resc = (max_logit > -1e37f) ? expf(max_logit - new_max) : 0.0f;
        float prob = expf(logit - new_max);
        exp_sum = exp_sum * resc + prob;
        for (uint32_t i = 0; i < 8u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) {
                acc[i] = acc[i] * resc + prob * (load_elem(v_cache, kv_base + d, kv_dtype) * v_scale);
            }
        }
        max_logit = new_max;
    }

    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    for (uint32_t i = 0; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        if (d < head_dim) store_elem(Out, q_base + d, out_dtype, acc[i] * inv);
    }
}

extern "C" __global__ void paged_attention_v2(
    const uint8_t* Q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const int* context_lens,
    float* tmp_out,
    float* tmp_max,
    float* tmp_sum,
    uint32_t num_seqs,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t max_num_blocks,
    uint32_t sliding_window,
    float scale,
    float logit_softcap,
    float k_scale,
    float v_scale,
    int q_dtype,
    int kv_dtype,
    uint32_t partition_size,
    uint32_t max_num_partitions
) {
    uint32_t qh = blockIdx.x;
    uint32_t seq = blockIdx.y;
    uint32_t part = blockIdx.z;
    uint32_t lane = threadIdx.x;
    if (qh >= num_q_heads || seq >= num_seqs || part >= max_num_partitions) return;

    int raw_ctx = context_lens[seq];
    uint32_t ctx_len = raw_ctx > 0 ? (uint32_t)raw_ctx : 0u;
    uint32_t kv_start_global = (sliding_window > 0u && ctx_len > sliding_window) ? (ctx_len - sliding_window) : 0u;
    uint32_t part_start = max(part * partition_size, kv_start_global);
    uint32_t part_end = min((part + 1u) * partition_size, ctx_len);

    uint32_t meta_idx = (seq * num_q_heads + qh) * max_num_partitions + part;
    if (part_start >= part_end) {
        if (lane == 0u) {
            tmp_max[meta_idx] = -1e38f;
            tmp_sum[meta_idx] = 0.0f;
        }
        return;
    }

    uint32_t gqa = num_q_heads / num_kv_heads;
    uint32_t kvh = qh / gqa;
    uint32_t q_base = (seq * num_q_heads + qh) * head_dim;

    float q_reg[8];
    float acc[8];
    for (uint32_t i = 0; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        q_reg[i] = (d < head_dim) ? load_elem(Q, q_base + d, q_dtype) : 0.0f;
        acc[i] = 0.0f;
    }

    float max_logit = -1e38f;
    float exp_sum = 0.0f;
    const int* seq_bt = block_tables + seq * max_num_blocks;

    for (uint32_t kv_pos = part_start; kv_pos < part_end; kv_pos++) {
        uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
        uint32_t blk_off = kv_pos % block_size;
        uint32_t kv_base = ((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim;

        float pd = 0.0f;
        for (uint32_t i = 0; i < 8u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) pd += q_reg[i] * load_elem(k_cache, kv_base + d, kv_dtype);
        }
        float dot = warp_broadcast(warp_reduce_sum(pd), 0);
        float logit = dot * scale * k_scale;
        if (logit_softcap > 0.0f) logit = logit_softcap * tanhf(logit / logit_softcap);

        float new_max = fmaxf(max_logit, logit);
        float resc = (max_logit > -1e37f) ? expf(max_logit - new_max) : 0.0f;
        float prob = expf(logit - new_max);
        exp_sum = exp_sum * resc + prob;
        for (uint32_t i = 0; i < 8u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) acc[i] = acc[i] * resc + prob * (load_elem(v_cache, kv_base + d, kv_dtype) * v_scale);
        }
        max_logit = new_max;
    }

    if (lane == 0u) {
        tmp_max[meta_idx] = max_logit;
        tmp_sum[meta_idx] = exp_sum;
    }
    uint32_t out_base = meta_idx * head_dim;
    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    for (uint32_t i = 0; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        if (d < head_dim) tmp_out[out_base + d] = acc[i] * inv;
    }
}

extern "C" __global__ void paged_attention_v2_reduce(
    const float* tmp_out,
    const float* tmp_max,
    const float* tmp_sum,
    const int* context_lens,
    uint8_t* Out,
    uint32_t num_seqs,
    uint32_t num_q_heads,
    uint32_t head_dim,
    int out_dtype,
    uint32_t partition_size,
    uint32_t max_num_partitions
) {
    uint32_t qh = blockIdx.x;
    uint32_t seq = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (qh >= num_q_heads || seq >= num_seqs) return;

    int raw_ctx = context_lens[seq];
    uint32_t ctx_len = raw_ctx > 0 ? (uint32_t)raw_ctx : 0u;
    uint32_t num_parts = min((ctx_len + partition_size - 1u) / partition_size, max_num_partitions);

    uint32_t meta_base = (seq * num_q_heads + qh) * max_num_partitions;
    float global_max = -1e38f;
    for (uint32_t pt = 0; pt < num_parts; pt++) {
        global_max = fmaxf(global_max, tmp_max[meta_base + pt]);
    }
    float global_sum = 0.0f;
    for (uint32_t pt = 0; pt < num_parts; pt++) {
        float s = tmp_sum[meta_base + pt];
        if (s > 0.0f) global_sum += s * expf(tmp_max[meta_base + pt] - global_max);
    }

    uint32_t out_base = (seq * num_q_heads + qh) * head_dim;
    for (uint32_t i = 0; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        if (d < head_dim) {
            float acc = 0.0f;
            for (uint32_t pt = 0; pt < num_parts; pt++) {
                float s = tmp_sum[meta_base + pt];
                if (s > 0.0f) {
                    float w = s * expf(tmp_max[meta_base + pt] - global_max);
                    acc += w * tmp_out[(meta_base + pt) * head_dim + d];
                }
            }
            float val = (global_sum > 0.0f) ? (acc / global_sum) : 0.0f;
            store_elem(Out, out_base + d, out_dtype, val);
        }
    }
}

extern "C" __global__ void paged_attention_prefill(
    const uint8_t* Q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const uint32_t* tok_seq_pos,
    uint8_t* Out,
    uint32_t total_q,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t max_num_blocks,
    uint32_t sliding_window,
    float scale,
    float logit_softcap,
    float k_scale,
    float v_scale,
    int q_dtype,
    int kv_dtype,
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

    float q_reg[8];
    float acc[8];
    for (uint32_t i = 0; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        q_reg[i] = (d < head_dim) ? load_elem(Q, q_base + d, q_dtype) : 0.0f;
        acc[i] = 0.0f;
    }

    float max_logit = -1e38f;
    float exp_sum = 0.0f;
    const int* seq_bt = block_tables + seq * max_num_blocks;

    for (uint32_t kv_pos = kv_start; kv_pos < kv_end; kv_pos++) {
        uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
        uint32_t blk_off = kv_pos % block_size;
        uint32_t kv_base = ((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim;

        float pd = 0.0f;
        for (uint32_t i = 0; i < 8u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) pd += q_reg[i] * load_elem(k_cache, kv_base + d, kv_dtype);
        }
        float dot = warp_broadcast(warp_reduce_sum(pd), 0);
        float logit = dot * scale * k_scale;
        if (logit_softcap > 0.0f) logit = logit_softcap * tanhf(logit / logit_softcap);

        float new_max = fmaxf(max_logit, logit);
        float resc = (max_logit > -1e37f) ? expf(max_logit - new_max) : 0.0f;
        float prob = expf(logit - new_max);
        exp_sum = exp_sum * resc + prob;
        for (uint32_t i = 0; i < 8u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) {
                acc[i] = acc[i] * resc + prob * (load_elem(v_cache, kv_base + d, kv_dtype) * v_scale);
            }
        }
        max_logit = new_max;
    }

    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    for (uint32_t i = 0; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        if (d < head_dim) store_elem(Out, q_base + d, out_dtype, acc[i] * inv);
    }
}

extern "C" __global__ void paged_attention_v2(
    const uint8_t* Q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const int* context_lens,
    float* tmp_out,
    float* tmp_max,
    float* tmp_sum,
    uint32_t num_seqs,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t max_num_blocks,
    uint32_t sliding_window,
    float scale,
    float logit_softcap,
    float k_scale,
    float v_scale,
    int q_dtype,
    int kv_dtype,
    uint32_t partition_size,
    uint32_t max_num_partitions
) {
    uint32_t qh = blockIdx.x;
    uint32_t seq = blockIdx.y;
    uint32_t part = blockIdx.z;
    uint32_t lane = threadIdx.x;
    if (qh >= num_q_heads || seq >= num_seqs || part >= max_num_partitions) return;

    int raw_ctx = context_lens[seq];
    uint32_t ctx_len = raw_ctx > 0 ? (uint32_t)raw_ctx : 0u;
    uint32_t kv_start_global = (sliding_window > 0u && ctx_len > sliding_window) ? (ctx_len - sliding_window) : 0u;
    uint32_t part_start = max(part * partition_size, kv_start_global);
    uint32_t part_end = min((part + 1u) * partition_size, ctx_len);

    uint32_t meta_idx = (seq * num_q_heads + qh) * max_num_partitions + part;
    if (part_start >= part_end) {
        if (lane == 0u) {
            tmp_max[meta_idx] = -1e38f;
            tmp_sum[meta_idx] = 0.0f;
        }
        return;
    }

    uint32_t gqa = num_q_heads / num_kv_heads;
    uint32_t kvh = qh / gqa;
    uint32_t q_base = (seq * num_q_heads + qh) * head_dim;

    float q_reg[8];
    float acc[8];
    for (uint32_t i = 0; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        q_reg[i] = (d < head_dim) ? load_elem(Q, q_base + d, q_dtype) : 0.0f;
        acc[i] = 0.0f;
    }

    float max_logit = -1e38f;
    float exp_sum = 0.0f;
    const int* seq_bt = block_tables + seq * max_num_blocks;

    for (uint32_t kv_pos = part_start; kv_pos < part_end; kv_pos++) {
        uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
        uint32_t blk_off = kv_pos % block_size;
        uint32_t kv_base = ((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim;

        float pd = 0.0f;
        for (uint32_t i = 0; i < 8u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) pd += q_reg[i] * load_elem(k_cache, kv_base + d, kv_dtype);
        }
        float dot = warp_broadcast(warp_reduce_sum(pd), 0);
        float logit = dot * scale * k_scale;
        if (logit_softcap > 0.0f) logit = logit_softcap * tanhf(logit / logit_softcap);

        float new_max = fmaxf(max_logit, logit);
        float resc = (max_logit > -1e37f) ? expf(max_logit - new_max) : 0.0f;
        float prob = expf(logit - new_max);
        exp_sum = exp_sum * resc + prob;
        for (uint32_t i = 0; i < 8u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) acc[i] = acc[i] * resc + prob * (load_elem(v_cache, kv_base + d, kv_dtype) * v_scale);
        }
        max_logit = new_max;
    }

    if (lane == 0u) {
        tmp_max[meta_idx] = max_logit;
        tmp_sum[meta_idx] = exp_sum;
    }
    uint32_t out_base = meta_idx * head_dim;
    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    for (uint32_t i = 0; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        if (d < head_dim) tmp_out[out_base + d] = acc[i] * inv;
    }
}

extern "C" __global__ void paged_attention_v2_reduce(
    const float* tmp_out,
    const float* tmp_max,
    const float* tmp_sum,
    const int* context_lens,
    uint8_t* Out,
    uint32_t num_seqs,
    uint32_t num_q_heads,
    uint32_t head_dim,
    int out_dtype,
    uint32_t partition_size,
    uint32_t max_num_partitions
) {
    uint32_t qh = blockIdx.x;
    uint32_t seq = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (qh >= num_q_heads || seq >= num_seqs) return;

    int raw_ctx = context_lens[seq];
    uint32_t ctx_len = raw_ctx > 0 ? (uint32_t)raw_ctx : 0u;
    uint32_t num_parts = min((ctx_len + partition_size - 1u) / partition_size, max_num_partitions);

    uint32_t meta_base = (seq * num_q_heads + qh) * max_num_partitions;
    float global_max = -1e38f;
    for (uint32_t pt = 0; pt < num_parts; pt++) {
        global_max = fmaxf(global_max, tmp_max[meta_base + pt]);
    }
    float global_sum = 0.0f;
    for (uint32_t pt = 0; pt < num_parts; pt++) {
        float s = tmp_sum[meta_base + pt];
        if (s > 0.0f) global_sum += s * expf(tmp_max[meta_base + pt] - global_max);
    }

    uint32_t out_base = (seq * num_q_heads + qh) * head_dim;
    for (uint32_t i = 0; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        if (d < head_dim) {
            float acc = 0.0f;
            for (uint32_t pt = 0; pt < num_parts; pt++) {
                float s = tmp_sum[meta_base + pt];
                if (s > 0.0f) {
                    float w = s * expf(tmp_max[meta_base + pt] - global_max);
                    acc += w * tmp_out[(meta_base + pt) * head_dim + d];
                }
            }
            float val = (global_sum > 0.0f) ? (acc / global_sum) : 0.0f;
            store_elem(Out, out_base + d, out_dtype, val);
        }
    }
}

extern "C" __global__ void full_attention(
    const uint8_t* Q,
    const uint8_t* K,
    const uint8_t* V,
    uint8_t* Out,
    uint32_t batch,
    uint32_t sq,
    uint32_t skv,
    uint32_t hq,
    uint32_t hkv,
    uint32_t head_dim,
    float scale,
    uint32_t is_causal,
    int q_dtype,
    int k_dtype,
    int v_dtype,
    int out_dtype
) {
    uint32_t qh = blockIdx.x;
    uint32_t qi = blockIdx.y;
    uint32_t bi = blockIdx.z;
    uint32_t lane = threadIdx.x;
    if (qh >= hq || qi >= sq || bi >= batch) return;

    uint32_t gqa = hq / hkv;
    uint32_t kvh = qh / gqa;
    uint32_t kv_limit = (is_causal != 0u) ? min(qi + 1u, skv) : skv;
    uint32_t q_base = ((bi * sq + qi) * hq + qh) * head_dim;

    float q_reg[8];
    float acc[8];
    for (uint32_t i = 0; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        q_reg[i] = (d < head_dim) ? load_elem(Q, q_base + d, q_dtype) : 0.0f;
        acc[i] = 0.0f;
    }

    float max_l = -1e38f;
    float sum_e = 0.0f;
    for (uint32_t kvi = 0; kvi < kv_limit; kvi++) {
        uint32_t k_base = ((bi * skv + kvi) * hkv + kvh) * head_dim;
        float pd = 0.0f;
        for (uint32_t i = 0; i < 8u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) pd += q_reg[i] * load_elem(K, k_base + d, k_dtype);
        }
        float l = warp_broadcast(warp_reduce_sum(pd), 0) * scale;
        float nm = fmaxf(max_l, l);
        float resc = (max_l > -1e37f) ? expf(max_l - nm) : 0.0f;
        float pr = expf(l - nm);
        sum_e = sum_e * resc + pr;
        for (uint32_t i = 0; i < 8u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) acc[i] = acc[i] * resc + pr * load_elem(V, k_base + d, v_dtype);
        }
        max_l = nm;
    }

    float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (uint32_t i = 0; i < 8u; i++) {
        uint32_t d = lane + i * 32u;
        if (d < head_dim) store_elem(Out, q_base + d, out_dtype, acc[i] * inv);
    }
}
