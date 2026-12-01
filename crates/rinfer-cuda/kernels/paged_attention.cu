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

    float q_reg[16];
    float acc[16];
    uint32_t q_base = (seq * num_q_heads + qh) * head_dim;
    for (uint32_t i = 0; i < 16u; i++) {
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
        for (uint32_t i = 0; i < 16u; i++) {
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
        for (uint32_t i = 0; i < 16u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) {
                acc[i] = acc[i] * resc + prob * (load_elem(v_cache, kv_base + d, kv_dtype) * v_scale);
            }
        }
        max_logit = new_max;
    }

    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    for (uint32_t i = 0; i < 16u; i++) {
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

    float q_reg[16];
    float acc[16];
    for (uint32_t i = 0; i < 16u; i++) {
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
        for (uint32_t i = 0; i < 16u; i++) {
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
        for (uint32_t i = 0; i < 16u; i++) {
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
    for (uint32_t i = 0; i < 16u; i++) {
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
    uint32_t num_parts = (partition_size == 0u)
        ? max_num_partitions
        : min((ctx_len + partition_size - 1u) / partition_size, max_num_partitions);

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
    for (uint32_t i = 0; i < 16u; i++) {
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

    float q_reg[16];
    float acc[16];
    for (uint32_t i = 0; i < 16u; i++) {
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
        for (uint32_t i = 0; i < 16u; i++) {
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
        for (uint32_t i = 0; i < 16u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) {
                acc[i] = acc[i] * resc + prob * (load_elem(v_cache, kv_base + d, kv_dtype) * v_scale);
            }
        }
        max_logit = new_max;
    }

    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    for (uint32_t i = 0; i < 16u; i++) {
        uint32_t d = lane + i * 32u;
        if (d < head_dim) store_elem(Out, q_base + d, out_dtype, acc[i] * inv);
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

    float q_reg[16];
    float acc[16];
    for (uint32_t i = 0; i < 16u; i++) {
        uint32_t d = lane + i * 32u;
        q_reg[i] = (d < head_dim) ? load_elem(Q, q_base + d, q_dtype) : 0.0f;
        acc[i] = 0.0f;
    }

    float max_l = -1e38f;
    float sum_e = 0.0f;
    for (uint32_t kvi = 0; kvi < kv_limit; kvi++) {
        uint32_t k_base = ((bi * skv + kvi) * hkv + kvh) * head_dim;
        float pd = 0.0f;
        for (uint32_t i = 0; i < 16u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) pd += q_reg[i] * load_elem(K, k_base + d, k_dtype);
        }
        float l = warp_broadcast(warp_reduce_sum(pd), 0) * scale;
        float nm = fmaxf(max_l, l);
        float resc = (max_l > -1e37f) ? expf(max_l - nm) : 0.0f;
        float pr = expf(l - nm);
        sum_e = sum_e * resc + pr;
        for (uint32_t i = 0; i < 16u; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) acc[i] = acc[i] * resc + pr * load_elem(V, k_base + d, v_dtype);
        }
        max_l = nm;
    }

    float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (uint32_t i = 0; i < 16u; i++) {
        uint32_t d = lane + i * 32u;
        if (d < head_dim) store_elem(Out, q_base + d, out_dtype, acc[i] * inv);
    }
}

extern "C" __global__ void mla_cache_latent_kernel(
    const uint8_t* C_kv,
    const uint8_t* K_pe,
    uint8_t* LatentCache,
    const int* SlotMap,
    uint32_t num_tokens,
    uint32_t r,
    uint32_t d_rope,
    uint32_t block_size,
    float inv_scale,
    int c_dtype,
    int p_dtype,
    int lc_dtype
) {
    uint32_t ti = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (ti >= num_tokens) return;
    int slot = SlotMap[ti];
    if (slot < 0) return;
    uint32_t lat_dim = r + d_rope;
    uint32_t blk = (uint32_t)slot / block_size;
    uint32_t off = (uint32_t)slot % block_size;
    uint32_t dst_base = (blk * block_size + off) * lat_dim;

    for (uint32_t d = tid; d < r; d += blockDim.x) {
        float v = load_elem(C_kv, ti * r + d, c_dtype) * inv_scale;
        store_elem(LatentCache, dst_base + d, lc_dtype, v);
    }
    for (uint32_t d = tid; d < d_rope; d += blockDim.x) {
        float v = load_elem(K_pe, ti * d_rope + d, p_dtype) * inv_scale;
        store_elem(LatentCache, dst_base + r + d, lc_dtype, v);
    }
}

extern "C" __global__ void mla_paged_attention_kernel(
    const uint8_t* Q_abs,
    const uint8_t* Q_pe,
    const uint8_t* LatentCache,
    const int* BlockTables,
    const int* MetaA,
    const int* MetaB,
    uint8_t* Out,
    uint32_t num_seqs,
    uint32_t num_heads,
    uint32_t r,
    uint32_t d_rope,
    uint32_t block_size,
    uint32_t max_num_blocks,
    uint32_t is_prefill,
    float scale,
    float k_scale,
    int qa_dtype,
    int qp_dtype,
    int lc_dtype,
    int out_dtype
) {
    uint32_t h = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (h >= num_heads) return;

    uint32_t seq = tok;
    uint32_t kv_end = 0u;
    if (is_prefill != 0u) {
        bool found = false;
        for (uint32_t s = 0u; s < num_seqs; s++) {
            uint32_t q0 = (uint32_t)MetaA[s];
            uint32_t q1 = (uint32_t)MetaA[s + 1u];
            if (tok >= q0 && tok < q1) {
                uint32_t q_len = q1 - q0;
                uint32_t prefix_len = (uint32_t)MetaB[s] - q_len;
                seq = s;
                kv_end = prefix_len + (tok - q0) + 1u;
                found = true;
                break;
            }
        }
        if (!found) return;
    } else {
        if (tok >= num_seqs) return;
        int cl = MetaA[tok];
        kv_end = cl > 0 ? (uint32_t)cl : 0u;
    }

    uint32_t lat_dim = r + d_rope;
    uint32_t qa_base = (tok * num_heads + h) * r;
    uint32_t qp_base = (tok * num_heads + h) * d_rope;

    float qa_reg[8];
    float acc[8];
    float qp_reg[2];
    uint32_t n_r = (r + 127u) >> 7;
    if (n_r > 8u) n_r = 8u;
    uint32_t n_p = (d_rope + 127u) >> 7;
    if (n_p > 2u) n_p = 2u;

    for (uint32_t i = 0u; i < n_r; i++) {
        uint32_t d = tid + i * 128u;
        qa_reg[i] = (d < r) ? load_elem(Q_abs, qa_base + d, qa_dtype) : 0.0f;
        acc[i] = 0.0f;
    }
    for (uint32_t i = 0u; i < n_p; i++) {
        uint32_t d = tid + i * 128u;
        qp_reg[i] = (d < d_rope) ? load_elem(Q_pe, qp_base + d, qp_dtype) : 0.0f;
    }

    __shared__ float sg_sum[4];
    float max_logit = -1e38f;
    float exp_sum = 0.0f;
    const int* seq_bt = BlockTables + seq * max_num_blocks;
    uint32_t sg = tid >> 5;
    uint32_t lane = tid & 31u;

    for (uint32_t kv_pos = 0u; kv_pos < kv_end; kv_pos++) {
        uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
        uint32_t blk_off = kv_pos % block_size;
        uint32_t lc_base = (phys_blk * block_size + blk_off) * lat_dim;

        float lv_reg[8];
        float pd = 0.0f;
        for (uint32_t i = 0u; i < n_r; i++) {
            uint32_t d = tid + i * 128u;
            if (d < r) {
                float lv = load_elem(LatentCache, lc_base + d, lc_dtype);
                lv_reg[i] = lv;
                pd += qa_reg[i] * lv;
            } else {
                lv_reg[i] = 0.0f;
            }
        }
        for (uint32_t i = 0u; i < n_p; i++) {
            uint32_t d = tid + i * 128u;
            if (d < d_rope) {
                pd += qp_reg[i] * load_elem(LatentCache, lc_base + r + d, lc_dtype);
            }
        }
        float sp = warp_reduce_sum(pd);
        if (lane == 0u) sg_sum[sg] = sp;
        __syncthreads();
        if (tid == 0u) {
            sg_sum[0] = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3]);
        }
        __syncthreads();

        float logit = sg_sum[0] * scale * k_scale;
        float nm = fmaxf(max_logit, logit);
        float resc = (max_logit > -1e37f) ? expf(max_logit - nm) : 0.0f;
        float prob = expf(logit - nm);
        exp_sum = exp_sum * resc + prob;
        for (uint32_t i = 0u; i < n_r; i++) {
            acc[i] = acc[i] * resc + prob * (lv_reg[i] * k_scale);
        }
        max_logit = nm;
    }

    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    uint32_t out_base = (tok * num_heads + h) * r;
    for (uint32_t i = 0u; i < n_r; i++) {
        uint32_t d = tid + i * 128u;
        if (d < r) {
            store_elem(Out, out_base + d, out_dtype, acc[i] * inv);
        }
    }
}

extern "C" __global__ void paged_attention_tree_kernel(
    const uint8_t* Q,
    const uint8_t* K_cache,
    const uint8_t* V_cache,
    const int* BlockTables,
    const uint32_t* TreeMask,
    uint8_t* Out,
    uint32_t n_tree,
    uint32_t prefix_len,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t mask_words,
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
    uint32_t qi = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (qh >= num_q_heads || qi >= n_tree) return;
    uint32_t gqa_ratio = num_q_heads / num_kv_heads;
    uint32_t kvh = qh / gqa_ratio;
    uint32_t q_base = (qi * num_q_heads + qh) * head_dim;

    float q_reg[16];
    float acc[16];
    uint32_t n_iters = (head_dim + 31u) >> 5;
    if (n_iters > 16u) n_iters = 16u;
    for (uint32_t i = 0u; i < n_iters; i++) {
        uint32_t d = lane + i * 32u;
        q_reg[i] = (d < head_dim) ? load_elem(Q, q_base + d, q_dtype) : 0.0f;
        acc[i] = 0.0f;
    }

    uint32_t kv_start = (sliding_window > 0u && prefix_len > sliding_window)
        ? (prefix_len - sliding_window) : 0u;
    uint32_t prefix_span = prefix_len - kv_start;
    uint32_t total_scan = prefix_span + n_tree;
    const uint32_t* m_row = TreeMask + qi * mask_words;

    float max_logit = -1e38f;
    float exp_sum = 0.0f;

    for (uint32_t s = 0u; s < total_scan; s++) {
        uint32_t kv_pos;
        if (s < prefix_span) {
            kv_pos = kv_start + s;
        } else {
            uint32_t j = s - prefix_span;
            if (((m_row[j >> 5] >> (j & 31u)) & 1u) == 0u) continue;
            kv_pos = prefix_len + j;
        }
        uint32_t phys_blk = (uint32_t)BlockTables[kv_pos / block_size];
        uint32_t blk_off = kv_pos % block_size;
        uint32_t kv_base = ((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim;

        float pd = 0.0f;
        for (uint32_t i = 0u; i < n_iters; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) pd += q_reg[i] * load_elem(K_cache, kv_base + d, kv_dtype);
        }
        float logit = warp_allreduce_sum(pd) * scale * k_scale;
        if (logit_softcap > 0.0f) logit = logit_softcap * tanhf(logit / logit_softcap);

        float nm = fmaxf(max_logit, logit);
        float resc = (max_logit > -1e37f) ? expf(max_logit - nm) : 0.0f;
        float prob = expf(logit - nm);
        exp_sum = exp_sum * resc + prob;
        for (uint32_t i = 0u; i < n_iters; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) {
                float vv = load_elem(V_cache, kv_base + d, kv_dtype) * v_scale;
                acc[i] = acc[i] * resc + prob * vv;
            }
        }
        max_logit = nm;
    }

    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    for (uint32_t i = 0u; i < n_iters; i++) {
        uint32_t d = lane + i * 32u;
        if (d < head_dim) store_elem(Out, q_base + d, out_dtype, acc[i] * inv);
    }
}

extern "C" __global__ void kv_slot_transfer_kernel(
    uint8_t* Cache,
    uint8_t* Staging,
    const int* Slots,
    uint32_t num_slots,
    uint32_t num_kv_heads,
    uint32_t block_size,
    uint32_t row_bytes,
    uint32_t dir
) {
    uint32_t si = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (si >= num_slots || h >= num_kv_heads) return;
    int slot = Slots[si];
    if (slot < 0) return;
    uint32_t blk = (uint32_t)slot / block_size;
    uint32_t off = (uint32_t)slot % block_size;
    uint32_t c_off = ((blk * num_kv_heads + h) * block_size + off) * row_bytes;
    uint32_t t_off = (si * num_kv_heads + h) * row_bytes;
    for (uint32_t b = tid; b < row_bytes; b += blockDim.x) {
        if (dir == 0u) {
            Staging[t_off + b] = Cache[c_off + b];
        } else {
            Cache[c_off + b] = Staging[t_off + b];
        }
    }
}

// ============================================================================
// Vectorized 8-element PagedAttention Decode (F16 / BF16 / F8E4M3, D in {64, 128, 256})
// Processes multiple KV tokens per step via sub-warps and butterfly online-softmax merge.
// ============================================================================
__device__ __forceinline__ void load_vec8_to_f32(
    const uint8_t* ptr,
    int dtype,
    float* out
) {
    if (dtype == DTYPE_F8E4M3) {
        uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&raw);
        for (uint32_t i = 0u; i < 8u; i++) out[i] = fp8_e4m3_to_float(b[i]);
        return;
    }
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
    if (dtype == DTYPE_F16) {
        for (uint32_t i = 0u; i < 8u; i++) out[i] = f16_bits_to_f32(h[i]);
    } else {
        for (uint32_t i = 0u; i < 8u; i++) out[i] = bf16_bits_to_f32(h[i]);
    }
}

extern "C" __global__ void paged_attention_v1_vec(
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
    uint32_t wid = threadIdx.y;
    if (qh >= num_q_heads || seq >= num_seqs) return;

    uint32_t group_lanes = head_dim >> 3;
    uint32_t tokens_per_step = 32u / group_lanes;
    uint32_t sub_id = lane / group_lanes;
    uint32_t sub_lane = lane & (group_lanes - 1u);
    uint32_t d_base = sub_lane * 8u;
    uint32_t sub_mask = (group_lanes == 32u)
        ? 0xFFFFFFFFu
        : (((1u << group_lanes) - 1u) << (sub_id * group_lanes));
    size_t elem_bytes = (kv_dtype == DTYPE_F8E4M3) ? 1u : 2u;

    uint32_t gqa = num_q_heads / num_kv_heads;
    uint32_t kvh = qh / gqa;
    int raw_ctx = context_lens[seq];
    uint32_t ctx_len = raw_ctx > 0 ? (uint32_t)raw_ctx : 0u;
    uint32_t kv_start = (sliding_window > 0u && ctx_len > sliding_window) ? (ctx_len - sliding_window) : 0u;

    uint32_t q_base = (seq * num_q_heads + qh) * head_dim + d_base;
    float q_reg[8];
    float acc[8];
    for (uint32_t i = 0u; i < 8u; i++) {
        q_reg[i] = load_elem(Q, q_base + i, q_dtype);
        acc[i] = 0.0f;
    }

    float max_logit = -1e38f;
    float exp_sum = 0.0f;
    const int* seq_bt = block_tables + seq * max_num_blocks;
    uint32_t step_stride = 4u * tokens_per_step;

    for (uint32_t kv_base = kv_start + wid * tokens_per_step; kv_base < ctx_len; kv_base += step_stride) {
        uint32_t kv_pos = kv_base + sub_id;
        if (kv_pos < ctx_len) {
            uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
            uint32_t blk_off = kv_pos % block_size;
            size_t kv_off = ((size_t)((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim + d_base) * elem_bytes;

            float k_vec[8];
            load_vec8_to_f32(k_cache + kv_off, kv_dtype, k_vec);
            float pd = 0.0f;
            for (uint32_t i = 0u; i < 8u; i++) pd += q_reg[i] * k_vec[i];
            for (uint32_t off = group_lanes >> 1; off > 0u; off >>= 1) {
                pd += __shfl_xor_sync(sub_mask, pd, off);
            }
            float logit = pd * scale * k_scale;
            if (logit_softcap > 0.0f) logit = logit_softcap * tanhf(logit / logit_softcap);

            float new_max = fmaxf(max_logit, logit);
            float resc = (max_logit > -1e37f) ? expf(max_logit - new_max) : 0.0f;
            float prob = expf(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            max_logit = new_max;

            float v_vec[8];
            load_vec8_to_f32(v_cache + kv_off, kv_dtype, v_vec);
            float pv = prob * v_scale;
            for (uint32_t i = 0u; i < 8u; i++) acc[i] = acc[i] * resc + pv * v_vec[i];
        }
    }
    __syncwarp();

    for (uint32_t step = group_lanes; step < 32u; step <<= 1) {
        float peer_max = __shfl_xor_sync(0xFFFFFFFFu, max_logit, step);
        float peer_sum = __shfl_xor_sync(0xFFFFFFFFu, exp_sum, step);
        float new_max = fmaxf(max_logit, peer_max);
        float w0 = (max_logit > -1e37f) ? expf(max_logit - new_max) : 0.0f;
        float w1 = (peer_max > -1e37f) ? expf(peer_max - new_max) : 0.0f;
        exp_sum = exp_sum * w0 + peer_sum * w1;
        max_logit = new_max;
        for (uint32_t i = 0u; i < 8u; i++) {
            float peer_acc = __shfl_xor_sync(0xFFFFFFFFu, acc[i], step);
            acc[i] = acc[i] * w0 + peer_acc * w1;
        }
    }

    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_acc[4][256];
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

extern "C" __global__ void paged_attention_v2_vec(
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
    uint32_t wid = threadIdx.y;
    if (qh >= num_q_heads || seq >= num_seqs || part >= max_num_partitions) return;

    int raw_ctx = context_lens[seq];
    uint32_t ctx_len = raw_ctx > 0 ? (uint32_t)raw_ctx : 0u;
    uint32_t kv_start_global = (sliding_window > 0u && ctx_len > sliding_window) ? (ctx_len - sliding_window) : 0u;
    uint32_t part_start;
    uint32_t part_end;
    if (partition_size == 0u) {
        uint32_t len = (ctx_len > kv_start_global) ? (ctx_len - kv_start_global) : 0u;
        part_start = kv_start_global + (uint32_t)(((uint64_t)len * part) / max_num_partitions);
        part_end = kv_start_global + (uint32_t)(((uint64_t)len * (part + 1u)) / max_num_partitions);
    } else {
        part_start = max(part * partition_size, kv_start_global);
        part_end = min((part + 1u) * partition_size, ctx_len);
    }

    uint32_t meta_idx = (seq * num_q_heads + qh) * max_num_partitions + part;
    if (part_start >= part_end) {
        if (wid == 0u && lane == 0u) {
            tmp_max[meta_idx] = -1e38f;
            tmp_sum[meta_idx] = 0.0f;
        }
        return;
    }

    uint32_t group_lanes = head_dim >> 3;
    uint32_t tokens_per_step = 32u / group_lanes;
    uint32_t sub_id = lane / group_lanes;
    uint32_t sub_lane = lane & (group_lanes - 1u);
    uint32_t d_base = sub_lane * 8u;
    uint32_t sub_mask = (group_lanes == 32u)
        ? 0xFFFFFFFFu
        : (((1u << group_lanes) - 1u) << (sub_id * group_lanes));
    size_t elem_bytes = (kv_dtype == DTYPE_F8E4M3) ? 1u : 2u;

    uint32_t gqa = num_q_heads / num_kv_heads;
    uint32_t kvh = qh / gqa;
    uint32_t q_base = (seq * num_q_heads + qh) * head_dim + d_base;

    float q_reg[8];
    float acc[8];
    for (uint32_t i = 0u; i < 8u; i++) {
        q_reg[i] = load_elem(Q, q_base + i, q_dtype);
        acc[i] = 0.0f;
    }

    float max_logit = -1e38f;
    float exp_sum = 0.0f;
    const int* seq_bt = block_tables + seq * max_num_blocks;
    uint32_t step_stride = 4u * tokens_per_step;

    for (uint32_t kv_base = part_start + wid * tokens_per_step; kv_base < part_end; kv_base += step_stride) {
        uint32_t kv_pos = kv_base + sub_id;
        if (kv_pos < part_end) {
            uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
            uint32_t blk_off = kv_pos % block_size;
            size_t kv_off = ((size_t)((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim + d_base) * elem_bytes;

            float k_vec[8];
            load_vec8_to_f32(k_cache + kv_off, kv_dtype, k_vec);
            float pd = 0.0f;
            for (uint32_t i = 0u; i < 8u; i++) pd += q_reg[i] * k_vec[i];
            for (uint32_t off = group_lanes >> 1; off > 0u; off >>= 1) {
                pd += __shfl_xor_sync(sub_mask, pd, off);
            }
            float logit = pd * scale * k_scale;
            if (logit_softcap > 0.0f) logit = logit_softcap * tanhf(logit / logit_softcap);

            float new_max = fmaxf(max_logit, logit);
            float resc = (max_logit > -1e37f) ? expf(max_logit - new_max) : 0.0f;
            float prob = expf(logit - new_max);
            exp_sum = exp_sum * resc + prob;
            max_logit = new_max;

            float v_vec[8];
            load_vec8_to_f32(v_cache + kv_off, kv_dtype, v_vec);
            float pv = prob * v_scale;
            for (uint32_t i = 0u; i < 8u; i++) acc[i] = acc[i] * resc + pv * v_vec[i];
        }
    }
    __syncwarp();

    for (uint32_t step = group_lanes; step < 32u; step <<= 1) {
        float peer_max = __shfl_xor_sync(0xFFFFFFFFu, max_logit, step);
        float peer_sum = __shfl_xor_sync(0xFFFFFFFFu, exp_sum, step);
        float new_max = fmaxf(max_logit, peer_max);
        float w0 = (max_logit > -1e37f) ? expf(max_logit - new_max) : 0.0f;
        float w1 = (peer_max > -1e37f) ? expf(peer_max - new_max) : 0.0f;
        exp_sum = exp_sum * w0 + peer_sum * w1;
        max_logit = new_max;
        for (uint32_t i = 0u; i < 8u; i++) {
            float peer_acc = __shfl_xor_sync(0xFFFFFFFFu, acc[i], step);
            acc[i] = acc[i] * w0 + peer_acc * w1;
        }
    }

    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_acc[4][256];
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

    if (wid == 0u) {
        float g_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        float w0 = (s_max[0] > -1e37f) ? expf(s_max[0] - g_max) : 0.0f;
        float w1 = (s_max[1] > -1e37f) ? expf(s_max[1] - g_max) : 0.0f;
        float w2 = (s_max[2] > -1e37f) ? expf(s_max[2] - g_max) : 0.0f;
        float w3 = (s_max[3] > -1e37f) ? expf(s_max[3] - g_max) : 0.0f;
        float g_sum = s_sum[0] * w0 + s_sum[1] * w1 + s_sum[2] * w2 + s_sum[3] * w3;
        if (lane == 0u) {
            tmp_max[meta_idx] = g_max;
            tmp_sum[meta_idx] = g_sum;
        }
        if (lane < group_lanes) {
            uint32_t out_base = meta_idx * head_dim + d_base;
            float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
            for (uint32_t i = 0u; i < 8u; i++) {
                uint32_t d = d_base + i;
                float v = s_acc[0][d] * w0 + s_acc[1][d] * w1 + s_acc[2][d] * w2 + s_acc[3][d] * w3;
                tmp_out[out_base + i] = v * inv;
            }
        }
    }
}

// ============================================================================
// Tensor-Core FlashAttention-2 Prefill (Br=64, Bc=32, head_dim in {64, 128})
// Grid: (num_q_heads, max_q_blocks, num_seqs), Block: (32, 4, 1)
// ============================================================================
extern "C" __global__ void flash_attention_prefill_tc(
    const uint8_t* Q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const int* query_start_loc,
    const int* seq_lens,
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
    uint32_t q_blk = blockIdx.y;
    uint32_t seq = blockIdx.z;
    if (qh >= num_q_heads || seq >= num_seqs) return;

    int q0_i = query_start_loc[seq];
    int q1_i = query_start_loc[seq + 1u];
    uint32_t q_start = (uint32_t)q0_i;
    uint32_t q_len = (uint32_t)(q1_i - q0_i);
    uint32_t q_blk_start = q_blk * 64u;
    if (q_blk_start >= q_len) return;

    uint32_t total_ctx = (uint32_t)max(seq_lens[seq], 0);
    uint32_t prefix_len = (total_ctx >= q_len) ? (total_ctx - q_len) : 0u;
    uint32_t valid_q_rows = min(64u, q_len - q_blk_start);
    uint32_t gqa = num_q_heads / num_kv_heads;
    uint32_t kvh = qh / gqa;
    const int* seq_bt = block_tables + (size_t)seq * max_num_blocks;

    uint32_t max_q_pos = prefix_len + q_blk_start + valid_q_rows - 1u;
    uint32_t kv_end = min(total_ctx, max_q_pos + 1u);
    uint32_t min_q_pos = prefix_len + q_blk_start;
    uint32_t kv_start = (sliding_window > 0u && (min_q_pos + 1u) > sliding_window)
        ? (min_q_pos + 1u - sliding_window)
        : 0u;

    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint16_t Q_s[64][136];
    __shared__ uint16_t KV_s[32][136];
    __shared__ uint16_t P_s[64][36];

    for (uint32_t idx = tid; idx < 64u * head_dim; idx += 128u) {
        uint32_t qr = idx / head_dim;
        uint32_t d = idx % head_dim;
        if (qr < valid_q_rows) {
            uint32_t g_tok = q_start + q_blk_start + qr;
            Q_s[qr][d] = f32_to_f16_bits(load_elem(Q, ((size_t)g_tok * num_q_heads + qh) * head_dim + d, q_dtype));
        } else {
            Q_s[qr][d] = 0u;
        }
    }
    __syncthreads();

    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t qr0 = warp_id * 16u + grp;
    uint32_t qr1 = qr0 + 8u;
    uint32_t q_pos0 = prefix_len + q_blk_start + qr0;
    uint32_t q_pos1 = prefix_len + q_blk_start + qr1;
    bool valid_r0 = (warp_id * 16u + grp) < valid_q_rows;
    bool valid_r1 = (warp_id * 16u + grp + 8u) < valid_q_rows;

    float max0 = -1e38f;
    float max1 = -1e38f;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float o_acc[16][4];
    uint32_t n_tiles = head_dim >> 3;
    uint32_t k_tiles = head_dim >> 4;
    for (uint32_t nt = 0u; nt < n_tiles; nt++) {
        for (uint32_t i = 0u; i < 4u; i++) o_acc[nt][i] = 0.0f;
    }

    float qk_scale = scale * k_scale;

    for (uint32_t kv0 = kv_start; kv0 < kv_end; kv0 += 32u) {
        for (uint32_t idx = tid; idx < 32u * head_dim; idx += 128u) {
            uint32_t kr = idx / head_dim;
            uint32_t d = idx % head_dim;
            uint32_t kv_pos = kv0 + kr;
            if (kv_pos < kv_end) {
                uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
                uint32_t blk_off = kv_pos % block_size;
                uint32_t kv_base = ((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim + d;
                KV_s[kr][d] = f32_to_f16_bits(load_elem(k_cache, kv_base, kv_dtype));
            } else {
                KV_s[kr][d] = 0u;
            }
        }
        __syncthreads();

        float s_acc[4][4];
        for (uint32_t j = 0u; j < 4u; j++)
            for (uint32_t i = 0u; i < 4u; i++) s_acc[j][i] = 0.0f;

        for (uint32_t kt = 0u; kt < k_tiles; kt++) {
            uint32_t d0 = kt * 16u + t4 * 2u;
            uint32_t d1 = d0 + 8u;
            uint32_t a0 = *(const uint32_t*)&Q_s[qr0][d0];
            uint32_t a1 = *(const uint32_t*)&Q_s[qr1][d0];
            uint32_t a2 = *(const uint32_t*)&Q_s[qr0][d1];
            uint32_t a3 = *(const uint32_t*)&Q_s[qr1][d1];
            for (uint32_t j = 0u; j < 4u; j++) {
                uint32_t kr = j * 8u + grp;
                uint32_t b0 = *(const uint32_t*)&KV_s[kr][d0];
                uint32_t b1 = *(const uint32_t*)&KV_s[kr][d1];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(s_acc[j][0]), "=f"(s_acc[j][1]), "=f"(s_acc[j][2]), "=f"(s_acc[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "f"(s_acc[j][0]), "f"(s_acc[j][1]), "f"(s_acc[j][2]), "f"(s_acc[j][3])
                );
            }
        }

        float tile_max0 = -1e38f;
        float tile_max1 = -1e38f;
        for (uint32_t j = 0u; j < 4u; j++) {
            for (uint32_t c = 0u; c < 2u; c++) {
                uint32_t kv_pos = kv0 + j * 8u + t4 * 2u + c;
                float l0 = s_acc[j][c] * qk_scale;
                float l1 = s_acc[j][2u + c] * qk_scale;
                if (logit_softcap > 0.0f) {
                    l0 = logit_softcap * tanhf(l0 / logit_softcap);
                    l1 = logit_softcap * tanhf(l1 / logit_softcap);
                }
                bool ok0 = valid_r0 && (kv_pos < kv_end) && (kv_pos <= q_pos0)
                    && (sliding_window == 0u || (q_pos0 + 1u) <= sliding_window || kv_pos >= (q_pos0 + 1u - sliding_window));
                bool ok1 = valid_r1 && (kv_pos < kv_end) && (kv_pos <= q_pos1)
                    && (sliding_window == 0u || (q_pos1 + 1u) <= sliding_window || kv_pos >= (q_pos1 + 1u - sliding_window));
                s_acc[j][c] = ok0 ? l0 : -1e38f;
                s_acc[j][2u + c] = ok1 ? l1 : -1e38f;
                tile_max0 = fmaxf(tile_max0, s_acc[j][c]);
                tile_max1 = fmaxf(tile_max1, s_acc[j][2u + c]);
            }
        }
        tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xFFFFFFFFu, tile_max0, 1));
        tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xFFFFFFFFu, tile_max0, 2));
        tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xFFFFFFFFu, tile_max1, 1));
        tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xFFFFFFFFu, tile_max1, 2));

        float new_max0 = fmaxf(max0, tile_max0);
        float new_max1 = fmaxf(max1, tile_max1);
        float resc0 = (max0 > -1e37f) ? expf(max0 - new_max0) : 0.0f;
        float resc1 = (max1 > -1e37f) ? expf(max1 - new_max1) : 0.0f;

        for (uint32_t nt = 0u; nt < n_tiles; nt++) {
            o_acc[nt][0] *= resc0;
            o_acc[nt][1] *= resc0;
            o_acc[nt][2] *= resc1;
            o_acc[nt][3] *= resc1;
        }

        float tile_sum0 = 0.0f;
        float tile_sum1 = 0.0f;
        for (uint32_t j = 0u; j < 4u; j++) {
            uint32_t col0 = j * 8u + t4 * 2u;
            float p00 = (s_acc[j][0] > -1e37f) ? expf(s_acc[j][0] - new_max0) : 0.0f;
            float p01 = (s_acc[j][1] > -1e37f) ? expf(s_acc[j][1] - new_max0) : 0.0f;
            float p10 = (s_acc[j][2] > -1e37f) ? expf(s_acc[j][2] - new_max1) : 0.0f;
            float p11 = (s_acc[j][3] > -1e37f) ? expf(s_acc[j][3] - new_max1) : 0.0f;
            tile_sum0 += p00 + p01;
            tile_sum1 += p10 + p11;
            P_s[qr0][col0] = f32_to_f16_bits(p00);
            P_s[qr0][col0 + 1u] = f32_to_f16_bits(p01);
            P_s[qr1][col0] = f32_to_f16_bits(p10);
            P_s[qr1][col0 + 1u] = f32_to_f16_bits(p11);
        }
        tile_sum0 += __shfl_xor_sync(0xFFFFFFFFu, tile_sum0, 1);
        tile_sum0 += __shfl_xor_sync(0xFFFFFFFFu, tile_sum0, 2);
        tile_sum1 += __shfl_xor_sync(0xFFFFFFFFu, tile_sum1, 1);
        tile_sum1 += __shfl_xor_sync(0xFFFFFFFFu, tile_sum1, 2);
        sum0 = sum0 * resc0 + tile_sum0;
        sum1 = sum1 * resc1 + tile_sum1;
        max0 = new_max0;
        max1 = new_max1;

        __syncthreads();
        for (uint32_t idx = tid; idx < 32u * head_dim; idx += 128u) {
            uint32_t kr = idx / head_dim;
            uint32_t d = idx % head_dim;
            uint32_t kv_pos = kv0 + kr;
            if (kv_pos < kv_end) {
                uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
                uint32_t blk_off = kv_pos % block_size;
                uint32_t kv_base = ((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim + d;
                KV_s[kr][d] = f32_to_f16_bits(load_elem(v_cache, kv_base, kv_dtype) * v_scale);
            } else {
                KV_s[kr][d] = 0u;
            }
        }
        __syncthreads();

        for (uint32_t kt = 0u; kt < 2u; kt++) {
            uint32_t k_off = kt * 16u;
            uint32_t p0 = *(const uint32_t*)&P_s[qr0][k_off + t4 * 2u];
            uint32_t p1 = *(const uint32_t*)&P_s[qr1][k_off + t4 * 2u];
            uint32_t p2 = *(const uint32_t*)&P_s[qr0][k_off + t4 * 2u + 8u];
            uint32_t p3 = *(const uint32_t*)&P_s[qr1][k_off + t4 * 2u + 8u];
            uint32_t vr0 = k_off + t4 * 2u;
            uint32_t vr1 = vr0 + 8u;
            for (uint32_t nt = 0u; nt < n_tiles; nt++) {
                uint32_t col = nt * 8u + grp;
                uint32_t b0 = (uint32_t)KV_s[vr0][col] | ((uint32_t)KV_s[vr0 + 1u][col] << 16);
                uint32_t b1 = (uint32_t)KV_s[vr1][col] | ((uint32_t)KV_s[vr1 + 1u][col] << 16);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(o_acc[nt][0]), "=f"(o_acc[nt][1]), "=f"(o_acc[nt][2]), "=f"(o_acc[nt][3])
                    : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(b0), "r"(b1),
                      "f"(o_acc[nt][0]), "f"(o_acc[nt][1]), "f"(o_acc[nt][2]), "f"(o_acc[nt][3])
                );
            }
        }
        __syncthreads();
    }

    float inv0 = (sum0 > 0.0f) ? (1.0f / sum0) : 0.0f;
    float inv1 = (sum1 > 0.0f) ? (1.0f / sum1) : 0.0f;
    uint32_t g_tok0 = q_start + q_blk_start + warp_id * 16u + grp;
    uint32_t g_tok1 = g_tok0 + 8u;
    for (uint32_t nt = 0u; nt < n_tiles; nt++) {
        uint32_t d0 = nt * 8u + t4 * 2u;
        if (valid_r0) {
            size_t ob = ((size_t)g_tok0 * num_q_heads + qh) * head_dim + d0;
            store_elem(Out, ob, out_dtype, o_acc[nt][0] * inv0);
            store_elem(Out, ob + 1u, out_dtype, o_acc[nt][1] * inv0);
        }
        if (valid_r1) {
            size_t ob = ((size_t)g_tok1 * num_q_heads + qh) * head_dim + d0;
            store_elem(Out, ob, out_dtype, o_acc[nt][2] * inv1);
            store_elem(Out, ob + 1u, out_dtype, o_acc[nt][3] * inv1);
        }
    }
#else
    for (uint32_t qr = tid; qr < valid_q_rows; qr += 128u) {
        uint32_t g_tok = q_start + q_blk_start + qr;
        uint32_t q_pos = prefix_len + q_blk_start + qr;
        uint32_t tok_end = min(total_ctx, q_pos + 1u);
        uint32_t tok_start = (sliding_window > 0u && tok_end > sliding_window) ? (tok_end - sliding_window) : 0u;
        float q_loc[128];
        float o_loc[128];
        for (uint32_t d = 0u; d < head_dim; d++) {
            q_loc[d] = load_elem(Q, ((size_t)g_tok * num_q_heads + qh) * head_dim + d, q_dtype);
            o_loc[d] = 0.0f;
        }
        float mx = -1e38f;
        float es = 0.0f;
        for (uint32_t kv_pos = tok_start; kv_pos < tok_end; kv_pos++) {
            uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
            uint32_t blk_off = kv_pos % block_size;
            uint32_t kv_base = ((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < head_dim; d++) {
                dot += q_loc[d] * load_elem(k_cache, kv_base + d, kv_dtype);
            }
            float logit = dot * scale * k_scale;
            if (logit_softcap > 0.0f) logit = logit_softcap * tanhf(logit / logit_softcap);
            float nm = fmaxf(mx, logit);
            float resc = (mx > -1e37f) ? expf(mx - nm) : 0.0f;
            float prob = expf(logit - nm);
            es = es * resc + prob;
            mx = nm;
            for (uint32_t d = 0u; d < head_dim; d++) {
                o_loc[d] = o_loc[d] * resc + prob * (load_elem(v_cache, kv_base + d, kv_dtype) * v_scale);
            }
        }
        float inv = (es > 0.0f) ? (1.0f / es) : 0.0f;
        size_t ob = ((size_t)g_tok * num_q_heads + qh) * head_dim;
        for (uint32_t d = 0u; d < head_dim; d++) {
            store_elem(Out, ob + d, out_dtype, o_loc[d] * inv);
        }
    }
#endif
}

extern "C" __global__ void build_prefill_tok_seq_pos_kernel(
    const int* query_start_loc,
    const int* seq_lens,
    uint32_t* tok_seq_pos,
    uint32_t num_seqs,
    uint32_t total_q
) {
    uint32_t seq = blockIdx.x;
    if (seq >= num_seqs) return;
    int q0_i = query_start_loc[seq];
    int q1_i = query_start_loc[seq + 1u];
    int ctx_i = seq_lens[seq];
    uint32_t q0 = q0_i > 0 ? (uint32_t)q0_i : 0u;
    uint32_t q1 = q1_i > 0 ? (uint32_t)q1_i : 0u;
    if (q1 <= q0) return;
    uint32_t q_len = q1 - q0;
    uint32_t total_ctx = ctx_i > 0 ? (uint32_t)ctx_i : 0u;
    uint32_t prefix_len = (total_ctx >= q_len) ? (total_ctx - q_len) : 0u;
    for (uint32_t off = threadIdx.x; off < q_len; off += blockDim.x) {
        uint32_t t = q0 + off;
        if (t < total_q) {
            tok_seq_pos[t * 2u] = seq;
            tok_seq_pos[t * 2u + 1u] = prefix_len + off;
        }
    }
}

// ============================================================================
// TurboQuant3 (~3-bit WHT + 2-bit Lloyd-Max + 1-bit QJL K, 3-bit Lloyd-Max V)
// ============================================================================
#define TQ3_SEED_K   0xA5A55A5Au
#define TQ3_SEED_QJL 0x3C6EF372u
#define TQ3_SEED_V   0x517CC1B7u
#define TQ3_QJL_COEFF 1.253314137f

__device__ __forceinline__ float tq3_sign(uint32_t seed, uint32_t d) {
    uint32_t x = seed ^ d;
    uint32_t h = x * 0x9E3779B1u;
    h = (h >> 15) ^ (x * 0x85EBCA77u);
    return ((h & 1u) != 0u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void tq3_wht_inplace(float* buf, uint32_t n, uint32_t lane) {
    for (uint32_t len = 1u; len < n; len <<= 1) {
        uint32_t half_n = n >> 1;
        for (uint32_t i = lane; i < half_n; i += 32u) {
            uint32_t blk = i / len;
            uint32_t off = i % len;
            uint32_t a = blk * (len << 1) + off;
            uint32_t b = a + len;
            float xa = buf[a];
            float xb = buf[b];
            buf[a] = xa + xb;
            buf[b] = xa - xb;
        }
        __syncwarp();
    }
    float inv_sqrt_n = rsqrtf((float)n);
    for (uint32_t d = lane; d < n; d += 32u) {
        buf[d] *= inv_sqrt_n;
    }
    __syncwarp();
}

__device__ __forceinline__ float tq3_c2(uint8_t idx) {
    const float c[4] = { -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f };
    return c[idx & 3u];
}

__device__ __forceinline__ float tq3_c3(uint8_t idx) {
    const float c[8] = {
        -2.1519927f, -1.3439093f, -0.7560052f, -0.2450942f,
         0.2450942f,  0.7560052f,  1.3439093f,  2.1519927f
    };
    return c[idx & 7u];
}

__device__ __forceinline__ uint8_t tq3_quant_c2(float x_sc) {
    if (x_sc < -0.9815988f) return 0u;
    if (x_sc < 0.0f) return 1u;
    if (x_sc < 0.9815988f) return 2u;
    return 3u;
}

__device__ __forceinline__ uint8_t tq3_quant_c3(float x_sc) {
    const float t[7] = {
        -1.7479510f, -1.0499573f, -0.5005497f, 0.0f, 0.5005497f, 1.0499573f, 1.7479510f
    };
    uint8_t idx = 0u;
    for (uint32_t i = 0u; i < 7u; i++) {
        if (x_sc >= t[i]) idx += 1u;
    }
    return idx;
}

__device__ __forceinline__ float read_f32_unaligned_cu(const uint8_t* p) {
    uint32_t b = (uint32_t)p[0]
               | ((uint32_t)p[1] << 8)
               | ((uint32_t)p[2] << 16)
               | ((uint32_t)p[3] << 24);
    return __uint_as_float(b);
}

__device__ __forceinline__ void write_f32_unaligned_cu(uint8_t* p, float v) {
    uint32_t b = __float_as_uint(v);
    p[0] = (uint8_t)(b & 0xFFu);
    p[1] = (uint8_t)((b >> 8) & 0xFFu);
    p[2] = (uint8_t)((b >> 16) & 0xFFu);
    p[3] = (uint8_t)((b >> 24) & 0xFFu);
}

extern "C" __global__ void reshape_and_cache_tq3_kernel(
    const uint8_t* K,
    const uint8_t* V,
    uint8_t* k_cache,
    uint8_t* v_cache,
    const int* slot_mapping,
    uint32_t num_tokens,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t k_row_bytes,
    uint32_t v_row_bytes,
    int src_dtype
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (h >= num_kv_heads || t >= num_tokens) return;
    int slot = slot_mapping[t];
    if (slot < 0) return;

    uint32_t d4 = head_dim >> 2;
    uint32_t d8 = head_dim >> 3;
    float sqrt_d = sqrtf((float)head_dim);
    float inv_sqrt_d = 1.0f / sqrt_d;

    uint32_t blk = (uint32_t)slot / block_size;
    uint32_t off = (uint32_t)slot % block_size;
    uint32_t src_base = (t * num_kv_heads + h) * head_dim;
    uint32_t slot_idx = (blk * num_kv_heads + h) * block_size + off;
    uint8_t* kr = k_cache + slot_idx * k_row_bytes;
    uint8_t* vr = v_cache + slot_idx * v_row_bytes;

    __shared__ float buf[256];
    __shared__ uint8_t q_idx[256];

    float k_ss = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        float x = load_elem(K, src_base + d, src_dtype);
        buf[d] = x;
        k_ss += x * x;
    }
    float k_norm = sqrtf(warp_allreduce_sum(k_ss));
    if (k_norm <= 1e-8f) {
        for (uint32_t b = lane; b < k_row_bytes; b += 32u) kr[b] = 0u;
    } else {
        float inv_kn = 1.0f / k_norm;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            buf[d] = (buf[d] * inv_kn) * tq3_sign(TQ3_SEED_K, d);
        }
        __syncwarp();
        tq3_wht_inplace(buf, head_dim, lane);

        float res_ss = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float u = buf[d];
            uint8_t q2 = tq3_quant_c2(u * sqrt_d);
            q_idx[d] = q2;
            float diff = u - tq3_c2(q2) * inv_sqrt_d;
            buf[d] = diff;
            res_ss += diff * diff;
        }
        float res_norm = sqrtf(warp_allreduce_sum(res_ss));
        __syncwarp();

        for (uint32_t b = lane; b < d4; b += 32u) {
            kr[b] = q_idx[b * 4u]
                  | (q_idx[b * 4u + 1u] << 2)
                  | (q_idx[b * 4u + 2u] << 4)
                  | (q_idx[b * 4u + 3u] << 6);
        }
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            buf[d] *= tq3_sign(TQ3_SEED_QJL, d);
        }
        __syncwarp();
        tq3_wht_inplace(buf, head_dim, lane);

        for (uint32_t d = lane; d < head_dim; d += 32u) {
            q_idx[d] = (buf[d] >= 0.0f) ? 1u : 0u;
        }
        __syncwarp();
        for (uint32_t b = lane; b < d8; b += 32u) {
            uint8_t byte1 = 0u;
            for (uint32_t j = 0u; j < 8u; j++) {
                byte1 |= (q_idx[b * 8u + j] << j);
            }
            kr[d4 + b] = byte1;
        }
        if (lane == 0u) {
            write_f32_unaligned_cu(kr + d4 + d8, k_norm);
            write_f32_unaligned_cu(kr + d4 + d8 + 4u, res_norm);
        }
    }

    float v_ss = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        float x = load_elem(V, src_base + d, src_dtype);
        buf[d] = x;
        v_ss += x * x;
    }
    float v_norm = sqrtf(warp_allreduce_sum(v_ss));
    if (v_norm <= 1e-8f) {
        for (uint32_t b = lane; b < v_row_bytes; b += 32u) vr[b] = 0u;
    } else {
        float inv_vn = 1.0f / v_norm;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            buf[d] = (buf[d] * inv_vn) * tq3_sign(TQ3_SEED_V, d);
        }
        __syncwarp();
        tq3_wht_inplace(buf, head_dim, lane);

        for (uint32_t d = lane; d < head_dim; d += 32u) {
            q_idx[d] = tq3_quant_c3(buf[d] * sqrt_d);
        }
        __syncwarp();
        for (uint32_t g = lane; g < d8; g += 32u) {
            uint32_t w24 = 0u;
            for (uint32_t j = 0u; j < 8u; j++) {
                w24 |= ((uint32_t)q_idx[g * 8u + j] << (3u * j));
            }
            vr[g * 3u] = (uint8_t)(w24 & 0xFFu);
            vr[g * 3u + 1u] = (uint8_t)((w24 >> 8) & 0xFFu);
            vr[g * 3u + 2u] = (uint8_t)((w24 >> 16) & 0xFFu);
        }
        if (lane == 0u) {
            write_f32_unaligned_cu(vr + d8 * 3u, v_norm);
        }
    }
}

__device__ __forceinline__ void tq3_attend_warp_cu(
    const uint8_t* Q,
    uint32_t q_base,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* seq_bt,
    uint8_t* Out,
    uint32_t num_kv_heads,
    uint32_t kvh,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t kv_start,
    uint32_t kv_end,
    uint32_t k_row_bytes,
    uint32_t v_row_bytes,
    float scale,
    float logit_softcap,
    int q_dtype,
    int out_dtype,
    float* wht_buf,
    uint32_t lane
) {
    uint32_t n_iters = (head_dim + 31u) >> 5;
    float inv_sqrt_d = rsqrtf((float)head_dim);
    uint32_t d4 = head_dim >> 2;
    uint32_t d8 = head_dim >> 3;

    if (kv_start >= kv_end) {
        for (uint32_t d = lane; d < head_dim; d += 32u) store_elem(Out, q_base + d, out_dtype, 0.0f);
        return;
    }

    for (uint32_t d = lane; d < head_dim; d += 32u) {
        wht_buf[d] = load_elem(Q, q_base + d, q_dtype) * tq3_sign(TQ3_SEED_K, d);
    }
    __syncwarp();
    tq3_wht_inplace(wht_buf, head_dim, lane);

    float q_rot[8];
    for (uint32_t i = 0u; i < n_iters; i++) {
        uint32_t d = lane + i * 32u;
        q_rot[i] = wht_buf[d];
        wht_buf[d] = q_rot[i] * tq3_sign(TQ3_SEED_QJL, d);
    }
    __syncwarp();
    tq3_wht_inplace(wht_buf, head_dim, lane);

    float q_qjl[8];
    float acc_rot[8];
    for (uint32_t i = 0u; i < n_iters; i++) {
        q_qjl[i] = wht_buf[lane + i * 32u];
        acc_rot[i] = 0.0f;
    }

    float max_logit = -1e38f;
    float exp_sum = 0.0f;

    for (uint32_t kv_pos = kv_start; kv_pos < kv_end; kv_pos++) {
        uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
        uint32_t blk_off = kv_pos % block_size;
        uint32_t slot_idx = (phys_blk * num_kv_heads + kvh) * block_size + blk_off;
        const uint8_t* kr = k_cache + slot_idx * k_row_bytes;
        const uint8_t* vr = v_cache + slot_idx * v_row_bytes;

        float k_norm = read_f32_unaligned_cu(kr + d4 + d8);
        float res_norm = read_f32_unaligned_cu(kr + d4 + d8 + 4u);
        float v_norm = read_f32_unaligned_cu(vr + d8 * 3u);

        float p_mse = 0.0f;
        float p_qjl = 0.0f;
        if (k_norm > 0.0f) {
            for (uint32_t i = 0u; i < n_iters; i++) {
                uint32_t d = lane + i * 32u;
                uint8_t q2 = (kr[d >> 2] >> ((d & 3u) * 2u)) & 3u;
                p_mse += q_rot[i] * (tq3_c2(q2) * inv_sqrt_d);
                uint8_t bit = (kr[d4 + (d >> 3)] >> (d & 7u)) & 1u;
                p_qjl += q_qjl[i] * ((bit != 0u) ? 1.0f : -1.0f);
            }
        }
        float dot_mse = warp_allreduce_sum(p_mse);
        float dot_qjl = warp_allreduce_sum(p_qjl);
        float logit = k_norm * (dot_mse + TQ3_QJL_COEFF * inv_sqrt_d * res_norm * dot_qjl) * scale;
        if (logit_softcap > 0.0f) logit = logit_softcap * tanhf(logit / logit_softcap);

        float nm = fmaxf(max_logit, logit);
        float resc = (max_logit > -1e37f) ? expf(max_logit - nm) : 0.0f;
        float prob = expf(logit - nm);
        exp_sum = exp_sum * resc + prob;
        float pv = prob * v_norm * inv_sqrt_d;
        for (uint32_t i = 0u; i < n_iters; i++) {
            uint32_t d = lane + i * 32u;
            uint32_t g = d >> 3;
            uint32_t j = d & 7u;
            uint32_t w24 = (uint32_t)vr[g * 3u]
                         | ((uint32_t)vr[g * 3u + 1u] << 8)
                         | ((uint32_t)vr[g * 3u + 2u] << 16);
            uint8_t q3 = (uint8_t)((w24 >> (3u * j)) & 7u);
            acc_rot[i] = acc_rot[i] * resc + pv * tq3_c3(q3);
        }
        max_logit = nm;
    }

    float inv = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
    for (uint32_t i = 0u; i < n_iters; i++) {
        wht_buf[lane + i * 32u] = acc_rot[i] * inv;
    }
    __syncwarp();
    tq3_wht_inplace(wht_buf, head_dim, lane);

    for (uint32_t d = lane; d < head_dim; d += 32u) {
        store_elem(Out, q_base + d, out_dtype, wht_buf[d] * tq3_sign(TQ3_SEED_V, d));
    }
}

extern "C" __global__ void paged_attention_tq3_decode_kernel(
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
    uint32_t k_row_bytes,
    uint32_t v_row_bytes,
    float scale,
    float logit_softcap,
    int q_dtype,
    int out_dtype
) {
    uint32_t qh = blockIdx.x;
    uint32_t seq = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (qh >= num_q_heads || seq >= num_seqs) return;
    uint32_t kvh = qh / (num_q_heads / num_kv_heads);
    int cl = context_lens[seq];
    uint32_t ctx_len = cl > 0 ? (uint32_t)cl : 0u;
    uint32_t kv_start = (sliding_window > 0u && ctx_len > sliding_window) ? (ctx_len - sliding_window) : 0u;
    uint32_t q_base = (seq * num_q_heads + qh) * head_dim;
    __shared__ float wht_buf[256];
    tq3_attend_warp_cu(
        Q, q_base, k_cache, v_cache, block_tables + seq * max_num_blocks, Out,
        num_kv_heads, kvh, head_dim, block_size, kv_start, ctx_len, k_row_bytes, v_row_bytes,
        scale, logit_softcap, q_dtype, out_dtype, wht_buf, lane
    );
}

extern "C" __global__ void paged_attention_tq3_prefill_kernel(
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
    uint32_t k_row_bytes,
    uint32_t v_row_bytes,
    float scale,
    float logit_softcap,
    int q_dtype,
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
    uint32_t kvh = qh / (num_q_heads / num_kv_heads);
    uint32_t q_base = (tok * num_q_heads + qh) * head_dim;
    __shared__ float wht_buf[256];
    tq3_attend_warp_cu(
        Q, q_base, k_cache, v_cache, block_tables + seq * max_num_blocks, Out,
        num_kv_heads, kvh, head_dim, block_size, kv_start, kv_end, k_row_bytes, v_row_bytes,
        scale, logit_softcap, q_dtype, out_dtype, wht_buf, lane
    );
}

// ============================================================================
// FlashInfer Cascade Attention (Shared Prefix Cooperative Tile + LSE Merge)
// ============================================================================
extern "C" __global__ void paged_attention_cascade_prefix_kernel(
    const uint8_t* Q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* shared_block_table,
    float* PrefixOut,
    float* PrefixLse,
    uint32_t num_seqs,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t prefix_len,
    float scale,
    float logit_softcap,
    float k_scale,
    float v_scale,
    int q_dtype,
    int kv_dtype
) {
    uint32_t qh = blockIdx.x;
    uint32_t warp_id = threadIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t seq = blockIdx.y * 8u + warp_id;
    uint32_t tid_in_tg = warp_id * 32u + lane;
    if (qh >= num_q_heads) return;

    uint32_t kvh = qh / (num_q_heads / num_kv_heads);
    bool active = (seq < num_seqs);

    if (prefix_len == 0u) {
        if (active) {
            uint32_t base = (seq * num_q_heads + qh) * head_dim;
            for (uint32_t d = lane; d < head_dim; d += 32u) PrefixOut[base + d] = 0.0f;
            if (lane == 0u) PrefixLse[seq * num_q_heads + qh] = -1e38f;
        }
        return;
    }

    float q_reg[8];
    float acc[8];
    uint32_t n_iters = (head_dim + 31u) >> 5;
    uint32_t q_base = (seq * num_q_heads + qh) * head_dim;
    for (uint32_t i = 0u; i < n_iters; i++) {
        uint32_t d = lane + i * 32u;
        q_reg[i] = (active && d < head_dim) ? load_elem(Q, q_base + d, q_dtype) : 0.0f;
        acc[i] = 0.0f;
    }

    __shared__ float K_tile[16u * 128u];
    __shared__ float V_tile[16u * 128u];

    float max_l = -1e38f;
    float sum_e = 0.0f;

    if (head_dim <= 128u) {
        for (uint32_t tile_start = 0u; tile_start < prefix_len; tile_start += 16u) {
            uint32_t tile_len = min(16u, prefix_len - tile_start);
            uint32_t total_elems = tile_len * head_dim;
            for (uint32_t idx = tid_in_tg; idx < total_elems; idx += 256u) {
                uint32_t kt = idx / head_dim;
                uint32_t d = idx - kt * head_dim;
                uint32_t kv_pos = tile_start + kt;
                uint32_t phys_blk = (uint32_t)shared_block_table[kv_pos / block_size];
                uint32_t blk_off = kv_pos % block_size;
                uint32_t kv_base = ((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim;
                K_tile[kt * 128u + d] = load_elem(k_cache, kv_base + d, kv_dtype);
                V_tile[kt * 128u + d] = load_elem(v_cache, kv_base + d, kv_dtype) * v_scale;
            }
            __syncthreads();

            if (active) {
                for (uint32_t kt = 0u; kt < tile_len; kt++) {
                    float pd = 0.0f;
                    for (uint32_t i = 0u; i < n_iters; i++) {
                        uint32_t d = lane + i * 32u;
                        if (d < head_dim) pd += q_reg[i] * K_tile[kt * 128u + d];
                    }
                    float logit = warp_allreduce_sum(pd) * scale * k_scale;
                    if (logit_softcap > 0.0f) logit = logit_softcap * tanhf(logit / logit_softcap);
                    float nm = fmaxf(max_l, logit);
                    float resc = (max_l > -1e37f) ? expf(max_l - nm) : 0.0f;
                    float prob = expf(logit - nm);
                    sum_e = sum_e * resc + prob;
                    for (uint32_t i = 0u; i < n_iters; i++) {
                        uint32_t d = lane + i * 32u;
                        if (d < head_dim) acc[i] = acc[i] * resc + prob * V_tile[kt * 128u + d];
                    }
                    max_l = nm;
                }
            }
            __syncthreads();
        }
    } else if (active) {
        for (uint32_t kv_pos = 0u; kv_pos < prefix_len; kv_pos++) {
            uint32_t phys_blk = (uint32_t)shared_block_table[kv_pos / block_size];
            uint32_t blk_off = kv_pos % block_size;
            uint32_t kv_base = ((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim;
            float pd = 0.0f;
            for (uint32_t i = 0u; i < n_iters; i++) {
                uint32_t d = lane + i * 32u;
                if (d < head_dim) pd += q_reg[i] * load_elem(k_cache, kv_base + d, kv_dtype);
            }
            float logit = warp_allreduce_sum(pd) * scale * k_scale;
            if (logit_softcap > 0.0f) logit = logit_softcap * tanhf(logit / logit_softcap);
            float nm = fmaxf(max_l, logit);
            float resc = (max_l > -1e37f) ? expf(max_l - nm) : 0.0f;
            float prob = expf(logit - nm);
            sum_e = sum_e * resc + prob;
            for (uint32_t i = 0u; i < n_iters; i++) {
                uint32_t d = lane + i * 32u;
                if (d < head_dim) acc[i] = acc[i] * resc + prob * (load_elem(v_cache, kv_base + d, kv_dtype) * v_scale);
            }
            max_l = nm;
        }
    }

    if (active) {
        float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (uint32_t i = 0u; i < n_iters; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) PrefixOut[q_base + d] = acc[i] * inv;
        }
        if (lane == 0u) {
            PrefixLse[seq * num_q_heads + qh] = (sum_e > 0.0f) ? (max_l + logf(sum_e)) : -1e38f;
        }
    }
}

extern "C" __global__ void paged_attention_cascade_suffix_merge_kernel(
    const uint8_t* Q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const int* context_lens,
    const float* PrefixOut,
    const float* PrefixLse,
    uint8_t* Out,
    uint32_t num_seqs,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t max_num_blocks,
    uint32_t prefix_len,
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

    uint32_t kvh = qh / (num_q_heads / num_kv_heads);
    int cl = context_lens[seq];
    uint32_t ctx_len = cl > 0 ? (uint32_t)cl : 0u;
    uint32_t kv_start = min(prefix_len, ctx_len);
    uint32_t q_base = (seq * num_q_heads + qh) * head_dim;

    float q_reg[8];
    float acc_s[8];
    uint32_t n_iters = (head_dim + 31u) >> 5;
    for (uint32_t i = 0u; i < n_iters; i++) {
        uint32_t d = lane + i * 32u;
        q_reg[i] = (d < head_dim) ? load_elem(Q, q_base + d, q_dtype) : 0.0f;
        acc_s[i] = 0.0f;
    }

    const int* seq_bt = block_tables + seq * max_num_blocks;
    float max_s = -1e38f;
    float sum_s = 0.0f;
    for (uint32_t kv_pos = kv_start; kv_pos < ctx_len; kv_pos++) {
        uint32_t phys_blk = (uint32_t)seq_bt[kv_pos / block_size];
        uint32_t blk_off = kv_pos % block_size;
        uint32_t kv_base = ((phys_blk * num_kv_heads + kvh) * block_size + blk_off) * head_dim;
        float pd = 0.0f;
        for (uint32_t i = 0u; i < n_iters; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) pd += q_reg[i] * load_elem(k_cache, kv_base + d, kv_dtype);
        }
        float logit = warp_allreduce_sum(pd) * scale * k_scale;
        if (logit_softcap > 0.0f) logit = logit_softcap * tanhf(logit / logit_softcap);
        float nm = fmaxf(max_s, logit);
        float resc = (max_s > -1e37f) ? expf(max_s - nm) : 0.0f;
        float prob = expf(logit - nm);
        sum_s = sum_s * resc + prob;
        for (uint32_t i = 0u; i < n_iters; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) acc_s[i] = acc_s[i] * resc + prob * (load_elem(v_cache, kv_base + d, kv_dtype) * v_scale);
        }
        max_s = nm;
    }

    float lse_p = (prefix_len > 0u) ? PrefixLse[seq * num_q_heads + qh] : -1e38f;
    float lse_s = (sum_s > 0.0f) ? (max_s + logf(sum_s)) : -1e38f;
    float suf_inv = (sum_s > 0.0f) ? (1.0f / sum_s) : 0.0f;

    if (lse_p > -1e37f && lse_s > -1e37f) {
        float m = fmaxf(lse_p, lse_s);
        float wp = expf(lse_p - m);
        float ws = expf(lse_s - m);
        float inv = 1.0f / (wp + ws);
        for (uint32_t i = 0u; i < n_iters; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) {
                float p_val = PrefixOut[q_base + d];
                float s_val = acc_s[i] * suf_inv;
                store_elem(Out, q_base + d, out_dtype, (wp * p_val + ws * s_val) * inv);
            }
        }
    } else if (lse_p > -1e37f) {
        for (uint32_t i = 0u; i < n_iters; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) store_elem(Out, q_base + d, out_dtype, PrefixOut[q_base + d]);
        }
    } else if (lse_s > -1e37f) {
        for (uint32_t i = 0u; i < n_iters; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) store_elem(Out, q_base + d, out_dtype, acc_s[i] * suf_inv);
        }
    } else {
        for (uint32_t i = 0u; i < n_iters; i++) {
            uint32_t d = lane + i * 32u;
            if (d < head_dim) store_elem(Out, q_base + d, out_dtype, 0.0f);
        }
    }
}
