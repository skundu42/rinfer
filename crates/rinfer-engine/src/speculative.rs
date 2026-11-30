use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rinfer_models::DraftTree;
use serde::{Deserialize, Serialize};

/// Speculative decoding strategy configuration.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub enum SpeculativeConfig {
    #[default]
    None,
    /// Prompt/context N-Gram suffix lookup lookup proposal (zero extra model weights).
    NGram {
        max_lookup: usize,
        num_spec_tokens: usize,
    },
    /// Smaller draft model rolled out for `num_spec_tokens` steps, then verified by target.
    DraftModel {
        model: String,
        num_spec_tokens: usize,
    },
    /// Multi-Token Prediction (MTP) lookahead proposal verified by target in one step.
    Mtp {
        num_spec_tokens: usize,
    },
    /// EAGLE-2 / EAGLE-3 dynamic tree speculative decoding with single-pass tree verification.
    Eagle {
        model_path: String,
        depth: usize,
        top_k: usize,
        max_tree_nodes: usize,
    },
}

/// Outcome of verifying `K` draft tokens against `K + 1` target logit rows (`R_0..R_K`).
#[derive(Debug, Clone)]
pub struct SpecVerifyResult {
    /// Accepted draft tokens + final bonus/correction token (`1 <= len <= K + 1`).
    pub emitted_tokens: Vec<u32>,
    /// Number of proposed draft tokens accepted before the first rejection (0..=K).
    pub accepted_drafts: usize,
}

/// Proposes up to `k` speculative tokens using longest-suffix N-Gram lookup over `context`.
pub fn propose_ngram_tokens(context: &[u32], max_lookup: usize, k: usize) -> Vec<u32> {
    if k == 0 || context.len() < 2 {
        return Vec::new();
    }
    let max_n = max_lookup.min(context.len() - 1).max(1);
    for n in (1..=max_n).rev() {
        let needle = &context[context.len() - n..];
        let search_end = context.len() - n;
        for start in (0..search_end).rev() {
            if context[start..start + n] == *needle {
                let avail = (context.len() - (start + n)).min(k);
                if avail > 0 {
                    return context[start + n..start + n + avail].to_vec();
                }
            }
        }
    }
    Vec::new()
}

#[inline]
fn argmax_slice(logits: &[f32]) -> u32 {
    let mut best_id = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_id = i as u32;
        }
    }
    best_id
}

fn softmax_slice(logits: &[f32], inv_temp: f32) -> Vec<f32> {
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        let sv = v * inv_temp;
        if sv > max_l {
            max_l = sv;
        }
    }
    let mut probs: Vec<f32> = logits.iter().map(|&v| ((v * inv_temp) - max_l).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        for p in &mut probs {
            *p /= sum;
        }
    } else if !probs.is_empty() {
        probs.fill(0.0);
        probs[0] = 1.0;
    }
    probs
}

/// Exact lossless greedy verification: accepts `draft_tokens[0..i]` while `argmax(R_i) == draft[i]`,
/// then emits `argmax(R_i)` (correction) or `argmax(R_k)` (bonus token if all K drafts accepted).
pub fn verify_draft_greedy(
    target_logits_rows: &[f32],
    vocab_size: usize,
    draft_tokens: &[u32],
) -> SpecVerifyResult {
    let k = draft_tokens.len();
    let mut emitted = Vec::with_capacity(k + 1);
    let mut accepted_drafts = 0usize;

    for i in 0..k {
        let row = &target_logits_rows[i * vocab_size..(i + 1) * vocab_size];
        let tgt = argmax_slice(row);
        if tgt == draft_tokens[i] {
            emitted.push(tgt);
            accepted_drafts += 1;
        } else {
            emitted.push(tgt);
            return SpecVerifyResult {
                emitted_tokens: emitted,
                accepted_drafts,
            };
        }
    }

    // All K drafts accepted -> emit bonus token from row K
    let bonus_row = &target_logits_rows[k * vocab_size..(k + 1) * vocab_size];
    emitted.push(argmax_slice(bonus_row));
    SpecVerifyResult {
        emitted_tokens: emitted,
        accepted_drafts,
    }
}

/// Lossless Leviathan / Chen stochastic speculative verification preserving target distribution.
pub fn verify_draft_stochastic(
    target_logits_rows: &[f32],
    vocab_size: usize,
    draft_tokens: &[u32],
    draft_probs: Option<&[Vec<f32>]>,
    temperature: f32,
    rng: &mut ChaCha8Rng,
) -> SpecVerifyResult {
    if temperature <= 0.0 {
        return verify_draft_greedy(target_logits_rows, vocab_size, draft_tokens);
    }
    let inv_temp = 1.0f32 / temperature.max(1e-5);
    let k = draft_tokens.len();
    let mut emitted = Vec::with_capacity(k + 1);
    let mut accepted_drafts = 0usize;

    for i in 0..k {
        let row = &target_logits_rows[i * vocab_size..(i + 1) * vocab_size];
        let p_t = softmax_slice(row, inv_temp);
        let d = draft_tokens[i] as usize;
        let q_d = draft_probs
            .and_then(|all| all.get(i))
            .and_then(|v| v.get(d).copied())
            .unwrap_or(1.0);
        let p_t_d = *p_t.get(d).unwrap_or(&0.0);

        let accept_prob = if q_d <= 0.0 { 1.0 } else { (p_t_d / q_d).min(1.0) };
        let u: f32 = rng.random();
        if u <= accept_prob {
            emitted.push(draft_tokens[i]);
            accepted_drafts += 1;
        } else {
            // Sample from residual max(0, p_t - q)
            let mut residual = vec![0.0f32; p_t.len()];
            let q_vec = draft_probs.and_then(|all| all.get(i));
            let mut r_sum = 0.0f32;
            for j in 0..p_t.len() {
                let qj = q_vec.and_then(|v| v.get(j).copied()).unwrap_or(if j == d { 1.0 } else { 0.0 });
                let diff = (p_t[j] - qj).max(0.0);
                residual[j] = diff;
                r_sum += diff;
            }
            let corr = if r_sum > 1e-12 {
                sample_categorical(&residual, r_sum, rng)
            } else {
                sample_categorical(&p_t, 1.0, rng)
            };
            emitted.push(corr);
            return SpecVerifyResult {
                emitted_tokens: emitted,
                accepted_drafts,
            };
        }
    }

    let bonus_row = &target_logits_rows[k * vocab_size..(k + 1) * vocab_size];
    let bonus_p = softmax_slice(bonus_row, inv_temp);
    emitted.push(sample_categorical(&bonus_p, 1.0, rng));
    SpecVerifyResult {
        emitted_tokens: emitted,
        accepted_drafts,
    }
}

fn sample_categorical(weights: &[f32], sum: f32, rng: &mut ChaCha8Rng) -> u32 {
    let mut r = rng.random::<f32>() * sum;
    for (i, &w) in weights.iter().enumerate() {
        if r <= w {
            return i as u32;
        }
        r -= w;
    }
    0
}

/// Outcome of verifying a `DraftTree` against `N` target logit rows (`R_0..R_{N-1}`).
#[derive(Debug, Clone)]
pub struct TreeVerifyResult {
    /// Accepted tree node indices along the verified path (excluding root node `0`).
    pub accepted_node_indices: Vec<usize>,
    /// Accepted draft tokens matching `accepted_node_indices`.
    pub accepted_tokens: Vec<u32>,
    /// Bonus or correction token emitted right after `accepted_tokens`.
    pub bonus_token: u32,
    /// Tree node index whose hidden state predicts the next step (`0` if all rejected, else last accepted node).
    pub bonus_node_idx: usize,
}

/// Lossless greedy tree verification along the highest-matching path in `DraftTree`.
pub fn verify_draft_tree_greedy(
    target_logits_rows: &[f32],
    vocab_size: usize,
    tree: &DraftTree,
) -> TreeVerifyResult {
    let n = tree.token_ids.len();
    let mut cur = 0usize;
    let mut accepted_node_indices = Vec::new();
    let mut accepted_tokens = Vec::new();

    while cur < n {
        let row = &target_logits_rows[cur * vocab_size..(cur + 1) * vocab_size];
        let tgt = argmax_slice(row);
        if let Some(child) = ((cur + 1)..n).find(|&c| {
            tree.parent_indices[c] == cur as i32 && tree.token_ids[c] == tgt
        }) {
            accepted_node_indices.push(child);
            accepted_tokens.push(tgt);
            cur = child;
        } else {
            return TreeVerifyResult {
                accepted_node_indices,
                accepted_tokens,
                bonus_token: tgt,
                bonus_node_idx: cur,
            };
        }
    }

    TreeVerifyResult {
        accepted_node_indices,
        accepted_tokens,
        bonus_token: 0,
        bonus_node_idx: 0,
    }
}

/// Exact lossless stochastic tree verification preserving target distribution along tree branches.
pub fn verify_draft_tree_stochastic(
    target_logits_rows: &[f32],
    vocab_size: usize,
    tree: &DraftTree,
    temperature: f32,
    rng: &mut ChaCha8Rng,
) -> TreeVerifyResult {
    if temperature <= 0.0 {
        return verify_draft_tree_greedy(target_logits_rows, vocab_size, tree);
    }
    let inv_t = 1.0f32 / temperature.max(1e-5);
    let n = tree.token_ids.len();
    let mut cur = 0usize;
    let mut accepted_node_indices = Vec::new();
    let mut accepted_tokens = Vec::new();

    while cur < n {
        let row = &target_logits_rows[cur * vocab_size..(cur + 1) * vocab_size];
        let mut p_res = softmax_slice(row, inv_t);
        let children: Vec<usize> = ((cur + 1)..n)
            .filter(|&c| tree.parent_indices[c] == cur as i32)
            .collect();

        let mut accepted_child = None;
        for &c in &children {
            let tok = tree.token_ids[c] as usize;
            let q_vec = tree.draft_probs.as_ref().and_then(|dp| dp.get(c));
            let q_tok = q_vec.and_then(|v| v.get(tok).copied()).unwrap_or(1.0);
            let p_tok = *p_res.get(tok).unwrap_or(&0.0);
            let accept_p = if q_tok <= 0.0 { 1.0 } else { (p_tok / q_tok).min(1.0) };
            let u: f32 = rng.random();
            if u <= accept_p {
                accepted_child = Some(c);
                break;
            }
            let mut sum = 0.0f32;
            for j in 0..p_res.len() {
                let qj = q_vec
                    .and_then(|v| v.get(j).copied())
                    .unwrap_or(if j == tok { 1.0 } else { 0.0 });
                let diff = (p_res[j] - qj).max(0.0);
                p_res[j] = diff;
                sum += diff;
            }
            if sum > 1e-12 {
                for v in &mut p_res {
                    *v /= sum;
                }
            } else {
                p_res = softmax_slice(row, inv_t);
            }
        }

        if let Some(c) = accepted_child {
            accepted_node_indices.push(c);
            accepted_tokens.push(tree.token_ids[c]);
            cur = c;
        } else {
            let bonus = sample_categorical(&p_res, 1.0, rng);
            return TreeVerifyResult {
                accepted_node_indices,
                accepted_tokens,
                bonus_token: bonus,
                bonus_node_idx: cur,
            };
        }
    }

    TreeVerifyResult {
        accepted_node_indices,
        accepted_tokens,
        bonus_token: 0,
        bonus_node_idx: 0,
    }
}
