use crate::guided::{GuidedState, VocabTokenTable};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenLogprob {
    pub token_id: u32,
    pub token: String,
    pub logprob: f32,
    pub top_logprobs: Vec<(u32, String, f32)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub max_tokens: usize,
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<u32>,
    pub seed: Option<u64>,
    pub n: usize,
    #[serde(default)]
    pub logit_bias: HashMap<u32, f32>,
    #[serde(default)]
    pub logprobs: bool,
    #[serde(default)]
    pub top_logprobs: usize,
    #[serde(default)]
    pub guided_json: Option<serde_json::Value>,
    #[serde(default)]
    pub guided_regex: Option<String>,
    #[serde(default)]
    pub guided_choice: Option<Vec<String>>,
    #[serde(default)]
    pub guided_grammar: Option<String>,
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub lora_name: Option<String>,
    #[serde(default = "default_beam_width")]
    pub beam_width: usize,
}

fn default_beam_width() -> usize {
    1
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            max_tokens: 512,
            stop: Vec::new(),
            stop_token_ids: Vec::new(),
            seed: None,
            n: 1,
            logit_bias: HashMap::new(),
            logprobs: false,
            top_logprobs: 0,
            guided_json: None,
            guided_regex: None,
            guided_choice: None,
            guided_grammar: None,
            priority: 0,
            lora_name: None,
            beam_width: 1,
        }
    }
}

impl SamplingParams {
    pub fn is_fast_greedy(&self) -> bool {
        self.temperature <= 0.0
            && (self.repetition_penalty - 1.0).abs() < 1e-6
            && self.frequency_penalty == 0.0
            && self.presence_penalty == 0.0
            && self.logit_bias.is_empty()
            && !self.logprobs
            && self.top_logprobs == 0
            && self.guided_json.is_none()
            && self.guided_regex.is_none()
            && self.guided_choice.is_none()
            && self.guided_grammar.is_none()
            && self.beam_width <= 1
    }

    pub fn is_gpu_sampleable(&self) -> bool {
        self.logit_bias.is_empty()
            && !self.logprobs
            && self.top_logprobs == 0
            && self.beam_width <= 1
    }
}

pub struct SamplerState {
    pub rng: ChaCha8Rng,
    pub token_counts: HashMap<u32, u32>,
}

impl SamplerState {
    pub fn new(seed: Option<u64>, prompt_tokens: &[u32]) -> Self {
        let mut token_counts = HashMap::new();
        for &t in prompt_tokens {
            *token_counts.entry(t).or_insert(0) += 1;
        }
        let rng = match seed {
            Some(s) => ChaCha8Rng::seed_from_u64(s),
            None => ChaCha8Rng::from_rng(&mut rand::rng()),
        };
        Self { rng, token_counts }
    }

    pub fn record_token(&mut self, tok: u32) {
        *self.token_counts.entry(tok).or_insert(0) += 1;
    }
}

/// Samples a single token ID from `logits` (`[vocab_size]`), applying penalties,
/// temperature, Top-K, Top-P (nucleus), and Min-P filtering.
pub fn sample_next_token(
    logits: &[f32],
    params: &SamplingParams,
    state: &mut SamplerState,
) -> u32 {
    sample_next_token_with_logprobs(logits, params, state, None, None, &[]).0
}

/// Computes log-softmax over `logits`, applies logit bias, penalties, optional guided decoding mask,
/// and samples a token ID plus optional `TokenLogprob` metadata.
pub fn sample_next_token_with_logprobs(
    logits: &[f32],
    params: &SamplingParams,
    state: &mut SamplerState,
    guided: Option<&GuidedState>,
    vocab: Option<&VocabTokenTable>,
    eos_ids: &[u32],
) -> (u32, Option<TokenLogprob>) {
    let simple_fast = (params.repetition_penalty - 1.0).abs() < 1e-6
        && params.frequency_penalty == 0.0
        && params.presence_penalty == 0.0
        && params.logit_bias.is_empty()
        && guided.is_none()
        && !params.logprobs
        && params.top_logprobs == 0
        && params.temperature <= 0.0;

    if simple_fast {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i as u32;
            }
        }
        state.record_token(best_id);
        return (best_id, None);
    }

    let mut adj = logits.to_vec();
    for (&tid, &bias) in &params.logit_bias {
        if let Some(slot) = adj.get_mut(tid as usize) {
            *slot += bias;
        }
    }
    if (params.repetition_penalty - 1.0).abs() >= 1e-6
        || params.frequency_penalty != 0.0
        || params.presence_penalty != 0.0
    {
        for (&tok_id, &cnt) in &state.token_counts {
            if let Some(slot) = adj.get_mut(tok_id as usize) {
                if (params.repetition_penalty - 1.0).abs() >= 1e-6 {
                    if *slot > 0.0 {
                        *slot /= params.repetition_penalty;
                    } else {
                        *slot *= params.repetition_penalty;
                    }
                }
                *slot -= params.frequency_penalty * (cnt as f32) + params.presence_penalty;
            }
        }
    }
    if let (Some(g), Some(vt)) = (guided, vocab) {
        g.mask_logits(&mut adj, vt, eos_ids);
    }

    // Compute exact logprobs before temperature truncation if requested
    let logprobs_vec = if params.logprobs || params.top_logprobs > 0 {
        let max_l = adj.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = adj
            .iter()
            .filter(|v| v.is_finite())
            .map(|&v| (v - max_l).exp())
            .sum::<f32>()
            .max(1e-30)
            .ln()
            + max_l;
        Some(adj.iter().map(|&v| v - lse).collect::<Vec<f32>>())
    } else {
        None
    };

    let mut work: Vec<(u32, f32)> = adj
        .into_iter()
        .enumerate()
        .map(|(i, v)| (i as u32, v))
        .collect();

    let chosen = if params.temperature <= 0.0 {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for &(id, v) in &work {
            if v > best_val {
                best_val = v;
                best_id = id;
            }
        }
        best_id
    } else {
        let inv_temp = 1.0f32 / params.temperature.max(1e-5);
        for (_, v) in &mut work {
            *v *= inv_temp;
        }
        if params.top_k > 0 && params.top_k < work.len() {
            work.select_nth_unstable_by(params.top_k, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            work.truncate(params.top_k);
        }
        work.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        let max_logit = work[0].1;
        let mut probs: Vec<(u32, f32)> = work
            .into_iter()
            .map(|(id, l)| (id, (l - max_logit).exp()))
            .collect();
        let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
        if sum <= 0.0 || !sum.is_finite() {
            probs[0].0
        } else {
            for (_, p) in &mut probs {
                *p /= sum;
            }
            if params.min_p > 0.0 {
                let thresh = probs[0].1 * params.min_p;
                let keep = probs.iter().take_while(|(_, p)| *p >= thresh).count().max(1);
                probs.truncate(keep);
            }
            if params.top_p > 0.0 && params.top_p < 1.0 {
                let mut cum = 0.0f32;
                let mut keep = 0usize;
                for (_, p) in &probs {
                    cum += *p;
                    keep += 1;
                    if cum >= params.top_p {
                        break;
                    }
                }
                probs.truncate(keep.max(1));
            }
            let kept_sum: f32 = probs.iter().map(|(_, p)| *p).sum();
            let mut r: f32 = state.rng.random::<f32>() * kept_sum;
            let mut picked = probs[0].0;
            for &(id, p) in &probs {
                if r <= p {
                    picked = id;
                    break;
                }
                r -= p;
            }
            picked
        }
    };

    state.record_token(chosen);
    let lp_meta = logprobs_vec.map(|lps| {
        let tok_str = vocab
            .and_then(|vt| vt.pieces.get(chosen as usize))
            .cloned()
            .unwrap_or_else(|| format!("<{chosen}>"));
        let chosen_lp = *lps.get(chosen as usize).unwrap_or(&-100.0);
        let top_k_lp = if params.top_logprobs > 0 {
            let mut ranked: Vec<(u32, f32)> = lps
                .iter()
                .enumerate()
                .map(|(i, &lp)| (i as u32, lp))
                .collect();
            let k = params.top_logprobs.min(ranked.len());
            if k < ranked.len() {
                ranked.select_nth_unstable_by(k, |a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });
                ranked.truncate(k);
            }
            ranked.sort_unstable_by(|a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            ranked
                .into_iter()
                .map(|(id, lp)| {
                    let s = vocab
                        .and_then(|vt| vt.pieces.get(id as usize))
                        .cloned()
                        .unwrap_or_else(|| format!("<{id}>"));
                    (id, s, lp)
                })
                .collect()
        } else {
            Vec::new()
        };
        TokenLogprob {
            token_id: chosen,
            token: tok_str,
            logprob: chosen_lp,
            top_logprobs: top_k_lp,
        }
    });
    (chosen, lp_meta)
}

/// Buffers streamed text so multi-token stop sequences are detected without leaking partial stop matches.
pub struct StopStringMatcher {
    stops: Vec<String>,
    max_stop_len: usize,
    pending: String,
    pub hit_stop: Option<String>,
}

impl StopStringMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            max_stop_len,
            pending: String::new(),
            hit_stop: None,
        }
    }

    /// Feeds newly decoded text, returning safe-to-emit text prefix.
    pub fn push(&mut self, piece: &str) -> String {
        if self.stops.is_empty() {
            return piece.to_string();
        }
        self.pending.push_str(piece);

        // Check for earliest full stop match
        let mut best_match: Option<(usize, String)> = None;
        for st in &self.stops {
            if st.is_empty() {
                continue;
            }
            if let Some(pos) = self.pending.find(st.as_str()) {
                match &best_match {
                    Some((bp, _)) if pos >= *bp => {}
                    _ => best_match = Some((pos, st.clone())),
                }
            }
        }
        if let Some((pos, st)) = best_match {
            let emit = self.pending[..pos].to_string();
            self.pending.clear();
            self.hit_stop = Some(st);
            return emit;
        }

        // Hold back at most (max_stop_len - 1) suffix bytes along a UTF-8 char boundary
        let hold = self.max_stop_len.saturating_sub(1);
        if self.pending.len() <= hold {
            return String::new();
        }
        let mut split = self.pending.len() - hold;
        while split > 0 && !self.pending.is_char_boundary(split) {
            split -= 1;
        }
        let emit = self.pending[..split].to_string();
        self.pending = self.pending[split..].to_string();
        emit
    }

    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}
