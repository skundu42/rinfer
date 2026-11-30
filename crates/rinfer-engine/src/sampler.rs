use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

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
        }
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
    let mut work: Vec<(u32, f32)> = if (params.repetition_penalty - 1.0).abs() < 1e-6
        && params.frequency_penalty == 0.0
        && params.presence_penalty == 0.0
    {
        if params.temperature <= 0.0 {
            // Ultra-fast greedy argmax without allocating
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = i as u32;
                }
            }
            state.record_token(best_id);
            return best_id;
        }
        logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect()
    } else {
        let mut vec: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        for (&tok_id, &cnt) in &state.token_counts {
            if let Some(entry) = vec.get_mut(tok_id as usize) {
                if (params.repetition_penalty - 1.0).abs() >= 1e-6 {
                    if entry.1 > 0.0 {
                        entry.1 /= params.repetition_penalty;
                    } else {
                        entry.1 *= params.repetition_penalty;
                    }
                }
                entry.1 -= params.frequency_penalty * (cnt as f32) + params.presence_penalty;
            }
        }
        vec
    };

    if params.temperature <= 0.0 {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for &(id, v) in &work {
            if v > best_val {
                best_val = v;
                best_id = id;
            }
        }
        state.record_token(best_id);
        return best_id;
    }

    // Temperature scaling
    let inv_temp = 1.0f32 / params.temperature.max(1e-5);
    for (_, v) in &mut work {
        *v *= inv_temp;
    }

    // Top-K partial sort (if active)
    if params.top_k > 0 && params.top_k < work.len() {
        work.select_nth_unstable_by(params.top_k, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        work.truncate(params.top_k);
    }

    // Sort descending for Top-P / Min-P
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
        let id = probs[0].0;
        state.record_token(id);
        return id;
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    // Min-P filter relative to top probability
    if params.min_p > 0.0 {
        let thresh = probs[0].1 * params.min_p;
        let keep = probs.iter().take_while(|(_, p)| *p >= thresh).count().max(1);
        probs.truncate(keep);
    }

    // Top-P (nucleus) filter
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
    let mut chosen = probs[0].0;
    for &(id, p) in &probs {
        if r <= p {
            chosen = id;
            break;
        }
        r -= p;
    }
    state.record_token(chosen);
    chosen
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
