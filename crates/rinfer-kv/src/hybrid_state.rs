use std::collections::HashMap;

/// Rolling causal depthwise 1D convolution buffer for a single sequence and layer.
/// Stores the last `kernel_size - 1` frames in `[channel * (kernel_size - 1) + tap]`.
#[derive(Debug, Clone)]
pub struct Conv1dState {
    pub buf: Vec<f32>,
    pub channels: usize,
    pub kernel_size: usize,
}

impl Conv1dState {
    pub fn new(channels: usize, kernel_size: usize) -> Self {
        let hist = kernel_size.saturating_sub(1);
        Self {
            buf: vec![0.0f32; channels * hist],
            channels,
            kernel_size: kernel_size.max(1),
        }
    }

    /// Advances causal depthwise Conv1d by 1 time step (`x: [channels]`, `weight: [channels, kernel_size]`).
    pub fn step(&mut self, x: &[f32], weight: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        let k = self.kernel_size;
        let hist = k - 1;
        for c in 0..self.channels {
            let w_row = &weight[c * k..(c + 1) * k];
            let s_row = &mut self.buf[c * hist..(c + 1) * hist];
            let mut acc = bias.map_or(0.0, |b| b[c]);
            for t in 0..hist {
                acc += s_row[t] * w_row[t];
            }
            acc += x[c] * w_row[hist];
            out[c] = acc;

            if hist > 0 {
                s_row.copy_within(1..hist, 0);
                s_row[hist - 1] = x[c];
            }
        }
    }
}

/// Recurrent matrix state `[num_heads, k_dim, v_dim]` (Gated DeltaNet, Lightning Attn, Mamba-2 SSM).
#[derive(Debug, Clone)]
pub struct RecurrentMatrixState {
    pub data: Vec<f32>,
    pub num_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
}

impl RecurrentMatrixState {
    pub fn new(num_heads: usize, k_dim: usize, v_dim: usize) -> Self {
        Self {
            data: vec![0.0f32; num_heads * k_dim * v_dim],
            num_heads,
            k_dim,
            v_dim,
        }
    }

    #[inline]
    pub fn head_slice_mut(&mut self, h: usize) -> &mut [f32] {
        let stride = self.k_dim * self.v_dim;
        &mut self.data[h * stride..(h + 1) * stride]
    }
}

/// Combined per-layer recurrent state for hybrid Attention + Linear/SSM models.
#[derive(Debug, Clone, Default)]
pub struct LayerRecurrentState {
    pub conv: Option<Conv1dState>,
    pub matrix: Option<RecurrentMatrixState>,
}

/// Per-sequence collection of recurrent states indexed by local layer index.
#[derive(Debug, Clone, Default)]
pub struct SeqHybridState {
    pub layers: Vec<LayerRecurrentState>,
}

impl SeqHybridState {
    pub fn with_num_layers(n: usize) -> Self {
        Self {
            layers: (0..n).map(|_| LayerRecurrentState::default()).collect(),
        }
    }

    pub fn ensure_layer(&mut self, layer_idx: usize) -> &mut LayerRecurrentState {
        if layer_idx >= self.layers.len() {
            self.layers.resize_with(layer_idx + 1, LayerRecurrentState::default);
        }
        &mut self.layers[layer_idx]
    }
}

/// Manages recurrent state across active sequences (for Gated DeltaNet, Lightning Attn, Mamba-2 SSM).
#[derive(Debug, Clone, Default)]
pub struct HybridStatePool {
    seqs: HashMap<u64, SeqHybridState>,
}

impl HybridStatePool {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_or_init(&mut self, seq_id: u64, num_layers: usize) -> &mut SeqHybridState {
        self.seqs
            .entry(seq_id)
            .or_insert_with(|| SeqHybridState::with_num_layers(num_layers))
    }

    pub fn get_mut(&mut self, seq_id: u64) -> Option<&mut SeqHybridState> {
        self.seqs.get_mut(&seq_id)
    }

    pub fn remove_seq(&mut self, seq_id: u64) {
        self.seqs.remove(&seq_id);
    }

    pub fn fork_seq(&mut self, src_seq_id: u64, dst_seq_id: u64) {
        if let Some(st) = self.seqs.get(&src_seq_id).cloned() {
            self.seqs.insert(dst_seq_id, st);
        }
    }

    pub fn len(&self) -> usize {
        self.seqs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seqs.is_empty()
    }

    pub fn clear(&mut self) {
        self.seqs.clear();
    }
}
