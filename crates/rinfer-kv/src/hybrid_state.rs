use rinfer_core::{ComputeBackend, DType, Result, Shape, Tensor};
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
    pub conv_dev: Option<Tensor>,
    pub matrix_dev: Option<Tensor>,
    pub host_dirty: bool,
    pub dev_dirty: bool,
    pub conv_channels: usize,
    pub conv_kernel_size: usize,
    pub mat_heads: usize,
    pub mat_k_dim: usize,
    pub mat_v_dim: usize,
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

    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
        for layer in &self.layers {
            match &layer.conv {
                Some(c) => {
                    out.push(1);
                    out.extend_from_slice(&(c.channels as u32).to_le_bytes());
                    out.extend_from_slice(&(c.kernel_size as u32).to_le_bytes());
                    out.extend_from_slice(&(c.buf.len() as u32).to_le_bytes());
                    for &v in &c.buf {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                None => out.push(0),
            }
            match &layer.matrix {
                Some(m) => {
                    out.push(1);
                    out.extend_from_slice(&(m.num_heads as u32).to_le_bytes());
                    out.extend_from_slice(&(m.k_dim as u32).to_le_bytes());
                    out.extend_from_slice(&(m.v_dim as u32).to_le_bytes());
                    out.extend_from_slice(&(m.data.len() as u32).to_le_bytes());
                    for &v in &m.data {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                None => out.push(0),
            }
        }
        out
    }

    pub fn decode_bytes(data: &[u8]) -> rinfer_core::Result<Self> {
        let mut cur = 0usize;
        let read_u32 = |c: &mut usize| -> rinfer_core::Result<usize> {
            if *c + 4 > data.len() {
                return Err(rinfer_core::RinferError::FormatError(
                    "truncated SeqHybridState".into(),
                ));
            }
            let v = u32::from_le_bytes([data[*c], data[*c + 1], data[*c + 2], data[*c + 3]]) as usize;
            *c += 4;
            Ok(v)
        };
        let read_f32_vec = |c: &mut usize, n: usize| -> rinfer_core::Result<Vec<f32>> {
            if *c + n * 4 > data.len() {
                return Err(rinfer_core::RinferError::FormatError(
                    "truncated SeqHybridState f32 buf".into(),
                ));
            }
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(f32::from_le_bytes([
                    data[*c],
                    data[*c + 1],
                    data[*c + 2],
                    data[*c + 3],
                ]));
                *c += 4;
            }
            Ok(v)
        };
        let n_layers = read_u32(&mut cur)?;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            if cur >= data.len() {
                return Err(rinfer_core::RinferError::FormatError("truncated layer flag".into()));
            }
            let has_conv = data[cur] != 0;
            cur += 1;
            let conv = if has_conv {
                let channels = read_u32(&mut cur)?;
                let kernel_size = read_u32(&mut cur)?;
                let len = read_u32(&mut cur)?;
                let buf = read_f32_vec(&mut cur, len)?;
                Some(Conv1dState {
                    buf,
                    channels,
                    kernel_size,
                })
            } else {
                None
            };
            if cur >= data.len() {
                return Err(rinfer_core::RinferError::FormatError("truncated matrix flag".into()));
            }
            let has_mat = data[cur] != 0;
            cur += 1;
            let matrix = if has_mat {
                let num_heads = read_u32(&mut cur)?;
                let k_dim = read_u32(&mut cur)?;
                let v_dim = read_u32(&mut cur)?;
                let len = read_u32(&mut cur)?;
                let vec = read_f32_vec(&mut cur, len)?;
                Some(RecurrentMatrixState {
                    data: vec,
                    num_heads,
                    k_dim,
                    v_dim,
                })
            } else {
                None
            };
            layers.push(LayerRecurrentState {
                conv,
                matrix,
                ..Default::default()
            });
        }
        Ok(Self { layers })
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

    /// Ensures device-resident `conv_dev` (optional) and `matrix_dev` `F32` tensors exist for
    /// `(seq_id, layer_idx)`, uploading any host state if `dev_dirty` is set, and marks `host_dirty = true`.
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_layer_device(
        &mut self,
        seq_id: u64,
        num_layers: usize,
        layer_idx: usize,
        backend: &dyn ComputeBackend,
        conv_dims: Option<(usize, usize)>,
        mat_dims: (usize, usize, usize),
    ) -> Result<(Option<&mut Tensor>, &mut Tensor)> {
        let st = self.get_or_init(seq_id, num_layers).ensure_layer(layer_idx);
        if let Some((channels, kernel_size)) = conv_dims {
            st.conv_channels = channels;
            st.conv_kernel_size = kernel_size.max(1);
            let hist = kernel_size.saturating_sub(1);
            let shape = Shape::new(&[channels.max(1), hist.max(1)])?;
            let need_upload = st.conv_dev.is_none() || st.dev_dirty;
            if st.conv_dev.is_none() {
                st.conv_dev = Some(backend.alloc_zeros(shape, DType::F32)?);
            }
            if need_upload {
                if let Some(ref c) = st.conv {
                    if hist > 0 && c.buf.len() == channels * hist {
                        backend.write_host_bytes(
                            st.conv_dev.as_mut().unwrap(),
                            bytemuck::cast_slice(&c.buf),
                        )?;
                    }
                }
            }
        }
        let (nh, kd, vd) = mat_dims;
        st.mat_heads = nh;
        st.mat_k_dim = kd;
        st.mat_v_dim = vd;
        let mat_shape = Shape::new(&[nh.max(1), kd.max(1), vd.max(1)])?;
        let need_mat_upload = st.matrix_dev.is_none() || st.dev_dirty;
        if st.matrix_dev.is_none() {
            st.matrix_dev = Some(backend.alloc_zeros(mat_shape, DType::F32)?);
        }
        if need_mat_upload {
            if let Some(ref m) = st.matrix {
                if m.data.len() == nh * kd * vd {
                    backend.write_host_bytes(
                        st.matrix_dev.as_mut().unwrap(),
                        bytemuck::cast_slice(&m.data),
                    )?;
                }
            }
        }
        st.dev_dirty = false;
        st.host_dirty = true;
        Ok((st.conv_dev.as_mut(), st.matrix_dev.as_mut().unwrap()))
    }

    /// Synchronizes any dirty device recurrent buffers back to host state before serialization.
    pub fn sync_seq_to_host(&mut self, seq_id: u64, backend: &dyn ComputeBackend) -> Result<()> {
        let Some(seq) = self.seqs.get_mut(&seq_id) else {
            return Ok(());
        };
        let mut did_readback = false;
        for layer in &mut seq.layers {
            if !layer.host_dirty {
                continue;
            }
            if !did_readback {
                backend.end_step_and_sync()?;
                did_readback = true;
            }
            if let Some(ref cd) = layer.conv_dev {
                let raw = backend.copy_to_host(cd)?;
                let vals: &[f32] = bytemuck::cast_slice(&raw);
                let hist = layer.conv_kernel_size.saturating_sub(1);
                let mut cs = Conv1dState::new(layer.conv_channels, layer.conv_kernel_size);
                let cs_len = cs.buf.len();
                if hist > 0 && vals.len() >= cs_len {
                    cs.buf.copy_from_slice(&vals[..cs_len]);
                }
                layer.conv = Some(cs);
            }
            if let Some(ref md) = layer.matrix_dev {
                let raw = backend.copy_to_host(md)?;
                let vals: &[f32] = bytemuck::cast_slice(&raw);
                let mut ms =
                    RecurrentMatrixState::new(layer.mat_heads, layer.mat_k_dim, layer.mat_v_dim);
                let ms_len = ms.data.len();
                if vals.len() >= ms_len {
                    ms.data.copy_from_slice(&vals[..ms_len]);
                }
                layer.matrix = Some(ms);
            }
            layer.host_dirty = false;
        }
        Ok(())
    }

    pub fn fork_seq_with_backend(
        &mut self,
        src_seq_id: u64,
        dst_seq_id: u64,
        backend: &dyn ComputeBackend,
    ) -> Result<()> {
        let Some(src) = self.seqs.get(&src_seq_id).cloned() else {
            return Ok(());
        };
        let mut dst = SeqHybridState::with_num_layers(src.layers.len());
        for (idx, sl) in src.layers.into_iter().enumerate() {
            let mut dl = LayerRecurrentState {
                conv: sl.conv,
                matrix: sl.matrix,
                conv_dev: None,
                matrix_dev: None,
                host_dirty: sl.host_dirty,
                dev_dirty: sl.dev_dirty,
                conv_channels: sl.conv_channels,
                conv_kernel_size: sl.conv_kernel_size,
                mat_heads: sl.mat_heads,
                mat_k_dim: sl.mat_k_dim,
                mat_v_dim: sl.mat_v_dim,
            };
            if let Some(ref cd) = sl.conv_dev {
                let mut copy = backend.alloc(cd.shape, cd.dtype)?;
                backend.copy_tensor(cd, &mut copy)?;
                dl.conv_dev = Some(copy);
            }
            if let Some(ref md) = sl.matrix_dev {
                let mut copy = backend.alloc(md.shape, md.dtype)?;
                backend.copy_tensor(md, &mut copy)?;
                dl.matrix_dev = Some(copy);
            }
            dst.layers[idx] = dl;
        }
        self.seqs.insert(dst_seq_id, dst);
        Ok(())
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

    pub fn snapshot_seq(&self, seq_id: u64) -> Option<SeqHybridState> {
        self.seqs.get(&seq_id).cloned()
    }

    pub fn insert_seq(&mut self, seq_id: u64, mut st: SeqHybridState) {
        for layer in &mut st.layers {
            layer.conv_dev = None;
            layer.matrix_dev = None;
            layer.host_dirty = false;
            layer.dev_dirty = layer.conv.is_some() || layer.matrix.is_some();
        }
        self.seqs.insert(seq_id, st);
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
