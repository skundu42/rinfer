use crate::hybrid_state::HybridStatePool;
use rinfer_core::{
    tq3_k_row_bytes, tq3_v_row_bytes, ComputeBackend, DType, Result, RinferError, Shape, Tensor,
};

pub const DEFAULT_BLOCK_SIZE: usize = 16;

/// Describes how a local layer uses paged KV cache blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvLayerSpec {
    /// Dedicated K/V cache buffers of `[num_blocks, num_kv_heads, block_size, head_dim]`.
    Standard { num_kv_heads: usize, head_dim: usize },
    /// TurboQuant3 ~3-bit K/V cache (`[num_blocks, num_kv_heads, block_size, tq3_{k,v}_row_bytes]` U8).
    TurboQuant3 { num_kv_heads: usize, head_dim: usize },
    /// Absorbed MLA latent cache of `[num_blocks, 1, block_size, kv_lora_rank + qk_rope_head_dim]`.
    MlaLatent {
        kv_lora_rank: usize,
        qk_rope_head_dim: usize,
    },
    /// Gemma 4 KV-shared layer: reuses the K/V tensors of local layer index `src_local_layer`.
    SharedFrom(usize),
    /// Linear attention / Mamba-2 SSM layer: uses `HybridStatePool` rather than paged KV blocks.
    None,
}

/// Device-resident physical KV cache pool across all local layers (plus hybrid recurrent state).
/// Standard layer layout: `[num_blocks, num_local_kv_heads, block_size, head_dim]`.
pub struct KvBlockPool {
    pub num_layers: usize,
    pub num_blocks: usize,
    pub num_kv_heads: usize,
    pub block_size: usize,
    pub head_dim: usize,
    pub dtype: DType,
    pub layer_specs: Vec<KvLayerSpec>,
    pub k_caches: Vec<Tensor>,
    pub v_caches: Vec<Tensor>,
    pub kv_scale: Option<(f32, f32)>,
    pub hybrid_states: HybridStatePool,
}

impl KvBlockPool {
    /// Creates an empty KV pool (for encoder-only models that hold no autoregressive KV state).
    pub fn empty(block_size: usize, dtype: DType) -> Self {
        Self {
            num_layers: 0,
            num_blocks: 0,
            num_kv_heads: 0,
            block_size: block_size.max(1),
            head_dim: 0,
            dtype,
            layer_specs: Vec::new(),
            k_caches: Vec::new(),
            v_caches: Vec::new(),
            kv_scale: None,
            hybrid_states: HybridStatePool::default(),
        }
    }

    pub fn allocate(
        backend: &dyn ComputeBackend,
        num_layers: usize,
        num_blocks: usize,
        num_kv_heads: usize,
        block_size: usize,
        head_dim: usize,
        dtype: DType,
    ) -> Result<Self> {
        let specs = vec![
            KvLayerSpec::Standard {
                num_kv_heads,
                head_dim,
            };
            num_layers
        ];
        Self::allocate_per_layer(backend, &specs, num_blocks, block_size, dtype)
    }

    pub fn allocate_per_layer(
        backend: &dyn ComputeBackend,
        layer_specs: &[KvLayerSpec],
        num_blocks: usize,
        block_size: usize,
        dtype: DType,
    ) -> Result<Self> {
        if num_blocks == 0 {
            return Err(RinferError::OutOfMemory(
                "cannot allocate KV pool with 0 blocks".into(),
            ));
        }
        let num_layers = layer_specs.len();
        let mut k_caches: Vec<Tensor> = Vec::with_capacity(num_layers);
        let mut v_caches: Vec<Tensor> = Vec::with_capacity(num_layers);
        let mut primary_heads = 1usize;
        let mut primary_hd = 1usize;

        for (l, spec) in layer_specs.iter().enumerate() {
            match *spec {
                KvLayerSpec::Standard {
                    num_kv_heads,
                    head_dim,
                } => {
                    if primary_heads == 1 && primary_hd == 1 {
                        primary_heads = num_kv_heads;
                        primary_hd = head_dim;
                    }
                    let shape = Shape::new(&[num_blocks, num_kv_heads, block_size, head_dim])?;
                    k_caches.push(backend.alloc_zeros(shape, dtype)?);
                    v_caches.push(backend.alloc_zeros(shape, dtype)?);
                }
                KvLayerSpec::TurboQuant3 {
                    num_kv_heads,
                    head_dim,
                } => {
                    if primary_heads == 1 && primary_hd == 1 {
                        primary_heads = num_kv_heads;
                        primary_hd = head_dim;
                    }
                    let k_shape = Shape::new(&[
                        num_blocks,
                        num_kv_heads,
                        block_size,
                        tq3_k_row_bytes(head_dim),
                    ])?;
                    let v_shape = Shape::new(&[
                        num_blocks,
                        num_kv_heads,
                        block_size,
                        tq3_v_row_bytes(head_dim),
                    ])?;
                    k_caches.push(backend.alloc_zeros(k_shape, DType::U8)?);
                    v_caches.push(backend.alloc_zeros(v_shape, DType::U8)?);
                }
                KvLayerSpec::MlaLatent {
                    kv_lora_rank,
                    qk_rope_head_dim,
                } => {
                    let lat_dim = kv_lora_rank + qk_rope_head_dim;
                    if primary_heads == 1 && primary_hd == 1 {
                        primary_hd = lat_dim;
                    }
                    let k_shape = Shape::new(&[num_blocks, 1, block_size, lat_dim])?;
                    let tiny = Shape::new(&[1, 1, 1, 1])?;
                    k_caches.push(backend.alloc_zeros(k_shape, dtype)?);
                    v_caches.push(backend.alloc_zeros(tiny, dtype)?);
                }
                KvLayerSpec::SharedFrom(src) => {
                    if src >= l {
                        return Err(RinferError::ConfigError(format!(
                            "KvLayerSpec::SharedFrom({src}) must reference an earlier local layer < {l}"
                        )));
                    }
                    k_caches.push(k_caches[src].clone());
                    v_caches.push(v_caches[src].clone());
                }
                KvLayerSpec::None => {
                    let tiny = Shape::new(&[1, 1, 1, 1])?;
                    k_caches.push(backend.alloc_zeros(tiny, dtype)?);
                    v_caches.push(backend.alloc_zeros(tiny, dtype)?);
                }
            }
        }

        let kv_scale = if dtype == DType::F8E4M3 {
            Some((1.0, 1.0))
        } else {
            None
        };
        Ok(Self {
            num_layers,
            num_blocks,
            num_kv_heads: primary_heads,
            block_size,
            head_dim: primary_hd,
            dtype,
            layer_specs: layer_specs.to_vec(),
            k_caches,
            v_caches,
            kv_scale,
            hybrid_states: HybridStatePool::new(),
        })
    }

    pub fn estimate_num_blocks(
        backend: &dyn ComputeBackend,
        num_layers: usize,
        num_kv_heads: usize,
        block_size: usize,
        head_dim: usize,
        dtype: DType,
        gpu_memory_utilization: f32,
        max_blocks_cap: Option<usize>,
    ) -> usize {
        let specs = vec![
            KvLayerSpec::Standard {
                num_kv_heads,
                head_dim,
            };
            num_layers
        ];
        Self::estimate_num_blocks_per_layer(
            backend,
            &specs,
            block_size,
            dtype,
            gpu_memory_utilization,
            max_blocks_cap,
        )
    }

    pub fn estimate_num_blocks_per_layer(
        backend: &dyn ComputeBackend,
        layer_specs: &[KvLayerSpec],
        block_size: usize,
        dtype: DType,
        gpu_memory_utilization: f32,
        max_blocks_cap: Option<usize>,
    ) -> usize {
        let bytes_per_block: usize = layer_specs
            .iter()
            .map(|s| match *s {
                KvLayerSpec::Standard {
                    num_kv_heads,
                    head_dim,
                } => 2 * num_kv_heads * block_size * head_dim * dtype.size_bytes(),
                KvLayerSpec::TurboQuant3 {
                    num_kv_heads,
                    head_dim,
                } => {
                    num_kv_heads
                        * block_size
                        * (tq3_k_row_bytes(head_dim) + tq3_v_row_bytes(head_dim))
                }
                KvLayerSpec::MlaLatent {
                    kv_lora_rank,
                    qk_rope_head_dim,
                } => block_size * (kv_lora_rank + qk_rope_head_dim) * dtype.size_bytes(),
                KvLayerSpec::SharedFrom(_) | KvLayerSpec::None => 0,
            })
            .sum();
        if bytes_per_block == 0 {
            return max_blocks_cap.unwrap_or(256).max(16);
        }
        let total = backend.total_memory_bytes();
        let free = backend.free_memory_bytes();
        let util = (gpu_memory_utilization as f64).clamp(0.05, 0.95);
        let budget = if total > 0 && free <= total {
            let used = total - free;
            let target_total = (total as f64 * util) as usize;
            let headroom = (total / 12).clamp(512 * 1024 * 1024, 2 * 1024 * 1024 * 1024);
            target_total
                .saturating_sub(used)
                .saturating_sub(headroom)
                .min(free.saturating_sub(headroom))
        } else {
            ((free as f64) * util) as usize
        };
        let auto_blocks = (budget / bytes_per_block).max(16);
        match max_blocks_cap {
            Some(cap) => auto_blocks.min(cap).max(1),
            None => auto_blocks.min(4096),
        }
    }

    #[inline]
    pub fn is_turboquant3(&self, layer: usize) -> bool {
        match self.layer_specs.get(layer) {
            Some(KvLayerSpec::TurboQuant3 { .. }) => true,
            Some(KvLayerSpec::SharedFrom(src)) => matches!(
                self.layer_specs.get(*src),
                Some(KvLayerSpec::TurboQuant3 { .. })
            ),
            _ => false,
        }
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.layer_specs
            .iter()
            .enumerate()
            .filter_map(|(i, spec)| match spec {
                KvLayerSpec::Standard { .. } | KvLayerSpec::TurboQuant3 { .. } => {
                    Some(self.k_caches[i].size_bytes() + self.v_caches[i].size_bytes())
                }
                KvLayerSpec::MlaLatent { .. } => Some(self.k_caches[i].size_bytes()),
                _ => None,
            })
            .sum()
    }

    /// Extracts physical KV blocks `(k_host_bytes, v_host_bytes)` per `Standard` / `MlaLatent` layer.
    pub fn extract_blocks(
        &self,
        backend: &dyn ComputeBackend,
        blocks: &[u32],
    ) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        backend.end_step_and_sync()?;
        let mut out = Vec::with_capacity(self.num_layers);
        for (l, spec) in self.layer_specs.iter().enumerate() {
            match *spec {
                KvLayerSpec::Standard {
                    num_kv_heads,
                    head_dim,
                } => {
                    let bytes_per_block =
                        num_kv_heads * self.block_size * head_dim * self.dtype.size_bytes();
                    let mut k_host = Vec::with_capacity(blocks.len() * bytes_per_block);
                    let mut v_host = Vec::with_capacity(blocks.len() * bytes_per_block);
                    for &blk in blocks {
                        let k_slice = self.k_caches[l].slice_outer(blk as usize, blk as usize + 1)?;
                        let v_slice = self.v_caches[l].slice_outer(blk as usize, blk as usize + 1)?;
                        k_host.extend_from_slice(&backend.copy_to_host(&k_slice)?);
                        v_host.extend_from_slice(&backend.copy_to_host(&v_slice)?);
                    }
                    out.push((k_host, v_host));
                }
                KvLayerSpec::TurboQuant3 {
                    num_kv_heads,
                    head_dim,
                } => {
                    let k_bpb = num_kv_heads * self.block_size * tq3_k_row_bytes(head_dim);
                    let v_bpb = num_kv_heads * self.block_size * tq3_v_row_bytes(head_dim);
                    let mut k_host = Vec::with_capacity(blocks.len() * k_bpb);
                    let mut v_host = Vec::with_capacity(blocks.len() * v_bpb);
                    for &blk in blocks {
                        let k_slice = self.k_caches[l].slice_outer(blk as usize, blk as usize + 1)?;
                        let v_slice = self.v_caches[l].slice_outer(blk as usize, blk as usize + 1)?;
                        k_host.extend_from_slice(&backend.copy_to_host(&k_slice)?);
                        v_host.extend_from_slice(&backend.copy_to_host(&v_slice)?);
                    }
                    out.push((k_host, v_host));
                }
                KvLayerSpec::MlaLatent {
                    kv_lora_rank,
                    qk_rope_head_dim,
                } => {
                    let bytes_per_block =
                        self.block_size * (kv_lora_rank + qk_rope_head_dim) * self.dtype.size_bytes();
                    let mut k_host = Vec::with_capacity(blocks.len() * bytes_per_block);
                    for &blk in blocks {
                        let k_slice = self.k_caches[l].slice_outer(blk as usize, blk as usize + 1)?;
                        k_host.extend_from_slice(&backend.copy_to_host(&k_slice)?);
                    }
                    out.push((k_host, Vec::new()));
                }
                KvLayerSpec::SharedFrom(_) | KvLayerSpec::None => {
                    out.push((Vec::new(), Vec::new()));
                }
            }
        }
        Ok(out)
    }

    /// Restores host KV block bytes back onto physical blocks per `Standard` / `MlaLatent` layer.
    pub fn restore_blocks(
        &mut self,
        backend: &dyn ComputeBackend,
        blocks: &[u32],
        layer_bytes: &[(Vec<u8>, Vec<u8>)],
    ) -> Result<()> {
        for (l, (k_host, v_host)) in layer_bytes.iter().enumerate() {
            match self.layer_specs[l] {
                KvLayerSpec::Standard {
                    num_kv_heads,
                    head_dim,
                } => {
                    let bytes_per_block =
                        num_kv_heads * self.block_size * head_dim * self.dtype.size_bytes();
                    let blk_shape = Shape::new(&[1, num_kv_heads, self.block_size, head_dim])?;
                    for (idx, &blk) in blocks.iter().enumerate() {
                        let off = idx * bytes_per_block;
                        let k_t = backend.from_host_bytes(
                            &k_host[off..off + bytes_per_block],
                            blk_shape,
                            self.dtype,
                        )?;
                        let v_t = backend.from_host_bytes(
                            &v_host[off..off + bytes_per_block],
                            blk_shape,
                            self.dtype,
                        )?;
                        let mut k_dst = self.k_caches[l].slice_outer(blk as usize, blk as usize + 1)?;
                        let mut v_dst = self.v_caches[l].slice_outer(blk as usize, blk as usize + 1)?;
                        backend.copy_tensor(&k_t, &mut k_dst)?;
                        backend.copy_tensor(&v_t, &mut v_dst)?;
                    }
                }
                KvLayerSpec::TurboQuant3 {
                    num_kv_heads,
                    head_dim,
                } => {
                    let kr = tq3_k_row_bytes(head_dim);
                    let vr = tq3_v_row_bytes(head_dim);
                    let k_bpb = num_kv_heads * self.block_size * kr;
                    let v_bpb = num_kv_heads * self.block_size * vr;
                    let k_shape = Shape::new(&[1, num_kv_heads, self.block_size, kr])?;
                    let v_shape = Shape::new(&[1, num_kv_heads, self.block_size, vr])?;
                    for (idx, &blk) in blocks.iter().enumerate() {
                        let ko = idx * k_bpb;
                        let vo = idx * v_bpb;
                        let k_t = backend.from_host_bytes(
                            &k_host[ko..ko + k_bpb],
                            k_shape,
                            DType::U8,
                        )?;
                        let v_t = backend.from_host_bytes(
                            &v_host[vo..vo + v_bpb],
                            v_shape,
                            DType::U8,
                        )?;
                        let mut k_dst = self.k_caches[l].slice_outer(blk as usize, blk as usize + 1)?;
                        let mut v_dst = self.v_caches[l].slice_outer(blk as usize, blk as usize + 1)?;
                        backend.copy_tensor(&k_t, &mut k_dst)?;
                        backend.copy_tensor(&v_t, &mut v_dst)?;
                    }
                }
                KvLayerSpec::MlaLatent {
                    kv_lora_rank,
                    qk_rope_head_dim,
                } => {
                    let lat_dim = kv_lora_rank + qk_rope_head_dim;
                    let bytes_per_block = self.block_size * lat_dim * self.dtype.size_bytes();
                    let blk_shape = Shape::new(&[1, 1, self.block_size, lat_dim])?;
                    for (idx, &blk) in blocks.iter().enumerate() {
                        let off = idx * bytes_per_block;
                        let k_t = backend.from_host_bytes(
                            &k_host[off..off + bytes_per_block],
                            blk_shape,
                            self.dtype,
                        )?;
                        let mut k_dst = self.k_caches[l].slice_outer(blk as usize, blk as usize + 1)?;
                        backend.copy_tensor(&k_t, &mut k_dst)?;
                    }
                }
                KvLayerSpec::SharedFrom(_) | KvLayerSpec::None => {}
            }
        }
        Ok(())
    }
}
