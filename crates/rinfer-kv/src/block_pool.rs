use rinfer_core::{ComputeBackend, DType, Result, RinferError, Shape, Tensor};

pub const DEFAULT_BLOCK_SIZE: usize = 16;

/// Device-resident physical KV cache pool across all local layers.
/// Layout per layer: `[num_blocks, num_local_kv_heads, block_size, head_dim]`.
pub struct KvBlockPool {
    pub num_layers: usize,
    pub num_blocks: usize,
    pub num_kv_heads: usize,
    pub block_size: usize,
    pub head_dim: usize,
    pub dtype: DType,
    pub k_caches: Vec<Tensor>,
    pub v_caches: Vec<Tensor>,
    pub kv_scale: Option<(f32, f32)>,
}

impl KvBlockPool {
    pub fn allocate(
        backend: &dyn ComputeBackend,
        num_layers: usize,
        num_blocks: usize,
        num_kv_heads: usize,
        block_size: usize,
        head_dim: usize,
        dtype: DType,
    ) -> Result<Self> {
        if num_blocks == 0 {
            return Err(RinferError::OutOfMemory(
                "cannot allocate KV pool with 0 blocks".into(),
            ));
        }
        let shape = Shape::new(&[num_blocks, num_kv_heads, block_size, head_dim])?;
        let mut k_caches = Vec::with_capacity(num_layers);
        let mut v_caches = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k_caches.push(backend.alloc_zeros(shape, dtype)?);
            v_caches.push(backend.alloc_zeros(shape, dtype)?);
        }
        let kv_scale = if dtype == DType::F8E4M3 {
            Some((1.0, 1.0))
        } else {
            None
        };
        Ok(Self {
            num_layers,
            num_blocks,
            num_kv_heads,
            block_size,
            head_dim,
            dtype,
            k_caches,
            v_caches,
            kv_scale,
        })
    }

    /// Computes how many blocks fit within `gpu_memory_utilization` of free backend memory,
    /// capped by `max_blocks_cap`.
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
        let bytes_per_block =
            2 * num_layers * num_kv_heads * block_size * head_dim * dtype.size_bytes();
        let free = backend.free_memory_bytes();
        let budget = ((free as f64) * (gpu_memory_utilization as f64).clamp(0.05, 0.95)) as usize;
        let auto_blocks = (budget / bytes_per_block.max(1)).max(16);
        match max_blocks_cap {
            Some(cap) => auto_blocks.min(cap).max(1),
            None => auto_blocks.min(4096),
        }
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.k_caches.iter().map(|t| t.size_bytes()).sum::<usize>()
            + self.v_caches.iter().map(|t| t.size_bytes()).sum::<usize>()
    }
}
