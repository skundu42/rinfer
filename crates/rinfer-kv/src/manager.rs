use crate::block_pool::KvBlockPool;
use crate::offload::{DiskKvOffloader, DiskOffloadStats};
use crate::prefix_cache::{hash_kv_block, BlockHash, PhysicalBlockAllocator};
use rinfer_core::{ComputeBackend, Result, RinferError};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct SequenceKvState {
    /// Physical block IDs ordered by logical block index (or `u32::MAX` if evicted by sliding window).
    pub block_table: Vec<u32>,
    /// Total tokens currently accounted for in `block_table` (cached + computed).
    pub context_len: usize,
    /// Number of prefix tokens whose KV cache was already materialized via APC hit.
    pub cached_prefix_len: usize,
    pub last_full_hash: Option<BlockHash>,
}

/// Host-pinned swapped KV state for a preempted sequence.
pub struct SwappedSequence {
    pub num_blocks: usize,
    pub context_len: usize,
    pub last_full_hash: Option<BlockHash>,
    /// `[layer][k_bytes, v_bytes]`
    pub layer_blocks: Vec<(Vec<u8>, Vec<u8>)>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct KvStats {
    pub total_blocks: usize,
    pub active_blocks: usize,
    pub available_blocks: usize,
    pub prefix_queries: u64,
    pub prefix_hits: u64,
}

impl KvStats {
    pub fn prefix_hit_rate(&self) -> f64 {
        if self.prefix_queries == 0 {
            0.0
        } else {
            self.prefix_hits as f64 / self.prefix_queries as f64
        }
    }
}

/// High-level PagedAttention KV Cache Manager supporting:
/// - Automatic Prefix Caching (APC) with optional multimodal hashes
/// - Copy-on-Write (CoW) forking for parallel sampling (`n > 1`)
/// - Sliding window block eviction
/// - Preemption swap-out / swap-in to host memory
pub struct KvCacheManager {
    pub block_size: usize,
    pub enable_prefix_cache: bool,
    allocator: PhysicalBlockAllocator,
    sequences: HashMap<u64, SequenceKvState>,
    swapped: HashMap<u64, SwappedSequence>,
    disk_offloader: Option<DiskKvOffloader>,
}

impl KvCacheManager {
    pub fn new(num_blocks: usize, block_size: usize, enable_prefix_cache: bool) -> Self {
        Self {
            block_size,
            enable_prefix_cache,
            allocator: PhysicalBlockAllocator::new(num_blocks),
            sequences: HashMap::new(),
            swapped: HashMap::new(),
            disk_offloader: None,
        }
    }

    pub fn set_disk_offloader(&mut self, offloader: DiskKvOffloader) {
        self.disk_offloader = Some(offloader);
    }

    pub fn disk_stats(&self) -> DiskOffloadStats {
        self.disk_offloader
            .as_ref()
            .map_or_else(DiskOffloadStats::default, |d| d.stats)
    }

    pub fn seq_state(&self, seq_id: u64) -> Option<&SequenceKvState> {
        self.sequences.get(&seq_id)
    }

    fn alloc_block_with_spill(
        &mut self,
        pool: &mut KvBlockPool,
        backend: &dyn ComputeBackend,
    ) -> Option<u32> {
        if let Some((evict_blk, hash)) = self.allocator.peek_eviction_candidate() {
            if let Some(ref mut disk) = self.disk_offloader {
                if !disk.contains(hash) {
                    if let Ok(bytes) = pool.extract_blocks(backend, &[evict_blk]) {
                        let _ = disk.store(hash, &bytes);
                    }
                }
            }
        }
        self.allocator.alloc_block()
    }

    pub fn stats(&self) -> KvStats {
        KvStats {
            total_blocks: self.allocator.total_blocks(),
            active_blocks: self.allocator.active_blocks(),
            available_blocks: self.allocator.num_available_blocks(),
            prefix_queries: self.allocator.prefix_queries,
            prefix_hits: self.allocator.prefix_hits,
        }
    }

    pub fn can_allocate(&self, num_tokens: usize) -> bool {
        let needed = num_tokens.div_ceil(self.block_size);
        self.allocator.num_available_blocks() >= needed
    }

    pub fn can_append_slot(&self, seq_id: u64) -> bool {
        let Some(st) = self.sequences.get(&seq_id) else {
            return false;
        };
        let needs_new_block = st.context_len % self.block_size == 0;
        let cow_copy = if let Some(&last_blk) = st.block_table.last() {
            !needs_new_block && self.allocator.ref_count(last_blk) > 1
        } else {
            false
        };
        let extra = (needs_new_block as usize) + (cow_copy as usize);
        self.allocator.num_available_blocks() >= extra
    }

    /// Admits a sequence for `tokens`, matching full `block_size` chunks against APC
    /// and allocating fresh blocks for remaining tokens.
    pub fn allocate_sequence(
        &mut self,
        seq_id: u64,
        tokens: &[u32],
        mm_hashes: Option<&[Option<u128>]>,
    ) -> Result<usize> {
        self.allocate_sequence_inner(seq_id, tokens, mm_hashes, None)
    }

    /// Admits a sequence with L2 NVMe/disk KV spill & reload integrated into eviction/APC reuse.
    pub fn allocate_sequence_with_disk_offload(
        &mut self,
        seq_id: u64,
        tokens: &[u32],
        mm_hashes: Option<&[Option<u128>]>,
        kv_pool: &mut KvBlockPool,
        backend: &dyn ComputeBackend,
    ) -> Result<usize> {
        self.allocate_sequence_inner(seq_id, tokens, mm_hashes, Some((kv_pool, backend)))
    }

    fn allocate_sequence_inner(
        &mut self,
        seq_id: u64,
        tokens: &[u32],
        mm_hashes: Option<&[Option<u128>]>,
        mut offload: Option<(&mut KvBlockPool, &dyn ComputeBackend)>,
    ) -> Result<usize> {
        if self.sequences.contains_key(&seq_id) {
            return Err(RinferError::InvalidArgument(format!(
                "seq_id {seq_id} already exists"
            )));
        }
        let num_full_blocks = tokens.len() / self.block_size;
        let total_blocks_needed = tokens.len().div_ceil(self.block_size);

        let mut block_table = Vec::with_capacity(total_blocks_needed);
        let mut parent_hash: Option<BlockHash> = None;
        let mut prefix_matched = true;
        let mut cached_prefix_blocks = 0usize;

        for b in 0..num_full_blocks {
            let start = b * self.block_size;
            let end = start + self.block_size;
            let mm = mm_hashes.and_then(|arr| arr.get(b).copied().flatten());
            let h = hash_kv_block(parent_hash, &tokens[start..end], mm);

            if self.enable_prefix_cache && prefix_matched {
                if let Some(reused) = self.allocator.try_reuse_cached(h) {
                    block_table.push(reused);
                    cached_prefix_blocks += 1;
                    parent_hash = Some(h);
                    continue;
                }
                if let (Some((ref mut pool, backend)), Some(ref mut disk)) =
                    (&mut offload, self.disk_offloader.as_mut())
                {
                    if let Ok(Some(layer_bytes)) = disk.load(h) {
                        if let Some(ev_cand) = self.allocator.peek_eviction_candidate() {
                            if ev_cand.1 != h && !disk.contains(ev_cand.1) {
                                if let Ok(ev_bytes) = pool.extract_blocks(*backend, &[ev_cand.0]) {
                                    let _ = disk.store(ev_cand.1, &ev_bytes);
                                }
                            }
                        }
                        if let Some(reloaded_blk) = self.allocator.alloc_block() {
                            if pool.restore_blocks(*backend, &[reloaded_blk], &layer_bytes).is_ok() {
                                self.allocator.seal_block(reloaded_blk, h);
                                block_table.push(reloaded_blk);
                                cached_prefix_blocks += 1;
                                parent_hash = Some(h);
                                continue;
                            }
                            self.allocator.free_block(reloaded_blk);
                        }
                    }
                }
            }
            prefix_matched = false;
            let new_blk = match &mut offload {
                Some((ref mut pool, backend)) => self.alloc_block_with_spill(pool, *backend),
                None => self.allocator.alloc_block(),
            };
            let Some(new_blk) = new_blk else {
                for blk in block_table {
                    self.allocator.free_block(blk);
                }
                return Err(RinferError::OutOfMemory(
                    "out of KV blocks during prompt allocation".into(),
                ));
            };
            if self.enable_prefix_cache {
                self.allocator.seal_block(new_blk, h);
            }
            block_table.push(new_blk);
            parent_hash = Some(h);
        }

        // Handle trailing partial block (if any)
        if tokens.len() % self.block_size != 0 {
            let new_blk = match &mut offload {
                Some((ref mut pool, backend)) => self.alloc_block_with_spill(pool, *backend),
                None => self.allocator.alloc_block(),
            };
            let Some(new_blk) = new_blk else {
                for blk in block_table {
                    self.allocator.free_block(blk);
                }
                return Err(RinferError::OutOfMemory(
                    "out of KV blocks for partial tail block".into(),
                ));
            };
            block_table.push(new_blk);
        }

        // Leave at least 1 token uncached if entire prompt hit prefix cache so we still have a logit!
        let mut cached_prefix_len = cached_prefix_blocks * self.block_size;
        if cached_prefix_len == tokens.len() && cached_prefix_len > 0 {
            cached_prefix_len -= 1;
        }

        self.sequences.insert(
            seq_id,
            SequenceKvState {
                block_table,
                context_len: tokens.len(),
                cached_prefix_len,
                last_full_hash: parent_hash,
            },
        );
        Ok(cached_prefix_len)
    }

    /// Reserves blocks for a sequence whose KV state is imported externally (e.g. Disaggregated Decode).
    pub fn allocate_precomputed_sequence(
        &mut self,
        seq_id: u64,
        num_tokens: usize,
    ) -> Result<Vec<u32>> {
        if self.sequences.contains_key(&seq_id) {
            return Err(RinferError::InvalidArgument(format!(
                "seq_id {seq_id} already exists"
            )));
        }
        let needed = num_tokens.div_ceil(self.block_size).max(1);
        let mut block_table = Vec::with_capacity(needed);
        for _ in 0..needed {
            let Some(blk) = self.allocator.alloc_block() else {
                for b in block_table {
                    self.allocator.free_block(b);
                }
                return Err(RinferError::OutOfMemory(
                    "out of KV blocks importing precomputed sequence".into(),
                ));
            };
            block_table.push(blk);
        }
        self.sequences.insert(
            seq_id,
            SequenceKvState {
                block_table: block_table.clone(),
                context_len: num_tokens,
                cached_prefix_len: num_tokens,
                last_full_hash: None,
            },
        );
        Ok(block_table)
    }

    /// Returns the physical KV slot (`block_id * block_size + offset`) for logical `token_pos`.
    #[inline]
    pub fn physical_slot(&self, seq_id: u64, token_pos: usize) -> Result<i32> {
        let st = self
            .sequences
            .get(&seq_id)
            .ok_or_else(|| RinferError::InvalidArgument(format!("unknown seq_id {seq_id}")))?;
        let blk = st.block_table[token_pos / self.block_size];
        if blk == u32::MAX {
            return Err(RinferError::InvalidArgument("accessing evicted SWA block".into()));
        }
        Ok((blk as usize * self.block_size + (token_pos % self.block_size)) as i32)
    }

    /// Appends one new decode token slot for `seq_id`, allocating a new block on boundary or
    /// triggering Copy-on-Write if the tail block is shared (`ref_count > 1`).
    /// Returns `(new_slot, optional_cow_copy_pair (src_blk, dst_blk))`.
    pub fn append_slot(
        &mut self,
        seq_id: u64,
        all_tokens_for_seal: Option<&[u32]>,
    ) -> Result<(i32, Option<(u32, u32)>)> {
        let st = self
            .sequences
            .get_mut(&seq_id)
            .ok_or_else(|| RinferError::InvalidArgument(format!("unknown seq_id {seq_id}")))?;

        let pos = st.context_len;
        let mut cow_pair = None;

        if pos % self.block_size == 0 {
            // If previous block just finished and wasn't sealed yet, seal it in APC!
            if self.enable_prefix_cache && pos >= self.block_size {
                if let Some(toks) = all_tokens_for_seal {
                    if toks.len() >= pos {
                        let start = pos - self.block_size;
                        let prev_blk = st.block_table[start / self.block_size];
                        let h = hash_kv_block(st.last_full_hash, &toks[start..pos], None);
                        self.allocator.seal_block(prev_blk, h);
                        st.last_full_hash = Some(h);
                    }
                }
            }
            let new_blk = self.allocator.alloc_block().ok_or_else(|| {
                RinferError::OutOfMemory("out of KV blocks during decode append".into())
            })?;
            st.block_table.push(new_blk);
        } else if let Some(&tail_blk) = st.block_table.last() {
            if self.allocator.ref_count(tail_blk) > 1 {
                // Copy-on-Write: fork tail block before mutating
                let new_blk = self.allocator.alloc_block().ok_or_else(|| {
                    RinferError::OutOfMemory("out of KV blocks during CoW fork".into())
                })?;
                self.allocator.free_block(tail_blk);
                *st.block_table.last_mut().unwrap() = new_blk;
                cow_pair = Some((tail_blk, new_blk));
            }
        }

        let blk = *st.block_table.last().unwrap();
        let slot = (blk as usize * self.block_size + (pos % self.block_size)) as i32;
        st.context_len += 1;
        Ok((slot, cow_pair))
    }

    /// Zero-copy Copy-on-Write fork of `src_seq_id` into `dst_seq_id` (for `n > 1` completions).
    pub fn fork_sequence(&mut self, src_seq_id: u64, dst_seq_id: u64) -> Result<()> {
        let src = self
            .sequences
            .get(&src_seq_id)
            .ok_or_else(|| RinferError::InvalidArgument(format!("unknown seq_id {src_seq_id}")))?
            .clone();
        for &blk in &src.block_table {
            if blk != u32::MAX {
                self.allocator.inc_ref(blk);
            }
        }
        self.sequences.insert(dst_seq_id, src);
        Ok(())
    }

    /// Frees blocks strictly older than `context_len - sliding_window`.
    pub fn evict_sliding_window(&mut self, seq_id: u64, sliding_window: usize) {
        let Some(st) = self.sequences.get_mut(&seq_id) else {
            return;
        };
        if st.context_len <= sliding_window {
            return;
        }
        let keep_from_tok = st.context_len - sliding_window;
        let evict_before_blk = keep_from_tok / self.block_size;
        for b in 0..evict_before_blk.min(st.block_table.len()) {
            let blk = st.block_table[b];
            if blk != u32::MAX {
                self.allocator.free_block(blk);
                st.block_table[b] = u32::MAX;
            }
        }
    }

    pub fn free_sequence(&mut self, seq_id: u64) {
        if let Some(st) = self.sequences.remove(&seq_id) {
            for blk in st.block_table {
                if blk != u32::MAX {
                    self.allocator.free_block(blk);
                }
            }
        }
        self.swapped.remove(&seq_id);
    }

    /// Rolls back trailing uncommitted/rejected tokens (for speculative decoding) so
    /// `seq_id` retains `new_context_len` tokens and frees any now-unused trailing blocks.
    pub fn truncate_sequence(&mut self, seq_id: u64, new_context_len: usize) {
        let Some(st) = self.sequences.get_mut(&seq_id) else {
            return;
        };
        if new_context_len >= st.context_len {
            return;
        }
        st.context_len = new_context_len;
        let keep_blocks = new_context_len.div_ceil(self.block_size);
        if keep_blocks < st.block_table.len() {
            for blk in st.block_table.drain(keep_blocks..) {
                if blk != u32::MAX {
                    self.allocator.free_block(blk);
                }
            }
        }
    }

    pub fn clear_prefix_cache(&mut self) {
        self.allocator.clear_cached_blocks();
    }

    pub fn get_sequence(&self, seq_id: u64) -> Option<&SequenceKvState> {
        self.sequences.get(&seq_id)
    }

    /// Frees blocks and returns the physical block IDs for host swap-out across workers.
    pub fn begin_swap_out_meta(&mut self, seq_id: u64) -> Result<Vec<u32>> {
        let st = self
            .sequences
            .remove(&seq_id)
            .ok_or_else(|| RinferError::InvalidArgument(format!("unknown seq_id {seq_id}")))?;
        let active_blks: Vec<u32> = st
            .block_table
            .iter()
            .copied()
            .filter(|&b| b != u32::MAX)
            .collect();
        for &blk in &active_blks {
            self.allocator.free_block(blk);
        }
        self.swapped.insert(
            seq_id,
            SwappedSequence {
                num_blocks: active_blks.len(),
                context_len: st.context_len,
                last_full_hash: st.last_full_hash,
                layer_blocks: Vec::new(),
            },
        );
        Ok(active_blks)
    }

    /// Checks capacity for a swapped sequence, allocates new physical blocks, and returns them.
    pub fn begin_swap_in_meta(&mut self, seq_id: u64) -> Result<Option<Vec<u32>>> {
        let Some(sw) = self.swapped.get(&seq_id) else {
            return Err(RinferError::InvalidArgument(format!(
                "seq_id {seq_id} not swapped"
            )));
        };
        if self.allocator.num_available_blocks() < sw.num_blocks {
            return Ok(None);
        }
        let sw = self.swapped.remove(&seq_id).unwrap();
        let mut new_table = Vec::with_capacity(sw.num_blocks);
        for _ in 0..sw.num_blocks {
            let blk = self.allocator.alloc_block().ok_or_else(|| {
                RinferError::OutOfMemory("swap_in failed despite availability check".into())
            })?;
            new_table.push(blk);
        }
        self.sequences.insert(
            seq_id,
            SequenceKvState {
                block_table: new_table.clone(),
                context_len: sw.context_len,
                cached_prefix_len: sw.context_len,
                last_full_hash: sw.last_full_hash,
            },
        );
        Ok(Some(new_table))
    }

    /// Preempts `seq_id` by copying its active KV blocks to host CPU buffers and releasing GPU blocks.
    pub fn swap_out_sequence(
        &mut self,
        seq_id: u64,
        backend: &dyn ComputeBackend,
        pool: &KvBlockPool,
    ) -> Result<()> {
        let st = self
            .sequences
            .remove(&seq_id)
            .ok_or_else(|| RinferError::InvalidArgument(format!("unknown seq_id {seq_id}")))?;
        let active_blks: Vec<u32> = st
            .block_table
            .iter()
            .copied()
            .filter(|&b| b != u32::MAX)
            .collect();
        let layer_blocks = pool.extract_blocks(backend, &active_blks)?;
        for &blk in &active_blks {
            self.allocator.free_block(blk);
        }
        self.swapped.insert(
            seq_id,
            SwappedSequence {
                num_blocks: active_blks.len(),
                context_len: st.context_len,
                last_full_hash: st.last_full_hash,
                layer_blocks,
            },
        );
        Ok(())
    }

    /// Restores a preempted sequence from host CPU swap back onto GPU KV blocks.
    pub fn swap_in_sequence(
        &mut self,
        seq_id: u64,
        backend: &dyn ComputeBackend,
        pool: &mut KvBlockPool,
    ) -> Result<bool> {
        let Some(sw) = self.swapped.get(&seq_id) else {
            return Err(RinferError::InvalidArgument(format!(
                "seq_id {seq_id} not swapped"
            )));
        };
        if self.allocator.num_available_blocks() < sw.num_blocks {
            return Ok(false);
        }
        let sw = self.swapped.remove(&seq_id).unwrap();
        let mut new_table = Vec::with_capacity(sw.num_blocks);
        for _ in 0..sw.num_blocks {
            let blk = self.allocator.alloc_block().ok_or_else(|| {
                RinferError::OutOfMemory("swap_in failed despite availability check".into())
            })?;
            new_table.push(blk);
        }
        pool.restore_blocks(backend, &new_table, &sw.layer_blocks)?;
        self.sequences.insert(
            seq_id,
            SequenceKvState {
                block_table: new_table,
                context_len: sw.context_len,
                cached_prefix_len: sw.context_len,
                last_full_hash: sw.last_full_hash,
            },
        );
        Ok(true)
    }
}
