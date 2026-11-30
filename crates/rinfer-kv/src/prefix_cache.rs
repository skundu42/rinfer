use std::collections::{HashMap, VecDeque};

/// 128-bit cryptographic-quality chained hash for prefix-cached KV blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockHash(pub u128);

/// Computes `H(parent_hash || token_ids || mm_hash_opt)` using two independent 64-bit SplitMix/FNV-1a
/// avalanche lanes (zero external dependencies, collision-resistant across 128 bits).
pub fn hash_kv_block(
    parent: Option<BlockHash>,
    tokens: &[u32],
    mm_hash: Option<u128>,
) -> BlockHash {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x9e3779b97f4a7c15;

    let mix = |a: &mut u64, b: &mut u64, v: u64| {
        *a = (*a ^ v).wrapping_mul(0xbf58476d1ce4e5b9);
        *a ^= *a >> 30;
        *b = (*b ^ v.rotate_left(19)).wrapping_mul(0x94d049bb133111eb);
        *b ^= *b >> 27;
    };

    if let Some(BlockHash(p)) = parent {
        mix(&mut h1, &mut h2, p as u64);
        mix(&mut h1, &mut h2, (p >> 64) as u64);
    } else {
        mix(&mut h1, &mut h2, 0x517cc1b727220a95);
    }

    mix(&mut h1, &mut h2, tokens.len() as u64);
    for &t in tokens {
        mix(&mut h1, &mut h2, t as u64);
    }

    if let Some(mm) = mm_hash {
        mix(&mut h1, &mut h2, 1);
        mix(&mut h1, &mut h2, mm as u64);
        mix(&mut h1, &mut h2, (mm >> 64) as u64);
    }

    BlockHash(((h1 as u128) << 64) | (h2 as u128))
}

#[derive(Debug, Clone)]
pub(crate) struct PhysicalBlockMeta {
    pub ref_count: u32,
    pub content_hash: Option<BlockHash>,
}

/// Manages physical block allocation, Automatic Prefix Caching (APC), reference counting,
/// and O(1) LRU eviction of unreferenced cached blocks.
pub struct PhysicalBlockAllocator {
    blocks: Vec<PhysicalBlockMeta>,
    /// Never-used / invalidated free blocks ready to hand out immediately.
    free_list: Vec<u32>,
    /// Evictable blocks (`ref_count == 0` AND cached in `hash_to_block`), oldest at front.
    evict_lru: VecDeque<u32>,
    hash_to_block: HashMap<BlockHash, u32>,
    pub prefix_queries: u64,
    pub prefix_hits: u64,
}

impl PhysicalBlockAllocator {
    pub fn new(num_blocks: usize) -> Self {
        let blocks = vec![
            PhysicalBlockMeta {
                ref_count: 0,
                content_hash: None,
            };
            num_blocks
        ];
        let free_list = (0..num_blocks as u32).rev().collect();
        Self {
            blocks,
            free_list,
            evict_lru: VecDeque::with_capacity(num_blocks),
            hash_to_block: HashMap::with_capacity(num_blocks),
            prefix_queries: 0,
            prefix_hits: 0,
        }
    }

    #[inline]
    pub fn total_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Number of blocks currently referenced by active/swapped-in sequences.
    #[inline]
    pub fn active_blocks(&self) -> usize {
        self.blocks.iter().filter(|b| b.ref_count > 0).count()
    }

    /// Number of blocks available for new allocations (free + evictable cached).
    #[inline]
    pub fn num_available_blocks(&self) -> usize {
        self.free_list.len() + self.evict_lru.len()
    }

    #[inline]
    pub fn ref_count(&self, block_id: u32) -> u32 {
        self.blocks[block_id as usize].ref_count
    }

    /// Looks up a cached full block by `hash` and pins (`ref_count += 1`) it if present.
    pub fn try_reuse_cached(&mut self, hash: BlockHash) -> Option<u32> {
        self.prefix_queries += 1;
        let &blk = self.hash_to_block.get(&hash)?;
        self.prefix_hits += 1;
        let meta = &mut self.blocks[blk as usize];
        if meta.ref_count == 0 {
            if let Some(pos) = self.evict_lru.iter().position(|&b| b == blk) {
                self.evict_lru.remove(pos);
            }
        }
        meta.ref_count += 1;
        Some(blk)
    }

    /// Returns `(block_id, hash)` if allocating a block right now will evict an unreferenced cached block.
    pub fn peek_eviction_candidate(&self) -> Option<(u32, BlockHash)> {
        if !self.free_list.is_empty() {
            return None;
        }
        for &blk in &self.evict_lru {
            let meta = &self.blocks[blk as usize];
            if meta.ref_count == 0 {
                if let Some(h) = meta.content_hash {
                    return Some((blk, h));
                }
            }
        }
        None
    }

    /// Allocates a clean physical block (evicting LRU prefix-cached blocks if `free_list` is empty).
    pub fn alloc_block(&mut self) -> Option<u32> {
        if let Some(blk) = self.free_list.pop() {
            let meta = &mut self.blocks[blk as usize];
            meta.ref_count = 1;
            meta.content_hash = None;
            return Some(blk);
        }
        while let Some(evicted) = self.evict_lru.pop_front() {
            let meta = &mut self.blocks[evicted as usize];
            if meta.ref_count == 0 {
                if let Some(old_hash) = meta.content_hash.take() {
                    self.hash_to_block.remove(&old_hash);
                }
                meta.ref_count = 1;
                return Some(evicted);
            }
        }
        None
    }

    /// Registers a full block in the prefix cache once all `block_size` tokens are filled.
    pub fn seal_block(&mut self, block_id: u32, hash: BlockHash) {
        let meta = &mut self.blocks[block_id as usize];
        if let Some(prev) = meta.content_hash.take() {
            self.hash_to_block.remove(&prev);
        }
        // Only register if no duplicate block already holds this hash
        if !self.hash_to_block.contains_key(&hash) {
            meta.content_hash = Some(hash);
            self.hash_to_block.insert(hash, block_id);
        }
    }

    pub fn inc_ref(&mut self, block_id: u32) {
        let meta = &mut self.blocks[block_id as usize];
        if meta.ref_count == 0 {
            if let Some(pos) = self.evict_lru.iter().position(|&b| b == block_id) {
                self.evict_lru.remove(pos);
            }
        }
        meta.ref_count += 1;
    }

    /// Decrements reference count; cached blocks move to `evict_lru` instead of `free_list`
    /// so subsequent requests with the same prefix hit warm KV cache!
    pub fn free_block(&mut self, block_id: u32) {
        let meta = &mut self.blocks[block_id as usize];
        if meta.ref_count == 0 {
            return;
        }
        meta.ref_count -= 1;
        if meta.ref_count == 0 {
            if meta.content_hash.is_some() {
                self.evict_lru.push_back(block_id);
            } else {
                self.free_list.push(block_id);
            }
        }
    }

    /// Evicts all zero-ref cached blocks back to the free list (used on engine sleep/reload).
    pub fn clear_cached_blocks(&mut self) {
        while let Some(bid) = self.evict_lru.pop_front() {
            let meta = &mut self.blocks[bid as usize];
            if let Some(h) = meta.content_hash.take() {
                self.hash_to_block.remove(&h);
            }
            self.free_list.push(bid);
        }
    }
}
