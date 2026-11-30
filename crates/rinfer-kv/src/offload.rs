use crate::prefix_cache::BlockHash;
use rinfer_core::{Result, RinferError};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, Default)]
pub struct DiskOffloadStats {
    pub spills: u64,
    pub hits: u64,
    pub evictions: u64,
    pub bytes_stored: usize,
    pub blocks_stored: usize,
}

/// NVMe / Disk L2 KV block offloader keyed by `BlockHash` with LRU capacity eviction.
pub struct DiskKvOffloader {
    dir: PathBuf,
    max_bytes: usize,
    cur_bytes: usize,
    lru: VecDeque<BlockHash>,
    sizes: HashMap<BlockHash, usize>,
    pub stats: DiskOffloadStats,
}

impl DiskKvOffloader {
    pub fn new(dir: impl AsRef<Path>, max_bytes: usize) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            max_bytes: max_bytes.max(1024),
            cur_bytes: 0,
            lru: VecDeque::new(),
            sizes: HashMap::new(),
            stats: DiskOffloadStats::default(),
        })
    }

    fn path_for(&self, hash: BlockHash) -> PathBuf {
        self.dir.join(format!("{:032x}.kvblk", hash.0))
    }

    pub fn contains(&self, hash: BlockHash) -> bool {
        self.sizes.contains_key(&hash)
    }

    pub fn store(&mut self, hash: BlockHash, layer_bytes: &[(Vec<u8>, Vec<u8>)]) -> Result<()> {
        if self.sizes.contains_key(&hash) {
            return Ok(());
        }
        let mut encoded = Vec::new();
        encoded.extend_from_slice(&(layer_bytes.len() as u32).to_le_bytes());
        for (k, v) in layer_bytes {
            encoded.extend_from_slice(&(k.len() as u32).to_le_bytes());
            encoded.extend_from_slice(&(v.len() as u32).to_le_bytes());
            encoded.extend_from_slice(k);
            encoded.extend_from_slice(v);
        }
        let sz = encoded.len();
        if sz > self.max_bytes {
            return Ok(());
        }
        while self.cur_bytes + sz > self.max_bytes {
            let Some(old) = self.lru.pop_front() else {
                break;
            };
            if let Some(old_sz) = self.sizes.remove(&old) {
                self.cur_bytes = self.cur_bytes.saturating_sub(old_sz);
                let _ = std::fs::remove_file(self.path_for(old));
                self.stats.evictions += 1;
            }
        }

        let target = self.path_for(hash);
        let tmp = self.dir.join(format!("{:032x}.tmp", hash.0));
        std::fs::write(&tmp, &encoded)?;
        std::fs::rename(&tmp, &target)?;

        self.cur_bytes += sz;
        self.sizes.insert(hash, sz);
        self.lru.push_back(hash);
        self.stats.spills += 1;
        self.stats.bytes_stored = self.cur_bytes;
        self.stats.blocks_stored = self.sizes.len();
        Ok(())
    }

    pub fn load(&mut self, hash: BlockHash) -> Result<Option<Vec<(Vec<u8>, Vec<u8>)>>> {
        if !self.sizes.contains_key(&hash) {
            return Ok(None);
        }
        let path = self.path_for(hash);
        let Ok(raw) = std::fs::read(&path) else {
            return Ok(None);
        };
        if raw.len() < 4 {
            return Err(RinferError::FormatError("corrupt kvblk header".into()));
        }
        let num_layers = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        let mut cur = 4usize;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            if cur + 8 > raw.len() {
                return Err(RinferError::FormatError("corrupt kvblk layer hdr".into()));
            }
            let klen = u32::from_le_bytes([raw[cur], raw[cur + 1], raw[cur + 2], raw[cur + 3]]) as usize;
            let vlen = u32::from_le_bytes([raw[cur + 4], raw[cur + 5], raw[cur + 6], raw[cur + 7]]) as usize;
            cur += 8;
            if cur + klen + vlen > raw.len() {
                return Err(RinferError::FormatError("corrupt kvblk payload".into()));
            }
            let k = raw[cur..cur + klen].to_vec();
            let v = raw[cur + klen..cur + klen + vlen].to_vec();
            cur += klen + vlen;
            layers.push((k, v));
        }

        if let Some(pos) = self.lru.iter().position(|&h| h == hash) {
            self.lru.remove(pos);
            self.lru.push_back(hash);
        }
        self.stats.hits += 1;
        Ok(Some(layers))
    }

    pub fn clear(&mut self) {
        let hashes: Vec<BlockHash> = self.lru.drain(..).collect();
        for h in hashes {
            let _ = std::fs::remove_file(self.path_for(h));
        }
        self.sizes.clear();
        self.cur_bytes = 0;
        self.stats.bytes_stored = 0;
        self.stats.blocks_stored = 0;
    }
}
