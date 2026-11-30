use crate::engine::EngineHandle;
use std::sync::atomic::Ordering;

/// Prefix-aware Data Parallel router across multiple independent `EngineHandle` replicas.
/// Uses FNV-1a hashing over the first 256 bytes of prompts/messages for Automatic Prefix Caching (APC)
/// affinity, with load-aware overflow if a hot replica becomes congested.
pub struct DataParallelRouter {
    replicas: Vec<EngineHandle>,
}

impl DataParallelRouter {
    pub fn new(replicas: Vec<EngineHandle>) -> Self {
        assert!(!replicas.is_empty(), "DataParallelRouter requires >= 1 replica");
        Self { replicas }
    }

    #[inline]
    pub fn replicas(&self) -> &[EngineHandle] {
        &self.replicas
    }

    #[inline]
    pub fn num_replicas(&self) -> usize {
        self.replicas.len()
    }

    fn replica_load(h: &EngineHandle) -> u64 {
        h.metrics.requests_active.load(Ordering::Relaxed)
            + h.metrics.requests_waiting.load(Ordering::Relaxed)
    }

    fn fnv1a_prefix(prefix: &str) -> u64 {
        let mut hash: u64 = 0xcbf29ce484222325;
        for &b in prefix.as_bytes().iter().take(256) {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash
    }

    /// Selects the least-loaded replica right now.
    pub fn least_loaded(&self) -> &EngineHandle {
        self.replicas
            .iter()
            .min_by_key(|r| Self::replica_load(r))
            .unwrap()
    }

    /// Routes `prefix` to its sticky hash-affinity replica unless that replica is overloaded
    /// (`load > min_load + 2`), in which case it spills to the least-loaded replica.
    pub fn route_for_prefix(&self, prefix: &str) -> &EngineHandle {
        if self.replicas.len() == 1 || prefix.is_empty() {
            return self.least_loaded();
        }
        let pref_idx = (Self::fnv1a_prefix(prefix) as usize) % self.replicas.len();
        let pref = &self.replicas[pref_idx];
        let min_load = self
            .replicas
            .iter()
            .map(Self::replica_load)
            .min()
            .unwrap_or(0);
        if Self::replica_load(pref) <= min_load + 2 {
            pref
        } else {
            self.least_loaded()
        }
    }
}
