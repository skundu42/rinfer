#[cfg(feature = "cuda-runtime")]
mod cuda_marlin {
    use crate::context::{CudaBuffer, CudaRawAlloc, CudaRuntime};
    use cudarc::driver::{CudaSlice, DevicePtr, LaunchConfig, PushKernelArg};
    use parking_lot::Mutex;
    use rinfer_core::{BufferPool, DeviceId, Result, RinferError};
    use std::collections::HashMap;
    use std::sync::Arc;

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct MarlinCacheKey {
        pub qweight_ptr: u64,
        pub scales_ptr: u64,
        pub aux_ptr: u64,
        pub qweight_alloc_id: u64,
        pub scales_alloc_id: u64,
        pub aux_alloc_id: u64,
        pub sc_dtype: i32,
        pub aux_dtype: i32,
        pub out_features: usize,
        pub in_features: usize,
        pub group_size: usize,
        pub scheme_tag: u8,
    }

    /// Packed 4-bit weights + FP16 scale/offset tables laid out for SM80+ `m16n8k16` MMA.
    ///
    /// Layout:
    /// - `packed_u32`: `[K / 16, N / 16, 32]` u32 words (one uint32 per lane per 16x16 tile).
    /// - `scales_f16`: `[K / group_size, N]` f16 (stored as u16 bits).
    /// - `offsets_f16`: `[K / group_size, N]` f16 (additive term: `-zero * scale` or `bias`).
    pub struct MarlinPackedWeight {
        pub packed_u32: CudaBuffer,
        pub scales_f16: CudaBuffer,
        pub offsets_f16: CudaBuffer,
        pub out_features: usize,
        pub in_features: usize,
        pub group_size: usize,
    }

    pub struct MarlinWeightCache {
        entries: Mutex<HashMap<MarlinCacheKey, Arc<MarlinPackedWeight>>>,
        workspace: Mutex<Option<CudaSlice<u8>>>,
        workspace_bytes: Mutex<usize>,
    }

    impl Default for MarlinWeightCache {
        fn default() -> Self {
            Self {
                entries: Mutex::new(HashMap::new()),
                workspace: Mutex::new(None),
                workspace_bytes: Mutex::new(0),
            }
        }
    }

    impl MarlinWeightCache {
        pub fn get_or_repack(
            &self,
            rt: &CudaRuntime,
            pool: &Arc<BufferPool<CudaRawAlloc>>,
            device_id: DeviceId,
            key: MarlinCacheKey,
            sc_dtype: i32,
            aux_dtype: i32,
        ) -> Result<Arc<MarlinPackedWeight>> {
            if let Some(hit) = self.entries.lock().get(&key).cloned() {
                return Ok(hit);
            }

            let k = key.in_features;
            let n = key.out_features;
            let gs = key.group_size;
            let ng = k / gs;
            let packed_bytes = (k / 16) * (n / 16) * 32 * 4;
            let meta_bytes = ng * n * 2;

            let packed_u32 = CudaBuffer::alloc(Arc::clone(&rt.stream), device_id, packed_bytes, Arc::clone(pool))?;
            let scales_f16 = CudaBuffer::alloc(Arc::clone(&rt.stream), device_id, meta_bytes, Arc::clone(pool))?;
            let offsets_f16 = CudaBuffer::alloc(Arc::clone(&rt.stream), device_id, meta_bytes, Arc::clone(pool))?;

            let f = rt.func("repack_w4_to_marlin_kernel")?;
            let out_p = packed_u32.device_ptr_u64(0);
            let out_s = scales_f16.device_ptr_u64(0);
            let out_o = offsets_f16.device_ptr_u64(0);
            let nu = n as u32;
            let ku = k as u32;
            let gsu = gs as u32;
            let tag = key.scheme_tag as u32;
            let cfg = LaunchConfig {
                grid_dim: ((n / 16) as u32, (k / 16) as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                rt.stream
                    .launch_builder(&f)
                    .arg(&key.qweight_ptr)
                    .arg(&key.scales_ptr)
                    .arg(&key.aux_ptr)
                    .arg(&out_p)
                    .arg(&out_s)
                    .arg(&out_o)
                    .arg(&nu)
                    .arg(&ku)
                    .arg(&gsu)
                    .arg(&tag)
                    .arg(&sc_dtype)
                    .arg(&aux_dtype)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda repack_w4_to_marlin: {e:?}")))?;

            let entry = Arc::new(MarlinPackedWeight {
                packed_u32,
                scales_f16,
                offsets_f16,
                out_features: n,
                in_features: k,
                group_size: gs,
            });
            let mut guard = self.entries.lock();
            if let Some(existing) = guard.get(&key) {
                return Ok(Arc::clone(existing));
            }
            guard.insert(key, Arc::clone(&entry));
            Ok(entry)
        }

        pub fn splitk_workspace_ptr(&self, rt: &CudaRuntime, required_bytes: usize) -> Result<u64> {
            let mut ws = self.workspace.lock();
            let mut cur_cap = self.workspace_bytes.lock();
            if ws.is_none() || *cur_cap < required_bytes {
                let alloc_bytes = required_bytes.next_power_of_two().max(4096);
                let slice = rt.stream.alloc_zeros::<u8>(alloc_bytes).map_err(|e| {
                    RinferError::OutOfMemory(format!("CUDA marlin workspace({alloc_bytes}): {e:?}"))
                })?;
                *ws = Some(slice);
                *cur_cap = alloc_bytes;
            }
            let (ptr, _sync) = ws.as_ref().unwrap().device_ptr(&rt.stream);
            Ok(ptr)
        }

        pub fn clear(&self) {
            self.entries.lock().clear();
        }
    }
}

#[cfg(feature = "cuda-runtime")]
pub use cuda_marlin::*;
