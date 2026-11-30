#[cfg(feature = "cuda")]
mod cuda_ctx {
    use cudarc::cublas::CudaBlas;
    use cudarc::driver::{CudaContext as DriverCtx, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr};
    use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};
    use parking_lot::Mutex;
    use rinfer_core::{BufferPool, DeviceId, RawBuffer, Result, RinferError, Tensor};
    use std::any::Any;
    use std::collections::HashMap;
    use std::sync::Arc;

    const COMMON_CUH: &str = include_str!("../kernels/common.cuh");
    const GEMV_QUANT_CU: &str = include_str!("../kernels/gemv_quant.cu");
    const PAGED_ATTN_CU: &str = include_str!("../kernels/paged_attention.cu");
    const ELEMENTWISE_CU: &str = include_str!("../kernels/elementwise.cu");

    #[derive(Debug)]
    pub struct CudaRawAlloc {
        pub slice: CudaSlice<u8>,
        pub bucket: usize,
    }

    #[derive(Debug)]
    pub struct CudaBuffer {
        alloc: Option<CudaRawAlloc>,
        len_bytes: usize,
        device_id: DeviceId,
        pool: Arc<BufferPool<CudaRawAlloc>>,
        pub stream: Arc<CudaStream>,
    }

    impl CudaBuffer {
        pub fn alloc(
            stream: Arc<CudaStream>,
            device_id: DeviceId,
            len_bytes: usize,
            pool: Arc<BufferPool<CudaRawAlloc>>,
        ) -> Result<Self> {
            let bucket = BufferPool::<CudaRawAlloc>::bucket_size(len_bytes.max(256));
            let alloc = match pool.try_pop(bucket) {
                Some(a) => a,
                None => {
                    let slice = stream.alloc_zeros::<u8>(bucket).map_err(|e| {
                        RinferError::OutOfMemory(format!("CUDA alloc({bucket} bytes): {e:?}"))
                    })?;
                    CudaRawAlloc { slice, bucket }
                }
            };
            Ok(Self {
                alloc: Some(alloc),
                len_bytes,
                device_id,
                pool,
                stream,
            })
        }

        pub fn slice(&self) -> &CudaSlice<u8> {
            &self.alloc.as_ref().unwrap().slice
        }

        pub fn slice_mut(&mut self) -> &mut CudaSlice<u8> {
            &mut self.alloc.as_mut().unwrap().slice
        }

        pub fn device_ptr_u64(&self, byte_offset: usize) -> u64 {
            let (ptr, _sync) = self.slice().device_ptr(&self.stream);
            ptr + byte_offset as u64
        }
    }

    impl Drop for CudaBuffer {
        fn drop(&mut self) {
            if let Some(a) = self.alloc.take() {
                self.pool.defer_release(a.bucket, a);
            }
        }
    }

    impl RawBuffer for CudaBuffer {
        fn device(&self) -> DeviceId {
            self.device_id
        }
        fn len_bytes(&self) -> usize {
            self.len_bytes
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    /// Cache key for CUDA Graph capture/replay during fixed-shape decode steps.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct DecodeGraphKey {
        pub num_seqs: usize,
        pub max_blocks: usize,
        pub kv_dtype: u8,
    }

    #[derive(Default)]
    pub struct DecodeGraphCache {
        pub captured_keys: Mutex<Vec<DecodeGraphKey>>,
    }

    impl DecodeGraphCache {
        pub fn has_key(&self, key: &DecodeGraphKey) -> bool {
            self.captured_keys.lock().contains(key)
        }

        pub fn register(&self, key: DecodeGraphKey) {
            let mut g = self.captured_keys.lock();
            if !g.contains(&key) {
                g.push(key);
            }
        }
    }

    pub struct CudaRuntime {
        pub device_id: DeviceId,
        pub ctx: Arc<DriverCtx>,
        pub stream: Arc<CudaStream>,
        pub blas: CudaBlas,
        pub pool: Arc<BufferPool<CudaRawAlloc>>,
        pub decode_graphs: DecodeGraphCache,
        modules: Vec<Arc<CudaModule>>,
        funcs: Mutex<HashMap<&'static str, CudaFunction>>,
        step_depth: Mutex<usize>,
    }

    unsafe impl Send for CudaRuntime {}
    unsafe impl Sync for CudaRuntime {}

    fn compile_or_load_ptx(ctx: &Arc<DriverCtx>, cu_src: &str) -> Result<Arc<CudaModule>> {
        // Inline common.cuh so NVRTC needs zero external include paths
        let combined = cu_src.replace("#include \"common.cuh\"", COMMON_CUH);
        let opts = CompileOptions {
            use_fast_math: Some(true),
            ..Default::default()
        };
        let ptx: Ptx = compile_ptx_with_opts(combined, opts)
            .map_err(|e| RinferError::BackendError(format!("NVRTC compile error: {e:?}")))?;
        ctx.load_module(ptx)
            .map_err(|e| RinferError::BackendError(format!("CUDA load_module error: {e:?}")))
    }

    impl CudaRuntime {
        pub fn new(ordinal: usize) -> Result<Self> {
            let ctx = DriverCtx::new(ordinal)
                .map_err(|e| RinferError::BackendError(format!("CudaContext::new({ordinal}): {e:?}")))?;
            let stream = ctx.default_stream();
            let blas = CudaBlas::new(Arc::clone(&stream))
                .map_err(|e| RinferError::BackendError(format!("CudaBlas::new: {e:?}")))?;

            let modules = vec![
                compile_or_load_ptx(&ctx, GEMV_QUANT_CU)?,
                compile_or_load_ptx(&ctx, PAGED_ATTN_CU)?,
                compile_or_load_ptx(&ctx, ELEMENTWISE_CU)?,
            ];

            let total = ctx.total_mem().unwrap_or(8 * 1024 * 1024 * 1024);
            let pool_budget = (total / 8).clamp(256 * 1024 * 1024, 2 * 1024 * 1024 * 1024);

            Ok(Self {
                device_id: DeviceId::Cuda(ordinal),
                ctx,
                stream,
                blas,
                pool: Arc::new(BufferPool::new(pool_budget)),
                decode_graphs: DecodeGraphCache::default(),
                modules,
                funcs: Mutex::new(HashMap::new()),
                step_depth: Mutex::new(0),
            })
        }

        pub fn func(&self, name: &'static str) -> Result<CudaFunction> {
            if let Some(f) = self.funcs.lock().get(name) {
                return Ok(f.clone());
            }
            for m in &self.modules {
                if let Ok(f) = m.load_function(name) {
                    self.funcs.lock().insert(name, f.clone());
                    return Ok(f);
                }
            }
            Err(RinferError::BackendError(format!(
                "CUDA kernel function '{name}' not found"
            )))
        }

        pub fn begin_step(&self) -> Result<()> {
            *self.step_depth.lock() += 1;
            Ok(())
        }

        pub fn end_step_and_sync(&self) -> Result<()> {
            let mut d = self.step_depth.lock();
            if *d > 0 {
                *d -= 1;
            }
            if *d == 0 {
                self.stream
                    .synchronize()
                    .map_err(|e| RinferError::BackendError(format!("CUDA sync: {e:?}")))?;
                self.pool.flush_pending();
            }
            Ok(())
        }
    }

    pub fn cuda_ptr(t: &Tensor) -> Result<u64> {
        let cb = t
            .buffer
            .downcast_ref::<CudaBuffer>()
            .ok_or_else(|| RinferError::DeviceMismatch {
                expected: "cuda".into(),
                got: t.device().to_string(),
            })?;
        Ok(cb.device_ptr_u64(t.byte_offset))
    }

    pub fn cuda_buf(t: &Tensor) -> Result<&CudaBuffer> {
        t.buffer
            .downcast_ref::<CudaBuffer>()
            .ok_or_else(|| RinferError::DeviceMismatch {
                expected: "cuda".into(),
                got: t.device().to_string(),
            })
    }
}

#[cfg(feature = "cuda")]
pub use cuda_ctx::*;
