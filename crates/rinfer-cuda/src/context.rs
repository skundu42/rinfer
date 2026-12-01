#[cfg(feature = "cuda-runtime")]
mod cuda_ctx {
    use cudarc::cublas::CudaBlas;
    use cudarc::cublaslt;
    use cudarc::driver::{
        sys, CudaContext as DriverCtx, CudaEvent, CudaFunction, CudaGraph, CudaModule, CudaSlice,
        CudaStream, DevicePtr,
    };
    use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};
    use parking_lot::Mutex;
    use rinfer_core::{
        BufferPool, DeviceId, RawBuffer, Result, RinferError, StepAttentionHints, Tensor,
    };
    use std::any::Any;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    const COMMON_CUH: &str = include_str!("../kernels/common.cuh");
    const GEMV_QUANT_CU: &str = include_str!("../kernels/gemv_quant.cu");
    const PAGED_ATTN_CU: &str = include_str!("../kernels/paged_attention.cu");
    const ELEMENTWISE_CU: &str = include_str!("../kernels/elementwise.cu");
    const INKLING2_CU: &str = include_str!("../kernels/inkling2.cu");

    #[derive(Debug)]
    pub struct CudaRawAlloc {
        pub slice: CudaSlice<u8>,
        pub bucket: usize,
    }

    static NEXT_ALLOC_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

    #[derive(Debug)]
    pub struct CudaBuffer {
        alloc: Option<CudaRawAlloc>,
        alloc_id: u64,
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
                None => match stream.alloc_zeros::<u8>(bucket) {
                    Ok(slice) => CudaRawAlloc { slice, bucket },
                    Err(_) => {
                        let _ = stream.synchronize();
                        pool.clear();
                        let slice = stream.alloc_zeros::<u8>(bucket).map_err(|e| {
                            RinferError::OutOfMemory(format!("CUDA alloc({bucket} bytes): {e:?}"))
                        })?;
                        CudaRawAlloc { slice, bucket }
                    }
                },
            };
            let alloc_id = NEXT_ALLOC_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(Self {
                alloc: Some(alloc),
                alloc_id,
                len_bytes,
                device_id,
                pool,
                stream,
            })
        }

        pub fn alloc_id(&self) -> u64 {
            self.alloc_id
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

    pub struct SendCudaGraph(pub CudaGraph);
    unsafe impl Send for SendCudaGraph {}
    unsafe impl Sync for SendCudaGraph {}

    #[derive(Default)]
    pub struct DecodeGraphCache {
        pub captured: Mutex<HashMap<u64, SendCudaGraph>>,
        pub capturing: AtomicBool,
    }

    impl DecodeGraphCache {
        pub fn has_key(&self, key: u64) -> bool {
            self.captured.lock().contains_key(&key)
        }

        pub fn clear(&self) {
            self.captured.lock().clear();
        }
    }

    pub struct CachedLtGemmPlan {
        pub desc: cublaslt::sys::cublasLtMatmulDesc_t,
        pub layout_a: cublaslt::sys::cublasLtMatrixLayout_t,
        pub layout_b: cublaslt::sys::cublasLtMatrixLayout_t,
        pub layout_c: cublaslt::sys::cublasLtMatrixLayout_t,
        pub algo: cublaslt::sys::cublasLtMatmulAlgo_t,
    }

    unsafe impl Send for CachedLtGemmPlan {}
    unsafe impl Sync for CachedLtGemmPlan {}

    impl Drop for CachedLtGemmPlan {
        fn drop(&mut self) {
            unsafe {
                if !self.layout_c.is_null() {
                    let _ = cublaslt::result::destroy_matrix_layout(self.layout_c);
                }
                if !self.layout_b.is_null() {
                    let _ = cublaslt::result::destroy_matrix_layout(self.layout_b);
                }
                if !self.layout_a.is_null() {
                    let _ = cublaslt::result::destroy_matrix_layout(self.layout_a);
                }
                if !self.desc.is_null() {
                    let _ = cublaslt::result::destroy_matmul_desc(self.desc);
                }
            }
        }
    }

    pub struct Inkling2MoeWorkspace {
        pub tile_expert: CudaSlice<u8>,
        pub tile_m_start: CudaSlice<u8>,
        pub tile_m_count: CudaSlice<u8>,
        pub total_tiles: CudaSlice<u8>,
        pub sorted_slots: CudaSlice<u8>,
        pub out_f32: CudaSlice<u8>,
        pub x_f16: CudaSlice<u8>,
        pub slots_cap: usize,
        pub out_f32_cap: usize,
        pub x_f16_cap: usize,
    }

    pub struct Fp8AWorkspace {
        pub a_q: CudaSlice<u8>,
        pub a_scales: CudaSlice<u8>,
        pub a_scales_t: CudaSlice<u8>,
        pub q_cap: usize,
        pub sc_cap: usize,
    }

    pub struct CudaRuntime {
        pub device_id: DeviceId,
        pub sm_version: i32,
        pub num_sms: u32,
        pub has_sm90a: bool,
        pub ctx: Arc<DriverCtx>,
        pub stream: Arc<CudaStream>,
        pub d2h_stream: Arc<CudaStream>,
        pub blas: CudaBlas,
        pub lt_gemm_cache: Mutex<HashMap<(i32, usize, usize, usize), CachedLtGemmPlan>>,
        pub lt_fp8_b128_cache: Mutex<HashMap<(i32, usize, usize, usize), CachedLtGemmPlan>>,
        pub lt_fp8_b128_supported: AtomicBool,
        pub cublaslt_handle: cublaslt::sys::cublasLtHandle_t,
        pub cublaslt_workspace: Mutex<CudaSlice<u8>>,
        pub attn_split_out: Mutex<CudaSlice<u8>>,
        pub attn_split_max: Mutex<CudaSlice<u8>>,
        pub attn_split_sum: Mutex<CudaSlice<u8>>,
        pub attn_split_out_cap: usize,
        pub attn_split_meta_cap: usize,
        pub ink2_moe_ws: Mutex<Option<Inkling2MoeWorkspace>>,
        pub ink2_prefill_meta: Mutex<Option<(CudaSlice<u8>, usize)>>,
        pub router_logits_ws: Mutex<(CudaSlice<u8>, usize)>,
        pub gdn_o_f32: Mutex<Option<(CudaSlice<u8>, usize)>>,
        pub fp8_splitk_f32: Mutex<(CudaSlice<u8>, usize)>,
        pub fp8_a_ws: Mutex<Fp8AWorkspace>,
        pub pool: Arc<BufferPool<CudaRawAlloc>>,
        pub decode_graphs: DecodeGraphCache,
        pub marlin_cache: crate::marlin::MarlinWeightCache,
        pub step_attn_hints: Mutex<StepAttentionHints>,
        modules: Vec<Arc<CudaModule>>,
        funcs: Mutex<HashMap<&'static str, CudaFunction>>,
        step_depth: Mutex<usize>,
    }

    unsafe impl Send for CudaRuntime {}
    unsafe impl Sync for CudaRuntime {}

    impl Drop for CudaRuntime {
        fn drop(&mut self) {
            self.lt_gemm_cache.lock().clear();
            self.lt_fp8_b128_cache.lock().clear();
            if !self.cublaslt_handle.is_null() {
                let h = std::mem::replace(&mut self.cublaslt_handle, std::ptr::null_mut());
                unsafe {
                    let _ = cublaslt::result::destroy_handle(h);
                }
            }
        }
    }

    fn nvrtc_arch_for_sm(sm: i32) -> Option<&'static str> {
        #[cfg(feature = "cuda13")]
        {
            if sm >= 120 {
                return Some("sm_120");
            } else if sm >= 100 {
                return Some("sm_100");
            }
        }
        if sm >= 90 {
            Some("sm_90")
        } else if sm >= 89 {
            Some("sm_89")
        } else if sm >= 86 {
            Some("sm_86")
        } else if sm >= 80 {
            Some("sm_80")
        } else if sm >= 75 {
            Some("sm_75")
        } else {
            None
        }
    }

    fn compile_or_load_ptx(
        ctx: &Arc<DriverCtx>,
        cu_src: &str,
        sm_version: i32,
        arch_override: Option<&'static str>,
    ) -> Result<Arc<CudaModule>> {
        // Inline common.cuh so NVRTC needs zero external include paths
        let combined = cu_src.replace("#include \"common.cuh\"", COMMON_CUH);
        let opts = CompileOptions {
            use_fast_math: Some(true),
            arch: arch_override.or_else(|| nvrtc_arch_for_sm(sm_version)),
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
            // All compute ops run strictly in-order on `stream` (and `d2h_stream` syncs via explicit events);
            // disabling cudarc's implicit per-slice event tracking avoids CUDA_ERROR_STREAM_CAPTURE_ISOLATION
            // during CUDA Graph capture and eliminates per-launch event overhead.
            unsafe {
                ctx.disable_event_tracking();
            }
            let major = ctx
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                .unwrap_or(8);
            let minor = ctx
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
                .unwrap_or(0);
            let sm_version = major * 10 + minor;
            let num_sms = ctx
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
                .unwrap_or(if sm_version >= 90 { 132 } else { 68 })
                .max(1) as u32;

            let stream = ctx
                .new_stream()
                .map_err(|e| RinferError::BackendError(format!("CudaContext::new_stream: {e:?}")))?;
            let d2h_stream = ctx
                .new_stream()
                .map_err(|e| RinferError::BackendError(format!("CudaContext::new_stream: {e:?}")))?;
            let blas = CudaBlas::new(Arc::clone(&stream))
                .map_err(|e| RinferError::BackendError(format!("CudaBlas::new: {e:?}")))?;
            let cublaslt_handle = cublaslt::result::create_handle()
                .map_err(|e| RinferError::BackendError(format!("cublasLtCreate: {e:?}")))?;
            let ws_bytes = if major >= 8 { 33_554_432 } else { 4_194_304 };
            let cublaslt_workspace = stream
                .alloc_zeros::<u8>(ws_bytes)
                .map_err(|e| RinferError::OutOfMemory(format!("CUDA lt workspace: {e:?}")))?;

            let attn_split_out_cap: usize = 4 * 1024 * 1024;
            let attn_split_meta_cap: usize = 65_536;
            let attn_split_out = stream
                .alloc_zeros::<u8>(attn_split_out_cap * std::mem::size_of::<f32>())
                .map_err(|e| RinferError::OutOfMemory(format!("CUDA attn_split_out: {e:?}")))?;
            let attn_split_max = stream
                .alloc_zeros::<u8>(attn_split_meta_cap * std::mem::size_of::<f32>())
                .map_err(|e| RinferError::OutOfMemory(format!("CUDA attn_split_max: {e:?}")))?;
            let attn_split_sum = stream
                .alloc_zeros::<u8>(attn_split_meta_cap * std::mem::size_of::<f32>())
                .map_err(|e| RinferError::OutOfMemory(format!("CUDA attn_split_sum: {e:?}")))?;
            let fp8_splitk_cap: usize = 2048 * 1024;
            let fp8_splitk_f32 = stream
                .alloc_zeros::<u8>(fp8_splitk_cap * std::mem::size_of::<f32>())
                .map_err(|e| RinferError::OutOfMemory(format!("CUDA fp8_splitk_f32: {e:?}")))?;
            let fp8_a_q_cap: usize = 2048 * 17_408;
            let fp8_a_sc_cap: usize = 2048 * 136;
            let fp8_a_q = stream
                .alloc_zeros::<u8>(fp8_a_q_cap)
                .map_err(|e| RinferError::OutOfMemory(format!("CUDA fp8_a_q: {e:?}")))?;
            let fp8_a_scales = stream
                .alloc_zeros::<u8>(fp8_a_sc_cap * std::mem::size_of::<f32>())
                .map_err(|e| RinferError::OutOfMemory(format!("CUDA fp8_a_scales: {e:?}")))?;
            let fp8_a_scales_t = stream
                .alloc_zeros::<u8>(fp8_a_sc_cap * std::mem::size_of::<f32>())
                .map_err(|e| RinferError::OutOfMemory(format!("CUDA fp8_a_scales_t: {e:?}")))?;

            let (has_sm90a, modules) = if sm_version == 90 {
                match compile_or_load_ptx(&ctx, GEMV_QUANT_CU, sm_version, Some("sm_90a")) {
                    Ok(gemv_mod) => (
                        true,
                        vec![
                            gemv_mod,
                            compile_or_load_ptx(&ctx, PAGED_ATTN_CU, sm_version, Some("sm_90a"))?,
                            compile_or_load_ptx(&ctx, ELEMENTWISE_CU, sm_version, Some("sm_90a"))?,
                            compile_or_load_ptx(&ctx, INKLING2_CU, sm_version, Some("sm_90a"))?,
                        ],
                    ),
                    Err(_) => (
                        false,
                        vec![
                            compile_or_load_ptx(&ctx, GEMV_QUANT_CU, sm_version, None)?,
                            compile_or_load_ptx(&ctx, PAGED_ATTN_CU, sm_version, None)?,
                            compile_or_load_ptx(&ctx, ELEMENTWISE_CU, sm_version, None)?,
                            compile_or_load_ptx(&ctx, INKLING2_CU, sm_version, None)?,
                        ],
                    ),
                }
            } else {
                (
                    false,
                    vec![
                        compile_or_load_ptx(&ctx, GEMV_QUANT_CU, sm_version, None)?,
                        compile_or_load_ptx(&ctx, PAGED_ATTN_CU, sm_version, None)?,
                        compile_or_load_ptx(&ctx, ELEMENTWISE_CU, sm_version, None)?,
                        compile_or_load_ptx(&ctx, INKLING2_CU, sm_version, None)?,
                    ],
                )
            };

            let total = ctx.total_mem().unwrap_or(8 * 1024 * 1024 * 1024);
            let pool_budget = (total / 8).clamp(256 * 1024 * 1024, 2 * 1024 * 1024 * 1024);

            let gdn_init_cap: usize = 128 * 64 * 128;
            let gdn_init_buf = stream
                .alloc_zeros::<u8>(gdn_init_cap * std::mem::size_of::<f32>())
                .map_err(|e| RinferError::OutOfMemory(format!("CUDA gdn_o_f32: {e:?}")))?;
            let router_logits_cap: usize = 64 * 256;
            let router_logits_buf = stream
                .alloc_zeros::<u8>(router_logits_cap * std::mem::size_of::<f32>())
                .map_err(|e| RinferError::OutOfMemory(format!("CUDA router_logits_ws: {e:?}")))?;

            Ok(Self {
                device_id: DeviceId::Cuda(ordinal),
                sm_version,
                num_sms,
                has_sm90a,
                ctx,
                stream,
                d2h_stream,
                blas,
                lt_gemm_cache: Mutex::new(HashMap::new()),
                lt_fp8_b128_cache: Mutex::new(HashMap::new()),
                lt_fp8_b128_supported: AtomicBool::new(true),
                cublaslt_handle,
                cublaslt_workspace: Mutex::new(cublaslt_workspace),
                attn_split_out: Mutex::new(attn_split_out),
                attn_split_max: Mutex::new(attn_split_max),
                attn_split_sum: Mutex::new(attn_split_sum),
                attn_split_out_cap,
                attn_split_meta_cap,
                ink2_moe_ws: Mutex::new(None),
                ink2_prefill_meta: Mutex::new(None),
                router_logits_ws: Mutex::new((router_logits_buf, router_logits_cap)),
                gdn_o_f32: Mutex::new(Some((gdn_init_buf, gdn_init_cap))),
                fp8_splitk_f32: Mutex::new((fp8_splitk_f32, fp8_splitk_cap)),
                fp8_a_ws: Mutex::new(Fp8AWorkspace {
                    a_q: fp8_a_q,
                    a_scales: fp8_a_scales,
                    a_scales_t: fp8_a_scales_t,
                    q_cap: fp8_a_q_cap,
                    sc_cap: fp8_a_sc_cap,
                }),
                pool: Arc::new(BufferPool::new(pool_budget)),
                decode_graphs: DecodeGraphCache::default(),
                marlin_cache: crate::marlin::MarlinWeightCache::default(),
                step_attn_hints: Mutex::new(StepAttentionHints::default()),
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
            if self.decode_graphs.capturing.swap(false, Ordering::AcqRel) {
                let _ = self.stream.end_capture(sys::CUgraphInstantiate_flags(0));
            }
            let mut d = self.step_depth.lock();
            if *d > 0 {
                *d -= 1;
            }
            if *d == 0 {
                *self.step_attn_hints.lock() = StepAttentionHints::default();
                self.stream
                    .synchronize()
                    .map_err(|e| RinferError::BackendError(format!("CUDA sync: {e:?}")))?;
                self.pool.flush_pending();
            }
            Ok(())
        }

        pub fn commit_step_async(&self) -> Result<Option<(CudaEvent, u64)>> {
            if self.decode_graphs.capturing.swap(false, Ordering::AcqRel) {
                let _ = self.stream.end_capture(sys::CUgraphInstantiate_flags(0));
            }
            let mut d = self.step_depth.lock();
            if *d > 0 {
                *d -= 1;
            }
            if *d == 0 {
                *self.step_attn_hints.lock() = StepAttentionHints::default();
                let ev = self
                    .stream
                    .record_event(None)
                    .map_err(|e| RinferError::BackendError(format!("CUDA record_event: {e:?}")))?;
                let gen = self.pool.advance_generation();
                return Ok(Some((ev, gen)));
            }
            Ok(None)
        }

        #[inline]
        pub fn is_capturing(&self) -> bool {
            self.decode_graphs.capturing.load(Ordering::Relaxed)
        }

        pub fn begin_graph_capture(&self) -> Result<()> {
            if self.decode_graphs.capturing.swap(false, Ordering::AcqRel) {
                let _ = self.stream.end_capture(sys::CUgraphInstantiate_flags(0));
            }
            self.stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .map_err(|e| RinferError::BackendError(format!("cuda begin_capture: {e:?}")))?;
            self.decode_graphs.capturing.store(true, Ordering::Release);
            Ok(())
        }

        pub fn end_graph_capture(&self, key: u64) -> Result<bool> {
            self.decode_graphs.capturing.store(false, Ordering::Release);
            let graph_opt = self
                .stream
                .end_capture(sys::CUgraphInstantiate_flags(0))
                .map_err(|e| RinferError::BackendError(format!("cuda end_capture: {e:?}")))?;
            if let Some(g) = graph_opt {
                let _ = g.upload();
                self.decode_graphs.captured.lock().insert(key, SendCudaGraph(g));
                Ok(true)
            } else {
                Ok(false)
            }
        }

        pub fn replay_graph(&self, key: u64) -> Result<bool> {
            let guard = self.decode_graphs.captured.lock();
            if let Some(sg) = guard.get(&key) {
                sg.0.launch()
                    .map_err(|e| RinferError::BackendError(format!("cuda graph launch: {e:?}")))?;
                Ok(true)
            } else {
                Ok(false)
            }
        }

        pub fn ensure_ink2_moe_ws(
            &self,
            need_slots: usize,
            need_out: usize,
        ) -> Result<parking_lot::MutexGuard<'_, Option<Inkling2MoeWorkspace>>> {
            let mut ws_guard = self.ink2_moe_ws.lock();
            let ok_existing = ws_guard
                .as_ref()
                .map(|ws| {
                    ws.slots_cap >= need_slots
                        && ws.out_f32_cap >= need_out
                        && ws.x_f16_cap >= need_out
                })
                .unwrap_or(false);
            if !ok_existing && !self.is_capturing() {
                let s_cap = need_slots.max(16_384);
                let o_cap = need_out.max(2048 * 2560);
                let alloc = |bytes: usize| -> Result<CudaSlice<u8>> {
                    self.stream
                        .alloc_zeros::<u8>(bytes)
                        .map_err(|e| RinferError::OutOfMemory(format!("ink2 moe ws: {e:?}")))
                };
                *ws_guard = Some(Inkling2MoeWorkspace {
                    tile_expert: alloc(s_cap * 4)?,
                    tile_m_start: alloc(s_cap * 4)?,
                    tile_m_count: alloc(s_cap * 4)?,
                    total_tiles: alloc(4)?,
                    sorted_slots: alloc(s_cap * 4)?,
                    out_f32: alloc(o_cap * 4)?,
                    x_f16: alloc(o_cap * 2)?,
                    slots_cap: s_cap,
                    out_f32_cap: o_cap,
                    x_f16_cap: o_cap,
                });
            }
            Ok(ws_guard)
        }

        pub fn ensure_router_logits_ws(
            &self,
            need_elems: usize,
        ) -> Result<Option<parking_lot::MutexGuard<'_, (CudaSlice<u8>, usize)>>> {
            let mut guard = self.router_logits_ws.lock();
            if guard.1 < need_elems {
                if self.is_capturing() {
                    return Ok(None);
                }
                let new_cap = need_elems.max(256 * 256);
                let buf = self
                    .stream
                    .alloc_zeros::<u8>(new_cap * std::mem::size_of::<f32>())
                    .map_err(|e| RinferError::OutOfMemory(format!("CUDA router_logits_ws: {e:?}")))?;
                *guard = (buf, new_cap);
            }
            Ok(Some(guard))
        }

        pub fn ensure_gdn_ws(
            &self,
            need_elems: usize,
        ) -> Result<parking_lot::MutexGuard<'_, Option<(CudaSlice<u8>, usize)>>> {
            let mut ws_guard = self.gdn_o_f32.lock();
            let ok_existing = ws_guard
                .as_ref()
                .map(|(_, cap)| *cap >= need_elems)
                .unwrap_or(false);
            if !ok_existing && !self.is_capturing() {
                let cap = need_elems.max(128 * 64 * 128);
                let buf = self
                    .stream
                    .alloc_zeros::<u8>(cap * std::mem::size_of::<f32>())
                    .map_err(|e| RinferError::OutOfMemory(format!("gdn_o_f32 ws: {e:?}")))?;
                *ws_guard = Some((buf, cap));
            }
            Ok(ws_guard)
        }

        pub fn ensure_fp8_splitk_ws(
            &self,
            need_elems: usize,
        ) -> Result<Option<parking_lot::MutexGuard<'_, (CudaSlice<u8>, usize)>>> {
            let mut guard = self.fp8_splitk_f32.lock();
            if guard.1 < need_elems {
                if self.is_capturing() {
                    return Ok(None);
                }
                let new_cap = need_elems.max(2048 * 1024);
                let buf = self
                    .stream
                    .alloc_zeros::<u8>(new_cap * std::mem::size_of::<f32>())
                    .map_err(|e| RinferError::OutOfMemory(format!("CUDA fp8_splitk_f32: {e:?}")))?;
                *guard = (buf, new_cap);
            }
            Ok(Some(guard))
        }

        pub fn ensure_fp8_a_ws(
            &self,
            need_q_bytes: usize,
            need_sc_elems: usize,
        ) -> Result<Option<parking_lot::MutexGuard<'_, Fp8AWorkspace>>> {
            let mut guard = self.fp8_a_ws.lock();
            if guard.q_cap < need_q_bytes || guard.sc_cap < need_sc_elems {
                if self.is_capturing() {
                    return Ok(None);
                }
                if guard.q_cap < need_q_bytes {
                    let new_q_cap = need_q_bytes.max(2048 * 17_408);
                    let buf = self
                        .stream
                        .alloc_zeros::<u8>(new_q_cap)
                        .map_err(|e| RinferError::OutOfMemory(format!("CUDA fp8_a_q: {e:?}")))?;
                    guard.a_q = buf;
                    guard.q_cap = new_q_cap;
                }
                if guard.sc_cap < need_sc_elems {
                    let new_sc_cap = need_sc_elems.max(2048 * 136);
                    let buf = self
                        .stream
                        .alloc_zeros::<u8>(new_sc_cap * std::mem::size_of::<f32>())
                        .map_err(|e| RinferError::OutOfMemory(format!("CUDA fp8_a_scales: {e:?}")))?;
                    let buf_t = self
                        .stream
                        .alloc_zeros::<u8>(new_sc_cap * std::mem::size_of::<f32>())
                        .map_err(|e| RinferError::OutOfMemory(format!("CUDA fp8_a_scales_t: {e:?}")))?;
                    guard.a_scales = buf;
                    guard.a_scales_t = buf_t;
                    guard.sc_cap = new_sc_cap;
                }
            }
            Ok(Some(guard))
        }
    }

    pub fn cuda_ptr(t: &Tensor) -> Result<u64> {
        let cb = cuda_buf(t)?;
        Ok(cb.device_ptr_u64(t.byte_offset))
    }

    pub fn cuda_alloc_id(t: &Tensor) -> Result<u64> {
        Ok(cuda_buf(t)?.alloc_id())
    }

    pub fn cuda_buf(t: &Tensor) -> Result<&CudaBuffer> {
        t.buffer
            .downcast_ref::<CudaBuffer>()
            .ok_or_else(|| RinferError::DeviceMismatch {
                expected: "cuda".into(),
                got: t.device().to_string(),
            })
    }

    #[cfg(test)]
    mod tests {
        use super::nvrtc_arch_for_sm;

        #[test]
        fn test_nvrtc_arch_for_sm() {
            #[cfg(feature = "cuda13")]
            {
                assert_eq!(nvrtc_arch_for_sm(120), Some("sm_120"));
                assert_eq!(nvrtc_arch_for_sm(100), Some("sm_100"));
            }
            #[cfg(not(feature = "cuda13"))]
            {
                assert_eq!(nvrtc_arch_for_sm(120), Some("sm_90"));
                assert_eq!(nvrtc_arch_for_sm(100), Some("sm_90"));
            }
            assert_eq!(nvrtc_arch_for_sm(90), Some("sm_90"));
            assert_eq!(nvrtc_arch_for_sm(89), Some("sm_89"));
            assert_eq!(nvrtc_arch_for_sm(86), Some("sm_86"));
            assert_eq!(nvrtc_arch_for_sm(80), Some("sm_80"));
            assert_eq!(nvrtc_arch_for_sm(75), Some("sm_75"));
            assert_eq!(nvrtc_arch_for_sm(70), None);
        }
    }
}

#[cfg(feature = "cuda-runtime")]
pub use cuda_ctx::*;
