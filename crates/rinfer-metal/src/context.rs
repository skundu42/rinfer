#[cfg(target_os = "macos")]
mod macos {
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_foundation::{NSString, NSURL};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
        MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice,
        MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
    };
    use parking_lot::Mutex;
    use rinfer_core::{BufferPool, DeviceId, RawBuffer, Result, RinferError, Tensor};
    use std::any::Any;
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::ptr::NonNull;
    use std::sync::{Arc, Weak};

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {}

    extern "C" {
        fn getpagesize() -> i32;
    }

    const METALLIB_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rinfer.metallib"));

    #[derive(Debug)]
    pub struct MetalRawAlloc {
        pub buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub bucket: usize,
    }

    unsafe impl Send for MetalRawAlloc {}
    unsafe impl Sync for MetalRawAlloc {}

    /// Field order matters: `buf` MUST drop before `_owner` (the backing `Mmap`) is released.
    #[derive(Debug)]
    pub struct MmapMetalBuf {
        pub buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub _owner: Arc<dyn Any + Send + Sync>,
    }

    unsafe impl Send for MmapMetalBuf {}
    unsafe impl Sync for MmapMetalBuf {}

    #[derive(Debug)]
    enum MetalBacking {
        Pooled {
            alloc: Option<MetalRawAlloc>,
            pool: Arc<BufferPool<MetalRawAlloc>>,
        },
        MmapView(Arc<MmapMetalBuf>),
    }

    #[derive(Debug)]
    pub struct MetalBuffer {
        backing: MetalBacking,
        base_offset: usize,
        len_bytes: usize,
        device_id: DeviceId,
    }

    impl MetalBuffer {
        pub fn alloc(
            device: &ProtocolObject<dyn MTLDevice>,
            device_id: DeviceId,
            len_bytes: usize,
            pool: Arc<BufferPool<MetalRawAlloc>>,
        ) -> Result<Self> {
            let bucket = BufferPool::<MetalRawAlloc>::bucket_size(len_bytes.max(256));
            let alloc = match pool.try_pop(bucket) {
                Some(a) => a,
                None => {
                    let buf = device
                        .newBufferWithLength_options(
                            bucket,
                            MTLResourceOptions::StorageModeShared,
                        )
                        .ok_or_else(|| {
                            RinferError::OutOfMemory(format!(
                                "Metal failed to allocate {bucket} bytes"
                            ))
                        })?;
                    MetalRawAlloc { buf, bucket }
                }
            };
            Ok(Self {
                backing: MetalBacking::Pooled {
                    alloc: Some(alloc),
                    pool,
                },
                base_offset: 0,
                len_bytes,
                device_id,
            })
        }

        pub fn from_mmap_view(
            mmap_buf: Arc<MmapMetalBuf>,
            base_offset: usize,
            len_bytes: usize,
            device_id: DeviceId,
        ) -> Self {
            Self {
                backing: MetalBacking::MmapView(mmap_buf),
                base_offset,
                len_bytes,
                device_id,
            }
        }

        #[inline]
        pub fn mtl_buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
            match &self.backing {
                MetalBacking::Pooled { alloc, .. } => &alloc.as_ref().unwrap().buf,
                MetalBacking::MmapView(v) => &v.buf,
            }
        }

        #[inline]
        pub fn base_offset(&self) -> usize {
            self.base_offset
        }

        #[inline]
        pub fn contents_ptr(&self) -> *mut u8 {
            unsafe { (self.mtl_buffer().contents().as_ptr() as *mut u8).add(self.base_offset) }
        }
    }

    impl Drop for MetalBuffer {
        fn drop(&mut self) {
            if let MetalBacking::Pooled { alloc, pool } = &mut self.backing {
                if let Some(a) = alloc.take() {
                    pool.defer_release(a.bucket, a);
                }
            }
        }
    }

    impl RawBuffer for MetalBuffer {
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

    struct StepState {
        depth: usize,
        cmd_buf: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
        encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
        in_flight: Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    }

    unsafe impl Send for StepState {}

    pub struct MetalContext {
        pub device_id: DeviceId,
        pub device: Retained<ProtocolObject<dyn MTLDevice>>,
        pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        pub library: Retained<ProtocolObject<dyn MTLLibrary>>,
        pub pool: Arc<BufferPool<MetalRawAlloc>>,
        mmap_cache: Mutex<HashMap<(usize, usize), Weak<MmapMetalBuf>>>,
        fast_pipelines: HashMap<&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
        pipelines: Mutex<HashMap<&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
        step: Mutex<StepState>,
    }

    unsafe impl Send for MetalContext {}
    unsafe impl Sync for MetalContext {}

    impl MetalContext {
        pub fn new(index: usize) -> Result<Self> {
            if index != 0 {
                return Err(RinferError::Unsupported(
                    "macOS Apple Silicon exposes single Metal device 0".into(),
                ));
            }
            let device = MTLCreateSystemDefaultDevice().ok_or_else(|| {
                RinferError::BackendError("no Metal GPU device available".into())
            })?;
            let queue = device.newCommandQueue().ok_or_else(|| {
                RinferError::BackendError("failed to create MTLCommandQueue".into())
            })?;

            // Write embedded metallib to unique temp file and load via newLibraryWithURL
            static LIB_COUNTER: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            let seq = LIB_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let tmp_path = std::env::temp_dir().join(format!(
                "rinfer_{}_{}_{}.metallib",
                std::process::id(),
                seq,
                METALLIB_BYTES.len()
            ));
            std::fs::write(&tmp_path, METALLIB_BYTES)?;
            let ns_path = NSString::from_str(tmp_path.to_str().unwrap());
            let url = NSURL::fileURLWithPath(&ns_path);
            let library = device.newLibraryWithURL_error(&url);
            let _ = std::fs::remove_file(&tmp_path);
            let library = library.map_err(|e| {
                RinferError::BackendError(format!("failed to load metallib: {e:?}"))
            })?;

            let max_ws = device.recommendedMaxWorkingSetSize() as usize;
            let pool_budget = (max_ws / 8).clamp(256 * 1024 * 1024, 2 * 1024 * 1024 * 1024);

            let mut ctx = Self {
                device_id: DeviceId::Metal(index),
                device,
                queue,
                library,
                pool: Arc::new(BufferPool::new(pool_budget)),
                mmap_cache: Mutex::new(HashMap::new()),
                fast_pipelines: HashMap::new(),
                pipelines: Mutex::new(HashMap::new()),
                step: Mutex::new(StepState {
                    depth: 0,
                    cmd_buf: None,
                    encoder: None,
                    in_flight: Vec::new(),
                }),
            };
            ctx.prewarm_core_pipelines();
            Ok(ctx)
        }

        fn build_pipeline(
            device: &ProtocolObject<dyn MTLDevice>,
            library: &ProtocolObject<dyn MTLLibrary>,
            name: &'static str,
        ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
            let ns_name = NSString::from_str(name);
            let func = library.newFunctionWithName(&ns_name).ok_or_else(|| {
                RinferError::BackendError(format!("Metal kernel function '{name}' not found"))
            })?;
            device
                .newComputePipelineStateWithFunction_error(&func)
                .map_err(|e| {
                    RinferError::BackendError(format!(
                        "failed to build pipeline state for '{name}': {e:?}"
                    ))
                })
        }

        fn prewarm_core_pipelines(&mut self) {
            const CORE_KERNELS: &[&str] = &[
                "embedding_gather_kernel",
                "rmsnorm_kernel",
                "rmsnorm_f16_kernel",
                "rmsnorm_bf16_kernel",
                "add_rmsnorm_kernel",
                "add_rmsnorm_f16_kernel",
                "add_rmsnorm_bf16_kernel",
                "gemv_generic",
                "gemv_bf16_m1_smalln",
                "gemv_bf16_m1_largen",
                "gemv_f16_m1_smalln",
                "gemv_f16_m1_largen",
                "gemv_batched_4",
                "gemv_batched_8",
                "gemv_batched_16",
                "gemm_bf16_bf16",
                "gemm_bf16_64x64",
                "gemm_bf16_32x64",
                "gemm_f16_f16",
                "gemm_f16_64x64",
                "gemm_f16_32x64",
                "gemm_f32_f32",
                "quant_matmul_q4_0",
                "quant_matmul_q4_0_m1_f16_r2",
                "quant_matmul_q4_0_m1_bf16_r2",
                "quant_matmul_q4_0_m1_f32_r2",
                "quant_matmul_q4_0_batched_8",
                "quant_gemm_q4_0",
                "quant_matmul_q4_k",
                "quant_matmul_q4_k_m1_f16_r2",
                "quant_matmul_q4_k_m1_f16_r4",
                "quant_matmul_q4_k_m1_bf16_r2",
                "quant_matmul_q4_k_m1_bf16_r4",
                "quant_matmul_q4_k_m1_f32_r2",
                "quant_matmul_q4_k_m1_f32_r4",
                "quant_matmul_q4_k_batched_4",
                "quant_matmul_q4_k_batched_8",
                "quant_matmul_q4_k_b4_f16",
                "quant_gemm_q4_k_f16",
                "quant_gemm_q4_k_32x64_f16",
                "quant_gemm_q4_k_64x64_f16",
                "quant_gemm_q4_k_bf16",
                "quant_gemm_q4_k_f32",
                "quant_matmul_q6_k",
                "quant_matmul_q6_k_m1_f16_r2",
                "quant_matmul_q6_k_m1_f16_r4",
                "quant_matmul_q6_k_m1_bf16_r2",
                "quant_matmul_q6_k_m1_bf16_r4",
                "quant_matmul_q6_k_m1_f32_r2",
                "quant_matmul_q6_k_m1_f32_r4",
                "quant_matmul_q6_k_batched_4",
                "quant_matmul_q6_k_batched_8",
                "quant_matmul_q6_k_b4_f16",
                "quant_gemm_q6_k_f16",
                "quant_gemm_q6_k_32x64_f16",
                "quant_gemm_q6_k_64x64_f16",
                "quant_gemm_q6_k_bf16",
                "quant_gemm_q6_k_f32",
                "quant_matmul_q8_0",
                "quant_matmul_q8_0_m1_f16_r2",
                "quant_matmul_q8_0_m1_bf16_r2",
                "quant_matmul_q8_0_m1_f32_r2",
                "quant_matmul_q8_0_batched_8",
                "quant_gemm_q8_0",
                "quant_matmul_awq",
                "quant_matmul_awq_m1",
                "quant_matmul_awq_batched_4",
                "quant_matmul_awq_batched_8",
                "quant_gemm_awq_f16",
                "quant_gemm_awq_bf16",
                "quant_gemm_awq_f32",
                "quant_matmul_mxfp4",
                "quant_matmul_mxfp4_m1_f16_r2",
                "quant_matmul_mxfp4_m1_f16_r4",
                "quant_matmul_mxfp4_m1_bf16_r2",
                "quant_matmul_mxfp4_m1_bf16_r4",
                "quant_matmul_mxfp4_m1_f32_r2",
                "quant_matmul_mxfp4_m1_f32_r4",
                "quant_matmul_mxfp4_batched_4",
                "quant_matmul_mxfp4_batched_8",
                "quant_matmul_mxfp4_b4_f16",
                "quant_gemm_mxfp4_f16",
                "quant_gemm_mxfp4_64x64_f16",
                "quant_gemm_mxfp4_bf16",
                "quant_gemm_mxfp4_f32",
                "quant_matmul_nvfp4",
                "quant_matmul_nvfp4_m1_f16_r4",
                "quant_matmul_nvfp4_m1_bf16_r4",
                "quant_matmul_nvfp4_m1_f32_r4",
                "quant_matmul_nvfp4_b4_f16",
                "quant_matmul_nvfp4_batched_4",
                "quant_matmul_nvfp4_batched_8",
                "quant_gemm_nvfp4_f16",
                "quant_gemm_nvfp4_bf16",
                "quant_gemm_nvfp4_f32",
                "quant_matmul_fp8_vec1",
                "quant_matmul_fp8_batched_4",
                "quant_matmul_fp8_batched_8",
                "quant_matmul_fp8_b4_f16",
                "quant_gemm_fp8",
                "quant_gemm_fp8_64x64_f16",
                "quant_matmul_affine4",
                "quant_matmul_affine4_m1_bf16_r2",
                "quant_matmul_affine4_m1_bf16_r4",
                "quant_matmul_affine4_m1_f16_r2",
                "quant_matmul_affine4_m1_f16_r4",
                "quant_matmul_affine4_m1_f32_r2",
                "quant_matmul_affine4_m1_f32_r4",
                "quant_matmul_affine4_b4_bf16",
                "quant_matmul_affine4_b4_f16",
                "quant_matmul_affine4_batched_8",
                "quant_gemm_affine4_32x64_bf16",
                "quant_gemm_affine4_64x64_bf16",
                "quant_gemm_affine4_32x64_f16",
                "quant_gemm_affine4_64x64_f16",
                "quant_gemm_affine4_f32",
                "quantize_fp8_per_token_kernel",
                "matmul_fp8_w8a8_vec1",
                "matmul_fp8_w8a8_batched_4",
                "matmul_fp8_w8a8_batched_8",
                "matmul_fp8_w8a8_gemm",
                "matmul_fp8_w8a8_kernel",
                "quant_embedding_gather_q4_0",
                "quant_embedding_gather_q4_k",
                "quant_embedding_gather_q6_k",
                "quant_embedding_gather_q8_0",
                "quant_embedding_gather_affine4",
                "split_qkv_kernel",
                "concat_last_dim_kernel",
                "select_rows_kernel",
                "argmax_rows_kernel",
                "argmax_rows_part_kernel",
                "argmax_rows_reduce_kernel",
                "copy_bytes_kernel",
                "qk_norm_rope_kernel",
                "fused_qkv_norm_rope_cache_kernel",
                "reshape_and_cache",
                "paged_attention_v1",
                "paged_attention_v1_4sg",
                "paged_attention_v2",
                "paged_attention_v2_reduce",
                "paged_attention_prefill_flash",
                "paged_attention_prefill_flash_mma",
                "paged_attention_prefill",
                "reshape_and_cache_tq3_kernel",
                "paged_attention_tq3_decode_kernel",
                "paged_attention_tq3_prefill_kernel",
                "paged_attention_cascade_prefix_kernel",
                "paged_attention_cascade_suffix_merge_kernel",
                "silu_mul_kernel",
                "silu_mul_1d_kernel",
                "silu_mul_clamped_kernel",
                "gelu_mul_kernel",
                "gelu_mul_1d_kernel",
                "add_inplace_kernel",
                "cast_dtype_kernel",
                "mla_cache_latent_kernel",
                "mla_paged_attention_kernel",
                "batched_head_matmul_kernel",
                "moe_topk_route_kernel",
                "moe_grouped_gemm_kernel",
                "moe_weighted_reduce_kernel",
                "sigmoid_gate_add_kernel",
                "conv1d_silu_step_kernel",
                "mamba2_ssm_heads_kernel",
                "gdn_recurrent_kernel",
                "lightning_linear_attn_kernel",
                "apply_sampling_penalties_kernel",
                "apply_token_bitmask_kernel",
                "sample_logits_kernel",
                "sample_splitv_stats_kernel",
                "sample_splitv_compact_kernel",
                "sample_splitv_finalize_kernel",
                "paged_attention_tree_kernel",
                "kv_slot_transfer_kernel",
                "quant_matmul_gptq_m1",
                "quant_matmul_gptq_batched_4",
                "quant_matmul_gptq_batched_8",
                "quant_gemm_gptq_f16",
                "quant_gemm_gptq_f32",
                "quant_gemm_nvfp4_64x64_f16",
            ];
            for &name in CORE_KERNELS {
                if let Ok(pso) = Self::build_pipeline(&self.device, &self.library, name) {
                    self.fast_pipelines.insert(name, pso);
                }
            }
        }

        pub fn pipeline(
            &self,
            name: &'static str,
        ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
            if let Some(p) = self.fast_pipelines.get(name) {
                return Ok(p.clone());
            }
            if let Some(p) = self.pipelines.lock().get(name) {
                return Ok(p.clone());
            }
            let pso = Self::build_pipeline(&self.device, &self.library, name)?;
            self.pipelines.lock().insert(name, pso.clone());
            Ok(pso)
        }

        pub fn begin_step(&self) -> Result<()> {
            let mut st = self.step.lock();
            st.depth += 1;
            if st.cmd_buf.is_none() {
                let cb = self.queue.commandBuffer().ok_or_else(|| {
                    RinferError::BackendError("failed to allocate MTLCommandBuffer".into())
                })?;
                st.cmd_buf = Some(cb);
            }
            Ok(())
        }

        pub fn end_step_and_sync(&self) -> Result<()> {
            let mut st = self.step.lock();
            if st.depth > 0 {
                st.depth -= 1;
            }
            if st.depth == 0 {
                self.flush_locked(&mut st)?;
            }
            Ok(())
        }

        pub fn commit_step_async(
            &self,
        ) -> Result<Option<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, u64)>> {
            let mut st = self.step.lock();
            if st.depth > 0 {
                st.depth -= 1;
            }
            if st.depth == 0 {
                if let Some(enc) = st.encoder.take() {
                    enc.endEncoding();
                }
                if let Some(cb) = st.cmd_buf.take() {
                    cb.commit();
                    st.in_flight.push(cb.clone());
                    let gen = self.pool.advance_generation();
                    return Ok(Some((cb, gen)));
                }
            }
            Ok(None)
        }

        pub fn finish_async_step(
            &self,
            cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
            gen: u64,
        ) -> Result<()> {
            cb.waitUntilCompleted();
            let ptr = Retained::as_ptr(&cb);
            let mut st = self.step.lock();
            st.in_flight.retain(|c| Retained::as_ptr(c) != ptr);
            let all_idle = st.in_flight.is_empty();
            drop(st);
            if all_idle {
                self.pool.flush_pending();
            } else {
                self.pool.flush_pending_upto(gen);
            }
            Ok(())
        }

        /// Forces synchronization of any queued or in-flight commands (needed before CPU host readback).
        pub fn sync_if_needed(&self) -> Result<()> {
            let mut st = self.step.lock();
            self.flush_locked(&mut st)?;
            if st.depth > 0 {
                // Re-open command buffer if still inside a logical step
                let cb = self.queue.commandBuffer().ok_or_else(|| {
                    RinferError::BackendError("failed to allocate MTLCommandBuffer".into())
                })?;
                st.cmd_buf = Some(cb);
            }
            Ok(())
        }

        fn flush_locked(&self, st: &mut StepState) -> Result<()> {
            if let Some(enc) = st.encoder.take() {
                enc.endEncoding();
            }
            if let Some(cb) = st.cmd_buf.take() {
                cb.commit();
                cb.waitUntilCompleted();
            }
            for cb in st.in_flight.drain(..) {
                cb.waitUntilCompleted();
            }
            self.pool.flush_pending();
            Ok(())
        }

        /// Encodes and optionally executes a compute dispatch using the active step's
        /// command buffer (or an immediate one-shot command buffer if outside a step).
        pub fn dispatch<F>(
            &self,
            kernel_name: &'static str,
            grid_groups: MTLSize,
            tg_size: MTLSize,
            bind: F,
        ) -> Result<()>
        where
            F: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
        {
            let fast = self.fast_pipelines.get(kernel_name);
            let slow;
            let pso: &ProtocolObject<dyn MTLComputePipelineState> = match fast {
                Some(p) => &**p,
                None => {
                    slow = self.pipeline(kernel_name)?;
                    &*slow
                }
            };
            let mut st = self.step.lock();
            let in_step = st.depth > 0;
            if in_step {
                if st.cmd_buf.is_none() {
                    st.cmd_buf = Some(self.queue.commandBuffer().ok_or_else(|| {
                        RinferError::BackendError("failed to create MTLCommandBuffer".into())
                    })?);
                }
                if st.encoder.is_none() {
                    let cb = st.cmd_buf.as_ref().unwrap();
                    st.encoder = Some(cb.computeCommandEncoder().ok_or_else(|| {
                        RinferError::BackendError("failed to create MTLComputeCommandEncoder".into())
                    })?);
                }
                let enc = st.encoder.as_ref().unwrap();
                enc.setComputePipelineState(pso);
                bind(enc);
                enc.dispatchThreadgroups_threadsPerThreadgroup(grid_groups, tg_size);
                Ok(())
            } else {
                drop(st);
                let cb = self.queue.commandBuffer().ok_or_else(|| {
                    RinferError::BackendError("failed to create MTLCommandBuffer".into())
                })?;
                let enc = cb.computeCommandEncoder().ok_or_else(|| {
                    RinferError::BackendError("failed to create MTLComputeCommandEncoder".into())
                })?;
                enc.setComputePipelineState(pso);
                bind(&enc);
                enc.dispatchThreadgroups_threadsPerThreadgroup(grid_groups, tg_size);
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                self.pool.flush_pending();
                Ok(())
            }
        }

        pub unsafe fn from_mmap_slice(
            &self,
            owner: Arc<dyn Any + Send + Sync>,
            base_ptr: *const u8,
            total_len: usize,
            byte_offset: usize,
            slice_len: usize,
            min_align: usize,
        ) -> Option<MetalBuffer> {
            if slice_len == 0 || byte_offset.checked_add(slice_len).is_none_or(|e| e > total_len) {
                return None;
            }
            let page = (getpagesize() as usize).max(4096);
            let base_addr = base_ptr as usize;
            let align = min_align.max(1);
            if (base_addr & (page - 1)) != 0 || (byte_offset % align) != 0 {
                return None;
            }
            let aligned_len = (total_len + page - 1) & !(page - 1);
            if aligned_len > self.device.maxBufferLength() as usize {
                return None;
            }

            let key = (base_addr, total_len);
            let mut cache = self.mmap_cache.lock();
            if let Some(existing) = cache.get(&key).and_then(|w| w.upgrade()) {
                return Some(MetalBuffer::from_mmap_view(
                    existing,
                    byte_offset,
                    slice_len,
                    self.device_id,
                ));
            }

            let ptr = NonNull::new(base_ptr as *mut c_void)?;
            let buf = self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                ptr,
                aligned_len,
                MTLResourceOptions::StorageModeShared,
                None,
            )?;
            let shared = Arc::new(MmapMetalBuf { buf, _owner: owner });
            cache.retain(|_, w| w.strong_count() > 0);
            cache.insert(key, Arc::downgrade(&shared));
            Some(MetalBuffer::from_mmap_view(
                shared,
                byte_offset,
                slice_len,
                self.device_id,
            ))
        }
    }

    pub fn mtl_buf_of(t: &Tensor) -> Result<(&MetalBuffer, usize)> {
        let mb = t
            .buffer
            .downcast_ref::<MetalBuffer>()
            .ok_or_else(|| RinferError::DeviceMismatch {
                expected: "metal".into(),
                got: t.device().to_string(),
            })?;
        Ok((mb, t.byte_offset))
    }

    #[inline]
    pub unsafe fn set_tensor(
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        t: &Tensor,
        index: usize,
    ) -> Result<()> {
        let (mb, off) = mtl_buf_of(t)?;
        enc.setBuffer_offset_atIndex(Some(mb.mtl_buffer()), mb.base_offset() + off, index);
        Ok(())
    }

    #[inline]
    pub unsafe fn set_bytes<T: Copy>(
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        val: &T,
        index: usize,
    ) {
        let ptr = NonNull::new(val as *const T as *mut c_void).unwrap();
        enc.setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), index);
    }
}

#[cfg(target_os = "macos")]
pub use macos::*;
