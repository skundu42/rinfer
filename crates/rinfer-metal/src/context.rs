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
    use std::sync::Arc;

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {}

    const METALLIB_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rinfer.metallib"));

    #[derive(Debug)]
    pub struct MetalRawAlloc {
        pub buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub bucket: usize,
    }

    unsafe impl Send for MetalRawAlloc {}
    unsafe impl Sync for MetalRawAlloc {}

    #[derive(Debug)]
    pub struct MetalBuffer {
        alloc: Option<MetalRawAlloc>,
        len_bytes: usize,
        device_id: DeviceId,
        pool: Arc<BufferPool<MetalRawAlloc>>,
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
                alloc: Some(alloc),
                len_bytes,
                device_id,
                pool,
            })
        }

        #[inline]
        pub fn mtl_buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
            &self.alloc.as_ref().unwrap().buf
        }

        #[inline]
        pub fn contents_ptr(&self) -> *mut u8 {
            self.mtl_buffer().contents().as_ptr() as *mut u8
        }
    }

    impl Drop for MetalBuffer {
        fn drop(&mut self) {
            if let Some(a) = self.alloc.take() {
                self.pool.defer_release(a.bucket, a);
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
    }

    unsafe impl Send for StepState {}

    pub struct MetalContext {
        pub device_id: DeviceId,
        pub device: Retained<ProtocolObject<dyn MTLDevice>>,
        pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        pub library: Retained<ProtocolObject<dyn MTLLibrary>>,
        pub pool: Arc<BufferPool<MetalRawAlloc>>,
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

            // Write embedded metallib to temp file and load via newLibraryWithURL
            let tmp_path = std::env::temp_dir().join(format!(
                "rinfer_{}_{}.metallib",
                std::process::id(),
                METALLIB_BYTES.len()
            ));
            std::fs::write(&tmp_path, METALLIB_BYTES)?;
            let ns_path = NSString::from_str(tmp_path.to_str().unwrap());
            let url = NSURL::fileURLWithPath(&ns_path);
            let library = device.newLibraryWithURL_error(&url).map_err(|e| {
                RinferError::BackendError(format!("failed to load metallib: {e:?}"))
            })?;
            let _ = std::fs::remove_file(&tmp_path);

            let max_ws = device.recommendedMaxWorkingSetSize() as usize;
            let pool_budget = (max_ws / 8).clamp(256 * 1024 * 1024, 2 * 1024 * 1024 * 1024);

            Ok(Self {
                device_id: DeviceId::Metal(index),
                device,
                queue,
                library,
                pool: Arc::new(BufferPool::new(pool_budget)),
                pipelines: Mutex::new(HashMap::new()),
                step: Mutex::new(StepState {
                    depth: 0,
                    cmd_buf: None,
                    encoder: None,
                }),
            })
        }

        pub fn pipeline(
            &self,
            name: &'static str,
        ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
            if let Some(p) = self.pipelines.lock().get(name) {
                return Ok(p.clone());
            }
            let ns_name = NSString::from_str(name);
            let func = self.library.newFunctionWithName(&ns_name).ok_or_else(|| {
                RinferError::BackendError(format!("Metal kernel function '{name}' not found"))
            })?;
            let pso = self
                .device
                .newComputePipelineStateWithFunction_error(&func)
                .map_err(|e| {
                    RinferError::BackendError(format!(
                        "failed to build pipeline state for '{name}': {e:?}"
                    ))
                })?;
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

        /// Forces synchronization of any queued commands (needed before CPU host readback).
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
            let pso = self.pipeline(kernel_name)?;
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
                enc.setComputePipelineState(&pso);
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
                enc.setComputePipelineState(&pso);
                bind(&enc);
                enc.dispatchThreadgroups_threadsPerThreadgroup(grid_groups, tg_size);
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                self.pool.flush_pending();
                Ok(())
            }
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
        enc.setBuffer_offset_atIndex(Some(mb.mtl_buffer()), off, index);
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
