use rinfer_core::{BufferPool, DeviceBuffer, DeviceId, RawBuffer, Result, RinferError, Tensor};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;

const ALIGN: usize = 64;

/// 64-byte aligned host memory allocation returned to a `BufferPool` on drop.
#[derive(Debug)]
pub struct AlignedMem {
    ptr: NonNull<u8>,
    layout: Layout,
    bucket: usize,
}

unsafe impl Send for AlignedMem {}
unsafe impl Sync for AlignedMem {}

impl AlignedMem {
    fn new(bucket: usize) -> Result<Self> {
        let size = bucket.max(ALIGN);
        let layout = Layout::from_size_align(size, ALIGN)
            .map_err(|e| RinferError::OutOfMemory(e.to_string()))?;
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| RinferError::OutOfMemory("CPU aligned alloc failed".into()))?;
        Ok(Self {
            ptr,
            layout,
            bucket,
        })
    }
}

impl Drop for AlignedMem {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Pooled 64-byte aligned CPU buffer.
#[derive(Debug)]
pub struct CpuBuffer {
    mem: Option<AlignedMem>,
    len_bytes: usize,
    pool: Arc<BufferPool<AlignedMem>>,
}

impl CpuBuffer {
    pub fn alloc(len_bytes: usize, pool: Arc<BufferPool<AlignedMem>>) -> Result<Self> {
        let bucket = BufferPool::<AlignedMem>::bucket_size(len_bytes.max(ALIGN));
        let mem = match pool.try_pop(bucket) {
            Some(m) => m,
            None => AlignedMem::new(bucket)?,
        };
        Ok(Self {
            mem: Some(mem),
            len_bytes,
            pool,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        let m = self.mem.as_ref().unwrap();
        unsafe { std::slice::from_raw_parts(m.ptr.as_ptr(), self.len_bytes) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let m = self.mem.as_ref().unwrap();
        unsafe { std::slice::from_raw_parts_mut(m.ptr.as_ptr(), self.len_bytes) }
    }

    /// Raw pointer slice access (caller ensures exclusive disjoint region writes).
    #[inline]
    pub unsafe fn as_mut_ptr(&self) -> *mut u8 {
        self.mem.as_ref().unwrap().ptr.as_ptr()
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.mem.as_ref().unwrap().ptr.as_ptr()
    }
}

impl Drop for CpuBuffer {
    fn drop(&mut self) {
        if let Some(mem) = self.mem.take() {
            self.pool.release_now(mem.bucket, mem);
        }
    }
}

impl RawBuffer for CpuBuffer {
    fn device(&self) -> DeviceId {
        DeviceId::Cpu
    }

    fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub type CpuBufferPool = BufferPool<AlignedMem>;

pub fn new_cpu_pool() -> Arc<CpuBufferPool> {
    // 512 MiB scratch buffer pool
    Arc::new(BufferPool::new(512 * 1024 * 1024))
}

#[inline]
pub fn cpu_bytes<'a>(t: &'a Tensor) -> Result<&'a [u8]> {
    let buf = t
        .buffer
        .downcast_ref::<CpuBuffer>()
        .ok_or_else(|| RinferError::DeviceMismatch {
            expected: "cpu".into(),
            got: t.device().to_string(),
        })?;
    let end = t.byte_offset + t.size_bytes();
    if end > buf.len_bytes() {
        return Err(RinferError::ShapeMismatch("tensor slice out of buffer bounds".into()));
    }
    Ok(&buf.as_slice()[t.byte_offset..end])
}

#[inline]
pub fn cpu_bytes_mut<'a>(t: &'a mut Tensor) -> Result<&'a mut [u8]> {
    let buf = t
        .buffer
        .downcast_ref::<CpuBuffer>()
        .ok_or_else(|| RinferError::DeviceMismatch {
            expected: "cpu".into(),
            got: t.device().to_string(),
        })?;
    let end = t.byte_offset + t.size_bytes();
    if end > buf.len_bytes() {
        return Err(RinferError::ShapeMismatch("tensor slice out of buffer bounds".into()));
    }
    let slice = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().add(t.byte_offset), t.size_bytes()) };
    Ok(slice)
}

#[inline]
pub fn cpu_raw_buf(buf: &DeviceBuffer) -> Result<&CpuBuffer> {
    buf.downcast_ref::<CpuBuffer>()
        .ok_or_else(|| RinferError::DeviceMismatch {
            expected: "cpu".into(),
            got: buf.device().to_string(),
        })
}
