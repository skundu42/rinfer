use crate::dtype::{DType, QuantScheme};
use crate::error::{Result, RinferError};
use crate::shape::{Shape, Strides};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Target execution device identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeviceId {
    Cpu,
    Metal(usize),
    Cuda(usize),
}

impl fmt::Display for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeviceId::Cpu => write!(f, "cpu"),
            DeviceId::Metal(id) => write!(f, "metal:{id}"),
            DeviceId::Cuda(id) => write!(f, "cuda:{id}"),
        }
    }
}

/// Opaque device-resident memory buffer implemented by each compute backend.
pub trait RawBuffer: Send + Sync + fmt::Debug {
    fn device(&self) -> DeviceId;
    fn len_bytes(&self) -> usize;
    fn as_any(&self) -> &dyn Any;
}

/// Reference-counted device memory handle.
#[derive(Clone, Debug)]
pub struct DeviceBuffer {
    inner: Arc<dyn RawBuffer>,
}

impl DeviceBuffer {
    pub fn new<T: RawBuffer + 'static>(buf: T) -> Self {
        Self {
            inner: Arc::new(buf),
        }
    }

    pub fn from_arc(inner: Arc<dyn RawBuffer>) -> Self {
        Self { inner }
    }

    #[inline]
    pub fn device(&self) -> DeviceId {
        self.inner.device()
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.inner.len_bytes()
    }

    #[inline]
    pub fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        self.inner.as_any().downcast_ref::<T>()
    }
}

/// Generic size-class buffer pool with deferred release queue so GPU buffers
/// are never recycled while an in-flight command buffer / stream is active.
pub struct BufferPool<T> {
    free_lists: Mutex<HashMap<usize, Vec<T>>>,
    pending_free: Mutex<Vec<(u64, usize, T)>>,
    current_gen: AtomicU64,
    max_cached_bytes: usize,
    cached_bytes: Mutex<usize>,
}

impl<T> fmt::Debug for BufferPool<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BufferPool")
            .field("max_cached_bytes", &self.max_cached_bytes)
            .field("cached_bytes", &*self.cached_bytes.lock())
            .finish()
    }
}

impl<T> BufferPool<T> {
    pub fn new(max_cached_bytes: usize) -> Self {
        Self {
            free_lists: Mutex::new(HashMap::new()),
            pending_free: Mutex::new(Vec::new()),
            current_gen: AtomicU64::new(0),
            max_cached_bytes,
            cached_bytes: Mutex::new(0),
        }
    }

    /// Rounds an allocation size up to a size-class bucket (4 KiB min, quarter-step <= 8 MiB, 1 MiB above).
    #[inline]
    pub fn bucket_size(bytes: usize) -> usize {
        let min_bytes = bytes.max(256);
        if min_bytes <= 4096 {
            return min_bytes.next_power_of_two();
        }
        if min_bytes > 8 * 1024 * 1024 {
            let align = 1024 * 1024;
            return min_bytes.div_ceil(align) * align;
        }
        let p = min_bytes.next_power_of_two();
        let half = p >> 1;
        let q1 = half + (half >> 1); // 0.75 * p
        if min_bytes <= q1 {
            q1
        } else {
            p
        }
    }

    pub fn try_pop(&self, bucket: usize) -> Option<T> {
        let mut lists = self.free_lists.lock();
        if let Some(vec) = lists.get_mut(&bucket) {
            if let Some(buf) = vec.pop() {
                let mut total = self.cached_bytes.lock();
                *total = total.saturating_sub(bucket);
                return Some(buf);
            }
        }
        None
    }

    /// Returns a buffer immediately (safe for synchronous / CPU allocations).
    pub fn release_now(&self, bucket: usize, buf: T) {
        let mut total = self.cached_bytes.lock();
        if *total + bucket > self.max_cached_bytes {
            // Drop buffer outside cache budget
            drop(buf);
            return;
        }
        *total += bucket;
        drop(total);
        self.free_lists.lock().entry(bucket).or_default().push(buf);
    }

    /// Advances the deferred-release generation epoch, returning the previous epoch.
    #[inline]
    pub fn advance_generation(&self) -> u64 {
        self.current_gen.fetch_add(1, Ordering::AcqRel)
    }

    /// Defers buffer recycling until flush is called after GPU sync.
    pub fn defer_release(&self, bucket: usize, buf: T) {
        let gen = self.current_gen.load(Ordering::Acquire);
        self.pending_free.lock().push((gen, bucket, buf));
    }

    /// Moves all deferred buffers created at or before `max_gen` into the reusable free lists.
    pub fn flush_pending_upto(&self, max_gen: u64) {
        let mut ready = Vec::new();
        {
            let mut pending = self.pending_free.lock();
            let mut keep = Vec::with_capacity(pending.len());
            for (g, bucket, buf) in pending.drain(..) {
                if g <= max_gen {
                    ready.push((bucket, buf));
                } else {
                    keep.push((g, bucket, buf));
                }
            }
            *pending = keep;
        }
        for (bucket, buf) in ready {
            self.release_now(bucket, buf);
        }
    }

    /// Moves all deferred buffers into the reusable free lists after full device sync.
    pub fn flush_pending(&self) {
        let pending = std::mem::take(&mut *self.pending_free.lock());
        for (_, bucket, buf) in pending {
            self.release_now(bucket, buf);
        }
    }

    /// Drains both deferred frees and cached free-list buffers immediately.
    pub fn clear(&self) {
        let pending = std::mem::take(&mut *self.pending_free.lock());
        drop(pending);
        let free = std::mem::take(&mut *self.free_lists.lock());
        drop(free);
        *self.cached_bytes.lock() = 0;
    }
}

/// Strided, typed tensor view backed by a `DeviceBuffer`.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub buffer: DeviceBuffer,
    pub byte_offset: usize,
    pub shape: Shape,
    pub strides: Strides,
    pub dtype: DType,
}

impl Tensor {
    pub fn from_buffer(buffer: DeviceBuffer, shape: Shape, dtype: DType) -> Result<Self> {
        let needed = shape.numel().saturating_mul(dtype.size_bytes());
        if buffer.len_bytes() < needed {
            return Err(RinferError::ShapeMismatch(format!(
                "buffer size {} bytes < needed {} bytes for shape {} ({})",
                buffer.len_bytes(),
                needed,
                shape,
                dtype
            )));
        }
        let strides = shape.contiguous_strides();
        Ok(Self {
            buffer,
            byte_offset: 0,
            shape,
            strides,
            dtype,
        })
    }

    #[inline]
    pub fn device(&self) -> DeviceId {
        self.buffer.device()
    }

    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    #[inline]
    pub fn size_bytes(&self) -> usize {
        self.numel() * self.dtype.size_bytes()
    }

    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.strides.is_contiguous(&self.shape)
    }

    /// Zero-copy reshape on contiguous tensors.
    pub fn view_reshape(&self, new_dims: &[usize]) -> Result<Self> {
        if !self.is_contiguous() {
            return Err(RinferError::ShapeMismatch(
                "view_reshape requires contiguous tensor".into(),
            ));
        }
        let new_shape = Shape::new(new_dims)?;
        if new_shape.numel() != self.numel() {
            return Err(RinferError::ShapeMismatch(format!(
                "cannot reshape {} ({} elems) into {} ({} elems)",
                self.shape,
                self.numel(),
                new_shape,
                new_shape.numel()
            )));
        }
        Ok(Self {
            buffer: self.buffer.clone(),
            byte_offset: self.byte_offset,
            strides: new_shape.contiguous_strides(),
            shape: new_shape,
            dtype: self.dtype,
        })
    }

    /// Zero-copy slice along outermost dimension `[start..end, ...]`.
    pub fn slice_outer(&self, start: usize, end: usize) -> Result<Self> {
        if self.shape.rank() == 0 {
            return Err(RinferError::ShapeMismatch("cannot slice scalar tensor".into()));
        }
        let d0 = self.shape.dim(0)?;
        if start > end || end > d0 {
            return Err(RinferError::ShapeMismatch(format!(
                "slice [{start}..{end}] out of bounds for dim0={d0}"
            )));
        }
        let stride0 = self.strides.as_slice()[0];
        let mut dims = self.shape.as_slice().to_vec();
        dims[0] = end - start;
        let new_shape = Shape::new(&dims)?;
        Ok(Self {
            buffer: self.buffer.clone(),
            byte_offset: self.byte_offset + start * stride0 * self.dtype.size_bytes(),
            shape: new_shape,
            strides: self.strides,
            dtype: self.dtype,
        })
    }

    /// Zero-copy transpose of two dimensions.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        let r = self.shape.rank();
        if dim0 >= r || dim1 >= r {
            return Err(RinferError::ShapeMismatch(format!(
                "transpose dims ({dim0}, {dim1}) out of bounds for rank {r}"
            )));
        }
        let mut dims = self.shape.as_slice().to_vec();
        let mut strides = self.strides.as_slice().to_vec();
        dims.swap(dim0, dim1);
        strides.swap(dim0, dim1);
        Ok(Self {
            buffer: self.buffer.clone(),
            byte_offset: self.byte_offset,
            shape: Shape::new(&dims)?,
            strides: Strides::new(&strides)?,
            dtype: self.dtype,
        })
    }
}

/// Packed quantized linear weight matrix `[out_features, in_features]` kept natively on device.
#[derive(Clone, Debug)]
pub enum QuantizedTensor {
    /// GGUF Q4_0: blocks of 32 weights (18 bytes/block), row-major `[N, K/32]`.
    GgufQ4_0 {
        data: DeviceBuffer,
        out_features: usize,
        in_features: usize,
    },
    /// GGUF Q4_K: super-blocks of 256 weights (144 bytes/superblock), row-major `[N, K/256]`.
    GgufQ4K {
        data: DeviceBuffer,
        out_features: usize,
        in_features: usize,
    },
    /// GGUF Q6_K: super-blocks of 256 weights (210 bytes/superblock), row-major `[N, K/256]`.
    GgufQ6K {
        data: DeviceBuffer,
        out_features: usize,
        in_features: usize,
    },
    /// GGUF Q8_0: blocks of 32 weights (34 bytes/block), row-major `[N, K/32]`.
    GgufQ8_0 {
        data: DeviceBuffer,
        out_features: usize,
        in_features: usize,
    },
    /// AutoAWQ INT4: `qweight [K, N/8]` U32, `qzeros [K/group_size, N/8]` U32, `scales [K/group_size, N]` F16/BF16.
    AwqInt4 {
        qweight: Tensor,
        qzeros: Tensor,
        scales: Tensor,
        group_size: usize,
        out_features: usize,
        in_features: usize,
    },
    /// GPTQ INT4: `qweight [K/8, N]` U32, `qzeros [K/group_size, N/8]` U32 (+1 convention), `scales [K/group_size, N]`, optional `g_idx [K]` I32.
    GptqInt4 {
        qweight: Tensor,
        qzeros: Tensor,
        scales: Tensor,
        g_idx: Option<Tensor>,
        group_size: usize,
        out_features: usize,
        in_features: usize,
    },
    /// FP8 E4M3FN weight `[N, K]` with either per-tensor scalar scale or 2D block scales `[ceil(N/br), ceil(K/bc)]`.
    Fp8E4M3 {
        weight: Tensor,
        scale_inv: Tensor,
        block_size: [usize; 2], // [0, 0] means per-tensor/per-channel scalar
        out_features: usize,
        in_features: usize,
    },
    /// OCP MXFP4: `blocks [N, K/2]` U8 (two FP4 E2M1 nibbles per byte) + `scales [N, K/32]` U8 (E8M0 exponents).
    MxFp4 {
        blocks: Tensor,
        scales: Tensor,
        out_features: usize,
        in_features: usize,
    },
    /// NVIDIA NVFP4: `qdata [N, K/2]` U8 (packed 2x FP4 E2M1 nibbles),
    /// `block_scales [N, K/16]` F8E4M3 micro-scales, `tensor_scale` F32 global scale.
    NvFp4 {
        qdata: Tensor,
        block_scales: Tensor,
        tensor_scale: f32,
        out_features: usize,
        in_features: usize,
    },
    /// MLX affine INT4: `qweight [N, K/8]` U32 (LSB-first 4-bit weights) + `scales [N, K/group_size]` + `biases [N, K/group_size]`.
    AffineInt4 {
        qweight: Tensor,
        scales: Tensor,
        biases: Tensor,
        group_size: usize,
        out_features: usize,
        in_features: usize,
    },
}

impl QuantizedTensor {
    pub fn scheme(&self) -> QuantScheme {
        match self {
            QuantizedTensor::GgufQ4_0 { .. } => QuantScheme::GgufQ4_0,
            QuantizedTensor::GgufQ4K { .. } => QuantScheme::GgufQ4K,
            QuantizedTensor::GgufQ6K { .. } => QuantScheme::GgufQ6K,
            QuantizedTensor::GgufQ8_0 { .. } => QuantScheme::GgufQ8_0,
            QuantizedTensor::AwqInt4 { .. } => QuantScheme::AwqInt4,
            QuantizedTensor::GptqInt4 { .. } => QuantScheme::GptqInt4,
            QuantizedTensor::Fp8E4M3 { .. } => QuantScheme::Fp8E4M3,
            QuantizedTensor::MxFp4 { .. } => QuantScheme::MxFp4,
            QuantizedTensor::NvFp4 { .. } => QuantScheme::NvFp4,
            QuantizedTensor::AffineInt4 { .. } => QuantScheme::AffineInt4,
        }
    }

    pub fn dims(&self) -> (usize, usize) {
        match self {
            QuantizedTensor::GgufQ4_0 { out_features, in_features, .. }
            | QuantizedTensor::GgufQ4K { out_features, in_features, .. }
            | QuantizedTensor::GgufQ6K { out_features, in_features, .. }
            | QuantizedTensor::GgufQ8_0 { out_features, in_features, .. }
            | QuantizedTensor::AwqInt4 { out_features, in_features, .. }
            | QuantizedTensor::GptqInt4 { out_features, in_features, .. }
            | QuantizedTensor::Fp8E4M3 { out_features, in_features, .. }
            | QuantizedTensor::MxFp4 { out_features, in_features, .. }
            | QuantizedTensor::NvFp4 { out_features, in_features, .. }
            | QuantizedTensor::AffineInt4 { out_features, in_features, .. } => (*out_features, *in_features),
        }
    }

    pub fn device(&self) -> DeviceId {
        match self {
            QuantizedTensor::GgufQ4_0 { data, .. }
            | QuantizedTensor::GgufQ4K { data, .. }
            | QuantizedTensor::GgufQ6K { data, .. }
            | QuantizedTensor::GgufQ8_0 { data, .. } => data.device(),
            QuantizedTensor::AwqInt4 { qweight, .. }
            | QuantizedTensor::GptqInt4 { qweight, .. }
            | QuantizedTensor::AffineInt4 { qweight, .. } => qweight.device(),
            QuantizedTensor::Fp8E4M3 { weight, .. } => weight.device(),
            QuantizedTensor::MxFp4 { blocks, .. } => blocks.device(),
            QuantizedTensor::NvFp4 { qdata, .. } => qdata.device(),
        }
    }

    pub fn size_bytes(&self) -> usize {
        match self {
            QuantizedTensor::GgufQ4_0 { data, .. }
            | QuantizedTensor::GgufQ4K { data, .. }
            | QuantizedTensor::GgufQ6K { data, .. }
            | QuantizedTensor::GgufQ8_0 { data, .. } => data.len_bytes(),
            QuantizedTensor::AwqInt4 { qweight, qzeros, scales, .. } => {
                qweight.size_bytes() + qzeros.size_bytes() + scales.size_bytes()
            }
            QuantizedTensor::GptqInt4 { qweight, qzeros, scales, g_idx, .. } => {
                qweight.size_bytes()
                    + qzeros.size_bytes()
                    + scales.size_bytes()
                    + g_idx.as_ref().map_or(0, |t| t.size_bytes())
            }
            QuantizedTensor::Fp8E4M3 { weight, scale_inv, .. } => {
                weight.size_bytes() + scale_inv.size_bytes()
            }
            QuantizedTensor::MxFp4 { blocks, scales, .. } => {
                blocks.size_bytes() + scales.size_bytes()
            }
            QuantizedTensor::NvFp4 { qdata, block_scales, .. } => {
                qdata.size_bytes() + block_scales.size_bytes()
            }
            QuantizedTensor::AffineInt4 { qweight, scales, biases, .. } => {
                qweight.size_bytes() + scales.size_bytes() + biases.size_bytes()
            }
        }
    }
}
