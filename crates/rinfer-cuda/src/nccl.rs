#[cfg(feature = "nccl")]
mod nccl_impl {
    use crate::context::CudaBuffer;
    use cudarc::driver::CudaStream;
    use cudarc::nccl::{Comm, ReduceOp};
    use rinfer_core::{Communicator, ComputeBackend, DType, Result, RinferError, Shape, Tensor};
    use std::sync::Arc;

    /// Multi-GPU NCCL collective communicator backed by `cudarc::nccl::Comm`.
    pub struct NcclCommunicator {
        comm: Comm,
    }

    unsafe impl Send for NcclCommunicator {}
    unsafe impl Sync for NcclCommunicator {}

    impl NcclCommunicator {
        pub fn from_streams(streams: Vec<Arc<CudaStream>>) -> Result<Vec<Arc<Self>>> {
            let comms = Comm::from_devices(streams)
                .map_err(|e| RinferError::CommError(format!("NCCL init: {e:?}")))?;
            Ok(comms
                .into_iter()
                .map(|comm| Arc::new(Self { comm }))
                .collect())
        }
    }

    impl Communicator for NcclCommunicator {
        fn rank(&self) -> usize {
            self.comm.rank()
        }

        fn world_size(&self) -> usize {
            self.comm.world_size()
        }

        fn all_reduce_sum(&self, backend: &dyn ComputeBackend, tensor: &mut Tensor) -> Result<()> {
            if self.world_size() == 1 {
                return Ok(());
            }
            let stream = self.comm.stream();
            match tensor.dtype {
                DType::F32 => {
                    let count = tensor.numel();
                    let ptr = crate::context::cuda_ptr(tensor)?;
                    let mut view = unsafe {
                        stream.upgrade_device_ptr::<f32>(ptr, count)
                    };
                    self.comm
                        .all_reduce_in_place(&mut view, &ReduceOp::Sum)
                        .map_err(|e| RinferError::CommError(format!("NCCL all_reduce: {e:?}")))?;
                    view.leak();
                    Ok(())
                }
                DType::F16 => {
                    let count = tensor.numel();
                    let ptr = crate::context::cuda_ptr(tensor)?;
                    let mut view = unsafe {
                        stream.upgrade_device_ptr::<half::f16>(ptr, count)
                    };
                    self.comm
                        .all_reduce_in_place(&mut view, &ReduceOp::Sum)
                        .map_err(|e| RinferError::CommError(format!("NCCL all_reduce f16: {e:?}")))?;
                    view.leak();
                    Ok(())
                }
                DType::BF16 => {
                    let count = tensor.numel();
                    let ptr = crate::context::cuda_ptr(tensor)?;
                    let mut view = unsafe {
                        stream.upgrade_device_ptr::<half::bf16>(ptr, count)
                    };
                    self.comm
                        .all_reduce_in_place(&mut view, &ReduceOp::Sum)
                        .map_err(|e| RinferError::CommError(format!("NCCL all_reduce bf16: {e:?}")))?;
                    view.leak();
                    Ok(())
                }
                dt => {
                    let mut f32_t = backend.alloc(tensor.shape, DType::F32)?;
                    backend.cast_dtype(tensor, &mut f32_t)?;
                    self.all_reduce_sum(backend, &mut f32_t)?;
                    backend.cast_dtype(&f32_t, tensor)?;
                    let _ = dt;
                    Ok(())
                }
            }
        }

        fn all_gather(&self, backend: &dyn ComputeBackend, tensor: &Tensor, dim: usize) -> Result<Tensor> {
            if self.world_size() == 1 {
                let mut out = backend.alloc(tensor.shape, tensor.dtype)?;
                backend.copy_tensor(tensor, &mut out)?;
                return Ok(out);
            }
            let rank = tensor.shape.rank();
            if dim >= rank {
                return Err(RinferError::ShapeMismatch(format!(
                    "all_gather dim {dim} out of range for rank {rank}"
                )));
            }
            let w = self.world_size();
            let mut out_dims = tensor.shape.as_slice().to_vec();
            out_dims[dim] *= w;
            let n_bytes = tensor.size_bytes();

            if dim == 0 {
                let out = backend.alloc(Shape::new(&out_dims)?, tensor.dtype)?;
                let stream = self.comm.stream();
                let s_ptr = crate::context::cuda_ptr(tensor)?;
                let r_ptr = crate::context::cuda_ptr(&out)?;
                let s_view = unsafe { stream.upgrade_device_ptr::<u8>(s_ptr, n_bytes) };
                let mut r_view =
                    unsafe { stream.upgrade_device_ptr::<u8>(r_ptr, n_bytes * w) };
                self.comm
                    .all_gather(&s_view, &mut r_view)
                    .map_err(|e| RinferError::CommError(format!("NCCL all_gather: {e:?}")))?;
                s_view.leak();
                r_view.leak();
                let _ = CudaBuffer::alloc;
                return Ok(out);
            }

            // General dim > 0: all_gather flat [W * n_bytes], then transpose-repack [W, outer, inner] -> [outer, W, inner]
            let staging = backend.alloc(Shape::new(&[w * n_bytes])?, DType::U8)?;
            {
                let stream = self.comm.stream();
                let s_ptr = crate::context::cuda_ptr(tensor)?;
                let r_ptr = crate::context::cuda_ptr(&staging)?;
                let s_view = unsafe { stream.upgrade_device_ptr::<u8>(s_ptr, n_bytes) };
                let mut r_view = unsafe { stream.upgrade_device_ptr::<u8>(r_ptr, n_bytes * w) };
                self.comm
                    .all_gather(&s_view, &mut r_view)
                    .map_err(|e| RinferError::CommError(format!("NCCL all_gather(dim={dim}): {e:?}")))?;
                s_view.leak();
                r_view.leak();
            }
            let raw = backend.copy_to_host(&staging)?;
            let outer: usize = tensor.shape.as_slice()[..dim].iter().product();
            let inner_bytes = n_bytes / outer.max(1);
            let mut repacked = vec![0u8; n_bytes * w];
            for o in 0..outer {
                for r in 0..w {
                    let src_off = r * n_bytes + o * inner_bytes;
                    let dst_off = (o * w + r) * inner_bytes;
                    repacked[dst_off..dst_off + inner_bytes]
                        .copy_from_slice(&raw[src_off..src_off + inner_bytes]);
                }
            }
            backend.from_host_bytes(&repacked, Shape::new(&out_dims)?, tensor.dtype)
        }

        fn broadcast(&self, _backend: &dyn ComputeBackend, tensor: &mut Tensor, root: usize) -> Result<()> {
            if self.world_size() == 1 {
                return Ok(());
            }
            let stream = self.comm.stream();
            let ptr = crate::context::cuda_ptr(tensor)?;
            let mut view = unsafe { stream.upgrade_device_ptr::<u8>(ptr, tensor.size_bytes()) };
            self.comm
                .broadcast_in_place(&mut view, root as i32)
                .map_err(|e| RinferError::CommError(format!("NCCL broadcast: {e:?}")))?;
            view.leak();
            Ok(())
        }

        fn send(&self, _backend: &dyn ComputeBackend, tensor: &Tensor, dst: usize) -> Result<()> {
            let stream = self.comm.stream();
            let ptr = crate::context::cuda_ptr(tensor)?;
            let view = unsafe { stream.upgrade_device_ptr::<u8>(ptr, tensor.size_bytes()) };
            self.comm
                .send(&view, dst as i32)
                .map_err(|e| RinferError::CommError(format!("NCCL send: {e:?}")))?;
            view.leak();
            Ok(())
        }

        fn recv(&self, _backend: &dyn ComputeBackend, tensor: &mut Tensor, src: usize) -> Result<()> {
            let stream = self.comm.stream();
            let ptr = crate::context::cuda_ptr(tensor)?;
            let mut view = unsafe { stream.upgrade_device_ptr::<u8>(ptr, tensor.size_bytes()) };
            self.comm
                .recv(&mut view, src as i32)
                .map_err(|e| RinferError::CommError(format!("NCCL recv: {e:?}")))?;
            view.leak();
            Ok(())
        }
    }
}

#[cfg(feature = "nccl")]
pub use nccl_impl::NcclCommunicator;
