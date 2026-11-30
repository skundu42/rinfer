use crate::backend::ComputeBackend;
use crate::device::Tensor;
use crate::dtype::{read_f32_elem, write_f32_elem};
use crate::error::{Result, RinferError};
use crate::shape::Shape;
use crossbeam_channel::{bounded, Receiver, Sender};
use std::sync::{Arc, Barrier};

/// Collective communication interface for multi-GPU Tensor & Pipeline Parallelism.
pub trait Communicator: Send + Sync {
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;

    /// In-place AllReduce (sum) across all ranks in this communicator group.
    fn all_reduce_sum(&self, backend: &dyn ComputeBackend, tensor: &mut Tensor) -> Result<()>;

    /// AllGather along `dim`, returning a tensor with `dim` scaled by `world_size`.
    fn all_gather(&self, backend: &dyn ComputeBackend, tensor: &Tensor, dim: usize) -> Result<Tensor>;

    /// Broadcasts `tensor` from `root` rank to all other ranks.
    fn broadcast(&self, backend: &dyn ComputeBackend, tensor: &mut Tensor, root: usize) -> Result<()>;

    /// Point-to-point send from this rank to `dst`.
    fn send(&self, backend: &dyn ComputeBackend, tensor: &Tensor, dst: usize) -> Result<()>;

    /// Point-to-point receive on this rank from `src` into pre-allocated `tensor`.
    fn recv(&self, backend: &dyn ComputeBackend, tensor: &mut Tensor, src: usize) -> Result<()>;
}

/// Zero-overhead single-device communicator (no-op on all collectives).
#[derive(Debug, Default)]
pub struct SingleDeviceComm;

impl Communicator for SingleDeviceComm {
    #[inline]
    fn rank(&self) -> usize {
        0
    }

    #[inline]
    fn world_size(&self) -> usize {
        1
    }

    #[inline]
    fn all_reduce_sum(&self, _backend: &dyn ComputeBackend, _tensor: &mut Tensor) -> Result<()> {
        Ok(())
    }

    fn all_gather(&self, backend: &dyn ComputeBackend, tensor: &Tensor, _dim: usize) -> Result<Tensor> {
        let mut out = backend.alloc(tensor.shape, tensor.dtype)?;
        backend.copy_tensor(tensor, &mut out)?;
        Ok(out)
    }

    #[inline]
    fn broadcast(&self, _backend: &dyn ComputeBackend, _tensor: &mut Tensor, _root: usize) -> Result<()> {
        Ok(())
    }

    fn send(&self, _backend: &dyn ComputeBackend, _tensor: &Tensor, _dst: usize) -> Result<()> {
        Err(RinferError::CommError("SingleDeviceComm cannot send".into()))
    }

    fn recv(&self, _backend: &dyn ComputeBackend, _tensor: &mut Tensor, _src: usize) -> Result<()> {
        Err(RinferError::CommError("SingleDeviceComm cannot recv".into()))
    }
}

/// In-process multi-thread collective communicator using crossbeam channels + barrier.
/// Enables deterministic TP/PP testing on CPU or virtual multi-device Metal runs.
pub struct LocalChannelComm {
    rank: usize,
    world_size: usize,
    /// `[src][dst]` pairwise channels.
    senders: Vec<Vec<Sender<Vec<u8>>>>,
    receivers: Vec<Vec<Receiver<Vec<u8>>>>,
    barrier: Arc<Barrier>,
}

impl LocalChannelComm {
    /// Creates a connected group of `world_size` virtual ranks.
    pub fn new_world(world_size: usize) -> Vec<Arc<Self>> {
        assert!(world_size >= 1, "world_size must be >= 1");
        let mut senders = vec![Vec::with_capacity(world_size); world_size];
        let mut receivers = vec![Vec::with_capacity(world_size); world_size];
        for s in 0..world_size {
            for _d in 0..world_size {
                let (tx, rx) = bounded(16);
                senders[s].push(tx);
                receivers[s].push(rx);
            }
        }
        let barrier = Arc::new(Barrier::new(world_size));
        (0..world_size)
            .map(|r| {
                Arc::new(Self {
                    rank: r,
                    world_size,
                    senders: senders.clone(),
                    receivers: receivers.clone(),
                    barrier: Arc::clone(&barrier),
                })
            })
            .collect()
    }
}

impl Communicator for LocalChannelComm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn all_reduce_sum(&self, backend: &dyn ComputeBackend, tensor: &mut Tensor) -> Result<()> {
        if self.world_size == 1 {
            return Ok(());
        }
        backend.end_step_and_sync()?;
        let local_bytes = backend.copy_to_host(tensor)?;
        let numel = tensor.numel();
        let dtype = tensor.dtype;

        // Send local bytes to every peer
        for dst in 0..self.world_size {
            if dst != self.rank {
                self.senders[self.rank][dst]
                    .send(local_bytes.clone())
                    .map_err(|e| RinferError::CommError(e.to_string()))?;
            }
        }

        let mut acc = vec![0.0f32; numel];
        for i in 0..numel {
            acc[i] = read_f32_elem(&local_bytes, i, dtype);
        }
        for src in 0..self.world_size {
            if src != self.rank {
                let peer = self.receivers[src][self.rank]
                    .recv()
                    .map_err(|e| RinferError::CommError(e.to_string()))?;
                if peer.len() != local_bytes.len() {
                    return Err(RinferError::CommError("all_reduce byte length mismatch".into()));
                }
                for i in 0..numel {
                    acc[i] += read_f32_elem(&peer, i, dtype);
                }
            }
        }

        let mut out_bytes = vec![0u8; local_bytes.len()];
        for i in 0..numel {
            write_f32_elem(&mut out_bytes, i, dtype, acc[i]);
        }
        let updated = backend.from_host_bytes(&out_bytes, tensor.shape, dtype)?;
        backend.copy_tensor(&updated, tensor)?;
        self.barrier.wait();
        backend.begin_step()?;
        Ok(())
    }

    fn all_gather(&self, backend: &dyn ComputeBackend, tensor: &Tensor, dim: usize) -> Result<Tensor> {
        if self.world_size == 1 {
            let mut out = backend.alloc(tensor.shape, tensor.dtype)?;
            backend.copy_tensor(tensor, &mut out)?;
            return Ok(out);
        }
        if dim != 0 && dim >= tensor.shape.rank() {
            return Err(RinferError::ShapeMismatch(format!(
                "all_gather dim {dim} out of bounds for {}",
                tensor.shape
            )));
        }
        backend.end_step_and_sync()?;
        let local_bytes = backend.copy_to_host(tensor)?;
        for dst in 0..self.world_size {
            if dst != self.rank {
                self.senders[self.rank][dst]
                    .send(local_bytes.clone())
                    .map_err(|e| RinferError::CommError(e.to_string()))?;
            }
        }
        let mut shards: Vec<Vec<u8>> = Vec::with_capacity(self.world_size);
        for src in 0..self.world_size {
            if src == self.rank {
                shards.push(local_bytes.clone());
            } else {
                let peer = self.receivers[src][self.rank]
                    .recv()
                    .map_err(|e| RinferError::CommError(e.to_string()))?;
                shards.push(peer);
            }
        }
        self.barrier.wait();

        let mut out_dims = tensor.shape.as_slice().to_vec();
        let shard_dim = out_dims[dim];
        out_dims[dim] *= self.world_size;
        let out_shape = Shape::new(&out_dims)?;
        let elem_bytes = tensor.dtype.size_bytes();
        let outer: usize = out_dims[..dim].iter().product();
        let inner: usize = out_dims[dim + 1..].iter().product();
        let chunk_bytes = shard_dim * inner * elem_bytes;
        let mut combined = vec![0u8; out_shape.numel() * elem_bytes];

        for o in 0..outer {
            for (r, shard) in shards.iter().enumerate() {
                let src_off = o * chunk_bytes;
                let dst_off = (o * self.world_size + r) * chunk_bytes;
                combined[dst_off..dst_off + chunk_bytes]
                    .copy_from_slice(&shard[src_off..src_off + chunk_bytes]);
            }
        }
        let out = backend.from_host_bytes(&combined, out_shape, tensor.dtype)?;
        backend.begin_step()?;
        Ok(out)
    }

    fn broadcast(&self, backend: &dyn ComputeBackend, tensor: &mut Tensor, root: usize) -> Result<()> {
        if self.world_size == 1 {
            return Ok(());
        }
        backend.end_step_and_sync()?;
        if self.rank == root {
            let bytes = backend.copy_to_host(tensor)?;
            for dst in 0..self.world_size {
                if dst != root {
                    self.senders[root][dst]
                        .send(bytes.clone())
                        .map_err(|e| RinferError::CommError(e.to_string()))?;
                }
            }
        } else {
            let bytes = self.receivers[root][self.rank]
                .recv()
                .map_err(|e| RinferError::CommError(e.to_string()))?;
            let tmp = backend.from_host_bytes(&bytes, tensor.shape, tensor.dtype)?;
            backend.copy_tensor(&tmp, tensor)?;
        }
        self.barrier.wait();
        backend.begin_step()?;
        Ok(())
    }

    fn send(&self, backend: &dyn ComputeBackend, tensor: &Tensor, dst: usize) -> Result<()> {
        backend.end_step_and_sync()?;
        let bytes = backend.copy_to_host(tensor)?;
        self.senders[self.rank][dst]
            .send(bytes)
            .map_err(|e| RinferError::CommError(e.to_string()))?;
        backend.begin_step()?;
        Ok(())
    }

    fn recv(&self, backend: &dyn ComputeBackend, tensor: &mut Tensor, src: usize) -> Result<()> {
        backend.end_step_and_sync()?;
        let bytes = self.receivers[src][self.rank]
            .recv()
            .map_err(|e| RinferError::CommError(e.to_string()))?;
        let tmp = backend.from_host_bytes(&bytes, tensor.shape, tensor.dtype)?;
        backend.copy_tensor(&tmp, tensor)?;
        backend.begin_step()?;
        Ok(())
    }
}
