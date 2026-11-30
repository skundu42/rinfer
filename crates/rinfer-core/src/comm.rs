use crate::backend::ComputeBackend;
use crate::device::Tensor;
use crate::dtype::{read_f32_elem, write_f32_elem, DType};
use crate::error::{Result, RinferError};
use crate::shape::Shape;
use crossbeam_channel::{bounded, Receiver, Sender};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Barrier, Mutex};

/// Collective communication interface for multi-GPU / multi-node TP, PP, and EP.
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

    /// All-to-All exchange splitting `send_buf` evenly across `world_size` ranks into `recv_buf`.
    fn all_to_all(&self, backend: &dyn ComputeBackend, send_buf: &Tensor, recv_buf: &mut Tensor) -> Result<()>;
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

    fn all_to_all(&self, backend: &dyn ComputeBackend, send_buf: &Tensor, recv_buf: &mut Tensor) -> Result<()> {
        backend.copy_tensor(send_buf, recv_buf)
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

    fn all_to_all(&self, backend: &dyn ComputeBackend, send_buf: &Tensor, recv_buf: &mut Tensor) -> Result<()> {
        if self.world_size == 1 {
            return backend.copy_tensor(send_buf, recv_buf);
        }
        backend.end_step_and_sync()?;
        let local_bytes = backend.copy_to_host(send_buf)?;
        let chunk = local_bytes.len() / self.world_size;
        for dst in 0..self.world_size {
            if dst != self.rank {
                self.senders[self.rank][dst]
                    .send(local_bytes[dst * chunk..(dst + 1) * chunk].to_vec())
                    .map_err(|e| RinferError::CommError(e.to_string()))?;
            }
        }
        let mut out = vec![0u8; local_bytes.len()];
        out[self.rank * chunk..(self.rank + 1) * chunk]
            .copy_from_slice(&local_bytes[self.rank * chunk..(self.rank + 1) * chunk]);
        for src in 0..self.world_size {
            if src != self.rank {
                let peer = self.receivers[src][self.rank]
                    .recv()
                    .map_err(|e| RinferError::CommError(e.to_string()))?;
                out[src * chunk..(src + 1) * chunk].copy_from_slice(&peer);
            }
        }
        self.barrier.wait();
        let tmp = backend.from_host_bytes(&out, recv_buf.shape, recv_buf.dtype)?;
        backend.copy_tensor(&tmp, recv_buf)?;
        backend.begin_step()?;
        Ok(())
    }
}

fn sum_host_slices(shards: &[Vec<u8>], numel: usize, dt: DType) -> Vec<u8> {
    let mut acc = vec![0.0f32; numel];
    for shard in shards {
        for i in 0..numel {
            acc[i] += read_f32_elem(shard, i, dt);
        }
    }
    let mut out = vec![0u8; numel * dt.size_bytes()];
    for (i, &v) in acc.iter().enumerate() {
        write_f32_elem(&mut out, i, dt, v);
    }
    out
}

fn tcp_send_frame(stream: &mut TcpStream, payload: &[u8]) -> Result<()> {
    let len_b = (payload.len() as u64).to_le_bytes();
    stream
        .write_all(&len_b)
        .map_err(|e| RinferError::CommError(format!("tcp write len: {e}")))?;
    if !payload.is_empty() {
        stream
            .write_all(payload)
            .map_err(|e| RinferError::CommError(format!("tcp write payload: {e}")))?;
    }
    Ok(())
}

fn tcp_recv_frame(stream: &mut TcpStream) -> Result<Vec<u8>> {
    let mut len_b = [0u8; 8];
    stream
        .read_exact(&mut len_b)
        .map_err(|e| RinferError::CommError(format!("tcp read len: {e}")))?;
    let len = u64::from_le_bytes(len_b) as usize;
    let mut buf = vec![0u8; len];
    if len > 0 {
        stream
            .read_exact(&mut buf)
            .map_err(|e| RinferError::CommError(format!("tcp read payload: {e}")))?;
    }
    Ok(buf)
}

/// Full-mesh TCP collective communicator for multi-node / multi-process distributed inference.
pub struct TcpCommunicator {
    rank: usize,
    world_size: usize,
    writers: Vec<Option<Mutex<TcpStream>>>,
    readers: Vec<Option<Mutex<TcpStream>>>,
}

impl TcpCommunicator {
    /// Connects `rank` of `world_size` to `master_addr` (where rank 0 listens),
    /// exchanges peer addresses, and establishes a full-mesh TCP topology.
    pub fn connect_cluster(rank: usize, world_size: usize, master_addr: &str) -> Result<Self> {
        if world_size <= 1 {
            return Ok(Self {
                rank: 0,
                world_size: 1,
                writers: vec![None],
                readers: vec![None],
            });
        }
        let bind_ip = master_addr
            .split(':')
            .next()
            .filter(|ip| !ip.is_empty() && *ip != "localhost")
            .unwrap_or("127.0.0.1");
        let p2p_listener = TcpListener::bind(format!("{bind_ip}:0"))
            .or_else(|_| TcpListener::bind("0.0.0.0:0"))
            .map_err(|e| RinferError::CommError(format!("bind p2p listener: {e}")))?;
        let p2p_port = p2p_listener
            .local_addr()
            .map_err(|e| RinferError::CommError(e.to_string()))?
            .port();

        let peer_addrs: Vec<String> = if rank == 0 {
            let master_listener = TcpListener::bind(master_addr)
                .map_err(|e| RinferError::CommError(format!("bind master {master_addr}: {e}")))?;
            let mut addrs = vec![String::new(); world_size];
            addrs[0] = format!("{bind_ip}:{p2p_port}");
            let mut ctrl_streams = Vec::with_capacity(world_size - 1);
            for _ in 1..world_size {
                let (mut s, peer) = master_listener
                    .accept()
                    .map_err(|e| RinferError::CommError(e.to_string()))?;
                let mut hdr = [0u8; 6]; // [u32 rank_le, u16 port_le]
                s.read_exact(&mut hdr)
                    .map_err(|e| RinferError::CommError(e.to_string()))?;
                let r = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
                let port = u16::from_le_bytes([hdr[4], hdr[5]]);
                if r == 0 || r >= world_size {
                    return Err(RinferError::CommError(format!("invalid peer rank {r}")));
                }
                addrs[r] = format!("{}:{port}", peer.ip());
                ctrl_streams.push(s);
            }
            let encoded = addrs.join(",");
            for mut s in ctrl_streams {
                tcp_send_frame(&mut s, encoded.as_bytes())?;
            }
            addrs
        } else {
            let mut s = None;
            for _ in 0..100 {
                match TcpStream::connect(master_addr) {
                    Ok(st) => {
                        s = Some(st);
                        break;
                    }
                    Err(_) => std::thread::sleep(std::time::Duration::from_millis(20)),
                }
            }
            let mut s = s.ok_or_else(|| {
                RinferError::CommError(format!("timed out connecting to master {master_addr}"))
            })?;
            let mut hdr = [0u8; 6];
            hdr[..4].copy_from_slice(&(rank as u32).to_le_bytes());
            hdr[4..6].copy_from_slice(&p2p_port.to_le_bytes());
            s.write_all(&hdr)
                .map_err(|e| RinferError::CommError(e.to_string()))?;
            let raw = tcp_recv_frame(&mut s)?;
            let decoded = String::from_utf8(raw)
                .map_err(|e| RinferError::CommError(format!("utf8 peer map: {e}")))?;
            decoded.split(',').map(|x| x.to_string()).collect()
        };

        // Full-mesh connect: for every pair (a < b), a connects to b and sends its rank.
        let mut streams: Vec<Option<TcpStream>> = (0..world_size).map(|_| None).collect();
        let expected_accepts = rank;
        let accept_handle = std::thread::spawn(move || -> Result<Vec<(usize, TcpStream)>> {
            let mut out = Vec::with_capacity(expected_accepts);
            for _ in 0..expected_accepts {
                let (mut st, _) = p2p_listener
                    .accept()
                    .map_err(|e| RinferError::CommError(e.to_string()))?;
                let _ = st.set_nodelay(true);
                let mut rbuf = [0u8; 4];
                st.read_exact(&mut rbuf)
                    .map_err(|e| RinferError::CommError(e.to_string()))?;
                let peer_rank = u32::from_le_bytes(rbuf) as usize;
                out.push((peer_rank, st));
            }
            Ok(out)
        });

        for dst in (rank + 1)..world_size {
            let mut st = TcpStream::connect(&peer_addrs[dst])
                .map_err(|e| RinferError::CommError(format!("connect peer {dst}: {e}")))?;
            let _ = st.set_nodelay(true);
            st.write_all(&(rank as u32).to_le_bytes())
                .map_err(|e| RinferError::CommError(e.to_string()))?;
            streams[dst] = Some(st);
        }

        let accepted = accept_handle
            .join()
            .map_err(|_| RinferError::CommError("p2p accept thread panicked".into()))??;
        for (src, st) in accepted {
            streams[src] = Some(st);
        }

        let mut writers = Vec::with_capacity(world_size);
        let mut readers = Vec::with_capacity(world_size);
        for st_opt in streams {
            if let Some(st) = st_opt {
                let r_st = st
                    .try_clone()
                    .map_err(|e| RinferError::CommError(e.to_string()))?;
                writers.push(Some(Mutex::new(st)));
                readers.push(Some(Mutex::new(r_st)));
            } else {
                writers.push(None);
                readers.push(None);
            }
        }
        Ok(Self {
            rank,
            world_size,
            writers,
            readers,
        })
    }

    /// Spawns `world_size` local loopback `TcpCommunicator` instances for testing or single-host multi-process orchestration.
    pub fn new_local_world(world_size: usize) -> Result<Vec<Arc<Self>>> {
        let probe = TcpListener::bind("127.0.0.1:0")
            .map_err(|e| RinferError::CommError(e.to_string()))?;
        let port = probe
            .local_addr()
            .map_err(|e| RinferError::CommError(e.to_string()))?
            .port();
        drop(probe);
        let master = format!("127.0.0.1:{port}");
        let mut handles = Vec::with_capacity(world_size);
        for r in 0..world_size {
            let m = master.clone();
            handles.push(std::thread::spawn(move || {
                Self::connect_cluster(r, world_size, &m).map(Arc::new)
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| RinferError::CommError("tcp world thread panicked".into()))?
            })
            .collect()
    }

    fn send_bytes(&self, dst: usize, payload: &[u8]) -> Result<()> {
        let mtx = self.writers[dst]
            .as_ref()
            .ok_or_else(|| RinferError::CommError(format!("missing tcp writer for {dst}")))?;
        let mut guard = mtx
            .lock()
            .map_err(|_| RinferError::CommError("tcp writer poisoned".into()))?;
        tcp_send_frame(&mut guard, payload)
    }

    fn recv_bytes(&self, src: usize) -> Result<Vec<u8>> {
        let mtx = self.readers[src]
            .as_ref()
            .ok_or_else(|| RinferError::CommError(format!("missing tcp reader for {src}")))?;
        let mut guard = mtx
            .lock()
            .map_err(|_| RinferError::CommError("tcp reader poisoned".into()))?;
        tcp_recv_frame(&mut guard)
    }
}

impl Communicator for TcpCommunicator {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn all_reduce_sum(&self, backend: &dyn ComputeBackend, tensor: &mut Tensor) -> Result<()> {
        if self.world_size <= 1 || tensor.numel() == 0 {
            return Ok(());
        }
        backend.end_step_and_sync()?;
        let local_bytes = backend.copy_to_host(tensor)?;
        for dst in 0..self.world_size {
            if dst != self.rank {
                self.send_bytes(dst, &local_bytes)?;
            }
        }
        let mut shards = Vec::with_capacity(self.world_size);
        for src in 0..self.world_size {
            if src == self.rank {
                shards.push(local_bytes.clone());
            } else {
                shards.push(self.recv_bytes(src)?);
            }
        }
        let out_bytes = sum_host_slices(&shards, tensor.numel(), tensor.dtype);
        let updated = backend.from_host_bytes(&out_bytes, tensor.shape, tensor.dtype)?;
        backend.copy_tensor(&updated, tensor)?;
        backend.begin_step()?;
        Ok(())
    }

    fn all_gather(&self, backend: &dyn ComputeBackend, tensor: &Tensor, dim: usize) -> Result<Tensor> {
        if self.world_size <= 1 {
            let mut out = backend.alloc(tensor.shape, tensor.dtype)?;
            backend.copy_tensor(tensor, &mut out)?;
            return Ok(out);
        }
        backend.end_step_and_sync()?;
        let local_bytes = backend.copy_to_host(tensor)?;
        for dst in 0..self.world_size {
            if dst != self.rank {
                self.send_bytes(dst, &local_bytes)?;
            }
        }
        let mut shards = Vec::with_capacity(self.world_size);
        for src in 0..self.world_size {
            if src == self.rank {
                shards.push(local_bytes.clone());
            } else {
                shards.push(self.recv_bytes(src)?);
            }
        }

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
        if self.world_size <= 1 {
            return Ok(());
        }
        backend.end_step_and_sync()?;
        if self.rank == root {
            let bytes = backend.copy_to_host(tensor)?;
            for dst in 0..self.world_size {
                if dst != root {
                    self.send_bytes(dst, &bytes)?;
                }
            }
        } else {
            let bytes = self.recv_bytes(root)?;
            let tmp = backend.from_host_bytes(&bytes, tensor.shape, tensor.dtype)?;
            backend.copy_tensor(&tmp, tensor)?;
        }
        backend.begin_step()?;
        Ok(())
    }

    fn send(&self, backend: &dyn ComputeBackend, tensor: &Tensor, dst: usize) -> Result<()> {
        backend.end_step_and_sync()?;
        let bytes = backend.copy_to_host(tensor)?;
        self.send_bytes(dst, &bytes)?;
        backend.begin_step()?;
        Ok(())
    }

    fn recv(&self, backend: &dyn ComputeBackend, tensor: &mut Tensor, src: usize) -> Result<()> {
        backend.end_step_and_sync()?;
        let bytes = self.recv_bytes(src)?;
        let tmp = backend.from_host_bytes(&bytes, tensor.shape, tensor.dtype)?;
        backend.copy_tensor(&tmp, tensor)?;
        backend.begin_step()?;
        Ok(())
    }

    fn all_to_all(&self, backend: &dyn ComputeBackend, send_buf: &Tensor, recv_buf: &mut Tensor) -> Result<()> {
        if self.world_size <= 1 {
            return backend.copy_tensor(send_buf, recv_buf);
        }
        backend.end_step_and_sync()?;
        let local_bytes = backend.copy_to_host(send_buf)?;
        let chunk = local_bytes.len() / self.world_size;
        for dst in 0..self.world_size {
            if dst != self.rank {
                self.send_bytes(dst, &local_bytes[dst * chunk..(dst + 1) * chunk])?;
            }
        }
        let mut out = vec![0u8; local_bytes.len()];
        out[self.rank * chunk..(self.rank + 1) * chunk]
            .copy_from_slice(&local_bytes[self.rank * chunk..(self.rank + 1) * chunk]);
        for src in 0..self.world_size {
            if src != self.rank {
                let peer = self.recv_bytes(src)?;
                out[src * chunk..(src + 1) * chunk].copy_from_slice(&peer);
            }
        }
        let tmp = backend.from_host_bytes(&out, recv_buf.shape, recv_buf.dtype)?;
        backend.copy_tensor(&tmp, recv_buf)?;
        backend.begin_step()?;
        Ok(())
    }
}
