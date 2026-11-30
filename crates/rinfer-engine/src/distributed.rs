use crossbeam_channel::{bounded, Receiver, Sender};
use rinfer_core::{
    Communicator, ComputeBackend, DType, DeviceId, LocalChannelComm, Result, RinferError,
    SingleDeviceComm, Tensor,
};
use rinfer_cpu::CpuBackend;
use rinfer_formats::WeightSource;
use rinfer_kv::{KvBlockPool, DEFAULT_BLOCK_SIZE};
use rinfer_metal::MetalBackend;
use rinfer_models::{DecoderTransformer, ForwardBatch, ModelConfig, TextModel};
use std::sync::Arc;
use std::thread::JoinHandle;

#[derive(Debug, Clone)]
pub struct ParallelConfig {
    pub tp_size: usize,
    pub pp_size: usize,
    pub devices: Vec<DeviceId>,
}

impl Default for ParallelConfig {
    fn default() -> Self {
        Self {
            tp_size: 1,
            pp_size: 1,
            devices: vec![DeviceId::Cpu],
        }
    }
}

pub fn make_backend(device: DeviceId) -> Result<Arc<dyn ComputeBackend>> {
    match device {
        DeviceId::Cpu => Ok(Arc::new(CpuBackend::new())),
        DeviceId::Metal(id) => Ok(Arc::new(MetalBackend::new(id)?)),
        DeviceId::Cuda(id) => {
            #[cfg(feature = "cuda")]
            {
                Ok(Arc::new(rinfer_cuda::CudaBackend::new(id)?))
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = id;
                Err(RinferError::Unsupported(
                    "CUDA backend requires building with `--features cuda`".into(),
                ))
            }
        }
    }
}

/// Abstracts single-GPU vs TP×PP multi-GPU model execution for the scheduler.
pub trait ModelExecutor: Send {
    fn config(&self) -> &ModelConfig;
    fn primary_backend(&self) -> &Arc<dyn ComputeBackend>;
    fn kv_pool(&self) -> &KvBlockPool;
    fn kv_pool_mut(&mut self) -> &mut KvBlockPool;
    fn forward_batch(&mut self, batch: &ForwardBatch) -> Result<Vec<f32>>;

    /// Greedy-fast forward pass returning `argmax` token IDs per output row directly from device.
    fn forward_batch_greedy(&mut self, batch: &ForwardBatch) -> Result<Vec<u32>> {
        let vocab = self.config().vocab_size;
        let logits = self.forward_batch(batch)?;
        let rows = batch.last_token_indices.len();
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let row = &logits[r * vocab..(r + 1) * vocab];
            let mut best_id = 0u32;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_id = i as u32;
                }
            }
            out.push(best_id);
        }
        Ok(out)
    }

    fn embed_tokens_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>>;
}

pub struct SingleDeviceExecutor {
    pub model: DecoderTransformer,
    pub backend: Arc<dyn ComputeBackend>,
    pub kv_pool: KvBlockPool,
}

impl SingleDeviceExecutor {
    pub fn new(
        config: ModelConfig,
        source: &WeightSource,
        device: DeviceId,
        kv_dtype: DType,
        gpu_mem_util: f32,
        max_kv_blocks: Option<usize>,
    ) -> Result<Self> {
        let backend = make_backend(device)?;
        let comm = Arc::new(SingleDeviceComm);
        let model = DecoderTransformer::load(
            config.clone(),
            source,
            Arc::clone(&backend),
            Arc::clone(&comm) as _,
            comm,
        )?;
        let num_blocks = KvBlockPool::estimate_num_blocks(
            backend.as_ref(),
            model.num_local_layers(),
            model.num_local_kv_heads(),
            DEFAULT_BLOCK_SIZE,
            config.head_dim,
            kv_dtype,
            gpu_mem_util,
            max_kv_blocks,
        );
        let kv_pool = KvBlockPool::allocate(
            backend.as_ref(),
            model.num_local_layers(),
            num_blocks,
            model.num_local_kv_heads(),
            DEFAULT_BLOCK_SIZE,
            config.head_dim,
            kv_dtype,
        )?;
        Ok(Self {
            model,
            backend,
            kv_pool,
        })
    }
}

impl ModelExecutor for SingleDeviceExecutor {
    fn config(&self) -> &ModelConfig {
        self.model.config()
    }
    fn primary_backend(&self) -> &Arc<dyn ComputeBackend> {
        &self.backend
    }
    fn kv_pool(&self) -> &KvBlockPool {
        &self.kv_pool
    }
    fn kv_pool_mut(&mut self) -> &mut KvBlockPool {
        &mut self.kv_pool
    }
    fn forward_batch(&mut self, batch: &ForwardBatch) -> Result<Vec<f32>> {
        let logits_t: Tensor = self.model.forward(batch, &mut self.kv_pool)?;
        let bytes = self.backend.copy_to_host(&logits_t)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }
    fn forward_batch_greedy(&mut self, batch: &ForwardBatch) -> Result<Vec<u32>> {
        self.model.forward_greedy(batch, &mut self.kv_pool)
    }
    fn embed_tokens_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.model.embed_tokens_f32(token_ids)
    }
}

enum WorkerCmd {
    Forward(ForwardBatch),
    EmbedTokens(Vec<u32>, Sender<Result<Vec<f32>>>),
    Shutdown,
}

/// SPMD Multi-GPU Executor running `tp_size * pp_size` worker threads in lockstep
/// over 2D `(tp_comm, pp_comm)` collective groups.
pub struct MultiDeviceExecutor {
    config: ModelConfig,
    primary_backend: Arc<dyn ComputeBackend>,
    /// Mirror KV pool reference metadata on coordinator (rank 0 uses primary_backend).
    dummy_kv_pool: KvBlockPool,
    cmd_txs: Vec<Sender<WorkerCmd>>,
    res_rxs: Vec<Receiver<Result<Option<Vec<f32>>>>>,
    handles: Vec<JoinHandle<()>>,
}

impl MultiDeviceExecutor {
    pub fn from_models(
        workers: Vec<(
            DecoderTransformer,
            Arc<dyn ComputeBackend>,
            KvBlockPool,
        )>,
    ) -> Result<Self> {
        if workers.is_empty() {
            return Err(RinferError::InvalidArgument("0 workers".into()));
        }
        let config = workers[0].0.config().clone();
        let primary_backend = Arc::clone(&workers[0].1);
        let dummy_kv_pool = KvBlockPool::allocate(
            primary_backend.as_ref(),
            1,
            workers[0].2.num_blocks,
            1,
            workers[0].2.block_size,
            1,
            DType::U8,
        )?;

        let mut cmd_txs = Vec::with_capacity(workers.len());
        let mut res_rxs = Vec::with_capacity(workers.len());
        let mut handles = Vec::with_capacity(workers.len());

        for (rank_idx, (model, backend, mut kv_pool)) in workers.into_iter().enumerate() {
            let (cmd_tx, cmd_rx) = bounded::<WorkerCmd>(4);
            let (res_tx, res_rx) = bounded::<Result<Option<Vec<f32>>>>(4);
            let is_last_stage_tp0 =
                model.pp_comm.rank() + 1 == model.pp_comm.world_size() && model.tp_comm.rank() == 0;
            let handle = std::thread::Builder::new()
                .name(format!("rinfer-worker-{rank_idx}"))
                .spawn(move || {
                    while let Ok(cmd) = cmd_rx.recv() {
                        match cmd {
                            WorkerCmd::Forward(batch) => {
                                let res = model.forward(&batch, &mut kv_pool).and_then(|t| {
                                    if is_last_stage_tp0 {
                                        let bytes = backend.copy_to_host(&t)?;
                                        Ok(Some(bytemuck::cast_slice(&bytes).to_vec()))
                                    } else {
                                        Ok(None)
                                    }
                                });
                                let _ = res_tx.send(res);
                            }
                            WorkerCmd::EmbedTokens(ids, reply) => {
                                let _ = reply.send(model.embed_tokens_f32(&ids));
                            }
                            WorkerCmd::Shutdown => break,
                        }
                    }
                })
                .map_err(|e| RinferError::BackendError(format!("spawn worker: {e}")))?;
            cmd_txs.push(cmd_tx);
            res_rxs.push(res_rx);
            handles.push(handle);
        }

        Ok(Self {
            config,
            primary_backend,
            dummy_kv_pool,
            cmd_txs,
            res_rxs,
            handles,
        })
    }

    pub fn load_from_source(
        config: ModelConfig,
        source: &WeightSource,
        parallel: &ParallelConfig,
        kv_dtype: DType,
        gpu_mem_util: f32,
        max_kv_blocks: Option<usize>,
    ) -> Result<Self> {
        let world = parallel.tp_size * parallel.pp_size;
        let mut devices = parallel.devices.clone();
        if devices.len() == 1 && world > 1 {
            // Virtual multi-GPU on the same device (CPU or Metal) if user specified --tp > 1 on 1 device
            let d0 = devices[0];
            devices = vec![d0; world];
        } else if devices.len() != world {
            return Err(RinferError::ConfigError(format!(
                "parallel world size {world} != devices len {}",
                devices.len()
            )));
        }

        // Build backends
        let mut backends = Vec::with_capacity(world);
        for &dev in &devices {
            backends.push(make_backend(dev)?);
        }

        // Build 2D communicators (use NCCL if all devices are distinct CUDA devices & nccl feature active,
        // otherwise LocalChannelComm).
        let (tp_comms, pp_comms) = build_2d_comms(&backends, parallel.tp_size, parallel.pp_size)?;

        // Compute KV pool block count across rank 0
        let local_layers_0 = config.num_hidden_layers.div_ceil(parallel.pp_size);
        let local_kv_heads = config.num_key_value_heads / parallel.tp_size;
        let num_blocks = KvBlockPool::estimate_num_blocks(
            backends[0].as_ref(),
            local_layers_0,
            local_kv_heads,
            DEFAULT_BLOCK_SIZE,
            config.head_dim,
            kv_dtype,
            gpu_mem_util,
            max_kv_blocks,
        );

        let mut workers = Vec::with_capacity(world);
        for pp_r in 0..parallel.pp_size {
            for tp_r in 0..parallel.tp_size {
                let idx = pp_r * parallel.tp_size + tp_r;
                let backend = Arc::clone(&backends[idx]);
                let tp_comm = Arc::clone(&tp_comms[pp_r][tp_r]);
                let pp_comm = Arc::clone(&pp_comms[tp_r][pp_r]);
                let model = DecoderTransformer::load(
                    config.clone(),
                    source,
                    Arc::clone(&backend),
                    tp_comm,
                    pp_comm,
                )?;
                let kv_pool = KvBlockPool::allocate(
                    backend.as_ref(),
                    model.num_local_layers(),
                    num_blocks,
                    model.num_local_kv_heads(),
                    DEFAULT_BLOCK_SIZE,
                    config.head_dim,
                    kv_dtype,
                )?;
                workers.push((model, backend, kv_pool));
            }
        }
        Self::from_models(workers)
    }
}

impl Drop for MultiDeviceExecutor {
    fn drop(&mut self) {
        for tx in &self.cmd_txs {
            let _ = tx.send(WorkerCmd::Shutdown);
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl ModelExecutor for MultiDeviceExecutor {
    fn config(&self) -> &ModelConfig {
        &self.config
    }
    fn primary_backend(&self) -> &Arc<dyn ComputeBackend> {
        &self.primary_backend
    }
    fn kv_pool(&self) -> &KvBlockPool {
        &self.dummy_kv_pool
    }
    fn kv_pool_mut(&mut self) -> &mut KvBlockPool {
        &mut self.dummy_kv_pool
    }
    fn forward_batch(&mut self, batch: &ForwardBatch) -> Result<Vec<f32>> {
        for tx in &self.cmd_txs {
            tx.send(WorkerCmd::Forward(batch.clone()))
                .map_err(|e| RinferError::CommError(e.to_string()))?;
        }
        let mut final_logits = None;
        for rx in &self.res_rxs {
            let r = rx.recv().map_err(|e| RinferError::CommError(e.to_string()))??;
            if let Some(v) = r {
                final_logits = Some(v);
            }
        }
        final_logits.ok_or_else(|| RinferError::CommError("no rank returned logits".into()))
    }
    fn embed_tokens_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let (tx, rx) = bounded(1);
        self.cmd_txs[0]
            .send(WorkerCmd::EmbedTokens(token_ids.to_vec(), tx))
            .map_err(|e| RinferError::CommError(e.to_string()))?;
        rx.recv().map_err(|e| RinferError::CommError(e.to_string()))?
    }
}

/// Builds 2D `(tp_comms[pp_r][tp_r], pp_comms[tp_r][pp_r])`.
pub fn build_2d_comms(
    backends: &[Arc<dyn ComputeBackend>],
    tp_size: usize,
    pp_size: usize,
) -> Result<(Vec<Vec<Arc<dyn Communicator>>>, Vec<Vec<Arc<dyn Communicator>>>)> {
    #[cfg(feature = "nccl")]
    {
        // If all devices are distinct CUDA devices, use NCCL!
        let cuda_ords: Option<Vec<usize>> = backends
            .iter()
            .map(|b| match b.device_id() {
                DeviceId::Cuda(o) => Some(o),
                _ => None,
            })
            .collect();
        if let Some(ords) = cuda_ords {
            let mut unique = ords.clone();
            unique.sort_unstable();
            unique.dedup();
            if unique.len() == ords.len() && ords.len() > 1 {
                // Note: for full 2D NCCL we create NCCL comms per TP row and per PP column.
                let mut tp_comms: Vec<Vec<Arc<dyn Communicator>>> = Vec::with_capacity(pp_size);
                for pp_r in 0..pp_size {
                    if tp_size == 1 {
                        tp_comms.push(vec![Arc::new(SingleDeviceComm)]);
                    } else {
                        let streams = (0..tp_size)
                            .map(|tp_r| {
                                let idx = pp_r * tp_size + tp_r;
                                rinfer_cuda::CudaBackend::new(ords[idx]).map(|cb| cb.stream())
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let nccl = rinfer_cuda::nccl::NcclCommunicator::from_streams(streams)?;
                        tp_comms.push(nccl.into_iter().map(|c| c as Arc<dyn Communicator>).collect());
                    }
                }
                let mut pp_comms: Vec<Vec<Arc<dyn Communicator>>> = Vec::with_capacity(tp_size);
                for tp_r in 0..tp_size {
                    if pp_size == 1 {
                        pp_comms.push(vec![Arc::new(SingleDeviceComm)]);
                    } else {
                        let streams = (0..pp_size)
                            .map(|pp_r| {
                                let idx = pp_r * tp_size + tp_r;
                                rinfer_cuda::CudaBackend::new(ords[idx]).map(|cb| cb.stream())
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let nccl = rinfer_cuda::nccl::NcclCommunicator::from_streams(streams)?;
                        pp_comms.push(nccl.into_iter().map(|c| c as Arc<dyn Communicator>).collect());
                    }
                }
                return Ok((tp_comms, pp_comms));
            }
        }
    }

    let _ = backends;
    let mut tp_comms: Vec<Vec<Arc<dyn Communicator>>> = Vec::with_capacity(pp_size);
    for _ in 0..pp_size {
        if tp_size == 1 {
            tp_comms.push(vec![Arc::new(SingleDeviceComm)]);
        } else {
            let group = LocalChannelComm::new_world(tp_size);
            tp_comms.push(group.into_iter().map(|c| c as Arc<dyn Communicator>).collect());
        }
    }
    let mut pp_comms: Vec<Vec<Arc<dyn Communicator>>> = Vec::with_capacity(tp_size);
    for _ in 0..tp_size {
        if pp_size == 1 {
            pp_comms.push(vec![Arc::new(SingleDeviceComm)]);
        } else {
            let group = LocalChannelComm::new_world(pp_size);
            pp_comms.push(group.into_iter().map(|c| c as Arc<dyn Communicator>).collect());
        }
    }
    Ok((tp_comms, pp_comms))
}
