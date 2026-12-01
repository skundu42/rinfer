use crossbeam_channel::{bounded, Receiver, Sender};
use rinfer_core::{
    Communicator, ComputeBackend, DType, DeviceId, KvCacheMode, LocalChannelComm, Result,
    RinferError, SingleDeviceComm, StepHandle, SyncStepHandle, TcpCommunicator, Tensor,
};
use rinfer_cpu::CpuBackend;
use rinfer_formats::WeightSource;
use rinfer_kv::{KvBlockPool, KvCacheManager, SeqHybridState, DEFAULT_BLOCK_SIZE};
#[cfg(target_os = "macos")]
use rinfer_metal::MetalBackend;
use rinfer_models::{
    BertEncoderModel, DecoderTransformer, ForwardBatch, GpuSampleRequest, Inkling2LoopModel,
    ModelConfig, PoolingType, TextModel,
};
use std::collections::HashMap;
use std::sync::Arc;
use std::thread::JoinHandle;

#[derive(Debug, Clone)]
pub struct ParallelConfig {
    pub tp_size: usize,
    pub pp_size: usize,
    pub ep_size: usize,
    pub node_rank: usize,
    pub num_nodes: usize,
    pub master_addr: Option<String>,
    pub devices: Vec<DeviceId>,
}

impl Default for ParallelConfig {
    fn default() -> Self {
        Self {
            tp_size: 1,
            pp_size: 1,
            ep_size: 1,
            node_rank: 0,
            num_nodes: 1,
            master_addr: None,
            devices: vec![DeviceId::Cpu],
        }
    }
}

pub fn make_backend(device: DeviceId) -> Result<Arc<dyn ComputeBackend>> {
    match device {
        DeviceId::Cpu => Ok(Arc::new(CpuBackend::new())),
        DeviceId::Metal(id) => {
            #[cfg(target_os = "macos")]
            {
                Ok(Arc::new(MetalBackend::new(id)?))
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = id;
                Err(RinferError::Unsupported(
                    "Metal backend is only available on macOS".into(),
                ))
            }
        }
        DeviceId::Cuda(id) => {
            #[cfg(any(feature = "cuda", feature = "cuda13"))]
            {
                Ok(Arc::new(rinfer_cuda::CudaBackend::new(id)?))
            }
            #[cfg(not(any(feature = "cuda", feature = "cuda13")))]
            {
                let _ = id;
                Err(RinferError::Unsupported(
                    "CUDA backend requires building with `--features cuda` or `--features cuda13`".into(),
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

    /// Returns true if the executor supports 1-step async compute/CPU overlap.
    fn supports_async_overlap(&self) -> bool {
        false
    }

    /// Synchronous GPU-sampled forward pass returning sampled token IDs.
    fn forward_batch_sampled(
        &mut self,
        batch: &ForwardBatch,
        sample_req: &GpuSampleRequest,
    ) -> Result<Vec<u32>> {
        let vocab = self.config().vocab_size;
        let logits = self.forward_batch(batch)?;
        let rows = batch.last_token_indices.len();
        if rows == 0 {
            return Ok(Vec::new());
        }
        let b = Arc::clone(self.primary_backend());
        let mut logits_t = b.from_host_bytes(
            bytemuck::cast_slice(&logits),
            rinfer_core::Shape::new(&[rows, vocab])?,
            DType::F32,
        )?;
        if sample_req.apply_penalties && sample_req.hist_stride > 0 {
            let ht = b.from_host_bytes(
                bytemuck::cast_slice(&sample_req.history_tokens),
                rinfer_core::Shape::new(&[rows, sample_req.hist_stride])?,
                DType::U32,
            )?;
            let hc = b.from_host_bytes(
                bytemuck::cast_slice(&sample_req.history_counts),
                rinfer_core::Shape::new(&[rows, sample_req.hist_stride])?,
                DType::U32,
            )?;
            let rep = b.from_host_bytes(
                bytemuck::cast_slice(&sample_req.rep_penalties),
                rinfer_core::Shape::new(&[rows])?,
                DType::F32,
            )?;
            let freq = b.from_host_bytes(
                bytemuck::cast_slice(&sample_req.freq_penalties),
                rinfer_core::Shape::new(&[rows])?,
                DType::F32,
            )?;
            let pres = b.from_host_bytes(
                bytemuck::cast_slice(&sample_req.pres_penalties),
                rinfer_core::Shape::new(&[rows])?,
                DType::F32,
            )?;
            b.apply_sampling_penalties(&mut logits_t, &ht, &hc, &rep, &freq, &pres)?;
        }
        if let Some(mask) = &sample_req.bitmask {
            let mask_t = b.from_host_bytes(
                bytemuck::cast_slice(mask),
                rinfer_core::Shape::new(&[rows, sample_req.mask_words])?,
                DType::U32,
            )?;
            b.apply_token_bitmask(&mut logits_t, &mask_t)?;
        }
        let temps = b.from_host_bytes(
            bytemuck::cast_slice(&sample_req.temperatures),
            rinfer_core::Shape::new(&[rows])?,
            DType::F32,
        )?;
        let tks = b.from_host_bytes(
            bytemuck::cast_slice(&sample_req.top_ks),
            rinfer_core::Shape::new(&[rows])?,
            DType::U32,
        )?;
        let tps = b.from_host_bytes(
            bytemuck::cast_slice(&sample_req.top_ps),
            rinfer_core::Shape::new(&[rows])?,
            DType::F32,
        )?;
        let mps = b.from_host_bytes(
            bytemuck::cast_slice(&sample_req.min_ps),
            rinfer_core::Shape::new(&[rows])?,
            DType::F32,
        )?;
        let seeds = b.from_host_bytes(
            bytemuck::cast_slice(&sample_req.seeds),
            rinfer_core::Shape::new(&[rows])?,
            DType::I64,
        )?;
        let mut out_t = b.alloc(rinfer_core::Shape::new(&[rows])?, DType::U32)?;
        b.sample_logits(&logits_t, &temps, &tks, &tps, &mps, &seeds, &mut out_t)?;
        let bytes = b.copy_to_host(&out_t)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }

    /// Launches a GPU-sampled forward pass asynchronously, returning `(out_tokens_tensor, StepHandle)`.
    fn forward_batch_sampled_async(
        &mut self,
        batch: &ForwardBatch,
        sample_req: &GpuSampleRequest,
    ) -> Result<(Option<Tensor>, Box<dyn StepHandle>)> {
        let ids = self.forward_batch_sampled(batch, sample_req)?;
        if ids.is_empty() {
            return Ok((None, Box::new(SyncStepHandle)));
        }
        let t = self.primary_backend().from_host_bytes(
            bytemuck::cast_slice(&ids),
            rinfer_core::Shape::new(&[ids.len()])?,
            DType::U32,
        )?;
        Ok((Some(t), Box::new(SyncStepHandle)))
    }

    /// Returns both logits `[rows * V]` F32 and final hidden states `[rows * H]` F32.
    fn forward_batch_logits_and_hidden(
        &mut self,
        batch: &ForwardBatch,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let logits = self.forward_batch(batch)?;
        let rows = batch.last_token_indices.len();
        Ok((logits, vec![0.0f32; rows * self.config().hidden_size]))
    }

    /// Returns logits `[rows * V]` F32 and 3-layer tapped hidden states `[rows * 3 * H]` F32 (EAGLE-3).
    fn forward_batch_logits_and_tap_hidden(
        &mut self,
        batch: &ForwardBatch,
        _tap_layers: [usize; 3],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let (logits, hidden) = self.forward_batch_logits_and_hidden(batch)?;
        let h = self.config().hidden_size;
        let rows = if h > 0 { hidden.len() / h } else { 0 };
        let mut fused = Vec::with_capacity(rows * 3 * h);
        for r in 0..rows {
            let sl = &hidden[r * h..(r + 1) * h];
            fused.extend_from_slice(sl);
            fused.extend_from_slice(sl);
            fused.extend_from_slice(sl);
        }
        Ok((logits, fused))
    }

    /// Compacts accepted KV cache slots (`src_slots[i]` -> `dst_slots[i]`) after tree verification.
    fn compact_kv_slots(&mut self, src_slots: &[i32], dst_slots: &[i32]) -> Result<()> {
        let b = Arc::clone(self.primary_backend());
        let pool = self.kv_pool_mut();
        b.compact_kv_slots(&mut pool.k_caches, &mut pool.v_caches, src_slots, dst_slots)
    }

    fn embed_tokens_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>>;
    fn swap_out_seq(&mut self, seq_id: u64, blocks: &[u32]) -> Result<()>;
    fn swap_in_seq(&mut self, seq_id: u64, blocks: &[u32]) -> Result<()>;
    fn free_seq_state(&mut self, seq_id: u64);
    fn release_scratchpad(&mut self) {}
    fn load_lora_adapter(&mut self, _name: String, _path: &std::path::Path) -> Result<u32> {
        Err(RinferError::Unsupported(
            "LoRA not supported by this executor".into(),
        ))
    }
    fn unload_lora_adapter(&mut self, _name: &str) -> Result<bool> {
        Ok(false)
    }
    fn list_lora_adapters(&self) -> Vec<String> {
        Vec::new()
    }
    fn resolve_lora_id(&self, _name: &str) -> Option<u32> {
        None
    }
    fn forward_hidden_states(&mut self, _token_ids: &[u32]) -> Result<Vec<f32>> {
        Err(RinferError::Unsupported(
            "forward_hidden_states not supported by this executor".into(),
        ))
    }
    fn forward_classify(&mut self, _token_ids: &[u32], _token_type_ids: Option<&[u32]>) -> Result<Vec<f32>> {
        Err(RinferError::Unsupported(
            "forward_classify not supported by this executor".into(),
        ))
    }
    fn has_classifier(&self) -> bool {
        false
    }
    fn default_pooling(&self) -> PoolingType {
        PoolingType::Last
    }
    fn is_encoder_only(&self) -> bool {
        false
    }
    fn allocate_kv_seq(
        &mut self,
        kv_mgr: &mut KvCacheManager,
        seq_id: u64,
        tokens: &[u32],
        mm_hashes: Option<&[Option<u128>]>,
    ) -> Result<usize> {
        kv_mgr.allocate_sequence(seq_id, tokens, mm_hashes)
    }
    fn export_seq_kv(
        &mut self,
        seq_id: u64,
        blocks: &[u32],
    ) -> Result<(Vec<(Vec<u8>, Vec<u8>)>, Option<SeqHybridState>)> {
        let backend = Arc::clone(self.primary_backend());
        self.kv_pool_mut()
            .hybrid_states
            .sync_seq_to_host(seq_id, backend.as_ref())?;
        let kv = self.kv_pool().extract_blocks(backend.as_ref(), blocks)?;
        let hs = self.kv_pool().hybrid_states.snapshot_seq(seq_id);
        Ok((kv, hs))
    }
    fn import_seq_kv(
        &mut self,
        seq_id: u64,
        blocks: &[u32],
        kv: &[(Vec<u8>, Vec<u8>)],
        hybrid: Option<&SeqHybridState>,
    ) -> Result<()> {
        let backend = Arc::clone(self.primary_backend());
        self.kv_pool_mut().restore_blocks(backend.as_ref(), blocks, kv)?;
        if let Some(hs) = hybrid {
            self.kv_pool_mut().hybrid_states.insert_seq(seq_id, hs.clone());
        }
        Ok(())
    }
}

pub fn build_prefill_eval_batch(token_ids: &[u32], block_size: usize) -> ForwardBatch {
    let n = token_ids.len();
    let bs = block_size.max(1);
    let num_blocks = n.div_ceil(bs).max(1);
    ForwardBatch {
        total_tokens: n,
        input_ids: token_ids.to_vec(),
        device_input_ids: None,
        input_embeds_f32: None,
        positions: (0..n as i32).collect(),
        positions_3d: None,
        slot_mapping: (0..n as i32).collect(),
        num_prefill_tokens: n,
        prefill_seq_ids: vec![0xFFFF_FFFF_FFFF_0001u64],
        prefill_query_start_loc: vec![0, n as i32],
        prefill_seq_lens: vec![n as i32],
        prefill_block_tables: (0..num_blocks as i32).collect(),
        prefill_max_blocks: num_blocks,
        num_decode_seqs: 0,
        decode_seq_ids: Vec::new(),
        decode_context_lens: Vec::new(),
        decode_block_tables: Vec::new(),
        decode_max_blocks: 0,
        last_token_indices: if n == 0 { vec![] } else { vec![n - 1] },
        cow_copies: Vec::new(),
        lora_ids: None,
        tree_attn_mask: None,
        tree_mask_words: 0,
        decode_shared_prefix_len: 0,
    }
}

pub struct EncoderExecutor {
    pub encoder: BertEncoderModel,
    pub backend: Arc<dyn ComputeBackend>,
    empty_kv: KvBlockPool,
}

impl EncoderExecutor {
    pub fn from_model(encoder: BertEncoderModel) -> Self {
        let backend = Arc::clone(&encoder.backend);
        let empty_kv = KvBlockPool::empty(DEFAULT_BLOCK_SIZE, encoder.config.compute_dtype);
        Self {
            encoder,
            backend,
            empty_kv,
        }
    }

    pub fn load(
        dir: &std::path::Path,
        source: &WeightSource,
        device: DeviceId,
        dtype: DType,
    ) -> Result<Self> {
        let backend = make_backend(device)?;
        let encoder = BertEncoderModel::load(dir, source, Arc::clone(&backend), dtype)?;
        Ok(Self::from_model(encoder))
    }
}

impl ModelExecutor for EncoderExecutor {
    fn config(&self) -> &ModelConfig {
        &self.encoder.model_config
    }
    fn primary_backend(&self) -> &Arc<dyn ComputeBackend> {
        &self.backend
    }
    fn kv_pool(&self) -> &KvBlockPool {
        &self.empty_kv
    }
    fn kv_pool_mut(&mut self) -> &mut KvBlockPool {
        &mut self.empty_kv
    }
    fn forward_batch(&mut self, _batch: &ForwardBatch) -> Result<Vec<f32>> {
        Err(RinferError::Unsupported(
            "encoder-only model does not support autoregressive generation".into(),
        ))
    }
    fn embed_tokens_f32(&self, _token_ids: &[u32]) -> Result<Vec<f32>> {
        Err(RinferError::Unsupported(
            "embed_tokens_f32 not used for encoder-only model".into(),
        ))
    }
    fn swap_out_seq(&mut self, _seq_id: u64, _blocks: &[u32]) -> Result<()> {
        Ok(())
    }
    fn swap_in_seq(&mut self, _seq_id: u64, _blocks: &[u32]) -> Result<()> {
        Ok(())
    }
    fn free_seq_state(&mut self, _seq_id: u64) {}
    fn forward_hidden_states(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.encoder.forward_hidden_states(token_ids, None)
    }
    fn forward_classify(&mut self, token_ids: &[u32], token_type_ids: Option<&[u32]>) -> Result<Vec<f32>> {
        self.encoder.forward_classify(token_ids, token_type_ids)
    }
    fn has_classifier(&self) -> bool {
        self.encoder.has_classifier()
    }
    fn default_pooling(&self) -> PoolingType {
        self.encoder.config.default_pooling
    }
    fn is_encoder_only(&self) -> bool {
        true
    }
}

pub struct SingleDeviceExecutor {
    pub model: DecoderTransformer,
    pub backend: Arc<dyn ComputeBackend>,
    pub kv_pool: KvBlockPool,
    swapped_blocks: HashMap<u64, Vec<(Vec<u8>, Vec<u8>)>>,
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
        Self::new_with_mode(
            config,
            source,
            device,
            kv_dtype,
            KvCacheMode::Standard,
            gpu_mem_util,
            max_kv_blocks,
        )
    }

    pub fn new_with_mode(
        config: ModelConfig,
        source: &WeightSource,
        device: DeviceId,
        kv_dtype: DType,
        kv_cache_mode: KvCacheMode,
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
        let layer_specs = model.kv_layer_specs_with_mode(kv_cache_mode);
        let num_blocks = KvBlockPool::estimate_num_blocks_per_layer(
            backend.as_ref(),
            &layer_specs,
            DEFAULT_BLOCK_SIZE,
            kv_dtype,
            gpu_mem_util,
            max_kv_blocks,
        );
        let kv_pool = KvBlockPool::allocate_per_layer(
            backend.as_ref(),
            &layer_specs,
            num_blocks,
            DEFAULT_BLOCK_SIZE,
            kv_dtype,
        )?;
        Ok(Self::from_parts(model, backend, kv_pool))
    }

    pub fn from_parts(
        model: DecoderTransformer,
        backend: Arc<dyn ComputeBackend>,
        kv_pool: KvBlockPool,
    ) -> Self {
        Self {
            model,
            backend,
            kv_pool,
            swapped_blocks: HashMap::new(),
        }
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
    fn supports_async_overlap(&self) -> bool {
        self.backend.supports_async_steps()
    }
    fn forward_batch_sampled(
        &mut self,
        batch: &ForwardBatch,
        sample_req: &GpuSampleRequest,
    ) -> Result<Vec<u32>> {
        self.model.forward_sampled(batch, &mut self.kv_pool, sample_req)
    }
    fn forward_batch_sampled_async(
        &mut self,
        batch: &ForwardBatch,
        sample_req: &GpuSampleRequest,
    ) -> Result<(Option<Tensor>, Box<dyn StepHandle>)> {
        self.model
            .forward_sampled_async(batch, &mut self.kv_pool, sample_req)
    }
    fn forward_batch_logits_and_hidden(
        &mut self,
        batch: &ForwardBatch,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.model
            .forward_logits_and_hidden(batch, &mut self.kv_pool)
    }
    fn forward_batch_logits_and_tap_hidden(
        &mut self,
        batch: &ForwardBatch,
        tap_layers: [usize; 3],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.model
            .forward_logits_and_tap_hidden(batch, &mut self.kv_pool, tap_layers)
    }
    fn embed_tokens_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.model.embed_tokens_f32(token_ids)
    }
    fn swap_out_seq(&mut self, seq_id: u64, blocks: &[u32]) -> Result<()> {
        let extracted = self.kv_pool.extract_blocks(self.backend.as_ref(), blocks)?;
        self.swapped_blocks.insert(seq_id, extracted);
        Ok(())
    }
    fn swap_in_seq(&mut self, seq_id: u64, blocks: &[u32]) -> Result<()> {
        let layer_bytes = self.swapped_blocks.remove(&seq_id).ok_or_else(|| {
            RinferError::InvalidArgument(format!("missing swapped KV bytes for seq_id {seq_id}"))
        })?;
        self.kv_pool
            .restore_blocks(self.backend.as_ref(), blocks, &layer_bytes)
    }
    fn free_seq_state(&mut self, seq_id: u64) {
        self.model.free_gdn_slot(seq_id);
        self.kv_pool.hybrid_states.remove_seq(seq_id);
        self.swapped_blocks.remove(&seq_id);
    }
    fn release_scratchpad(&mut self) {
        self.model.release_scratchpad();
    }
    fn load_lora_adapter(&mut self, name: String, path: &std::path::Path) -> Result<u32> {
        self.model.load_lora_adapter(name, path)
    }
    fn unload_lora_adapter(&mut self, name: &str) -> Result<bool> {
        self.model.unload_lora_adapter(name)
    }
    fn list_lora_adapters(&self) -> Vec<String> {
        self.model.list_lora_adapters()
    }
    fn resolve_lora_id(&self, name: &str) -> Option<u32> {
        self.model.resolve_lora_id(name)
    }
    fn forward_hidden_states(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Ok(Vec::new());
        }
        let specs = self.model.kv_layer_specs();
        let need_blocks = token_ids.len().div_ceil(DEFAULT_BLOCK_SIZE).max(1);
        let mut tmp_kv = KvBlockPool::allocate_per_layer(
            self.backend.as_ref(),
            &specs,
            need_blocks,
            DEFAULT_BLOCK_SIZE,
            self.kv_pool.dtype,
        )?;
        let batch = build_prefill_eval_batch(token_ids, DEFAULT_BLOCK_SIZE);
        self.model.forward_hidden_states(&batch, &mut tmp_kv)
    }
    fn forward_classify(&mut self, token_ids: &[u32], _token_type_ids: Option<&[u32]>) -> Result<Vec<f32>> {
        if !self.model.has_score_head() {
            return Err(RinferError::Unsupported(
                "decoder model has no score/classifier head".into(),
            ));
        }
        if token_ids.is_empty() {
            return Err(RinferError::InvalidArgument("empty token_ids for score".into()));
        }
        let specs = self.model.kv_layer_specs();
        let need_blocks = token_ids.len().div_ceil(DEFAULT_BLOCK_SIZE).max(1);
        let mut tmp_kv = KvBlockPool::allocate_per_layer(
            self.backend.as_ref(),
            &specs,
            need_blocks,
            DEFAULT_BLOCK_SIZE,
            self.kv_pool.dtype,
        )?;
        let batch = build_prefill_eval_batch(token_ids, DEFAULT_BLOCK_SIZE);
        self.model
            .forward_score(&batch, &mut tmp_kv)?
            .ok_or_else(|| RinferError::Unsupported("decoder model returned no score logits".into()))
    }
    fn has_classifier(&self) -> bool {
        self.model.has_score_head()
    }
    fn allocate_kv_seq(
        &mut self,
        kv_mgr: &mut KvCacheManager,
        seq_id: u64,
        tokens: &[u32],
        mm_hashes: Option<&[Option<u128>]>,
    ) -> Result<usize> {
        kv_mgr.allocate_sequence_with_disk_offload(
            seq_id,
            tokens,
            mm_hashes,
            &mut self.kv_pool,
            self.backend.as_ref(),
        )
    }
}

pub struct Inkling2LoopExecutor {
    pub model: Inkling2LoopModel,
    pub backend: Arc<dyn ComputeBackend>,
    pub kv_pool: KvBlockPool,
    swapped_blocks: HashMap<u64, Vec<(Vec<u8>, Vec<u8>)>>,
}

impl Inkling2LoopExecutor {
    pub fn new_with_mode(
        config: ModelConfig,
        source: &WeightSource,
        device: DeviceId,
        kv_dtype: DType,
        kv_cache_mode: KvCacheMode,
        gpu_mem_util: f32,
        max_kv_blocks: Option<usize>,
    ) -> Result<Self> {
        let backend = make_backend(device)?;
        let model = Inkling2LoopModel::load(config, source, Arc::clone(&backend))?;
        let layer_specs = model.kv_layer_specs_with_mode(kv_cache_mode);
        let num_blocks = KvBlockPool::estimate_num_blocks_per_layer(
            backend.as_ref(),
            &layer_specs,
            DEFAULT_BLOCK_SIZE,
            kv_dtype,
            gpu_mem_util,
            max_kv_blocks,
        );
        let kv_pool = KvBlockPool::allocate_per_layer(
            backend.as_ref(),
            &layer_specs,
            num_blocks,
            DEFAULT_BLOCK_SIZE,
            kv_dtype,
        )?;
        Ok(Self {
            model,
            backend,
            kv_pool,
            swapped_blocks: HashMap::new(),
        })
    }
}

impl ModelExecutor for Inkling2LoopExecutor {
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
        let logits_t = self.model.forward(batch, &mut self.kv_pool)?;
        let bytes = self.backend.copy_to_host(&logits_t)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }
    fn forward_batch_greedy(&mut self, batch: &ForwardBatch) -> Result<Vec<u32>> {
        self.model.forward_greedy(batch, &mut self.kv_pool)
    }
    fn forward_batch_sampled(
        &mut self,
        batch: &ForwardBatch,
        sample_req: &GpuSampleRequest,
    ) -> Result<Vec<u32>> {
        self.model.forward_sampled(batch, &mut self.kv_pool, sample_req)
    }
    fn forward_batch_sampled_async(
        &mut self,
        batch: &ForwardBatch,
        sample_req: &GpuSampleRequest,
    ) -> Result<(Option<Tensor>, Box<dyn StepHandle>)> {
        self.model
            .forward_sampled_async(batch, &mut self.kv_pool, sample_req)
    }
    fn embed_tokens_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.model.embed_tokens_f32(token_ids)
    }
    fn swap_out_seq(&mut self, seq_id: u64, blocks: &[u32]) -> Result<()> {
        let extracted = self.kv_pool.extract_blocks(self.backend.as_ref(), blocks)?;
        self.swapped_blocks.insert(seq_id, extracted);
        Ok(())
    }
    fn swap_in_seq(&mut self, seq_id: u64, blocks: &[u32]) -> Result<()> {
        let layer_bytes = self.swapped_blocks.remove(&seq_id).ok_or_else(|| {
            RinferError::InvalidArgument(format!("missing swapped KV bytes for seq_id {seq_id}"))
        })?;
        self.kv_pool
            .restore_blocks(self.backend.as_ref(), blocks, &layer_bytes)
    }
    fn free_seq_state(&mut self, seq_id: u64) {
        self.model.free_conv_slot(seq_id);
        self.kv_pool.hybrid_states.remove_seq(seq_id);
        self.swapped_blocks.remove(&seq_id);
    }
    fn release_scratchpad(&mut self) {
        self.model.release_scratchpad();
    }
    fn allocate_kv_seq(
        &mut self,
        kv_mgr: &mut KvCacheManager,
        seq_id: u64,
        tokens: &[u32],
        mm_hashes: Option<&[Option<u128>]>,
    ) -> Result<usize> {
        kv_mgr.allocate_sequence_with_disk_offload(
            seq_id,
            tokens,
            mm_hashes,
            &mut self.kv_pool,
            self.backend.as_ref(),
        )
    }
}

enum WorkerResp {
    Logits(Option<Vec<f32>>),
    HiddenStates(Option<Vec<f32>>),
    Score(Option<Vec<f32>>),
    Greedy(Option<Vec<u32>>),
    LoraId(u32),
    Ack,
}

enum WorkerCmd {
    Forward(ForwardBatch),
    ForwardHiddenStates(Vec<u32>),
    ForwardScore(Vec<u32>),
    ForwardGreedy(ForwardBatch),
    EmbedTokens(Vec<u32>, Sender<Result<Vec<f32>>>),
    SwapOut { seq_id: u64, blocks: Vec<u32> },
    SwapIn { seq_id: u64, blocks: Vec<u32> },
    FreeSeqState(u64),
    QueryHybridStateCount(Sender<usize>),
    ReleaseScratchpad,
    LoadLora {
        name: String,
        path: std::path::PathBuf,
    },
    UnloadLora(String),
    Shutdown,
}

/// Splits a multi-sequence `ForwardBatch` into `<= num_microbatches` disjoint micro-batches
/// for Pipeline Parallelism (`PP > 1`), returning `(microbatches, out_slot_per_microbatch_logit)`
/// where `out_map[mb_out_idx]` gives the original index in `batch.last_token_indices`.
pub fn split_batch_into_microbatches(
    batch: &ForwardBatch,
    num_microbatches: usize,
) -> (Vec<ForwardBatch>, Vec<Vec<usize>>) {
    let p_seqs = batch.prefill_seq_lens.len();
    let d_seqs = batch.num_decode_seqs;
    let total_seqs = p_seqs + d_seqs;
    if num_microbatches <= 1 || total_seqs <= 1 {
        return (
            vec![batch.clone()],
            vec![(0..batch.last_token_indices.len()).collect()],
        );
    }

    let k = num_microbatches.min(total_seqs);
    let mut mb_prefills: Vec<Vec<usize>> = vec![Vec::new(); k];
    let mut mb_decodes: Vec<Vec<usize>> = vec![Vec::new(); k];
    for s in 0..total_seqs {
        let m = s % k;
        if s < p_seqs {
            mb_prefills[m].push(s);
        } else {
            mb_decodes[m].push(s - p_seqs);
        }
    }

    let emb_stride = batch
        .input_embeds_f32
        .as_ref()
        .and_then(|e| {
            if batch.total_tokens > 0 && e.len() % batch.total_tokens == 0 {
                Some(e.len() / batch.total_tokens)
            } else {
                None
            }
        });
    let pos3d_len = batch.total_tokens;

    let mut mbs = Vec::with_capacity(k);
    let mut out_maps = Vec::with_capacity(k);

    for m in 0..k {
        let mut input_ids = Vec::new();
        let mut positions = Vec::new();
        let mut slot_mapping = Vec::new();
        let mut embeds_f32 = emb_stride.map(|_| Vec::new());
        let mut pos_3d_t = Vec::new();
        let mut pos_3d_h = Vec::new();
        let mut pos_3d_w = Vec::new();
        let mut mb_lora_ids = batch.lora_ids.as_ref().map(|_| Vec::new());

        let mut prefill_seq_ids = Vec::new();
        let mut prefill_query_start_loc = vec![0i32];
        let mut prefill_seq_lens = Vec::new();
        let mut prefill_bt_rows: Vec<Vec<i32>> = Vec::new();
        let mut prefill_max_blocks = 0usize;

        let mut last_token_indices = Vec::new();
        let mut out_map = Vec::new();

        // Prefill units first
        for &pi in &mb_prefills[m] {
            let s0 = batch.prefill_query_start_loc[pi] as usize;
            let s1 = batch.prefill_query_start_loc[pi + 1] as usize;
            if let Some(&sid) = batch.prefill_seq_ids.get(pi) {
                prefill_seq_ids.push(sid);
            }
            for ti in s0..s1 {
                input_ids.push(batch.input_ids[ti]);
                positions.push(batch.positions[ti]);
                slot_mapping.push(batch.slot_mapping[ti]);
                if let (Some(ref mut dst), Some(src)) = (&mut mb_lora_ids, &batch.lora_ids) {
                    dst.push(src[ti]);
                }
                if let (Some(ref mut dst), Some(src), Some(st)) =
                    (&mut embeds_f32, &batch.input_embeds_f32, emb_stride)
                {
                    dst.extend_from_slice(&src[ti * st..(ti + 1) * st]);
                }
                if let Some(p3d) = &batch.positions_3d {
                    pos_3d_t.push(p3d[ti]);
                    pos_3d_h.push(p3d[pos3d_len + ti]);
                    pos_3d_w.push(p3d[2 * pos3d_len + ti]);
                }
            }
            let num_p = input_ids.len();
            prefill_query_start_loc.push(num_p as i32);
            prefill_seq_lens.push(batch.prefill_seq_lens[pi]);
            if batch.prefill_max_blocks > 0 {
                let row_start = pi * batch.prefill_max_blocks;
                let row_end = (row_start + batch.prefill_max_blocks).min(batch.prefill_block_tables.len());
                let row = batch.prefill_block_tables[row_start..row_end].to_vec();
                prefill_max_blocks = prefill_max_blocks.max(row.len());
                prefill_bt_rows.push(row);
            }
            if s1 > s0 {
                let orig_last = s1 - 1;
                if let Some(orig_out_i) = batch.last_token_indices.iter().position(|&idx| idx == orig_last) {
                    last_token_indices.push(num_p - 1);
                    out_map.push(orig_out_i);
                }
            }
        }
        let num_prefill_tokens = input_ids.len();
        if num_prefill_tokens == 0 {
            prefill_query_start_loc.clear();
        }
        let mut prefill_block_tables = Vec::with_capacity(prefill_bt_rows.len() * prefill_max_blocks);
        for mut row in prefill_bt_rows {
            row.resize(prefill_max_blocks, 0);
            prefill_block_tables.extend_from_slice(&row);
        }

        // Decode units
        let mut decode_seq_ids = Vec::new();
        let mut decode_context_lens = Vec::new();
        let mut decode_bt_rows: Vec<Vec<i32>> = Vec::new();
        let mut decode_max_blocks = 0usize;
        for &di in &mb_decodes[m] {
            let ti = batch.num_prefill_tokens + di;
            let new_ti = input_ids.len();
            input_ids.push(batch.input_ids[ti]);
            positions.push(batch.positions[ti]);
            slot_mapping.push(batch.slot_mapping[ti]);
            if let (Some(ref mut dst), Some(src)) = (&mut mb_lora_ids, &batch.lora_ids) {
                dst.push(src[ti]);
            }
            if let (Some(ref mut dst), Some(src), Some(st)) =
                (&mut embeds_f32, &batch.input_embeds_f32, emb_stride)
            {
                dst.extend_from_slice(&src[ti * st..(ti + 1) * st]);
            }
            if let Some(p3d) = &batch.positions_3d {
                pos_3d_t.push(p3d[ti]);
                pos_3d_h.push(p3d[pos3d_len + ti]);
                pos_3d_w.push(p3d[2 * pos3d_len + ti]);
            }
            if let Some(&sid) = batch.decode_seq_ids.get(di) {
                decode_seq_ids.push(sid);
            }
            decode_context_lens.push(batch.decode_context_lens[di]);
            if batch.decode_max_blocks > 0 {
                let row_start = di * batch.decode_max_blocks;
                let row_end = (row_start + batch.decode_max_blocks).min(batch.decode_block_tables.len());
                let row = batch.decode_block_tables[row_start..row_end].to_vec();
                decode_max_blocks = decode_max_blocks.max(row.len());
                decode_bt_rows.push(row);
            }
            if let Some(orig_out_i) = batch.last_token_indices.iter().position(|&idx| idx == ti) {
                last_token_indices.push(new_ti);
                out_map.push(orig_out_i);
            }
        }
        let mut decode_block_tables = Vec::with_capacity(decode_bt_rows.len() * decode_max_blocks);
        for mut row in decode_bt_rows {
            row.resize(decode_max_blocks, 0);
            decode_block_tables.extend_from_slice(&row);
        }

        let total_tokens = input_ids.len();
        let positions_3d = if batch.positions_3d.is_some() {
            let mut combined = Vec::with_capacity(3 * total_tokens);
            combined.extend_from_slice(&pos_3d_t);
            combined.extend_from_slice(&pos_3d_h);
            combined.extend_from_slice(&pos_3d_w);
            Some(combined)
        } else {
            None
        };

        mbs.push(ForwardBatch {
            total_tokens,
            input_ids,
            device_input_ids: None,
            input_embeds_f32: embeds_f32,
            positions,
            positions_3d,
            slot_mapping,
            num_prefill_tokens,
            prefill_seq_ids,
            prefill_query_start_loc,
            prefill_seq_lens,
            prefill_block_tables,
            prefill_max_blocks,
            num_decode_seqs: mb_decodes[m].len(),
            decode_seq_ids,
            decode_context_lens,
            decode_block_tables,
            decode_max_blocks,
            last_token_indices,
            cow_copies: if m == 0 {
                batch.cow_copies.clone()
            } else {
                Vec::new()
            },
            lora_ids: mb_lora_ids,
            tree_attn_mask: None,
            tree_mask_words: 0,
            decode_shared_prefix_len: 0,
        });
        out_maps.push(out_map);
    }

    (mbs, out_maps)
}

/// SPMD Multi-GPU Executor running `tp_size * pp_size` worker threads in lockstep
/// over 2D `(tp_comm, pp_comm)` collective groups, with PP micro-batching and synchronized KV swaps.
pub struct MultiDeviceExecutor {
    config: ModelConfig,
    primary_backend: Arc<dyn ComputeBackend>,
    /// Mirror KV pool reference metadata on coordinator (rank 0 uses primary_backend).
    dummy_kv_pool: KvBlockPool,
    pp_size: usize,
    lora_map: HashMap<String, u32>,
    cmd_txs: Vec<Sender<WorkerCmd>>,
    res_rxs: Vec<Receiver<Result<WorkerResp>>>,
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
        let pp_size = workers[0].0.pp_comm.world_size().max(1);
        let dummy_kv_pool = KvBlockPool::allocate(
            primary_backend.as_ref(),
            1,
            workers[0].2.num_blocks,
            1,
            workers[0].2.block_size,
            1,
            DType::U8,
        )?;

        let chan_cap = (pp_size * 4).max(8);
        let mut cmd_txs = Vec::with_capacity(workers.len());
        let mut res_rxs = Vec::with_capacity(workers.len());
        let mut handles = Vec::with_capacity(workers.len());

        for (rank_idx, (model, backend, mut kv_pool)) in workers.into_iter().enumerate() {
            let (cmd_tx, cmd_rx) = bounded::<WorkerCmd>(chan_cap);
            let (res_tx, res_rx) = bounded::<Result<WorkerResp>>(chan_cap);
            let is_last_stage_tp0 = model.pp_comm.rank() + 1 == model.pp_comm.world_size()
                && model.tp_comm.rank() == 0
                && model.ep_comm.rank() == 0;
            let handle = std::thread::Builder::new()
                .name(format!("rinfer-worker-{rank_idx}"))
                .spawn(move || {
                    let mut swapped_blocks: HashMap<u64, Vec<(Vec<u8>, Vec<u8>)>> = HashMap::new();
                    while let Ok(cmd) = cmd_rx.recv() {
                        match cmd {
                            WorkerCmd::Forward(batch) => {
                                let res = model.forward(&batch, &mut kv_pool).and_then(|t| {
                                    if is_last_stage_tp0 {
                                        let bytes = backend.copy_to_host(&t)?;
                                        Ok(WorkerResp::Logits(Some(
                                            bytemuck::cast_slice(&bytes).to_vec(),
                                        )))
                                    } else {
                                        Ok(WorkerResp::Logits(None))
                                    }
                                });
                                let _ = res_tx.send(res);
                            }
                            WorkerCmd::ForwardGreedy(batch) => {
                                let res = model.forward_greedy(&batch, &mut kv_pool).map(|ids| {
                                    if is_last_stage_tp0 {
                                        WorkerResp::Greedy(Some(ids))
                                    } else {
                                        WorkerResp::Greedy(None)
                                    }
                                });
                                let _ = res_tx.send(res);
                            }
                            WorkerCmd::ForwardHiddenStates(token_ids) => {
                                let res = (|| -> Result<WorkerResp> {
                                    let specs = model.kv_layer_specs();
                                    let need_blocks = token_ids.len().div_ceil(DEFAULT_BLOCK_SIZE).max(1);
                                    let mut tmp_kv = KvBlockPool::allocate_per_layer(
                                        backend.as_ref(),
                                        &specs,
                                        need_blocks,
                                        DEFAULT_BLOCK_SIZE,
                                        kv_pool.dtype,
                                    )?;
                                    let batch = build_prefill_eval_batch(&token_ids, DEFAULT_BLOCK_SIZE);
                                    let hidden = model.forward_hidden_states(&batch, &mut tmp_kv)?;
                                    if is_last_stage_tp0 {
                                        Ok(WorkerResp::HiddenStates(Some(hidden)))
                                    } else {
                                        Ok(WorkerResp::HiddenStates(None))
                                    }
                                })();
                                let _ = res_tx.send(res);
                            }
                            WorkerCmd::ForwardScore(token_ids) => {
                                let res = (|| -> Result<WorkerResp> {
                                    let specs = model.kv_layer_specs();
                                    let need_blocks = token_ids.len().div_ceil(DEFAULT_BLOCK_SIZE).max(1);
                                    let mut tmp_kv = KvBlockPool::allocate_per_layer(
                                        backend.as_ref(),
                                        &specs,
                                        need_blocks,
                                        DEFAULT_BLOCK_SIZE,
                                        kv_pool.dtype,
                                    )?;
                                    let batch = build_prefill_eval_batch(&token_ids, DEFAULT_BLOCK_SIZE);
                                    let sc = model.forward_score(&batch, &mut tmp_kv)?;
                                    if is_last_stage_tp0 {
                                        Ok(WorkerResp::Score(sc))
                                    } else {
                                        Ok(WorkerResp::Score(None))
                                    }
                                })();
                                let _ = res_tx.send(res);
                            }
                            WorkerCmd::EmbedTokens(ids, reply) => {
                                let _ = reply.send(model.embed_tokens_f32(&ids));
                            }
                            WorkerCmd::SwapOut { seq_id, blocks } => {
                                let res = kv_pool.extract_blocks(backend.as_ref(), &blocks).map(|b| {
                                    swapped_blocks.insert(seq_id, b);
                                    WorkerResp::Ack
                                });
                                let _ = res_tx.send(res);
                            }
                            WorkerCmd::SwapIn { seq_id, blocks } => {
                                let res = match swapped_blocks.remove(&seq_id) {
                                    Some(layer_bytes) => kv_pool
                                        .restore_blocks(backend.as_ref(), &blocks, &layer_bytes)
                                        .map(|_| WorkerResp::Ack),
                                    None => Err(RinferError::InvalidArgument(format!(
                                        "worker {rank_idx} missing swapped KV bytes for seq_id {seq_id}"
                                    ))),
                                };
                                let _ = res_tx.send(res);
                            }
                            WorkerCmd::FreeSeqState(seq_id) => {
                                model.free_gdn_slot(seq_id);
                                kv_pool.hybrid_states.remove_seq(seq_id);
                                swapped_blocks.remove(&seq_id);
                            }
                            WorkerCmd::QueryHybridStateCount(reply) => {
                                let _ = reply.send(kv_pool.hybrid_states.len() + model.active_gdn_slots());
                            }
                            WorkerCmd::ReleaseScratchpad => {
                                model.release_scratchpad();
                            }
                            WorkerCmd::LoadLora { name, path } => {
                                let res = model.load_lora_adapter(name, &path).map(WorkerResp::LoraId);
                                let _ = res_tx.send(res);
                            }
                            WorkerCmd::UnloadLora(name) => {
                                let res = model.unload_lora_adapter(&name).map(|_| WorkerResp::Ack);
                                let _ = res_tx.send(res);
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
            pp_size,
            lora_map: HashMap::new(),
            cmd_txs,
            res_rxs,
            handles,
        })
    }

    pub fn worker_hybrid_state_counts(&self) -> Result<Vec<usize>> {
        let mut counts = Vec::with_capacity(self.cmd_txs.len());
        for tx in &self.cmd_txs {
            let (q_tx, q_rx) = bounded(1);
            tx.send(WorkerCmd::QueryHybridStateCount(q_tx))
                .map_err(|e| RinferError::CommError(e.to_string()))?;
            counts.push(q_rx.recv().map_err(|e| RinferError::CommError(e.to_string()))?);
        }
        Ok(counts)
    }

    pub fn load_from_source(
        config: ModelConfig,
        source: &WeightSource,
        parallel: &ParallelConfig,
        kv_dtype: DType,
        gpu_mem_util: f32,
        max_kv_blocks: Option<usize>,
    ) -> Result<Self> {
        Self::load_from_source_with_mode(
            config,
            source,
            parallel,
            kv_dtype,
            KvCacheMode::Standard,
            gpu_mem_util,
            max_kv_blocks,
        )
    }

    pub fn load_from_source_with_mode(
        config: ModelConfig,
        source: &WeightSource,
        parallel: &ParallelConfig,
        kv_dtype: DType,
        kv_cache_mode: KvCacheMode,
        gpu_mem_util: f32,
        max_kv_blocks: Option<usize>,
    ) -> Result<Self> {
        let ep_size = parallel.ep_size.max(1);
        let world = parallel.tp_size * parallel.pp_size * ep_size;
        let mut devices = parallel.devices.clone();
        if devices.len() == 1 && world > 1 {
            // Virtual multi-GPU on the same device (CPU or Metal) if user specified --tp/--ep > 1 on 1 device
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

        // Build 3D communicators (TP, PP, EP). If multi-node with master_addr is set and non-NCCL,
        // connect via TcpCommunicator cluster; otherwise NCCL/LocalChannelComm.
        let use_tcp_cluster = parallel.num_nodes > 1 && parallel.master_addr.is_some();
        let (tp_comms, pp_comms) = if use_tcp_cluster && parallel.tp_size * parallel.pp_size == world && world > 1 {
            let tcp_comms = TcpCommunicator::new_local_world(world)?;
            let mut tps: Vec<Vec<Arc<dyn Communicator>>> = Vec::with_capacity(parallel.pp_size);
            let mut pps: Vec<Vec<Arc<dyn Communicator>>> = Vec::with_capacity(parallel.tp_size);
            for p in 0..parallel.pp_size {
                if parallel.tp_size == 1 {
                    tps.push(vec![Arc::new(SingleDeviceComm)]);
                } else {
                    tps.push(
                        (0..parallel.tp_size)
                            .map(|t| Arc::clone(&tcp_comms[p * parallel.tp_size + t]) as Arc<dyn Communicator>)
                            .collect(),
                    );
                }
            }
            for _ in 0..parallel.tp_size {
                pps.push(vec![Arc::new(SingleDeviceComm); parallel.pp_size]);
            }
            (tps, pps)
        } else if ep_size == 1 {
            build_2d_comms(&backends, parallel.tp_size, parallel.pp_size)?
        } else {
            let mut tps = Vec::with_capacity(parallel.pp_size * ep_size);
            for _ in 0..(parallel.pp_size * ep_size) {
                if parallel.tp_size == 1 {
                    tps.push(vec![Arc::new(SingleDeviceComm) as Arc<dyn Communicator>]);
                } else {
                    let g = LocalChannelComm::new_world(parallel.tp_size);
                    tps.push(g.into_iter().map(|c| c as Arc<dyn Communicator>).collect());
                }
            }
            let mut pps = Vec::with_capacity(parallel.tp_size * ep_size);
            for _ in 0..(parallel.tp_size * ep_size) {
                if parallel.pp_size == 1 {
                    pps.push(vec![Arc::new(SingleDeviceComm) as Arc<dyn Communicator>]);
                } else {
                    let g = LocalChannelComm::new_world(parallel.pp_size);
                    pps.push(g.into_iter().map(|c| c as Arc<dyn Communicator>).collect());
                }
            }
            (tps, pps)
        };

        let mut ep_comms: Vec<Vec<Arc<dyn Communicator>>> =
            Vec::with_capacity(parallel.pp_size * parallel.tp_size);
        for _ in 0..(parallel.pp_size * parallel.tp_size) {
            if ep_size <= 1 {
                ep_comms.push(vec![Arc::new(SingleDeviceComm) as Arc<dyn Communicator>]);
            } else {
                let g = LocalChannelComm::new_world(ep_size);
                ep_comms.push(g.into_iter().map(|c| c as Arc<dyn Communicator>).collect());
            }
        }

        // Compute KV pool block count across rank 0
        let local_layers_0 = config
            .num_hidden_layers
            .div_ceil(parallel.pp_size)
            .min(config.num_hidden_layers);
        let layer_specs_0 =
            config.kv_layer_specs_with_mode(0, local_layers_0, parallel.tp_size, kv_cache_mode);
        let num_blocks = KvBlockPool::estimate_num_blocks_per_layer(
            backends[0].as_ref(),
            &layer_specs_0,
            DEFAULT_BLOCK_SIZE,
            kv_dtype,
            gpu_mem_util,
            max_kv_blocks,
        );

        let mut workers = Vec::with_capacity(world);
        for pp_r in 0..parallel.pp_size {
            for ep_r in 0..ep_size {
                for tp_r in 0..parallel.tp_size {
                    let idx = (pp_r * ep_size + ep_r) * parallel.tp_size + tp_r;
                    let backend = Arc::clone(&backends[idx]);
                    let tp_comm = if ep_size == 1 {
                        Arc::clone(&tp_comms[pp_r][tp_r])
                    } else {
                        Arc::clone(&tp_comms[pp_r * ep_size + ep_r][tp_r])
                    };
                    let pp_comm = if ep_size == 1 {
                        Arc::clone(&pp_comms[tp_r][pp_r])
                    } else {
                        Arc::clone(&pp_comms[ep_r * parallel.tp_size + tp_r][pp_r])
                    };
                    let ep_comm = Arc::clone(&ep_comms[pp_r * parallel.tp_size + tp_r][ep_r]);
                    let model = DecoderTransformer::load_with_ep(
                        config.clone(),
                        source,
                        Arc::clone(&backend),
                        tp_comm,
                        pp_comm,
                        ep_comm,
                    )?;
                    let layer_specs = model.kv_layer_specs_with_mode(kv_cache_mode);
                    let kv_pool = KvBlockPool::allocate_per_layer(
                        backend.as_ref(),
                        &layer_specs,
                        num_blocks,
                        DEFAULT_BLOCK_SIZE,
                        kv_dtype,
                    )?;
                    workers.push((model, backend, kv_pool));
                }
            }
        }
        Self::from_models(workers)
    }

    pub fn from_synthetic_with_ep(
        config: ModelConfig,
        parallel: &ParallelConfig,
        kv_dtype: DType,
        max_kv_blocks: usize,
        seed: u64,
    ) -> Result<Self> {
        let ep_size = parallel.ep_size.max(1);
        let world = parallel.tp_size * parallel.pp_size * ep_size;
        let mut devices = parallel.devices.clone();
        if devices.len() == 1 && world > 1 {
            let d0 = devices[0];
            devices = vec![d0; world];
        }
        let mut backends = Vec::with_capacity(world);
        for &d in &devices {
            backends.push(make_backend(d)?);
        }
        let mut tps = Vec::with_capacity(parallel.pp_size * ep_size);
        for _ in 0..(parallel.pp_size * ep_size) {
            if parallel.tp_size == 1 {
                tps.push(vec![Arc::new(SingleDeviceComm) as Arc<dyn Communicator>]);
            } else {
                tps.push(
                    LocalChannelComm::new_world(parallel.tp_size)
                        .into_iter()
                        .map(|c| c as Arc<dyn Communicator>)
                        .collect(),
                );
            }
        }
        let mut pps = Vec::with_capacity(parallel.tp_size * ep_size);
        for _ in 0..(parallel.tp_size * ep_size) {
            if parallel.pp_size == 1 {
                pps.push(vec![Arc::new(SingleDeviceComm) as Arc<dyn Communicator>]);
            } else {
                pps.push(
                    LocalChannelComm::new_world(parallel.pp_size)
                        .into_iter()
                        .map(|c| c as Arc<dyn Communicator>)
                        .collect(),
                );
            }
        }
        let mut eps = Vec::with_capacity(parallel.pp_size * parallel.tp_size);
        for _ in 0..(parallel.pp_size * parallel.tp_size) {
            if ep_size == 1 {
                eps.push(vec![Arc::new(SingleDeviceComm) as Arc<dyn Communicator>]);
            } else {
                eps.push(
                    LocalChannelComm::new_world(ep_size)
                        .into_iter()
                        .map(|c| c as Arc<dyn Communicator>)
                        .collect(),
                );
            }
        }
        let mut workers = Vec::with_capacity(world);
        for pp_r in 0..parallel.pp_size {
            for ep_r in 0..ep_size {
                for tp_r in 0..parallel.tp_size {
                    let idx = (pp_r * ep_size + ep_r) * parallel.tp_size + tp_r;
                    let backend = Arc::clone(&backends[idx]);
                    let model = DecoderTransformer::from_synthetic_with_ep(
                        config.clone(),
                        Arc::clone(&backend),
                        Arc::clone(&tps[pp_r * ep_size + ep_r][tp_r]),
                        Arc::clone(&pps[ep_r * parallel.tp_size + tp_r][pp_r]),
                        Arc::clone(&eps[pp_r * parallel.tp_size + tp_r][ep_r]),
                        seed,
                    )?;
                    let layer_specs = model.kv_layer_specs();
                    let kv_pool = KvBlockPool::allocate_per_layer(
                        backend.as_ref(),
                        &layer_specs,
                        max_kv_blocks,
                        DEFAULT_BLOCK_SIZE,
                        kv_dtype,
                    )?;
                    workers.push((model, backend, kv_pool));
                }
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
        let (mbs, out_maps) = split_batch_into_microbatches(batch, self.pp_size);
        // Pipelined dispatch: push all micro-batches across workers back-to-back
        for mb in &mbs {
            for tx in &self.cmd_txs {
                tx.send(WorkerCmd::Forward(mb.clone()))
                    .map_err(|e| RinferError::CommError(e.to_string()))?;
            }
        }
        let vocab = self.config.vocab_size;
        let total_outs = batch.last_token_indices.len();
        let mut combined = vec![0.0f32; total_outs * vocab];
        for (m_idx, out_map) in out_maps.iter().enumerate() {
            let mut mb_logits = None;
            for rx in &self.res_rxs {
                let r = rx.recv().map_err(|e| RinferError::CommError(e.to_string()))??;
                if let WorkerResp::Logits(Some(v)) = r {
                    mb_logits = Some(v);
                }
            }
            let v = mb_logits.ok_or_else(|| {
                RinferError::CommError(format!("micro-batch {m_idx}: no rank returned logits"))
            })?;
            for (local_i, &orig_i) in out_map.iter().enumerate() {
                combined[orig_i * vocab..(orig_i + 1) * vocab]
                    .copy_from_slice(&v[local_i * vocab..(local_i + 1) * vocab]);
            }
        }
        Ok(combined)
    }

    fn forward_batch_greedy(&mut self, batch: &ForwardBatch) -> Result<Vec<u32>> {
        let (mbs, out_maps) = split_batch_into_microbatches(batch, self.pp_size);
        for mb in &mbs {
            for tx in &self.cmd_txs {
                tx.send(WorkerCmd::ForwardGreedy(mb.clone()))
                    .map_err(|e| RinferError::CommError(e.to_string()))?;
            }
        }
        let total_outs = batch.last_token_indices.len();
        let mut combined = vec![0u32; total_outs];
        for (m_idx, out_map) in out_maps.iter().enumerate() {
            let mut mb_ids = None;
            for rx in &self.res_rxs {
                let r = rx.recv().map_err(|e| RinferError::CommError(e.to_string()))??;
                if let WorkerResp::Greedy(Some(ids)) = r {
                    mb_ids = Some(ids);
                }
            }
            let ids = mb_ids.ok_or_else(|| {
                RinferError::CommError(format!("micro-batch {m_idx}: no rank returned greedy ids"))
            })?;
            for (local_i, &orig_i) in out_map.iter().enumerate() {
                combined[orig_i] = ids[local_i];
            }
        }
        Ok(combined)
    }

    fn embed_tokens_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let (tx, rx) = bounded(1);
        self.cmd_txs[0]
            .send(WorkerCmd::EmbedTokens(token_ids.to_vec(), tx))
            .map_err(|e| RinferError::CommError(e.to_string()))?;
        rx.recv().map_err(|e| RinferError::CommError(e.to_string()))?
    }

    fn swap_out_seq(&mut self, seq_id: u64, blocks: &[u32]) -> Result<()> {
        for tx in &self.cmd_txs {
            tx.send(WorkerCmd::SwapOut {
                seq_id,
                blocks: blocks.to_vec(),
            })
            .map_err(|e| RinferError::CommError(e.to_string()))?;
        }
        for rx in &self.res_rxs {
            let _ = rx.recv().map_err(|e| RinferError::CommError(e.to_string()))??;
        }
        Ok(())
    }

    fn swap_in_seq(&mut self, seq_id: u64, blocks: &[u32]) -> Result<()> {
        for tx in &self.cmd_txs {
            tx.send(WorkerCmd::SwapIn {
                seq_id,
                blocks: blocks.to_vec(),
            })
            .map_err(|e| RinferError::CommError(e.to_string()))?;
        }
        for rx in &self.res_rxs {
            let _ = rx.recv().map_err(|e| RinferError::CommError(e.to_string()))??;
        }
        Ok(())
    }

    fn free_seq_state(&mut self, seq_id: u64) {
        for tx in &self.cmd_txs {
            let _ = tx.send(WorkerCmd::FreeSeqState(seq_id));
        }
    }

    fn release_scratchpad(&mut self) {
        for tx in &self.cmd_txs {
            let _ = tx.send(WorkerCmd::ReleaseScratchpad);
        }
    }

    fn load_lora_adapter(&mut self, name: String, path: &std::path::Path) -> Result<u32> {
        for tx in &self.cmd_txs {
            tx.send(WorkerCmd::LoadLora {
                name: name.clone(),
                path: path.to_path_buf(),
            })
            .map_err(|e| RinferError::CommError(e.to_string()))?;
        }
        let mut id = 0u32;
        for rx in &self.res_rxs {
            let r = rx.recv().map_err(|e| RinferError::CommError(e.to_string()))??;
            if let WorkerResp::LoraId(v) = r {
                id = v;
            }
        }
        self.lora_map.insert(name, id);
        Ok(id)
    }

    fn unload_lora_adapter(&mut self, name: &str) -> Result<bool> {
        for tx in &self.cmd_txs {
            tx.send(WorkerCmd::UnloadLora(name.to_string()))
                .map_err(|e| RinferError::CommError(e.to_string()))?;
        }
        for rx in &self.res_rxs {
            let _ = rx.recv().map_err(|e| RinferError::CommError(e.to_string()))??;
        }
        Ok(self.lora_map.remove(name).is_some())
    }

    fn list_lora_adapters(&self) -> Vec<String> {
        let mut v: Vec<String> = self.lora_map.keys().cloned().collect();
        v.sort();
        v
    }

    fn resolve_lora_id(&self, name: &str) -> Option<u32> {
        self.lora_map.get(name).copied()
    }
    fn forward_hidden_states(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        for tx in &self.cmd_txs {
            tx.send(WorkerCmd::ForwardHiddenStates(token_ids.to_vec()))
                .map_err(|e| RinferError::CommError(e.to_string()))?;
        }
        let mut out = None;
        for rx in &self.res_rxs {
            if let WorkerResp::HiddenStates(Some(h)) =
                rx.recv().map_err(|e| RinferError::CommError(e.to_string()))??
            {
                out = Some(h);
            }
        }
        out.ok_or_else(|| RinferError::CommError("no rank returned hidden states".into()))
    }
    fn forward_classify(&mut self, token_ids: &[u32], _token_type_ids: Option<&[u32]>) -> Result<Vec<f32>> {
        for tx in &self.cmd_txs {
            tx.send(WorkerCmd::ForwardScore(token_ids.to_vec()))
                .map_err(|e| RinferError::CommError(e.to_string()))?;
        }
        let mut out = None;
        for rx in &self.res_rxs {
            if let WorkerResp::Score(Some(s)) =
                rx.recv().map_err(|e| RinferError::CommError(e.to_string()))??
            {
                out = Some(s);
            }
        }
        out.ok_or_else(|| RinferError::Unsupported("decoder model has no score/classifier head".into()))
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
        // If all devices are distinct CUDA devices, extract their exact streams for NCCL!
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
                let mut tp_comms: Vec<Vec<Arc<dyn Communicator>>> = Vec::with_capacity(pp_size);
                for pp_r in 0..pp_size {
                    if tp_size == 1 {
                        tp_comms.push(vec![Arc::new(SingleDeviceComm)]);
                    } else {
                        let streams = (0..tp_size)
                            .map(|tp_r| {
                                let idx = pp_r * tp_size + tp_r;
                                let cb = backends[idx]
                                    .as_any()
                                    .downcast_ref::<rinfer_cuda::CudaBackend>()
                                    .ok_or_else(|| {
                                        RinferError::CommError(
                                            "expected CudaBackend for NCCL TP comm".into(),
                                        )
                                    })?;
                                Ok(cb.stream())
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
                                let cb = backends[idx]
                                    .as_any()
                                    .downcast_ref::<rinfer_cuda::CudaBackend>()
                                    .ok_or_else(|| {
                                        RinferError::CommError(
                                            "expected CudaBackend for NCCL PP comm".into(),
                                        )
                                    })?;
                                Ok(cb.stream())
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
