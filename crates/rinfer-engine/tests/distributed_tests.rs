use rinfer_core::{
    ComputeBackend, DType, RopeScaling, RopeStyle, SingleDeviceComm,
};
use rinfer_cpu::CpuBackend;
use rinfer_engine::distributed::{build_2d_comms, ModelExecutor, MultiDeviceExecutor, SingleDeviceExecutor};
use rinfer_engine::scheduler::{ActiveSequence, ContinuousScheduler};
use rinfer_engine::{SamplerState, SamplingParams, StopStringMatcher};
use rinfer_kv::KvBlockPool;
use rinfer_models::{DecoderTransformer, ForwardBatch, HiddenAct, LayerKind, ModelConfig};
use std::sync::Arc;
use tokio::sync::mpsc;

fn base_cfg() -> ModelConfig {
    ModelConfig {
        model_type: "qwen3".into(),
        architectures: vec!["Qwen3ForCausalLM".into()],
        vocab_size: 64,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 4,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        rms_norm_eps: 1e-6,
        use_qk_norm: true,
        hidden_act: HiddenAct::Silu,
        max_position_embeddings: 256,
        rope_theta: 1_000_000.0,
        rope_style: RopeStyle::NeoX,
        rope_scaling: RopeScaling::None,
        compute_dtype: DType::F32,
        ..Default::default()
    }
}

fn build_multi_exec(
    cfg: &ModelConfig,
    tp: usize,
    pp: usize,
    num_blocks: usize,
    block_size: usize,
    seed: u64,
) -> MultiDeviceExecutor {
    let world = tp * pp;
    let backends: Vec<Arc<dyn ComputeBackend>> =
        (0..world).map(|_| Arc::new(CpuBackend::new()) as _).collect();
    let (tp_comms, pp_comms) = build_2d_comms(&backends, tp, pp).unwrap();
    let mut workers = Vec::with_capacity(world);
    for pp_r in 0..pp {
        for tp_r in 0..tp {
            let idx = pp_r * tp + tp_r;
            let b = Arc::clone(&backends[idx]);
            let m = DecoderTransformer::from_synthetic(
                cfg.clone(),
                Arc::clone(&b),
                Arc::clone(&tp_comms[pp_r][tp_r]),
                Arc::clone(&pp_comms[tp_r][pp_r]),
                seed,
            )
            .unwrap();
            let specs = m.kv_layer_specs();
            let kv = KvBlockPool::allocate_per_layer(&*b, &specs, num_blocks, block_size, cfg.compute_dtype)
                .unwrap();
            workers.push((m, b, kv));
        }
    }
    MultiDeviceExecutor::from_models(workers).unwrap()
}

fn build_single_exec(
    cfg: &ModelConfig,
    num_blocks: usize,
    block_size: usize,
    seed: u64,
) -> SingleDeviceExecutor {
    let b: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
    let comm = Arc::new(SingleDeviceComm);
    let m = DecoderTransformer::from_synthetic(
        cfg.clone(),
        Arc::clone(&b),
        Arc::clone(&comm) as _,
        comm,
        seed,
    )
    .unwrap();
    let specs = m.kv_layer_specs();
    let kv = KvBlockPool::allocate_per_layer(&*b, &specs, num_blocks, block_size, cfg.compute_dtype)
        .unwrap();
    SingleDeviceExecutor::from_parts(m, b, kv)
}

#[test]
fn test_pp_microbatching_multi_seq_exact_parity() {
    let cfg = base_cfg();
    let mut ref_exec = build_single_exec(&cfg, 8, 16, 123);

    // 4 sequences in one batch: 2 prefill sequences + 2 decode sequences
    // Wait: decode sequences need prior context written in blocks 2 and 3.
    let warmup = ForwardBatch {
        total_tokens: 4,
        input_ids: vec![1, 2, 3, 4],
        positions: vec![0, 1, 0, 1],
        slot_mapping: vec![32, 33, 48, 49], // blk 2 slots 0..1, blk 3 slots 0..1
        num_prefill_tokens: 4,
        prefill_seq_ids: vec![10, 11],
        prefill_query_start_loc: vec![0, 2, 4],
        prefill_seq_lens: vec![2, 2],
        prefill_block_tables: vec![2, 3],
        prefill_max_blocks: 1,
        last_token_indices: vec![1, 3],
        ..Default::default()
    };

    let mixed_batch = ForwardBatch {
        total_tokens: 8,
        // 2 prefills (len 3 and len 3) on blks 0, 1 + 2 decodes on blks 2, 3
        input_ids: vec![11, 12, 13, 21, 22, 23, 31, 41],
        positions: vec![0, 1, 2, 0, 1, 2, 2, 2],
        slot_mapping: vec![0, 1, 2, 16, 17, 18, 34, 50],
        num_prefill_tokens: 6,
        prefill_seq_ids: vec![20, 21],
        prefill_query_start_loc: vec![0, 3, 6],
        prefill_seq_lens: vec![3, 3],
        prefill_block_tables: vec![0, 1],
        prefill_max_blocks: 1,
        num_decode_seqs: 2,
        decode_seq_ids: vec![10, 11],
        decode_context_lens: vec![3, 3],
        decode_block_tables: vec![2, 3],
        decode_max_blocks: 1,
        last_token_indices: vec![2, 5, 6, 7],
        ..Default::default()
    };

    let _ = ref_exec.forward_batch(&warmup).unwrap();
    let ref_logits = ref_exec.forward_batch(&mixed_batch).unwrap();
    let ref_greedy = ref_exec.forward_batch_greedy(&ForwardBatch {
        total_tokens: 2,
        input_ids: vec![7, 8],
        positions: vec![3, 3],
        slot_mapping: vec![35, 51],
        num_decode_seqs: 2,
        decode_seq_ids: vec![10, 11],
        decode_context_lens: vec![4, 4],
        decode_block_tables: vec![2, 3],
        decode_max_blocks: 1,
        last_token_indices: vec![0, 1],
        ..Default::default()
    })
    .unwrap();

    for (tp, pp) in [(1usize, 2usize), (2, 2)] {
        let mut exec = build_multi_exec(&cfg, tp, pp, 8, 16, 123);
        let _ = exec.forward_batch(&warmup).unwrap();
        let got_logits = exec.forward_batch(&mixed_batch).unwrap();
        let max_d = ref_logits
            .iter()
            .zip(&got_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_d < 5e-3,
            "PP micro-batch parity tp={tp} pp={pp} failed: max_d={max_d}"
        );

        let got_greedy = exec
            .forward_batch_greedy(&ForwardBatch {
                total_tokens: 2,
                input_ids: vec![7, 8],
                positions: vec![3, 3],
                slot_mapping: vec![35, 51],
                num_decode_seqs: 2,
                decode_seq_ids: vec![10, 11],
                decode_context_lens: vec![4, 4],
                decode_block_tables: vec![2, 3],
                decode_max_blocks: 1,
                last_token_indices: vec![0, 1],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(ref_greedy, got_greedy, "PP greedy mismatch tp={tp} pp={pp}");
    }
}

#[test]
fn test_distributed_kv_swap_and_hybrid_state_cleanup() {
    let mut cfg = base_cfg();
    cfg.model_type = "qwen3_5_text".into();
    cfg.layer_types = vec![
        LayerKind::GatedDeltaNet,
        LayerKind::FullAttention,
        LayerKind::GatedDeltaNet,
        LayerKind::FullAttention,
    ];
    cfg.linear_num_key_heads = 2;
    cfg.linear_num_value_heads = 4;
    cfg.linear_key_head_dim = 8;
    cfg.linear_value_head_dim = 8;
    cfg.linear_conv_kernel_dim = 4;

    // Tiny pool of 4 blocks (block_size=4) so 2 sequences requiring 3+3 blocks force swap preemption!
    let mut sched = ContinuousScheduler::new(4, 16, 4, 4, false);
    let mut exec = build_multi_exec(&cfg, 2, 2, 4, 4, 999);

    let mk_seq = |seq_id: u64, toks: Vec<u32>| {
        let (tx, _rx) = mpsc::unbounded_channel();
        ActiveSequence {
            seq_id,
            prompt_tokens: toks.clone(),
            generated_tokens: Vec::new(),
            num_computed_tokens: 0,
            multimodal: None,
            params: SamplingParams {
                temperature: 0.0,
                max_tokens: 8,
                ..Default::default()
            },
            sampler: SamplerState::new(Some(1), &toks),
            stop_matcher: StopStringMatcher::new(vec![]),
            guided: None,
            pending_forced_tokens: Vec::new(),
            lora_id: None,
            tx,
            admitted_at: std::time::Instant::now(),
            first_token_at: None,
        }
    };

    // Seq 1 needs 2 blocks initially (7 toks -> 2 blocks, grows to 3rd block after 1 decode).
    // Seq 2 needs 2 blocks initially (8 toks -> 2 blocks). Together 4 blocks = 100% full!
    sched.enqueue(mk_seq(1, vec![5, 6, 7, 8, 9, 10, 11]));
    sched.enqueue(mk_seq(2, vec![15, 16, 17, 18, 19, 20, 21, 22]));

    let step1 = sched.schedule_step(&mut exec).unwrap().unwrap();
    let greedy1 = exec.forward_batch_greedy(&step1.batch).unwrap();
    for (sid, nc) in step1.prefill_progress {
        if let Some(s) = sched.running.iter_mut().find(|x| x.seq_id == sid) {
            s.num_computed_tokens = nc;
        }
    }
    for (i, sid) in step1.output_seq_ids.iter().enumerate() {
        if let Some(s) = sched.running.iter_mut().find(|x| x.seq_id == *sid) {
            s.generated_tokens.push(greedy1[i]);
        }
    }

    // Step 2: Seq 2 hits pos=8 (needs block 3 -> 0 free blocks!), forcing preemption swap_out of victim (Seq 2 or Seq 1)!
    let step2 = sched.schedule_step(&mut exec).unwrap().unwrap();
    assert_eq!(sched.swapped.len(), 1, "expected 1 swapped sequence under block pressure");
    let _ = exec.forward_batch_greedy(&step2.batch).unwrap();

    let mid_counts = exec.worker_hybrid_state_counts().unwrap();
    assert!(mid_counts.iter().all(|&c| c >= 1), "expected active hybrid state on all workers: {mid_counts:?}");

    // Finish active running sequence to free its blocks, allowing swap_in to restore the preempted seq!
    let finished_sid = sched.running.pop().unwrap().seq_id;
    sched.kv_mgr.free_sequence(finished_sid);
    exec.free_seq_state(finished_sid);

    let step3 = sched.schedule_step(&mut exec).unwrap().unwrap();
    assert!(sched.swapped.is_empty(), "swapped sequence should swap back in once blocks free");
    let greedy3 = exec.forward_batch_greedy(&step3.batch).unwrap();
    assert_eq!(greedy3.len(), 1);

    let last_sid = sched.running.pop().unwrap().seq_id;
    sched.kv_mgr.free_sequence(last_sid);
    exec.free_seq_state(last_sid);
    let final_counts = exec.worker_hybrid_state_counts().unwrap();
    assert_eq!(final_counts, vec![0; 4], "expected all worker hybrid states freed: {final_counts:?}");
}

#[test]
fn test_multi_gpu_tp2_moe_and_mla_exact_parity() {
    for (label, cfg) in [
        (
            "SparseMoE",
            ModelConfig {
                model_type: "qwen3_moe".into(),
                num_experts: 4,
                num_experts_per_tok: 2,
                moe_intermediate_size: Some(32),
                shared_expert_intermediate_size: Some(32),
                num_shared_experts: 1,
                ..base_cfg()
            },
        ),
        (
            "MLA",
            ModelConfig {
                model_type: "deepseek_v3".into(),
                num_key_value_heads: 4,
                q_lora_rank: Some(16),
                kv_lora_rank: Some(16),
                qk_nope_head_dim: 8,
                qk_rope_head_dim: 8,
                v_head_dim: 16,
                layer_types: vec![LayerKind::MultiHeadLatentAttn; 4],
                ..base_cfg()
            },
        ),
    ] {
        let mut s_exec = build_single_exec(&cfg, 4, 16, 404);
        let mut m_exec = build_multi_exec(&cfg, 2, 1, 4, 16, 404);
        let batch = ForwardBatch {
            total_tokens: 4,
            input_ids: vec![3, 19, 41, 7],
            positions: vec![0, 1, 2, 3],
            slot_mapping: vec![0, 1, 2, 3],
            num_prefill_tokens: 4,
            prefill_seq_ids: vec![1],
            prefill_query_start_loc: vec![0, 4],
            prefill_seq_lens: vec![4],
            prefill_block_tables: vec![0],
            prefill_max_blocks: 1,
            last_token_indices: vec![3],
            ..Default::default()
        };
        let r_l = s_exec.forward_batch(&batch).unwrap();
        let m_l = m_exec.forward_batch(&batch).unwrap();
        let max_d = r_l
            .iter()
            .zip(&m_l)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 5e-3, "{label} TP=2 parity failed: max_d={max_d}");
    }
}

#[cfg(feature = "nccl")]
#[test]
fn test_cuda_nccl_tp2_and_pp2_multi_gpu_parity() {
    use rinfer_core::DeviceId;
    use rinfer_engine::distributed::make_backend;

    let b0 = match make_backend(DeviceId::Cuda(0)) {
        Ok(b) => b,
        Err(e) => {
            if std::env::var("RINFER_REQUIRE_MULTI_GPU").as_deref() == Ok("1") {
                panic!("CUDA device 0 required: {e}");
            }
            return;
        }
    };
    let b1 = match make_backend(DeviceId::Cuda(1)) {
        Ok(b) => b,
        Err(e) => {
            if std::env::var("RINFER_REQUIRE_MULTI_GPU").as_deref() == Ok("1") {
                panic!("CUDA device 1 required for NCCL TP/PP test: {e}");
            }
            eprintln!("skipping test_cuda_nccl_tp2_and_pp2_multi_gpu_parity (only 1 GPU): {e}");
            return;
        }
    };
    let backends = vec![b0, b1];

    // 1. Real 2-GPU NCCL TP=2 parity across Dense Qwen3, SparseMoE, and MLA
    let mut cfg_dense = base_cfg();
    cfg_dense.compute_dtype = DType::BF16;
    let mut cfg_moe = ModelConfig {
        model_type: "qwen3_moe".into(),
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: Some(32),
        shared_expert_intermediate_size: Some(32),
        num_shared_experts: 1,
        ..base_cfg()
    };
    cfg_moe.compute_dtype = DType::BF16;
    let mut cfg_mla = ModelConfig {
        model_type: "deepseek_v3".into(),
        num_key_value_heads: 4,
        q_lora_rank: Some(16),
        kv_lora_rank: Some(16),
        qk_nope_head_dim: 8,
        qk_rope_head_dim: 8,
        v_head_dim: 16,
        layer_types: vec![LayerKind::MultiHeadLatentAttn; 4],
        ..base_cfg()
    };
    cfg_mla.compute_dtype = DType::BF16;

    let tp_batch = ForwardBatch {
        total_tokens: 4,
        input_ids: vec![3, 19, 41, 7],
        positions: vec![0, 1, 2, 3],
        slot_mapping: vec![0, 1, 2, 3],
        num_prefill_tokens: 4,
        prefill_seq_ids: vec![1],
        prefill_query_start_loc: vec![0, 4],
        prefill_seq_lens: vec![4],
        prefill_block_tables: vec![0],
        prefill_max_blocks: 1,
        last_token_indices: vec![3],
        ..Default::default()
    };

    for (label, cfg) in [("Dense", &cfg_dense), ("SparseMoE", &cfg_moe), ("MLA", &cfg_mla)] {
        let mut ref_exec = build_single_exec(cfg, 4, 16, 404);
        let ref_logits = ref_exec.forward_batch(&tp_batch).unwrap();
        let ref_greedy = ref_exec.forward_batch_greedy(&tp_batch).unwrap();

        let (tp_comms, pp_comms) = build_2d_comms(&backends, 2, 1).unwrap();
        let mut workers = Vec::with_capacity(2);
        for tp_r in 0..2 {
            let b = Arc::clone(&backends[tp_r]);
            let m = DecoderTransformer::from_synthetic(
                cfg.clone(),
                Arc::clone(&b),
                Arc::clone(&tp_comms[0][tp_r]),
                Arc::clone(&pp_comms[tp_r][0]),
                404,
            )
            .unwrap();
            let specs = m.kv_layer_specs();
            let kv = KvBlockPool::allocate_per_layer(&*b, &specs, 4, 16, cfg.compute_dtype).unwrap();
            workers.push((m, b, kv));
        }
        let mut nccl_exec = MultiDeviceExecutor::from_models(workers).unwrap();
        let got_logits = nccl_exec.forward_batch(&tp_batch).unwrap();
        let got_greedy = nccl_exec.forward_batch_greedy(&tp_batch).unwrap();
        let max_d = ref_logits
            .iter()
            .zip(&got_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 5e-2, "NCCL TP=2 {label} parity failed: max_d={max_d}");
        assert_eq!(ref_greedy, got_greedy, "NCCL TP=2 {label} greedy mismatch");
    }

    // 2. Real 2-GPU NCCL PP=2 micro-batched multi-seq prefill + decode parity
    let warmup = ForwardBatch {
        total_tokens: 4,
        input_ids: vec![1, 2, 3, 4],
        positions: vec![0, 1, 0, 1],
        slot_mapping: vec![32, 33, 48, 49],
        num_prefill_tokens: 4,
        prefill_seq_ids: vec![10, 11],
        prefill_query_start_loc: vec![0, 2, 4],
        prefill_seq_lens: vec![2, 2],
        prefill_block_tables: vec![2, 3],
        prefill_max_blocks: 1,
        last_token_indices: vec![1, 3],
        ..Default::default()
    };
    let mixed_batch = ForwardBatch {
        total_tokens: 8,
        input_ids: vec![11, 12, 13, 21, 22, 23, 31, 41],
        positions: vec![0, 1, 2, 0, 1, 2, 2, 2],
        slot_mapping: vec![0, 1, 2, 16, 17, 18, 34, 50],
        num_prefill_tokens: 6,
        prefill_seq_ids: vec![20, 21],
        prefill_query_start_loc: vec![0, 3, 6],
        prefill_seq_lens: vec![3, 3],
        prefill_block_tables: vec![0, 1],
        prefill_max_blocks: 1,
        num_decode_seqs: 2,
        decode_seq_ids: vec![10, 11],
        decode_context_lens: vec![3, 3],
        decode_block_tables: vec![2, 3],
        decode_max_blocks: 1,
        last_token_indices: vec![2, 5, 6, 7],
        ..Default::default()
    };
    let mut ref_pp = build_single_exec(&cfg_dense, 8, 16, 123);
    let _ = ref_pp.forward_batch(&warmup).unwrap();
    let ref_pp_logits = ref_pp.forward_batch(&mixed_batch).unwrap();

    let (tp_comms, pp_comms) = build_2d_comms(&backends, 1, 2).unwrap();
    let mut workers = Vec::with_capacity(2);
    for pp_r in 0..2 {
        let b = Arc::clone(&backends[pp_r]);
        let m = DecoderTransformer::from_synthetic(
            cfg_dense.clone(),
            Arc::clone(&b),
            Arc::clone(&tp_comms[pp_r][0]),
            Arc::clone(&pp_comms[0][pp_r]),
            123,
        )
        .unwrap();
        let specs = m.kv_layer_specs();
        let kv = KvBlockPool::allocate_per_layer(&*b, &specs, 8, 16, cfg_dense.compute_dtype).unwrap();
        workers.push((m, b, kv));
    }
    let mut nccl_pp = MultiDeviceExecutor::from_models(workers).unwrap();
    let _ = nccl_pp.forward_batch(&warmup).unwrap();
    let got_pp_logits = nccl_pp.forward_batch(&mixed_batch).unwrap();
    let max_pp = ref_pp_logits
        .iter()
        .zip(&got_pp_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_pp < 5e-2, "NCCL PP=2 micro-batch parity failed: max_pp={max_pp}");
}

#[test]
fn test_m6_expert_parallelism_ep2_vs_ep1_parity() {
    use rinfer_core::DeviceId;
    use rinfer_engine::ParallelConfig;

    let cfg = ModelConfig {
        model_type: "qwen3_moe".into(),
        num_hidden_layers: 2,
        hidden_size: 32,
        intermediate_size: 64,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: Some(32),
        shared_expert_intermediate_size: Some(32),
        compute_dtype: DType::F32,
        ..base_cfg()
    };

    let par1 = ParallelConfig {
        tp_size: 1,
        pp_size: 1,
        ep_size: 1,
        devices: vec![DeviceId::Cpu],
        ..Default::default()
    };
    let par2 = ParallelConfig {
        tp_size: 1,
        pp_size: 1,
        ep_size: 2,
        devices: vec![DeviceId::Cpu, DeviceId::Cpu],
        ..Default::default()
    };

    let mut exec_ep1 = MultiDeviceExecutor::from_synthetic_with_ep(cfg.clone(), &par1, DType::F32, 8, 777).unwrap();
    let mut exec_ep2 = MultiDeviceExecutor::from_synthetic_with_ep(cfg, &par2, DType::F32, 8, 777).unwrap();

    let batch = ForwardBatch {
        total_tokens: 4,
        input_ids: vec![2, 9, 17, 25],
        positions: vec![0, 1, 2, 3],
        slot_mapping: vec![0, 1, 2, 3],
        num_prefill_tokens: 4,
        prefill_seq_ids: vec![1],
        prefill_query_start_loc: vec![0, 4],
        prefill_seq_lens: vec![4],
        prefill_block_tables: vec![0],
        prefill_max_blocks: 1,
        last_token_indices: vec![3],
        ..Default::default()
    };
    let l1 = exec_ep1.forward_batch(&batch).unwrap();
    let l2 = exec_ep2.forward_batch(&batch).unwrap();
    let max_d = l1.iter().zip(&l2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_d < 1e-4, "EP=2 vs EP=1 logit diff={max_d}");
}

fn make_synth_engine_for_dist(name: &str, seed: u64) -> rinfer_engine::InferenceEngine {
    use rinfer_engine::{EngineConfig, InferenceEngine, RinferTokenizer};
    use tokenizers::Tokenizer;

    let mut vocab = serde_json::Map::new();
    for i in 0..64usize {
        let tok_name = match i {
            0 => "<unk>".to_string(),
            1 => "<s>".to_string(),
            2 => "</s>".to_string(),
            k => format!("w{k}"),
        };
        vocab.insert(tok_name, serde_json::json!(i));
    }
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" },
        "pre_tokenizer": { "type": "Whitespace" }
    });
    let rtok = Arc::new(RinferTokenizer::from_hf_tokenizer(
        Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap(),
        None,
    ));

    let mut cfg = base_cfg();
    cfg.num_hidden_layers = 2;
    cfg.eos_token_ids = vec![2];
    let cpu = Arc::new(CpuBackend::new());
    let comm = Arc::new(SingleDeviceComm);
    let m = DecoderTransformer::from_synthetic(cfg, cpu.clone(), comm.clone(), comm, seed).unwrap();
    let kv = KvBlockPool::allocate(&*cpu, 2, 16, 2, 16, 16, DType::F32).unwrap();
    InferenceEngine::start_with_executor(
        name.into(),
        Box::new(SingleDeviceExecutor::from_parts(m, cpu, kv)),
        rtok,
        EngineConfig {
            enable_prefix_cache: false,
            ..Default::default()
        },
        None,
        None,
    )
    .unwrap()
}

#[test]
fn test_m6_dp_router_prefix_affinity_and_load_balance() {
    use rinfer_engine::DataParallelRouter;
    use std::sync::atomic::Ordering;

    let e0 = make_synth_engine_for_dist("dp-0", 11);
    let e1 = make_synth_engine_for_dist("dp-1", 22);
    let router = DataParallelRouter::new(vec![e0.handle.clone(), e1.handle.clone()]);

    let first_pick = router.route_for_prefix("System: you are helpful").model_name.clone();
    let second_pick = router.route_for_prefix("System: you are helpful").model_name.clone();
    assert_eq!(first_pick, second_pick, "same prefix must stick to same DP replica");

    // Simulate overload on preferred replica -> router must spill to the idle replica
    let busy = if first_pick == "dp-0" { &e0.handle } else { &e1.handle };
    let idle_name = if first_pick == "dp-0" { "dp-1" } else { "dp-0" };
    busy.metrics.requests_active.store(10, Ordering::Relaxed);
    let spilled = router.route_for_prefix("System: you are helpful").model_name.clone();
    assert_eq!(spilled, idle_name, "overloaded replica must spill to least-loaded peer");
}

#[tokio::test]
async fn test_m6_disaggregated_prefill_decode_tcp_exact_parity() {
    use rinfer_engine::{DecodeKvClient, GenerateRequest, PrefillKvServer, PromptInput};

    let standalone = make_synth_engine_for_dist("standalone", 888);
    let prefill = make_synth_engine_for_dist("prefill", 888);
    let decode = make_synth_engine_for_dist("decode", 888);

    let prompt = vec![1u32, 5, 9, 13, 17, 21];
    let sampling = SamplingParams {
        temperature: 0.0,
        max_tokens: 6,
        ..Default::default()
    };

    // Standalone reference
    let mut rx_ref = standalone
        .handle
        .submit(GenerateRequest {
            prompt: PromptInput::Tokens(prompt.clone()),
            sampling: sampling.clone(),
            ..Default::default()
        })
        .unwrap();
    let mut ref_toks = Vec::new();
    while let Some(d) = rx_ref.recv().await {
        if let Some(tid) = d.token_id {
            ref_toks.push(tid);
        }
        if d.finish_reason.is_some() {
            break;
        }
    }

    // Disaggregated Prefill -> TCP KV Transfer -> Decode
    let srv = PrefillKvServer::spawn("127.0.0.1:0", prefill.handle.clone()).unwrap();
    let mut rx_disagg = DecodeKvClient::decode_remote_prompt(
        &srv.addr.to_string(),
        &decode.handle,
        &prompt,
        sampling,
    )
    .unwrap();
    let mut disagg_toks = Vec::new();
    while let Some(d) = rx_disagg.recv().await {
        if let Some(tid) = d.token_id {
            disagg_toks.push(tid);
        }
        if d.finish_reason.is_some() {
            break;
        }
    }

    assert_eq!(ref_toks.len(), 6);
    assert_eq!(
        disagg_toks, ref_toks,
        "Disaggregated P->D tokens {disagg_toks:?} diverged from standalone {ref_toks:?}"
    );
}
