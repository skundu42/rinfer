use rinfer_core::{
    ComputeBackend, DType, RopeScaling, RopeStyle, SingleDeviceComm,
};
use rinfer_cpu::CpuBackend;
use rinfer_engine::distributed::{build_2d_comms, ModelExecutor, MultiDeviceExecutor};
use rinfer_engine::{
    RinferTokenizer, SamplerState, SamplingParams, StopStringMatcher, sample_next_token,
};
use rinfer_formats::{resolve_model_path, QuantizationConfig};
use rinfer_kv::KvBlockPool;
use rinfer_models::{DecoderTransformer, ForwardBatch, HiddenAct, ModelConfig, TextModel};
use std::sync::Arc;

fn test_cfg() -> ModelConfig {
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
        rms_norm_offset: 0.0,
        use_qk_norm: true,
        attention_bias: false,
        hidden_act: HiddenAct::Silu,
        tie_word_embeddings: false,
        max_position_embeddings: 256,
        rope_theta: 1_000_000.0,
        rope_style: RopeStyle::NeoX,
        rope_scaling: RopeScaling::None,
        sliding_window: None,
        logit_softcap: None,
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
        compute_dtype: DType::F32,
        default_temperature: 0.0,
        default_top_p: 1.0,
        default_top_k: 0,
        quant_cfg: QuantizationConfig::default(),
        image_token_id: None,
        vision_start_token_id: None,
        vision_end_token_id: None,
        ..Default::default()
    }
}

#[test]
fn test_sampler_and_stop_matcher() {
    let logits = vec![0.1, 0.2, 5.0, 0.3];
    let mut st = SamplerState::new(Some(7), &[0]);
    let greedy = SamplingParams {
        temperature: 0.0,
        ..Default::default()
    };
    assert_eq!(sample_next_token(&logits, &greedy, &mut st), 2);

    let mut m = StopStringMatcher::new(vec!["<|im_end|>".into()]);
    let a = m.push("hello ");
    let b = m.push("<|im_");
    let c = m.push("end|>world");
    let total = format!("{a}{b}{c}");
    assert_eq!(total, "hello ");
    assert_eq!(m.hit_stop.as_deref(), Some("<|im_end|>"));
}

#[test]
fn test_multi_gpu_tp_pp_2x2_exact_parity() {
    let cfg = test_cfg();
    let cpu: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
    let single_comm = Arc::new(SingleDeviceComm);
    let m_single = DecoderTransformer::from_synthetic(
        cfg.clone(),
        Arc::clone(&cpu),
        Arc::clone(&single_comm) as _,
        Arc::clone(&single_comm) as _,
        777,
    )
    .unwrap();
    let mut kv_single = KvBlockPool::allocate(&*cpu, 4, 4, 2, 16, 16, DType::F32).unwrap();

    let batch = ForwardBatch {
        total_tokens: 4,
        input_ids: vec![5, 12, 29, 3],
        input_embeds_f32: None,
        positions: vec![0, 1, 2, 3],
        positions_3d: None,
        slot_mapping: vec![0, 1, 2, 3],
        num_prefill_tokens: 4,
        prefill_query_start_loc: vec![0, 4],
        prefill_seq_lens: vec![4],
        prefill_block_tables: vec![0],
        prefill_max_blocks: 1,
        num_decode_seqs: 0,
        decode_context_lens: vec![],
        decode_block_tables: vec![],
        decode_max_blocks: 0,
        last_token_indices: vec![3],
        cow_copies: vec![],
        ..Default::default()
    };

    let ref_t = m_single.forward(&batch, &mut kv_single).unwrap();
    let ref_logits: Vec<f32> = bytemuck::cast_slice(&cpu.copy_to_host(&ref_t).unwrap()).to_vec();

    // Test TP=2, PP=2, and TP=2 x PP=2
    for (tp, pp) in [(2usize, 1usize), (1, 2), (2, 2)] {
        let world = tp * pp;
        let backends: Vec<Arc<dyn ComputeBackend>> =
            (0..world).map(|_| Arc::new(CpuBackend::new()) as _).collect();
        let (tp_comms, pp_comms) = build_2d_comms(&backends, tp, pp).unwrap();
        let mut workers = Vec::new();
        for pp_r in 0..pp {
            for tp_r in 0..tp {
                let idx = pp_r * tp + tp_r;
                let b = Arc::clone(&backends[idx]);
                let m = DecoderTransformer::from_synthetic(
                    cfg.clone(),
                    Arc::clone(&b),
                    Arc::clone(&tp_comms[pp_r][tp_r]),
                    Arc::clone(&pp_comms[tp_r][pp_r]),
                    777,
                )
                .unwrap();
                let kv = KvBlockPool::allocate(
                    b.as_ref(),
                    m.num_local_layers(),
                    4,
                    m.num_local_kv_heads(),
                    16,
                    16,
                    DType::F32,
                )
                .unwrap();
                workers.push((m, b, kv));
            }
        }
        let mut exec = MultiDeviceExecutor::from_models(workers).unwrap();
        let dist_logits = exec.forward_batch(&batch).unwrap();
        let max_d = ref_logits
            .iter()
            .zip(&dist_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 1e-4, "tp={tp} pp={pp} max_diff={max_d}");
    }
}

#[test]
fn test_real_qwen3_chat_template_if_cached() {
    if let Ok(resolved) = resolve_model_path("Qwen/Qwen3-0.6B") {
        let tok = RinferTokenizer::load(&resolved).unwrap();
        let msgs = vec![rinfer_engine::ChatMessage {
            role: "user".into(),
            content: "Hello!".into(),
        }];
        let rendered = tok.render_chat_template(&msgs, true, Some(false));
        assert!(rendered.contains("<|im_start|>user\nHello!<|im_end|>"));
        assert!(rendered.contains("<|im_start|>assistant"));
        let ids = tok.encode(&rendered, false).unwrap();
        assert!(!ids.is_empty());
    }
}

#[tokio::test]
async fn test_vlm_embedding_merge_mrope_and_apc_mm_hash() {
    use rinfer_engine::{EngineConfig, GenerateRequest, InferenceEngine, PromptInput, SingleDeviceExecutor};
    use rinfer_vision::{QwenVlVisionConfig, QwenVlVisionEncoder};
    use tokenizers::Tokenizer;

    let make_png = |r: u8, g: u8, b: u8| -> Vec<u8> {
        let mut img = image::RgbImage::new(112, 112);
        for px in img.pixels_mut() {
            *px = image::Rgb([r, g, b]);
        }
        let mut out = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
            .unwrap();
        out
    };

    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": { "<unk>": 0, "<s>": 1, "</s>": 2, "describe": 3, "<|image_pad|>": 15 },
            "unk_token": "<unk>"
        },
        "pre_tokenizer": { "type": "Whitespace" }
    });
    let tok = Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap();
    let rtok = Arc::new(RinferTokenizer::from_hf_tokenizer(tok, None));

    let mut cfg = test_cfg();
    cfg.num_hidden_layers = 2;
    cfg.head_dim = 16;
    cfg.rope_scaling = RopeScaling::MRope {
        sections: [4, 2, 2],
        interleaved: false,
    };
    cfg.image_token_id = Some(15);

    let cpu = Arc::new(CpuBackend::new());
    let comm = Arc::new(SingleDeviceComm);
    let model = DecoderTransformer::from_synthetic(
        cfg.clone(),
        cpu.clone(),
        comm.clone(),
        comm,
        123,
    )
    .unwrap();
    let kv_pool = KvBlockPool::allocate(&*cpu, 2, 16, 2, 16, 16, DType::F32).unwrap();
    let exec = Box::new(SingleDeviceExecutor::from_parts(
        model,
        cpu.clone(),
        kv_pool,
    ));

    let vis_cfg = QwenVlVisionConfig {
        depth: 1,
        hidden_size: 32,
        out_hidden_size: 32,
        intermediate_size: 64,
        num_heads: 4,
        in_chans: 3,
        patch_size: 14,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        hidden_act: "silu".into(),
        fullatt_block_indexes: vec![0],
        window_size: 112,
    };
    let vision: Arc<dyn rinfer_models::VisionEncoder> = Arc::new(
        rinfer_vision::VisionModel::QwenVl(
            QwenVlVisionEncoder::from_synthetic(vis_cfg, &*cpu, DType::F32).unwrap(),
        ),
    );

    let engine = InferenceEngine::start_with_executor(
        "synthetic-vlm".into(),
        exec,
        rtok,
        EngineConfig {
            enable_prefix_cache: true,
            ..Default::default()
        },
        Some(vision),
        None,
    )
    .unwrap();

    let img_a = make_png(200, 10, 10);
    let img_b = make_png(10, 200, 10);

    for img in [&img_a, &img_a, &img_b] {
        let mut rx = engine
            .handle
            .submit(GenerateRequest {
                prompt: PromptInput::Tokens(vec![1, 15, 3]),
                images: vec![img.clone()],
                sampling: SamplingParams {
                    temperature: 0.0,
                    max_tokens: 3,
                    ..Default::default()
                },
            })
            .unwrap();
        let mut toks = 0;
        while let Some(d) = rx.recv().await {
            toks = d.completion_tokens;
            if d.finish_reason.is_some() {
                break;
            }
        }
        assert!(toks >= 1);
    }

    let kv_stats = *engine.handle.metrics.kv_stats.read();
    assert!(
        kv_stats.prefix_queries >= 3 && kv_stats.prefix_hits >= 1,
        "expected APC queries>=3 and hits>=1, got {kv_stats:?}"
    );
}
