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
                ..Default::default()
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

#[tokio::test]
async fn test_guided_outputs_json_regex_and_choice() {
    use rinfer_engine::{EngineConfig, GenerateRequest, InferenceEngine, PromptInput, SingleDeviceExecutor};
    use tokenizers::Tokenizer;

    let mut vocab = serde_json::Map::new();
    let tokens = [
        "<unk>", "<s>", "</s>", "{", "}", "\"", ":", ",", "name", "age", "alice", "bob", "1", "2",
        "true", "false", "ok", "yes", "no",
    ];
    for (i, t) in tokens.iter().enumerate() {
        vocab.insert((*t).to_string(), serde_json::json!(i));
    }
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        },
        "pre_tokenizer": { "type": "Whitespace" },
        "decoder": { "type": "Fuse" }
    });
    let tok = Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap();
    let rtok = Arc::new(RinferTokenizer::from_hf_tokenizer(tok, None));

    let mut cfg = test_cfg();
    cfg.vocab_size = tokens.len();
    cfg.num_hidden_layers = 2;

    let cpu = Arc::new(CpuBackend::new());
    let comm = Arc::new(SingleDeviceComm);
    let model = DecoderTransformer::from_synthetic(cfg.clone(), cpu.clone(), comm.clone(), comm, 55).unwrap();
    let kv_pool = KvBlockPool::allocate(&*cpu, 2, 16, 2, 16, 16, DType::F32).unwrap();
    let exec = Box::new(SingleDeviceExecutor::from_parts(model, cpu, kv_pool));

    let engine = InferenceEngine::start_with_executor(
        "guided-synth".into(),
        exec,
        rtok,
        EngineConfig {
            enable_prefix_cache: false,
            ..Default::default()
        },
        None,
        None,
    )
    .unwrap();

    // 1. JSON Schema guided generation (bounded enum values ensure untrained synth weights terminate < 32 toks)
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": { "type": "string", "enum": ["alice", "bob"] },
            "age": { "type": "integer", "enum": [1, 2] }
        },
        "required": ["name", "age"]
    });
    let mut rx = engine
        .handle
        .submit(GenerateRequest {
            prompt: PromptInput::Tokens(vec![1, 8]),
            images: vec![],
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 32,
                guided_json: Some(schema),
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
    let mut json_text = String::new();
    while let Some(d) = rx.recv().await {
        json_text.push_str(&d.text);
        if d.finish_reason.is_some() {
            break;
        }
    }
    let parsed: serde_json::Value = serde_json::from_str(json_text.trim())
        .unwrap_or_else(|e| panic!("guided_json must produce valid JSON, got {json_text:?}: {e}"));
    assert!(parsed.get("name").and_then(|v| v.as_str()).is_some(), "missing name in {parsed}");
    assert!(parsed.get("age").and_then(|v| v.as_i64()).is_some(), "missing age in {parsed}");

    // 2. Guided regex
    let mut rx_re = engine
        .handle
        .submit(GenerateRequest {
            prompt: PromptInput::Tokens(vec![1, 8]),
            images: vec![],
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 8,
                guided_regex: Some("(alice|bob):[12]".into()),
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
    let mut re_text = String::new();
    while let Some(d) = rx_re.recv().await {
        re_text.push_str(&d.text);
        if d.finish_reason.is_some() {
            break;
        }
    }
    assert!(
        matches!(re_text.trim(), "alice:1" | "alice:2" | "bob:1" | "bob:2"),
        "unexpected guided_regex output: {re_text:?}"
    );

    // 3. Guided choice
    let mut rx_ch = engine
        .handle
        .submit(GenerateRequest {
            prompt: PromptInput::Tokens(vec![1, 8]),
            images: vec![],
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 8,
                guided_choice: Some(vec!["yes".into(), "no".into()]),
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
    let mut ch_text = String::new();
    while let Some(d) = rx_ch.recv().await {
        ch_text.push_str(&d.text);
        if d.finish_reason.is_some() {
            break;
        }
    }
    assert!(
        ch_text.trim() == "yes" || ch_text.trim() == "no",
        "unexpected guided_choice output: {ch_text:?}"
    );
}

#[tokio::test]
async fn test_speculative_decoding_ngram_and_draft_parity() {
    use rinfer_engine::{
        EngineConfig, GenerateRequest, InferenceEngine, PromptInput, SingleDeviceExecutor,
        SpeculativeConfig,
    };
    use tokenizers::Tokenizer;

    let mut vocab = serde_json::Map::new();
    for i in 0..64usize {
        let name = match i {
            0 => "<unk>".to_string(),
            1 => "<s>".to_string(),
            2 => "</s>".to_string(),
            k => format!("t{k}"),
        };
        vocab.insert(name, serde_json::json!(i));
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

    let mut cfg = test_cfg();
    cfg.num_hidden_layers = 2;
    cfg.eos_token_ids = vec![]; // ensure full max_tokens rollout

    let make_exec = |seed: u64| {
        let cpu = Arc::new(CpuBackend::new());
        let comm = Arc::new(SingleDeviceComm);
        let m = DecoderTransformer::from_synthetic(cfg.clone(), cpu.clone(), comm.clone(), comm, seed).unwrap();
        let kv = KvBlockPool::allocate(&*cpu, 2, 16, 2, 16, 16, DType::F32).unwrap();
        Box::new(SingleDeviceExecutor::from_parts(m, cpu, kv))
    };

    let run_seq = |spec: SpeculativeConfig, with_draft: bool| {
        let target = make_exec(909);
        let draft = if with_draft { Some(make_exec(1234) as Box<dyn ModelExecutor>) } else { None };
        let rtok_c = Arc::clone(&rtok);
        async move {
            let eng = InferenceEngine::start_with_executor_and_spec(
                "spec-test".into(),
                target,
                rtok_c,
                EngineConfig {
                    speculative: spec,
                    enable_prefix_cache: false,
                    ..Default::default()
                },
                None,
                None,
                draft,
            )
            .unwrap();
            let mut rx = eng
                .handle
                .submit(GenerateRequest {
                    prompt: PromptInput::Tokens(vec![1, 5, 6, 7, 8, 5, 6, 7]),
                    images: vec![],
                    sampling: SamplingParams {
                        temperature: 0.0,
                        max_tokens: 12,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .unwrap();
            let mut out_toks = Vec::new();
            while let Some(d) = rx.recv().await {
                if let Some(id) = d.token_id {
                    out_toks.push(id);
                }
                if d.finish_reason.is_some() {
                    break;
                }
            }
            out_toks
        }
    };

    let base_toks = run_seq(SpeculativeConfig::None, false).await;
    let ngram_toks = run_seq(
        SpeculativeConfig::NGram {
            max_lookup: 3,
            num_spec_tokens: 3,
        },
        false,
    )
    .await;
    let draft_toks = run_seq(
        SpeculativeConfig::DraftModel {
            model: "synthetic-draft".into(),
            num_spec_tokens: 3,
        },
        true,
    )
    .await;

    assert_eq!(base_toks.len(), 12);
    assert_eq!(ngram_toks, base_toks, "N-Gram speculative decoding must be lossless");
    assert_eq!(draft_toks, base_toks, "Draft-model speculative decoding must be lossless");
}

#[tokio::test]
async fn test_logit_bias_logprobs_and_beam_search() {
    use rinfer_engine::{EngineConfig, GenerateRequest, InferenceEngine, PromptInput, SingleDeviceExecutor};
    use std::collections::HashMap;
    use tokenizers::Tokenizer;

    let mut vocab = serde_json::Map::new();
    for i in 0..64usize {
        let name = match i {
            0 => "<unk>".to_string(),
            1 => "<s>".to_string(),
            2 => "</s>".to_string(),
            k => format!("w{k}"),
        };
        vocab.insert(name, serde_json::json!(i));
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

    let mut cfg = test_cfg();
    cfg.num_hidden_layers = 2;
    cfg.eos_token_ids = vec![2];
    let cpu = Arc::new(CpuBackend::new());
    let comm = Arc::new(SingleDeviceComm);
    let m = DecoderTransformer::from_synthetic(cfg.clone(), cpu.clone(), comm.clone(), comm, 321).unwrap();
    let kv = KvBlockPool::allocate(&*cpu, 2, 16, 2, 16, 16, DType::F32).unwrap();
    let eng = InferenceEngine::start_with_executor(
        "samp-test".into(),
        Box::new(SingleDeviceExecutor::from_parts(m, cpu, kv)),
        rtok,
        EngineConfig::default(),
        None,
        None,
    )
    .unwrap();

    // 1. logit_bias forcing token 42 + logprobs & top_logprobs=3
    let mut bias = HashMap::new();
    bias.insert(42u32, 100.0f32);
    let mut rx = eng
        .handle
        .submit(GenerateRequest {
            prompt: PromptInput::Tokens(vec![1, 5, 6]),
            images: vec![],
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 3,
                logit_bias: bias,
                logprobs: true,
                top_logprobs: 3,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
    let mut got_toks = Vec::new();
    let mut got_lps = Vec::new();
    while let Some(d) = rx.recv().await {
        if let Some(tid) = d.token_id {
            got_toks.push(tid);
        }
        if let Some(lp) = d.logprob {
            got_lps.push(lp);
        }
        if d.finish_reason.is_some() {
            break;
        }
    }
    assert_eq!(got_toks, vec![42, 42, 42]);
    assert_eq!(got_lps.len(), 3);
    assert_eq!(got_lps[0].token_id, 42);
    assert_eq!(got_lps[0].top_logprobs.len(), 3);
    assert!(got_lps[0].logprob <= 0.0);

    // 2. beam_width = 3
    let mut rx_beam = eng
        .handle
        .submit(GenerateRequest {
            prompt: PromptInput::Tokens(vec![1, 7, 8]),
            images: vec![],
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 5,
                beam_width: 3,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
    let mut beam_toks = Vec::new();
    let mut finish = None;
    while let Some(d) = rx_beam.recv().await {
        if let Some(tid) = d.token_id {
            beam_toks.push(tid);
        }
        if d.finish_reason.is_some() {
            finish = d.finish_reason;
        }
    }
    assert!(finish.is_some());
    assert!(!beam_toks.is_empty());
}

#[tokio::test]
async fn test_guided_dfa_bitmask_ebnf_and_jump_forward() {
    use rinfer_engine::{
        json_schema_to_regex, EngineConfig, GenerateRequest, GuidedConstraint, GuidedState,
        InferenceEngine, PromptInput, RinferTokenizer, SingleDeviceExecutor, VocabTokenTable,
    };
    use tokenizers::Tokenizer;

    // 1. DFA vs NFA bitmask exactness + cache hit + jump_forward_str
    let tokens = [
        "<unk>", "<s>", "</s>", "{", "\"", "status", ":", "ok", "err", "}", "yes", "no", "1", "2",
        "3", "a", "b", " ",
    ];
    let mut vocab = serde_json::Map::new();
    for (i, &t) in tokens.iter().enumerate() {
        vocab.insert(t.to_string(), serde_json::json!(i));
    }
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        },
        "pre_tokenizer": { "type": "Whitespace" },
        "decoder": { "type": "Fuse" }
    });
    let tok = Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap();
    let rtok = Arc::new(RinferTokenizer::from_hf_tokenizer(tok, None));
    let vtable = VocabTokenTable::build(tokens.len(), |id| rtok.decode_token_piece(id));

    let pattern = r#"\{"status":"(ok|err)"\}"#;
    let c_dfa = GuidedConstraint::from_regex(pattern).unwrap();
    assert!(matches!(c_dfa, GuidedConstraint::Dfa(_)));
    let nfa = rinfer_engine::RegexNfa::compile(pattern).unwrap();
    let mut st_dfa = GuidedState::new(&c_dfa);
    let mut st_nfa = GuidedState::Regex {
        nfa: nfa.clone(),
        active: nfa.start_states(),
    };

    assert_eq!(
        st_dfa.compute_bitmask(&vtable, &[2]),
        st_nfa.compute_bitmask(&vtable, &[2])
    );
    st_dfa.advance("{");
    st_nfa.advance("{");
    let jf = st_dfa.jump_forward_str().unwrap();
    assert_eq!(jf, "\"status\":\"");
    // Bitmask at state after '{' hits cache identically on second call
    let m1 = st_dfa.compute_bitmask(&vtable, &[2]);
    let m2 = st_dfa.compute_bitmask(&vtable, &[2]);
    assert_eq!(m1, m2);
    assert_eq!(m1, st_nfa.compute_bitmask(&vtable, &[2]));

    // 2. Expanded JSON schema (minItems/maxItems + bounded integer + additionalProperties: false)
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "nums": { "type": "array", "items": { "type": "integer", "minimum": 1, "maximum": 3 }, "minItems": 2, "maxItems": 2 }
        },
        "required": ["nums"],
        "additionalProperties": false
    });
    let schema_re = json_schema_to_regex(&schema);
    let sc = GuidedConstraint::from_regex(&schema_re).unwrap();
    let mut sg = GuidedState::new(&sc);
    for ch in r#"{"nums":[1,3]}"#.chars() {
        let mut s = [0u8; 4];
        let p = ch.encode_utf8(&mut s);
        assert!(sg.can_append(p), "failed on '{p}'");
        sg.advance(p);
    }
    assert!(sg.is_complete());
    let sg_bad = GuidedState::new(&sc);
    assert!(sg_bad.can_append("{\"nums\":[1,2]}"));
    assert!(!sg_bad.can_append("{\"nums\":[1]}"));

    // 3. EBNF / GBNF guided_grammar + GPU bitmask engine end-to-end
    let mut cfg = test_cfg();
    cfg.vocab_size = tokens.len();
    cfg.num_hidden_layers = 2;
    cfg.eos_token_ids = vec![2];
    let backend: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
    let model = DecoderTransformer::from_synthetic(
        cfg,
        Arc::clone(&backend),
        Arc::new(SingleDeviceComm),
        Arc::new(SingleDeviceComm),
        707,
    )
    .unwrap();
    let specs = model.kv_layer_specs();
    let pool = KvBlockPool::allocate_per_layer(backend.as_ref(), &specs, 32, 4, DType::F32).unwrap();
    let exec = Box::new(SingleDeviceExecutor::from_parts(model, backend, pool));
    let eng = InferenceEngine::start_with_executor(
        "synth-guided".into(),
        exec,
        rtok,
        EngineConfig::default(),
        None,
        None,
    )
    .unwrap();

    let mut rx_gram = eng
        .handle
        .submit(GenerateRequest {
            prompt: PromptInput::Tokens(vec![1, 15]),
            images: vec![],
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 8,
                guided_grammar: Some(r#"root ::= ("yes" | "no") ":" ("1" | "2")"#.into()),
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
    let mut gram_text = String::new();
    while let Some(d) = rx_gram.recv().await {
        gram_text.push_str(&d.text);
        if d.finish_reason.is_some() {
            break;
        }
    }
    assert!(
        matches!(gram_text.trim(), "yes:1" | "yes:2" | "no:1" | "no:2"),
        "unexpected guided_grammar output: {gram_text:?}"
    );

    // 4. Jump-forward skipping through Engine on regex with forced JSON key prefix
    let mut rx_jf = eng
        .handle
        .submit(GenerateRequest {
            prompt: PromptInput::Tokens(vec![1, 16]),
            images: vec![],
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 12,
                guided_regex: Some(pattern.into()),
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
    let mut jf_text = String::new();
    while let Some(d) = rx_jf.recv().await {
        jf_text.push_str(&d.text);
        if d.finish_reason.is_some() {
            break;
        }
    }
    assert!(
        matches!(jf_text.trim(), "{\"status\":\"ok\"}" | "{\"status\":\"err\"}"),
        "unexpected jump-forward guided output: {jf_text:?}"
    );
}

#[tokio::test]
async fn test_eagle_tree_speculative_greedy_and_stochastic_parity() {
    use rinfer_engine::{
        verify_draft_tree_stochastic, EngineConfig, GenerateRequest, InferenceEngine, PromptInput,
        SingleDeviceExecutor, SpeculativeConfig,
    };
    use rinfer_models::EagleDraftModel;
    use tokenizers::Tokenizer;

    let mut vocab = serde_json::Map::new();
    for i in 0..64usize {
        let name = match i {
            0 => "<unk>".to_string(),
            1 => "<s>".to_string(),
            2 => "</s>".to_string(),
            k => format!("t{k}"),
        };
        vocab.insert(name, serde_json::json!(i));
    }
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
    });
    let tok = Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap();
    let rtok = Arc::new(RinferTokenizer::from_hf_tokenizer(tok, None));
    let mut cfg = test_cfg();
    cfg.vocab_size = 64;
    cfg.num_hidden_layers = 2;
    cfg.eos_token_ids = vec![];
    let backend: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());

    let mk_target = || {
        let m = DecoderTransformer::from_synthetic(
            cfg.clone(),
            Arc::clone(&backend),
            Arc::new(SingleDeviceComm),
            Arc::new(SingleDeviceComm),
            808,
        )
        .unwrap();
        let specs = m.kv_layer_specs();
        let p = KvBlockPool::allocate_per_layer(backend.as_ref(), &specs, 32, 4, DType::F32).unwrap();
        Box::new(SingleDeviceExecutor::from_parts(m, Arc::clone(&backend), p))
    };

    let run_with_cfg = |spec: SpeculativeConfig, eagle: Option<EagleDraftModel>| {
        let rt = Arc::clone(&rtok);
        let target = mk_target();
        async move {
            let ecfg = EngineConfig {
                speculative: spec,
                ..Default::default()
            };
            let eng = InferenceEngine::start_with_executor_and_eagle(
                "synth-eagle".into(),
                target,
                rt,
                ecfg,
                None,
                None,
                None,
                eagle,
            )
            .unwrap();
            let mut rx = eng
                .handle
                .submit(GenerateRequest {
                    prompt: PromptInput::Tokens(vec![1, 5, 9, 13, 17]),
                    images: vec![],
                    sampling: SamplingParams {
                        temperature: 0.0,
                        max_tokens: 12,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .unwrap();
            let mut toks = Vec::new();
            while let Some(d) = rx.recv().await {
                if let Some(id) = d.token_id {
                    toks.push(id);
                }
                if d.finish_reason.is_some() {
                    break;
                }
            }
            toks
        }
    };

    let base_toks = run_with_cfg(SpeculativeConfig::None, None).await;
    let eagle = EagleDraftModel::from_synthetic(&cfg, Arc::clone(&backend), 909).unwrap();
    let tree_preview = eagle
        .propose_tree(17, &vec![0.1f32; cfg.hidden_size], 3, 2, 10, 0.7)
        .unwrap();
    assert!(tree_preview.token_ids.len() >= 2 && tree_preview.token_ids.len() <= 10);

    // Stochastic tree verification check
    let mut rng = <rand_chacha::ChaCha8Rng as rand::SeedableRng>::seed_from_u64(42);
    let target_logits = vec![0.25f32; tree_preview.token_ids.len() * cfg.vocab_size];
    let st_res = verify_draft_tree_stochastic(&target_logits, cfg.vocab_size, &tree_preview, 0.7, &mut rng);
    assert!((st_res.bonus_token as usize) < cfg.vocab_size);

    let eagle_toks = run_with_cfg(
        SpeculativeConfig::Eagle {
            model_path: "synthetic".into(),
            depth: 3,
            top_k: 2,
            max_tree_nodes: 10,
        },
        Some(eagle),
    )
    .await;
    assert_eq!(base_toks, eagle_toks, "EAGLE greedy must match baseline losslessly");
}

#[tokio::test]
async fn test_suffix_decoding_tree_lossless_parity() {
    use rinfer_engine::{
        EngineConfig, GenerateRequest, InferenceEngine, PromptInput, SingleDeviceExecutor,
        SpeculativeConfig, SuffixTreeDrafter,
    };
    use tokenizers::Tokenizer;

    // Unit check: SuffixTreeDrafter builds valid DraftTree and scales depth with match length
    let mut drafter = SuffixTreeDrafter::new(8);
    drafter.ingest_tokens(&[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
    let tree = drafter
        .propose_tree(&[99, 11, 12, 13], 16, 8, 2.0)
        .expect("suffix tree must propose on matching 3-token suffix");
    assert!(tree.token_ids.len() >= 4);
    assert_eq!(tree.token_ids[0], 13);
    assert_eq!(tree.token_ids[1], 14);
    assert_eq!(tree.token_ids[2], 15);

    let mut vocab = serde_json::Map::new();
    for i in 0..64usize {
        let name = match i {
            0 => "<unk>".to_string(),
            1 => "<s>".to_string(),
            2 => "</s>".to_string(),
            k => format!("w{k}"),
        };
        vocab.insert(name, serde_json::json!(i));
    }
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
    })
    .to_string();
    let tok = Tokenizer::from_bytes(tok_json.as_bytes()).unwrap();
    let rtok = Arc::new(RinferTokenizer::from_hf_tokenizer(tok, None));

    let mut cfg = test_cfg();
    cfg.vocab_size = 64;
    cfg.eos_token_ids = vec![];
    let backend: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());

    let mk_target = || {
        let m = DecoderTransformer::from_synthetic(
            cfg.clone(),
            Arc::clone(&backend),
            Arc::new(SingleDeviceComm),
            Arc::new(SingleDeviceComm),
            809,
        )
        .unwrap();
        let specs = m.kv_layer_specs();
        let p = KvBlockPool::allocate_per_layer(backend.as_ref(), &specs, 32, 4, DType::F32).unwrap();
        Box::new(SingleDeviceExecutor::from_parts(m, Arc::clone(&backend), p))
    };

    let run_with_spec = |spec: SpeculativeConfig| {
        let rt = Arc::clone(&rtok);
        let target = mk_target();
        async move {
            let ecfg = EngineConfig {
                speculative: spec,
                ..Default::default()
            };
            let eng = InferenceEngine::start_with_executor(
                "synth-suffix".into(),
                target,
                rt,
                ecfg,
                None,
                None,
            )
            .unwrap();
            let mut rx = eng
                .handle
                .submit(GenerateRequest {
                    prompt: PromptInput::Tokens(vec![5, 6, 7, 8, 5, 6, 7, 8]),
                    sampling: SamplingParams {
                        temperature: 0.0,
                        max_tokens: 10,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .unwrap();
            let mut toks = Vec::new();
            while let Some(d) = rx.recv().await {
                if let Some(id) = d.token_id {
                    toks.push(id);
                }
                if d.finish_reason.is_some() {
                    break;
                }
            }
            toks
        }
    };

    let base_toks = run_with_spec(SpeculativeConfig::None).await;
    let suffix_toks = run_with_spec(SpeculativeConfig::Suffix {
        max_depth: 6,
        max_tree_nodes: 16,
        max_spec_factor: 2.0,
    })
    .await;
    assert_eq!(base_toks, suffix_toks, "SuffixDecoding greedy must match baseline losslessly");
}

#[tokio::test]
async fn test_eagle3_three_layer_fusion_tree_parity() {
    use rinfer_engine::{
        EngineConfig, GenerateRequest, InferenceEngine, PromptInput, SingleDeviceExecutor,
        SpeculativeConfig,
    };
    use rinfer_models::{eagle3_tap_layers, EagleDraftModel};
    use tokenizers::Tokenizer;

    assert_eq!(eagle3_tap_layers(32), [2, 16, 29]);

    let mut vocab = serde_json::Map::new();
    for i in 0..64usize {
        let name = match i {
            0 => "<unk>".to_string(),
            1 => "<s>".to_string(),
            2 => "</s>".to_string(),
            k => format!("t{k}"),
        };
        vocab.insert(name, serde_json::json!(i));
    }
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
    })
    .to_string();
    let tok = Tokenizer::from_bytes(tok_json.as_bytes()).unwrap();
    let rtok = Arc::new(RinferTokenizer::from_hf_tokenizer(tok, None));

    let mut cfg = test_cfg();
    cfg.vocab_size = 64;
    cfg.num_hidden_layers = 4;
    cfg.eos_token_ids = vec![];
    let backend: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());

    let mk_target = || {
        let m = DecoderTransformer::from_synthetic(
            cfg.clone(),
            Arc::clone(&backend),
            Arc::new(SingleDeviceComm),
            Arc::new(SingleDeviceComm),
            810,
        )
        .unwrap();
        let specs = m.kv_layer_specs();
        let p = KvBlockPool::allocate_per_layer(backend.as_ref(), &specs, 32, 4, DType::F32).unwrap();
        Box::new(SingleDeviceExecutor::from_parts(m, Arc::clone(&backend), p))
    };

    let run_with_cfg = |spec: SpeculativeConfig, eagle: Option<EagleDraftModel>| {
        let rt = Arc::clone(&rtok);
        let target = mk_target();
        async move {
            let ecfg = EngineConfig {
                speculative: spec,
                ..Default::default()
            };
            let eng = InferenceEngine::start_with_executor_and_eagle(
                "synth-eagle3".into(),
                target,
                rt,
                ecfg,
                None,
                None,
                None,
                eagle,
            )
            .unwrap();
            let mut rx = eng
                .handle
                .submit(GenerateRequest {
                    prompt: PromptInput::Tokens(vec![9, 10, 11, 12]),
                    sampling: SamplingParams {
                        temperature: 0.0,
                        max_tokens: 8,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .unwrap();
            let mut toks = Vec::new();
            while let Some(d) = rx.recv().await {
                if let Some(id) = d.token_id {
                    toks.push(id);
                }
                if d.finish_reason.is_some() {
                    break;
                }
            }
            toks
        }
    };

    let base_toks = run_with_cfg(SpeculativeConfig::None, None).await;
    let eagle3 = EagleDraftModel::from_synthetic_eagle3(&cfg, Arc::clone(&backend), 777).unwrap();
    assert!(eagle3.is_eagle3);
    assert_eq!(eagle3.fc.in_features, 3 * cfg.hidden_size);
    let eagle3_toks = run_with_cfg(
        SpeculativeConfig::Eagle {
            model_path: "synthetic-e3".into(),
            depth: 3,
            top_k: 2,
            max_tree_nodes: 10,
        },
        Some(eagle3),
    )
    .await;
    assert_eq!(base_toks, eagle3_toks, "EAGLE-3 3-layer fusion greedy must match baseline losslessly");
}

#[tokio::test]
async fn test_turboquant3_and_cascade_engine_e2e() {
    use rinfer_core::KvCacheMode;
    use rinfer_engine::{
        EngineConfig, GenerateRequest, InferenceEngine, PromptInput, SingleDeviceExecutor,
    };
    use tokenizers::Tokenizer;

    let mut vocab = serde_json::Map::new();
    for i in 0..64usize {
        let name = match i {
            0 => "<unk>".to_string(),
            1 => "<s>".to_string(),
            2 => "</s>".to_string(),
            k => format!("v{k}"),
        };
        vocab.insert(name, serde_json::json!(i));
    }
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
    })
    .to_string();
    let tok = Tokenizer::from_bytes(tok_json.as_bytes()).unwrap();
    let rtok = Arc::new(RinferTokenizer::from_hf_tokenizer(tok, None));

    // head_dim = 32 (valid power of 2 in [16, 256])
    let mut cfg = test_cfg();
    cfg.hidden_size = 128;
    cfg.intermediate_size = 256;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 32;
    cfg.vocab_size = 64;
    cfg.eos_token_ids = vec![];
    let backend: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());

    let mk_std = DecoderTransformer::from_synthetic(
        cfg.clone(),
        Arc::clone(&backend),
        Arc::new(SingleDeviceComm),
        Arc::new(SingleDeviceComm),
        404,
    )
    .unwrap();
    let std_specs = mk_std.kv_layer_specs_with_mode(KvCacheMode::Standard);
    let std_pool = KvBlockPool::allocate_per_layer(backend.as_ref(), &std_specs, 64, 4, DType::BF16).unwrap();

    let mk_tq3 = DecoderTransformer::from_synthetic(
        cfg.clone(),
        Arc::clone(&backend),
        Arc::new(SingleDeviceComm),
        Arc::new(SingleDeviceComm),
        404,
    )
    .unwrap();
    let tq3_specs = mk_tq3.kv_layer_specs_with_mode(KvCacheMode::TurboQuant3);
    let tq3_pool = KvBlockPool::allocate_per_layer(backend.as_ref(), &tq3_specs, 64, 4, DType::BF16).unwrap();

    // 1) Memory footprint reduction check (BF16 128B/tok vs TQ3 36B/tok -> >3.2x smaller)
    assert!(
        tq3_pool.total_bytes() * 3 < std_pool.total_bytes(),
        "expected TQ3 KV bytes ({}) < BF16/3 ({})",
        tq3_pool.total_bytes(),
        std_pool.total_bytes() / 3
    );

    // 2) Full Engine E2E generation with TurboQuant3 KV cache
    let exec_tq3 = Box::new(SingleDeviceExecutor::from_parts(mk_tq3, Arc::clone(&backend), tq3_pool));
    let eng_tq3 = InferenceEngine::start_with_executor(
        "synth-tq3".into(),
        exec_tq3,
        Arc::clone(&rtok),
        EngineConfig {
            kv_cache_mode: KvCacheMode::TurboQuant3,
            ..Default::default()
        },
        None,
        None,
    )
    .unwrap();
    let mut rx_tq3 = eng_tq3
        .handle
        .submit(GenerateRequest {
            prompt: PromptInput::Tokens(vec![3, 7, 11, 15, 19, 23]),
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 6,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
    let mut out_tq3 = Vec::new();
    while let Some(d) = rx_tq3.recv().await {
        if let Some(id) = d.token_id {
            out_tq3.push(id);
        }
        if d.finish_reason.is_some() {
            break;
        }
    }
    assert_eq!(out_tq3.len(), 6);

    // 3) Cascade Attention shared-prefix batch decode lossless parity vs sequential baseline
    let shared_prefix: Vec<u32> = (0..12).map(|i| (i * 3 + 5) % 60).collect();
    let run_std_batch = |enable_apc: bool| {
        let m = DecoderTransformer::from_synthetic(
            cfg.clone(),
            Arc::clone(&backend),
            Arc::new(SingleDeviceComm),
            Arc::new(SingleDeviceComm),
            505,
        )
        .unwrap();
        let specs = m.kv_layer_specs();
        let pool = KvBlockPool::allocate_per_layer(backend.as_ref(), &specs, 64, 4, DType::F32).unwrap();
        let exec = Box::new(SingleDeviceExecutor::from_parts(m, Arc::clone(&backend), pool));
        InferenceEngine::start_with_executor(
            "synth-cascade".into(),
            exec,
            Arc::clone(&rtok),
            EngineConfig {
                enable_prefix_cache: enable_apc,
                ..Default::default()
            },
            None,
            None,
        )
        .unwrap()
    };

    let eng_single = run_std_batch(false);
    let eng_cascade = run_std_batch(true);

    let mut prompts = Vec::new();
    for s in 0..4usize {
        let mut p = shared_prefix.clone();
        p.push(40 + s as u32);
        prompts.push(p);
    }

    let mut seq_ref = Vec::new();
    for p in &prompts {
        let mut rx = eng_single
            .handle
            .submit(GenerateRequest {
                prompt: PromptInput::Tokens(p.clone()),
                sampling: SamplingParams {
                    temperature: 0.0,
                    max_tokens: 5,
                    ..Default::default()
                },
                ..Default::default()
            })
            .unwrap();
        let mut toks = Vec::new();
        while let Some(d) = rx.recv().await {
            if let Some(id) = d.token_id {
                toks.push(id);
            }
            if d.finish_reason.is_some() {
                break;
            }
        }
        seq_ref.push(toks);
    }

    // Seed prefix once then launch 3 concurrent shared-prefix decode requests
    let mut rxs = Vec::new();
    for p in &prompts {
        rxs.push(
            eng_cascade
                .handle
                .submit(GenerateRequest {
                    prompt: PromptInput::Tokens(p.clone()),
                    sampling: SamplingParams {
                        temperature: 0.0,
                        max_tokens: 5,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .unwrap(),
        );
    }
    let mut cas_out = Vec::new();
    for mut rx in rxs {
        let mut toks = Vec::new();
        while let Some(d) = rx.recv().await {
            if let Some(id) = d.token_id {
                toks.push(id);
            }
            if d.finish_reason.is_some() {
                break;
            }
        }
        cas_out.push(toks);
    }
    assert_eq!(seq_ref, cas_out, "Cascade shared-prefix batched decode must match baseline");
}
