use axum::body::Body;
use axum::http::{Request, StatusCode};
use rinfer_core::{ComputeBackend, DType, RopeScaling, RopeStyle, SingleDeviceComm};
use rinfer_cpu::CpuBackend;
use rinfer_diffusion::DiffusionEngine;
use rinfer_engine::{
    EngineConfig, InferenceEngine, RinferTokenizer, SingleDeviceExecutor,
};
use rinfer_formats::QuantizationConfig;
use rinfer_kv::KvBlockPool;
use rinfer_models::{DecoderTransformer, HiddenAct, ModelConfig};
use rinfer_server::build_router;
use std::sync::Arc;
use tokenizers::Tokenizer;
use tower::ServiceExt;

fn build_test_engine() -> InferenceEngine {
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": {
                "<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3, "world": 4, "rinfer": 5, "fast": 6
            },
            "unk_token": "<unk>"
        },
        "pre_tokenizer": { "type": "Whitespace" }
    });
    let tok = Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap();
    let rtok = Arc::new(RinferTokenizer::from_hf_tokenizer(tok, None));

    let cfg = ModelConfig {
        model_type: "llama".into(),
        architectures: vec!["LlamaForCausalLM".into()],
        vocab_size: 7,
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: 8,
        rms_norm_eps: 1e-6,
        rms_norm_offset: 0.0,
        use_qk_norm: false,
        attention_bias: false,
        hidden_act: HiddenAct::Silu,
        tie_word_embeddings: false,
        max_position_embeddings: 64,
        rope_theta: 10000.0,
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
    };

    let cpu: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
    let comm = Arc::new(SingleDeviceComm);
    let model = DecoderTransformer::from_synthetic(
        cfg.clone(),
        Arc::clone(&cpu),
        Arc::clone(&comm) as _,
        comm,
        123,
    )
    .unwrap();
    let kv_pool = KvBlockPool::allocate(&*cpu, 1, 8, 2, 16, 8, DType::F32).unwrap();
    let exec = Box::new(SingleDeviceExecutor::from_parts(
        model,
        Arc::clone(&cpu),
        kv_pool,
    ));
    let diff = Arc::new(DiffusionEngine::new_synthetic_flux(cpu, DType::F32).unwrap());

    let mut eng = InferenceEngine::start_with_executor(
        "test-model".into(),
        exec,
        rtok,
        EngineConfig::default(),
        None,
        Some(diff),
    )
    .unwrap();
    eng.handle.diffusion_model_name = Some("synthetic-flux".into());
    eng
}

#[tokio::test]
async fn test_openai_server_endpoints() {
    let engine = build_test_engine();
    let app = build_router(engine.handle.clone());

    // 1. GET /health
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 2. GET /v1/models
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 3. POST /v1/chat/completions (non-streaming)
    let body = serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello world"}],
        "max_tokens": 4,
        "temperature": 0.0
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 4. POST /v1/images/generations (batch n=2 + base64 PNG decode verification)
    let img_body = serde_json::json!({
        "prompt": "neon skyline",
        "size": "16x16",
        "steps": 2,
        "guidance_scale": 3.5,
        "seed": 1,
        "n": 2
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/images/generations")
                .header("content-type", "application/json")
                .body(Body::from(img_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let arr = v["data"].as_array().unwrap();
    assert_eq!(arr.len(), 2);
    for item in arr {
        use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
        let raw_png = BASE64.decode(item["b64_json"].as_str().unwrap()).unwrap();
        let im = image::load_from_memory(&raw_png).unwrap();
        assert_eq!((im.width(), im.height()), (16, 16));
    }

    // 5. GET /metrics
    let resp = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[test]
fn test_reasoning_and_tool_call_parsers() {
    use rinfer_server::openai::{parse_reasoning_and_tools, StreamTagParser};

    let sample = "<think>First reason.\nSecond line.</think>\nSure, checking weather.\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>";
    let (reason, content, tools) = parse_reasoning_and_tools(sample);
    assert_eq!(reason.as_deref(), Some("First reason.\nSecond line."));
    assert_eq!(content.as_deref(), Some("Sure, checking weather."));
    let tcs = tools.unwrap();
    assert_eq!(tcs.len(), 1);
    assert_eq!(tcs[0].function.name, "get_weather");
    assert!(tcs[0].function.arguments.contains("Tokyo"));

    // Verify chunked streaming across split tag boundaries
    let chunks = [
        "<thi",
        "nk>Step 1",
        " done</th",
        "ink>Result<tool_",
        "call>{\"name\":\"ping\",\"arguments\":{}}</to",
        "ol_call>",
    ];
    let mut p = StreamTagParser::new();
    let (mut r_acc, mut c_acc) = (String::new(), String::new());
    let mut tc_acc = Vec::new();
    for ch in chunks {
        let d = p.push(ch);
        r_acc.push_str(&d.reasoning_content);
        c_acc.push_str(&d.content);
        tc_acc.extend(d.tool_calls);
    }
    let fin = p.finish();
    r_acc.push_str(&fin.reasoning_content);
    c_acc.push_str(&fin.content);
    tc_acc.extend(fin.tool_calls);

    assert_eq!(r_acc, "Step 1 done");
    assert_eq!(c_acc, "Result");
    assert_eq!(tc_acc.len(), 1);
    assert_eq!(tc_acc[0].function.name, "ping");
}

fn write_test_safetensors_f32(path: &std::path::Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
    let mut header = serde_json::Map::new();
    let mut raw = Vec::<u8>::new();
    for (name, shape, data) in tensors {
        let start = raw.len();
        for &v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let end = raw.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }
    let mut hb = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while hb.len() % 8 != 0 {
        hb.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + hb.len() + raw.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(&raw);
    std::fs::write(path, out).unwrap();
}

#[tokio::test]
async fn test_vlm_full_checkpoint_openai_server_and_apc() {
    use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
    use image::{ImageBuffer, Rgb};
    use rinfer_core::DeviceId;

    let tmp = std::env::temp_dir().join(format!("rinfer_vlm_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. config.json (Qwen2.5-VL small 1-layer model + 1-block ViT)
    let cfg = serde_json::json!({
        "model_type": "qwen2_5_vl",
        "architectures": ["Qwen2_5_VLForConditionalGeneration"],
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "torch_dtype": "float32",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "image_token_id": 10,
        "vision_start_token_id": 8,
        "vision_end_token_id": 9,
        "rope_scaling": { "type": "mrope", "mrope_section": [2, 1, 1] },
        "vision_config": {
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
            "in_chans": 3,
            "patch_size": 14,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "fullatt_block_indexes": [0],
            "window_size": 28
        }
    });
    std::fs::write(tmp.join("config.json"), cfg.to_string()).unwrap();

    // 2. tokenizer.json + tokenizer_config.json
    let tok_json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [
            { "id": 8, "content": "<|vision_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 9, "content": "<|vision_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 10, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
        ],
        "model": {
            "type": "WordLevel",
            "vocab": {
                "<unk>": 0, "<s>": 1, "</s>": 2,
                "describe": 3, "this": 4, "image": 5, "now": 6, "please": 7,
                "<|vision_start|>": 8, "<|vision_end|>": 9, "<|image_pad|>": 10
            },
            "unk_token": "<unk>"
        },
        "pre_tokenizer": { "type": "Whitespace" }
    });
    std::fs::write(tmp.join("tokenizer.json"), tok_json.to_string()).unwrap();
    std::fs::write(
        tmp.join("tokenizer_config.json"),
        serde_json::json!({
            "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"
        })
        .to_string(),
    )
    .unwrap();

    // 3. model.safetensors (text LM + visual encoder weights)
    let h = 32usize;
    let inter = 64usize;
    let kv_dim = 2 * 8;
    let patch_dim = 3 * 2 * 14 * 14;
    let merge_dim = h * 4;
    let mut ts = vec![
        ("model.embed_tokens.weight".into(), vec![32, h], vec![0.03; 32 * h]),
        ("model.norm.weight".into(), vec![h], vec![1.0; h]),
        ("lm_head.weight".into(), vec![32, h], vec![0.02; 32 * h]),
        // Text layer 0
        ("model.layers.0.input_layernorm.weight".into(), vec![h], vec![1.0; h]),
        ("model.layers.0.self_attn.q_proj.weight".into(), vec![h, h], vec![0.02; h * h]),
        ("model.layers.0.self_attn.k_proj.weight".into(), vec![kv_dim, h], vec![0.02; kv_dim * h]),
        ("model.layers.0.self_attn.v_proj.weight".into(), vec![kv_dim, h], vec![0.02; kv_dim * h]),
        ("model.layers.0.self_attn.o_proj.weight".into(), vec![h, h], vec![0.02; h * h]),
        ("model.layers.0.post_attention_layernorm.weight".into(), vec![h], vec![1.0; h]),
        ("model.layers.0.mlp.gate_proj.weight".into(), vec![inter, h], vec![0.02; inter * h]),
        ("model.layers.0.mlp.up_proj.weight".into(), vec![inter, h], vec![0.02; inter * h]),
        ("model.layers.0.mlp.down_proj.weight".into(), vec![h, inter], vec![0.02; h * inter]),
        // Vision encoder (visual.*)
        ("visual.patch_embed.proj.weight".into(), vec![h, patch_dim], vec![0.01; h * patch_dim]),
        ("visual.blocks.0.norm1.weight".into(), vec![h], vec![1.0; h]),
        ("visual.blocks.0.attn.qkv.weight".into(), vec![3 * h, h], vec![0.02; 3 * h * h]),
        ("visual.blocks.0.attn.proj.weight".into(), vec![h, h], vec![0.02; h * h]),
        ("visual.blocks.0.norm2.weight".into(), vec![h], vec![1.0; h]),
        ("visual.blocks.0.mlp.gate_proj.weight".into(), vec![inter, h], vec![0.02; inter * h]),
        ("visual.blocks.0.mlp.up_proj.weight".into(), vec![inter, h], vec![0.02; inter * h]),
        ("visual.blocks.0.mlp.down_proj.weight".into(), vec![h, inter], vec![0.02; h * inter]),
        ("visual.merger.ln_q.weight".into(), vec![h], vec![1.0; h]),
        ("visual.merger.mlp.0.weight".into(), vec![merge_dim, merge_dim], vec![0.02; merge_dim * merge_dim]),
        ("visual.merger.mlp.2.weight".into(), vec![h, merge_dim], vec![0.02; h * merge_dim]),
    ];
    // Differentiate lm_head slightly so it produces token 3 instead of EOS (2)
    for c in 0..h {
        ts[2].2[3 * h + c] = 0.25;
    }
    write_test_safetensors_f32(&tmp.join("model.safetensors"), &ts);

    let eng = InferenceEngine::load(EngineConfig {
        model: tmp.to_string_lossy().to_string(),
        device: DeviceId::Cpu,
        kv_dtype: DType::F32,
        max_kv_blocks: Some(32),
        enable_prefix_cache: true,
        ..Default::default()
    })
    .unwrap();
    assert!(eng.handle.vision.is_some(), "VisionModel must auto-load from VLM dir");

    let app = build_router(eng.handle.clone());
    let mk_data_url = |seed_off: u32| -> String {
        let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(112, 112, |x, y| {
            Rgb([
                ((x + seed_off) * 3) as u8,
                ((y + seed_off) * 5) as u8,
                ((x ^ y) + seed_off) as u8,
            ])
        });
        let mut png = std::io::Cursor::new(Vec::new());
        img.write_to(&mut png, image::ImageFormat::Png).unwrap();
        format!("data:image/png;base64,{}", BASE64.encode(png.into_inner()))
    };
    let img_a = mk_data_url(1);
    let img_b = mk_data_url(99);

    let send_img_req = |app: axum::Router, url: String, stream: bool| {
        let body = serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": "describe this image"}
                ]
            }],
            "max_tokens": 3,
            "temperature": 0.0,
            "stream": stream
        });
        async move {
            app.oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap()
        }
    };

    // Call 1: Image A (cold)
    let r1 = send_img_req(app.clone(), img_a.clone(), false).await;
    assert_eq!(r1.status(), StatusCode::OK);
    let b1 = axum::body::to_bytes(r1.into_body(), 1 << 20).await.unwrap();
    let v1: serde_json::Value = serde_json::from_slice(&b1).unwrap();
    assert_eq!(v1["choices"][0]["message"]["role"], "assistant");
    assert!(v1["usage"]["prompt_tokens"].as_u64().unwrap() >= 18);

    // Call 2: Same Image A (streaming) -> should score an APC prefix cache hit!
    let r2 = send_img_req(app.clone(), img_a.clone(), true).await;
    assert_eq!(r2.status(), StatusCode::OK);
    let b2 = axum::body::to_bytes(r2.into_body(), 1 << 20).await.unwrap();
    let s2 = String::from_utf8_lossy(&b2);
    assert!(s2.contains("chat.completion.chunk"));
    assert!(s2.contains("[DONE]"));

    let m_after_hit = eng.handle.metrics.render_prometheus();
    let hits_after_a: u64 = m_after_hit
        .lines()
        .find_map(|l| l.strip_prefix("rinfer_prefix_cache_hits_total "))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    assert!(
        hits_after_a >= 1,
        "expected >=1 APC hit when repeating Image A, got metrics:\n{m_after_hit}"
    );

    // Call 3: Distinct Image B -> must NOT match Image A's visual block hash!
    let r3 = send_img_req(app.clone(), img_b, false).await;
    assert_eq!(r3.status(), StatusCode::OK);
    let _ = axum::body::to_bytes(r3.into_body(), 1 << 20).await.unwrap();
    let m_after_b = eng.handle.metrics.render_prometheus();
    let hits_after_b: u64 = m_after_b
        .lines()
        .find_map(|l| l.strip_prefix("rinfer_prefix_cache_hits_total "))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    assert_eq!(
        hits_after_b, hits_after_a,
        "distinct Image B must not hit Image A's cached visual prefix blocks"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_m1_multi_format_tools_and_tool_choice() {
    use rinfer_server::openai::{apply_tool_choice, parse_reasoning_and_tools};

    // <thought> + [TOOL_CALLS]
    let s1 = "<thought>Plan</thought>Here is the result:[TOOL_CALLS][{\"name\":\"search\",\"arguments\":{\"q\":\"rust\"}}]";
    let (r1, c1, t1) = parse_reasoning_and_tools(s1);
    assert_eq!(r1.as_deref(), Some("Plan"));
    assert_eq!(c1.as_deref(), Some("Here is the result:"));
    let t1 = t1.unwrap();
    assert_eq!(t1.len(), 1);
    assert_eq!(t1[0].function.name, "search");

    // <|python_tag|> + <function=name>
    let s2 = "<|python_tag|>{\"name\":\"calc\",\"arguments\":{\"x\":2}}";
    let (_, _, t2) = parse_reasoning_and_tools(s2);
    assert_eq!(t2.unwrap()[0].function.name, "calc");

    let s3 = "<function=lookup>{\"id\":9}</function><function=other>{\"id\":1}</function>";
    let (_, _, t3) = parse_reasoning_and_tools(s3);
    let t3 = t3.unwrap();
    assert_eq!(t3.len(), 2);

    // tool_choice filtering
    let none_res = apply_tool_choice(Some(t3.clone()), Some(&serde_json::json!("none")));
    assert!(none_res.is_none());

    let named = serde_json::json!({"type": "function", "function": {"name": "other"}});
    let filtered = apply_tool_choice(Some(t3), Some(&named)).unwrap();
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].function.name, "other");
}

#[tokio::test]
async fn test_m1_responses_batches_tokenize_logprobs_n_and_auth() {
    use rinfer_server::build_router_with_auth;

    let engine = build_test_engine();
    let app = build_router_with_auth(engine.handle.clone(), Some("secret-key".into()));

    // 1. Auth checks (/health exempt, /v1/* requires Bearer secret-key)
    let r_health = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(r_health.status(), StatusCode::OK);

    let r_unauth = app
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(r_unauth.status(), StatusCode::UNAUTHORIZED);

    let r_auth = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header("authorization", "Bearer secret-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_auth.status(), StatusCode::OK);

    // 2. /tokenize & /detokenize roundtrip
    let tok_req = serde_json::json!({ "model": "test-model", "prompt": "hello world" });
    let r_tok = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/tokenize")
                .header("authorization", "Bearer secret-key")
                .header("content-type", "application/json")
                .body(Body::from(tok_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_tok.status(), StatusCode::OK);
    let tok_v: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(r_tok.into_body(), 1 << 20).await.unwrap(),
    )
    .unwrap();
    let tokens = tok_v["tokens"].as_array().unwrap().clone();
    assert!(!tokens.is_empty());

    let detok_req = serde_json::json!({ "tokens": tokens });
    let r_detok = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/detokenize")
                .header("authorization", "Bearer secret-key")
                .header("content-type", "application/json")
                .body(Body::from(detok_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_detok.status(), StatusCode::OK);
    let detok_v: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(r_detok.into_body(), 1 << 20).await.unwrap(),
    )
    .unwrap();
    assert!(detok_v["prompt"].as_str().unwrap().contains("hello"));

    // 3. /v1/chat/completions with n=3 and logprobs=true
    let chat_req = serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello world"}],
        "max_tokens": 3,
        "temperature": 0.0,
        "n": 3,
        "logprobs": true,
        "top_logprobs": 2
    });
    let r_chat = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-key")
                .header("content-type", "application/json")
                .body(Body::from(chat_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_chat.status(), StatusCode::OK);
    let chat_v: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(r_chat.into_body(), 1 << 20).await.unwrap(),
    )
    .unwrap();
    let choices = chat_v["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 3);
    assert!(choices[0]["logprobs"]["content"].as_array().is_some());

    // 4. /v1/responses (non-streaming and streaming)
    let resp_req = serde_json::json!({
        "model": "test-model",
        "input": "hello",
        "max_output_tokens": 3,
        "temperature": 0.0
    });
    let r_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("authorization", "Bearer secret-key")
                .header("content-type", "application/json")
                .body(Body::from(resp_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_resp.status(), StatusCode::OK);
    let resp_v: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(r_resp.into_body(), 1 << 20).await.unwrap(),
    )
    .unwrap();
    assert_eq!(resp_v["object"], "response");

    let resp_sse = serde_json::json!({
        "model": "test-model",
        "input": "hello",
        "max_output_tokens": 2,
        "stream": true
    });
    let r_sse = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("authorization", "Bearer secret-key")
                .header("content-type", "application/json")
                .body(Body::from(resp_sse.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_sse.status(), StatusCode::OK);
    let sse_text = String::from_utf8_lossy(
        &axum::body::to_bytes(r_sse.into_body(), 1 << 20).await.unwrap(),
    )
    .to_string();
    assert!(sse_text.contains("response.completed"));

    // 5. /v1/batches lifecycle
    let batch_req = serde_json::json!({
        "endpoint": "/v1/chat/completions",
        "requests": [
            {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2},
            {"messages": [{"role": "user", "content": "world"}], "max_tokens": 2}
        ]
    });
    let r_batch = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/batches")
                .header("authorization", "Bearer secret-key")
                .header("content-type", "application/json")
                .body(Body::from(batch_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_batch.status(), StatusCode::OK);
    let batch_v: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(r_batch.into_body(), 1 << 20).await.unwrap(),
    )
    .unwrap();
    let bid = batch_v["id"].as_str().unwrap().to_string();

    let mut completed_results = 0usize;
    for _ in 0..100 {
        let r_get = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/v1/batches/{bid}"))
                    .header("authorization", "Bearer secret-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_get.status(), StatusCode::OK);
        let gv: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(r_get.into_body(), 1 << 20).await.unwrap(),
        )
        .unwrap();
        if gv["status"] == "completed" {
            completed_results = gv["results"].as_array().map(|a| a.len()).unwrap_or(0);
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert_eq!(completed_results, 2);

    let r_cancel = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/batches/{bid}/cancel"))
                .header("authorization", "Bearer secret-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_cancel.status(), StatusCode::OK);
}

#[tokio::test]
async fn test_m2_sleep_wake_reload_and_async_stop_cancel() {
    let engine = build_test_engine();
    let app = build_router(engine.handle.clone());

    // 1. Sleep level 2
    let r_sleep = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/sleep")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"level":2}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_sleep.status(), StatusCode::OK);
    assert!(engine.handle.is_sleeping());

    // Requests while sleeping are rejected cleanly
    let chat_body = serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 3
    });
    let r_rej = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(chat_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(r_rej.status().is_client_error() || r_rej.status().is_server_error());

    // 2. Wake up & generate again
    let r_wake = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/wake_up")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_wake.status(), StatusCode::OK);
    assert!(!engine.handle.is_sleeping());

    let r_ok = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(chat_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_ok.status(), StatusCode::OK);

    // 3. Weight reload endpoint on synthetic idle engine succeeds & clears caches
    let r_reload = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/weights/reload")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_reload.status(), StatusCode::OK);
}

#[tokio::test]
async fn test_m3_lora_http_load_infer_unload() {
    let engine = build_test_engine();
    let app = build_router(engine.handle.clone());

    let tmp = std::env::temp_dir().join(format!("rinfer_http_lora_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(
        tmp.join("adapter_config.json"),
        serde_json::json!({
            "r": 2,
            "lora_alpha": 4.0,
            "target_modules": ["q_proj", "o_proj"],
            "bias": "none"
        })
        .to_string(),
    )
    .unwrap();
    // Matches build_test_engine: hidden_size=16, num_heads=2, head_dim=8 => q_dim=16
    write_test_safetensors_f32(
        &tmp.join("adapter_model.safetensors"),
        &[
            ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight".into(), vec![2, 16], vec![0.1; 32]),
            ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight".into(), vec![16, 2], vec![0.2; 32]),
            ("base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight".into(), vec![2, 16], vec![0.1; 32]),
            ("base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight".into(), vec![16, 2], vec![0.2; 32]),
        ],
    );

    // 1. Load adapter via HTTP
    let r_load = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/load_lora_adapter")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "lora_name": "my-lora",
                        "lora_path": tmp.to_string_lossy()
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_load.status(), StatusCode::OK);

    // 2. Check /v1/models lists my-lora
    let r_models = app
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(r_models.status(), StatusCode::OK);
    let mv: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(r_models.into_body(), 1 << 20).await.unwrap(),
    )
    .unwrap();
    let has_lora = mv["data"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["id"] == "my-lora");
    assert!(has_lora, "/v1/models should expose loaded my-lora adapter");

    // 3. Generate targeting "model": "my-lora"
    let r_chat = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "my-lora",
                        "messages": [{"role": "user", "content": "hello world"}],
                        "max_tokens": 3,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_chat.status(), StatusCode::OK);

    // 4. Unload adapter
    let r_unload = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/unload_lora_adapter")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"lora_name":"my-lora"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_unload.status(), StatusCode::OK);
    assert!(engine.handle.list_lora_adapters().is_empty());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn test_m4_embeddings_rerank_score_pooling_endpoints() {
    use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
    use rinfer_engine::EncoderExecutor;
    use rinfer_models::{BertEncoderConfig, BertEncoderModel, PoolingType};

    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": {
                "[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "hello": 3, "world": 4, "rinfer": 5, "fast": 6
            },
            "unk_token": "[UNK]"
        },
        "pre_tokenizer": { "type": "Whitespace" }
    });
    let tok = Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap();
    let rtok = Arc::new(RinferTokenizer::from_hf_tokenizer(tok, None));

    let bcfg = BertEncoderConfig {
        model_type: "bert".into(),
        architectures: vec!["BertForSequenceClassification".into()],
        vocab_size: 32,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 128,
        max_position_embeddings: 64,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        num_labels: 2,
        pad_token_id: 0,
        position_id_offset: 0,
        default_pooling: PoolingType::Cls,
        compute_dtype: DType::F32,
    };
    let backend: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
    let bert = BertEncoderModel::from_synthetic(bcfg, backend).unwrap();
    let exec = Box::new(EncoderExecutor::from_model(bert));
    let eng = InferenceEngine::start_with_executor(
        "tiny-bge-reranker".into(),
        exec,
        rtok,
        EngineConfig::default(),
        None,
        None,
    )
    .unwrap();
    let app = build_router(eng.handle.clone());

    // 1. /v1/embeddings (batch + Matryoshka dimensions=32 + float)
    let r_emb = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":["hello world","rinfer fast"],"dimensions":32}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_emb.status(), StatusCode::OK);
    let eb: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(r_emb.into_body(), 1 << 20).await.unwrap(),
    )
    .unwrap();
    let vec0 = eb["data"][0]["embedding"].as_array().unwrap();
    assert_eq!(vec0.len(), 32);
    let l2: f32 = vec0
        .iter()
        .map(|v| {
            let x = v.as_f64().unwrap() as f32;
            x * x
        })
        .sum::<f32>()
        .sqrt();
    assert!((l2 - 1.0).abs() < 1e-4);

    // 2. /v1/embeddings base64
    let r_b64 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":"hello","encoding_format":"base64"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_b64.status(), StatusCode::OK);
    let b64v: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(r_b64.into_body(), 1 << 20).await.unwrap(),
    )
    .unwrap();
    let decoded = BASE64.decode(b64v["data"][0]["embedding"].as_str().unwrap()).unwrap();
    assert_eq!(decoded.len(), 64 * 4);

    // 3. /v1/rerank
    let r_rerank = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/rerank")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"query":"rinfer","documents":["hello world","rinfer fast","fast world"],"top_n":2}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_rerank.status(), StatusCode::OK);
    let rrv: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(r_rerank.into_body(), 1 << 20).await.unwrap(),
    )
    .unwrap();
    let results = rrv["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    assert!(
        results[0]["relevance_score"].as_f64().unwrap()
            >= results[1]["relevance_score"].as_f64().unwrap()
    );

    // 4. /v1/score
    let r_score = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/score")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"text_1":"rinfer","text_2":["hello world","rinfer fast"]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_score.status(), StatusCode::OK);
    let scv: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(r_score.into_body(), 1 << 20).await.unwrap(),
    )
    .unwrap();
    assert_eq!(scv["data"].as_array().unwrap().len(), 2);

    // 5. /pooling with pooling_type=none
    let r_pool = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/pooling")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":[1,3,4],"pooling_type":"none"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_pool.status(), StatusCode::OK);
    let pv: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(r_pool.into_body(), 1 << 20).await.unwrap(),
    )
    .unwrap();
    assert_eq!(pv["data"][0]["embedding"].as_array().unwrap().len(), 3 * 64);

    // 6. Decoder-only model /v1/embeddings & bi-encoder /v1/rerank
    let dec_eng = build_test_engine();
    let dec_app = build_router(dec_eng.handle.clone());
    let r_dec = dec_app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/rerank")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"query":"rinfer fast","documents":["hello","rinfer fast"]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_dec.status(), StatusCode::OK);
}

#[tokio::test]
async fn test_m5_audio_transcription_and_video_url_http() {
    use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
    use rinfer_vision::{
        encode_wav_pcm16, QwenVlVisionConfig, QwenVlVisionEncoder, VisionModel, WhisperAudioConfig,
        WhisperAudioEncoder,
    };
    use std::io::Cursor;

    let mut eng = build_test_engine();
    let h = eng.handle.model_config.as_ref().unwrap().hidden_size;
    let cpu = CpuBackend::new();

    let acfg = WhisperAudioConfig {
        num_mel_bins: 80,
        d_model: 32,
        encoder_layers: 1,
        encoder_attention_heads: 4,
        encoder_ffn_dim: 64,
        max_source_positions: 256,
        out_hidden_size: Some(h),
    };
    let audio_enc = Arc::new(WhisperAudioEncoder::from_synthetic(acfg, &cpu, DType::F32).unwrap());

    let vcfg = QwenVlVisionConfig {
        depth: 1,
        hidden_size: 32,
        intermediate_size: 64,
        num_heads: 4,
        out_hidden_size: h,
        in_chans: 3,
        patch_size: 14,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        hidden_act: "silu".into(),
        fullatt_block_indexes: vec![0],
        window_size: 28,
    };
    let vis_enc = Arc::new(VisionModel::QwenVl(
        QwenVlVisionEncoder::from_synthetic(vcfg, &cpu, DType::F32).unwrap(),
    ));

    eng.handle.audio = Some(audio_enc);
    eng.handle.vision = Some(vis_enc);
    let app = build_router(eng.handle.clone());

    let samples: Vec<f32> = (0..1600)
        .map(|i| (2.0 * std::f32::consts::PI * 300.0 * (i as f32) / 16_000.0).sin() * 0.4)
        .collect();
    let wav = encode_wav_pcm16(&samples, 16_000);
    let wav_b64 = BASE64.encode(&wav);

    // 1. /v1/audio/transcriptions via multipart/form-data
    let boundary = "----rinferboundary123";
    let mut mp_body = Vec::new();
    mp_body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    mp_body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
    );
    mp_body.extend_from_slice(&wav);
    mp_body.extend_from_slice(format!("\r\n--{boundary}\r\n").as_bytes());
    mp_body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json",
    );
    mp_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let r_tr = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(mp_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_tr.status(), StatusCode::OK);
    let trv: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(r_tr.into_body(), 1 << 20).await.unwrap(),
    )
    .unwrap();
    assert_eq!(trv["task"], "transcribe");
    assert!(trv["duration"].as_f64().unwrap() > 0.05);

    // 2. /v1/audio/translations via JSON
    let r_tl = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/translations")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "file_base64": wav_b64,
                        "response_format": "verbose_json"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_tl.status(), StatusCode::OK);
    let tlv: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(r_tl.into_body(), 1 << 20).await.unwrap(),
    )
    .unwrap();
    assert_eq!(tlv["task"], "translate");

    // 3. Chat completion with input_audio + multi-frame video_url
    let mut img = image::RgbImage::new(56, 56);
    for px in img.pixels_mut() {
        *px = image::Rgb([100, 150, 200]);
    }
    let mut png = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let img_data_url = format!("data:image/png;base64,{}", BASE64.encode(png.into_inner()));

    let r_mm = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                                {"type": "video_url", "video_url": {"frames": [img_data_url, img_data_url, img_data_url]}},
                                {"type": "text", "text": "hello world"}
                            ]
                        }],
                        "max_tokens": 3,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_mm.status(), StatusCode::OK);
}
