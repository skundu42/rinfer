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
    let exec = Box::new(SingleDeviceExecutor {
        model,
        backend: Arc::clone(&cpu),
        kv_pool,
    });
    let diff = Arc::new(DiffusionEngine::new_synthetic_flux(cpu, DType::F32).unwrap());

    InferenceEngine::start_with_executor(
        "test-model".into(),
        exec,
        rtok,
        EngineConfig::default(),
        None,
        Some(diff),
    )
    .unwrap()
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

    // 4. POST /v1/images/generations
    let img_body = serde_json::json!({
        "prompt": "neon skyline",
        "size": "16x16",
        "steps": 2,
        "seed": 1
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
    assert!(v["data"][0]["b64_json"].as_str().unwrap().len() > 20);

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
