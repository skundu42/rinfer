pub mod openai;

use axum::body::Bytes;
use axum::extract::{Path as AxumPath, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use futures::stream;
use openai::*;
use parking_lot::RwLock;
use rinfer_engine::{
    ChatMessage, DataParallelRouter, EngineHandle, GenerateRequest, PromptInput, SamplingParams,
    TokenLogprob,
};
use rinfer_models::{classify_model, ArchitectureFamily, ImageGenRequest, ModelConfig, PoolingType};
use rinfer_vision::{decode_audio_source, decode_image_source, decode_wav_mono_16k};
use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

#[derive(Clone)]
pub struct AppState {
    pub engine: EngineHandle,
    pub api_key: Option<String>,
    pub batches: Arc<RwLock<HashMap<String, BatchJob>>>,
    pub dp_router: Option<Arc<DataParallelRouter>>,
}

impl AppState {
    #[inline]
    pub fn pick_engine(&self, prefix: &str) -> &EngineHandle {
        match &self.dp_router {
            Some(r) => r.route_for_prefix(prefix),
            None => &self.engine,
        }
    }
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn err_resp(status: StatusCode, msg: impl Into<String>) -> Response {
    (
        status,
        Json(serde_json::json!({
            "error": { "message": msg.into(), "type": "rinfer_error" }
        })),
    )
        .into_response()
}

async fn auth_middleware(State(st): State<AppState>, req: Request, next: Next) -> Response {
    if let Some(expected) = &st.api_key {
        if req.uri().path() != "/health" {
            let hdr = req
                .headers()
                .get(axum::http::header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.strip_prefix("Bearer "));
            if hdr != Some(expected.as_str()) {
                return err_resp(StatusCode::UNAUTHORIZED, "invalid or missing API key");
            }
        }
    }
    next.run(req).await
}

pub fn build_router(engine: EngineHandle) -> Router {
    build_router_with_auth(engine, None)
}

pub fn build_router_with_auth(engine: EngineHandle, api_key: Option<String>) -> Router {
    let state = AppState {
        engine,
        api_key,
        batches: Arc::new(RwLock::new(HashMap::new())),
        dp_router: None,
    };
    build_router_from_state(state)
}

pub fn build_router_with_dp(engines: Vec<EngineHandle>, api_key: Option<String>) -> Router {
    let primary = engines[0].clone();
    let dp_router = if engines.len() > 1 {
        Some(Arc::new(DataParallelRouter::new(engines)))
    } else {
        None
    };
    let state = AppState {
        engine: primary,
        api_key,
        batches: Arc::new(RwLock::new(HashMap::new())),
        dp_router,
    };
    build_router_from_state(state)
}

fn build_router_from_state(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/images/generations", post(image_generations))
        .route("/v1/responses", post(responses_api))
        .route("/v1/batches", post(create_batch))
        .route("/v1/batches/{id}", get(get_batch))
        .route("/v1/batches/{id}/cancel", post(cancel_batch))
        .route("/tokenize", post(tokenize_endpoint))
        .route("/detokenize", post(detokenize_endpoint))
        .route("/sleep", post(sleep_endpoint))
        .route("/wake_up", post(wake_up_endpoint))
        .route("/v1/weights/reload", post(reload_weights_endpoint))
        .route("/v1/load_lora_adapter", post(load_lora_endpoint))
        .route("/v1/unload_lora_adapter", post(unload_lora_endpoint))
        .route("/v1/embeddings", post(embeddings_endpoint))
        .route("/v1/rerank", post(rerank_endpoint))
        .route("/rerank", post(rerank_endpoint))
        .route("/v1/score", post(score_endpoint))
        .route("/score", post(score_endpoint))
        .route("/pooling", post(pooling_endpoint))
        .route("/v1/pooling", post(pooling_endpoint))
        .route("/v1/audio/transcriptions", post(audio_transcriptions_endpoint))
        .route("/v1/audio/translations", post(audio_translations_endpoint))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth_middleware,
        ))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

pub async fn serve_http(engine: EngineHandle, addr: SocketAddr) -> rinfer_core::Result<()> {
    serve_http_with_auth(engine, addr, None).await
}

pub async fn serve_http_with_auth(
    engine: EngineHandle,
    addr: SocketAddr,
    api_key: Option<String>,
) -> rinfer_core::Result<()> {
    let app = build_router_with_auth(engine, api_key);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("rinfer OpenAI server listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

pub async fn serve_http_with_dp(
    engines: Vec<EngineHandle>,
    addr: SocketAddr,
    api_key: Option<String>,
) -> rinfer_core::Result<()> {
    let app = build_router_with_dp(engines, api_key);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("rinfer DP OpenAI server listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn health() -> impl IntoResponse {
    Json(serde_json::json!({ "status": "ok" }))
}

async fn metrics(State(st): State<AppState>) -> impl IntoResponse {
    (
        StatusCode::OK,
        [("content-type", "text/plain; version=0.0.4")],
        st.engine.metrics.render_prometheus(),
    )
}

async fn list_models(State(st): State<AppState>) -> impl IntoResponse {
    let ts = unix_ts();
    let mut data = Vec::new();
    if st.engine.tokenizer.is_some() || st.engine.diffusion.is_none() {
        data.push(ModelCard {
            id: st.engine.model_name.clone(),
            object: "model",
            created: ts,
            owned_by: "rinfer",
        });
    }
    if st.engine.diffusion.is_some() {
        let diff_id = st
            .engine
            .diffusion_model_name
            .clone()
            .unwrap_or_else(|| st.engine.model_name.clone());
        if !data.iter().any(|m| m.id == diff_id) {
            data.push(ModelCard {
                id: diff_id,
                object: "model",
                created: ts,
                owned_by: "rinfer-diffusion",
            });
        }
    }
    for lora_id in st.engine.list_lora_adapters() {
        data.push(ModelCard {
            id: lora_id,
            object: "model",
            created: ts,
            owned_by: "rinfer-lora",
        });
    }
    Json(ModelsResponse {
        object: "list",
        data,
    })
}

fn image_placeholder_for_model(cfg: Option<&ModelConfig>) -> &'static str {
    let Some(c) = cfg else {
        return "<image>";
    };
    match classify_model(&c.model_type, &c.architectures) {
        ArchitectureFamily::Qwen2
        | ArchitectureFamily::Qwen3
        | ArchitectureFamily::Qwen3Next => "<|vision_start|><|image_pad|><|vision_end|>",
        ArchitectureFamily::Gemma3 | ArchitectureFamily::Gemma4 => "<start_of_image>",
        _ => "<image>",
    }
}

async fn chat_completions(
    State(st): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let placeholder = image_placeholder_for_model(st.engine.model_config.as_ref());
    let mut chat_msgs = Vec::with_capacity(req.messages.len());
    let mut images = Vec::new();
    let mut audios = Vec::new();
    let mut videos = Vec::new();
    for m in req.messages {
        match m.content {
            MessageContent::Text(t) => chat_msgs.push(ChatMessage {
                role: m.role,
                content: t,
            }),
            MessageContent::Parts(parts) => {
                let mut text_acc = String::new();
                for p in parts {
                    match p {
                        ContentPart::Text { text } => text_acc.push_str(&text),
                        ContentPart::ImageUrl { image_url } => {
                            match decode_image_source(&image_url.url) {
                                Ok(bytes) => {
                                    images.push(bytes);
                                    text_acc.push_str(placeholder);
                                }
                                Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                            }
                        }
                        ContentPart::InputAudio { input_audio } => {
                            match decode_audio_source(&input_audio.data) {
                                Ok(bytes) => {
                                    audios.push(bytes);
                                }
                                Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                            }
                        }
                        ContentPart::VideoUrl { video_url } => {
                            if let Some(frames_src) = video_url.frames {
                                let mut frame_bytes = Vec::with_capacity(frames_src.len());
                                for fsrc in &frames_src {
                                    match decode_image_source(fsrc) {
                                        Ok(b) => frame_bytes.push(b),
                                        Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                                    }
                                }
                                videos.push(frame_bytes);
                                text_acc.push_str(placeholder);
                            } else if let Some(u) = video_url.url {
                                match decode_image_source(&u) {
                                    Ok(b) => {
                                        videos.push(vec![b]);
                                        text_acc.push_str(placeholder);
                                    }
                                    Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                                }
                            }
                        }
                    }
                }
                chat_msgs.push(ChatMessage {
                    role: m.role,
                    content: text_acc,
                });
            }
        }
    }

    let cfg = st.engine.model_config.as_ref();
    let guided_json = extract_guided_json(req.guided_json, req.response_format);
    let n_choices = req.n.unwrap_or(1).max(1);
    let want_logprobs = req.logprobs.unwrap_or(false) || req.top_logprobs.unwrap_or(0) > 0;
    let base_sampling = SamplingParams {
        temperature: req
            .temperature
            .unwrap_or_else(|| cfg.map_or(0.7, |c| c.default_temperature)),
        top_p: req
            .top_p
            .unwrap_or_else(|| cfg.map_or(0.95, |c| c.default_top_p)),
        top_k: req
            .top_k
            .unwrap_or_else(|| cfg.map_or(20, |c| c.default_top_k)),
        min_p: req.min_p.unwrap_or(0.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
        max_tokens: req.max_completion_tokens.or(req.max_tokens).unwrap_or(512),
        stop: req.stop.map(|s| s.into_vec()).unwrap_or_default(),
        stop_token_ids: Vec::new(),
        seed: req.seed,
        n: 1,
        logit_bias: req.logit_bias.unwrap_or_default(),
        logprobs: want_logprobs,
        top_logprobs: req.top_logprobs.unwrap_or(0),
        guided_json,
        guided_regex: req.guided_regex,
        guided_choice: req.guided_choice,
        guided_grammar: req.guided_grammar,
        priority: req.priority.unwrap_or(0),
        lora_name: None,
        beam_width: req.beam_width.unwrap_or(1),
    };

    let req_id = format!("chatcmpl-{}", Uuid::new_v4());
    let created = unix_ts();
    let model = req.model.unwrap_or_else(|| st.engine.model_name.clone());
    let lora_name = if st.engine.list_lora_adapters().iter().any(|n| n == &model) {
        Some(model.clone())
    } else {
        None
    };
    let mut base_sampling = base_sampling;
    base_sampling.lora_name = lora_name;

    let target_engine = st.pick_engine(
        chat_msgs
            .first()
            .map_or("", |m| m.content.as_str()),
    );
    if !req.stream {
        let mut rxs = Vec::with_capacity(n_choices);
        for c_idx in 0..n_choices {
            let mut sp = base_sampling.clone();
            if n_choices > 1 {
                sp.seed = Some(base_sampling.seed.unwrap_or(42).wrapping_add(c_idx as u64));
            }
            match target_engine.submit(GenerateRequest {
                prompt: PromptInput::ChatWithTools {
                    messages: chat_msgs.clone(),
                    enable_thinking: req.enable_thinking,
                    tools: req.tools.clone(),
                },
                images: images.clone(),
                audios: audios.clone(),
                videos: videos.clone(),
                sampling: sp,
            }) {
                Ok(r) => rxs.push(r),
                Err(rinfer_core::RinferError::InvalidArgument(m)) => {
                    return err_resp(StatusCode::BAD_REQUEST, m)
                }
                Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
            }
        }

        let mut choices = Vec::with_capacity(n_choices);
        let mut prompt_tokens = 0usize;
        let mut total_comp = 0usize;
        for (c_idx, mut rx) in rxs.into_iter().enumerate() {
            let mut full = String::new();
            let mut finish_reason = None;
            let mut c_toks = 0usize;
            let mut lp_items = Vec::new();
            while let Some(delta) = rx.recv().await {
                full.push_str(&delta.text);
                prompt_tokens = delta.prompt_tokens;
                c_toks = delta.completion_tokens;
                if let Some(lp) = delta.logprob {
                    lp_items.push(to_content_logprob(lp));
                }
                if delta.finish_reason.is_some() {
                    finish_reason = delta.finish_reason;
                    break;
                }
            }
            total_comp += c_toks;
            let (reasoning_content, content, raw_tc) = parse_reasoning_and_tools(&full);
            let tool_calls = apply_tool_choice(raw_tc, req.tool_choice.as_ref());
            if tool_calls.is_some() && finish_reason.as_deref() == Some("stop") {
                finish_reason = Some("tool_calls".into());
            }
            choices.push(ChatChoice {
                index: c_idx,
                message: ChatResponseMessage {
                    role: "assistant",
                    content,
                    reasoning_content,
                    tool_calls,
                },
                finish_reason,
                logprobs: if want_logprobs {
                    Some(ChoiceLogprobs { content: lp_items })
                } else {
                    None
                },
            });
        }
        return Json(ChatCompletionResponse {
            id: req_id,
            object: "chat.completion",
            created,
            model,
            choices,
            usage: Usage {
                prompt_tokens,
                completion_tokens: total_comp,
                total_tokens: prompt_tokens + total_comp,
            },
        })
        .into_response();
    }

    let rx = match target_engine.submit(GenerateRequest {
        prompt: PromptInput::ChatWithTools {
            messages: chat_msgs,
            enable_thinking: req.enable_thinking,
            tools: req.tools,
        },
        images,
        audios,
        videos,
        sampling: base_sampling,
    }) {
        Ok(r) => r,
        Err(rinfer_core::RinferError::InvalidArgument(m)) => {
            return err_resp(StatusCode::BAD_REQUEST, m)
        }
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let include_usage = req.stream_options.map_or(false, |o| o.include_usage);
    let init_chunk = ChatCompletionChunk {
        id: req_id.clone(),
        object: "chat.completion.chunk",
        created,
        model: model.clone(),
        choices: vec![ChatStreamChoice {
            index: 0,
            delta: ChatDelta {
                role: Some("assistant"),
                content: None,
                reasoning_content: None,
                tool_calls: None,
            },
            finish_reason: None,
            logprobs: None,
        }],
        usage: None,
    };

    let s = stream::unfold(
        (
            rx,
            Some(init_chunk),
            StreamTagParser::new(),
            0usize,
            false,
            req_id,
            model,
            created,
            include_usage,
            want_logprobs,
        ),
        |(mut rx, mut init, mut parser, mut tool_seq, mut done, id, model, created, inc_usage, want_lp)| async move {
            if done {
                return None;
            }
            if let Some(ic) = init.take() {
                let data = serde_json::to_string(&ic).unwrap();
                return Some((
                    Ok::<Event, Infallible>(Event::default().data(data)),
                    (rx, None, parser, tool_seq, false, id, model, created, inc_usage, want_lp),
                ));
            }
            match rx.recv().await {
                Some(delta) => {
                    let is_last = delta.finish_reason.is_some();
                    let step_lp = if want_lp {
                        delta.logprob.map(|lp| ChoiceLogprobs {
                            content: vec![to_content_logprob(lp)],
                        })
                    } else {
                        None
                    };
                    let mut parsed = parser.push(&delta.text);
                    if is_last {
                        let tail = parser.finish();
                        parsed.content.push_str(&tail.content);
                        parsed.reasoning_content.push_str(&tail.reasoning_content);
                        parsed.tool_calls.extend(tail.tool_calls);
                    }
                    let tc_deltas: Option<Vec<StreamToolCallDelta>> = if parsed.tool_calls.is_empty() {
                        None
                    } else {
                        Some(
                            parsed
                                .tool_calls
                                .into_iter()
                                .map(|tc| {
                                    let idx = tool_seq;
                                    tool_seq += 1;
                                    StreamToolCallDelta {
                                        index: idx,
                                        id: tc.id,
                                        kind: tc.kind,
                                        function: StreamToolFunctionDelta {
                                            name: Some(tc.function.name),
                                            arguments: Some(tc.function.arguments),
                                        },
                                    }
                                })
                                .collect(),
                        )
                    };
                    let fin = if tc_deltas.is_some() && delta.finish_reason.as_deref() == Some("stop") {
                        Some("tool_calls".to_string())
                    } else {
                        delta.finish_reason
                    };
                    let chunk = ChatCompletionChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![ChatStreamChoice {
                            index: 0,
                            delta: ChatDelta {
                                role: None,
                                content: if parsed.content.is_empty() {
                                    None
                                } else {
                                    Some(parsed.content)
                                },
                                reasoning_content: if parsed.reasoning_content.is_empty() {
                                    None
                                } else {
                                    Some(parsed.reasoning_content)
                                },
                                tool_calls: tc_deltas,
                            },
                            finish_reason: fin,
                            logprobs: step_lp,
                        }],
                        usage: if is_last && inc_usage {
                            Some(Usage {
                                prompt_tokens: delta.prompt_tokens,
                                completion_tokens: delta.completion_tokens,
                                total_tokens: delta.prompt_tokens + delta.completion_tokens,
                            })
                        } else {
                            None
                        },
                    };
                    let json = serde_json::to_string(&chunk).unwrap();
                    Some((
                        Ok(Event::default().data(json)),
                        (rx, None, parser, tool_seq, false, id, model, created, inc_usage, want_lp),
                    ))
                }
                None => {
                    done = true;
                    Some((
                        Ok(Event::default().data("[DONE]")),
                        (rx, None, parser, tool_seq, done, id, model, created, inc_usage, want_lp),
                    ))
                }
            }
        },
    );

    Sse::new(s)
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn to_content_logprob(lp: TokenLogprob) -> ContentLogprob {
    ContentLogprob {
        token: lp.token,
        logprob: lp.logprob,
        top_logprobs: lp
            .top_logprobs
            .into_iter()
            .map(|(_, tok, v)| TopLogprobItem {
                token: tok,
                logprob: v,
            })
            .collect(),
    }
}

fn extract_guided_json(
    explicit: Option<serde_json::Value>,
    response_format: Option<serde_json::Value>,
) -> Option<serde_json::Value> {
    if explicit.is_some() {
        return explicit;
    }
    let rf = response_format?;
    let ty = rf.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match ty {
        "json_object" => Some(serde_json::json!({ "type": "object" })),
        "json_schema" => {
            let schema = rf
                .get("json_schema")
                .and_then(|js| js.get("schema"))
                .cloned()
                .or_else(|| rf.get("schema").cloned())
                .unwrap_or_else(|| serde_json::json!({ "type": "object" }));
            Some(schema)
        }
        _ => None,
    }
}

async fn completions(
    State(st): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let cfg = st.engine.model_config.as_ref();
    let n_choices = req.n.unwrap_or(1).max(1);
    let want_logprobs = req.logprobs.unwrap_or(false) || req.top_logprobs.unwrap_or(0) > 0;
    let base_sampling = SamplingParams {
        temperature: req
            .temperature
            .unwrap_or_else(|| cfg.map_or(0.7, |c| c.default_temperature)),
        top_p: req
            .top_p
            .unwrap_or_else(|| cfg.map_or(0.95, |c| c.default_top_p)),
        top_k: req
            .top_k
            .unwrap_or_else(|| cfg.map_or(20, |c| c.default_top_k)),
        min_p: req.min_p.unwrap_or(0.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
        max_tokens: req.max_tokens.unwrap_or(256),
        stop: req.stop.map(|s| s.into_vec()).unwrap_or_default(),
        stop_token_ids: Vec::new(),
        seed: req.seed,
        n: 1,
        logit_bias: req.logit_bias.unwrap_or_default(),
        logprobs: want_logprobs,
        top_logprobs: req.top_logprobs.unwrap_or(0),
        guided_json: req.guided_json,
        guided_regex: req.guided_regex,
        guided_choice: req.guided_choice,
        guided_grammar: req.guided_grammar,
        priority: req.priority.unwrap_or(0),
        lora_name: None,
        beam_width: req.beam_width.unwrap_or(1),
    };

    let req_id = format!("cmpl-{}", Uuid::new_v4());
    let created = unix_ts();
    let model = req.model.unwrap_or_else(|| st.engine.model_name.clone());
    let lora_name = if st.engine.list_lora_adapters().iter().any(|n| n == &model) {
        Some(model.clone())
    } else {
        None
    };
    let mut base_sampling = base_sampling;
    base_sampling.lora_name = lora_name;

    let target_engine = st.pick_engine(&req.prompt);
    if !req.stream {
        let mut rxs = Vec::with_capacity(n_choices);
        for c_idx in 0..n_choices {
            let mut sp = base_sampling.clone();
            if n_choices > 1 {
                sp.seed = Some(base_sampling.seed.unwrap_or(42).wrapping_add(c_idx as u64));
            }
            match target_engine.submit(GenerateRequest {
                prompt: PromptInput::RawText(req.prompt.clone()),
                images: Vec::new(),
                sampling: sp,
                ..Default::default()
            }) {
                Ok(r) => rxs.push(r),
                Err(rinfer_core::RinferError::InvalidArgument(m)) => {
                    return err_resp(StatusCode::BAD_REQUEST, m)
                }
                Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
            }
        }
        let mut choices = Vec::with_capacity(n_choices);
        let mut prompt_tokens = 0usize;
        let mut total_comp = 0usize;
        for (c_idx, mut rx) in rxs.into_iter().enumerate() {
            let mut full = String::new();
            let mut finish_reason = None;
            let mut c_toks = 0usize;
            let mut lp_items = Vec::new();
            while let Some(delta) = rx.recv().await {
                full.push_str(&delta.text);
                prompt_tokens = delta.prompt_tokens;
                c_toks = delta.completion_tokens;
                if let Some(lp) = delta.logprob {
                    lp_items.push(to_content_logprob(lp));
                }
                if delta.finish_reason.is_some() {
                    finish_reason = delta.finish_reason;
                    break;
                }
            }
            total_comp += c_toks;
            choices.push(CompletionChoice {
                index: c_idx,
                text: full,
                finish_reason,
                logprobs: if want_logprobs {
                    Some(ChoiceLogprobs { content: lp_items })
                } else {
                    None
                },
            });
        }
        return Json(CompletionResponse {
            id: req_id,
            object: "text_completion",
            created,
            model,
            choices,
            usage: Usage {
                prompt_tokens,
                completion_tokens: total_comp,
                total_tokens: prompt_tokens + total_comp,
            },
        })
        .into_response();
    }

    let rx = match target_engine.submit(GenerateRequest {
        prompt: PromptInput::RawText(req.prompt),
        images: Vec::new(),
        sampling: base_sampling,
        ..Default::default()
    }) {
        Ok(r) => r,
        Err(rinfer_core::RinferError::InvalidArgument(m)) => {
            return err_resp(StatusCode::BAD_REQUEST, m)
        }
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let inc_usage = req.stream_options.map_or(false, |o| o.include_usage);
    let s = stream::unfold(
        (rx, false, req_id, model, created, inc_usage, want_logprobs),
        |(mut rx, mut done, id, model, created, inc_usage, want_lp)| async move {
            if done {
                return None;
            }
            match rx.recv().await {
                Some(delta) => {
                    let is_last = delta.finish_reason.is_some();
                    let step_lp = if want_lp {
                        delta.logprob.map(|lp| ChoiceLogprobs {
                            content: vec![to_content_logprob(lp)],
                        })
                    } else {
                        None
                    };
                    let chunk = CompletionChunk {
                        id: id.clone(),
                        object: "text_completion",
                        created,
                        model: model.clone(),
                        choices: vec![CompletionChoice {
                            index: 0,
                            text: delta.text,
                            finish_reason: delta.finish_reason,
                            logprobs: step_lp,
                        }],
                        usage: if is_last && inc_usage {
                            Some(Usage {
                                prompt_tokens: delta.prompt_tokens,
                                completion_tokens: delta.completion_tokens,
                                total_tokens: delta.prompt_tokens + delta.completion_tokens,
                            })
                        } else {
                            None
                        },
                    };
                    let json = serde_json::to_string(&chunk).unwrap();
                    Some((
                        Ok::<Event, Infallible>(Event::default().data(json)),
                        (rx, false, id, model, created, inc_usage, want_lp),
                    ))
                }
                None => {
                    done = true;
                    Some((
                        Ok(Event::default().data("[DONE]")),
                        (rx, done, id, model, created, inc_usage, want_lp),
                    ))
                }
            }
        },
    );
    Sse::new(s).keep_alive(KeepAlive::default()).into_response()
}

async fn image_generations(
    State(st): State<AppState>,
    Json(req): Json<ImageGenerationRequest>,
) -> Response {
    let Some(diff) = st.engine.diffusion.clone() else {
        return err_resp(
            StatusCode::NOT_IMPLEMENTED,
            "no diffusion pipeline loaded (start server with --diffusion-model <MODEL>)",
        );
    };
    let (w, h) = req
        .size
        .as_deref()
        .and_then(|s| s.split_once('x'))
        .and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))
        .unwrap_or((512, 512));

    let img_req = ImageGenRequest {
        prompt: req.prompt,
        negative_prompt: req.negative_prompt,
        width: w,
        height: h,
        steps: req.steps.unwrap_or(4),
        guidance_scale: req.guidance_scale.unwrap_or(3.5),
        seed: req.seed,
        n: req.n.unwrap_or(1),
    };

    let res = tokio::task::spawn_blocking(move || diff.generate(&img_req)).await;
    match res {
        Ok(Ok(imgs)) => {
            let data = imgs
                .into_iter()
                .map(|im| ImageDataItem {
                    b64_json: Some(BASE64.encode(&im.png_bytes)),
                    url: None,
                })
                .collect();
            Json(ImageGenerationResponse {
                created: unix_ts(),
                data,
            })
            .into_response()
        }
        Ok(Err(e)) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn tokenize_endpoint(
    State(st): State<AppState>,
    Json(req): Json<TokenizeRequest>,
) -> Response {
    let Some(tok) = st.engine.tokenizer.as_ref() else {
        return err_resp(StatusCode::NOT_IMPLEMENTED, "text tokenizer not loaded");
    };
    match tok.encode(&req.prompt, req.add_special_tokens) {
        Ok(tokens) => {
            let max_model_len = st
                .engine
                .model_config
                .as_ref()
                .map(|c| c.max_position_embeddings)
                .unwrap_or(0);
            Json(TokenizeResponse {
                count: tokens.len(),
                max_model_len,
                tokens,
            })
            .into_response()
        }
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

async fn detokenize_endpoint(
    State(st): State<AppState>,
    Json(req): Json<DetokenizeRequest>,
) -> Response {
    let Some(tok) = st.engine.tokenizer.as_ref() else {
        return err_resp(StatusCode::NOT_IMPLEMENTED, "text tokenizer not loaded");
    };
    match tok.decode(&req.tokens, false) {
        Ok(prompt) => Json(DetokenizeResponse { prompt }).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

async fn responses_api(
    State(st): State<AppState>,
    Json(req): Json<ResponsesRequest>,
) -> Response {
    let mut messages = Vec::new();
    if let Some(inst) = req.instructions {
        messages.push(ChatMessage {
            role: "system".into(),
            content: inst,
        });
    }
    let placeholder = image_placeholder_for_model(st.engine.model_config.as_ref());
    let mut images = Vec::new();
    match req.input {
        serde_json::Value::String(s) => messages.push(ChatMessage {
            role: "user".into(),
            content: s,
        }),
        serde_json::Value::Array(items) => {
            for it in items {
                let role = it
                    .get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or("user")
                    .to_string();
                let mut text = String::new();
                if let Some(s) = it.get("content").and_then(|v| v.as_str()) {
                    text.push_str(s);
                } else if let Some(parts) = it.get("content").and_then(|v| v.as_array()) {
                    for p in parts {
                        let ty = p.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        if matches!(ty, "input_text" | "text") {
                            if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                text.push_str(t);
                            }
                        } else if matches!(ty, "input_image" | "image_url") {
                            let url = p
                                .get("image_url")
                                .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(|s| s.as_str())));
                            if let Some(u) = url {
                                match decode_image_source(u) {
                                    Ok(b) => {
                                        images.push(b);
                                        text.push_str(placeholder);
                                    }
                                    Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                                }
                            }
                        }
                    }
                }
                messages.push(ChatMessage { role, content: text });
            }
        }
        other => messages.push(ChatMessage {
            role: "user".into(),
            content: other.to_string(),
        }),
    }

    let model = req.model.unwrap_or_else(|| st.engine.model_name.clone());
    let lora_name = if st.engine.list_lora_adapters().iter().any(|n| n == &model) {
        Some(model.clone())
    } else {
        None
    };
    let guided_json = req.text.and_then(|t| extract_guided_json(None, t.get("format").cloned()));
    let cfg = st.engine.model_config.as_ref();
    let sampling = SamplingParams {
        temperature: req
            .temperature
            .unwrap_or_else(|| cfg.map_or(0.7, |c| c.default_temperature)),
        top_p: req
            .top_p
            .unwrap_or_else(|| cfg.map_or(0.95, |c| c.default_top_p)),
        top_k: cfg.map_or(20, |c| c.default_top_k),
        max_tokens: req.max_output_tokens.unwrap_or(512),
        seed: req.seed,
        guided_json,
        lora_name,
        ..Default::default()
    };

    let mut rx = match st.engine.submit(GenerateRequest {
        prompt: PromptInput::ChatWithTools {
            messages,
            enable_thinking: None,
            tools: req.tools,
        },
        images,
        sampling,
        ..Default::default()
    }) {
        Ok(r) => r,
        Err(rinfer_core::RinferError::InvalidArgument(m)) => {
            return err_resp(StatusCode::BAD_REQUEST, m)
        }
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let resp_id = format!("resp_{}", Uuid::new_v4());
    let msg_id = format!("msg_{}", Uuid::new_v4());
    let created = unix_ts();

    if !req.stream {
        let mut full = String::new();
        let mut p_toks = 0;
        let mut c_toks = 0;
        while let Some(d) = rx.recv().await {
            full.push_str(&d.text);
            p_toks = d.prompt_tokens;
            c_toks = d.completion_tokens;
            if d.finish_reason.is_some() {
                break;
            }
        }
        return Json(serde_json::json!({
            "id": resp_id,
            "object": "response",
            "created_at": created,
            "status": "completed",
            "model": model,
            "output": [{
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": full,
                }]
            }],
            "output_text": full,
            "usage": {
                "input_tokens": p_toks,
                "output_tokens": c_toks,
                "total_tokens": p_toks + c_toks,
            }
        }))
        .into_response();
    }

    let s = stream::unfold(
        (rx, false, resp_id, model, created, String::new()),
        |(mut rx, mut done, rid, model, created, mut acc)| async move {
            if done {
                return None;
            }
            match rx.recv().await {
                Some(d) => {
                    acc.push_str(&d.text);
                    let is_last = d.finish_reason.is_some();
                    let ev = if is_last {
                        serde_json::json!({
                            "type": "response.completed",
                            "response": {
                                "id": rid,
                                "object": "response",
                                "created_at": created,
                                "status": "completed",
                                "model": model,
                                "output_text": acc,
                                "usage": {
                                    "input_tokens": d.prompt_tokens,
                                    "output_tokens": d.completion_tokens,
                                    "total_tokens": d.prompt_tokens + d.completion_tokens,
                                }
                            }
                        })
                    } else {
                        serde_json::json!({
                            "type": "response.output_text.delta",
                            "delta": d.text
                        })
                    };
                    Some((
                        Ok::<Event, Infallible>(Event::default().data(ev.to_string())),
                        (rx, false, rid, model, created, acc),
                    ))
                }
                None => {
                    done = true;
                    Some((
                        Ok(Event::default().data("[DONE]")),
                        (rx, done, rid, model, created, acc),
                    ))
                }
            }
        },
    );
    Sse::new(s).keep_alive(KeepAlive::default()).into_response()
}

async fn create_batch(
    State(st): State<AppState>,
    Json(req): Json<CreateBatchRequest>,
) -> Response {
    let batch_id = format!("batch_{}", Uuid::new_v4());
    let total = req.requests.len();
    let job = BatchJob {
        id: batch_id.clone(),
        object: "batch",
        endpoint: req.endpoint.clone(),
        status: "in_progress".into(),
        created_at: unix_ts(),
        request_counts: BatchRequestCounts {
            total,
            completed: 0,
            failed: 0,
        },
        results: Vec::new(),
    };
    st.batches.write().insert(batch_id.clone(), job.clone());

    let engine = st.engine.clone();
    let batches = Arc::clone(&st.batches);
    let bid = batch_id.clone();
    tokio::spawn(async move {
        let mut results = Vec::with_capacity(total);
        let mut completed = 0usize;
        let mut failed = 0usize;
        for (idx, item) in req.requests.into_iter().enumerate() {
            if batches
                .read()
                .get(&bid)
                .map(|b| b.status == "cancelled")
                .unwrap_or(false)
            {
                break;
            }
            let prompt_txt = item
                .get("prompt")
                .and_then(|p| p.as_str())
                .map(|s| s.to_string())
                .or_else(|| {
                    item.get("messages")
                        .and_then(|m| m.as_array())
                        .and_then(|a| a.last())
                        .and_then(|m| m.get("content"))
                        .and_then(|c| c.as_str())
                        .map(|s| s.to_string())
                })
                .unwrap_or_default();
            let max_tokens = item
                .get("max_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(64) as usize;
            let temperature = item
                .get("temperature")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32;
            let sp = SamplingParams {
                temperature,
                max_tokens,
                ..Default::default()
            };
            match engine.submit(GenerateRequest {
                prompt: PromptInput::RawText(prompt_txt),
                images: Vec::new(),
                sampling: sp,
                ..Default::default()
            }) {
                Ok(mut rx) => {
                    let mut text = String::new();
                    while let Some(d) = rx.recv().await {
                        text.push_str(&d.text);
                        if d.finish_reason.is_some() {
                            break;
                        }
                    }
                    completed += 1;
                    results.push(serde_json::json!({
                        "custom_id": item.get("custom_id").cloned().unwrap_or_else(|| serde_json::json!(format!("req-{idx}"))),
                        "response": { "status_code": 200, "body": { "text": text } }
                    }));
                }
                Err(e) => {
                    failed += 1;
                    results.push(serde_json::json!({
                        "custom_id": item.get("custom_id").cloned().unwrap_or_else(|| serde_json::json!(format!("req-{idx}"))),
                        "error": e.to_string()
                    }));
                }
            }
        }
        if let Some(b) = batches.write().get_mut(&bid) {
            if b.status != "cancelled" {
                b.status = "completed".into();
            }
            b.request_counts.completed = completed;
            b.request_counts.failed = failed;
            b.results = results;
        }
    });

    Json(job).into_response()
}

async fn get_batch(State(st): State<AppState>, AxumPath(id): AxumPath<String>) -> Response {
    match st.batches.read().get(&id).cloned() {
        Some(job) => Json(job).into_response(),
        None => err_resp(StatusCode::NOT_FOUND, format!("unknown batch {id}")),
    }
}

async fn cancel_batch(State(st): State<AppState>, AxumPath(id): AxumPath<String>) -> Response {
    match st.batches.write().get_mut(&id) {
        Some(job) => {
            job.status = "cancelled".into();
            Json(job.clone()).into_response()
        }
        None => err_resp(StatusCode::NOT_FOUND, format!("unknown batch {id}")),
    }
}

#[derive(serde::Deserialize, Default)]
struct SleepRequest {
    level: Option<u8>,
}

async fn sleep_endpoint(
    State(st): State<AppState>,
    body: Option<Json<SleepRequest>>,
) -> Response {
    let level = body.and_then(|b| b.0.level).unwrap_or(1);
    match st.engine.sleep(level) {
        Ok(()) => Json(serde_json::json!({ "status": "sleeping", "level": level })).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn wake_up_endpoint(State(st): State<AppState>) -> Response {
    match st.engine.wake_up() {
        Ok(()) => Json(serde_json::json!({ "status": "awake" })).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(serde::Deserialize, Default)]
struct ReloadWeightsRequest {
    model: Option<String>,
}

async fn reload_weights_endpoint(
    State(st): State<AppState>,
    body: Option<Json<ReloadWeightsRequest>>,
) -> Response {
    let model = body.and_then(|b| b.0.model);
    match st.engine.reload_weights(model) {
        Ok(()) => Json(serde_json::json!({ "status": "reloaded" })).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

#[derive(serde::Deserialize)]
struct LoadLoraRequest {
    lora_name: String,
    lora_path: String,
}

#[derive(serde::Deserialize)]
struct UnloadLoraRequest {
    lora_name: String,
}

async fn load_lora_endpoint(
    State(st): State<AppState>,
    Json(req): Json<LoadLoraRequest>,
) -> Response {
    match st
        .engine
        .load_lora_adapter(req.lora_name.clone(), std::path::Path::new(&req.lora_path))
    {
        Ok(id) => Json(serde_json::json!({
            "status": "loaded",
            "lora_name": req.lora_name,
            "adapter_id": id
        }))
        .into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

async fn unload_lora_endpoint(
    State(st): State<AppState>,
    Json(req): Json<UnloadLoraRequest>,
) -> Response {
    match st.engine.unload_lora_adapter(&req.lora_name) {
        Ok(removed) => Json(serde_json::json!({
            "status": if removed { "unloaded" } else { "not_found" },
            "lora_name": req.lora_name
        }))
        .into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

fn encode_embedding_value(vec: Vec<f32>, encoding_format: Option<&str>) -> ResponseOrVal {
    match encoding_format.unwrap_or("float").to_ascii_lowercase().as_str() {
        "base64" => {
            let bytes: Vec<u8> = vec.iter().flat_map(|f| f.to_le_bytes()).collect();
            ResponseOrVal::Ok(EmbeddingVectorValue::Base64(BASE64.encode(bytes)))
        }
        "float" => ResponseOrVal::Ok(EmbeddingVectorValue::Float(vec)),
        other => ResponseOrVal::Err(format!(
            "unsupported encoding_format '{other}' (expected float|base64)"
        )),
    }
}

enum ResponseOrVal {
    Ok(EmbeddingVectorValue),
    Err(String),
}

fn run_embedding_inputs(
    engine: &EngineHandle,
    input: EmbeddingInput,
    pooling_str: Option<&str>,
    normalize: bool,
    dimensions: Option<usize>,
    encoding_format: Option<&str>,
) -> Result<(Vec<EmbeddingData>, usize), (StatusCode, String)> {
    let pooling = match pooling_str {
        Some(s) => Some(PoolingType::parse(s).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?),
        None => None,
    };
    let mut data = Vec::new();
    let mut total_tokens = 0usize;

    let mut push_vec = |idx: usize, vec: Vec<f32>, toks: usize| -> Result<(), (StatusCode, String)> {
        total_tokens += toks;
        match encode_embedding_value(vec, encoding_format) {
            ResponseOrVal::Ok(val) => {
                data.push(EmbeddingData {
                    object: "embedding",
                    embedding: val,
                    index: idx,
                });
                Ok(())
            }
            ResponseOrVal::Err(m) => Err((StatusCode::BAD_REQUEST, m)),
        }
    };

    match input {
        EmbeddingInput::Single(s) => {
            let (v, n) = engine
                .embed_text(&s, pooling, normalize, dimensions)
                .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
            push_vec(0, v, n)?;
        }
        EmbeddingInput::Many(items) => {
            for (i, s) in items.iter().enumerate() {
                let (v, n) = engine
                    .embed_text(s, pooling, normalize, dimensions)
                    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
                push_vec(i, v, n)?;
            }
        }
        EmbeddingInput::Tokens(ids) => {
            let n = ids.len();
            let v = engine
                .embed_tokens_raw(&ids, pooling, normalize, dimensions)
                .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
            push_vec(0, v, n)?;
        }
        EmbeddingInput::TokenBatches(batches) => {
            for (i, ids) in batches.iter().enumerate() {
                let n = ids.len();
                let v = engine
                    .embed_tokens_raw(ids, pooling, normalize, dimensions)
                    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
                push_vec(i, v, n)?;
            }
        }
    }
    Ok((data, total_tokens))
}

async fn embeddings_endpoint(
    State(st): State<AppState>,
    Json(req): Json<EmbeddingsRequest>,
) -> Response {
    let model = req.model.unwrap_or_else(|| st.engine.model_name.clone());
    let normalize = req.normalize.unwrap_or(true);
    let target_engine = st.pick_engine("");
    match run_embedding_inputs(
        target_engine,
        req.input,
        req.pooling_type.as_deref(),
        normalize,
        req.dimensions,
        req.encoding_format.as_deref(),
    ) {
        Ok((data, prompt_tokens)) => Json(EmbeddingsResponse {
            object: "list",
            data,
            model,
            usage: EmbeddingUsage {
                prompt_tokens,
                total_tokens: prompt_tokens,
            },
        })
        .into_response(),
        Err((code, msg)) => err_resp(code, msg),
    }
}

async fn pooling_endpoint(State(st): State<AppState>, Json(req): Json<PoolingRequest>) -> Response {
    let model = req.model.unwrap_or_else(|| st.engine.model_name.clone());
    let normalize = req.normalize.unwrap_or(false);
    match run_embedding_inputs(
        &st.engine,
        req.input,
        req.pooling_type.as_deref(),
        normalize,
        req.dimensions,
        req.encoding_format.as_deref(),
    ) {
        Ok((data, prompt_tokens)) => Json(EmbeddingsResponse {
            object: "list",
            data,
            model,
            usage: EmbeddingUsage {
                prompt_tokens,
                total_tokens: prompt_tokens,
            },
        })
        .into_response(),
        Err((code, msg)) => err_resp(code, msg),
    }
}

async fn rerank_endpoint(State(st): State<AppState>, Json(req): Json<RerankRequest>) -> Response {
    let model = req.model.unwrap_or_else(|| st.engine.model_name.clone());
    let docs_text: Vec<String> = req.documents.iter().map(|d| d.as_text().to_string()).collect();
    let return_docs = req.return_documents.unwrap_or(true);
    match st.pick_engine(&req.query).rerank_documents(&req.query, &docs_text, req.top_n) {
        Ok((ranked, total_toks)) => {
            let results = ranked
                .into_iter()
                .map(|(index, relevance_score)| RerankResult {
                    index,
                    relevance_score,
                    document: if return_docs {
                        Some(RerankDocumentText {
                            text: docs_text[index].clone(),
                        })
                    } else {
                        None
                    },
                })
                .collect();
            Json(RerankResponse {
                id: format!("rerank-{}", Uuid::new_v4().simple()),
                model,
                results,
                usage: EmbeddingUsage {
                    prompt_tokens: total_toks,
                    total_tokens: total_toks,
                },
            })
            .into_response()
        }
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

async fn score_endpoint(State(st): State<AppState>, Json(req): Json<ScoreRequest>) -> Response {
    let model = req.model.unwrap_or_else(|| st.engine.model_name.clone());
    let t1 = req.text_1.into_vec();
    let t2 = req.text_2.into_vec();
    if t1.is_empty() || t2.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "text_1 and text_2 must be non-empty");
    }
    let pairs: Vec<(&str, &str)> = if t1.len() == 1 && t2.len() >= 1 {
        t2.iter().map(|b| (t1[0].as_str(), b.as_str())).collect()
    } else if t2.len() == 1 && t1.len() >= 1 {
        t1.iter().map(|a| (a.as_str(), t2[0].as_str())).collect()
    } else if t1.len() == t2.len() {
        t1.iter().zip(t2.iter()).map(|(a, b)| (a.as_str(), b.as_str())).collect()
    } else {
        return err_resp(
            StatusCode::BAD_REQUEST,
            "text_1 and text_2 lengths must match or one side must have length 1",
        );
    };

    let mut data = Vec::with_capacity(pairs.len());
    let mut total_toks = 0usize;
    for (idx, (a, b)) in pairs.into_iter().enumerate() {
        match st.engine.score_pair(a, b) {
            Ok((score, toks)) => {
                total_toks += toks;
                data.push(ScoreItem {
                    object: "score",
                    index: idx,
                    score,
                });
            }
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        }
    }

    Json(ScoreResponse {
        id: format!("score-{}", Uuid::new_v4().simple()),
        object: "list",
        model,
        data,
        usage: EmbeddingUsage {
            prompt_tokens: total_toks,
            total_tokens: total_toks,
        },
    })
    .into_response()
}

fn find_bytes(haystack: &[u8], needle: &[u8], start: usize) -> Option<usize> {
    if needle.is_empty() || start + needle.len() > haystack.len() {
        return None;
    }
    haystack[start..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|pos| start + pos)
}

#[derive(Default)]
struct ParsedAudioUpload {
    audio_bytes: Vec<u8>,
    language: Option<String>,
    prompt: Option<String>,
    response_format: Option<String>,
    temperature: Option<f32>,
}

fn parse_multipart_audio_fields(
    content_type: &str,
    body: &[u8],
) -> Result<ParsedAudioUpload, String> {
    let boundary = content_type
        .split(';')
        .find_map(|p| {
            let t = p.trim();
            t.strip_prefix("boundary=")
                .map(|b| b.trim_matches('"').to_string())
        })
        .ok_or_else(|| "missing multipart boundary".to_string())?;
    let marker = format!("--{boundary}").into_bytes();
    let mut out = ParsedAudioUpload::default();
    let mut pos = find_bytes(body, &marker, 0).ok_or_else(|| "boundary not found".to_string())?;
    pos += marker.len();

    while pos < body.len() {
        if body[pos..].starts_with(b"--") {
            break;
        }
        if body[pos..].starts_with(b"\r\n") {
            pos += 2;
        } else if body[pos..].starts_with(b"\n") {
            pos += 1;
        }
        let header_end = find_bytes(body, b"\r\n\r\n", pos)
            .map(|p| (p, 4))
            .or_else(|| find_bytes(body, b"\n\n", pos).map(|p| (p, 2)))
            .ok_or_else(|| "malformed multipart part header".to_string())?;
        let hdr_str = String::from_utf8_lossy(&body[pos..header_end.0]);
        let content_start = header_end.0 + header_end.1;
        let next_boundary = find_bytes(body, &marker, content_start)
            .ok_or_else(|| "unterminated multipart part".to_string())?;
        let mut content_end = next_boundary;
        if content_end >= 2 && &body[content_end - 2..content_end] == b"\r\n" {
            content_end -= 2;
        } else if content_end >= 1 && body[content_end - 1] == b'\n' {
            content_end -= 1;
        }
        let part_bytes = &body[content_start..content_end];

        let field_name = hdr_str
            .lines()
            .find(|l| l.to_ascii_lowercase().starts_with("content-disposition:"))
            .and_then(|l| {
                l.split(';').find_map(|seg| {
                    let s = seg.trim();
                    s.strip_prefix("name=")
                        .map(|n| n.trim_matches('"').to_string())
                })
            });

        match field_name.as_deref() {
            Some("file") => out.audio_bytes = part_bytes.to_vec(),
            Some("language") => {
                out.language = Some(String::from_utf8_lossy(part_bytes).trim().to_string())
            }
            Some("prompt") => {
                out.prompt = Some(String::from_utf8_lossy(part_bytes).trim().to_string())
            }
            Some("response_format") => {
                out.response_format = Some(String::from_utf8_lossy(part_bytes).trim().to_string())
            }
            Some("temperature") => {
                out.temperature = String::from_utf8_lossy(part_bytes).trim().parse().ok();
            }
            _ => {}
        }
        pos = next_boundary + marker.len();
    }

    if out.audio_bytes.is_empty() {
        return Err("multipart body missing 'file' field".to_string());
    }
    Ok(out)
}

async fn handle_audio_endpoint(
    st: AppState,
    headers: HeaderMap,
    body: Bytes,
    is_translation: bool,
) -> Response {
    let ct = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json");

    let parsed = if ct.to_ascii_lowercase().contains("multipart/form-data") {
        match parse_multipart_audio_fields(ct, &body) {
            Ok(p) => p,
            Err(m) => return err_resp(StatusCode::BAD_REQUEST, m),
        }
    } else {
        let req: TranscriptionJsonRequest = match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, format!("invalid request: {e}")),
        };
        let audio_bytes = match decode_audio_source(&req.file_base64) {
            Ok(b) => b,
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
        ParsedAudioUpload {
            audio_bytes,
            language: req.language,
            prompt: req.prompt,
            response_format: req.response_format,
            temperature: req.temperature,
        }
    };

    let samples = match decode_wav_mono_16k(&parsed.audio_bytes) {
        Ok(s) => s,
        Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let duration = samples.len() as f32 / 16_000.0;
    let language = if is_translation {
        "english".to_string()
    } else {
        parsed.language.unwrap_or_else(|| "en".to_string())
    };
    let task_prompt = if is_translation {
        format!(
            "<|startoftranscript|><|translate|>{}",
            parsed.prompt.unwrap_or_default()
        )
    } else {
        format!(
            "<|startoftranscript|><|transcribe|>{}",
            parsed.prompt.unwrap_or_default()
        )
    };

    let mut rx = match st.engine.submit(GenerateRequest {
        prompt: PromptInput::RawText(task_prompt),
        images: Vec::new(),
        audios: vec![parsed.audio_bytes],
        videos: Vec::new(),
        sampling: SamplingParams {
            temperature: parsed.temperature.unwrap_or(0.0),
            max_tokens: 128,
            ..Default::default()
        },
    }) {
        Ok(r) => r,
        Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    };

    let mut text = String::new();
    while let Some(d) = rx.recv().await {
        text.push_str(&d.text);
        if d.finish_reason.is_some() {
            break;
        }
    }

    match parsed.response_format.as_deref() {
        Some("text") => (StatusCode::OK, text).into_response(),
        Some("verbose_json") => Json(TranscriptionResponse {
            text,
            task: Some(if is_translation {
                "translate"
            } else {
                "transcribe"
            }),
            language: Some(language),
            duration: Some(duration),
        })
        .into_response(),
        _ => Json(TranscriptionResponse {
            text,
            task: None,
            language: None,
            duration: None,
        })
        .into_response(),
    }
}

async fn audio_transcriptions_endpoint(
    State(st): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_audio_endpoint(st, headers, body, false).await
}

async fn audio_translations_endpoint(
    State(st): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_audio_endpoint(st, headers, body, true).await
}
