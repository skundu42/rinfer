pub mod openai;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use futures::stream;
use openai::*;
use rinfer_engine::{ChatMessage, EngineHandle, GenerateRequest, PromptInput, SamplingParams};
use rinfer_models::{classify_model, ArchitectureFamily, ImageGenRequest, ModelConfig};
use rinfer_vision::decode_image_source;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::time::{SystemTime, UNIX_EPOCH};
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

#[derive(Clone)]
pub struct AppState {
    pub engine: EngineHandle,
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

pub fn build_router(engine: EngineHandle) -> Router {
    let state = AppState { engine };
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/images/generations", post(image_generations))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

pub async fn serve_http(engine: EngineHandle, addr: SocketAddr) -> rinfer_core::Result<()> {
    let app = build_router(engine);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("rinfer OpenAI server listening on http://{addr}");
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
    let sampling = SamplingParams {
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
    };

    let mut rx = match st.engine.submit(GenerateRequest {
        prompt: PromptInput::Chat {
            messages: chat_msgs,
            enable_thinking: req.enable_thinking,
        },
        images,
        sampling,
    }) {
        Ok(r) => r,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let req_id = format!("chatcmpl-{}", Uuid::new_v4());
    let created = unix_ts();
    let model = req.model.unwrap_or_else(|| st.engine.model_name.clone());

    if !req.stream {
        let mut full = String::new();
        let mut finish_reason = None;
        let mut prompt_tokens = 0;
        let mut completion_tokens = 0;
        while let Some(delta) = rx.recv().await {
            full.push_str(&delta.text);
            prompt_tokens = delta.prompt_tokens;
            completion_tokens = delta.completion_tokens;
            if delta.finish_reason.is_some() {
                finish_reason = delta.finish_reason;
                break;
            }
        }
        let (reasoning_content, content, tool_calls) = parse_reasoning_and_tools(&full);
        if tool_calls.is_some() && finish_reason.as_deref() == Some("stop") {
            finish_reason = Some("tool_calls".into());
        }
        return Json(ChatCompletionResponse {
            id: req_id,
            object: "chat.completion",
            created,
            model,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatResponseMessage {
                    role: "assistant",
                    content,
                    reasoning_content,
                    tool_calls,
                },
                finish_reason,
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
            },
        })
        .into_response();
    }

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
        ),
        |(mut rx, mut init, mut parser, mut tool_seq, mut done, id, model, created, inc_usage)| async move {
            if done {
                return None;
            }
            if let Some(ic) = init.take() {
                let data = serde_json::to_string(&ic).unwrap();
                return Some((
                    Ok::<Event, Infallible>(Event::default().data(data)),
                    (rx, None, parser, tool_seq, false, id, model, created, inc_usage),
                ));
            }
            match rx.recv().await {
                Some(delta) => {
                    let is_last = delta.finish_reason.is_some();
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
                        (rx, None, parser, tool_seq, false, id, model, created, inc_usage),
                    ))
                }
                None => {
                    done = true;
                    Some((
                        Ok(Event::default().data("[DONE]")),
                        (rx, None, parser, tool_seq, done, id, model, created, inc_usage),
                    ))
                }
            }
        },
    );

    Sse::new(s)
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn completions(
    State(st): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let cfg = st.engine.model_config.as_ref();
    let sampling = SamplingParams {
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
    };

    let mut rx = match st.engine.submit(GenerateRequest {
        prompt: PromptInput::RawText(req.prompt),
        images: Vec::new(),
        sampling,
    }) {
        Ok(r) => r,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let req_id = format!("cmpl-{}", Uuid::new_v4());
    let created = unix_ts();
    let model = req.model.unwrap_or_else(|| st.engine.model_name.clone());

    if !req.stream {
        let mut full = String::new();
        let mut finish_reason = None;
        let mut prompt_tokens = 0;
        let mut completion_tokens = 0;
        while let Some(delta) = rx.recv().await {
            full.push_str(&delta.text);
            prompt_tokens = delta.prompt_tokens;
            completion_tokens = delta.completion_tokens;
            if delta.finish_reason.is_some() {
                finish_reason = delta.finish_reason;
                break;
            }
        }
        return Json(CompletionResponse {
            id: req_id,
            object: "text_completion",
            created,
            model,
            choices: vec![CompletionChoice {
                index: 0,
                text: full,
                finish_reason,
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
            },
        })
        .into_response();
    }

    let inc_usage = req.stream_options.map_or(false, |o| o.include_usage);
    let s = stream::unfold(
        (rx, false, req_id, model, created, inc_usage),
        |(mut rx, mut done, id, model, created, inc_usage)| async move {
            if done {
                return None;
            }
            match rx.recv().await {
                Some(delta) => {
                    let is_last = delta.finish_reason.is_some();
                    let chunk = CompletionChunk {
                        id: id.clone(),
                        object: "text_completion",
                        created,
                        model: model.clone(),
                        choices: vec![CompletionChoice {
                            index: 0,
                            text: delta.text,
                            finish_reason: delta.finish_reason,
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
                        (rx, false, id, model, created, inc_usage),
                    ))
                }
                None => {
                    done = true;
                    Some((
                        Ok(Event::default().data("[DONE]")),
                        (rx, done, id, model, created, inc_usage),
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
