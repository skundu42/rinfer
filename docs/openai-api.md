# OpenAI-Compatible API Reference

`rinfer serve` exposes an OpenAI-compatible Axum HTTP / SSE server with CORS enabled, optional Bearer authentication, DP prefix-affinity routing, reasoning & tool-call parsing, structured outputs, LoRA hot-loading, embeddings, reranking, audio transcription, image generation, and Prometheus metrics.

```bash
rinfer serve Qwen/Qwen3-0.6B --host 0.0.0.0 --port 8000 --kv-dtype fp8
```

When `--api-key <SECRET>` is configured, every route except `GET /health` requires:

```text
Authorization: Bearer <SECRET>
```

---

## Endpoints Overview

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Unauthenticated liveness check (`{"status":"ok"}`) |
| `GET` | `/metrics` | Prometheus text exposition metrics |
| `GET` | `/v1/models` | List loaded primary model, active LoRA adapter IDs, and optional diffusion model |
| `POST` | `/v1/chat/completions` | Chat completions (JSON or SSE stream) with text, vision, audio, video, tools, and guided decoding |
| `POST` | `/v1/completions` | Raw prompt completions (JSON or SSE stream) |
| `POST` | `/v1/responses` | OpenAI Responses API (`input`, `instructions`, `max_output_tokens`) |
| `POST` | `/v1/batches` | Submit offline JSONL/request batch job |
| `GET` | `/v1/batches/{id}` | Poll batch execution status & completed outputs |
| `POST` | `/v1/batches/{id}/cancel` | Cancel an active batch job |
| `POST` | `/tokenize` | Tokenize text or chat messages into token IDs and count |
| `POST` | `/detokenize` | Decode token ID array back to UTF-8 text |
| `POST` | `/v1/embeddings` | OpenAI-compatible embeddings (`float` / `base64`, Matryoshka `dimensions`, pooling, L2 normalize) |
| `POST` | `/v1/rerank`, `/rerank` | Query-document cross-encoder or cosine relevance scoring |
| `POST` | `/v1/score`, `/score` | Pairwise text similarity scoring |
| `POST` | `/pooling`, `/v1/pooling` | Raw pooled hidden states (`cls`, `mean`, `last`, `all`) |
| `POST` | `/v1/audio/transcriptions` | Whisper / multimodal audio transcription (multipart upload or JSON) |
| `POST` | `/v1/audio/translations` | English translation from spoken WAV audio |
| `POST` | `/v1/images/generations` | Diffusion image generation (when `--diffusion-model` is loaded) |
| `POST` | `/v1/load_lora_adapter` | Dynamically load a PEFT LoRA adapter without server restart |
| `POST` | `/v1/unload_lora_adapter` | Unload a named LoRA adapter |
| `POST` | `/sleep` | Offload GPU weights/KV state to host sleep storage |
| `POST` | `/wake_up` | Restore weights and KV pool from sleep state |
| `POST` | `/v1/weights/reload` | Reload updated weights in-place from disk |

---

## Endpoint Reference

### `POST /v1/chat/completions`

#### Supported Request Fields

- **Core**: `model` (base model or loaded LoRA adapter name), `messages`, `stream`, `stream_options` (`include_usage`), `max_tokens` (or `max_completion_tokens`), `n`, `best_of`, `beam_width`
- **Sampling**: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed`, `stop`, `logit_bias`, `logprobs`, `top_logprobs`, `priority`
- **Tools**: `tools` (`type: "function"` schema list), `tool_choice` (`"none"`, `"auto"`, `"required"`, or specific function object)
- **Guided / Structured Decoding**: `response_format` (`json_object` or `json_schema`), `guided_json`, `guided_regex`, `guided_choice`
- **Multimodal `content` array parts**:
  - `{"type": "text", "text": "..."}`
  - `{"type": "image_url", "image_url": {"url": "..."}}` (`data:image/...;base64,...`, `file://`, or `http(s)://`)
  - `{"type": "input_audio", "input_audio": {"data": "<base64-wav>", "format": "wav"}}`
  - `{"type": "video_url", "video_url": {"url": "..."}}` (directory of frame images or comma-separated frame URLs)

#### Reasoning & Tool-Call Parsing

`rinfer-server` automatically separates `<think>...</think>` blocks into `reasoning_content` (`delta.reasoning_content` when streaming) and parses `<tool_call>` blocks across Qwen/Hermes XML, Llama JSON, Gemma 4, Mistral `[TOOL_CALLS]`, DeepSeek, and GLM formats into OpenAI `tool_calls`.

#### Guided JSON / Regex Example

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "Return status ok as JSON."}],
    "temperature": 0.0,
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "status_resp",
        "schema": {
          "type": "object",
          "properties": { "status": { "type": "string", "enum": ["ok", "fail"] } },
          "required": ["status"]
        }
      }
    }
  }'
```

---

### `POST /v1/embeddings`, `/v1/rerank`, `/v1/score`, `/pooling`

- **`POST /v1/embeddings`**: Accepts `input` (single string, string array, or token IDs), `encoding_format` (`"float"` or `"base64"`), `dimensions` (Matryoshka truncation before normalization), `pooling_type`, and `normalize` (default `true`).
- **`POST /v1/rerank`** (alias `/rerank`): Accepts `query`, `documents`, `top_n`, and `return_documents`. Scores via `score_head` when loaded (cross-encoder models such as `BGE-Reranker`) or L2-normalized cosine similarity otherwise.
- **`POST /v1/score`** (alias `/score`): Accepts `text_1` and `text_2` (single string or string array).
- **`POST /pooling`** (alias `/v1/pooling`): Returns pooled vectors directly (`cls`, `mean`, `last`, `all`).

```bash
curl http://127.0.0.1:8000/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "query": "Rust GPU inference",
    "documents": ["Rust GPU engine", "banana"]
  }'
```

---

### `POST /v1/audio/transcriptions` & `/v1/audio/translations`

Accepts both standard OpenAI `multipart/form-data` (`file`, `model`, `language`, `prompt`, `response_format`) and JSON (`audio` base64 or path/URL, `language`, `prompt`). Pure-Rust WAV decoding handles stereo/mono PCM without external `ffmpeg` subprocesses.

---

### `POST /v1/responses` & `/v1/batches`

- **`POST /v1/responses`**: Compatible with OpenAI Responses API requests (`model`, `input`, `instructions`, `max_output_tokens`, `temperature`, `tools`).
- **`POST /v1/batches` / `GET /v1/batches/{id}` / `POST /v1/batches/{id}/cancel`**: Executes request arrays concurrently on the underlying continuous-batching scheduler and exposes batch lifecycle status (`validating`, `in_progress`, `completed`, `cancelled`).

---

### Dynamic LoRA, Sleep/Wake, Weight Reload & Tokenization

- **`POST /v1/load_lora_adapter`**: `{"lora_name": "sql-lora", "lora_path": "/path/to/peft-dir"}`
- **`POST /v1/unload_lora_adapter`**: `{"lora_name": "sql-lora"}`
- **`POST /sleep` / `POST /wake_up`**: Frees active GPU memory while idle and resumes serving without cold-restarting the server.
- **`POST /v1/weights/reload`**: Reloads model weights cleanly in place.
- **`POST /tokenize` / `POST /detokenize`**: Converts prompts or messages to token IDs (`{"count": ..., "max_model_len": ..., "tokens": [...]}`) and back.

---

### `POST /v1/images/generations`

Generates one or more PNG images when `rinfer serve` is started with `--diffusion-model <SPEC>`. Accepts `prompt`, `model`, `n`, `size`, `steps`, `guidance_scale`, `seed`, `negative_prompt`, and `response_format` (`"b64_json"`).

---

## Using with the Official OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")

resp = client.chat.completions.create(
    model="Qwen/Qwen3-0.6B",
    messages=[{"role": "user", "content": "Write a haiku about Rust and Metal."}],
    max_tokens=64,
    temperature=0.0,
)
print(resp.choices[0].message.content)
```

---

## Prometheus Metrics (`GET /metrics`)

| Metric | Type | Description |
|---|---|---|
| `rinfer_requests_total` | `counter` | Total submitted inference requests |
| `rinfer_requests_active` | `gauge` | Currently running sequences |
| `rinfer_requests_waiting` | `gauge` | Sequences waiting for KV/batch slots |
| `rinfer_prompt_tokens_total` | `counter` | Total prompt tokens processed |
| `rinfer_generated_tokens_total` | `counter` | Total generated completion tokens |
| `rinfer_avg_ttft_ms` | `gauge` | Mean Time to First Token across completed prefills (ms) |
| `rinfer_kv_blocks_total` | `gauge` | Total physical KV blocks in pool |
| `rinfer_kv_blocks_active` | `gauge` | Currently allocated physical KV blocks |
| `rinfer_prefix_cache_queries_total` | `counter` | Prefix block lookups performed |
| `rinfer_prefix_cache_hits_total` | `counter` | Prefix block cache hits avoiding recomputation |
