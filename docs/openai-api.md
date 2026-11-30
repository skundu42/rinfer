# OpenAI API & Metrics

`rinfer serve` exposes an Axum HTTP/1.1 + Server-Sent Events (SSE) API compatible with OpenAI client SDKs, alongside `/health` and Prometheus `/metrics` endpoints. CORS is permissive by default.

---

## Endpoints Summary

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness probe returning `{"status":"ok"}` |
| `GET` | `/metrics` | Prometheus text exposition format (`text/plain; version=0.0.4`) |
| `GET` | `/v1/models` | Lists loaded LLM/VLM and diffusion models |
| `POST` | `/v1/chat/completions` | Chat completions (streaming SSE & non-streaming, VLMs, `<think>` & `<tool_call>` parsing) |
| `POST` | `/v1/completions` | Legacy raw text completions (streaming SSE & non-streaming) |
| `POST` | `/v1/images/generations` | Image generation returning base64-encoded PNGs |

Errors return JSON with an HTTP error status (`400`, `500`, or `501`):

```json
{
  "error": {
    "message": "error description",
    "type": "rinfer_error"
  }
}
```

---

## Endpoints Detail

### `GET /v1/models`

Lists active models. When only an LLM is loaded, one `owned_by: "rinfer"` entry appears. When `--diffusion-model` is loaded (alone or alongside an LLM), an `owned_by: "rinfer-diffusion"` entry is included.

```json
{
  "object": "list",
  "data": [
    {
      "id": "Qwen/Qwen3-0.6B",
      "object": "model",
      "created": 1796025000,
      "owned_by": "rinfer"
    },
    {
      "id": "synthetic-flux",
      "object": "model",
      "created": 1796025000,
      "owned_by": "rinfer-diffusion"
    }
  ]
}
```

---

### `POST /v1/chat/completions`

#### Request Body Fields

| Field | Type | Default | Description |
|---|---|---|---|
| `model` | `string?` | Loaded model ID | Echoed back in responses |
| `messages` | `array` | Required | Objects with `role` (`"system"`, `"user"`, `"assistant"`) and `content` (string or OpenAI content parts array) |
| `stream` | `boolean` | `false` | Stream `chat.completion.chunk` SSE events when `true` |
| `stream_options` | `object?` | `null` | `{"include_usage": true}` appends final usage object to the terminal chunk |
| `temperature` | `float?` | Model default / `0.7` | Sampling temperature |
| `top_p` | `float?` | Model default / `0.95` | Nucleus sampling threshold |
| `top_k` | `integer?` | Model default / `20` | Top-K cutoff |
| `min_p` | `float?` | `0.0` | Minimum probability ratio relative to max probability |
| `max_tokens` | `integer?` | `512` | Max output tokens (overridden by `max_completion_tokens` if set) |
| `max_completion_tokens` | `integer?` | `null` | Max output tokens (takes precedence over `max_tokens`) |
| `stop` | `string \| string[]?` | `[]` | Stop sequences |
| `seed` | `integer?` | `null` | Deterministic PRNG seed |
| `presence_penalty` | `float?` | `0.0` | Presence penalty |
| `frequency_penalty` | `float?` | `0.0` | Frequency penalty |
| `repetition_penalty` | `float?` | `1.0` | Multiplicative repetition penalty (`> 1.0` penalizes repeats) |
| `enable_thinking` | `boolean?` | `null` | Passed into HuggingFace Jinja2 chat template context |

#### Multimodal Messages (`image_url`)

`messages[].content` accepts OpenAI multimodal content part arrays:

```json
{
  "role": "user",
  "content": [
    { "type": "image_url", "image_url": { "url": "data:image/png;base64,..." } },
    { "type": "text", "text": "What is shown here?" }
  ]
}
```

Supported `image_url.url` sources decoded by `decode_image_source`:
- `data:image/...;base64,<PAYLOAD>`: Base64 inline images
- `file:///path/to/image.png`: Local file URL
- `http://<host>/<path>`: Plain HTTP URL (fetched via built-in HTTP/1.1 TCP client)
- Plain local filesystem paths (e.g. `./image.png`)

`rinfer-server` automatically injects the target architecture's placeholder token in place of each `image_url` part:
- `Qwen2` / `Qwen3` / `Qwen3Next` (`Qwen2.5-VL`, `Qwen3-VL`, `Qwen3.5`): `<|vision_start|><|image_pad|><|vision_end|>`
- `Gemma3` / `Gemma4`: `<start_of_image>`
- Other architectures: `<image>`

#### Reasoning & Tool-Call Parsing

Both streaming (`delta`) and non-streaming (`message`) responses parse reasoning and tool tags natively:
- `<think>...</think>` blocks are extracted into `reasoning_content` (`delta.reasoning_content` while streaming, `choices[0].message.reasoning_content` when complete), keeping visible text in `content`.
- `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` blocks are extracted into OpenAI `tool_calls` (`finish_reason` becomes `"tool_calls"` when non-empty and otherwise `"stop"`).

#### Streaming SSE Example

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "Explain KV cache compression."}],
    "max_tokens": 128,
    "temperature": 0.0,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

---

### `POST /v1/completions`

Raw prompt completion without applying a chat template. Accepts `prompt`, `model`, `stream`, `stream_options`, `temperature`, `top_p`, `top_k`, `min_p`, `max_tokens` (default `256`), `stop`, `seed`, `presence_penalty`, `frequency_penalty`, and `repetition_penalty`. Returns `object: "text_completion"` JSON or SSE chunks ending with `data: [DONE]`.

---

### `POST /v1/images/generations`

Generates one or more PNG images when `rinfer serve` is started with `--diffusion-model <SPEC>`. Returns `501 Not Implemented` if no diffusion pipeline is loaded.

#### Request Body Fields

| Field | Type | Default | Description |
|---|---|---|---|
| `prompt` | `string` | Required | Positive text prompt |
| `model` | `string?` | Loaded diffusion model | Diffusion model name |
| `n` | `integer?` | `1` | Number of images to generate |
| `size` | `string?` | `"512x512"` | Output dimensions (`WIDTHxHEIGHT`) |
| `steps` | `integer?` | `4` | Denoising / flow-matching step count |
| `guidance_scale` | `float?` | `3.5` | FLUX guidance / SD CFG scale |
| `seed` | `integer?` | `null` | Seed for deterministic latent sampling |
| `negative_prompt` | `string?` | `null` | Negative guidance prompt |
| `response_format` | `string?` | `"b64_json"` | Server currently emits `data[].b64_json` PNG strings |

#### Example Request

```bash
curl http://127.0.0.1:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "synthetic-flux",
    "prompt": "a neon skyline over calm water",
    "size": "256x256",
    "steps": 4,
    "seed": 42
  }'
```

Response payload:

```json
{
  "created": 1796025000,
  "data": [
    { "b64_json": "iVBORw0KGgoAAAANSUhEUgAA..." }
  ]
}
```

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
