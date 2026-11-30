# CLI Reference

The `rinfer` binary exposes six subcommands: `run`, `serve`, `bench`, `image`, `inspect`, and `models`.

```text
rinfer <COMMAND> [OPTIONS]
```

---

## Common Options

### Device Strings (`--device`)

| Value | Behavior |
|---|---|
| `auto` | Default. Uses `metal:0` on macOS, `cuda:0` on Linux/Windows when built with `--features cuda`, and `cpu` otherwise. |
| `cpu` | Forces the CPU backend (Apple Accelerate AMX / NEON / Rayon). |
| `metal` or `metal:N` | Targets Apple Metal device index `N` (defaults to `0`, macOS only). |
| `cuda` or `cuda:N` | Targets NVIDIA CUDA ordinal `N` (defaults to `0`, requires `--features cuda`). |

### KV Cache Dtypes (`--kv-dtype`)

| Value | Aliases | Notes |
|---|---|---|
| `bf16` | `bfloat16` | Default. Balanced precision and speed. |
| `f16` | `fp16`, `float16` | IEEE FP16 KV cache. |
| `f32` | `fp32`, `float32` | Full precision KV cache (2x memory vs BF16/F16). |
| `fp8` | `f8e4m3`, `e4m3` | Compresses KV cache bytes by 2x vs BF16/F16 with dynamic per-layer scaling. |

---

## Subcommands

### `rinfer run`

Run one-shot streaming generation (with `--prompt`) or an interactive multi-turn REPL.

```bash
rinfer run <MODEL> [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `<MODEL>` | Required | Local `.gguf`, Safetensors directory, or cached HuggingFace repo ID |
| `--prompt <STR>` | None | Prompt text for one-shot mode; omitting starts interactive chat REPL |
| `--image <PATH>` | Empty | Image file path(s) to attach (repeatable: `--image a.png --image b.png`) |
| `--system <STR>` | None | Optional system prompt prepended to chat history |
| `--device <DEV>` | `auto` | Compute device (`auto`, `cpu`, `metal`, `cuda`, `cuda:N`) |
| `--kv-dtype <DT>` | `bf16` | KV cache dtype (`bf16`, `f16`, `f32`, `fp8`) |
| `--tp <N>` | `1` | Tensor Parallel degree across layers |
| `--pp <N>` | `1` | Pipeline Parallel degree across stages |
| `--devices <CSV>` | Auto | Explicit comma-separated device list of length `tp * pp` (e.g. `cuda:0,cuda:1`) |
| `--max-tokens <N>` | `256` | Maximum generated tokens per turn |
| `--temp <F32>` | Model default | Sampling temperature (`0` for greedy decoding) |
| `--top-p <F32>` | Model default | Nucleus sampling probability cutoff |
| `--top-k <N>` | Model default | Top-K candidate filter (`0` disables) |
| `--seed <U64>` | Random | Deterministic PRNG seed |
| `--no-think` | `false` | Passes `enable_thinking = false` to chat template when supported |
| `--no-prefix-cache` | `false` | Disables Automatic Prefix Caching (APC) |

**Interactive REPL commands** (when `--prompt` is omitted):
- `/image <path>`: Queues an image file to attach to the next user turn (automatically inserts the model-specific image token placeholder if omitted).
- `/exit` or `/quit`: Exits the REPL cleanly.

---

### `rinfer serve`

Start the Axum OpenAI-compatible HTTP/SSE server for LLMs, VLMs, and optionally Diffusion image generation.

```bash
rinfer serve [<MODEL>] [OPTIONS]
```

At least one of `<MODEL>` or `--diffusion-model` must be supplied. Supplying only `--diffusion-model` starts a diffusion-only OpenAI image server. Supplying both serves LLMs/VLMs and images from one endpoint.

| Flag | Default | Description |
|---|---|---|
| `<MODEL>` | Optional* | Text / VLM model path or HF repo ID (*required unless `--diffusion-model` is set) |
| `--host <IP>` | `0.0.0.0` | Listen address |
| `--port <PORT>` | `8000` | Listen port |
| `--device <DEV>` | `auto` | Compute device (`auto`, `cpu`, `metal`, `cuda`, `cuda:N`) |
| `--max-num-seqs <N>` | `64` | Maximum concurrent active sequences in `ContinuousScheduler` |
| `--max-batched-tokens <N>` | `2048` | Maximum tokens scheduled in a single step (controls chunked prefill size) |
| `--gpu-mem-util <F32>` | `0.85` | Fraction of free device memory allocated to KV blocks |
| `--kv-dtype <DT>` | `bf16` | KV cache dtype (`bf16`, `f16`, `f32`, `fp8`) |
| `--tp <N>` | `1` | Tensor Parallel degree |
| `--pp <N>` | `1` | Pipeline Parallel degree |
| `--devices <CSV>` | Auto | Explicit comma-separated device list of length `tp * pp` |
| `--diffusion-model <SPEC>` | None | Optional Diffusers model directory, `synthetic-flux`, or `synthetic-sd` |
| `--diffusion-offload` | `false` | Enables sequential stage offloading for the diffusion pipeline |
| `--no-prefix-cache` | `false` | Disables Automatic Prefix Caching (APC) |

---

### `rinfer bench`

Benchmark Time to First Token (TTFT) and aggregate decode throughput across one or more concurrency levels using synthetic token prompts of length `--prompt-len`.

```bash
rinfer bench <MODEL> [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `<MODEL>` | Required | Model path or cached HF repo ID |
| `--prompt-len <N>` | `256` | Number of synthetic prompt tokens per request |
| `--gen-len <N>` | `64` | Exact number of tokens generated per request |
| `--concurrency <CSV>` | `1,4` | Comma-separated concurrency levels to benchmark sequentially (e.g. `1,4,8`) |
| `--device <DEV>` | `auto` | Compute device |
| `--kv-dtype <DT>` | `bf16` | KV cache dtype |
| `--tp <N>` | `1` | Tensor Parallel degree |
| `--pp <N>` | `1` | Pipeline Parallel degree |
| `--devices <CSV>` | Auto | Explicit comma-separated device list |

---

### `rinfer image`

Generate PNG images using a Diffusers directory (`FLUX.1` / `SDXL` / `SD 1.5`) or synthetic pipelines (`synthetic-flux`, `synthetic-sd`).

```bash
rinfer image <MODEL> --prompt <TEXT> [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `<MODEL>` | Required | Diffusers directory, HF cached repo ID, `synthetic-flux`, or `synthetic-sd` |
| `--prompt <STR>` | Required | Positive text prompt |
| `--negative-prompt <STR>` | None | Negative guidance prompt (Classifier-Free Guidance for UNet pipelines) |
| `--size <WxH>` | `512x512` | Output image resolution in pixels (`WIDTHxHEIGHT`, e.g. `512x512`, `1024x1024`) |
| `--steps <N>` | `4` | Number of denoising / flow-matching steps |
| `--guidance <F32>` | `3.5` | Guidance scale (FLUX distilled guidance / SD CFG scale) |
| `--seed <U64>` | Random | Deterministic latent noise seed |
| `--device <DEV>` | `auto` | Compute device |
| `--offload` | `false` | Enables sequential stage offloading to minimize peak VRAM |
| `--scheduler <NAME>` | `auto` | Scheduler override (`auto`, `flowmatch`, `euler`, `ddim`, `dpm++`) |
| `--n <N>` | `1` | Number of images to generate (`n > 1` writes `<stem>_0.png`, `<stem>_1.png`, ...) |
| `-o, --output <PATH>` | `out.png` | Destination PNG file path (or base path when `--n > 1`) |

Accepted `--scheduler` aliases:
- `auto`: Auto-detect from `scheduler/scheduler_config.json` (defaults to `flowmatch` for FLUX, `euler` for SD/SDXL)
- `flowmatch` (`flow_match`, `flux`)
- `euler`
- `ddim`
- `dpm++` (`dpm`, `dpm_solver`)

---

### `rinfer inspect`

Inspect model metadata, quantization format, parameter count, layer composition, and per-token KV cache memory without loading the execution runtime. Works on full checkpoints and config-only HuggingFace snapshots.

```bash
rinfer inspect <MODEL>
```

---

### `rinfer models`

Print the built-in compatibility table covering all 21 supported 2026 model families, 10 weight/KV formats, and diffusion pipelines.

```bash
rinfer models
```

---

## Environment Variables

| Variable | Purpose | Default |
|---|---|---|
| `HF_HOME` | HuggingFace cache root used to locate `$HF_HOME/hub/models--*` snapshots | `~/.cache/huggingface` |
| `RUST_LOG` | `tracing_subscriber` filter (e.g. `rinfer=debug,info`) | `rinfer=info,warn` |
| `RINFER_REQUIRE_MULTI_GPU` | Set to `1` in multi-GPU CI/test runs so NCCL tests fail instead of skipping when `<2` GPUs exist | Unset |
