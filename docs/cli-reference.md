# CLI Reference

All functionality ships in one binary: `rinfer`.

```bash
rinfer <SUBCOMMAND> [OPTIONS]
```

Subcommands:
- [`rinfer run`](#rinfer-run)
- [`rinfer serve`](#rinfer-serve)
- [`rinfer bench`](#rinfer-bench)
- [`rinfer embed`](#rinfer-embed)
- [`rinfer transcribe`](#rinfer-transcribe)
- [`rinfer image`](#rinfer-image)
- [`rinfer inspect`](#rinfer-inspect)
- [`rinfer models`](#rinfer-models)

---

## Common Hardware & Cache Options

| Flag | Values | Default | Description |
|---|---|---|---|
| `--device <DEV>` | `auto`, `cpu`, `metal`, `metal:<idx>`, `cuda`, `cuda:<idx>` | `auto` | Execution backend (`auto` selects Metal on macOS, CUDA when compiled with `--features cuda` and GPUs exist, otherwise CPU) |
| `--kv-dtype <DTYPE>` | `bf16`, `f16`, `fp8`, `f32` | `bf16` | KV cache storage precision (`fp8` halves KV VRAM/unified-memory usage) |
| `--tp <N>` | Integer `>= 1` | `1` | Tensor Parallelism degree |
| `--pp <N>` | Integer `>= 1` | `1` | Pipeline Parallelism degree (requires `cuda,nccl` for multi-GPU CUDA or multi-device Metal/CPU execution) |
| `--ep <N>` | Integer `>= 1` | `1` | Expert Parallelism degree for Sparse MoE models (`all_to_all` token dispatch) |
| `--dp <N>` | Integer `>= 1` | `1` | Data Parallelism worker replicas behind prefix-aware `DataParallelRouter` (`serve` and `bench`) |
| `--devices <CSV>` | e.g. `0,1,2,3` or `cuda:0,cuda:1` | Auto-assigned | Explicit device ordinal list of length `tp * pp` |
| `--no-prefix-cache` | Boolean flag | `false` | Disable Automatic Prefix Caching (enabled by default) |
| `--download` | Boolean flag | `false` | Download missing HuggingFace repositories automatically when not found in local `$HF_HOME/hub` cache |
| `--lora <NAME=PATH>` | Repeatable `NAME=PATH` | Empty | Pre-load one or more PEFT LoRA adapters at startup |
| `--kv-offload-dir <DIR>` | Directory path | None | Enable NVMe / local disk KV block offloading when GPU KV slots fill up |
| `--kv-offload-max-gb <F64>` | Float GB | `8.0` | Maximum disk capacity budget in GiB for NVMe KV block offloading |

---

## Subcommands

### `rinfer run`

Run one-shot generation (`--prompt`) or start an interactive multimodal chat REPL (omit `--prompt`). Inside the REPL, type `/image <path>` to attach an image to the next turn, or `/exit` / `/quit` to quit.

```bash
rinfer run <MODEL> [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `<MODEL>` | Required | Local `.gguf`, model directory, or HF repo ID |
| `--prompt <TEXT>` | None | One-shot prompt; enters interactive streaming REPL if omitted |
| `--image <PATH>` | Empty | Repeatable local image path(s) for VLM inference |
| `--audio <PATH>` | Empty | Repeatable local WAV audio file path(s) for multimodal audio |
| `--video-frames <PATH>` | Empty | Repeatable frame image path(s) packed into a 3D M-RoPE video clip |
| `--system <TEXT>` | None | Custom system message prepended to the prompt |
| `--max-tokens <N>` | `256` | Maximum output tokens per turn |
| `--temp <F32>` | `0.0` (greedy) | Sampling temperature |
| `--top-p <F32>` | `1.0` | Nucleus sampling probability mass |
| `--top-k <N>` | `0` (disabled) | Top-K candidate cutoff |
| `--seed <U64>` | None | Deterministic PRNG seed |
| `--no-think` | `false` | Suppress model `<think>...</think>` reasoning block when supported by the template |
| `--speculative-method <NAME>` | `none` | Speculative decoding mode: `none`, `ngram`, `draft`, or `mtp` |
| `--speculative-model <MODEL>` | None | Draft model path or HF repo ID when `--speculative-method draft` |
| `--num-speculative-tokens <N>` | `4` | Draft lookahead length `K` per verification step |
| `--node-rank <N>` | `0` | Multi-node rank index (`0 .. num_nodes - 1`) |
| `--num-nodes <N>` | `1` | Total node count for distributed TCP/NCCL clusters |
| `--master-addr <HOST:PORT>` | None | Coordinator address for multi-node `TcpCommunicator` handshake |

Plus all [Common Hardware & Cache Options](#common-hardware--cache-options).

---

### `rinfer serve`

Start the unified OpenAI-compatible HTTP / SSE server supporting chat, completions, responses, batches, embeddings, reranking, audio transcription, dynamic LoRA, and image generation.

```bash
rinfer serve [MODEL] [OPTIONS]
```

> **Note**: `<MODEL>` may be omitted only when `--diffusion-model` is provided (for an image-only server).

| Flag | Default | Description |
|---|---|---|
| `[MODEL]` | Required unless `--diffusion-model` | Primary LLM, VLM, Embedding, Reranker, or Audio model |
| `--host <ADDR>` | `0.0.0.0` | HTTP bind IP address |
| `--port <PORT>` | `8000` | HTTP listen port |
| `--max-num-seqs <N>` | `64` | Maximum active sequences per scheduler step |
| `--max-batched-tokens <N>` | `2048` | Token budget per continuous-batching step (supports chunked prefill) |
| `--gpu-mem-util <F32>` | `0.85` | Target fraction of free GPU memory allocated to the KV pool |
| `--task <MODE>` | `auto` | Execution task mode: `auto`, `generate`, `embed`, `rerank`, `score`, `classify`, or `pooling` |
| `--api-key <SECRET>` | None | Require `Authorization: Bearer <SECRET>` on all routes except `/health` |
| `--diffusion-model <SPEC>` | None | Diffusers directory, HF ID, `synthetic-flux`, or `synthetic-sd` for `/v1/images/generations` |
| `--diffusion-offload` | `false` | Enable sequential stage offloading on the served diffusion pipeline |
| `--speculative-method <NAME>` | `none` | `none`, `ngram`, `draft`, or `mtp` |
| `--speculative-model <MODEL>` | None | Draft model spec when `--speculative-method draft` |
| `--num-speculative-tokens <N>` | `4` | Draft lookahead tokens per verify step |
| `--role <ROLE>` | `standalone` | Disaggregated serving role: `standalone`, `prefill`, or `decode` |
| `--disagg-addr <HOST:PORT>` | None | TCP listen address for KV cache handoff when `--role prefill` |
| `--prefill-peer <HOST:PORT>` | None | Prefill worker TCP address when `--role decode` |
| `--node-rank <N>` | `0` | Multi-node rank index |
| `--num-nodes <N>` | `1` | Total nodes in multi-node cluster |
| `--master-addr <HOST:PORT>` | None | Cluster master host:port for multi-node coordination |

Plus all [Common Hardware & Cache Options](#common-hardware--cache-options).

---

### `rinfer bench`

Benchmark Time-to-First-Token (`TTFT`), per-request and aggregate decode throughput (`tok/s`), and continuous-batching scaling across one or more concurrency levels.

```bash
rinfer bench <MODEL> [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `<MODEL>` | Required | LLM / VLM / MoE model to benchmark |
| `--prompt-len <N>` | `256` | Synthetic prompt token length per request |
| `--gen-len <N>` | `64` | Output tokens generated per request |
| `--concurrency <CSV>` | `1,4` | Comma-separated concurrency sweeps (e.g. `1,4,8,16`) |
| `--device <DEV>` | `auto` | Compute device |
| `--kv-dtype <DTYPE>` | `bf16` | KV cache precision |
| `--tp <N>` | `1` | Tensor Parallelism degree |
| `--pp <N>` | `1` | Pipeline Parallelism degree |
| `--ep <N>` | `1` | Expert Parallelism degree |
| `--dp <N>` | `1` | Data Parallelism replica count |
| `--devices <CSV>` | Auto | Explicit device list |
| `--speculative-method <NAME>` | `none` | Speculative mode (`none`, `ngram`, `draft`, `mtp`) |
| `--speculative-model <MODEL>` | None | Draft model spec |
| `--num-speculative-tokens <N>` | `4` | Speculative lookahead tokens |

---

### `rinfer embed`

Compute dense embeddings directly from the CLI for encoder (`BERT`, `RoBERTa`, `ModernBERT`, `XLM-RoBERTa`, `BGE-M3`) or decoder (`Qwen3-Embedding`, causal hidden states) models.

```bash
rinfer embed <MODEL> --input <TEXT> [--input <TEXT>...] [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `<MODEL>` | Required | Local directory or HF repo ID |
| `--input <TEXT>` | Required | Repeatable text inputs to embed |
| `--pooling <STRATEGY>` | Model default | Pooling strategy (`cls`, `mean`, `last`, `all`) |
| `--dimensions <N>` | Full hidden size | Optional Matryoshka truncation dimension |
| `--no-normalize` | `false` | Disable L2 normalization |
| `--json` | `false` | Print raw JSON embedding array payload |
| `--device <DEV>` | `auto` | Compute device |
| `--download` | `false` | Download missing HF snapshot |

---

### `rinfer transcribe`

Transcribe a WAV audio file using a Whisper or multimodal audio checkpoint.

```bash
rinfer transcribe <MODEL> --audio <FILE.wav> [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `<MODEL>` | Required | Whisper / multimodal audio model path or HF repo ID |
| `--audio <PATH>` | Required | Path to `.wav` file (mono/stereo PCM decoded to 16 kHz) |
| `--language <CODE>` | None | Optional ISO language code hint (e.g. `en`) |
| `--prompt <TEXT>` | None | Optional conditioning text prompt |
| `--json` | `false` | Emit JSON response payload |
| `--device <DEV>` | `auto` | Compute device |
| `--download` | `false` | Download missing HF snapshot |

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

---

### `rinfer inspect`

Inspect model metadata, quantization format, parameter count, layer composition, and per-token KV cache memory without loading the execution runtime. Works on full checkpoints and config-only HuggingFace snapshots.

```bash
rinfer inspect <MODEL>
```

---

### `rinfer models`

Print the built-in compatibility table covering all 27 supported 2026 model families, 10 weight/KV formats, and diffusion pipelines.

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
