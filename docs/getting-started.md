# Getting Started

This guide covers prebuilt binary installation, Homebrew, Docker images, Cargo source builds, model discovery, and running your first text, embedding, vision, audio, and image workloads with `rinfer`.

---

## Prebuilt Binaries, Homebrew & Docker

### 1. One-Line Shell Installer (macOS Apple Silicon & Linux)

Auto-detects your platform (`aarch64-apple-darwin`, `x86_64-unknown-linux-gnu-cuda`, or `x86_64-unknown-linux-gnu-cpu`), verifies SHA-256 checksums, and installs `rinfer`:

```bash
curl -fsSL https://raw.githubusercontent.com/skundu42/rinfer/main/install.sh | sh
```

Optional environment overrides:

| Variable | Values | Default |
|---|---|---|
| `RINFER_VERSION` | `latest` or release tag (`v0.1.0`) | `latest` |
| `RINFER_VARIANT` | `auto`, `cuda`, `cpu` (Linux only) | `auto` |
| `RINFER_INSTALL_DIR` | Target binary directory | `/usr/local/bin` or `~/.local/bin` |

### 2. Homebrew (`macOS` & `Linux`)

```bash
brew tap skundu42/rinfer https://github.com/skundu42/rinfer.git
brew install rinfer
```

### 3. Docker Container Images (`ghcr.io/skundu42/rinfer`)

```bash
# NVIDIA CUDA + NCCL runtime image
docker run --gpus all -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  ghcr.io/skundu42/rinfer:latest \
  serve Qwen/Qwen3-0.6B --download --host 0.0.0.0 --port 8000

# CPU-only image
docker run -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  ghcr.io/skundu42/rinfer:latest-cpu \
  serve Qwen/Qwen3-0.6B --download --host 0.0.0.0 --port 8000
```

### 4. Cutting a New Automated Release (Maintainers)

Pushing a version tag (`v*`) automatically triggers `.github/workflows/release.yml` to build all three release tarballs, publish a GitHub Release with `checksums.txt`, update `Formula/rinfer.rb`, and push `:vX.Y.Z`, `:latest`, and `:-cpu` images to `ghcr.io/skundu42/rinfer`:

```bash
git tag v0.1.0
git push origin v0.1.0
```

---

## Prerequisites

| Platform / Target | Required Toolchain & System Dependencies |
|---|---|
| **All platforms** | Rust stable toolchain (`rustc` + `cargo`, Rust 2021 edition) |
| **macOS (Apple Silicon / Metal)** | Xcode Command Line Tools (`xcrun metal` and `xcrun metallib` for AOT shader compilation; Apple `Accelerate` framework linked automatically) |
| **Linux / Windows CPU** | Standard C toolchain (`build-essential` on Debian/Ubuntu) |
| **NVIDIA CUDA** | CUDA 12.4+ runtime libraries dynamically loaded at runtime (`libcuda`, `libnvrtc`, `libcublas`); no compile-time `nvcc` required because kernels compile via NVRTC JIT |
| **NVIDIA Multi-GPU (`nccl`)** | `libnccl2` (NCCL 2.18+) installed on the host alongside CUDA 12.4+ |

---

## Building from Source

Clone the repository and build the `rinfer` release binary from the workspace root:

```bash
git clone https://github.com/skundu42/rinfer.git
cd rinfer
```

### Apple Silicon (Metal + Accelerate CPU)

Metal and Apple Accelerate are enabled automatically on `target_os = "macos"`:

```bash
cargo build --release -p rinfer-cli
```

### NVIDIA CUDA (Single GPU)

```bash
cargo build --release -p rinfer-cli --features cuda
```

### NVIDIA CUDA + NCCL (Multi-GPU `TP`, `PP`, `EP`)

```bash
cargo build --release -p rinfer-cli --features cuda,nccl
```

### CPU Only (Linux / x86_64 / aarch64)

```bash
cargo build --release -p rinfer-cli
```

Optionally install the binary into `~/.cargo/bin`:

```bash
cargo install --path crates/rinfer-cli
# With NVIDIA CUDA + NCCL:
cargo install --path crates/rinfer-cli --features cuda,nccl
```

---

## Model Resolution & Supported Sources

`rinfer-formats` resolves a `<MODEL>` argument in the following order:

1. **Direct file path**:
   - A `.gguf` file (`ResolvedModel::GgufFile`)
   - A `.safetensors` file (resolves to its parent directory as `ResolvedModel::SafetensorsDir`)
2. **Local directory**: Any directory containing `config.json` and `model.safetensors` / `model.safetensors.index.json` (or Diffusers pipeline subdirectories such as `transformer/`, `unet/`, `vae/`, `text_encoder/`, `scheduler/`).
3. **Local HuggingFace cache**: Matches `models--org--repo` under `$HF_HOME/hub/models--<org>--<repo>/snapshots/<rev>`, preferring snapshots that contain both `config.json` and weight files (`model.safetensors` or `model.safetensors.index.json` or `.gguf`). Defaults to `~/.cache/huggingface` when `HF_HOME` is unset.
4. **Optional auto-download (`--download`)**: When `--download` is passed on `run`, `serve`, `embed`, or `transcribe`, missing HuggingFace repositories are fetched automatically from HuggingFace Hub using `curl` / `hf` into the local HF cache.

> **Note**: `rinfer inspect <MODEL>` works even on config-only HuggingFace snapshots (when `config.json` is cached without downloading weights), reporting exact layer structure, mixer types, and KV cache memory per token.

For quick smoke tests without downloading checkpoints, diffusion subcommands (`rinfer image` and `rinfer serve --diffusion-model`) also accept synthetic built-in pipelines:
- `synthetic-flux`
- `synthetic-sd`

---

## First Runs

### Verify Device & Supported Models

```bash
./target/release/rinfer models
./target/release/rinfer inspect Qwen/Qwen3-0.6B
```

### One-Shot Text Generation & Speculative Decoding

```bash
# Standard BF16 run
./target/release/rinfer run Qwen/Qwen3-0.6B \
  --device auto \
  --kv-dtype bf16 \
  --max-tokens 128 \
  --temp 0 \
  --prompt "Summarize continuous batching in two sentences."

# N-gram speculative decoding with zero quality loss
./target/release/rinfer run Qwen/Qwen3-0.6B \
  --device auto \
  --speculative-method ngram \
  --num-speculative-tokens 4 \
  --max-tokens 128 \
  --prompt "Repeat the phrase Rust inference engine five times."
```

### Interactive Chat & Multimodal REPL

Omit `--prompt` to enter interactive chat mode. Prefix caching stays enabled across turns by default, so repeated conversation prefixes skip redundant prefill work:

```bash
./target/release/rinfer run Qwen/Qwen2.5-VL-3B-Instruct --device auto
```

Inside the REPL:
- Type any message and press Enter to stream the response.
- Type `/image /path/to/image.png` to attach an image to your next message.
- Type `/exit` or `/quit` to exit.

You can also pass `--image`, `--audio`, or `--video-frames` directly on `rinfer run`.

### Embeddings & Audio Transcription

```bash
# Compute normalized text embeddings from encoder or decoder models
./target/release/rinfer embed BAAI/bge-m3 --input "Rust GPU inference" --json

# Transcribe a 16kHz PCM WAV file with Whisper
./target/release/rinfer transcribe openai/whisper-small --audio sample.wav --language en
```

### OpenAI-Compatible API Server

```bash
./target/release/rinfer serve Qwen/Qwen3-0.6B \
  --host 0.0.0.0 \
  --port 8000 \
  --kv-dtype fp8 \
  --api-key dev-secret
```

Verify the server is live:

```bash
curl http://127.0.0.1:8000/health
curl -H "Authorization: Bearer dev-secret" http://127.0.0.1:8000/v1/models
```

---

## Verified Apple M3 Pro Benchmarks (`Qwen/Qwen3-0.6B`)

Measured on Apple Silicon M3 Pro (`--device metal`, release build `./target/release/rinfer`):

| Workload | Metric |
|---|---|
| `rinfer run` Metal (`bf16` KV, `temp=0`, `64` tok) | `70.6 tok/s` decode (`862.8ms` TTFT, `1.71s` wall; `79.4 tok/s` peak post-M2) |
| `rinfer run` Metal (`ngram` speculative, `32` tok) | `68.3 tok/s` |
| `rinfer bench` Metal `c=1` (`128+64`) | `34.7 tok/s` |
| `rinfer bench` Metal `c=4` (`128+64`) | `167.7 tok/s` aggregate (`41.9 tok/s/req`, `375.8ms` avg TTFT) |
| `rinfer bench` Metal `c=8` (`128+64`) | `247.5 tok/s` aggregate (`30.9 tok/s/req`; `284.0 tok/s` peak post-M2) |

---

## Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| `CUDA backend requires building with --features cuda` | Rebuild with `cargo build --release -p rinfer-cli --features cuda` (or `cuda,nccl` for multi-GPU). |
| `could not resolve model '<id>' as a local path or cached HuggingFace repo` | Ensure the local path exists, download the snapshot into `$HF_HOME/hub`, or pass `--download`. |
| Metal shader compilation error during macOS build | Install Xcode Command Line Tools (`xcode-select --install`) so `xcrun -sdk macosx metal` and `metallib` are available. |
| Out of GPU memory with Diffusion + LLM on one GPU | Pass `--offload` on `rinfer image` or `--diffusion-offload` on `rinfer serve` to enable sequential stage offloading, use `--kv-dtype fp8`, or add `--kv-offload-dir /tmp/kv-offload`. |
