# Getting Started

This guide covers prerequisites, Cargo build options, model discovery, and running your first text, vision, and image workloads with `rinfer`.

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
cargo build --release --bin rinfer
```

### NVIDIA CUDA (Single GPU)

```bash
cargo build --release --bin rinfer --features cuda
```

### NVIDIA CUDA + NCCL (Multi-GPU `TP` and `PP`)

```bash
cargo build --release --bin rinfer --features cuda,nccl
```

### CPU Only (Linux / x86_64 / aarch64)

```bash
cargo build --release --bin rinfer
```

Optionally install the binary into `~/.cargo/bin`:

```bash
cargo install --path crates/rinfer-cli
# With NVIDIA CUDA + NCCL:
cargo install --path crates/rinfer-cli --features cuda,nccl
```

---

## Model Resolution & Supported Sources

`rinfer` does not perform implicit network downloads inside `rinfer-formats`. Instead, `resolve_model_path` resolves a `<MODEL>` argument in the following order:

1. **Direct file path**:
   - A `.gguf` file (`ResolvedModel::GgufFile`)
   - A `.safetensors` file (resolves to its parent directory as `ResolvedModel::SafetensorsDir`)
2. **Local directory**: Any directory containing `config.json` and `model.safetensors` / `model.safetensors.index.json` (or Diffusers pipeline subdirectories such as `transformer/`, `unet/`, `vae/`, `text_encoder/`, `scheduler/`).
3. **Local HuggingFace cache**: Matches `models--org--repo` under `$HF_HOME/hub/models--<org>--<repo>/snapshots/<rev>`, preferring snapshots that contain both `config.json` and weight files (`model.safetensors` or `model.safetensors.index.json` or `.gguf`). Defaults to `~/.cache/huggingface` when `HF_HOME` is unset.

To cache a HuggingFace model locally beforehand:

```bash
pip install huggingface_hub
huggingface-cli download Qwen/Qwen3-0.6B
```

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

### One-Shot Text Generation

```bash
./target/release/rinfer run Qwen/Qwen3-0.6B \
  --device auto \
  --kv-dtype bf16 \
  --max-tokens 128 \
  --temp 0 \
  --prompt "Summarize continuous batching in two sentences."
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

### OpenAI-Compatible API Server

```bash
./target/release/rinfer serve Qwen/Qwen3-0.6B \
  --host 0.0.0.0 \
  --port 8000 \
  --kv-dtype fp8
```

Verify the server is live:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
```

---

## Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| `CUDA backend requires building with --features cuda` | Rebuild with `cargo build --release --bin rinfer --features cuda` (or `cuda,nccl` for multi-GPU). |
| `could not resolve model '<id>' as a local path or cached HuggingFace repo` | Ensure the local path exists or download the snapshot into `$HF_HOME/hub` (e.g., `hf download <repo>`). |
| Metal shader compilation error during macOS build | Install Xcode Command Line Tools (`xcode-select --install`) so `xcrun -sdk macosx metal` and `metallib` are available. |
| Out of GPU memory with Diffusion + LLM on one GPU | Pass `--offload` on `rinfer image` or `--diffusion-offload` on `rinfer serve` to enable sequential stage offloading (text encoder, denoiser, VAE), or use `--kv-dtype fp8` for the LLM KV cache. |
