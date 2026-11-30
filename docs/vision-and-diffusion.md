# Vision & Diffusion Pipelines

`rinfer` supports multimodal Vision-Language Models (`rinfer-vision`) and end-to-end Text-to-Image Diffusion / Flow-Matching pipelines (`rinfer-diffusion`) in the same binary and HTTP server as text LLMs.

---

## Vision-Language Models (`rinfer-vision`)

### Vision Encoders

| Encoder | Target Models | Architecture Details |
|---|---|---|
| `QwenVlVisionEncoder` | Qwen2.5-VL, Qwen3-VL, Qwen3.5 VL | Dynamic resolution patching (`patch_size=14`, `temporal_patch_size=2`, `spatial_merge_size=2`), 2D Spatial Vision RoPE via `backend.mrope`, optional `visual.pos_embed.weight` bilinear resize, GPU `split_qkv`, spatial window attention + full attention layers (`fullatt_block_indexes`), spatial merge MLP projector |
| `SiglipVisionEncoder` | Gemma-3, Gemma-4, SigLIP-based VLMs | Patch convolution embedding + learned position embeddings, multi-head self-attention with biases + GELU MLP blocks, selectable standard MLP projector or Gemma 3/4 `mm_input_projection_weight` with `mm_soft_emb_norm` RMSNorm and 2D spatial average pooling (`avg_pool_kernel`) |

### Image Input & Preprocessing

Images are decoded via `decode_image_source` from:
- Raw filesystem paths (e.g. `rinfer run <model> --image ./cat.png`)
- `file:///absolute/path/to/image.png`
- `http://<host>/path/to/image.png`
- Inline `data:image/<fmt>;base64,<data>` URLs in OpenAI API payloads

### Multimodal Prefill, 3D M-RoPE, and APC Hashing

Inside `rinfer-engine`:
1. Each encoded image returns `EncodedVision` containing flattened projected embeddings (`embeddings_f32`), patch grid dimensions (`grid_thw`), and a 128-bit `mm_hash` (`hash_image_bytes`).
2. `rinfer-engine` expands placeholder tokens in the tokenized prompt to match the vision token count (`grid_h * grid_w / spatial_merge^2`), computes `positions_3d` (`build_mrope_positions`) when 3D M-RoPE is configured, and builds `input_embeds_f32` replacing text token embeddings at vision positions.
3. Each KV block overlapping image tokens records its content `mm_hash` in `block_mm_hashes`, isolating Automatic Prefix Caching hits so distinct images never collide even when they produce identical placeholder token IDs.

---

## Diffusion & Flow-Matching (`rinfer-diffusion`)

### Supported Architectures

| Component | Implementations | Key Capabilities |
|---|---|---|
| **Flow-Matching MMDiT** | `FluxTransformer` (FLUX.1 / FLUX-klein) | `2x2` latent patchify/unpatchify, Dual-Stream MMDiT blocks (`FluxSingle` / joint image-text attention) + Single-Stream blocks, 6-way and 3-way AdaLN-Zero (`ada_ln_zero`), QK-RMSNorm, batched 2D Axial RoPE via `backend.mrope`, guidance embedding, pooled CLIP + T5 conditioning |
| **Diffusion UNet** | `UNet2DConditionModel` (SD 1.5, SDXL) | Multi-resolution Down / Mid / Up ResNet blocks with skip connections, `SpatialTransformerBlock` (Self-Attention, Cross-Attention to CLIP, GEGLU FFN), sinusoidal timestep embedding, optional SDXL `add_embedding` (`addition_embed_type`) |
| **Text Encoders** | `PromptTextEncoder` (`ClipTextEncoder`, `T5TextEncoder`) | Real Safetensors CLIP ViT-L/14, Dual CLIP + OpenCLIP (SDXL), and T5-XXL encoders (FLUX), with HuggingFace `tokenizer.json` BPE / Unigram tokenization |
| **VAE Decoder** | `AutoencoderKlDecoder` | Latent rescaling (`scaling_factor`, `shift_factor`), `post_quant_conv`, `MidAttention2D` residual self-attention block, multi-stage GroupNorm + SiLU ResNets + nearest-neighbor 2x upsampling to RGB PNG |

### Schedulers

| `--scheduler` Flag | Scheduler Type | Typical Pipeline |
|---|---|---|
| `auto` | Reads `scheduler/scheduler_config.json` | Defaults to `flowmatch` for FLUX, `euler` for SD/SDXL |
| `flowmatch` (`flux`, `flow_match`) | `FlowMatchEulerDiscreteScheduler` | FLUX.1 / Flow-Matching models |
| `euler` | `EulerDiscreteScheduler` | SD 1.5 / SDXL |
| `ddim` | `DdimScheduler` | Deterministic DDIM sampling |
| `dpm++` (`dpm`, `dpm_solver`) | `DpmSolverMultistepScheduler` | 2nd-order multistep DPM-Solver++ |

### Diffusers Directory Layout

`DiffusionEngine::load_from_dir` inspects standard HuggingFace Diffusers directories:
- `model_index.json` (pipeline detection)
- `transformer/` (`config.json` + Safetensors weights for FLUX MMDiT)
- `unet/` (`config.json` + Safetensors weights for SD/SDXL UNet)
- `text_encoder/` and optional `text_encoder_2/` (`config.json` + Safetensors)
- `tokenizer/` and optional `tokenizer_2/` (`tokenizer.json`)
- `vae/` (`config.json` + Safetensors)
- `scheduler/scheduler_config.json`

### Sequential Stage Offloading

Passing `--offload` (CLI `rinfer image`) or `--diffusion-offload` (HTTP `rinfer serve`) sets `offload_stages: true`. Instead of keeping text encoders, denoiser, and VAE resident in VRAM simultaneously, `DiffusionEngine` loads each stage in sequence, runs it on the target device, and frees its buffers before loading the next stage. Outputs match resident execution byte-for-byte.

### CLI & API Examples

```bash
# Built-in synthetic smoke tests (no weights required)
./target/release/rinfer image synthetic-flux --device auto --size 256x256 --steps 4 --seed 42 --prompt "neon skyline" --output flux.png
./target/release/rinfer image synthetic-sd --device auto --size 256x256 --steps 4 --scheduler dpm++ --seed 42 --prompt "mountain sunrise" --output sd.png

# Real Diffusers checkpoint with sequential offloading and multiple variations
./target/release/rinfer image /path/to/flux-model \
  --prompt "isometric copper microchip on dark slate" \
  --size 512x512 \
  --steps 20 \
  --guidance 3.5 \
  --offload \
  --n 2 \
  --output chip.png
```
