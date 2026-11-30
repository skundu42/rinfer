# Vision, Audio & Diffusion

`rinfer` embeds vision, audio, and image-generation pipelines directly in Rust with zero Python, Pillow, FFmpeg, or OpenCV dependencies.

---

## Vision-Language Models (`rinfer-vision`)

### Image Input Resolution

`decode_image_source` accepts:
- Local file paths (`/path/to/image.png`, `.jpg`, `.webp`)
- `file://` URIs
- `http://` and `https://` image URLs
- Inline base64 `data:image/<fmt>;base64,...` URLs (including OpenAI `chat/completions` `image_url` parts)

### Vision Encoders & Projectors

| Component | Supported Architectures | Key Capabilities |
|---|---|---|
| `QwenVlVisionEncoder` | `Qwen2.5-VL`, `Qwen3-VL` | Smart aspect-ratio patch resizing, optional bilinear `pos_embed.weight` resize, GPU `split_qkv`, 2D Spatial Vision RoPE via `backend.mrope`, spatial window attention, `PatchMerger` (`2x2` merge MLP) |
| `SiglipVisionEncoder` | `Gemma-3`, `Gemma-4` | Configurable patch biases, `mm_input_projection_weight` linear projection + pre-projection RMSNorm + 2D average-pooling projector |

### Engine Integration & Multimodal Prefix Caching

Inside `rinfer-engine`:
1. `rinfer-server` / `rinfer-cli` emits model-aware placeholder tokens (`<|vision_start|><|image_pad|>...`, `<start_of_image>`, `<image>`).
2. The scheduler runs the vision encoder once per attached image/video clip, merges dense visual embeddings directly at placeholder token positions in the token embedding tensor, and supplies 3D M-RoPE (`(t, h, w)`) positions to the decoder.
3. **Multimodal APC (`mm_hashes`)**: Prefix blocks containing visual or audio placeholder ranges hash the SHA-256 digest of the media payload into the block hash, isolating distinct media while skipping redundant visual/prefill compute on identical multi-turn conversations.

---

## Multi-Frame Video (`preprocess_video_patches`)

Video clips (passed via `--video-frames frame0.png --video-frames frame1.png ...` or OpenAI `video_url` content parts) are processed natively across both CPU and Metal/CUDA:
- `preprocess_video_patches` stacks sampled frames into spatial-temporal patch grids (`grid_t >= 1`) matching `Qwen2.5-VL` / `Qwen3-VL` `temporal_patch_size=2` stride expectations (automatically duplicating a final odd frame when needed).
- `QwenVlVisionEncoder::encode_video_frames` computes temporal-spatial 3D M-RoPE coordinates (`(frame_t, grid_h, grid_w)`) and produces a unified visual embedding stream spliced into `<|video_pad|>` positions.

---

## Audio Modality (`WhisperAudioEncoder`)

`rinfer-vision/src/audio.rs` provides a dependency-free audio pipeline:
- **WAV PCM decoder (`decode_wav_mono_16k`)**: Parses uncompressed PCM (`8`/`16`/`24`/`32`-bit) and IEEE float (`32`-bit) RIFF WAV buffers, downmixes multi-channel audio to mono, and resamples cleanly to 16 kHz.
- **Radix-2 Cooley-Tukey FFT Log-Mel Spectrogram**: Computes Hanning-windowed 400-sample frames (`hop=160`), `512`-point FFT power spectra, and `80`-bin or `128`-bin Slaney mel filterbanks (`log_mel_spectrogram`).
- **`WhisperAudioEncoder`**: Loads Safetensors Whisper weights (`conv1` + `conv2` stride-2 1D convolutions with GELU, sinusoidal positional embeddings, multi-head self-attention layers, and final `ln_post`). Verified CPU-vs-Metal numerical parity on synthetic and real Whisper encoder weights.
- Served via CLI (`rinfer transcribe`, `rinfer run --audio clip.wav`) and HTTP (`/v1/audio/transcriptions`, `/v1/audio/translations`, and chat `input_audio` parts).

---

## Diffusion & Flow-Matching (`rinfer-diffusion`)

| Pipeline | Architecture | Text Encoders | Schedulers |
|---|---|---|---|
| **FLUX.1** (`dev`, `schnell`) | `FluxTransformer` MMDiT (`2x2` patchify/unpatchify, Dual-Stream + Single-Stream blocks, 6-way/3-way AdaLN-Zero, QK-RMSNorm, batched 2D Axial RoPE, guidance embedding) | Dual `ClipTextEncoder` + `T5TextEncoder` (`PromptTextEncoder`) | `FlowMatchEuler` |
| **SDXL / SD 1.5** | `UNet2DConditionModel` (Down/Mid/Up blocks with skip connections, `SpatialTransformerBlock` SelfAttn + CrossAttn + GEGLU, optional SDXL `add_embedding` micro-conditioning) | `ClipTextEncoder` / Dual CLIP (`clip_l` + `clip_g`) | `EulerDiscrete`, `Ddim`, `DpmSolverMultistep` (`dpm++`) |
| **VAE Decoder** | `AutoencoderKlDecoder` with `post_quant_conv` & `MidAttention2D` | N/A | Shared across FLUX & SD |

Pass `--offload` on `rinfer image` or `--diffusion-offload` on `rinfer serve` to sequentially move text encoders, denoiser (`UNet` / `FluxTransformer`), and VAE between host and GPU, cutting peak VRAM cleanly with bit-identical output.
