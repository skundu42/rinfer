# Models & Quantization

`rinfer-models` classifies HuggingFace `config.json` and GGUF metadata into 21 architecture families with full 2026 vLLM coverage, and supports 10 weight and KV precision formats across Apple Metal, NVIDIA CUDA, and CPU.

---

## Supported Model Families (21 Families)

Run `rinfer models` at any time to display this registry directly from the binary.

| Family | HF `model_type` Identifiers | Token Mixers | Channel Mixers | Key Architectural Features |
|---|---|---|---|---|
| **Llama** | `llama`, `llama3` | GQA | SwiGLU Dense | Llama3 / YaRN RoPE scaling |
| **Llama-4** | `llama4`, `llama4_text` | Chunked Local + NoPE Global | Interleaved MoE + Shared | iRoPE temperature tuning, QK-norm, Early Vision Fusion |
| **Qwen2 / Qwen2.5-VL** | `qwen2`, `qwen2_vl`, `qwen2_5_vl` | GQA (QKV bias) | SwiGLU Dense | 3D M-RoPE VLM, native dynamic resolution |
| **Qwen3 / Qwen3-MoE / Qwen3-VL** | `qwen3`, `qwen3_moe`, `qwen3_vl`, `qwen3_vl_moe` | GQA (QK-RMSNorm) | SwiGLU Dense / Top-K MoE | `<think>` reasoning, 3D M-RoPE VL |
| **Qwen3.5 / 3.6 / 3.8 / Next** | `qwen3_next`, `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, `qwen3_6`, `qwen3_8`, `qwen4_exp`, `qwen4_exp_text` | Gated DeltaNet + FullAttn | Dense / Fine-Grained MoE + Shared Gate | 3:1 linear/full hybrid, `attn_output_gate`, partial interleaved M-RoPE |
| **Gemma-2** | `gemma2` | Alternating SWA + Global GQA | GeGLU Dense | RMSNorm(+1), attention & final logit softcapping |
| **Gemma-3** | `gemma3`, `gemma3_text` | 5:1 SWA + Global GQA | GeGLU Dense | QK-RMSNorm(+1), SigLIP vision encoder |
| **Gemma-4** | `gemma4`, `gemma4_text`, `gemma4_unified_text` | SWA (`hd=256`) + Global (`hd=512`, `k=v`) | GeGLU / Parallel Dense+128-Exp MoE | Per-type proportional RoPE, KV-layer sharing (`SharedFrom`), PLE, softcap 30.0 |
| **DeepSeek-V2 / V3 / V4** | `deepseek_v2`, `deepseek_v3`, `deepseek_v4` | Multi-Head Latent Attn (`MLA`) | Sigmoid Bias-Corrected MoE + Shared | Low-rank KV+Q LoRA compression, decoupled RoPE, FP8 |
| **GLM-4.5 / GLM-5 (DSA)** | `glm4`, `glm4_moe`, `glm_moe_dsa`, `glm5` | `MLA` + Sparse DSA | Sigmoid MoE + Shared Expert | DeepSeek-style MLA + MoE routing, thinking tokens |
| **Kimi K2 / K2.5 / K3 / Linear** | `kimi_k2`, `kimi_k3`, `kimi_linear`, `moonlight` | `MLA` / Kimi Delta Linear Attn | Sigmoid MoE + Shared Expert | Kimi Delta Rule hybrid or full MLA, tool calling |
| **OpenAI GPT-OSS** | `gpt_oss` | Alternating SWA + Learned Attention Sinks | Clamped SwiGLU MoE (`MXFP4`) | Per-head sink logits, clamped SwiGLU, MXFP4 E2M1+E8M0 |
| **Mistral-3 / Large-3 / Mixtral** | `mistral`, `mixtral`, `mistral3`, `mistral_large_3`, `ministral` | GQA / SWA / `MLA` | SwiGLU Dense / Top-K MoE | Mistral3 VL & Large-3 MoE/MLA |
| **NVIDIA Nemotron-H / 3** | `nemotron`, `nemotron_h`, `nemotron_3` | Mamba-2 SSM + GQA | ReLU2 / SwiGLU Dense & MoE | Causal Conv1D + SSD Mamba-2 state + hybrid attention |
| **IBM Granite-4 Hybrid** | `granite`, `granite_moe`, `granite_moe_hybrid` | Mamba-2 SSM + GQA (NoPE) | Dense / Top-K MoE + Shared | Scaling multipliers + Granite 4 hybrid SSM |
| **MiniMax-M2 / M3** | `minimax_text_01`, `minimax_m2`, `minimax_m3` | Lightning Linear Attn + Softmax FullAttn | Top-K MoE | Per-head exponential decay linear recurrence + gated norm |
| **ERNIE-4.5 / 5** | `ernie4_5`, `ernie4_5_moe`, `ernie5` | GQA / SWA | Dense / Top-K MoE | Heterogeneous modality MoE routing |
| **SmolLM3 / SmolVLM** | `smollm3`, `idefics3` | GQA w/ NoPE interval | SwiGLU Dense | Perceiver / SigLIP SmolVLM multimodal |
| **Cohere Command-A / 2** | `cohere`, `cohere2` | Sliding Window + NoPE Global GQA | Parallel Residual Dense | Post-norm parallel residual |
| **AI21 Jamba** | `jamba` | Mamba-2 SSM + GQA | Interleaved Top-K MoE | SSM-Attention-MoE hybrid blocks |
| **Phi-3 / Phi-4** | `phi3`, `phi4` | GQA (SuRoPE/LongRoPE) | Fused SwiGLU Dense | Phi-4 reasoning & multimodal |

---

## Architectural Building Blocks (`DecoderTransformer`)

Each transformer layer in `DecoderTransformer` is parameterized via `LayerKind`:

- **`FullAttention`**: Multi-Head or Grouped-Query Attention with optional QKV biases, QK-RMSNorm (`+1.0` offset supported for Gemma), NoPE (`skip_rope`), attention output gating (`attn_output_gate`), learned attention sinks (`attention_sinks`), iRoPE temperature scaling, and logit softcapping.
- **`SlidingAttention`**: Sliding-window attention with per-layer `sliding_window` bounds enforced directly inside CPU, Metal, and CUDA PagedAttention kernels.
- **`ChunkedAttention`**: Fixed chunk-bounded local attention used in Llama-4 text models.
- **`MultiHeadLatentAttn` (`MLA`)**: DeepSeek/GLM/Kimi low-rank KV+Q LoRA projection (`q_lora_rank`, `kv_lora_rank`) with decoupled `qk_nope_head_dim` and `qk_rope_head_dim`, tensor-parallel head sharding across GPUs.
- **`GatedDeltaNet`**: Linear delta-rule recurrence with causal depthwise `Conv1dState` and per-sequence `RecurrentMatrixState` in `HybridStatePool` (`KvLayerSpec::None` consumes zero KV cache blocks).
- **`LightningLinearAttn`**: Per-head exponential decay linear attention with gated RMSNorm used by MiniMax-M2/M3.
- **`Mamba2Ssm`**: Causal Conv1D + State-Space Duality (SSD) `Mamba2SsmLayer` stored per sequence inside `HybridStatePool`.

Channel mixers support:
- Standard Dense MLP (`SwiGLU` / `GeGLU` / `ReLU2`)
- `SparseMoE` with Top-K Softmax or Sigmoid bias-corrected routing (`RouterKind`), optional shared experts, clamped SwiGLU (GPT-OSS), and optional Parallel Dense + MoE branch (Gemma-4).
- Per-Layer KV Sharing (`KvLayerSpec::SharedFrom(idx)`) as used in Gemma-4, reusing physical KV cache blocks from an earlier layer without duplicate memory allocation.

---

## Quantization & Precision Formats

| Format | Weight Loader | GPU Kernel Support | Notes |
|---|---|---|---|
| `BF16` | Safetensors, GGUF | CPU, Metal, CUDA | Default compute and KV cache format |
| `F16` | Safetensors, GGUF | CPU, Metal, CUDA | IEEE float16 compute and KV cache |
| `F32` | Safetensors, GGUF | CPU, Metal, CUDA | Full precision reference & VAE/Vision parity |
| `FP8 (E4M3)` | Safetensors | CPU, Metal, CUDA | Weight matmul (per-tensor / per-channel / 2D block scales) + FP8 KV cache |
| `Q4_0` | GGUF v2/v3 | CPU, Metal, CUDA | Zero-materialization dequantizing GEMV kernels (32-weight blocks) |
| `Q4_K` | GGUF v2/v3 | CPU, Metal, CUDA | K-quant 256-weight superblocks |
| `Q8_0` | GGUF v2/v3 | CPU, Metal, CUDA | 8-bit GGUF block quantization |
| `AWQ (INT4)` | Safetensors | CPU, Metal, CUDA | Packed `qweight`, `qzeros`, `scales` (`quant_method: "awq"`) |
| `GPTQ (INT4)` | Safetensors | CPU, Metal, CUDA | Packed `qweight`, `qzeros`, `scales`, optional `g_idx` (`quant_method: "gptq"`) |
| `MXFP4` | Safetensors | CPU, Metal, CUDA | Microscaling FP4 (`E2M1` nibbles + shared `E8M0` block-32 exponents, e.g., GPT-OSS) |

### File Format Details (`rinfer-formats`)

- **Safetensors**: Memory-mapped via `memmap2`. Reads single `model.safetensors`, sharded `model.safetensors.index.json`, and TP column/row slices directly from mmap without materializing full unsharded matrices on rank 0.
- **GGUF**: Native pure-Rust parser supporting GGUF v2 and v3 headers, metadata arrays, tokenizer vocabularies, and direct block extraction into `QuantizedTensor`.

---

## Inspecting KV Footprint

Use `rinfer inspect <MODEL>` to inspect exact per-token KV cache usage before launching a server. Hybrid models automatically report zero KV allocation for their recurrent/SSM layers:

- `Qwen/Qwen3-0.6B` (28 layers `FullAttention`): `112.0 KiB/tok` (`BF16`)
- `Qwen/Qwen3.5-9B` (8 layers `FullAttention`, 24 layers `GatedDeltaNet`): `32.0 KiB/tok` (`BF16`, 24 recurrent)
- `google/gemma-4-26B-A4B-it` (5 `FullAttention`, 25 `SlidingAttention` with KV sharing + MoE): `220.0 KiB/tok` (`BF16`)
