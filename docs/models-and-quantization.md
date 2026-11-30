# Models, Quantization & LoRA Adapters

`rinfer` natively parses HuggingFace `config.json` and GGUF metadata to construct a composable layer graph supporting dense transformers, Mixture-of-Experts (MoE), Multi-Head Latent Attention (MLA), Linear / State-Space hybrid mixers, encoder embeddings, cross-encoder rerankers, vision-language models, audio encoders, and diffusion transformers.

---

## Supported 2026 Architecture Families (27 Families)

Run `rinfer models` to view the full matrix directly in your terminal, or `rinfer inspect <MODEL>` to analyze any local directory or HuggingFace snapshot (even config-only snapshots without weights).

### 1. Hybrid Linear / State-Space + Attention

| Family | `model_type` examples | Token Mixers | Channel Mixers & Key Features |
|---|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 / Next** | `qwen3_next`, `qwen3_5`, `qwen3_5_text` | `GatedDeltaNet` + `FullAttn` | Sparse MoE / Shared Expert / SwiGLU, `attn_output_gate`, `zero_centered_rmsnorm`, M-RoPE |
| **MiniMax-M2 / M3** | `minimax_m2`, `minimax_text_01` | `LightningLinearAttn` + `FullAttn` | Sigmoid-gated Sparse MoE, partial RoPE |
| **NVIDIA Nemotron-H / 3** | `nemotron_h` | `Mamba-2 SSM` + `GQA` | Squared-ReLU MoE, hybrid recurrent state pool |
| **IBM Granite-4 Hybrid** | `granite_hybrid`, `granitemoehybrid` | `Mamba-2 SSM` + `GQA (NoPE)` | Residual multiplier & MoE scaling |
| **AI21 Jamba** | `jamba` | `Mamba-2 SSM` + `GQA` | Interleaved SSM + Attention + MoE |
| **Kimi K2 / K2.5 / K3 / Linear** | `kimi_k2`, `kimi_linear` | `MLA` / `KDA Linear` + `NoPE FullAttn` | Sigmoid-gated DeepSeek-style MoE |

### 2. Multi-Head Latent Attention (MLA) & MoE

| Family | `model_type` examples | Token Mixers | Key Features |
|---|---|---|---|
| **DeepSeek-V2 / V3 / V4** | `deepseek_v2`, `deepseek_v3` | `MLA` (`q_lora_rank`, `kv_lora_rank`) | Decoupled RoPE + YaRN, sigmoid-routed MoE, Multi-Token Prediction (MTP) |
| **GLM-4.5 / GLM-5 (DSA)** | `glm4_moe`, `glm_moe_dsa` | `MLA` + Indexer (`DSA`) | Sparse MoE, MTP support |
| **Mistral-3 / Large-3 / Mixtral** | `mistral`, `mixtral`, `mistral3` | `GQA` / `SWA` / `MLA` | Softmax MoE (`Mixtral`) & Pixtral vision bridge |

### 3. Next-Gen Attention & KV Sharing

| Family | `model_type` examples | Token Mixers | Key Features |
|---|---|---|---|
| **Gemma-4** | `gemma4`, `gemma4_text` | `SlidingAttn` + `FullAttn (hd=512, k=v)` | `SharedFrom` cross-layer KV sharing, parallel Dense + MoE (`moe_intermediate_size`), logit softcapping, dual RoPE theta |
| **Llama-4** | `llama4`, `llama4_text` | `ChunkedAttn` + `NoPE FullAttn` | `iRoPE` temperature tuning, QK-norm, interleaved MoE + Shared, early vision fusion |
| **OpenAI GPT-OSS** | `gpt_oss` | `SlidingAttn` + Learned `Sinks` | Clamped SwiGLU MoE, `MXFP4` packed 4-bit weights |

### 4. Dense, Reasoning & Multimodal

| Family | `model_type` examples | Key Features |
|---|---|---|
| **Llama** | `llama`, `llama3` | Standard GQA + SwiGLU + Llama3 RoPE scaling |
| **Qwen2 / Qwen2.5-VL** | `qwen2`, `qwen2_5_vl` | QKV biases, window-attention Vision Encoder + 2D M-RoPE |
| **Qwen3 / Qwen3-MoE / Qwen3-VL** | `qwen3`, `qwen3_moe`, `qwen3_vl` | QK-RMSNorm, SwiGLU / MoE, spatial vision projector + `<think>` reasoning |
| **Gemma-2** | `gemma2` | Sliding/global interleaving, attention + final logit softcapping |
| **Gemma-3** | `gemma3`, `gemma3_text` | Alternating SWA (`5:1`) + SigLIP vision + `mm_input_projection_weight` RMSNorm projector |
| **ERNIE-4.5 / 5** | `ernie4_5`, `ernie4_5_moe` | Dense and multimodal MoE |
| **SmolLM3 / SmolVLM** | `smollm3`, `smolvlm` | Periodic `NoPE` layers, pixel-shuffle VLM patcher |
| **Cohere Command-A / 2** | `cohere2` | Parallel Attn+MLP, logit softcapping |
| **Phi-3 / Phi-4** | `phi3`, `phi4` | Fused gate-up & QKV projections, LongRoPE scaling |

### 5. Embeddings, Rerankers & Sequence Classification

| Family | `model_type` examples | Encoder / Pooling Path |
|---|---|---|
| **BERT / BGE Embedding** | `bert` | Bidirectional `BertEncoderModel` (QKV bias, Post-Norm LayerNorm, GELU) + CLS/mean pooling |
| **RoBERTa** | `roberta` | Bidirectional encoder with RoBERTa token/position offsets |
| **ModernBERT** | `modernbert` | Bidirectional encoder with Pre-Norm RMSNorm, RoPE, GeGLU MLP, Alternating Global/Local attention |
| **XLM-RoBERTa / BGE-M3** | `xlm-roberta` | Multilingual dense/sparse embedding & cross-encoder support |
| **Qwen3-Embedding** | `qwen3_embedding` | Causal `DecoderTransformer::forward_hidden_states` with Last-Token pooling + Matryoshka slice |
| **BGE-Reranker** | `bge-reranker` | Encoder/Decoder cross-encoder paired with learned `score_head` (`classifier.out_proj`) |

---

## Hybrid Recurrent State & Cross-Layer KV Optimization

`rinfer-kv` allocates memory strictly on a per-layer need basis (`KvLayerSpec`):
- **Standard KV layers** (`FullAttn`, `SlidingAttn`, `ChunkedAttn`) allocate paged KV blocks of configurable precision (`bf16`, `f16`, `fp8`, `f32`).
- **KV-sharing layers** (`SharedFrom(target)`) reuse another layer's physical KV blocks with zero extra memory.
- **Recurrent layers** (`GatedDeltaNet`, `LightningLinearAttn`, `Mamba-2 SSM`) hold fixed-size O(1)-per-sequence states in `HybridStatePool` (`Conv1dState` + `RecurrentMatrixState`) that remain independent of prompt/output length.
- **Encoder models** (`--task embed`/`rerank`/`score`) allocate `KvBlockPool::empty` with zero paged KV overhead.

---

## Weight Formats & Quantization

| Format | Target Backend Support | Details |
|---|---|---|
| **Safetensors** (`F32`, `BF16`, `F16`, `FP8 E4M3`) | CPU, Metal, CUDA | Zero-copy `memmap2` sharded loading + direct TP column/row slicing |
| **Dynamic W8A8 FP8 GEMM** | Metal, CUDA, CPU | On-the-fly FP8 matrix weights + block scale factors |
| **MXFP4 (`FP4 E2M1 + E8M0`)** | CPU, Metal, CUDA | Microscaling 4-bit weights (GPT-OSS checkpoints & quantized models) |
| **AWQ / GPTQ INT4** | CPU, Metal, CUDA | 4-bit packed `qweight`, `qzeros`, group `scales` (+ `g_idx` on GPTQ) |
| **GGUF v2 / v3** | CPU, Metal, CUDA | Quantized block formats: `Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, plus `F16`/`F32` |

---

## Dynamic Multi-LoRA Serving (`rinfer-engine/src/lora.rs`)

`rinfer` loads PEFT LoRA adapters (`adapter_config.json` + `adapter_model.safetensors`) dynamically without restarting the engine:
- **Startup pre-load**: `--lora sql-lora=/path/to/adapter` (repeatable)
- **Runtime load/unload**: `POST /v1/load_lora_adapter` and `POST /v1/unload_lora_adapter`
- **Execution**: Batched `LoraRegistry` dispatch with TP-sharded SGMV (`lora_A` + `lora_B` + `alpha / r` scaling across `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Cache safety**: Requests routed to an adapter automatically salt their Automatic Prefix Caching (`APC`) key with the adapter identity so different adapters never cross-contaminate KV prefixes.
