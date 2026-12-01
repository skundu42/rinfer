use serde::{Deserialize, Serialize};
use std::fmt;

/// Every 2026 LLM / VLM architecture family supported by vLLM and `rinfer-engine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArchitectureFamily {
    Llama,
    Llama4,
    Qwen2,
    Qwen3,
    Qwen3Next,
    Gemma2,
    Gemma3,
    Gemma4,
    DeepSeekV3,
    GlmMoeDsa,
    Kimi,
    GptOss,
    Mistral,
    NemotronH,
    GraniteHybrid,
    MiniMax,
    Ernie,
    SmolLM3,
    Cohere2,
    Jamba,
    Phi4,
    Inkling2Loop,
    Bert,
    Roberta,
    ModernBert,
    XlmRoberta,
    Qwen3Embedding,
    BgeReranker,
}

impl ArchitectureFamily {
    pub const fn as_str(self) -> &'static str {
        match self {
            ArchitectureFamily::Llama => "Llama",
            ArchitectureFamily::Llama4 => "Llama-4",
            ArchitectureFamily::Qwen2 => "Qwen2 / Qwen2.5-VL",
            ArchitectureFamily::Qwen3 => "Qwen3 / Qwen3-MoE / Qwen3-VL",
            ArchitectureFamily::Qwen3Next => "Qwen3.5 / 3.6 / 3.8 / Next",
            ArchitectureFamily::Gemma2 => "Gemma-2",
            ArchitectureFamily::Gemma3 => "Gemma-3",
            ArchitectureFamily::Gemma4 => "Gemma-4",
            ArchitectureFamily::DeepSeekV3 => "DeepSeek-V2 / V3 / V4",
            ArchitectureFamily::GlmMoeDsa => "GLM-4.5 / GLM-5 (DSA)",
            ArchitectureFamily::Kimi => "Kimi K2 / K2.5 / K3 / Linear",
            ArchitectureFamily::GptOss => "OpenAI GPT-OSS",
            ArchitectureFamily::Mistral => "Mistral-3 / Large-3 / Mixtral",
            ArchitectureFamily::NemotronH => "NVIDIA Nemotron-H / 3",
            ArchitectureFamily::GraniteHybrid => "IBM Granite-4 Hybrid",
            ArchitectureFamily::MiniMax => "MiniMax-M2 / M3",
            ArchitectureFamily::Ernie => "ERNIE-4.5 / 5",
            ArchitectureFamily::SmolLM3 => "SmolLM3 / SmolVLM",
            ArchitectureFamily::Cohere2 => "Cohere Command-A / 2",
            ArchitectureFamily::Jamba => "AI21 Jamba",
            ArchitectureFamily::Phi4 => "Phi-3 / Phi-4",
            ArchitectureFamily::Inkling2Loop => "Inkling-2 Loop",
            ArchitectureFamily::Bert => "BERT / BGE Embedding",
            ArchitectureFamily::Roberta => "RoBERTa",
            ArchitectureFamily::ModernBert => "ModernBERT",
            ArchitectureFamily::XlmRoberta => "XLM-RoBERTa / BGE-M3",
            ArchitectureFamily::Qwen3Embedding => "Qwen3-Embedding",
            ArchitectureFamily::BgeReranker => "BGE-Reranker",
        }
    }
}

impl fmt::Display for ArchitectureFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Static descriptor for every supported model family shown in `rinfer models` and `rinfer inspect`.
#[derive(Debug, Clone, Copy)]
pub struct ModelFamilyInfo {
    pub family: ArchitectureFamily,
    pub model_types: &'static [&'static str],
    pub token_mixers: &'static str,
    pub channel_mixers: &'static str,
    pub key_features: &'static str,
}

pub const SUPPORTED_FAMILIES: &[ModelFamilyInfo] = &[
    ModelFamilyInfo {
        family: ArchitectureFamily::Llama,
        model_types: &["llama", "llama3"],
        token_mixers: "GQA",
        channel_mixers: "SwiGLU Dense",
        key_features: "Llama3 YaRN/RoPE scaling",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Llama4,
        model_types: &["llama4", "llama4_text"],
        token_mixers: "Chunked Local + NoPE Global",
        channel_mixers: "Interleaved MoE + Shared",
        key_features: "iRoPE temperature tuning, QK-norm, Early Vision Fusion",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Qwen2,
        model_types: &["qwen2", "qwen2_vl", "qwen2_5_vl"],
        token_mixers: "GQA (QKV bias)",
        channel_mixers: "SwiGLU Dense",
        key_features: "3D M-RoPE VLM, native dynamic resolution",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Qwen3,
        model_types: &["qwen3", "qwen3_moe", "qwen3_vl", "qwen3_vl_moe"],
        token_mixers: "GQA (QK-RMSNorm)",
        channel_mixers: "SwiGLU Dense / Top-K MoE",
        key_features: "<think> reasoning, 3D M-RoPE VL",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Qwen3Next,
        model_types: &[
            "qwen3_next",
            "qwen3_5",
            "qwen3_5_text",
            "qwen3_5_moe",
            "qwen3_6",
            "qwen3_8",
            "qwen4_exp",
            "qwen4_exp_text",
        ],
        token_mixers: "Gated DeltaNet + FullAttn",
        channel_mixers: "Dense / Fine-Grained MoE + Shared Gate",
        key_features: "3:1 linear/full hybrid, attn_output_gate, partial interleaved M-RoPE",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Gemma2,
        model_types: &["gemma2"],
        token_mixers: "Alternating SWA + Global GQA",
        channel_mixers: "GeGLU Dense",
        key_features: "RMSNorm(+1), attn & final logit softcapping",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Gemma3,
        model_types: &["gemma3", "gemma3_text"],
        token_mixers: "5:1 SWA + Global GQA",
        channel_mixers: "GeGLU Dense",
        key_features: "QK-RMSNorm(+1), SigLIP vision encoder",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Gemma4,
        model_types: &["gemma4", "gemma4_text", "gemma4_unified_text"],
        token_mixers: "SWA(hd=256) + Global(hd=512, k=v)",
        channel_mixers: "GeGLU / Parallel Dense+128-Exp MoE",
        key_features: "Per-type proportional RoPE, KV-layer sharing, PLE, softcap 30.0",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::DeepSeekV3,
        model_types: &["deepseek_v2", "deepseek_v3", "deepseek_v4"],
        token_mixers: "Multi-Head Latent Attn (MLA)",
        channel_mixers: "Sigmoid Bias-Corrected MoE + Shared",
        key_features: "Low-rank KV+Q LoRA compression, decoupled RoPE, FP8",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::GlmMoeDsa,
        model_types: &["glm4", "glm4_moe", "glm_moe_dsa", "glm5"],
        token_mixers: "MLA + Sparse DSA",
        channel_mixers: "Sigmoid MoE + Shared Expert",
        key_features: "DeepSeek-style MLA + MoE routing, thinking tokens",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Kimi,
        model_types: &["kimi_k2", "kimi_k3", "kimi_linear", "moonlight"],
        token_mixers: "MLA / Kimi Delta Linear Attn",
        channel_mixers: "Sigmoid MoE + Shared Expert",
        key_features: "Kimi Delta Rule hybrid or full MLA, tool calling",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::GptOss,
        model_types: &["gpt_oss"],
        token_mixers: "Alternating SWA + Learned Attention Sinks",
        channel_mixers: "Clamped SwiGLU MoE (MXFP4)",
        key_features: "Per-head sink logits, clamped SwiGLU, MXFP4 E2M1+E8M0",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Mistral,
        model_types: &["mistral", "mixtral", "mistral3", "mistral_large_3", "ministral"],
        token_mixers: "GQA / SWA / MLA",
        channel_mixers: "SwiGLU Dense / Top-K MoE",
        key_features: "Mistral3 VL & Large-3 MoE/MLA",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::NemotronH,
        model_types: &["nemotron", "nemotron_h", "nemotron_3"],
        token_mixers: "Mamba-2 SSM + GQA",
        channel_mixers: "ReLU2/SwiGLU Dense & MoE",
        key_features: "Causal Conv1D + SSD Mamba-2 state + hybrid attention",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::GraniteHybrid,
        model_types: &["granite", "granite_moe", "granite_moe_hybrid"],
        token_mixers: "Mamba-2 SSM + GQA (NoPE)",
        channel_mixers: "Dense / Top-K MoE + Shared",
        key_features: "Scaling multipliers + IBM Granite 4 hybrid SSM",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::MiniMax,
        model_types: &["minimax_text_01", "minimax_m2", "minimax_m3"],
        token_mixers: "Lightning Linear Attn + Softmax FullAttn",
        channel_mixers: "Top-K MoE",
        key_features: "Per-head exponential decay linear recurrence + gated norm",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Ernie,
        model_types: &["ernie4_5", "ernie4_5_moe", "ernie5"],
        token_mixers: "GQA / SWA",
        channel_mixers: "Dense / Top-K MoE",
        key_features: "Heterogeneous modality MoE routing",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::SmolLM3,
        model_types: &["smollm3", "idefics3"],
        token_mixers: "GQA w/ NoPE interval",
        channel_mixers: "SwiGLU Dense",
        key_features: "Perceiver / SigLIP SmolVLM multimodal",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Cohere2,
        model_types: &["cohere", "cohere2"],
        token_mixers: "Sliding Window + NoPE Global GQA",
        channel_mixers: "Parallel Residual Dense",
        key_features: "Post-norm parallel residual + Command-A",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Jamba,
        model_types: &["jamba"],
        token_mixers: "Mamba-2 SSM + GQA",
        channel_mixers: "Interleaved Top-K MoE",
        key_features: "SSM-Attention-MoE hybrid blocks",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Phi4,
        model_types: &["phi3", "phi4"],
        token_mixers: "GQA (SuRoPE/LongRoPE)",
        channel_mixers: "Fused SwiGLU Dense",
        key_features: "Phi-4 reasoning & multimodal",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Inkling2Loop,
        model_types: &["inkling2_loop", "inkling2_loop_text", "inkling2", "inkling2_text"],
        token_mixers: "NoPE SWA/Full + RelBias + Sinks + ShortConv",
        channel_mixers: "128-Exp Top-8 Softcapped SwiGLU MoE (NVFP4/MXFP8)",
        key_features: "3-pass looped middle core, Block Attention Residuals, Cross-Pass Message Gates",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Bert,
        model_types: &["bert", "nomic_bert", "mpnet"],
        token_mixers: "Bidirectional MHA",
        channel_mixers: "GELU Dense MLP",
        key_features: "CLS/Mean pooling, Matryoshka embeddings, sequence classification",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Roberta,
        model_types: &["roberta", "camembert"],
        token_mixers: "Bidirectional MHA",
        channel_mixers: "GELU Dense MLP",
        key_features: "Dynamic byte-level BPE encoder, embeddings & classification",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::ModernBert,
        model_types: &["modernbert"],
        token_mixers: "Alternating Global + SWA RoPE MHA",
        channel_mixers: "GeGLU / GELU Dense",
        key_features: "8k context encoder, RoPE, Mean/CLS pooling",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::XlmRoberta,
        model_types: &["xlm-roberta", "xlm_roberta"],
        token_mixers: "Bidirectional MHA",
        channel_mixers: "GELU Dense MLP",
        key_features: "Multilingual embeddings & BGE-M3 dense/reranking",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::Qwen3Embedding,
        model_types: &["qwen3_embedding"],
        token_mixers: "GQA (QK-RMSNorm)",
        channel_mixers: "SwiGLU Dense",
        key_features: "Decoder Last-Token Pooling + Matryoshka + L2 norm",
    },
    ModelFamilyInfo {
        family: ArchitectureFamily::BgeReranker,
        model_types: &["bge_reranker", "bge-reranker"],
        token_mixers: "Bidirectional Cross-Encoder MHA",
        channel_mixers: "GELU Dense + Score Head",
        key_features: "Pairwise relevance scoring & document reranking",
    },
];

pub fn supported_families() -> &'static [ModelFamilyInfo] {
    SUPPORTED_FAMILIES
}

pub fn classify_model(model_type: &str, architectures: &[String]) -> ArchitectureFamily {
    let mt = model_type.to_ascii_lowercase();
    for info in SUPPORTED_FAMILIES {
        if info.model_types.iter().any(|&k| k == mt) {
            return info.family;
        }
    }
    let arch_joined = architectures.join(" ").to_ascii_lowercase();
    if mt.contains("modernbert") || arch_joined.contains("modernbert") {
        ArchitectureFamily::ModernBert
    } else if mt.contains("xlm-roberta")
        || mt.contains("xlm_roberta")
        || arch_joined.contains("xlmroberta")
    {
        if arch_joined.contains("forsequenceclassification") && mt.contains("bge") {
            ArchitectureFamily::BgeReranker
        } else {
            ArchitectureFamily::XlmRoberta
        }
    } else if mt.contains("roberta") || arch_joined.contains("roberta") {
        ArchitectureFamily::Roberta
    } else if mt.contains("bert") || arch_joined.contains("bert") {
        ArchitectureFamily::Bert
    } else if mt.contains("gemma4") || arch_joined.contains("gemma4") {
        ArchitectureFamily::Gemma4
    } else if mt.contains("gemma3") || arch_joined.contains("gemma3") {
        ArchitectureFamily::Gemma3
    } else if mt.contains("gemma2") || arch_joined.contains("gemma2") {
        ArchitectureFamily::Gemma2
    } else if mt.contains("qwen3_5")
        || mt.contains("qwen3_6")
        || mt.contains("qwen3_8")
        || mt.contains("qwen3_next")
        || mt.contains("qwen4")
        || arch_joined.contains("qwen3_5")
        || arch_joined.contains("qwen4")
    {
        ArchitectureFamily::Qwen3Next
    } else if mt.contains("qwen3") && arch_joined.contains("embedding") {
        ArchitectureFamily::Qwen3Embedding
    } else if mt.contains("qwen3") || arch_joined.contains("qwen3") {
        ArchitectureFamily::Qwen3
    } else if mt.contains("qwen2") || arch_joined.contains("qwen2") {
        ArchitectureFamily::Qwen2
    } else if mt.contains("llama4") || arch_joined.contains("llama4") {
        ArchitectureFamily::Llama4
    } else if mt.contains("deepseek") || arch_joined.contains("deepseek") {
        ArchitectureFamily::DeepSeekV3
    } else if mt.contains("glm") || arch_joined.contains("glm") {
        ArchitectureFamily::GlmMoeDsa
    } else if mt.contains("kimi") || mt.contains("moonlight") || arch_joined.contains("kimi") {
        ArchitectureFamily::Kimi
    } else if mt.contains("gpt_oss") || arch_joined.contains("gptoss") {
        ArchitectureFamily::GptOss
    } else if mt.contains("nemotron") || arch_joined.contains("nemotron") {
        ArchitectureFamily::NemotronH
    } else if mt.contains("granite") || arch_joined.contains("granite") {
        ArchitectureFamily::GraniteHybrid
    } else if mt.contains("minimax") || arch_joined.contains("minimax") {
        ArchitectureFamily::MiniMax
    } else if mt.contains("mistral") || mt.contains("mixtral") || arch_joined.contains("mistral") {
        ArchitectureFamily::Mistral
    } else if mt.contains("ernie") || arch_joined.contains("ernie") {
        ArchitectureFamily::Ernie
    } else if mt.contains("cohere") || arch_joined.contains("cohere") {
        ArchitectureFamily::Cohere2
    } else if mt.contains("jamba") || arch_joined.contains("jamba") {
        ArchitectureFamily::Jamba
    } else if mt.contains("inkling2") || arch_joined.contains("inkling2") {
        ArchitectureFamily::Inkling2Loop
    } else if mt.contains("phi") || arch_joined.contains("phi") {
        ArchitectureFamily::Phi4
    } else if mt.contains("smol") || mt.contains("idefics3") {
        ArchitectureFamily::SmolLM3
    } else {
        ArchitectureFamily::Llama
    }
}
