use rinfer_core::{
    ComputeBackend, DType, RopeScaling, RopeStyle, SingleDeviceComm,
};
use rinfer_cpu::CpuBackend;
use rinfer_formats::{resolve_model_path, ResolvedModel};
use rinfer_kv::{KvBlockPool, KvLayerSpec};
#[cfg(target_os = "macos")]
use rinfer_metal::MetalBackend;
use rinfer_models::{
    classify_model, supported_families, ArchitectureFamily, DecoderTransformer, ForwardBatch,
    HiddenAct, LayerKind, ModelConfig, RouterKind, TextModel,
};
use std::sync::Arc;

fn gpu_backend() -> Arc<dyn ComputeBackend> {
    #[cfg(target_os = "macos")]
    {
        Arc::new(MetalBackend::new(0).unwrap())
    }
    #[cfg(all(not(target_os = "macos"), any(feature = "cuda", feature = "cuda13")))]
    {
        Arc::new(rinfer_cuda::CudaBackend::new(0).unwrap())
    }
    #[cfg(not(any(target_os = "macos", feature = "cuda", feature = "cuda13")))]
    {
        Arc::new(CpuBackend::new())
    }
}

fn try_load_cached_config(repo: &str) -> Option<ModelConfig> {
    let resolved = resolve_model_path(repo).ok()?;
    let ResolvedModel::SafetensorsDir(dir) = resolved else {
        return None;
    };
    if !dir.join("config.json").exists() {
        return None;
    }
    Some(ModelConfig::from_hf_dir(&dir, None).unwrap_or_else(|e| {
        panic!("failed to parse cached HF config for {repo}: {e}");
    }))
}

fn assert_finite(vals: &[f32], label: &str) {
    assert!(!vals.is_empty(), "{label}: empty logits");
    for (i, &v) in vals.iter().enumerate() {
        assert!(v.is_finite(), "{label}: non-finite logit at {i}: {v}");
    }
}

fn run_cpu_vs_metal_parity(cfg: ModelConfig, label: &str) {
    let cpu: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
    let mtl: Arc<dyn ComputeBackend> = gpu_backend();
    let comm = Arc::new(SingleDeviceComm);

    let m_cpu = DecoderTransformer::from_synthetic(
        cfg.clone(),
        Arc::clone(&cpu),
        Arc::clone(&comm) as _,
        Arc::clone(&comm) as _,
        77,
    )
    .unwrap_or_else(|e| panic!("{label}: cpu synthetic build failed: {e}"));
    let m_mtl = DecoderTransformer::from_synthetic(
        cfg.clone(),
        Arc::clone(&mtl),
        Arc::clone(&comm) as _,
        Arc::clone(&comm) as _,
        77,
    )
    .unwrap_or_else(|e| panic!("{label}: metal synthetic build failed: {e}"));

    let specs = m_cpu.kv_layer_specs();
    assert_eq!(specs, m_mtl.kv_layer_specs());

    let mut kv_cpu =
        KvBlockPool::allocate_per_layer(&*cpu, &specs, 4, 16, cfg.compute_dtype).unwrap();
    let mut kv_mtl =
        KvBlockPool::allocate_per_layer(&*mtl, &specs, 4, 16, cfg.compute_dtype).unwrap();

    // 1. Prefill 5 tokens for seq_id=1
    let prefill = ForwardBatch {
        total_tokens: 5,
        input_ids: vec![3, 11, 27, 45, 9],
        positions: vec![0, 1, 2, 3, 4],
        slot_mapping: vec![0, 1, 2, 3, 4],
        num_prefill_tokens: 5,
        prefill_query_start_loc: vec![0, 5],
        prefill_seq_lens: vec![5],
        prefill_seq_ids: vec![1],
        prefill_block_tables: vec![0],
        prefill_max_blocks: 1,
        last_token_indices: vec![4],
        ..Default::default()
    };

    let l_cpu = m_cpu
        .forward(&prefill, &mut kv_cpu)
        .unwrap_or_else(|e| panic!("{label}: cpu prefill failed: {e}"));
    let l_mtl = m_mtl
        .forward(&prefill, &mut kv_mtl)
        .unwrap_or_else(|e| panic!("{label}: metal prefill failed: {e}"));
    let lc: Vec<f32> = bytemuck::cast_slice(&cpu.copy_to_host(&l_cpu).unwrap()).to_vec();
    let lm: Vec<f32> = bytemuck::cast_slice(&mtl.copy_to_host(&l_mtl).unwrap()).to_vec();
    assert_finite(&lc, &format!("{label}/cpu/prefill"));
    assert_finite(&lm, &format!("{label}/metal/prefill"));
    let max_d = lc
        .iter()
        .zip(&lm)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_d < 5e-2,
        "{label}: prefill CPU vs Metal max_abs_diff={max_d} >= 5e-2"
    );

    // 2. Two decode steps for seq_id=1 to exercise paged KV + recurrent state updates
    for (step, (&tok, &pos)) in [77u32, 19u32].iter().zip([5i32, 6i32].iter()).enumerate() {
        let decode = ForwardBatch {
            total_tokens: 1,
            input_ids: vec![tok],
            positions: vec![pos],
            slot_mapping: vec![pos],
            num_decode_seqs: 1,
            decode_seq_ids: vec![1],
            decode_context_lens: vec![pos + 1],
            decode_block_tables: vec![0],
            decode_max_blocks: 1,
            last_token_indices: vec![0],
            ..Default::default()
        };
        let d_cpu = m_cpu
            .forward(&decode, &mut kv_cpu)
            .unwrap_or_else(|e| panic!("{label}: cpu decode step {step} failed: {e}"));
        let d_mtl = m_mtl
            .forward(&decode, &mut kv_mtl)
            .unwrap_or_else(|e| panic!("{label}: metal decode step {step} failed: {e}"));
        let dc: Vec<f32> = bytemuck::cast_slice(&cpu.copy_to_host(&d_cpu).unwrap()).to_vec();
        let dm: Vec<f32> = bytemuck::cast_slice(&mtl.copy_to_host(&d_mtl).unwrap()).to_vec();
        assert_finite(&dc, &format!("{label}/cpu/decode_{step}"));
        assert_finite(&dm, &format!("{label}/metal/decode_{step}"));
        let max_dd = dc
            .iter()
            .zip(&dm)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_dd < 5e-2,
            "{label}: decode step {step} CPU vs Metal max_abs_diff={max_dd} >= 5e-2"
        );
    }
}

#[test]
fn test_parse_cached_2026_hf_configs() {
    assert_eq!(supported_families().len(), 28);

    // Qwen 3.5 / 3.6 / 3.8 Next
    for repo in [
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.6-27B",
        "Qwen/Qwen3.8-27B",
        "Qwen/Qwen3.8-Flash-Next",
    ] {
        if let Some(cfg) = try_load_cached_config(repo) {
            assert_eq!(
                classify_model(&cfg.model_type, &cfg.architectures),
                ArchitectureFamily::Qwen3Next,
                "{repo} family mismatch"
            );
            assert!(cfg.attn_output_gate, "{repo}: expected attn_output_gate");
            assert!(
                cfg.layer_types.contains(&LayerKind::GatedDeltaNet),
                "{repo}: expected GatedDeltaNet layers"
            );
            assert!(
                cfg.layer_types.contains(&LayerKind::FullAttention),
                "{repo}: expected FullAttention layers"
            );
            if repo.ends_with("Qwen3.8-Flash-Next") {
                assert_eq!(cfg.num_experts, 512);
            }
            let specs = cfg.kv_layer_specs(0, cfg.num_hidden_layers, 1);
            assert_eq!(specs.len(), cfg.num_hidden_layers);
            assert!(specs.iter().any(|s| matches!(s, KvLayerSpec::None)));
        }
    }

    // Gemma 4 family
    for repo in [
        "google/gemma-4-12B-it",
        "google/gemma-4-E2B-it",
        "google/gemma-4-E4B-it",
        "google/gemma-4-26B-A4B-it",
        "google/gemma-4-31B-it",
    ] {
        if let Some(cfg) = try_load_cached_config(repo) {
            assert_eq!(
                classify_model(&cfg.model_type, &cfg.architectures),
                ArchitectureFamily::Gemma4,
                "{repo} family mismatch"
            );
            assert!(
                cfg.layer_types.contains(&LayerKind::SlidingAttention),
                "{repo}: expected SlidingAttention layers"
            );
            assert!(
                cfg.layer_types.contains(&LayerKind::FullAttention),
                "{repo}: expected FullAttention layers"
            );
            assert!(cfg.global_head_dim.is_some(), "{repo}: expected global_head_dim");
            let specs = cfg.kv_layer_specs(0, cfg.num_hidden_layers, 1);
            assert_eq!(specs.len(), cfg.num_hidden_layers);
            if repo.contains("E2B") || repo.contains("E4B") {
                assert!(cfg.num_kv_shared_layers > 0, "{repo}: expected num_kv_shared_layers > 0");
                assert!(
                    specs.iter().any(|s| matches!(s, KvLayerSpec::SharedFrom(_))),
                    "{repo}: expected SharedFrom KV specs"
                );
            } else {
                assert!(cfg.attention_k_eq_v, "{repo}: expected attention_k_eq_v");
            }
            if repo.contains("26B-A4B") {
                assert_eq!(cfg.num_experts, 128);
                assert!(cfg.parallel_dense_and_moe);
            }
        }
    }

    // Additional cached VLM / 2025-2026 repos
    let other_expected = [
        ("google/gemma-3-4b-it", ArchitectureFamily::Gemma3),
        ("Qwen/Qwen2.5-VL-3B-Instruct", ArchitectureFamily::Qwen2),
        ("Qwen/Qwen3-VL-4B-Instruct", ArchitectureFamily::Qwen3),
        ("HuggingFaceTB/SmolVLM-Instruct", ArchitectureFamily::SmolLM3),
    ];
    for (repo, expected) in other_expected {
        if let Some(cfg) = try_load_cached_config(repo) {
            assert_eq!(
                classify_model(&cfg.model_type, &cfg.architectures),
                expected,
                "{repo} family mismatch"
            );
        }
    }
}

#[test]
fn test_arch_qwen3_5_hybrid_gated_deltanet_moe_parity() {
    let cfg = ModelConfig {
        model_type: "qwen3_5_text".into(),
        architectures: vec!["Qwen3_5ForCausalLM".into()],
        vocab_size: 128,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        rms_norm_eps: 1e-6,
        use_qk_norm: true,
        attn_output_gate: true,
        hidden_act: HiddenAct::Silu,
        max_position_embeddings: 256,
        rope_theta: 1_000_000.0,
        rope_style: RopeStyle::NeoX,
        rope_scaling: RopeScaling::None,
        compute_dtype: DType::BF16,
        layer_types: vec![LayerKind::GatedDeltaNet, LayerKind::FullAttention],
        linear_num_key_heads: 2,
        linear_num_value_heads: 4,
        linear_key_head_dim: 8,
        linear_value_head_dim: 8,
        linear_conv_kernel_dim: 4,
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: Some(32),
        shared_expert_intermediate_size: Some(32),
        num_shared_experts: 1,
        ..Default::default()
    };
    run_cpu_vs_metal_parity(cfg, "Qwen3.5_Hybrid_GatedDeltaNet_MoE");
}

#[test]
fn test_arch_gemma4_hybrid_kv_shared_moe_parity() {
    let cfg = ModelConfig {
        model_type: "gemma4_text".into(),
        architectures: vec!["Gemma4ForConditionalGeneration".into()],
        vocab_size: 128,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 4,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        num_global_key_value_heads: Some(1),
        head_dim: 16,
        global_head_dim: Some(32),
        attention_k_eq_v: true,
        num_kv_shared_layers: 2,
        sliding_window: Some(4),
        use_gemma4_norms: true,
        use_qk_norm: true,
        parallel_dense_and_moe: true,
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: Some(32),
        logit_softcap: Some(30.0),
        hidden_act: HiddenAct::GeluTanh,
        max_position_embeddings: 256,
        rope_theta: 1_000_000.0,
        rope_style: RopeStyle::NeoX,
        rope_scaling: RopeScaling::None,
        compute_dtype: DType::BF16,
        layer_types: vec![
            LayerKind::SlidingAttention,
            LayerKind::FullAttention,
            LayerKind::SlidingAttention,
            LayerKind::FullAttention,
        ],
        ..Default::default()
    };
    let specs = cfg.kv_layer_specs(0, cfg.num_hidden_layers, 1);
    assert!(
        specs.iter().any(|s| matches!(s, KvLayerSpec::SharedFrom(_))),
        "Gemma 4 config must produce KvLayerSpec::SharedFrom"
    );
    run_cpu_vs_metal_parity(cfg, "Gemma4_Hybrid_KVShared_MoE");
}

#[test]
fn test_arch_deepseek_glm_kimi_mla_sigmoid_moe_parity() {
    let cfg = ModelConfig {
        model_type: "deepseek_v3".into(),
        architectures: vec!["DeepseekV3ForCausalLM".into()],
        vocab_size: 128,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 4,
        head_dim: 16,
        q_lora_rank: Some(16),
        kv_lora_rank: Some(16),
        qk_nope_head_dim: 8,
        qk_rope_head_dim: 8,
        v_head_dim: 16,
        moe_router_kind: RouterKind::Sigmoid,
        moe_has_e_score_correction_bias: true,
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: Some(32),
        shared_expert_intermediate_size: Some(32),
        num_shared_experts: 1,
        max_position_embeddings: 256,
        rope_theta: 10000.0,
        rope_style: RopeStyle::NeoX,
        rope_scaling: RopeScaling::None,
        compute_dtype: DType::BF16,
        layer_types: vec![
            LayerKind::MultiHeadLatentAttn,
            LayerKind::MultiHeadLatentAttn,
        ],
        ..Default::default()
    };
    run_cpu_vs_metal_parity(cfg, "DeepSeekV3_GLM5_Kimi_MLA_MoE");
}

#[test]
fn test_arch_llama4_chunked_nope_irope_parity() {
    let cfg = ModelConfig {
        model_type: "llama4_text".into(),
        architectures: vec!["Llama4ForConditionalGeneration".into()],
        vocab_size: 128,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        attention_chunk_size: Some(4),
        attn_temperature_tuning: true,
        attn_scale_factor: 0.1,
        floor_scale: 8192.0,
        use_qk_norm: true,
        num_experts: 4,
        num_experts_per_tok: 1,
        moe_intermediate_size: Some(32),
        shared_expert_intermediate_size: Some(32),
        num_shared_experts: 1,
        max_position_embeddings: 256,
        rope_theta: 500_000.0,
        rope_style: RopeStyle::NeoX,
        rope_scaling: RopeScaling::None,
        compute_dtype: DType::BF16,
        layer_types: vec![LayerKind::ChunkedAttention, LayerKind::NoPeAttention],
        ..Default::default()
    };
    run_cpu_vs_metal_parity(cfg, "Llama4_Chunked_NoPE_iRoPE_MoE");
}

#[test]
fn test_arch_gpt_oss_sinks_clamped_swiglu_moe_parity() {
    let cfg = ModelConfig {
        model_type: "gpt_oss".into(),
        architectures: vec!["GptOssForCausalLM".into()],
        vocab_size: 128,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        sliding_window: Some(4),
        attention_sinks: true,
        moe_swiglu_limit: Some(7.0),
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: Some(32),
        max_position_embeddings: 256,
        rope_theta: 150_000.0,
        rope_style: RopeStyle::NeoX,
        rope_scaling: RopeScaling::None,
        compute_dtype: DType::BF16,
        layer_types: vec![LayerKind::SlidingAttention, LayerKind::FullAttention],
        ..Default::default()
    };
    run_cpu_vs_metal_parity(cfg, "GptOss_Sinks_ClampedSwiGLU_MoE");
}

#[test]
fn test_arch_nemotron_granite_mamba2_hybrid_moe_parity() {
    let cfg = ModelConfig {
        model_type: "nemotron_h".into(),
        architectures: vec!["NemotronHForCausalLM".into()],
        vocab_size: 128,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        mamba_num_heads: 4,
        mamba_head_dim: 8,
        ssm_state_size: 8,
        mamba_d_conv: 4,
        mamba_n_groups: 2,
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: Some(32),
        max_position_embeddings: 256,
        rope_theta: 100_000.0,
        rope_style: RopeStyle::NeoX,
        rope_scaling: RopeScaling::None,
        compute_dtype: DType::BF16,
        layer_types: vec![LayerKind::Mamba2, LayerKind::FullAttention],
        ..Default::default()
    };
    run_cpu_vs_metal_parity(cfg, "Nemotron3_Granite4_Mamba2_MoE");
}

#[test]
fn test_arch_minimax_lightning_linear_attn_moe_parity() {
    let cfg = ModelConfig {
        model_type: "minimax_m2".into(),
        architectures: vec!["MiniMaxM2ForCausalLM".into()],
        vocab_size: 128,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: Some(32),
        max_position_embeddings: 256,
        rope_theta: 1_000_000.0,
        rope_style: RopeStyle::NeoX,
        rope_scaling: RopeScaling::None,
        compute_dtype: DType::BF16,
        layer_types: vec![LayerKind::LightningLinearAttn, LayerKind::FullAttention],
        ..Default::default()
    };
    run_cpu_vs_metal_parity(cfg, "MiniMax_LightningLinearAttn_MoE");
}
