use rinfer_core::{
    ComputeBackend, DType, RopeScaling, RopeStyle, SingleDeviceComm,
};
use rinfer_cpu::CpuBackend;
use rinfer_formats::QuantizationConfig;
use rinfer_kv::KvBlockPool;
#[cfg(target_os = "macos")]
use rinfer_metal::MetalBackend;
use rinfer_models::{DecoderTransformer, ForwardBatch, HiddenAct, ModelConfig, TextModel};
use std::sync::Arc;

fn gpu_backend() -> Arc<dyn ComputeBackend> {
    #[cfg(target_os = "macos")]
    {
        Arc::new(MetalBackend::new(0).unwrap())
    }
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    {
        Arc::new(rinfer_cuda::CudaBackend::new(0).unwrap())
    }
    #[cfg(not(any(target_os = "macos", feature = "cuda")))]
    {
        Arc::new(CpuBackend::new())
    }
}

fn tiny_qwen3_config() -> ModelConfig {
    ModelConfig {
        model_type: "qwen3".into(),
        architectures: vec!["Qwen3ForCausalLM".into()],
        vocab_size: 128,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16, // NOTE: 4 * 16 = 64 != hidden_size (32)
        rms_norm_eps: 1e-6,
        rms_norm_offset: 0.0,
        use_qk_norm: true,
        attention_bias: false,
        hidden_act: HiddenAct::Silu,
        tie_word_embeddings: false,
        max_position_embeddings: 256,
        rope_theta: 1_000_000.0,
        rope_style: RopeStyle::NeoX,
        rope_scaling: RopeScaling::None,
        sliding_window: None,
        logit_softcap: None,
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
        compute_dtype: DType::BF16,
        default_temperature: 0.0,
        default_top_p: 1.0,
        default_top_k: 0,
        quant_cfg: QuantizationConfig::default(),
        image_token_id: None,
        vision_start_token_id: None,
        vision_end_token_id: None,
        ..Default::default()
    }
}

#[test]
fn test_synthetic_qwen3_cpu_vs_metal_parity() {
    let cfg = tiny_qwen3_config();
    let cpu: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
    let mtl: Arc<dyn ComputeBackend> = gpu_backend();
    let comm = Arc::new(SingleDeviceComm);

    let m_cpu = DecoderTransformer::from_synthetic(
        cfg.clone(),
        Arc::clone(&cpu),
        Arc::clone(&comm) as _,
        Arc::clone(&comm) as _,
        42,
    )
    .unwrap();
    let m_mtl = DecoderTransformer::from_synthetic(
        cfg.clone(),
        Arc::clone(&mtl),
        Arc::clone(&comm) as _,
        Arc::clone(&comm) as _,
        42,
    )
    .unwrap();

    let mut kv_cpu = KvBlockPool::allocate(&*cpu, 2, 4, 2, 16, 16, DType::BF16).unwrap();
    let mut kv_mtl = KvBlockPool::allocate(&*mtl, 2, 4, 2, 16, 16, DType::BF16).unwrap();

    // 1. Prefill 5 tokens
    let prefill = ForwardBatch {
        total_tokens: 5,
        input_ids: vec![3, 11, 27, 45, 9],
        input_embeds_f32: None,
        positions: vec![0, 1, 2, 3, 4],
        positions_3d: None,
        slot_mapping: vec![0, 1, 2, 3, 4],
        num_prefill_tokens: 5,
        prefill_query_start_loc: vec![0, 5],
        prefill_seq_lens: vec![5],
        prefill_block_tables: vec![0],
        prefill_max_blocks: 1,
        num_decode_seqs: 0,
        decode_context_lens: vec![],
        decode_block_tables: vec![],
        decode_max_blocks: 0,
        last_token_indices: vec![4],
        cow_copies: vec![],
        ..Default::default()
    };

    let l_cpu = m_cpu.forward(&prefill, &mut kv_cpu).unwrap();
    let l_mtl = m_mtl.forward(&prefill, &mut kv_mtl).unwrap();
    let lc: Vec<f32> = bytemuck::cast_slice(&cpu.copy_to_host(&l_cpu).unwrap()).to_vec();
    let lm: Vec<f32> = bytemuck::cast_slice(&mtl.copy_to_host(&l_mtl).unwrap()).to_vec();
    let max_d = lc.iter().zip(&lm).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_d < 5e-3, "prefill logit diff {max_d}");

    // 2. Decode step
    let decode = ForwardBatch {
        total_tokens: 1,
        input_ids: vec![77],
        input_embeds_f32: None,
        positions: vec![5],
        positions_3d: None,
        slot_mapping: vec![5],
        num_prefill_tokens: 0,
        prefill_query_start_loc: vec![],
        prefill_seq_lens: vec![],
        prefill_block_tables: vec![],
        prefill_max_blocks: 0,
        num_decode_seqs: 1,
        decode_context_lens: vec![6],
        decode_block_tables: vec![0],
        decode_max_blocks: 1,
        last_token_indices: vec![0],
        cow_copies: vec![],
        ..Default::default()
    };
    let d_cpu = m_cpu.forward(&decode, &mut kv_cpu).unwrap();
    let d_mtl = m_mtl.forward(&decode, &mut kv_mtl).unwrap();
    let dc: Vec<f32> = bytemuck::cast_slice(&cpu.copy_to_host(&d_cpu).unwrap()).to_vec();
    let dm: Vec<f32> = bytemuck::cast_slice(&mtl.copy_to_host(&d_mtl).unwrap()).to_vec();
    let max_dd = dc.iter().zip(&dm).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_dd < 5e-3, "decode logit diff {max_dd}");
}
