use rinfer_core::{
    ComputeBackend, DType, RopeScaling, RopeStyle, SingleDeviceComm,
};
use rinfer_cpu::CpuBackend;
use rinfer_formats::QuantizationConfig;
use rinfer_kv::KvBlockPool;
#[cfg(target_os = "macos")]
use rinfer_metal::MetalBackend;
use rinfer_models::{
    pool_and_normalize, BertEncoderConfig, BertEncoderModel, DecoderTransformer, ForwardBatch,
    HiddenAct, ModelConfig, PoolingType, TextModel,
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

fn write_test_peft_dir(dir: &std::path::Path, r: usize, alpha: f32, val_scale: f32, cfg: &ModelConfig) {
    std::fs::create_dir_all(dir).unwrap();
    let acfg = serde_json::json!({
        "r": r,
        "lora_alpha": alpha,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "bias": "none"
    });
    std::fs::write(dir.join("adapter_config.json"), acfg.to_string()).unwrap();

    let h = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;
    let mut header = serde_json::Map::new();
    let mut raw = Vec::<u8>::new();
    let mut push = |name: String, shape: Vec<usize>, salt: usize| {
        let numel: usize = shape.iter().product();
        let start = raw.len();
        for i in 0..numel {
            let v = (((i + salt) % 13) as f32 - 6.0) * 0.05 * val_scale;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let end = raw.len();
        header.insert(
            name,
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    };
    for l in 0..cfg.num_hidden_layers {
        push(format!("base_model.model.model.layers.{l}.self_attn.q_proj.lora_A.weight"), vec![r, h], 1 + l);
        push(format!("base_model.model.model.layers.{l}.self_attn.q_proj.lora_B.weight"), vec![q_dim, r], 2 + l);
        push(format!("base_model.model.model.layers.{l}.self_attn.k_proj.lora_A.weight"), vec![r, h], 3 + l);
        push(format!("base_model.model.model.layers.{l}.self_attn.k_proj.lora_B.weight"), vec![kv_dim, r], 4 + l);
        push(format!("base_model.model.model.layers.{l}.self_attn.v_proj.lora_A.weight"), vec![r, h], 5 + l);
        push(format!("base_model.model.model.layers.{l}.self_attn.v_proj.lora_B.weight"), vec![kv_dim, r], 6 + l);
        push(format!("base_model.model.model.layers.{l}.self_attn.o_proj.lora_A.weight"), vec![r, q_dim], 7 + l);
        push(format!("base_model.model.model.layers.{l}.self_attn.o_proj.lora_B.weight"), vec![h, r], 8 + l);
        push(format!("base_model.model.model.layers.{l}.mlp.gate_proj.lora_A.weight"), vec![r, h], 9 + l);
        push(format!("base_model.model.model.layers.{l}.mlp.gate_proj.lora_B.weight"), vec![inter, r], 10 + l);
        push(format!("base_model.model.model.layers.{l}.mlp.up_proj.lora_A.weight"), vec![r, h], 11 + l);
        push(format!("base_model.model.model.layers.{l}.mlp.up_proj.lora_B.weight"), vec![inter, r], 12 + l);
        push(format!("base_model.model.model.layers.{l}.mlp.down_proj.lora_A.weight"), vec![r, inter], 13 + l);
        push(format!("base_model.model.model.layers.{l}.mlp.down_proj.lora_B.weight"), vec![h, r], 14 + l);
    }
    let mut hb = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while hb.len() % 8 != 0 {
        hb.push(b' ');
    }
    let mut st = Vec::with_capacity(8 + hb.len() + raw.len());
    st.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    st.extend_from_slice(&hb);
    st.extend_from_slice(&raw);
    std::fs::write(dir.join("adapter_model.safetensors"), st).unwrap();
}

#[test]
fn test_multi_lora_batched_sgmv_cpu_and_metal() {
    let mut cfg = tiny_qwen3_config();
    cfg.compute_dtype = DType::F32;

    let tmp = std::env::temp_dir().join(format!("rinfer_multilora_{}", std::process::id()));
    let dir_a = tmp.join("lora_a");
    let dir_b = tmp.join("lora_b");
    let _ = std::fs::remove_dir_all(&tmp);
    write_test_peft_dir(&dir_a, 4, 8.0, 1.0, &cfg);
    write_test_peft_dir(&dir_b, 4, 16.0, -1.5, &cfg);

    let cpu: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
    let mtl: Arc<dyn ComputeBackend> = gpu_backend();
    let comm = Arc::new(SingleDeviceComm);

    let m_cpu = DecoderTransformer::from_synthetic(cfg.clone(), Arc::clone(&cpu), Arc::clone(&comm) as _, Arc::clone(&comm) as _, 77).unwrap();
    let m_mtl = DecoderTransformer::from_synthetic(cfg.clone(), Arc::clone(&mtl), Arc::clone(&comm) as _, Arc::clone(&comm) as _, 77).unwrap();

    let id_a = m_cpu.load_lora_adapter("lora-a".into(), &dir_a).unwrap();
    let id_b = m_cpu.load_lora_adapter("lora-b".into(), &dir_b).unwrap();
    let mtl_a = m_mtl.load_lora_adapter("lora-a".into(), &dir_a).unwrap();
    let mtl_b = m_mtl.load_lora_adapter("lora-b".into(), &dir_b).unwrap();
    assert_eq!(m_cpu.list_lora_adapters(), vec!["lora-a".to_string(), "lora-b".to_string()]);

    let v = cfg.vocab_size;
    let mut kv_cpu = KvBlockPool::allocate(&*cpu, 2, 8, 2, 16, 16, DType::F32).unwrap();
    let mut kv_mtl = KvBlockPool::allocate(&*mtl, 2, 8, 2, 16, 16, DType::F32).unwrap();

    // Base-only reference for sequence [1, 5, 9]
    let base_batch = ForwardBatch {
        total_tokens: 3,
        input_ids: vec![1, 5, 9],
        positions: vec![0, 1, 2],
        slot_mapping: vec![0, 1, 2],
        num_prefill_tokens: 3,
        prefill_query_start_loc: vec![0, 3],
        prefill_seq_lens: vec![3],
        prefill_block_tables: vec![0],
        prefill_max_blocks: 1,
        last_token_indices: vec![2],
        ..Default::default()
    };
    let base_out = m_cpu.forward(&base_batch, &mut kv_cpu).unwrap();
    let base_logits: Vec<f32> = bytemuck::cast_slice(&cpu.copy_to_host(&base_out).unwrap()).to_vec();

    // Heterogeneous batch: seq0=base, seq1=lora-a, seq2=lora-b (all identical input [1, 5, 9])
    let hetero_cpu = ForwardBatch {
        total_tokens: 9,
        input_ids: vec![1, 5, 9, 1, 5, 9, 1, 5, 9],
        positions: vec![0, 1, 2, 0, 1, 2, 0, 1, 2],
        slot_mapping: vec![16, 17, 18, 32, 33, 34, 48, 49, 50],
        num_prefill_tokens: 9,
        prefill_query_start_loc: vec![0, 3, 6, 9],
        prefill_seq_lens: vec![3, 3, 3],
        prefill_block_tables: vec![1, 2, 3],
        prefill_max_blocks: 1,
        last_token_indices: vec![2, 5, 8],
        lora_ids: Some(vec![
            None, None, None,
            Some(id_a), Some(id_a), Some(id_a),
            Some(id_b), Some(id_b), Some(id_b),
        ]),
        ..Default::default()
    };
    let hetero_mtl = ForwardBatch {
        lora_ids: Some(vec![
            None, None, None,
            Some(mtl_a), Some(mtl_a), Some(mtl_a),
            Some(mtl_b), Some(mtl_b), Some(mtl_b),
        ]),
        ..hetero_cpu.clone()
    };

    let hc_t = m_cpu.forward(&hetero_cpu, &mut kv_cpu).unwrap();
    let hm_t = m_mtl.forward(&hetero_mtl, &mut kv_mtl).unwrap();
    let hc: Vec<f32> = bytemuck::cast_slice(&cpu.copy_to_host(&hc_t).unwrap()).to_vec();
    let hm: Vec<f32> = bytemuck::cast_slice(&mtl.copy_to_host(&hm_t).unwrap()).to_vec();

    // 1. Seq 0 in heterogeneous batch matches base-only identically
    let d_base = base_logits.iter().zip(&hc[0..v]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d_base < 1e-5, "base row in hetero batch must match base-only, diff={d_base}");

    // 2. LoRA-A and LoRA-B differ from base and each other
    let d_a_base = base_logits.iter().zip(&hc[v..2 * v]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let d_b_base = base_logits.iter().zip(&hc[2 * v..3 * v]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let d_a_b = hc[v..2 * v].iter().zip(&hc[2 * v..3 * v]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d_a_base > 1e-4 && d_b_base > 1e-4 && d_a_b > 1e-4);

    // 3. CPU vs Metal parity across all 3 sequences
    let cpu_vs_mtl = hc.iter().zip(&hm).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(cpu_vs_mtl < 5e-3, "multi-lora CPU vs Metal mismatch: {cpu_vs_mtl}");

    assert!(m_cpu.unload_lora_adapter("lora-a").unwrap());
    assert_eq!(m_cpu.list_lora_adapters(), vec!["lora-b".to_string()]);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_m4_bert_encoder_and_decoder_pooling_cpu_vs_metal() {
    let cpu: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
    let gpu = gpu_backend();

    let bcfg = BertEncoderConfig {
        model_type: "bert".into(),
        architectures: vec!["BertForSequenceClassification".into()],
        vocab_size: 128,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 128,
        max_position_embeddings: 64,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        num_labels: 2,
        pad_token_id: 0,
        position_id_offset: 0,
        default_pooling: PoolingType::Cls,
        compute_dtype: DType::F32,
    };

    let enc_cpu = BertEncoderModel::from_synthetic(bcfg.clone(), Arc::clone(&cpu)).unwrap();
    let enc_gpu = BertEncoderModel::from_synthetic(bcfg, Arc::clone(&gpu)).unwrap();

    let toks = [1u32, 12, 33, 7, 2];
    let tt = [0u32, 0, 0, 1, 1];
    let h_cpu = enc_cpu.forward_hidden_states(&toks, Some(&tt)).unwrap();
    let h_gpu = enc_gpu.forward_hidden_states(&toks, Some(&tt)).unwrap();
    assert_eq!(h_cpu.len(), toks.len() * 64);
    let max_h_diff = h_cpu
        .iter()
        .zip(&h_gpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_h_diff < 5e-3, "BERT encoder hidden diff={max_h_diff}");

    let pooled_mean =
        pool_and_normalize(&h_cpu, toks.len(), 64, PoolingType::Mean, true, Some(32)).unwrap();
    assert_eq!(pooled_mean.len(), 32);
    let l2: f32 = pooled_mean.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((l2 - 1.0).abs() < 1e-4, "expected unit L2 norm, got {l2}");

    let cls_cpu = enc_cpu.forward_classify(&toks, Some(&tt)).unwrap();
    let cls_gpu = enc_gpu.forward_classify(&toks, Some(&tt)).unwrap();
    assert_eq!(cls_cpu.len(), 2);
    let max_c_diff = cls_cpu
        .iter()
        .zip(&cls_gpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_c_diff < 5e-3, "BERT classify diff={max_c_diff}");

    // Decoder hidden states + score head CPU vs GPU parity
    let cfg = tiny_qwen3_config();
    let comm = Arc::new(SingleDeviceComm);
    let m_cpu = DecoderTransformer::from_synthetic(
        cfg.clone(),
        Arc::clone(&cpu),
        Arc::clone(&comm) as _,
        Arc::clone(&comm) as _,
        99,
    )
    .unwrap()
    .with_synthetic_score_head(1)
    .unwrap();
    let m_gpu = DecoderTransformer::from_synthetic(
        cfg.clone(),
        Arc::clone(&gpu),
        Arc::clone(&comm) as _,
        Arc::clone(&comm) as _,
        99,
    )
    .unwrap()
    .with_synthetic_score_head(1)
    .unwrap();
    let mut kv_cpu = KvBlockPool::allocate(&*cpu, 2, 4, 2, 16, 16, DType::BF16).unwrap();
    let mut kv_gpu = KvBlockPool::allocate(&*gpu, 2, 4, 2, 16, 16, DType::BF16).unwrap();
    let batch = ForwardBatch {
        total_tokens: 4,
        input_ids: vec![3, 11, 27, 45],
        positions: vec![0, 1, 2, 3],
        slot_mapping: vec![0, 1, 2, 3],
        num_prefill_tokens: 4,
        prefill_query_start_loc: vec![0, 4],
        prefill_seq_lens: vec![4],
        prefill_block_tables: vec![0],
        prefill_max_blocks: 1,
        last_token_indices: vec![3],
        ..Default::default()
    };
    let dc = m_cpu.forward_hidden_states(&batch, &mut kv_cpu).unwrap();
    let dg = m_gpu.forward_hidden_states(&batch, &mut kv_gpu).unwrap();
    assert_eq!(dc.len(), 4 * cfg.hidden_size);
    let max_d_diff = dc
        .iter()
        .zip(&dg)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_d_diff < 5e-3, "decoder hidden diff={max_d_diff}");

    let sc_c = m_cpu.forward_score(&batch, &mut kv_cpu).unwrap().unwrap();
    let sc_g = m_gpu.forward_score(&batch, &mut kv_gpu).unwrap().unwrap();
    assert_eq!(sc_c.len(), 1);
    assert!((sc_c[0] - sc_g[0]).abs() < 5e-3);
}
