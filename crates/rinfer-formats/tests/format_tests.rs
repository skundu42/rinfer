use half::f16;
use rinfer_core::{ComputeBackend, DType, QuantizedTensor};
use rinfer_cpu::CpuBackend;
use rinfer_formats::{resolve_model_path, EitherWeight, GgufArchive, SafetensorsArchive};
use std::path::PathBuf;

#[test]
fn test_safetensors_synthetic_and_slice_load() {
    let dir = std::env::temp_dir().join(format!("rinfer_st_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.safetensors");

    // Create 4x6 F32 tensor
    let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let raw: &[u8] = bytemuck::cast_slice(&data);
    let hdr = format!(
        r#"{{"w":{{"dtype":"F32","shape":[4,6],"data_offsets":[0,{}]}}}}"#,
        raw.len()
    );
    let mut file_bytes = Vec::new();
    file_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(hdr.as_bytes());
    file_bytes.extend_from_slice(raw);
    std::fs::write(&path, file_bytes).unwrap();

    let st = SafetensorsArchive::open_files(&[path]).unwrap();
    let cpu = CpuBackend::new();
    let full = st.load_tensor("w", &cpu).unwrap();
    assert_eq!(full.shape.as_slice(), &[4, 6]);

    // Slice dim 0 [1..3]
    let s0 = st.load_tensor_slice("w", 0, 1, 3, &cpu).unwrap();
    let s0_f32: Vec<f32> = bytemuck::cast_slice(&cpu.copy_to_host(&s0).unwrap()).to_vec();
    assert_eq!(s0_f32, (6..18).map(|i| i as f32).collect::<Vec<_>>());

    // Slice dim 1 [2..5]
    let s1 = st.load_tensor_slice("w", 1, 2, 5, &cpu).unwrap();
    let s1_f32: Vec<f32> = bytemuck::cast_slice(&cpu.copy_to_host(&s1).unwrap()).to_vec();
    assert_eq!(
        s1_f32,
        vec![2.0, 3.0, 4.0, 8.0, 9.0, 10.0, 14.0, 15.0, 16.0, 20.0, 21.0, 22.0]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_gguf_v3_synthetic_roundtrip() {
    let dir = std::env::temp_dir().join(format!("rinfer_gguf_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");

    let mut buf = Vec::new();
    // Magic "GGUF", version 3, tensor_count = 1, kv_count = 1
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());

    // KV: "general.architecture" = "qwen3" (type 8 = string)
    let k = b"general.architecture";
    buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
    buf.extend_from_slice(k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    let v = b"qwen3";
    buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
    buf.extend_from_slice(v);

    // Tensor: "blk.0.attn_q.weight", dims = [32, 2] in GGUF ne[] -> [2, 32] row-major, Q4_0 (type 2), offset 0
    let tname = b"blk.0.attn_q.weight";
    buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
    buf.extend_from_slice(tname);
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&32u64.to_le_bytes()); // ne[0] = in_features = 32
    buf.extend_from_slice(&2u64.to_le_bytes());  // ne[1] = out_features = 2
    buf.extend_from_slice(&2u32.to_le_bytes());  // GGML_TYPE_Q4_0
    buf.extend_from_slice(&0u64.to_le_bytes());  // rel offset

    // Pad to 32-byte alignment
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    // 2 blocks of Q4_0 (2 * 18 = 36 bytes)
    for _ in 0..2 {
        buf.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
        buf.extend_from_slice(&[0x88u8; 16]);
    }
    std::fs::write(&path, buf).unwrap();

    let gguf = GgufArchive::open(&path).unwrap();
    assert_eq!(gguf.arch(), "qwen3");
    let cpu = CpuBackend::new();
    match gguf
        .load_dense_or_quant("model.layers.0.self_attn.q_proj.weight", None, &cpu)
        .unwrap()
    {
        EitherWeight::Quantized(QuantizedTensor::GgufQ4_0 {
            out_features,
            in_features,
            ..
        }) => {
            assert_eq!((out_features, in_features), (2, 32));
        }
        _ => panic!("expected Q4_0 quantized tensor"),
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_real_cached_qwen3_if_present() {
    if let Ok(resolved) = resolve_model_path("Qwen/Qwen3-0.6B") {
        let dir: PathBuf = resolved.root_dir().to_path_buf();
        let st = SafetensorsArchive::open_dir_or_file(&dir).unwrap();
        assert!(st.contains("model.embed_tokens.weight"));
        assert!(st.contains("model.layers.0.self_attn.q_norm.weight"));
        let info = st.info("model.layers.0.self_attn.q_proj.weight").unwrap();
        assert_eq!(info.dtype, DType::BF16);
        assert_eq!(info.shape, vec![2048, 1024]);
    }
}
