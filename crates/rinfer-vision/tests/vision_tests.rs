use image::{ImageBuffer, Rgb};
use rinfer_core::{ComputeBackend, DType};
use rinfer_cpu::CpuBackend;
use rinfer_metal::MetalBackend;
use rinfer_models::VisionEncoder;
use rinfer_vision::{
    build_mrope_positions, hash_image_bytes, QwenVlVisionConfig, QwenVlVisionEncoder,
    SiglipConfig, SiglipVisionEncoder, VisionModel,
};
use std::io::Cursor;

fn make_test_png(w: u32, h: u32) -> Vec<u8> {
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(w, h, |x, y| {
        Rgb([(x * 5) as u8, (y * 7) as u8, ((x + y) * 3) as u8])
    });
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png).unwrap();
    out.into_inner()
}

#[test]
fn test_qwen_vl_and_siglip_cpu_vs_metal_parity() {
    let png = make_test_png(56, 56);
    assert_eq!(hash_image_bytes(&png), hash_image_bytes(&png));

    let cpu = CpuBackend::new();
    let mtl = MetalBackend::new(0).unwrap();

    let vcfg = QwenVlVisionConfig {
        depth: 2,
        hidden_size: 32,
        intermediate_size: 64,
        num_heads: 4,
        out_hidden_size: 48,
        in_chans: 3,
        patch_size: 14,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        hidden_act: "silu".into(),
        fullatt_block_indexes: vec![1],
        window_size: 28,
    };

    let q_cpu = VisionModel::QwenVl(
        QwenVlVisionEncoder::from_synthetic(vcfg.clone(), &cpu, DType::F32).unwrap(),
    );
    let q_mtl = VisionModel::QwenVl(
        QwenVlVisionEncoder::from_synthetic(vcfg, &mtl, DType::F32).unwrap(),
    );

    let ec = q_cpu.encode_images(&[png.clone()], &cpu).unwrap();
    let em = q_mtl.encode_images(&[png.clone()], &mtl).unwrap();
    assert_eq!(ec.grid_thw, em.grid_thw);
    assert_eq!(ec.embeddings_f32.len(), em.embeddings_f32.len());
    let max_d = ec
        .embeddings_f32
        .iter()
        .zip(&em.embeddings_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_d < 1e-4, "QwenVL vision parity diff={max_d}");

    // M-RoPE position IDs check
    let toks = vec![10, 151655, 151655, 151655, 151655, 11];
    let pos3d = build_mrope_positions(&toks, 151655, &[[1, 4, 4]], 2);
    assert_eq!(pos3d.len(), 3 * toks.len());

    // SigLIP encoder smoke & parity
    let scfg = SiglipConfig {
        hidden_size: 32,
        intermediate_size: 64,
        num_attention_heads: 4,
        num_hidden_layers: 1,
        patch_size: 14,
        image_size: 28,
        out_hidden_size: 48,
    };
    let s_cpu = SiglipVisionEncoder::from_synthetic(scfg.clone(), &cpu, DType::F32).unwrap();
    let s_mtl = SiglipVisionEncoder::from_synthetic(scfg, &mtl, DType::F32).unwrap();
    let sc = s_cpu.encode_batch_images(&[png.clone()], &cpu).unwrap();
    let sm = s_mtl.encode_batch_images(&[png], &mtl).unwrap();
    let max_sd = sc
        .embeddings_f32
        .iter()
        .zip(&sm.embeddings_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_sd < 5e-4, "SigLIP parity diff={max_sd}");
    let _ = ComputeBackend::name(&cpu);
}
