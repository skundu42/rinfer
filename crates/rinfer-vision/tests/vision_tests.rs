use image::{ImageBuffer, Rgb};
use rinfer_core::{ComputeBackend, DType};
use rinfer_cpu::CpuBackend;
#[cfg(target_os = "macos")]
use rinfer_metal::MetalBackend;
use rinfer_models::VisionEncoder;
use rinfer_vision::{
    build_2d_vision_positions, build_mrope_positions, decode_image_source, hash_image_bytes,
    QwenVlVisionConfig, QwenVlVisionEncoder, SiglipConfig, SiglipVisionEncoder, VisionModel,
};
use std::io::{Cursor, Read, Write};
use std::net::TcpListener;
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
    let gpu = gpu_backend();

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
        fullatt_block_indexes: vec![1], // block 0 uses spatial window attention, block 1 uses full attention
        window_size: 28,                // 28/14 = 2x2 patch windows over 4x4 grid!
    };

    let q_cpu = VisionModel::QwenVl(
        QwenVlVisionEncoder::from_synthetic(vcfg.clone(), &cpu, DType::F32).unwrap(),
    );
    let q_mtl = VisionModel::QwenVl(
        QwenVlVisionEncoder::from_synthetic(vcfg, &*gpu, DType::F32).unwrap(),
    );

    let ec = q_cpu.encode_images(&[png.clone()], &cpu).unwrap();
    let em = q_mtl.encode_images(&[png.clone()], &*gpu).unwrap();
    assert_eq!(ec.grid_thw, em.grid_thw);
    assert_eq!(ec.embeddings_f32.len(), em.embeddings_f32.len());
    let max_d = ec
        .embeddings_f32
        .iter()
        .zip(&em.embeddings_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_d < 1e-4, "QwenVL 2D RoPE + window attn parity diff={max_d}");

    // 2D Vision RoPE positions check
    let pos2d = build_2d_vision_positions([1, 4, 4], 2);
    assert_eq!(pos2d.len(), 3 * 16);

    // M-RoPE position IDs check
    let toks = vec![10, 151655, 151655, 151655, 151655, 11];
    let pos3d = build_mrope_positions(&toks, 151655, &[[1, 4, 4]], 2);
    assert_eq!(pos3d.len(), 3 * toks.len());

    // SigLIP encoder smoke & parity (standard MLP projector)
    let scfg = SiglipConfig {
        hidden_size: 32,
        intermediate_size: 64,
        num_attention_heads: 4,
        num_hidden_layers: 1,
        patch_size: 14,
        image_size: 28,
        out_hidden_size: 48,
        avg_pool_kernel: 1,
        use_rms_projector: false,
    };
    let s_cpu = SiglipVisionEncoder::from_synthetic(scfg.clone(), &cpu, DType::F32).unwrap();
    let s_mtl = SiglipVisionEncoder::from_synthetic(scfg, &*gpu, DType::F32).unwrap();
    let sc = s_cpu.encode_batch_images(&[png.clone()], &cpu).unwrap();
    let sm = s_mtl.encode_batch_images(&[png.clone()], &*gpu).unwrap();
    let max_sd = sc
        .embeddings_f32
        .iter()
        .zip(&sm.embeddings_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_sd < 5e-4, "SigLIP parity diff={max_sd}");

    // SigLIP Gemma 3/4 RMSNorm + 2D avg-pool projector parity (56x56 / 14 = 4x4 grid -> pool 2x2 -> 2x2 grid!)
    let gcfg = SiglipConfig {
        hidden_size: 32,
        intermediate_size: 64,
        num_attention_heads: 4,
        num_hidden_layers: 1,
        patch_size: 14,
        image_size: 56,
        out_hidden_size: 48,
        avg_pool_kernel: 2,
        use_rms_projector: true,
    };
    let g_cpu = SiglipVisionEncoder::from_synthetic(gcfg.clone(), &cpu, DType::F32).unwrap();
    let g_mtl = SiglipVisionEncoder::from_synthetic(gcfg, &*gpu, DType::F32).unwrap();
    let gc = g_cpu.encode_batch_images(&[png.clone()], &cpu).unwrap();
    let gm = g_mtl.encode_batch_images(&[png], &*gpu).unwrap();
    assert_eq!(gc.grid_thw, vec![[1, 2, 2]]);
    let max_gd = gc
        .embeddings_f32
        .iter()
        .zip(&gm.embeddings_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_gd < 5e-4, "SigLIP Gemma avg-pool RMS projector parity diff={max_gd}");
    let _ = ComputeBackend::name(&cpu);
}

#[test]
fn test_decode_image_source_file_and_http() {
    let png = make_test_png(16, 16);
    let tmp = std::env::temp_dir().join(format!("rinfer_vis_src_{}.png", std::process::id()));
    std::fs::write(&tmp, &png).unwrap();
    let got_file = decode_image_source(&format!("file://{}", tmp.display())).unwrap();
    assert_eq!(got_file, png);
    let _ = std::fs::remove_file(&tmp);

    // Local loopback HTTP image server
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let png_srv = png.clone();
    let jh = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 512];
            let _ = stream.read(&mut buf);
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                png_srv.len()
            );
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.write_all(&png_srv);
        }
    });
    let got_http = decode_image_source(&format!("http://{addr}/test.png")).unwrap();
    assert_eq!(got_http, png);
    let _ = jh.join();
}
