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
    #[cfg(all(not(target_os = "macos"), any(feature = "cuda", feature = "cuda13")))]
    {
        Arc::new(rinfer_cuda::CudaBackend::new(0).unwrap())
    }
    #[cfg(not(any(target_os = "macos", feature = "cuda", feature = "cuda13")))]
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

#[test]
fn test_m5_whisper_audio_logmel_cpu_vs_metal_and_video_mrope() {
    use rinfer_models::AudioEncoder;
    use rinfer_vision::{
        compute_log_mel_spectrogram, decode_wav_mono_16k, encode_wav_pcm16, WhisperAudioConfig,
        WhisperAudioEncoder,
    };

    // 1. Synthesize 0.25s 440Hz sine wave at 16 kHz -> WAV roundtrip -> Log-Mel FFT spectrogram
    let n_samples = 4000usize;
    let samples: Vec<f32> = (0..n_samples)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16_000.0).sin() * 0.5)
        .collect();
    let wav = encode_wav_pcm16(&samples, 16_000);
    let decoded = decode_wav_mono_16k(&wav).unwrap();
    assert_eq!(decoded.len(), n_samples);

    let (mel, n_frames) = compute_log_mel_spectrogram(&decoded, 80);
    assert!(n_frames >= 20);
    assert_eq!(mel.len(), 80 * n_frames);
    // Find which mel bin has highest average energy across middle frames (should correspond to ~440Hz: bins ~6..12)
    let mut best_bin = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for m in 0..80 {
        let mut s = 0.0f32;
        for t in 2..(n_frames - 2) {
            s += mel[m * n_frames + t];
        }
        if s > best_val {
            best_val = s;
            best_bin = m;
        }
    }
    assert!(
        (4..=16).contains(&best_bin),
        "440Hz peak mel bin expected in 4..=16, got {best_bin}"
    );

    // 2. WhisperAudioEncoder CPU vs GPU parity
    let cpu = CpuBackend::new();
    let gpu = gpu_backend();
    let acfg = WhisperAudioConfig {
        num_mel_bins: 80,
        d_model: 32,
        encoder_layers: 2,
        encoder_attention_heads: 4,
        encoder_ffn_dim: 64,
        max_source_positions: 256,
        out_hidden_size: Some(48),
    };
    let a_cpu = WhisperAudioEncoder::from_synthetic(acfg.clone(), &cpu, DType::F32).unwrap();
    let a_gpu = WhisperAudioEncoder::from_synthetic(acfg, &*gpu, DType::F32).unwrap();
    let ec = a_cpu.encode_audio(&[wav.clone()], &cpu).unwrap();
    let eg = a_gpu.encode_audio(&[wav], &*gpu).unwrap();
    assert!(ec.num_frames >= 10);
    assert_eq!(ec.embeddings_f32.len(), eg.embeddings_f32.len());
    let max_ad = ec
        .embeddings_f32
        .iter()
        .zip(&eg.embeddings_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_ad < 5e-3, "WhisperAudioEncoder CPU vs GPU parity diff={max_ad}");

    // 3. Multi-frame video encoding (3 frames with temporal_patch_size=2 -> grid_t=2) + 3D M-RoPE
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
    let q_gpu = VisionModel::QwenVl(
        QwenVlVisionEncoder::from_synthetic(vcfg, &*gpu, DType::F32).unwrap(),
    );
    let frames = vec![make_test_png(56, 56), make_test_png(56, 56), make_test_png(56, 56)];
    let vc = q_cpu.encode_video_frames(&frames, &cpu).unwrap();
    let vg = q_gpu.encode_video_frames(&frames, &*gpu).unwrap();
    assert_eq!(vc.grid_thw[0][0], 2, "3 frames with tps=2 must yield grid_t=2");
    assert_eq!(vc.grid_thw, vg.grid_thw);
    let max_vd = vc
        .embeddings_f32
        .iter()
        .zip(&vg.embeddings_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_vd < 1e-4, "QwenVL multi-frame video CPU vs GPU parity diff={max_vd}");

    // Verify M-RoPE temporal coords advance across t=0 and t=1
    let [gt, gh, gw] = vc.grid_thw[0];
    let vis_toks = gt * (gh / 2) * (gw / 2);
    let mut prompt = vec![10u32];
    prompt.extend(std::iter::repeat_n(151655u32, vis_toks));
    prompt.push(11);
    let pos3d = build_mrope_positions(&prompt, 151655, &vc.grid_thw, 2);
    let n = prompt.len();
    assert_eq!(pos3d[1], 1); // t=0 visual frame (+ cur_pos=1)
    assert_eq!(pos3d[1 + (gh / 2) * (gw / 2)], 2); // t=1 visual frame!
    let _ = n;
}
