use rinfer_core::{ComputeBackend, DType};
use rinfer_cpu::CpuBackend;
use rinfer_diffusion::{
    DdimScheduler, DiffusionEngine, DpmSolverMultistepScheduler, EulerDiscreteScheduler,
    FlowMatchEulerDiscreteScheduler, SchedulerKind,
};
use rinfer_metal::MetalBackend;
use rinfer_models::{DiffusionPipeline, ImageGenRequest};
use std::sync::Arc;

#[test]
fn test_diffusion_schedulers() {
    let mut lat = vec![1.0f32; 8];
    let fm = FlowMatchEulerDiscreteScheduler::new(4, 1.0);
    fm.step(&vec![0.5; 8], 0, &mut lat);
    assert!(lat.iter().all(|v| v.is_finite()));

    let eu = EulerDiscreteScheduler::new(4);
    let _ = eu.scale_model_input(&lat, 0);
    eu.step(&vec![0.1; 8], 0, &mut lat);

    let dd = DdimScheduler::new(4);
    dd.step(&vec![0.1; 8], 0, &mut lat);

    let mut dpm = DpmSolverMultistepScheduler::new(4);
    dpm.step(&vec![0.1; 8], 0, &mut lat);
    dpm.step(&vec![0.1; 8], 1, &mut lat);
}

#[test]
fn test_flux_and_sd_end_to_end_cpu_vs_metal_png() {
    let cpu: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
    let mtl: Arc<dyn ComputeBackend> = Arc::new(MetalBackend::new(0).unwrap());

    let req = ImageGenRequest {
        prompt: "a futuristic rustacean robot in neon Tokyo".into(),
        negative_prompt: Some("blurry".into()),
        width: 16,
        height: 16,
        steps: 3,
        guidance_scale: 3.5,
        seed: Some(42),
        n: 1,
    };

    // FLUX.1 MMDiT + FlowMatch + 16ch VAE on CPU and Metal
    let flux_cpu = DiffusionEngine::new_synthetic_flux(Arc::clone(&cpu), DType::F32).unwrap();
    let flux_mtl = DiffusionEngine::new_synthetic_flux(Arc::clone(&mtl), DType::F32).unwrap();
    let img_c = flux_cpu.generate(&req).unwrap();
    let img_m = flux_mtl.generate(&req).unwrap();
    assert_eq!(img_c.len(), 1);
    assert_eq!(img_m.len(), 1);
    let dec_c = image::load_from_memory(&img_c[0].png_bytes).unwrap();
    let dec_m = image::load_from_memory(&img_m[0].png_bytes).unwrap();
    assert_eq!((dec_c.width(), dec_c.height()), (16, 16));
    assert_eq!((dec_m.width(), dec_m.height()), (16, 16));

    // SDXL/SD1.5 UNet + EulerDiscrete + CFG + 4ch VAE on Metal
    let sd_mtl =
        DiffusionEngine::new_synthetic_sd(Arc::clone(&mtl), DType::F32, SchedulerKind::EulerDiscrete)
            .unwrap();
    let sd_out = sd_mtl.generate(&req).unwrap();
    let dec_sd = image::load_from_memory(&sd_out[0].png_bytes).unwrap();
    assert_eq!((dec_sd.width(), dec_sd.height()), (16, 16));
}

fn write_test_safetensors(path: &std::path::Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
    let mut header = serde_json::Map::new();
    let mut raw = Vec::new();
    for (name, shape, data) in tensors {
        let byte_start = raw.len();
        raw.extend_from_slice(bytemuck::cast_slice(data));
        let byte_end = raw.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [byte_start, byte_end],
            }),
        );
    }
    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + raw.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&raw);
    std::fs::write(path, out).unwrap();
}

#[test]
fn test_diffusers_safetensors_dir_load_and_generate() {
    let tmp = std::env::temp_dir().join(format!("rinfer_diff_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    for sub in ["vae", "unet", "text_encoder", "scheduler"] {
        std::fs::create_dir_all(tmp.join(sub)).unwrap();
    }
    std::fs::write(
        tmp.join("model_index.json"),
        r#"{"_class_name":"StableDiffusionPipeline"}"#,
    )
    .unwrap();
    std::fs::write(
        tmp.join("scheduler/scheduler_config.json"),
        r#"{"_class_name":"EulerDiscreteScheduler"}"#,
    )
    .unwrap();
    std::fs::write(
        tmp.join("vae/config.json"),
        r#"{"latent_channels":4,"block_out_channels":[16,32],"layers_per_block":1,"norm_num_groups":8,"scaling_factor":0.18215}"#,
    )
    .unwrap();
    std::fs::write(
        tmp.join("unet/config.json"),
        r#"{"in_channels":4,"block_out_channels":[32],"cross_attention_dim":32,"num_attention_heads":4,"norm_num_groups":8}"#,
    )
    .unwrap();

    // Populate complete VAE decoder tensors matching block_out_channels=[16,32] (rev=[32,16])
    let mut vae_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("decoder.conv_in.weight".into(), vec![32, 4, 3, 3], vec![0.01; 32 * 4 * 9]),
        ("decoder.conv_in.bias".into(), vec![32], vec![0.0; 32]),
        ("decoder.conv_norm_out.weight".into(), vec![16], vec![1.0; 16]),
        ("decoder.conv_norm_out.bias".into(), vec![16], vec![0.0; 16]),
        ("decoder.conv_out.weight".into(), vec![3, 16, 3, 3], vec![0.01; 3 * 16 * 9]),
        ("decoder.conv_out.bias".into(), vec![3], vec![0.0; 3]),
    ];
    let add_res = |dst: &mut Vec<(String, Vec<usize>, Vec<f32>)>, p: String, cin: usize, cout: usize| {
        dst.push((format!("{p}.norm1.weight"), vec![cin], vec![1.0; cin]));
        dst.push((format!("{p}.norm1.bias"), vec![cin], vec![0.0; cin]));
        dst.push((format!("{p}.conv1.weight"), vec![cout, cin, 3, 3], vec![0.01; cout * cin * 9]));
        dst.push((format!("{p}.conv1.bias"), vec![cout], vec![0.0; cout]));
        dst.push((format!("{p}.norm2.weight"), vec![cout], vec![1.0; cout]));
        dst.push((format!("{p}.norm2.bias"), vec![cout], vec![0.0; cout]));
        dst.push((format!("{p}.conv2.weight"), vec![cout, cout, 3, 3], vec![0.01; cout * cout * 9]));
        dst.push((format!("{p}.conv2.bias"), vec![cout], vec![0.0; cout]));
        if cin != cout {
            dst.push((format!("{p}.conv_shortcut.weight"), vec![cout, cin, 1, 1], vec![0.01; cout * cin]));
            dst.push((format!("{p}.conv_shortcut.bias"), vec![cout], vec![0.0; cout]));
        }
    };
    add_res(&mut vae_tensors, "decoder.mid_block.resnets.0".into(), 32, 32);
    add_res(&mut vae_tensors, "decoder.mid_block.resnets.1".into(), 32, 32);
    add_res(&mut vae_tensors, "decoder.up_blocks.0.resnets.0".into(), 32, 32);
    add_res(&mut vae_tensors, "decoder.up_blocks.0.resnets.1".into(), 32, 32);
    vae_tensors.push(("decoder.up_blocks.0.upsamplers.0.conv.weight".into(), vec![32, 32, 3, 3], vec![0.01; 32 * 32 * 9]));
    vae_tensors.push(("decoder.up_blocks.0.upsamplers.0.conv.bias".into(), vec![32], vec![0.0; 32]));
    add_res(&mut vae_tensors, "decoder.up_blocks.1.resnets.0".into(), 32, 16);
    add_res(&mut vae_tensors, "decoder.up_blocks.1.resnets.1".into(), 16, 16);
    write_test_safetensors(&tmp.join("vae/diffusion_pytorch_model.safetensors"), &vae_tensors);

    write_test_safetensors(
        &tmp.join("unet/diffusion_pytorch_model.safetensors"),
        &[
            ("conv_in.weight".into(), vec![32, 4, 3, 3], vec![0.02; 32 * 4 * 9]),
            ("conv_in.bias".into(), vec![32], vec![0.0; 32]),
            ("conv_out.weight".into(), vec![4, 32, 3, 3], vec![0.02; 4 * 32 * 9]),
            ("conv_out.bias".into(), vec![4], vec![0.0; 4]),
        ],
    );
    write_test_safetensors(
        &tmp.join("text_encoder/model.safetensors"),
        &[
            ("text_model.embeddings.token_embedding.weight".into(), vec![128, 32], vec![0.03; 128 * 32]),
            ("text_projection.weight".into(), vec![32, 32], vec![0.02; 32 * 32]),
        ],
    );

    let cpu: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
    let eng = DiffusionEngine::load_from_dir(&tmp, cpu, false).unwrap();
    let out = eng
        .generate(&ImageGenRequest {
            prompt: "diffusers test".into(),
            negative_prompt: None,
            width: 16,
            height: 16,
            steps: 2,
            guidance_scale: 1.0,
            seed: Some(7),
            n: 1,
        })
        .unwrap();
    let img = image::load_from_memory(&out[0].png_bytes).unwrap();
    assert_eq!((img.width(), img.height()), (16, 16));
    let _ = std::fs::remove_dir_all(&tmp);
}
