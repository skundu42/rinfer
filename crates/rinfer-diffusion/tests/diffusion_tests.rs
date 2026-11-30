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
