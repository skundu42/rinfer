use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=kernels/");
    println!("cargo::rustc-check-cfg=cfg(rinfer_cuda_nvrtc_only)");

    let cuda_enabled = env::var_os("CARGO_FEATURE_CUDA_RUNTIME").is_some();
    if !cuda_enabled {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let kdir = manifest_dir.join("kernels");

    let has_nvcc = Command::new("nvcc")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);

    if !has_nvcc {
        println!("cargo:rustc-cfg=rinfer_cuda_nvrtc_only");
        return;
    }

    let arch = env::var("RINFER_CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_string());
    let arch_flag = format!("-arch={arch}");

    for cu in ["gemv_quant.cu", "paged_attention.cu", "elementwise.cu", "inkling2.cu"] {
        let src = kdir.join(cu);
        println!("cargo:rerun-if-changed={}", src.display());
        let ptx = out_dir.join(format!("{cu}.ptx"));
        let status = Command::new("nvcc")
            .args([
                "--ptx",
                "-O3",
                "-std=c++17",
                "--use_fast_math",
                arch_flag.as_str(),
                "-I",
                kdir.to_str().unwrap(),
                src.to_str().unwrap(),
                "-o",
                ptx.to_str().unwrap(),
            ])
            .status()
            .expect("failed to execute nvcc");
        if !status.success() {
            panic!("nvcc failed compiling {cu}");
        }
    }
}
