use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=shaders/");
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest_dir.join("shaders");

    let shaders = [
        "gemm.metal",
        "gemv.metal",
        "quant_gemv.metal",
        "quant_gemm.metal",
        "paged_attention.metal",
        "elementwise.metal",
    ];

    let mut air_files = Vec::new();
    for s in &shaders {
        let src = shader_dir.join(s);
        println!("cargo:rerun-if-changed={}", src.display());
        let air = out_dir.join(format!("{s}.air"));
        let status = Command::new("xcrun")
            .args([
                "-sdk",
                "macosx",
                "metal",
                "-std=metal3.1",
                "-O3",
                "-ffast-math",
                "-I",
                shader_dir.to_str().unwrap(),
                "-c",
                src.to_str().unwrap(),
                "-o",
                air.to_str().unwrap(),
            ])
            .status()
            .expect("failed to invoke xcrun metal");
        if !status.success() {
            panic!("Metal shader compilation failed for {s}");
        }
        air_files.push(air);
    }

    let metallib = out_dir.join("rinfer.metallib");
    let mut cmd = Command::new("xcrun");
    cmd.args(["-sdk", "macosx", "metallib"]);
    for air in &air_files {
        cmd.arg(air);
    }
    cmd.args(["-o", metallib.to_str().unwrap()]);
    let status = cmd.status().expect("failed to invoke xcrun metallib");
    if !status.success() {
        panic!("metallib linking failed");
    }
}
