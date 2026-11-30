use half::f16;
use rinfer_core::{
    f32_to_e4m3, ComputeBackend, DType, DeviceId, KvCacheMode, QuantizedTensor, Result,
    RinferError, Shape, StepAttentionHints, Tensor,
};
use rinfer_engine::{
    make_backend, EngineConfig, EngineHandle, GenerateRequest, InferenceEngine, PromptInput,
    SamplingParams,
};
use std::sync::Arc;
use std::time::Instant;

const BENCH_PROMPT: &str = "Write a concise systems engineering overview of high-throughput LLM serving covering paged KV caches, continuous batching, speculative decoding, quantized tensor cores, and prefix caching:\n\n1. Memory Hierarchy\n";

fn upload_f16(b: &dyn ComputeBackend, data: &[f32], shape: &[usize]) -> Result<Tensor> {
    let sh = Shape::from_dims(shape);
    let f16s: Vec<f16> = data.iter().map(|&v| f16::from_f32(v)).collect();
    b.from_host_bytes(bytemuck::cast_slice(&f16s), sh, DType::F16)
}

fn time_op<F: FnMut() -> Result<()>>(
    b: &dyn ComputeBackend,
    warmup: usize,
    iters: usize,
    mut f: F,
) -> Result<(f64, f64)> {
    for _ in 0..warmup {
        b.begin_step()?;
        f()?;
        b.end_step_and_sync()?;
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        b.begin_step()?;
        f()?;
        b.end_step_and_sync()?;
    }
    let per_disp = t0.elapsed().as_secs_f64() * 1e6 / (iters.max(1) as f64);

    b.begin_step()?;
    for _ in 0..warmup {
        f()?;
    }
    b.end_step_and_sync()?;
    let t1 = Instant::now();
    b.begin_step()?;
    for _ in 0..iters {
        f()?;
    }
    b.end_step_and_sync()?;
    let steady = t1.elapsed().as_secs_f64() * 1e6 / (iters.max(1) as f64);
    Ok((per_disp, steady))
}

fn report_micro(name: &str, m: usize, n: usize, k: usize, weight_bytes: usize, timing: (f64, f64)) {
    let (us, gpu_us) = timing;
    let total_bytes = (m * k * 2 + weight_bytes + m * n * 2) as f64;
    let flops = (2.0 * m as f64 * n as f64 * k as f64) / 1e12;
    let sec = (us * 1e-6).max(1e-9);
    let gbps = (total_bytes / 1e9) / sec;
    let tflops = flops / sec;
    let gsec = (gpu_us * 1e-6).max(1e-9);
    let gpu_gbps = (total_bytes / 1e9) / gsec;
    let gpu_tflops = flops / gsec;
    println!(
        "{name:<15} | M={m:<3} N={n:<4} K={k:<4} | disp={us:8.2}us ({gbps:6.2}GB/s {tflops:6.3}TF) | gpu={gpu_us:8.2}us ({gpu_gbps:6.2}GB/s {gpu_tflops:6.3}TF)"
    );
}

fn run_micro(backend: Arc<dyn ComputeBackend>, warmup: usize, iters: usize) -> Result<()> {
    let b = backend.as_ref();
    let shapes = [(1024usize, 3072usize), (2560usize, 9728usize)];
    let ms = [1usize, 4usize, 64usize, 128usize];

    println!(
        "rinfer microbenchmark on {} ({}) (warmup={warmup}, iters={iters})",
        b.device_id(),
        b.name()
    );
    println!("{}", "-".repeat(104));

    for &(k, n) in &shapes {
        let nb_k = k / 256;
        let dense_w_vals: Vec<f32> = (0..n * k)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.02)
            .collect();
        let w_dense = upload_f16(b, &dense_w_vals, &[n, k])?;

        // Q4_K
        let q4k_len = n * nb_k * 144;
        let mut q4k_raw = vec![0u8; q4k_len];
        for (i, byte) in q4k_raw.iter_mut().enumerate() {
            *byte = ((i * 7 + 3) % 251) as u8;
        }
        for ni in 0..n {
            for bi in 0..nb_k {
                let off = (ni * nb_k + bi) * 144;
                q4k_raw[off..off + 2].copy_from_slice(&f16::from_f32(0.05).to_le_bytes());
                q4k_raw[off + 2..off + 4].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
            }
        }
        let w_q4k = QuantizedTensor::GgufQ4K {
            data: b
                .from_host_bytes(&q4k_raw, Shape::from_dims(&[q4k_len]), DType::U8)?
                .buffer,
            out_features: n,
            in_features: k,
        };

        // Q6_K
        let q6k_len = n * nb_k * 210;
        let mut q6k_raw = vec![0u8; q6k_len];
        for (i, byte) in q6k_raw.iter_mut().enumerate() {
            *byte = ((i * 11 + 5) % 251) as u8;
        }
        for ni in 0..n {
            for bi in 0..nb_k {
                let off = (ni * nb_k + bi) * 210 + 208;
                q6k_raw[off..off + 2].copy_from_slice(&f16::from_f32(0.03).to_le_bytes());
            }
        }
        let w_q6k = QuantizedTensor::GgufQ6K {
            data: b
                .from_host_bytes(&q6k_raw, Shape::from_dims(&[q6k_len]), DType::U8)?
                .buffer,
            out_features: n,
            in_features: k,
        };

        // MXFP4 & NVFP4
        let fp4_raw: Vec<u8> = (0..n * (k / 2)).map(|i| ((i * 13) & 0xFF) as u8).collect();
        let fp4_t = b.from_host_bytes(&fp4_raw, Shape::from_dims(&[n, k / 2]), DType::U8)?;
        let mx_sc: Vec<u8> = (0..n * (k / 32)).map(|i| 124 + (i % 6) as u8).collect();
        let w_mx = QuantizedTensor::MxFp4 {
            blocks: fp4_t.clone(),
            scales: b.from_host_bytes(&mx_sc, Shape::from_dims(&[n, k / 32]), DType::U8)?,
            out_features: n,
            in_features: k,
        };
        let valid_e4m3 = [0x34u8, 0x38, 0x3C, 0x40, 0x44];
        let nv_sc: Vec<u8> = (0..n * (k / 16))
            .map(|i| valid_e4m3[i % valid_e4m3.len()])
            .collect();
        let w_nv = QuantizedTensor::NvFp4 {
            qdata: fp4_t,
            block_scales: b.from_host_bytes(
                &nv_sc,
                Shape::from_dims(&[n, k / 16]),
                DType::F8E4M3,
            )?,
            tensor_scale: 0.125,
            out_features: n,
            in_features: k,
        };

        // AWQ INT4 & GPTQ INT4 (gs=64 for Marlin/CUDA TC compatibility)
        let gs = 64usize;
        let ng = k / gs;
        let n8 = n / 8;
        let k8 = k / 8;
        let awq_qw: Vec<u32> = (0..k * n8)
            .map(|i| (i as u32).wrapping_mul(2654435761))
            .collect();
        let qz: Vec<u32> = vec![0x8888_8888u32; ng * n8];
        let sc_f16: Vec<f16> = vec![f16::from_f32(0.02); ng * n];
        let w_awq = QuantizedTensor::AwqInt4 {
            qweight: b.from_host_bytes(
                bytemuck::cast_slice(&awq_qw),
                Shape::from_dims(&[k, n8]),
                DType::U32,
            )?,
            qzeros: b.from_host_bytes(
                bytemuck::cast_slice(&qz),
                Shape::from_dims(&[ng, n8]),
                DType::U32,
            )?,
            scales: b.from_host_bytes(
                bytemuck::cast_slice(&sc_f16),
                Shape::from_dims(&[ng, n]),
                DType::F16,
            )?,
            group_size: gs,
            out_features: n,
            in_features: k,
        };
        let gptq_qw: Vec<u32> = (0..k8 * n)
            .map(|i| (i as u32).wrapping_mul(2246822519))
            .collect();
        let w_gptq = QuantizedTensor::GptqInt4 {
            qweight: b.from_host_bytes(
                bytemuck::cast_slice(&gptq_qw),
                Shape::from_dims(&[k8, n]),
                DType::U32,
            )?,
            qzeros: b.from_host_bytes(
                bytemuck::cast_slice(&qz),
                Shape::from_dims(&[ng, n8]),
                DType::U32,
            )?,
            scales: b.from_host_bytes(
                bytemuck::cast_slice(&sc_f16),
                Shape::from_dims(&[ng, n]),
                DType::F16,
            )?,
            g_idx: None,
            group_size: gs,
            out_features: n,
            in_features: k,
        };

        // AffineInt4 (g64, F16)
        let aff_qw: Vec<u32> = (0..n * k8)
            .map(|i| (i as u32).wrapping_mul(2654435761))
            .collect();
        let aff_sc: Vec<f16> = vec![f16::from_f32(0.02); n * ng];
        let aff_bi: Vec<f16> = vec![f16::from_f32(-0.15); n * ng];
        let w_aff = QuantizedTensor::AffineInt4 {
            qweight: b.from_host_bytes(
                bytemuck::cast_slice(&aff_qw),
                Shape::from_dims(&[n, k8]),
                DType::U32,
            )?,
            scales: b.from_host_bytes(
                bytemuck::cast_slice(&aff_sc),
                Shape::from_dims(&[n, ng]),
                DType::F16,
            )?,
            biases: b.from_host_bytes(
                bytemuck::cast_slice(&aff_bi),
                Shape::from_dims(&[n, ng]),
                DType::F16,
            )?,
            group_size: gs,
            out_features: n,
            in_features: k,
        };

        // FP8 per-channel, block [128,128], W8A8
        let fp8_raw: Vec<u8> = (0..n * k)
            .map(|i| f32_to_e4m3(((i % 15) as f32 - 7.0) * 0.25))
            .collect();
        let fp8_t = b.from_host_bytes(&fp8_raw, Shape::from_dims(&[n, k]), DType::F8E4M3)?;
        let sc_pc = vec![f16::from_f32(0.03); n];
        let sc_pc_t = b.from_host_bytes(
            bytemuck::cast_slice(&sc_pc),
            Shape::from_dims(&[n]),
            DType::F16,
        )?;
        let w_fp8_pc = QuantizedTensor::Fp8E4M3 {
            weight: fp8_t.clone(),
            scale_inv: sc_pc_t.clone(),
            block_size: [0, 0],
            out_features: n,
            in_features: k,
        };
        let br = n.div_ceil(128);
        let bc = k.div_ceil(128);
        let sc_2d = vec![f16::from_f32(0.03); br * bc];
        let sc_2d_t = b.from_host_bytes(
            bytemuck::cast_slice(&sc_2d),
            Shape::from_dims(&[br, bc]),
            DType::F16,
        )?;
        let w_fp8_blk = QuantizedTensor::Fp8E4M3 {
            weight: fp8_t.clone(),
            scale_inv: sc_2d_t,
            block_size: [128, 128],
            out_features: n,
            in_features: k,
        };

        for &m in &ms {
            let a_vals: Vec<f32> = (0..m * k)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
                .collect();
            let a = upload_f16(b, &a_vals, &[m, k])?;
            let mut out = b.alloc_zeros(Shape::from_dims(&[m, n]), DType::F16)?;

            let t_dense = time_op(b, warmup, iters, || b.matmul(&a, &w_dense, &mut out))?;
            report_micro("F16_Dense", m, n, k, w_dense.size_bytes(), t_dense);

            let t_q4k = time_op(b, warmup, iters, || b.quant_matmul(&a, &w_q4k, &mut out))?;
            report_micro("Q4_K", m, n, k, w_q4k.size_bytes(), t_q4k);

            let t_q6k = time_op(b, warmup, iters, || b.quant_matmul(&a, &w_q6k, &mut out))?;
            report_micro("Q6_K", m, n, k, w_q6k.size_bytes(), t_q6k);

            let t_mx = time_op(b, warmup, iters, || b.quant_matmul(&a, &w_mx, &mut out))?;
            report_micro("MXFP4", m, n, k, w_mx.size_bytes(), t_mx);

            let t_nv = time_op(b, warmup, iters, || b.quant_matmul(&a, &w_nv, &mut out))?;
            report_micro("NVFP4", m, n, k, w_nv.size_bytes(), t_nv);

            let t_awq = time_op(b, warmup, iters, || b.quant_matmul(&a, &w_awq, &mut out))?;
            report_micro("AWQ_INT4", m, n, k, w_awq.size_bytes(), t_awq);

            let t_gptq = time_op(b, warmup, iters, || b.quant_matmul(&a, &w_gptq, &mut out))?;
            report_micro("GPTQ_INT4", m, n, k, w_gptq.size_bytes(), t_gptq);

            let t_aff = time_op(b, warmup, iters, || b.quant_matmul(&a, &w_aff, &mut out))?;
            report_micro("Affine4_g64", m, n, k, w_aff.size_bytes(), t_aff);

            let t_fp8_pc = time_op(b, warmup, iters, || {
                b.quant_matmul(&a, &w_fp8_pc, &mut out)
            })?;
            report_micro("FP8_per_ch", m, n, k, w_fp8_pc.size_bytes(), t_fp8_pc);

            let t_fp8_blk = time_op(b, warmup, iters, || {
                b.quant_matmul(&a, &w_fp8_blk, &mut out)
            })?;
            report_micro("FP8_blk128", m, n, k, w_fp8_blk.size_bytes(), t_fp8_blk);

            let a_fp8_bytes: Vec<u8> = (0..m * k)
                .map(|i| f32_to_e4m3(((i % 13) as f32 - 6.0) * 0.2))
                .collect();
            let a_fp8 = b.from_host_bytes(&a_fp8_bytes, Shape::from_dims(&[m, k]), DType::F8E4M3)?;
            let a_sc = vec![0.05f32; m];
            let a_sc_t = b.from_host_bytes(
                bytemuck::cast_slice(&a_sc),
                Shape::from_dims(&[m]),
                DType::F32,
            )?;
            let t_w8a8 = time_op(b, warmup, iters, || {
                b.matmul_fp8_w8a8(&a_fp8, &a_sc_t, &fp8_t, &sc_pc_t, [0, 0], &mut out)
            })?;
            report_micro("W8A8_FP8", m, n, k, fp8_t.size_bytes(), t_w8a8);
        }
        println!("{}", "-".repeat(104));
    }

    // Attention microbenchmark: PagedAttn decode (v1/v2) + Flash prefill
    let num_q_heads = 32usize;
    let num_kv_heads = 8usize;
    let head_dim = 128usize;
    let block_size = 16usize;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    for (label, batch, ctx_len, is_prefill) in [
        ("PagedAttn_v1_B1", 1usize, 256usize, false),
        ("PagedAttn_v1_B4", 4usize, 256usize, false),
        ("PagedAttn_v2_B1", 1usize, 1024usize, false),
        ("FlashPrefill512", 1usize, 512usize, true),
    ] {
        let blocks_per_seq = ctx_len.div_ceil(block_size);
        let num_blocks = batch * blocks_per_seq;
        let kv_len = num_blocks * num_kv_heads * block_size * head_dim;
        let kc = b.alloc_zeros(
            Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]),
            DType::F16,
        )?;
        let vc = b.alloc_zeros(
            Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]),
            DType::F16,
        )?;
        let bt_vals: Vec<i32> = (0..(batch * blocks_per_seq) as i32).collect();
        let bt = b.from_host_bytes(
            bytemuck::cast_slice(&bt_vals),
            Shape::from_dims(&[batch, blocks_per_seq]),
            DType::I32,
        )?;
        let q_rows = if is_prefill { ctx_len } else { batch };
        let q = b.alloc_zeros(
            Shape::from_dims(&[q_rows, num_q_heads, head_dim]),
            DType::F16,
        )?;
        let mut out = b.alloc_zeros(
            Shape::from_dims(&[q_rows, num_q_heads, head_dim]),
            DType::F16,
        )?;

        if is_prefill {
            let qs = b.from_host_bytes(
                bytemuck::cast_slice(&[0i32, ctx_len as i32]),
                Shape::from_dims(&[2]),
                DType::I32,
            )?;
            let sl = b.from_host_bytes(
                bytemuck::cast_slice(&[ctx_len as i32]),
                Shape::from_dims(&[1]),
                DType::I32,
            )?;
            let (disp, steady) = time_op(b, warmup, iters, || {
                b.set_step_attention_hints(StepAttentionHints {
                    decode_max_ctx: None,
                    prefill_max_q_len: Some(ctx_len),
                    prefill_num_seqs: Some(1),
                });
                b.paged_attention_prefill(
                    &q, &kc, &vc, &bt, &qs, &sl, scale, None, None, None, &mut out,
                )
            })?;
            let bytes = (q_rows * num_q_heads * head_dim * 4 + kv_len * 4) as f64;
            println!(
                "{label:<15} | ctx={ctx_len:<4} B={batch:<2} | disp={disp:8.2}us ({:6.2}GB/s) | gpu={steady:8.2}us ({:6.2}GB/s)",
                (bytes / 1e9) / (disp * 1e-6).max(1e-9),
                (bytes / 1e9) / (steady * 1e-6).max(1e-9),
            );
        } else {
            let ctxs = vec![ctx_len as i32; batch];
            let cl = b.from_host_bytes(
                bytemuck::cast_slice(&ctxs),
                Shape::from_dims(&[batch]),
                DType::I32,
            )?;
            let (disp, steady) = time_op(b, warmup, iters, || {
                b.set_step_attention_hints(StepAttentionHints {
                    decode_max_ctx: Some(ctx_len),
                    prefill_max_q_len: None,
                    prefill_num_seqs: None,
                });
                b.paged_attention_decode(
                    &q, &kc, &vc, &bt, &cl, scale, None, None, None, &mut out,
                )
            })?;
            let bytes = (kv_len * 4 + q_rows * num_q_heads * head_dim * 4) as f64;
            println!(
                "{label:<15} | ctx={ctx_len:<4} B={batch:<2} | disp={disp:8.2}us ({:6.2}GB/s) | gpu={steady:8.2}us ({:6.2}GB/s)",
                (bytes / 1e9) / (disp * 1e-6).max(1e-9),
                (bytes / 1e9) / (steady * 1e-6).max(1e-9),
            );
        }
    }

    // GPU Radix Sampling benchmark
    let sb = 4usize;
    let sv = 151936usize;
    let logits = b.alloc_zeros(Shape::from_dims(&[sb, sv]), DType::F32)?;
    let temps = b.from_host_bytes(
        bytemuck::cast_slice(&vec![0.8f32; sb]),
        Shape::from_dims(&[sb]),
        DType::F32,
    )?;
    let top_ks = b.from_host_bytes(
        bytemuck::cast_slice(&vec![64u32; sb]),
        Shape::from_dims(&[sb]),
        DType::U32,
    )?;
    let top_ps = b.from_host_bytes(
        bytemuck::cast_slice(&vec![0.95f32; sb]),
        Shape::from_dims(&[sb]),
        DType::F32,
    )?;
    let min_ps = b.from_host_bytes(
        bytemuck::cast_slice(&vec![0.05f32; sb]),
        Shape::from_dims(&[sb]),
        DType::F32,
    )?;
    let seeds = b.from_host_bytes(
        bytemuck::cast_slice(&vec![42u64; sb]),
        Shape::from_dims(&[sb]),
        DType::I64,
    )?;
    let mut tok_out = b.alloc_zeros(Shape::from_dims(&[sb]), DType::U32)?;
    let (s_disp, s_gpu) = time_op(b, warmup, iters, || {
        b.sample_logits(
            &logits,
            &temps,
            &top_ks,
            &top_ps,
            &min_ps,
            &seeds,
            &mut tok_out,
        )
    })?;
    println!(
        "{:<15} | B={sb:<4} V={sv:<6} | disp={s_disp:8.2}us | gpu={s_gpu:8.2}us",
        "SampleLogits"
    );

    Ok(())
}

fn median(vals: &[f64]) -> f64 {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

async fn run_one_workload(
    handle: &EngineHandle,
    prompt_ids: &[u32],
    batch: usize,
    gen_len: usize,
) -> Result<(f64, f64, f64, f64, Vec<u32>)> {
    let t0 = Instant::now();
    let mut tasks = Vec::with_capacity(batch);
    for _ in 0..batch {
        let h = handle.clone();
        let pids = prompt_ids.to_vec();
        tasks.push(tokio::spawn(async move {
            let mut rx = h.submit(GenerateRequest {
                prompt: PromptInput::Tokens(pids),
                sampling: SamplingParams {
                    temperature: 0.0,
                    max_tokens: gen_len,
                    stop_token_ids: Vec::new(),
                    ..Default::default()
                },
                ..Default::default()
            })?;
            let mut first_s: Option<f64> = None;
            let mut toks = Vec::with_capacity(gen_len);
            while let Some(d) = rx.recv().await {
                if let Some(tid) = d.token_id {
                    if first_s.is_none() {
                        first_s = Some(t0.elapsed().as_secs_f64());
                    }
                    toks.push(tid);
                }
            }
            Ok::<(f64, Vec<u32>), RinferError>((first_s.unwrap_or(0.0), toks))
        }));
    }
    let mut max_first = 0.0f64;
    let mut first_toks = Vec::new();
    let mut total_gen = 0usize;
    for (idx, task) in tasks.into_iter().enumerate() {
        let (fs, toks) = task
            .await
            .map_err(|e| RinferError::BackendError(format!("bench join: {e}")))??;
        if fs > max_first {
            max_first = fs;
        }
        total_gen += toks.len();
        if idx == 0 {
            first_toks = toks;
        }
    }
    let total_s = t0.elapsed().as_secs_f64();
    let decode_s = (total_s - max_first).max(1e-6);
    let decode_toks = total_gen.saturating_sub(batch) as f64;
    let ttft_ms = max_first * 1000.0;
    let prefill_tps = (prompt_ids.len() * batch) as f64 / max_first.max(1e-6);
    let decode_tps = if decode_toks > 0.0 {
        decode_toks / decode_s
    } else {
        total_gen as f64 / total_s.max(1e-6)
    };
    let e2e_tps = total_gen as f64 / total_s.max(1e-6);
    Ok((ttft_ms, prefill_tps, decode_tps, e2e_tps, first_toks))
}

async fn run_e2e(
    model: &str,
    device: DeviceId,
    kv_dtype: DType,
    kv_cache_mode: KvCacheMode,
    max_kv_blocks: Option<usize>,
    trials: usize,
    warmup: usize,
    download: bool,
) -> Result<()> {
    let cfg = EngineConfig {
        model: model.to_string(),
        device,
        kv_dtype,
        kv_cache_mode,
        max_kv_blocks,
        enable_prefix_cache: false,
        auto_download: download,
        ..Default::default()
    };

    let t_load = Instant::now();
    let engine = InferenceEngine::load(cfg)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let kv_label = match kv_cache_mode {
        KvCacheMode::TurboQuant3 => "tq3".to_string(),
        KvCacheMode::Standard => kv_dtype.to_string(),
    };
    println!("Loaded '{model}' on {device} (kv={kv_label}) in {load_ms:.1} ms");

    let prompt_ids: Vec<u32> = engine
        .handle
        .tokenizer
        .as_ref()
        .and_then(|t| t.encode(BENCH_PROMPT, false).ok())
        .filter(|ids| !ids.is_empty())
        .unwrap_or_else(|| vec![198u32; 128]);

    let workloads = [
        ("W1_1x_32to64", 1usize, 32usize, 64usize),
        ("W2_1x_128to128", 1usize, 128usize, 128usize),
        ("W3_4x_128to64", 4usize, 128usize, 64usize),
    ];

    for (name, batch, p_len, g_len) in workloads {
        let pids: Vec<u32> = prompt_ids.iter().copied().cycle().take(p_len).collect();
        for _ in 0..warmup {
            let _ = run_one_workload(&engine.handle, &pids, batch, g_len).await?;
        }
        let mut ttfts = Vec::with_capacity(trials);
        let mut pf_tpss = Vec::with_capacity(trials);
        let mut dec_tpss = Vec::with_capacity(trials);
        let mut e2e_tpss = Vec::with_capacity(trials);
        let mut sample_toks = Vec::new();
        for _ in 0..trials.max(1) {
            let (ttft, pf, dec, e2e, toks) =
                run_one_workload(&engine.handle, &pids, batch, g_len).await?;
            ttfts.push(ttft);
            pf_tpss.push(pf);
            dec_tpss.push(dec);
            e2e_tpss.push(e2e);
            if sample_toks.is_empty() {
                sample_toks = toks;
            }
        }
        println!(
            "{name:<15} | TTFT={:6.2} ms | Prefill={:7.2} tok/s | Decode={:7.2} tok/s | E2E={:7.2} tok/s | toks[0..12]={:?}",
            median(&ttfts),
            median(&pf_tpss),
            median(&dec_tpss),
            median(&e2e_tpss),
            &sample_toks[..sample_toks.len().min(12)]
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub async fn cmd_bench(
    mode: &str,
    model: Option<String>,
    device: DeviceId,
    kv_dtype: DType,
    kv_cache_mode: KvCacheMode,
    max_kv_blocks: Option<usize>,
    trials: usize,
    warmup: usize,
    micro_warmup: usize,
    micro_iters: usize,
    download: bool,
) -> Result<()> {
    let run_m = matches!(mode.to_ascii_lowercase().as_str(), "micro" | "all");
    let run_e = matches!(mode.to_ascii_lowercase().as_str(), "e2e" | "all");
    if !run_m && !run_e {
        return Err(RinferError::InvalidArgument(format!(
            "unknown --mode '{mode}' (expected micro|e2e|all)"
        )));
    }
    if run_m {
        let backend = make_backend(device)?;
        run_micro(backend, micro_warmup, micro_iters)?;
    }
    if run_e {
        let m = model.ok_or_else(|| {
            RinferError::InvalidArgument("--model <PATH> is required for --mode e2e|all".into())
        })?;
        run_e2e(
            &m,
            device,
            kv_dtype,
            kv_cache_mode,
            max_kv_blocks,
            trials,
            warmup,
            download,
        )
        .await?;
    }
    Ok(())
}
