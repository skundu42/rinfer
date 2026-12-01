#[cfg(feature = "cuda-runtime")]
mod cuda_parity {
    use half::{bf16, f16};
    use rinfer_core::{
        f32_to_e4m3, read_f32_elem, ComputeBackend, Conv2dParams, DType, QuantizedTensor,
        RopeConfig, RopeScaling, RopeStyle, Shape, Tensor,
    };
    use rinfer_cpu::CpuBackend;
    use rinfer_cuda::CudaBackend;

    fn max_abs_diff(cpu: &CpuBackend, gpu: &CudaBackend, ct: &Tensor, gt: &Tensor) -> f32 {
        let cb = cpu.copy_to_host(ct).unwrap();
        let gb = gpu.copy_to_host(gt).unwrap();
        assert_eq!(ct.numel(), gt.numel());
        let mut max_d = 0.0f32;
        for i in 0..ct.numel() {
            let cv = read_f32_elem(&cb, i, ct.dtype);
            let gv = read_f32_elem(&gb, i, gt.dtype);
            let d = (cv - gv).abs();
            if d > max_d {
                max_d = d;
            }
        }
        max_d
    }

    fn upload_f32_as(b: &dyn ComputeBackend, data: &[f32], shape: &[usize], dt: DType) -> Tensor {
        let sh = Shape::from_dims(shape);
        let f32_t = b
            .from_host_bytes(bytemuck::cast_slice(data), sh, DType::F32)
            .unwrap();
        if dt == DType::F32 {
            return f32_t;
        }
        let mut out = b.alloc_zeros(sh, dt).unwrap();
        b.cast_dtype(&f32_t, &mut out).unwrap();
        out
    }

    #[test]
    fn parity_gemv_and_gemm_f32_f16_bf16() {
        let cpu = CpuBackend::new();
        let gpu = CudaBackend::new(0).unwrap();

        for dt in [DType::F32, DType::F16, DType::BF16] {
            for (m, k, n) in [
                (1usize, 64usize, 32usize),
                (1, 512, 64),
                (1, 2048, 64),
                (1, 512, 4608),
                (4, 64, 32),
                (4, 512, 64),
                (4, 512, 4608),
                (8, 64, 48),
                (17, 64, 48),
                (64, 512, 64),
            ] {
                let amp = if k >= 512 { 0.03f32 } else { 0.1f32 };
                let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * amp).collect();
                let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32 - 5.0) * amp).collect();

                let ca = upload_f32_as(&cpu, &a_data, &[m, k], dt);
                let cb = upload_f32_as(&cpu, &b_data, &[n, k], dt);
                let mut co = cpu.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                cpu.matmul(&ca, &cb, &mut co).unwrap();

                let ga = upload_f32_as(&gpu, &a_data, &[m, k], dt);
                let gb = upload_f32_as(&gpu, &b_data, &[n, k], dt);
                let mut go = gpu.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                gpu.matmul(&ga, &gb, &mut go).unwrap();

                let diff = max_abs_diff(&cpu, &gpu, &co, &go);
                let tol = if dt == DType::F32 { 1e-4 } else { 5e-2 };
                assert!(diff < tol, "CUDA dt={dt} m={m} k={k} n={n} diff={diff}");
            }
        }
    }

    #[test]
    fn parity_quantized_matmuls() {
        let cpu = CpuBackend::new();
        let gpu = CudaBackend::new(0).unwrap();
        let m = 2usize;
        let k = 256usize;
        let n = 8usize;
        let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let ca = upload_f32_as(&cpu, &a_data, &[m, k], DType::F32);
        let ga = upload_f32_as(&gpu, &a_data, &[m, k], DType::F32);
        let mut co = cpu.alloc_zeros(Shape::from_dims(&[m, n]), DType::F32).unwrap();
        let mut go = gpu.alloc_zeros(Shape::from_dims(&[m, n]), DType::F32).unwrap();

        // Q4_0
        let mut q4_bytes = Vec::new();
        for ni in 0..n {
            for bi in 0..(k / 32) {
                q4_bytes.extend_from_slice(&f16::from_f32(0.25).to_le_bytes());
                for l in 0..16 {
                    let q0 = ((ni + bi + l) % 15) as u8;
                    let q1 = ((ni * 3 + l) % 15) as u8;
                    q4_bytes.push(q0 | (q1 << 4));
                }
            }
        }
        let c_q4 = cpu
            .from_host_bytes(&q4_bytes, Shape::from_dims(&[q4_bytes.len()]), DType::U8)
            .unwrap();
        let g_q4 = gpu
            .from_host_bytes(&q4_bytes, Shape::from_dims(&[q4_bytes.len()]), DType::U8)
            .unwrap();
        cpu.quant_matmul(
            &ca,
            &QuantizedTensor::GgufQ4_0 {
                data: c_q4.buffer,
                out_features: n,
                in_features: k,
            },
            &mut co,
        )
        .unwrap();
        gpu.quant_matmul(
            &ga,
            &QuantizedTensor::GgufQ4_0 {
                data: g_q4.buffer,
                out_features: n,
                in_features: k,
            },
            &mut go,
        )
        .unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &co, &go) < 1e-3);

        // Q4_K
        let mut q4k_bytes = Vec::new();
        for ni in 0..n {
            q4k_bytes.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
            q4k_bytes.extend_from_slice(&f16::from_f32(0.1).to_le_bytes());
            for j in 0..12 {
                q4k_bytes.push(((ni + j) % 60) as u8);
            }
            for j in 0..128 {
                q4k_bytes.push(((ni * 5 + j) % 255) as u8);
            }
        }
        let c_q4k = cpu
            .from_host_bytes(&q4k_bytes, Shape::from_dims(&[q4k_bytes.len()]), DType::U8)
            .unwrap();
        let g_q4k = gpu
            .from_host_bytes(&q4k_bytes, Shape::from_dims(&[q4k_bytes.len()]), DType::U8)
            .unwrap();
        cpu.quant_matmul(
            &ca,
            &QuantizedTensor::GgufQ4K {
                data: c_q4k.buffer,
                out_features: n,
                in_features: k,
            },
            &mut co,
        )
        .unwrap();
        gpu.quant_matmul(
            &ga,
            &QuantizedTensor::GgufQ4K {
                data: g_q4k.buffer,
                out_features: n,
                in_features: k,
            },
            &mut go,
        )
        .unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &co, &go) < 1e-2);

        // Q8_0
        let mut q8_bytes = Vec::new();
        for ni in 0..n {
            for bi in 0..(k / 32) {
                q8_bytes.extend_from_slice(&f16::from_f32(0.125).to_le_bytes());
                for l in 0..32 {
                    let v = (((ni * 7 + bi * 3 + l) % 31) as i8) - 15;
                    q8_bytes.push(v as u8);
                }
            }
        }
        let c_q8 = cpu
            .from_host_bytes(&q8_bytes, Shape::from_dims(&[q8_bytes.len()]), DType::U8)
            .unwrap();
        let g_q8 = gpu
            .from_host_bytes(&q8_bytes, Shape::from_dims(&[q8_bytes.len()]), DType::U8)
            .unwrap();
        cpu.quant_matmul(
            &ca,
            &QuantizedTensor::GgufQ8_0 {
                data: c_q8.buffer,
                out_features: n,
                in_features: k,
            },
            &mut co,
        )
        .unwrap();
        gpu.quant_matmul(
            &ga,
            &QuantizedTensor::GgufQ8_0 {
                data: g_q8.buffer,
                out_features: n,
                in_features: k,
            },
            &mut go,
        )
        .unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &co, &go) < 1e-3);

        // AWQ INT4
        let gs = 64usize;
        let ng = k / gs;
        let n8 = n / 8;
        let qw_awq: Vec<u32> = (0..k * n8).map(|i| 0x1357_2468u32.wrapping_add(i as u32)).collect();
        let qz_awq: Vec<u32> = vec![0x8888_8888u32; ng * n8];
        let sc_awq: Vec<f32> = (0..ng * n).map(|i| 0.05 + ((i % 5) as f32) * 0.02).collect();
        let c_awq = QuantizedTensor::AwqInt4 {
            qweight: cpu.from_host_bytes(bytemuck::cast_slice(&qw_awq), Shape::from_dims(&[k, n8]), DType::U32).unwrap(),
            qzeros: cpu.from_host_bytes(bytemuck::cast_slice(&qz_awq), Shape::from_dims(&[ng, n8]), DType::U32).unwrap(),
            scales: upload_f32_as(&cpu, &sc_awq, &[ng, n], DType::F16),
            group_size: gs,
            out_features: n,
            in_features: k,
        };
        let g_awq = QuantizedTensor::AwqInt4 {
            qweight: gpu.from_host_bytes(bytemuck::cast_slice(&qw_awq), Shape::from_dims(&[k, n8]), DType::U32).unwrap(),
            qzeros: gpu.from_host_bytes(bytemuck::cast_slice(&qz_awq), Shape::from_dims(&[ng, n8]), DType::U32).unwrap(),
            scales: upload_f32_as(&gpu, &sc_awq, &[ng, n], DType::F16),
            group_size: gs,
            out_features: n,
            in_features: k,
        };
        cpu.quant_matmul(&ca, &c_awq, &mut co).unwrap();
        gpu.quant_matmul(&ga, &g_awq, &mut go).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &co, &go) < 1e-3);

        // GPTQ INT4
        let qw_gptq: Vec<u32> = (0..(k / 8) * n).map(|i| 0x2468_1357u32.wrapping_add(i as u32)).collect();
        let qz_gptq: Vec<u32> = vec![0x7777_7777u32; ng * n8];
        let c_gptq = QuantizedTensor::GptqInt4 {
            qweight: cpu.from_host_bytes(bytemuck::cast_slice(&qw_gptq), Shape::from_dims(&[k / 8, n]), DType::U32).unwrap(),
            qzeros: cpu.from_host_bytes(bytemuck::cast_slice(&qz_gptq), Shape::from_dims(&[ng, n8]), DType::U32).unwrap(),
            scales: upload_f32_as(&cpu, &sc_awq, &[ng, n], DType::F16),
            g_idx: None,
            group_size: gs,
            out_features: n,
            in_features: k,
        };
        let g_gptq = QuantizedTensor::GptqInt4 {
            qweight: gpu.from_host_bytes(bytemuck::cast_slice(&qw_gptq), Shape::from_dims(&[k / 8, n]), DType::U32).unwrap(),
            qzeros: gpu.from_host_bytes(bytemuck::cast_slice(&qz_gptq), Shape::from_dims(&[ng, n8]), DType::U32).unwrap(),
            scales: upload_f32_as(&gpu, &sc_awq, &[ng, n], DType::F16),
            g_idx: None,
            group_size: gs,
            out_features: n,
            in_features: k,
        };
        cpu.quant_matmul(&ca, &c_gptq, &mut co).unwrap();
        gpu.quant_matmul(&ga, &g_gptq, &mut go).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &co, &go) < 1e-3);

        // FP8 E4M3
        let fp8_bytes: Vec<u8> = (0..n * k).map(|i| f32_to_e4m3(((i % 9) as f32) - 4.0)).collect();
        let sc = [0.25f32];
        let cw_fp8 = QuantizedTensor::Fp8E4M3 {
            weight: cpu
                .from_host_bytes(&fp8_bytes, Shape::from_dims(&[n, k]), DType::F8E4M3)
                .unwrap(),
            scale_inv: upload_f32_as(&cpu, &sc, &[1], DType::F32),
            block_size: [0, 0],
            out_features: n,
            in_features: k,
        };
        let gw_fp8 = QuantizedTensor::Fp8E4M3 {
            weight: gpu
                .from_host_bytes(&fp8_bytes, Shape::from_dims(&[n, k]), DType::F8E4M3)
                .unwrap(),
            scale_inv: upload_f32_as(&gpu, &sc, &[1], DType::F32),
            block_size: [0, 0],
            out_features: n,
            in_features: k,
        };
        cpu.quant_matmul(&ca, &cw_fp8, &mut co).unwrap();
        gpu.quant_matmul(&ga, &gw_fp8, &mut go).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &co, &go) < 1e-3);

        // MXFP4
        let mut mx_blk = Vec::with_capacity(n * (k / 2));
        for ni in 0..n {
            for b in 0..(k / 2) {
                let n0 = ((ni + b) & 0x0F) as u8;
                let n1 = ((ni * 3 + b * 5 + 1) & 0x0F) as u8;
                mx_blk.push(n0 | (n1 << 4));
            }
        }
        let mut mx_sc = Vec::with_capacity(n * (k / 32));
        for ni in 0..n {
            for b in 0..(k / 32) {
                mx_sc.push(125 + ((ni + b) % 4) as u8);
            }
        }
        let cw_mx = QuantizedTensor::MxFp4 {
            blocks: cpu.from_host_bytes(&mx_blk, Shape::from_dims(&[n, k / 2]), DType::U8).unwrap(),
            scales: cpu.from_host_bytes(&mx_sc, Shape::from_dims(&[n, k / 32]), DType::U8).unwrap(),
            out_features: n,
            in_features: k,
        };
        let gw_mx = QuantizedTensor::MxFp4 {
            blocks: gpu.from_host_bytes(&mx_blk, Shape::from_dims(&[n, k / 2]), DType::U8).unwrap(),
            scales: gpu.from_host_bytes(&mx_sc, Shape::from_dims(&[n, k / 32]), DType::U8).unwrap(),
            out_features: n,
            in_features: k,
        };
        cpu.quant_matmul(&ca, &cw_mx, &mut co).unwrap();
        gpu.quant_matmul(&ga, &gw_mx, &mut go).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &co, &go) < 1e-3);

        // NVFP4 (m=1 decode and m=16 prefill)
        let nv_qd: Vec<u8> = (0..n * (k / 2)).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
        let valid_e4m3 = [0x34u8, 0x38, 0x3C, 0x40, 0x44];
        let nv_sc: Vec<u8> = (0..n * (k / 16))
            .map(|i| valid_e4m3[i % valid_e4m3.len()])
            .collect();
        let tensor_scale = 0.125f32;
        let cw_nv = QuantizedTensor::NvFp4 {
            qdata: cpu.from_host_bytes(&nv_qd, Shape::from_dims(&[n, k / 2]), DType::U8).unwrap(),
            block_scales: cpu.from_host_bytes(&nv_sc, Shape::from_dims(&[n, k / 16]), DType::F8E4M3).unwrap(),
            tensor_scale,
            out_features: n,
            in_features: k,
        };
        let gw_nv = QuantizedTensor::NvFp4 {
            qdata: gpu.from_host_bytes(&nv_qd, Shape::from_dims(&[n, k / 2]), DType::U8).unwrap(),
            block_scales: gpu.from_host_bytes(&nv_sc, Shape::from_dims(&[n, k / 16]), DType::F8E4M3).unwrap(),
            tensor_scale,
            out_features: n,
            in_features: k,
        };
        cpu.quant_matmul(&ca, &cw_nv, &mut co).unwrap();
        gpu.quant_matmul(&ga, &gw_nv, &mut go).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &co, &go) < 1e-3);
        let m16 = 16usize;
        let a16_vals: Vec<f32> = (0..m16 * k).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
        let ca16 = cpu.from_host_bytes(bytemuck::cast_slice(&a16_vals), Shape::from_dims(&[m16, k]), DType::F32).unwrap();
        let ga16 = gpu.from_host_bytes(bytemuck::cast_slice(&a16_vals), Shape::from_dims(&[m16, k]), DType::F32).unwrap();
        let mut co16 = cpu.alloc_zeros(Shape::from_dims(&[m16, n]), DType::F32).unwrap();
        let mut go16 = gpu.alloc_zeros(Shape::from_dims(&[m16, n]), DType::F32).unwrap();
        cpu.quant_matmul(&ca16, &cw_nv, &mut co16).unwrap();
        gpu.quant_matmul(&ga16, &gw_nv, &mut go16).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &co16, &go16) < 2e-2);

        // Q6_K + quant_embedding_gather
        let mut q6k_bytes = Vec::with_capacity(n * 210);
        for ni in 0..n {
            for j in 0..128 { q6k_bytes.push(((ni * 7 + j * 11) & 0xFF) as u8); }
            for j in 0..64 { q6k_bytes.push(((ni * 13 + j * 5) & 0xFF) as u8); }
            for j in 0..16 { q6k_bytes.push((((ni + j) % 21) as i8 - 10) as u8); }
            q6k_bytes.extend_from_slice(&f16::from_f32(0.03).to_le_bytes());
        }
        let c_q6k = QuantizedTensor::GgufQ6K {
            data: cpu.from_host_bytes(&q6k_bytes, Shape::from_dims(&[q6k_bytes.len()]), DType::U8).unwrap().buffer,
            out_features: n,
            in_features: k,
        };
        let g_q6k = QuantizedTensor::GgufQ6K {
            data: gpu.from_host_bytes(&q6k_bytes, Shape::from_dims(&[q6k_bytes.len()]), DType::U8).unwrap().buffer,
            out_features: n,
            in_features: k,
        };
        cpu.quant_matmul(&ca, &c_q6k, &mut co).unwrap();
        gpu.quant_matmul(&ga, &g_q6k, &mut go).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &co, &go) < 1e-2);

        let tids = [1u32, 6u32];
        let c_ids = cpu.from_host_bytes(bytemuck::cast_slice(&tids), Shape::from_dims(&[2]), DType::U32).unwrap();
        let g_ids = gpu.from_host_bytes(bytemuck::cast_slice(&tids), Shape::from_dims(&[2]), DType::U32).unwrap();
        let mut c_emb = cpu.alloc_zeros(Shape::from_dims(&[2, k]), DType::F32).unwrap();
        let mut g_emb = gpu.alloc_zeros(Shape::from_dims(&[2, k]), DType::F32).unwrap();
        cpu.quant_embedding_gather(&c_q6k, &c_ids, &mut c_emb).unwrap();
        gpu.quant_embedding_gather(&g_q6k, &g_ids, &mut g_emb).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &c_emb, &g_emb) < 1e-3);

        // MLX AffineInt4 (g64) + quant_embedding_gather
        let aff_qw: Vec<u32> = (0..n * (k / 8)).map(|i| 0x1357_9BDFu32.wrapping_add(i as u32 * 17)).collect();
        let aff_sc: Vec<f32> = (0..n * (k / gs)).map(|i| 0.02 + ((i % 7) as f32) * 0.005).collect();
        let aff_bi: Vec<f32> = (0..n * (k / gs)).map(|i| -0.2 + ((i % 5) as f32) * 0.05).collect();
        let c_aff = QuantizedTensor::AffineInt4 {
            qweight: cpu.from_host_bytes(bytemuck::cast_slice(&aff_qw), Shape::from_dims(&[n, k / 8]), DType::U32).unwrap(),
            scales: upload_f32_as(&cpu, &aff_sc, &[n, k / gs], DType::BF16),
            biases: upload_f32_as(&cpu, &aff_bi, &[n, k / gs], DType::BF16),
            group_size: gs,
            out_features: n,
            in_features: k,
        };
        let g_aff = QuantizedTensor::AffineInt4 {
            qweight: gpu.from_host_bytes(bytemuck::cast_slice(&aff_qw), Shape::from_dims(&[n, k / 8]), DType::U32).unwrap(),
            scales: upload_f32_as(&gpu, &aff_sc, &[n, k / gs], DType::BF16),
            biases: upload_f32_as(&gpu, &aff_bi, &[n, k / gs], DType::BF16),
            group_size: gs,
            out_features: n,
            in_features: k,
        };
        cpu.quant_matmul(&ca, &c_aff, &mut co).unwrap();
        gpu.quant_matmul(&ga, &g_aff, &mut go).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &co, &go) < 1e-2);
        cpu.quant_embedding_gather(&c_aff, &c_ids, &mut c_emb).unwrap();
        gpu.quant_embedding_gather(&g_aff, &g_ids, &mut g_emb).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &c_emb, &g_emb) < 1e-3);
    }

    #[test]
    fn parity_paged_attention_v1_v2_and_prefill() {
        let cpu = CpuBackend::new();
        let gpu = CudaBackend::new(0).unwrap();

        let block_size = 16usize;
        let num_q_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 64usize;
        let ctx_len = 600usize; // triggers paged_attention_v2 (>512) + v2_reduce
        let num_blocks = ctx_len.div_ceil(block_size) + 2;

        let k_data: Vec<f32> = (0..ctx_len * num_kv_heads * head_dim)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
            .collect();
        let v_data: Vec<f32> = (0..ctx_len * num_kv_heads * head_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let q_data: Vec<f32> = (0..ctx_len * num_q_heads * head_dim)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.08)
            .collect();
        let slots: Vec<i32> = (0..ctx_len as i32).collect();
        let bt: Vec<i32> = (0..ctx_len.div_ceil(block_size) as i32).collect();
        let scale = 1.0 / (head_dim as f32).sqrt();

        // Standard F32 KV cache + prefill + v2 decode (sliding window + softcap)
        let mut c_kc = cpu
            .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F32)
            .unwrap();
        let mut c_vc = cpu
            .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F32)
            .unwrap();
        let ck = upload_f32_as(&cpu, &k_data, &[ctx_len, num_kv_heads, head_dim], DType::F32);
        let cv = upload_f32_as(&cpu, &v_data, &[ctx_len, num_kv_heads, head_dim], DType::F32);
        let c_slots = cpu
            .from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[ctx_len]), DType::I32)
            .unwrap();
        cpu.reshape_and_cache(&ck, &cv, &mut c_kc, &mut c_vc, &c_slots, None).unwrap();

        let cq = upload_f32_as(&cpu, &q_data, &[ctx_len, num_q_heads, head_dim], DType::F32);
        let c_bt = cpu
            .from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[1, bt.len()]), DType::I32)
            .unwrap();
        let c_qs = cpu
            .from_host_bytes(bytemuck::cast_slice(&[0i32, ctx_len as i32]), Shape::from_dims(&[2]), DType::I32)
            .unwrap();
        let c_sl = cpu
            .from_host_bytes(bytemuck::cast_slice(&[ctx_len as i32]), Shape::from_dims(&[1]), DType::I32)
            .unwrap();
        let mut c_prefill = cpu
            .alloc_zeros(Shape::from_dims(&[ctx_len, num_q_heads, head_dim]), DType::F32)
            .unwrap();
        cpu.paged_attention_prefill(
            &cq, &c_kc, &c_vc, &c_bt, &c_qs, &c_sl, scale, Some(256), Some(30.0), None, &mut c_prefill,
        )
        .unwrap();

        let cq_dec = upload_f32_as(
            &cpu,
            &q_data[(ctx_len - 1) * num_q_heads * head_dim..],
            &[1, num_q_heads, head_dim],
            DType::F32,
        );
        let mut c_dec = cpu
            .alloc_zeros(Shape::from_dims(&[1, num_q_heads, head_dim]), DType::F32)
            .unwrap();
        cpu.paged_attention_decode(
            &cq_dec, &c_kc, &c_vc, &c_bt, &c_sl, scale, Some(256), Some(30.0), None, &mut c_dec,
        )
        .unwrap();

        // CUDA run
        gpu.begin_step().unwrap();
        let mut g_kc = gpu
            .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F32)
            .unwrap();
        let mut g_vc = gpu
            .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F32)
            .unwrap();
        let gk = upload_f32_as(&gpu, &k_data, &[ctx_len, num_kv_heads, head_dim], DType::F32);
        let gv = upload_f32_as(&gpu, &v_data, &[ctx_len, num_kv_heads, head_dim], DType::F32);
        let g_slots = gpu
            .from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[ctx_len]), DType::I32)
            .unwrap();
        gpu.reshape_and_cache(&gk, &gv, &mut g_kc, &mut g_vc, &g_slots, None).unwrap();

        let gq = upload_f32_as(&gpu, &q_data, &[ctx_len, num_q_heads, head_dim], DType::F32);
        let g_bt = gpu
            .from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[1, bt.len()]), DType::I32)
            .unwrap();
        let g_qs = gpu
            .from_host_bytes(bytemuck::cast_slice(&[0i32, ctx_len as i32]), Shape::from_dims(&[2]), DType::I32)
            .unwrap();
        let g_sl = gpu
            .from_host_bytes(bytemuck::cast_slice(&[ctx_len as i32]), Shape::from_dims(&[1]), DType::I32)
            .unwrap();
        let mut g_prefill = gpu
            .alloc_zeros(Shape::from_dims(&[ctx_len, num_q_heads, head_dim]), DType::F32)
            .unwrap();
        gpu.paged_attention_prefill(
            &gq, &g_kc, &g_vc, &g_bt, &g_qs, &g_sl, scale, Some(256), Some(30.0), None, &mut g_prefill,
        )
        .unwrap();

        let gq_dec = upload_f32_as(
            &gpu,
            &q_data[(ctx_len - 1) * num_q_heads * head_dim..],
            &[1, num_q_heads, head_dim],
            DType::F32,
        );
        let mut g_dec = gpu
            .alloc_zeros(Shape::from_dims(&[1, num_q_heads, head_dim]), DType::F32)
            .unwrap();
        gpu.paged_attention_decode(
            &gq_dec, &g_kc, &g_vc, &g_bt, &g_sl, scale, Some(256), Some(30.0), None, &mut g_dec,
        )
        .unwrap();
        gpu.end_step_and_sync().unwrap();

        assert!(max_abs_diff(&cpu, &gpu, &c_prefill, &g_prefill) < 1e-4);
        assert!(max_abs_diff(&cpu, &gpu, &c_dec, &g_dec) < 1e-4);

        // FP8 KV cache + v1 decode parity
        let fp8_ctx = 24usize;
        let fp8_kv_sc = Some((0.5f32, 0.5f32));
        let mut c_kc8 = cpu
            .alloc_zeros(Shape::from_dims(&[4, num_kv_heads, block_size, head_dim]), DType::F8E4M3)
            .unwrap();
        let mut c_vc8 = cpu
            .alloc_zeros(Shape::from_dims(&[4, num_kv_heads, block_size, head_dim]), DType::F8E4M3)
            .unwrap();
        let mut g_kc8 = gpu
            .alloc_zeros(Shape::from_dims(&[4, num_kv_heads, block_size, head_dim]), DType::F8E4M3)
            .unwrap();
        let mut g_vc8 = gpu
            .alloc_zeros(Shape::from_dims(&[4, num_kv_heads, block_size, head_dim]), DType::F8E4M3)
            .unwrap();
        let ck8 = upload_f32_as(&cpu, &k_data[..fp8_ctx * num_kv_heads * head_dim], &[fp8_ctx, num_kv_heads, head_dim], DType::F32);
        let cv8 = upload_f32_as(&cpu, &v_data[..fp8_ctx * num_kv_heads * head_dim], &[fp8_ctx, num_kv_heads, head_dim], DType::F32);
        let gk8 = upload_f32_as(&gpu, &k_data[..fp8_ctx * num_kv_heads * head_dim], &[fp8_ctx, num_kv_heads, head_dim], DType::F32);
        let gv8 = upload_f32_as(&gpu, &v_data[..fp8_ctx * num_kv_heads * head_dim], &[fp8_ctx, num_kv_heads, head_dim], DType::F32);
        let cs8 = cpu.from_host_bytes(bytemuck::cast_slice(&(0..fp8_ctx as i32).collect::<Vec<_>>()), Shape::from_dims(&[fp8_ctx]), DType::I32).unwrap();
        let gs8 = gpu.from_host_bytes(bytemuck::cast_slice(&(0..fp8_ctx as i32).collect::<Vec<_>>()), Shape::from_dims(&[fp8_ctx]), DType::I32).unwrap();
        cpu.reshape_and_cache(&ck8, &cv8, &mut c_kc8, &mut c_vc8, &cs8, fp8_kv_sc).unwrap();
        gpu.reshape_and_cache(&gk8, &gv8, &mut g_kc8, &mut g_vc8, &gs8, fp8_kv_sc).unwrap();

        let c_sl8 = cpu.from_host_bytes(bytemuck::cast_slice(&[fp8_ctx as i32]), Shape::from_dims(&[1]), DType::I32).unwrap();
        let g_sl8 = gpu.from_host_bytes(bytemuck::cast_slice(&[fp8_ctx as i32]), Shape::from_dims(&[1]), DType::I32).unwrap();
        let c_bt8 = cpu.from_host_bytes(bytemuck::cast_slice(&[0i32, 1i32]), Shape::from_dims(&[1, 2]), DType::I32).unwrap();
        let g_bt8 = gpu.from_host_bytes(bytemuck::cast_slice(&[0i32, 1i32]), Shape::from_dims(&[1, 2]), DType::I32).unwrap();
        let mut c_d8 = cpu.alloc_zeros(Shape::from_dims(&[1, num_q_heads, head_dim]), DType::F32).unwrap();
        let mut g_d8 = gpu.alloc_zeros(Shape::from_dims(&[1, num_q_heads, head_dim]), DType::F32).unwrap();
        cpu.paged_attention_decode(&cq_dec, &c_kc8, &c_vc8, &c_bt8, &c_sl8, scale, None, None, fp8_kv_sc, &mut c_d8).unwrap();
        gpu.paged_attention_decode(&gq_dec, &g_kc8, &g_vc8, &g_bt8, &g_sl8, scale, None, None, fp8_kv_sc, &mut g_d8).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &c_d8, &g_d8) < 1e-4);

        // head_dim = 512 (Gemma-4 global attention) paged attention prefill + decode parity
        let hd512 = 512usize;
        let len512 = 8usize;
        let k512: Vec<f32> = (0..len512 * 1 * hd512).map(|i| ((i % 23) as f32 - 11.0) * 0.02).collect();
        let v512: Vec<f32> = (0..len512 * 1 * hd512).map(|i| ((i % 17) as f32 - 8.0) * 0.02).collect();
        let q512: Vec<f32> = (0..len512 * 2 * hd512).map(|i| ((i % 13) as f32 - 6.0) * 0.03).collect();
        let sc512 = 1.0 / (hd512 as f32).sqrt();
        let mut ckc512 = cpu.alloc_zeros(Shape::from_dims(&[2, 1, block_size, hd512]), DType::F32).unwrap();
        let mut cvc512 = cpu.alloc_zeros(Shape::from_dims(&[2, 1, block_size, hd512]), DType::F32).unwrap();
        let mut gkc512 = gpu.alloc_zeros(Shape::from_dims(&[2, 1, block_size, hd512]), DType::F32).unwrap();
        let mut gvc512 = gpu.alloc_zeros(Shape::from_dims(&[2, 1, block_size, hd512]), DType::F32).unwrap();
        let c_sl512 = cpu.from_host_bytes(bytemuck::cast_slice(&(0..len512 as i32).collect::<Vec<_>>()), Shape::from_dims(&[len512]), DType::I32).unwrap();
        let g_sl512 = gpu.from_host_bytes(bytemuck::cast_slice(&(0..len512 as i32).collect::<Vec<_>>()), Shape::from_dims(&[len512]), DType::I32).unwrap();
        cpu.reshape_and_cache(
            &upload_f32_as(&cpu, &k512, &[len512, 1, hd512], DType::F32),
            &upload_f32_as(&cpu, &v512, &[len512, 1, hd512], DType::F32),
            &mut ckc512,
            &mut cvc512,
            &c_sl512,
            None,
        )
        .unwrap();
        gpu.reshape_and_cache(
            &upload_f32_as(&gpu, &k512, &[len512, 1, hd512], DType::F32),
            &upload_f32_as(&gpu, &v512, &[len512, 1, hd512], DType::F32),
            &mut gkc512,
            &mut gvc512,
            &g_sl512,
            None,
        )
        .unwrap();
        let cq512 = upload_f32_as(&cpu, &q512[..2 * hd512], &[1, 2, hd512], DType::F32);
        let gq512 = upload_f32_as(&gpu, &q512[..2 * hd512], &[1, 2, hd512], DType::F32);
        let c_ctx512 = cpu.from_host_bytes(bytemuck::cast_slice(&[len512 as i32]), Shape::from_dims(&[1]), DType::I32).unwrap();
        let g_ctx512 = gpu.from_host_bytes(bytemuck::cast_slice(&[len512 as i32]), Shape::from_dims(&[1]), DType::I32).unwrap();
        let c_bt512 = cpu.from_host_bytes(bytemuck::cast_slice(&[0i32]), Shape::from_dims(&[1, 1]), DType::I32).unwrap();
        let g_bt512 = gpu.from_host_bytes(bytemuck::cast_slice(&[0i32]), Shape::from_dims(&[1, 1]), DType::I32).unwrap();
        let mut co512 = cpu.alloc_zeros(Shape::from_dims(&[1, 2, hd512]), DType::F32).unwrap();
        let mut go512 = gpu.alloc_zeros(Shape::from_dims(&[1, 2, hd512]), DType::F32).unwrap();
        cpu.paged_attention_decode(&cq512, &ckc512, &cvc512, &c_bt512, &c_ctx512, sc512, None, None, None, &mut co512).unwrap();
        gpu.paged_attention_decode(&gq512, &gkc512, &gvc512, &g_bt512, &g_ctx512, sc512, None, None, None, &mut go512).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &co512, &go512) < 1e-4, "head_dim=512 decode diff");
    }

    #[test]
    fn parity_norms_rope_mrope_silu_conv2d_full_attn() {
        let cpu = CpuBackend::new();
        let gpu = CudaBackend::new(0).unwrap();

        // rmsnorm + add_rmsnorm + silu_mul + gelu_mul + layer_norm + ada_ln_zero
        let x_data: Vec<f32> = (0..128).map(|i| (i as f32) * 0.05 - 3.0).collect();
        let r_data: Vec<f32> = (0..128).map(|i| ((i % 5) as f32) * 0.1).collect();
        let w_data: Vec<f32> = (0..64).map(|i| 1.0 + (i as f32) * 0.01).collect();

        let mut cx = upload_f32_as(&cpu, &x_data, &[2, 64], DType::BF16);
        let cr = upload_f32_as(&cpu, &r_data, &[2, 64], DType::BF16);
        let cw = upload_f32_as(&cpu, &w_data, &[64], DType::BF16);
        let mut cno = cpu.alloc_zeros(Shape::from_dims(&[2, 64]), DType::BF16).unwrap();
        cpu.rmsnorm(&cx, &cw, 1e-6, 0.0, &mut cno).unwrap();
        let mut gx = upload_f32_as(&gpu, &x_data, &[2, 64], DType::BF16);
        let gr = upload_f32_as(&gpu, &r_data, &[2, 64], DType::BF16);
        let gw = upload_f32_as(&gpu, &w_data, &[64], DType::BF16);
        let mut gno = gpu.alloc_zeros(Shape::from_dims(&[2, 64]), DType::BF16).unwrap();
        gpu.rmsnorm(&gx, &gw, 1e-6, 0.0, &mut gno).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &cno, &gno) < 2e-2);

        cpu.add_rmsnorm(&mut cx, &cr, &cw, 1e-6, 0.0, &mut cno).unwrap();
        gpu.add_rmsnorm(&mut gx, &gr, &gw, 1e-6, 0.0, &mut gno).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &cno, &gno) < 2e-2);

        let mut c_sm = cpu.alloc_zeros(Shape::from_dims(&[2, 32]), DType::F32).unwrap();
        let mut g_sm = gpu.alloc_zeros(Shape::from_dims(&[2, 32]), DType::F32).unwrap();
        let cf = upload_f32_as(&cpu, &x_data, &[2, 64], DType::F32);
        let gf = upload_f32_as(&gpu, &x_data, &[2, 64], DType::F32);
        cpu.silu_mul(&cf, &mut c_sm).unwrap();
        gpu.silu_mul(&gf, &mut g_sm).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &c_sm, &g_sm) < 1e-4);
        cpu.gelu_mul(&cf, &mut c_sm).unwrap();
        gpu.gelu_mul(&gf, &mut g_sm).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &c_sm, &g_sm) < 1e-4);

        let cw_f = upload_f32_as(&cpu, &w_data, &[64], DType::F32);
        let gw_f = upload_f32_as(&gpu, &w_data, &[64], DType::F32);
        let mut c_ln = cpu.alloc_zeros(Shape::from_dims(&[2, 64]), DType::F32).unwrap();
        let mut g_ln = gpu.alloc_zeros(Shape::from_dims(&[2, 64]), DType::F32).unwrap();
        cpu.layer_norm(&cf, Some(&cw_f), None, 1e-5, &mut c_ln).unwrap();
        gpu.layer_norm(&gf, Some(&gw_f), None, 1e-5, &mut g_ln).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &c_ln, &g_ln) < 1e-4);

        let cr_f = upload_f32_as(&cpu, &r_data[..64], &[1, 64], DType::F32);
        let gr_f = upload_f32_as(&gpu, &r_data[..64], &[1, 64], DType::F32);
        cpu.ada_ln_zero(&cf, &cr_f, &cw_f, 1e-6, &mut c_ln).unwrap();
        gpu.ada_ln_zero(&gf, &gr_f, &gw_f, 1e-6, &mut g_ln).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &c_ln, &g_ln) < 1e-4);

        // qk_norm_rope across None, Llama3, and YaRN scaling
        let qd: Vec<f32> = (0..2 * 4 * 32).map(|i| (i as f32) * 0.02 - 1.0).collect();
        let kd: Vec<f32> = (0..2 * 2 * 32).map(|i| (i as f32) * 0.03 - 1.0).collect();
        let nw: Vec<f32> = vec![1.2f32; 32];
        let pos = [5i32, 17];
        for scaling in [
            RopeScaling::None,
            RopeScaling::Llama3 {
                factor: 8.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: 8192,
            },
            RopeScaling::YaRN {
                factor: 4.0,
                original_max_position_embeddings: 4096,
                beta_fast: 32.0,
                beta_slow: 1.0,
                attention_factor: 1.1,
            },
        ] {
            let rope = RopeConfig {
                theta: 500_000.0,
                rotary_dim: 32,
                style: RopeStyle::NeoX,
                scaling,
            };
            let mut cq = upload_f32_as(&cpu, &qd, &[2, 4, 32], DType::F32);
            let mut ck = upload_f32_as(&cpu, &kd, &[2, 2, 32], DType::F32);
            let cnw = upload_f32_as(&cpu, &nw, &[32], DType::F32);
            let cpos = cpu.from_host_bytes(bytemuck::cast_slice(&pos), Shape::from_dims(&[2]), DType::I32).unwrap();
            cpu.qk_norm_rope(&mut cq, &mut ck, Some(&cnw), Some(&cnw), &cpos, &rope, 1e-6).unwrap();

            let mut gq = upload_f32_as(&gpu, &qd, &[2, 4, 32], DType::F32);
            let mut gk = upload_f32_as(&gpu, &kd, &[2, 2, 32], DType::F32);
            let gnw = upload_f32_as(&gpu, &nw, &[32], DType::F32);
            let gpos = gpu.from_host_bytes(bytemuck::cast_slice(&pos), Shape::from_dims(&[2]), DType::I32).unwrap();
            gpu.qk_norm_rope(&mut gq, &mut gk, Some(&gnw), Some(&gnw), &gpos, &rope, 1e-6).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cq, &gq) < 1e-4);
            assert!(max_abs_diff(&cpu, &gpu, &ck, &gk) < 1e-4);
        }

        // mrope
        let pos3d = [0i32, 1, 0, 2, 1, 3];
        let mrope_cfg = RopeConfig {
            theta: 10000.0,
            rotary_dim: 32,
            style: RopeStyle::NeoX,
            scaling: RopeScaling::MRope { sections: [0, 8, 8], interleaved: false },
        };
        let mut cmq = upload_f32_as(&cpu, &qd, &[2, 4, 32], DType::F32);
        let mut cmk = upload_f32_as(&cpu, &kd, &[2, 2, 32], DType::F32);
        let cp3 = cpu.from_host_bytes(bytemuck::cast_slice(&pos3d), Shape::from_dims(&[3, 2]), DType::I32).unwrap();
        cpu.mrope(&mut cmq, &mut cmk, None, None, &cp3, &mrope_cfg, 1e-6).unwrap();
        let mut gmq = upload_f32_as(&gpu, &qd, &[2, 4, 32], DType::F32);
        let mut gmk = upload_f32_as(&gpu, &kd, &[2, 2, 32], DType::F32);
        let gp3 = gpu.from_host_bytes(bytemuck::cast_slice(&pos3d), Shape::from_dims(&[3, 2]), DType::I32).unwrap();
        gpu.mrope(&mut gmq, &mut gmk, None, None, &gp3, &mrope_cfg, 1e-6).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &cmq, &gmq) < 1e-4);
        assert!(max_abs_diff(&cpu, &gpu, &cmk, &gmk) < 1e-4);

        // group_norm, conv2d, upsample_nearest_2x, full_attention
        let img: Vec<f32> = (0..1 * 4 * 6 * 6).map(|i| (i as f32) * 0.1).collect();
        let c_img = upload_f32_as(&cpu, &img, &[1, 4, 6, 6], DType::F32);
        let g_img = upload_f32_as(&gpu, &img, &[1, 4, 6, 6], DType::F32);
        let mut c_gn = cpu.alloc_zeros(Shape::from_dims(&[1, 4, 6, 6]), DType::F32).unwrap();
        let mut g_gn = gpu.alloc_zeros(Shape::from_dims(&[1, 4, 6, 6]), DType::F32).unwrap();
        cpu.group_norm(&c_img, 2, None, None, 1e-5, &mut c_gn).unwrap();
        gpu.group_norm(&g_img, 2, None, None, 1e-5, &mut g_gn).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &c_gn, &g_gn) < 1e-4);

        let kw: Vec<f32> = (0..2 * 4 * 3 * 3).map(|i| ((i % 5) as f32) * 0.2).collect();
        let c_kw = upload_f32_as(&cpu, &kw, &[2, 4, 3, 3], DType::F32);
        let g_kw = upload_f32_as(&gpu, &kw, &[2, 4, 3, 3], DType::F32);
        let params = Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 };
        let mut c_cv = cpu.alloc_zeros(Shape::from_dims(&[1, 2, 6, 6]), DType::F32).unwrap();
        let mut g_cv = gpu.alloc_zeros(Shape::from_dims(&[1, 2, 6, 6]), DType::F32).unwrap();
        cpu.conv2d(&c_img, &c_kw, None, params, &mut c_cv).unwrap();
        gpu.conv2d(&g_img, &g_kw, None, params, &mut g_cv).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &c_cv, &g_cv) < 1e-4);

        let mut c_up = cpu.alloc_zeros(Shape::from_dims(&[1, 4, 12, 12]), DType::F32).unwrap();
        let mut g_up = gpu.alloc_zeros(Shape::from_dims(&[1, 4, 12, 12]), DType::F32).unwrap();
        cpu.upsample_nearest_2x(&c_img, &mut c_up).unwrap();
        gpu.upsample_nearest_2x(&g_img, &mut g_up).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &c_up, &g_up) < 1e-5);

        let fq: Vec<f32> = (0..2 * 5 * 4 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
        let c_fq = upload_f32_as(&cpu, &fq, &[2, 5, 4, 16], DType::F32);
        let g_fq = upload_f32_as(&gpu, &fq, &[2, 5, 4, 16], DType::F32);
        let mut c_fa = cpu.alloc_zeros(Shape::from_dims(&[2, 5, 4, 16]), DType::F32).unwrap();
        let mut g_fa = gpu.alloc_zeros(Shape::from_dims(&[2, 5, 4, 16]), DType::F32).unwrap();
        cpu.full_attention(&c_fq, &c_fq, &c_fq, 0.25, false, &mut c_fa).unwrap();
        gpu.full_attention(&g_fq, &g_fq, &g_fq, 0.25, false, &mut g_fa).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &c_fa, &g_fa) < 1e-5);
        let _ = (bf16::ZERO, f16::ZERO);
    }

    #[test]
    fn parity_layout_copy_and_argmax() {
        let cpu = CpuBackend::new();
        let gpu = CudaBackend::new(0).unwrap();

        for dt in [DType::BF16, DType::F16, DType::F32] {
            let (t, qd, kd, vd) = (5usize, 12usize, 4usize, 4usize);
            let total = qd + kd + vd;
            let qkv_data: Vec<f32> = (0..t * total).map(|i| (i as f32) * 0.1 - 3.0).collect();

            let c_qkv = upload_f32_as(&cpu, &qkv_data, &[t, total], dt);
            let mut c_q = cpu.alloc(Shape::from_dims(&[t, qd]), dt).unwrap();
            let mut c_k = cpu.alloc(Shape::from_dims(&[t, kd]), dt).unwrap();
            let mut c_v = cpu.alloc(Shape::from_dims(&[t, vd]), dt).unwrap();
            cpu.split_qkv(&c_qkv, qd, kd, vd, &mut c_q, &mut c_k, &mut c_v).unwrap();

            let mut c_cat = cpu.alloc(Shape::from_dims(&[t, kd + vd]), dt).unwrap();
            cpu.concat_last_dim(&c_k, &c_v, &mut c_cat).unwrap();

            let idx_vals = [4u32, 1u32, 3u32];
            let c_idx = cpu
                .from_host_bytes(bytemuck::cast_slice(&idx_vals), Shape::from_dims(&[3]), DType::U32)
                .unwrap();
            let mut c_sel = cpu.alloc(Shape::from_dims(&[3, qd]), dt).unwrap();
            cpu.select_rows(&c_q, &c_idx, &mut c_sel).unwrap();

            let mut c_argmax = cpu.alloc(Shape::from_dims(&[3]), DType::U32).unwrap();
            cpu.argmax_rows(&c_sel, &mut c_argmax).unwrap();

            gpu.begin_step().unwrap();
            let g_qkv = upload_f32_as(&gpu, &qkv_data, &[t, total], dt);
            let mut g_qkv_copy = gpu.alloc(Shape::from_dims(&[t, total]), dt).unwrap();
            gpu.copy_tensor(&g_qkv, &mut g_qkv_copy).unwrap();
            let mut g_q = gpu.alloc(Shape::from_dims(&[t, qd]), dt).unwrap();
            let mut g_k = gpu.alloc(Shape::from_dims(&[t, kd]), dt).unwrap();
            let mut g_v = gpu.alloc(Shape::from_dims(&[t, vd]), dt).unwrap();
            gpu.split_qkv(&g_qkv_copy, qd, kd, vd, &mut g_q, &mut g_k, &mut g_v).unwrap();

            let mut g_cat = gpu.alloc(Shape::from_dims(&[t, kd + vd]), dt).unwrap();
            gpu.concat_last_dim(&g_k, &g_v, &mut g_cat).unwrap();

            let g_idx = gpu
                .from_host_bytes(bytemuck::cast_slice(&idx_vals), Shape::from_dims(&[3]), DType::U32)
                .unwrap();
            let mut g_sel = gpu.alloc(Shape::from_dims(&[3, qd]), dt).unwrap();
            gpu.select_rows(&g_q, &g_idx, &mut g_sel).unwrap();

            let mut g_argmax = gpu.alloc(Shape::from_dims(&[3]), DType::U32).unwrap();
            gpu.argmax_rows(&g_sel, &mut g_argmax).unwrap();
            gpu.end_step_and_sync().unwrap();

            assert!(max_abs_diff(&cpu, &gpu, &c_q, &g_q) < 1e-4);
            assert!(max_abs_diff(&cpu, &gpu, &c_k, &g_k) < 1e-4);
            assert!(max_abs_diff(&cpu, &gpu, &c_v, &g_v) < 1e-4);
            assert!(max_abs_diff(&cpu, &gpu, &c_cat, &g_cat) < 1e-4);
            assert!(max_abs_diff(&cpu, &gpu, &c_sel, &g_sel) < 1e-4);
            let c_ids = cpu.copy_to_host(&c_argmax).unwrap();
            let g_ids = gpu.copy_to_host(&g_argmax).unwrap();
            assert_eq!(c_ids, g_ids, "CUDA argmax mismatch for dt={dt}");
        }

        // Large-vocab non-multiple-of-8 argmax_rows parity with ties
        for dt in [DType::BF16, DType::F16] {
            let rows = 3usize;
            let cols = 32_771usize;
            let mut vals: Vec<f32> = (0..rows * cols)
                .map(|i| ((i % 97) as f32) * 0.05 - 2.0)
                .collect();
            vals[15_001] = 12.5;
            vals[32_770] = 12.5;
            vals[cols + 32_769] = 14.0;
            vals[2 * cols + 7] = 15.0;
            let c_l = upload_f32_as(&cpu, &vals, &[rows, cols], dt);
            let mut c_out = cpu.alloc(Shape::from_dims(&[rows]), DType::U32).unwrap();
            cpu.argmax_rows(&c_l, &mut c_out).unwrap();
            let g_l = upload_f32_as(&gpu, &vals, &[rows, cols], dt);
            let mut g_out = gpu.alloc(Shape::from_dims(&[rows]), DType::U32).unwrap();
            gpu.argmax_rows(&g_l, &mut g_out).unwrap();
            assert_eq!(
                cpu.copy_to_host(&c_out).unwrap(),
                gpu.copy_to_host(&g_out).unwrap(),
                "CUDA large-vocab argmax mismatch for dt={dt}"
            );
        }
    }

    #[cfg(feature = "nccl")]
    #[test]
    fn test_nccl_two_gpu_collectives() {
        use rinfer_core::Communicator;
        use rinfer_cuda::nccl::NcclCommunicator;
        use std::sync::Arc;

        let g0 = match CudaBackend::new(0) {
            Ok(b) => Arc::new(b),
            Err(e) => {
                if std::env::var("RINFER_REQUIRE_MULTI_GPU").as_deref() == Ok("1") {
                    panic!("CUDA device 0 required but unavailable: {e}");
                }
                return;
            }
        };
        let g1 = match CudaBackend::new(1) {
            Ok(b) => Arc::new(b),
            Err(e) => {
                if std::env::var("RINFER_REQUIRE_MULTI_GPU").as_deref() == Ok("1") {
                    panic!("CUDA device 1 required for NCCL test: {e}");
                }
                eprintln!("skipping test_nccl_two_gpu_collectives (only 1 GPU): {e}");
                return;
            }
        };

        let comms = NcclCommunicator::from_streams(vec![g0.stream(), g1.stream()]).unwrap();
        let mut iter = comms.into_iter();
        let c0 = iter.next().unwrap();
        let c1 = iter.next().unwrap();

        let h0 = std::thread::spawn(move || {
            // 1. all_reduce_sum F32
            let mut t_f32 = g0
                .from_host_bytes(bytemuck::cast_slice(&[1.0f32, 2.0, 3.0, 4.0]), Shape::from_dims(&[4]), DType::F32)
                .unwrap();
            c0.all_reduce_sum(&*g0, &mut t_f32).unwrap();
            g0.end_step_and_sync().ok();
            let res_f32: Vec<f32> = bytemuck::cast_slice(&g0.copy_to_host(&t_f32).unwrap()).to_vec();
            assert_eq!(res_f32, vec![11.0, 22.0, 33.0, 44.0]);

            // 2. all_reduce_sum BF16
            let bf_in = [bf16::from_f32(1.5), bf16::from_f32(2.5), bf16::from_f32(-1.0), bf16::from_f32(4.0)];
            let mut t_bf = g0
                .from_host_bytes(bytemuck::cast_slice(&bf_in), Shape::from_dims(&[4]), DType::BF16)
                .unwrap();
            c0.all_reduce_sum(&*g0, &mut t_bf).unwrap();
            let bfb = g0.copy_to_host(&t_bf).unwrap();
            let got_bf: Vec<f32> = (0..4).map(|i| read_f32_elem(&bfb, i, DType::BF16)).collect();
            assert_eq!(got_bf, vec![3.5, 6.5, 2.0, 5.0]);

            // 3. all_gather dim=0 & dim=1
            let s0 = g0
                .from_host_bytes(bytemuck::cast_slice(&[1.0f32, 2.0, 3.0, 4.0]), Shape::from_dims(&[2, 2]), DType::F32)
                .unwrap();
            let ag0 = c0.all_gather(&*g0, &s0, 0).unwrap();
            assert_eq!(ag0.shape.as_slice(), &[4, 2]);
            let ag0_f: Vec<f32> = bytemuck::cast_slice(&g0.copy_to_host(&ag0).unwrap()).to_vec();
            assert_eq!(ag0_f, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

            let ag1 = c0.all_gather(&*g0, &s0, 1).unwrap();
            assert_eq!(ag1.shape.as_slice(), &[2, 4]);
            let ag1_f: Vec<f32> = bytemuck::cast_slice(&g0.copy_to_host(&ag1).unwrap()).to_vec();
            assert_eq!(ag1_f, vec![1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0]);

            // 4. broadcast from rank 0 + send 0 -> 1
            let mut bc = g0
                .from_host_bytes(bytemuck::cast_slice(&[9.0f32, 8.0, 7.0]), Shape::from_dims(&[3]), DType::F32)
                .unwrap();
            c0.broadcast(&*g0, &mut bc, 0).unwrap();
            c0.send(&*g0, &bc, 1).unwrap();
        });

        let h1 = std::thread::spawn(move || {
            let mut t_f32 = g1
                .from_host_bytes(bytemuck::cast_slice(&[10.0f32, 20.0, 30.0, 40.0]), Shape::from_dims(&[4]), DType::F32)
                .unwrap();
            c1.all_reduce_sum(&*g1, &mut t_f32).unwrap();
            let res_f32: Vec<f32> = bytemuck::cast_slice(&g1.copy_to_host(&t_f32).unwrap()).to_vec();
            assert_eq!(res_f32, vec![11.0, 22.0, 33.0, 44.0]);

            let bf_in = [bf16::from_f32(2.0), bf16::from_f32(4.0), bf16::from_f32(3.0), bf16::from_f32(1.0)];
            let mut t_bf = g1
                .from_host_bytes(bytemuck::cast_slice(&bf_in), Shape::from_dims(&[4]), DType::BF16)
                .unwrap();
            c1.all_reduce_sum(&*g1, &mut t_bf).unwrap();
            let bfb = g1.copy_to_host(&t_bf).unwrap();
            let got_bf: Vec<f32> = (0..4).map(|i| read_f32_elem(&bfb, i, DType::BF16)).collect();
            assert_eq!(got_bf, vec![3.5, 6.5, 2.0, 5.0]);

            let s1 = g1
                .from_host_bytes(bytemuck::cast_slice(&[5.0f32, 6.0, 7.0, 8.0]), Shape::from_dims(&[2, 2]), DType::F32)
                .unwrap();
            let ag0 = c1.all_gather(&*g1, &s1, 0).unwrap();
            assert_eq!(ag0.shape.as_slice(), &[4, 2]);
            let ag0_f: Vec<f32> = bytemuck::cast_slice(&g1.copy_to_host(&ag0).unwrap()).to_vec();
            assert_eq!(ag0_f, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

            let ag1 = c1.all_gather(&*g1, &s1, 1).unwrap();
            assert_eq!(ag1.shape.as_slice(), &[2, 4]);
            let ag1_f: Vec<f32> = bytemuck::cast_slice(&g1.copy_to_host(&ag1).unwrap()).to_vec();
            assert_eq!(ag1_f, vec![1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0]);

            let mut bc = g1.alloc_zeros(Shape::from_dims(&[3]), DType::F32).unwrap();
            c1.broadcast(&*g1, &mut bc, 0).unwrap();
            let bc_f: Vec<f32> = bytemuck::cast_slice(&g1.copy_to_host(&bc).unwrap()).to_vec();
            assert_eq!(bc_f, vec![9.0, 8.0, 7.0]);

            let mut rx = g1.alloc_zeros(Shape::from_dims(&[3]), DType::F32).unwrap();
            c1.recv(&*g1, &mut rx, 0).unwrap();
            let rx_f: Vec<f32> = bytemuck::cast_slice(&g1.copy_to_host(&rx).unwrap()).to_vec();
            assert_eq!(rx_f, vec![9.0, 8.0, 7.0]);
        });

        h0.join().unwrap();
        h1.join().unwrap();
    }

    #[test]
    fn parity_cuda_mla_moe_and_hybrid_recurrent() {
        let cpu = CpuBackend::new();
        let gpu = CudaBackend::new(0).unwrap();

        // 1. GPU-resident MLA cache_latent + paged_attention (prefill + decode, F32 & F16)
        for dt in [DType::F32, DType::F16] {
            let num_blocks = 6usize;
            let block_size = 16usize;
            let num_heads = 4usize;
            let r = 32usize;
            let d_rope = 16usize;
            let total_tokens = 24usize;
            let ckv_vals: Vec<f32> = (0..total_tokens * r).map(|i| ((i % 19) as f32 - 9.0) * 0.07).collect();
            let kpe_vals: Vec<f32> = (0..total_tokens * d_rope).map(|i| ((i % 13) as f32 - 6.0) * 0.09).collect();
            let slots: Vec<i32> = (0..total_tokens as i32).collect();
            let bt = vec![1i32, 3];

            let c_ckv = upload_f32_as(&cpu, &ckv_vals, &[total_tokens, r], dt);
            let c_kpe = upload_f32_as(&cpu, &kpe_vals, &[total_tokens, d_rope], dt);
            let mut c_lcache = cpu.alloc_zeros(Shape::from_dims(&[num_blocks, 1, block_size, r + d_rope]), dt).unwrap();
            let c_slots = cpu.from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[total_tokens]), DType::I32).unwrap();
            cpu.mla_cache_latent(&c_ckv, &c_kpe, &mut c_lcache, &c_slots, None).unwrap();

            let g_ckv = upload_f32_as(&gpu, &ckv_vals, &[total_tokens, r], dt);
            let g_kpe = upload_f32_as(&gpu, &kpe_vals, &[total_tokens, d_rope], dt);
            let mut g_lcache = gpu.alloc_zeros(Shape::from_dims(&[num_blocks, 1, block_size, r + d_rope]), dt).unwrap();
            let g_slots = gpu.from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[total_tokens]), DType::I32).unwrap();
            gpu.mla_cache_latent(&g_ckv, &g_kpe, &mut g_lcache, &g_slots, None).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &c_lcache, &g_lcache) < 2e-2, "mla_cache_latent {dt}");

            let q_abs_vals: Vec<f32> = (0..total_tokens * num_heads * r).map(|i| ((i % 17) as f32 - 8.0) * 0.08).collect();
            let q_pe_vals: Vec<f32> = (0..total_tokens * num_heads * d_rope).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
            let c_qa = upload_f32_as(&cpu, &q_abs_vals, &[total_tokens, num_heads, r], dt);
            let c_qp = upload_f32_as(&cpu, &q_pe_vals, &[total_tokens, num_heads, d_rope], dt);
            let c_bt = cpu.from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[1, 2]), DType::I32).unwrap();
            let c_qs = cpu.from_host_bytes(bytemuck::cast_slice(&[0i32, total_tokens as i32]), Shape::from_dims(&[2]), DType::I32).unwrap();
            let c_sl = cpu.from_host_bytes(bytemuck::cast_slice(&[total_tokens as i32]), Shape::from_dims(&[1]), DType::I32).unwrap();
            let mut c_out_p = cpu.alloc_zeros(Shape::from_dims(&[total_tokens, num_heads, r]), dt).unwrap();
            cpu.mla_paged_attention(&c_qa, &c_qp, &c_lcache, &c_bt, &c_qs, Some(&c_sl), 0.125, true, None, &mut c_out_p).unwrap();

            let g_qa = upload_f32_as(&gpu, &q_abs_vals, &[total_tokens, num_heads, r], dt);
            let g_qp = upload_f32_as(&gpu, &q_pe_vals, &[total_tokens, num_heads, d_rope], dt);
            let g_bt = gpu.from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[1, 2]), DType::I32).unwrap();
            let g_qs = gpu.from_host_bytes(bytemuck::cast_slice(&[0i32, total_tokens as i32]), Shape::from_dims(&[2]), DType::I32).unwrap();
            let g_sl = gpu.from_host_bytes(bytemuck::cast_slice(&[total_tokens as i32]), Shape::from_dims(&[1]), DType::I32).unwrap();
            let mut g_out_p = gpu.alloc_zeros(Shape::from_dims(&[total_tokens, num_heads, r]), dt).unwrap();
            gpu.mla_paged_attention(&g_qa, &g_qp, &g_lcache, &g_bt, &g_qs, Some(&g_sl), 0.125, true, None, &mut g_out_p).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &c_out_p, &g_out_p) < 2e-2, "mla prefill {dt}");

            let qd_abs = upload_f32_as(&cpu, &q_abs_vals[..num_heads * r], &[1, num_heads, r], dt);
            let qd_pe = upload_f32_as(&cpu, &q_pe_vals[..num_heads * d_rope], &[1, num_heads, d_rope], dt);
            let mut c_out_d = cpu.alloc_zeros(Shape::from_dims(&[1, num_heads, r]), dt).unwrap();
            cpu.mla_paged_attention(&qd_abs, &qd_pe, &c_lcache, &c_bt, &c_sl, None, 0.125, false, None, &mut c_out_d).unwrap();

            let gd_abs = upload_f32_as(&gpu, &q_abs_vals[..num_heads * r], &[1, num_heads, r], dt);
            let gd_pe = upload_f32_as(&gpu, &q_pe_vals[..num_heads * d_rope], &[1, num_heads, d_rope], dt);
            let mut g_out_d = gpu.alloc_zeros(Shape::from_dims(&[1, num_heads, r]), dt).unwrap();
            gpu.mla_paged_attention(&gd_abs, &gd_pe, &g_lcache, &g_bt, &g_sl, None, 0.125, false, None, &mut g_out_d).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &c_out_d, &g_out_d) < 2e-2, "mla decode {dt}");
        }

        // 2. Fused GPU MoE pipeline (route + grouped_gemm + silu_mul_clamped + weighted_reduce)
        for dt in [DType::F32, DType::F16] {
            let t = 4usize;
            let h = 32usize;
            let inter = 16usize;
            let n_exp = 8usize;
            let top_k = 2usize;

            let r_logits: Vec<f32> = (0..t * n_exp).map(|i| ((i * 7) % 19) as f32 * 0.25 - 2.0).collect();
            let r_bias: Vec<f32> = (0..n_exp).map(|i| i as f32 * 0.05).collect();
            let x_vals: Vec<f32> = (0..t * h).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
            let w_gu_vals: Vec<f32> = (0..n_exp * (2 * inter) * h).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect();
            let w_dn_vals: Vec<f32> = (0..n_exp * h * inter).map(|i| ((i % 13) as f32 - 6.0) * 0.04).collect();

            for is_sigmoid in [false, true] {
                let c_rl = upload_f32_as(&cpu, &r_logits, &[t, n_exp], dt);
                let c_rb = upload_f32_as(&cpu, &r_bias, &[n_exp], DType::F32);
                let mut c_eids = cpu.alloc_zeros(Shape::from_dims(&[t, top_k]), DType::U32).unwrap();
                let mut c_ews = cpu.alloc_zeros(Shape::from_dims(&[t, top_k]), DType::F32).unwrap();
                cpu.moe_topk_route(&c_rl, if is_sigmoid { Some(&c_rb) } else { None }, top_k, is_sigmoid, true, 1.2, &mut c_eids, &mut c_ews).unwrap();

                let g_rl = upload_f32_as(&gpu, &r_logits, &[t, n_exp], dt);
                let g_rb = upload_f32_as(&gpu, &r_bias, &[n_exp], DType::F32);
                let mut g_eids = gpu.alloc_zeros(Shape::from_dims(&[t, top_k]), DType::U32).unwrap();
                let mut g_ews = gpu.alloc_zeros(Shape::from_dims(&[t, top_k]), DType::F32).unwrap();
                gpu.moe_topk_route(&g_rl, if is_sigmoid { Some(&g_rb) } else { None }, top_k, is_sigmoid, true, 1.2, &mut g_eids, &mut g_ews).unwrap();

                assert_eq!(cpu.copy_to_host(&c_eids).unwrap(), gpu.copy_to_host(&g_eids).unwrap());
                assert!(max_abs_diff(&cpu, &gpu, &c_ews, &g_ews) < 1e-2);

                let cx = upload_f32_as(&cpu, &x_vals, &[t, h], dt);
                let cw_gu = upload_f32_as(&cpu, &w_gu_vals, &[n_exp, 2 * inter, h], dt);
                let cw_dn = upload_f32_as(&cpu, &w_dn_vals, &[n_exp, h, inter], dt);
                let mut c_gu = cpu.alloc_zeros(Shape::from_dims(&[t * top_k, 2 * inter]), dt).unwrap();
                let mut c_act = cpu.alloc_zeros(Shape::from_dims(&[t * top_k, inter]), dt).unwrap();
                let mut c_dn = cpu.alloc_zeros(Shape::from_dims(&[t * top_k, h]), dt).unwrap();
                let mut c_out = cpu.alloc_zeros(Shape::from_dims(&[t, h]), dt).unwrap();
                cpu.moe_grouped_gemm(&cx, &cw_gu, &c_eids, 0, true, &mut c_gu).unwrap();
                cpu.silu_mul_clamped(&c_gu, 7.0, &mut c_act).unwrap();
                cpu.moe_grouped_gemm(&c_act, &cw_dn, &c_eids, 0, false, &mut c_dn).unwrap();
                cpu.moe_weighted_reduce(&c_dn, &c_ews, &c_eids, 0, n_exp, &mut c_out).unwrap();

                let gx = upload_f32_as(&gpu, &x_vals, &[t, h], dt);
                let gw_gu = upload_f32_as(&gpu, &w_gu_vals, &[n_exp, 2 * inter, h], dt);
                let gw_dn = upload_f32_as(&gpu, &w_dn_vals, &[n_exp, h, inter], dt);
                let mut g_gu = gpu.alloc_zeros(Shape::from_dims(&[t * top_k, 2 * inter]), dt).unwrap();
                let mut g_act = gpu.alloc_zeros(Shape::from_dims(&[t * top_k, inter]), dt).unwrap();
                let mut g_dn = gpu.alloc_zeros(Shape::from_dims(&[t * top_k, h]), dt).unwrap();
                let mut g_out = gpu.alloc_zeros(Shape::from_dims(&[t, h]), dt).unwrap();
                gpu.moe_grouped_gemm(&gx, &gw_gu, &g_eids, 0, true, &mut g_gu).unwrap();
                gpu.silu_mul_clamped(&g_gu, 7.0, &mut g_act).unwrap();
                gpu.moe_grouped_gemm(&g_act, &gw_dn, &g_eids, 0, false, &mut g_dn).unwrap();
                gpu.moe_weighted_reduce(&g_dn, &g_ews, &g_eids, 0, n_exp, &mut g_out).unwrap();
                assert!(max_abs_diff(&cpu, &gpu, &c_out, &g_out) < 5e-2, "moe reduce {dt}");
            }
        }

        // 3. Hybrid recurrent kernels: Mamba-2 SSD + Gated DeltaNet + Lightning Linear Attn
        {
            let s = 4usize;
            let nh = 4usize;
            let hd = 8usize;
            let ds = 8usize;
            let d_conv = 4usize;
            let ng = 2usize;
            let d_inner = nh * hd;
            let conv_dim = d_inner + 2 * ng * ds;
            let in_dim = d_inner + conv_dim + nh;

            let proj_v: Vec<f32> = (0..s * in_dim).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
            let cw_v: Vec<f32> = (0..conv_dim * d_conv).map(|i| ((i % 11) as f32 - 5.0) * 0.04).collect();
            let al_v = vec![-0.5f32; nh];
            let d_v = vec![0.3f32; nh];
            let dtb_v = vec![0.1f32; nh];
            let nw_v = vec![1.0f32; d_inner];

            let c_p = upload_f32_as(&cpu, &proj_v, &[s, in_dim], DType::F32);
            let c_cw = upload_f32_as(&cpu, &cw_v, &[conv_dim, d_conv], DType::F32);
            let c_al = upload_f32_as(&cpu, &al_v, &[nh], DType::F32);
            let c_ds = upload_f32_as(&cpu, &d_v, &[nh], DType::F32);
            let c_dtb = upload_f32_as(&cpu, &dtb_v, &[nh], DType::F32);
            let c_nw = upload_f32_as(&cpu, &nw_v, &[d_inner], DType::F32);
            let mut c_cs = cpu.alloc_zeros(Shape::from_dims(&[conv_dim, d_conv - 1]), DType::F32).unwrap();
            let mut c_ss = cpu.alloc_zeros(Shape::from_dims(&[nh, hd, ds]), DType::F32).unwrap();
            let mut c_mo = cpu.alloc_zeros(Shape::from_dims(&[s, d_inner]), DType::F32).unwrap();
            cpu.mamba2_ssd_step(&c_p, &c_cw, &c_al, &c_ds, &c_dtb, &c_nw, &mut c_cs, &mut c_ss, nh, hd, ds, d_conv, ng, &mut c_mo).unwrap();

            let g_p = upload_f32_as(&gpu, &proj_v, &[s, in_dim], DType::F32);
            let g_cw = upload_f32_as(&gpu, &cw_v, &[conv_dim, d_conv], DType::F32);
            let g_al = upload_f32_as(&gpu, &al_v, &[nh], DType::F32);
            let g_ds = upload_f32_as(&gpu, &d_v, &[nh], DType::F32);
            let g_dtb = upload_f32_as(&gpu, &dtb_v, &[nh], DType::F32);
            let g_nw = upload_f32_as(&gpu, &nw_v, &[d_inner], DType::F32);
            let mut g_cs = gpu.alloc_zeros(Shape::from_dims(&[conv_dim, d_conv - 1]), DType::F32).unwrap();
            let mut g_ss = gpu.alloc_zeros(Shape::from_dims(&[nh, hd, ds]), DType::F32).unwrap();
            let mut g_mo = gpu.alloc_zeros(Shape::from_dims(&[s, d_inner]), DType::F32).unwrap();
            gpu.mamba2_ssd_step(&g_p, &g_cw, &g_al, &g_ds, &g_dtb, &g_nw, &mut g_cs, &mut g_ss, nh, hd, ds, d_conv, ng, &mut g_mo).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &c_mo, &g_mo) < 1e-3, "mamba2_ssd_step parity");
            assert!(max_abs_diff(&cpu, &gpu, &c_ss, &g_ss) < 1e-3, "mamba2_ssm_state parity");

            // Decode single token carrying state forward
            let c_p1 = upload_f32_as(&cpu, &proj_v[..in_dim], &[1, in_dim], DType::F32);
            let g_p1 = upload_f32_as(&gpu, &proj_v[..in_dim], &[1, in_dim], DType::F32);
            let mut c_mo1 = cpu.alloc_zeros(Shape::from_dims(&[1, d_inner]), DType::F32).unwrap();
            let mut g_mo1 = gpu.alloc_zeros(Shape::from_dims(&[1, d_inner]), DType::F32).unwrap();
            cpu.mamba2_ssd_step(&c_p1, &c_cw, &c_al, &c_ds, &c_dtb, &c_nw, &mut c_cs, &mut c_ss, nh, hd, ds, d_conv, ng, &mut c_mo1).unwrap();
            gpu.mamba2_ssd_step(&g_p1, &g_cw, &g_al, &g_ds, &g_dtb, &g_nw, &mut g_cs, &mut g_ss, nh, hd, ds, d_conv, ng, &mut g_mo1).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &c_mo1, &g_mo1) < 1e-3, "mamba2 decode parity");

            // Gated DeltaNet
            let gs = 3usize;
            let nkh = 2usize;
            let nvh = 4usize;
            let khd = 8usize;
            let vhd = 8usize;
            let gk = 4usize;
            let g_cdim = 2 * (nkh * khd) + (nvh * vhd);
            let g_qkv: Vec<f32> = (0..gs * g_cdim).map(|i| ((i % 21) as f32 - 10.0) * 0.06).collect();
            let g_zv: Vec<f32> = (0..gs * nvh * vhd).map(|i| ((i % 13) as f32 - 6.0) * 0.08).collect();
            let g_av: Vec<f32> = (0..gs * nvh).map(|i| (i as f32) * 0.1 - 0.2).collect();
            let g_bv: Vec<f32> = (0..gs * nvh).map(|i| (i as f32) * 0.05 + 0.1).collect();
            let g_cwv: Vec<f32> = (0..g_cdim * gk).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
            let g_alv = vec![-0.4f32; nvh];
            let g_dtbv = vec![0.15f32; nvh];
            let g_nwv = vec![1.0f32; vhd];

            let c_qkv = upload_f32_as(&cpu, &g_qkv, &[gs, g_cdim], DType::F32);
            let c_z = upload_f32_as(&cpu, &g_zv, &[gs, nvh * vhd], DType::F32);
            let c_a = upload_f32_as(&cpu, &g_av, &[gs, nvh], DType::F32);
            let c_b = upload_f32_as(&cpu, &g_bv, &[gs, nvh], DType::F32);
            let c_gcw = upload_f32_as(&cpu, &g_cwv, &[g_cdim, gk], DType::F32);
            let c_gal = upload_f32_as(&cpu, &g_alv, &[nvh], DType::F32);
            let c_gdtb = upload_f32_as(&cpu, &g_dtbv, &[nvh], DType::F32);
            let c_gnw = upload_f32_as(&cpu, &g_nwv, &[vhd], DType::F32);
            let mut c_gcs = cpu.alloc_zeros(Shape::from_dims(&[g_cdim, gk - 1]), DType::F32).unwrap();
            let mut c_gss = cpu.alloc_zeros(Shape::from_dims(&[nvh, khd, vhd]), DType::F32).unwrap();
            let mut c_go = cpu.alloc_zeros(Shape::from_dims(&[gs, nvh * vhd]), DType::F32).unwrap();
            cpu.gated_deltanet_step(&c_qkv, &c_z, &c_a, &c_b, &c_gcw, &c_gal, &c_gdtb, &c_gnw, &mut c_gcs, &mut c_gss, nkh, nvh, khd, vhd, gk, &mut c_go).unwrap();

            let gg_qkv = upload_f32_as(&gpu, &g_qkv, &[gs, g_cdim], DType::F32);
            let gg_z = upload_f32_as(&gpu, &g_zv, &[gs, nvh * vhd], DType::F32);
            let gg_a = upload_f32_as(&gpu, &g_av, &[gs, nvh], DType::F32);
            let gg_b = upload_f32_as(&gpu, &g_bv, &[gs, nvh], DType::F32);
            let gg_cw = upload_f32_as(&gpu, &g_cwv, &[g_cdim, gk], DType::F32);
            let gg_al = upload_f32_as(&gpu, &g_alv, &[nvh], DType::F32);
            let gg_dtb = upload_f32_as(&gpu, &g_dtbv, &[nvh], DType::F32);
            let gg_nw = upload_f32_as(&gpu, &g_nwv, &[vhd], DType::F32);
            let mut g_gcs = gpu.alloc_zeros(Shape::from_dims(&[g_cdim, gk - 1]), DType::F32).unwrap();
            let mut g_gss = gpu.alloc_zeros(Shape::from_dims(&[nvh, khd, vhd]), DType::F32).unwrap();
            let mut g_go = gpu.alloc_zeros(Shape::from_dims(&[gs, nvh * vhd]), DType::F32).unwrap();
            gpu.gated_deltanet_step(&gg_qkv, &gg_z, &gg_a, &gg_b, &gg_cw, &gg_al, &gg_dtb, &gg_nw, &mut g_gcs, &mut g_gss, nkh, nvh, khd, vhd, gk, &mut g_go).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &c_go, &g_go) < 1e-3, "gated_deltanet parity");

            // Lightning Linear Attention
            let ldim = nh * hd;
            let qkvg_v: Vec<f32> = (0..gs * 4 * ldim).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
            let sl_v: Vec<f32> = (0..nh).map(|h| 0.1 + h as f32 * 0.05).collect();
            let lnw_v = vec![1.0f32; hd];
            let c_qkvg = upload_f32_as(&cpu, &qkvg_v, &[gs, 4 * ldim], DType::F32);
            let c_slp = upload_f32_as(&cpu, &sl_v, &[nh], DType::F32);
            let c_lnw = upload_f32_as(&cpu, &lnw_v, &[hd], DType::F32);
            let mut c_ls = cpu.alloc_zeros(Shape::from_dims(&[nh, hd, hd]), DType::F32).unwrap();
            let mut c_lo = cpu.alloc_zeros(Shape::from_dims(&[gs, ldim]), DType::F32).unwrap();
            cpu.lightning_linear_attn_step(&c_qkvg, &c_slp, &c_lnw, &mut c_ls, nh, hd, &mut c_lo).unwrap();

            let g_qkvg = upload_f32_as(&gpu, &qkvg_v, &[gs, 4 * ldim], DType::F32);
            let g_slp = upload_f32_as(&gpu, &sl_v, &[nh], DType::F32);
            let g_lnw = upload_f32_as(&gpu, &lnw_v, &[hd], DType::F32);
            let mut g_ls = gpu.alloc_zeros(Shape::from_dims(&[nh, hd, hd]), DType::F32).unwrap();
            let mut g_lo = gpu.alloc_zeros(Shape::from_dims(&[gs, ldim]), DType::F32).unwrap();
            gpu.lightning_linear_attn_step(&g_qkvg, &g_slp, &g_lnw, &mut g_ls, nh, hd, &mut g_lo).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &c_lo, &g_lo) < 1e-3, "lightning linear attn parity");
        }
    }

    #[test]
    fn parity_cuda_sampling_bitmask_and_async_overlap() {
        let cpu = CpuBackend::new();
        let gpu = CudaBackend::new(0).unwrap();
        assert!(gpu.supports_async_steps());

        let b = 2usize;
        let v = 257usize;
        let h_stride = 4usize;
        let mask_words = v.div_ceil(32);
        let logits_data: Vec<f32> = (0..b * v).map(|i| ((i % 29) as f32 - 14.0) * 0.35).collect();
        let h_toks = vec![3u32, 17, 105, u32::MAX, 0, 255, 42, u32::MAX];
        let h_cnts = vec![2u32, 1, 4, 0, 3, 1, 2, 0];
        let rep = vec![1.25f32, 1.15f32];
        let freq = vec![0.3f32, 0.0f32];
        let pres = vec![0.4f32, 0.5f32];
        let mut bitmask = vec![0u32; b * mask_words];
        for bi in 0..b {
            for vi in 0..v {
                if (vi + bi) % 3 == 0 {
                    bitmask[bi * mask_words + (vi >> 5)] |= 1u32 << (vi & 31);
                }
            }
        }

        for dt in [DType::F32, DType::F16] {
            let mut cl = upload_f32_as(&cpu, &logits_data, &[b, v], dt);
            let cht = cpu.from_host_bytes(bytemuck::cast_slice(&h_toks), Shape::from_dims(&[b, h_stride]), DType::U32).unwrap();
            let chc = cpu.from_host_bytes(bytemuck::cast_slice(&h_cnts), Shape::from_dims(&[b, h_stride]), DType::U32).unwrap();
            let crep = cpu.from_host_bytes(bytemuck::cast_slice(&rep), Shape::from_dims(&[b]), DType::F32).unwrap();
            let cfreq = cpu.from_host_bytes(bytemuck::cast_slice(&freq), Shape::from_dims(&[b]), DType::F32).unwrap();
            let cpres = cpu.from_host_bytes(bytemuck::cast_slice(&pres), Shape::from_dims(&[b]), DType::F32).unwrap();
            let cmask = cpu.from_host_bytes(bytemuck::cast_slice(&bitmask), Shape::from_dims(&[b, mask_words]), DType::U32).unwrap();
            cpu.apply_sampling_penalties(&mut cl, &cht, &chc, &crep, &cfreq, &cpres).unwrap();
            cpu.apply_token_bitmask(&mut cl, &cmask).unwrap();

            let mut gl = upload_f32_as(&gpu, &logits_data, &[b, v], dt);
            let ght = gpu.from_host_bytes(bytemuck::cast_slice(&h_toks), Shape::from_dims(&[b, h_stride]), DType::U32).unwrap();
            let ghc = gpu.from_host_bytes(bytemuck::cast_slice(&h_cnts), Shape::from_dims(&[b, h_stride]), DType::U32).unwrap();
            let grep = gpu.from_host_bytes(bytemuck::cast_slice(&rep), Shape::from_dims(&[b]), DType::F32).unwrap();
            let gfreq = gpu.from_host_bytes(bytemuck::cast_slice(&freq), Shape::from_dims(&[b]), DType::F32).unwrap();
            let gpres = gpu.from_host_bytes(bytemuck::cast_slice(&pres), Shape::from_dims(&[b]), DType::F32).unwrap();
            let gmask = gpu.from_host_bytes(bytemuck::cast_slice(&bitmask), Shape::from_dims(&[b, mask_words]), DType::U32).unwrap();
            gpu.apply_sampling_penalties(&mut gl, &ght, &ghc, &grep, &gfreq, &gpres).unwrap();
            gpu.apply_token_bitmask(&mut gl, &gmask).unwrap();

            let cb = cpu.copy_to_host(&cl).unwrap();
            let gb = gpu.copy_to_host(&gl).unwrap();
            for i in 0..b * v {
                let cv = read_f32_elem(&cb, i, dt);
                let gv = read_f32_elem(&gb, i, dt);
                if cv == f32::NEG_INFINITY {
                    assert_eq!(gv, f32::NEG_INFINITY, "mask mismatch idx={i}");
                } else {
                    let tol = if dt == DType::F32 { 1e-4 } else { 5e-2 };
                    assert!((cv - gv).abs() < tol, "penalty diff idx={i} cv={cv} gv={gv}");
                }
            }
        }

        // Radix sample_logits parity (greedy + top-k/top-p/min-p)
        let sb = 3usize;
        let sv = 1024usize;
        let mut s_logits = vec![-20.0f32; sb * sv];
        s_logits[713] = 5.5;
        s_logits[100] = 5.2;
        s_logits[sv + 10] = 6.0;
        s_logits[sv + 20] = 5.5;
        s_logits[sv + 30] = 5.0;
        s_logits[sv + 40] = 4.5;
        s_logits[2 * sv + 900] = 8.0;
        s_logits[2 * sv + 901] = 7.6;

        let cl = upload_f32_as(&cpu, &s_logits, &[sb, sv], DType::F32);
        let gl = upload_f32_as(&gpu, &s_logits, &[sb, sv], DType::F32);
        let temps = vec![0.0f32, 0.8, 1.0];
        let top_ks = vec![0u32, 16, 0];
        let top_ps = vec![1.0f32, 0.9, 0.9];
        let min_ps = vec![0.0f32, 0.05, 0.25];
        let seeds = vec![42u64, 43, 44];

        let mut co = cpu.alloc_zeros(Shape::from_dims(&[sb]), DType::U32).unwrap();
        let mut go = gpu.alloc_zeros(Shape::from_dims(&[sb]), DType::U32).unwrap();
        cpu.sample_logits(
            &cl,
            &cpu.from_host_bytes(bytemuck::cast_slice(&temps), Shape::from_dims(&[sb]), DType::F32).unwrap(),
            &cpu.from_host_bytes(bytemuck::cast_slice(&top_ks), Shape::from_dims(&[sb]), DType::U32).unwrap(),
            &cpu.from_host_bytes(bytemuck::cast_slice(&top_ps), Shape::from_dims(&[sb]), DType::F32).unwrap(),
            &cpu.from_host_bytes(bytemuck::cast_slice(&min_ps), Shape::from_dims(&[sb]), DType::F32).unwrap(),
            &cpu.from_host_bytes(bytemuck::cast_slice(&seeds), Shape::from_dims(&[sb]), DType::I64).unwrap(),
            &mut co,
        ).unwrap();
        gpu.sample_logits(
            &gl,
            &gpu.from_host_bytes(bytemuck::cast_slice(&temps), Shape::from_dims(&[sb]), DType::F32).unwrap(),
            &gpu.from_host_bytes(bytemuck::cast_slice(&top_ks), Shape::from_dims(&[sb]), DType::U32).unwrap(),
            &gpu.from_host_bytes(bytemuck::cast_slice(&top_ps), Shape::from_dims(&[sb]), DType::F32).unwrap(),
            &gpu.from_host_bytes(bytemuck::cast_slice(&min_ps), Shape::from_dims(&[sb]), DType::F32).unwrap(),
            &gpu.from_host_bytes(bytemuck::cast_slice(&seeds), Shape::from_dims(&[sb]), DType::I64).unwrap(),
            &mut go,
        ).unwrap();
        let c_ids: Vec<u32> = bytemuck::cast_slice(&cpu.copy_to_host(&co).unwrap()).to_vec();
        let g_ids: Vec<u32> = bytemuck::cast_slice(&gpu.copy_to_host(&go).unwrap()).to_vec();
        assert_eq!(c_ids[0], 713);
        assert_eq!(c_ids, g_ids, "sample_logits CUDA vs CPU mismatch");

        // Large vocab V=151936 Split-V + Rejection sampling parity
        let big_v = 151936usize;
        let big_b = 3usize;
        let mut big_logits = vec![-30.0f32; big_b * big_v];
        big_logits[70001] = 7.5;
        big_logits[123] = 7.1;
        big_logits[big_v + 40000] = 6.2;
        big_logits[big_v + 80000] = 5.9;
        big_logits[big_v + 120000] = 5.4;
        big_logits[big_v + 150000] = 4.9;
        let b_temps = vec![0.0f32, 0.85, 1.0];
        let b_ks = vec![0u32, 4, 32];
        let b_ps = vec![1.0f32, 0.95, 0.9];
        let b_mps = vec![0.0f32, 0.05, 0.05];
        let b_seeds = vec![11u64, 777, 999];
        let cbl = upload_f32_as(&cpu, &big_logits, &[big_b, big_v], DType::F32);
        let gbl = upload_f32_as(&gpu, &big_logits, &[big_b, big_v], DType::F32);
        let mut cbo = cpu.alloc_zeros(Shape::from_dims(&[big_b]), DType::U32).unwrap();
        let mut gbo = gpu.alloc_zeros(Shape::from_dims(&[big_b]), DType::U32).unwrap();
        cpu.sample_logits(
            &cbl,
            &cpu.from_host_bytes(bytemuck::cast_slice(&b_temps), Shape::from_dims(&[big_b]), DType::F32).unwrap(),
            &cpu.from_host_bytes(bytemuck::cast_slice(&b_ks), Shape::from_dims(&[big_b]), DType::U32).unwrap(),
            &cpu.from_host_bytes(bytemuck::cast_slice(&b_ps), Shape::from_dims(&[big_b]), DType::F32).unwrap(),
            &cpu.from_host_bytes(bytemuck::cast_slice(&b_mps), Shape::from_dims(&[big_b]), DType::F32).unwrap(),
            &cpu.from_host_bytes(bytemuck::cast_slice(&b_seeds), Shape::from_dims(&[big_b]), DType::I64).unwrap(),
            &mut cbo,
        ).unwrap();
        gpu.sample_logits(
            &gbl,
            &gpu.from_host_bytes(bytemuck::cast_slice(&b_temps), Shape::from_dims(&[big_b]), DType::F32).unwrap(),
            &gpu.from_host_bytes(bytemuck::cast_slice(&b_ks), Shape::from_dims(&[big_b]), DType::U32).unwrap(),
            &gpu.from_host_bytes(bytemuck::cast_slice(&b_ps), Shape::from_dims(&[big_b]), DType::F32).unwrap(),
            &gpu.from_host_bytes(bytemuck::cast_slice(&b_mps), Shape::from_dims(&[big_b]), DType::F32).unwrap(),
            &gpu.from_host_bytes(bytemuck::cast_slice(&b_seeds), Shape::from_dims(&[big_b]), DType::I64).unwrap(),
            &mut gbo,
        ).unwrap();
        let c_big: Vec<u32> = bytemuck::cast_slice(&cpu.copy_to_host(&cbo).unwrap()).to_vec();
        let g_big: Vec<u32> = bytemuck::cast_slice(&gpu.copy_to_host(&gbo).unwrap()).to_vec();
        assert_eq!(g_big[0], 70001);
        assert_eq!(g_big[1], c_big[1]);
        assert!((g_big[2] as usize) < big_v);

        // 4-step async overlap loop
        let a_dat = vec![1.0f32; sb * sv];
        let w_dat = vec![0.01f32; sv * sv];
        let gw = gpu.from_host_bytes(bytemuck::cast_slice(&w_dat), Shape::from_dims(&[sv, sv]), DType::F32).unwrap();
        let gt = gpu.from_host_bytes(bytemuck::cast_slice(&temps), Shape::from_dims(&[sb]), DType::F32).unwrap();
        let gk = gpu.from_host_bytes(bytemuck::cast_slice(&top_ks), Shape::from_dims(&[sb]), DType::U32).unwrap();
        let gp = gpu.from_host_bytes(bytemuck::cast_slice(&top_ps), Shape::from_dims(&[sb]), DType::F32).unwrap();
        let gmp = gpu.from_host_bytes(bytemuck::cast_slice(&min_ps), Shape::from_dims(&[sb]), DType::F32).unwrap();
        let gs = gpu.from_host_bytes(bytemuck::cast_slice(&seeds), Shape::from_dims(&[sb]), DType::I64).unwrap();
        let mut prev: Option<(Box<dyn rinfer_core::StepHandle>, Tensor)> = None;
        for step in 0..4usize {
            gpu.begin_step().unwrap();
            let mut ga = gpu.alloc(Shape::from_dims(&[sb, sv]), DType::F32).unwrap();
            let mut stepped = a_dat.clone();
            stepped[0] += step as f32;
            gpu.write_host_bytes_unsynced(&mut ga, bytemuck::cast_slice(&stepped)).unwrap();
            let mut out_m = gpu.alloc(Shape::from_dims(&[sb, sv]), DType::F32).unwrap();
            gpu.matmul(&ga, &gw, &mut out_m).unwrap();
            let mut tok_out = gpu.alloc(Shape::from_dims(&[sb]), DType::U32).unwrap();
            gpu.sample_logits(&out_m, &gt, &gk, &gp, &gmp, &gs, &mut tok_out).unwrap();
            let handle = gpu.commit_step_async().unwrap();
            if let Some((ph, pt)) = prev.take() {
                ph.wait().unwrap();
                let res_b = gpu.copy_to_host_unsynced(&pt).unwrap();
                assert_eq!(res_b.len(), sb * 4);
            }
            prev = Some((handle, tok_out));
        }
        if let Some((ph, pt)) = prev.take() {
            ph.wait().unwrap();
            let res_b = gpu.copy_to_host_unsynced(&pt).unwrap();
            assert_eq!(res_b.len(), sb * 4);
        }
    }

    #[test]
    fn parity_cuda_tree_attention_and_compact_kv_slots() {
        let cpu = CpuBackend::new();
        let gpu = CudaBackend::new(0).unwrap();

        let num_blocks = 8usize;
        let block_size = 8usize;
        let num_q_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 64usize;
        let prefix_len = 12usize;
        let n_tree = 6usize;
        let parents = [-1i32, 0, 0, 1, 2, 3];
        let mask_words = n_tree.div_ceil(32);
        let mut mask = vec![0u32; n_tree * mask_words];
        for i in 0..n_tree {
            let mut cur = i as i32;
            while cur >= 0 {
                let j = cur as usize;
                mask[i * mask_words + (j >> 5)] |= 1u32 << (j & 31);
                cur = parents[j];
            }
        }
        let bt_vals = vec![2i32, 0, 5, 1];

        for dt in [DType::F32, DType::F16] {
            let kc_data: Vec<f32> = (0..num_blocks * num_kv_heads * block_size * head_dim)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.08)
                .collect();
            let vc_data: Vec<f32> = (0..num_blocks * num_kv_heads * block_size * head_dim)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.07)
                .collect();
            let q_data: Vec<f32> = (0..n_tree * num_q_heads * head_dim)
                .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
                .collect();

            let cq = upload_f32_as(&cpu, &q_data, &[n_tree, num_q_heads, head_dim], dt);
            let ckc = upload_f32_as(&cpu, &kc_data, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
            let cvc = upload_f32_as(&cpu, &vc_data, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
            let cbt = cpu.from_host_bytes(bytemuck::cast_slice(&bt_vals), Shape::from_dims(&[1, bt_vals.len()]), DType::I32).unwrap();
            let cmask = cpu.from_host_bytes(bytemuck::cast_slice(&mask), Shape::from_dims(&[n_tree, mask_words]), DType::U32).unwrap();
            let mut cout = cpu.alloc_zeros(Shape::from_dims(&[n_tree, num_q_heads, head_dim]), dt).unwrap();
            cpu.paged_attention_tree(&cq, &ckc, &cvc, &cbt, prefix_len, &cmask, 1.0 / (head_dim as f32).sqrt(), None, None, None, &mut cout).unwrap();

            let gq = upload_f32_as(&gpu, &q_data, &[n_tree, num_q_heads, head_dim], dt);
            let gkc = upload_f32_as(&gpu, &kc_data, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
            let gvc = upload_f32_as(&gpu, &vc_data, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
            let gbt = gpu.from_host_bytes(bytemuck::cast_slice(&bt_vals), Shape::from_dims(&[1, bt_vals.len()]), DType::I32).unwrap();
            let gmask = gpu.from_host_bytes(bytemuck::cast_slice(&mask), Shape::from_dims(&[n_tree, mask_words]), DType::U32).unwrap();
            let mut gout = gpu.alloc_zeros(Shape::from_dims(&[n_tree, num_q_heads, head_dim]), dt).unwrap();
            gpu.paged_attention_tree(&gq, &gkc, &gvc, &gbt, prefix_len, &gmask, 1.0 / (head_dim as f32).sqrt(), None, None, None, &mut gout).unwrap();

            let diff = max_abs_diff(&cpu, &gpu, &cout, &gout);
            let tol = if dt == DType::F32 { 1e-4 } else { 5e-3 };
            assert!(diff < tol, "cuda tree attention dt={dt} diff={diff}");
        }

        let kc_data: Vec<f32> = (0..num_blocks * num_kv_heads * block_size * head_dim).map(|i| i as f32 * 0.01).collect();
        let vc_data: Vec<f32> = kc_data.iter().map(|v| -v).collect();
        let mla_dummy = [0.0f32];
        let mut c_ks = vec![
            upload_f32_as(&cpu, &kc_data, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F16),
            upload_f32_as(&cpu, &kc_data[..num_blocks * block_size * head_dim], &[num_blocks, 1, block_size, head_dim], DType::F16),
        ];
        let mut c_vs = vec![
            upload_f32_as(&cpu, &vc_data, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F16),
            upload_f32_as(&cpu, &mla_dummy, &[1, 1, 1, 1], DType::F16),
        ];
        let mut g_ks = vec![
            upload_f32_as(&gpu, &kc_data, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F16),
            upload_f32_as(&gpu, &kc_data[..num_blocks * block_size * head_dim], &[num_blocks, 1, block_size, head_dim], DType::F16),
        ];
        let mut g_vs = vec![
            upload_f32_as(&gpu, &vc_data, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F16),
            upload_f32_as(&gpu, &mla_dummy, &[1, 1, 1, 1], DType::F16),
        ];
        let src_slots = [5i32, 7, 6];
        let dst_slots = [6i32, 5, 7];
        cpu.compact_kv_slots(&mut c_ks, &mut c_vs, &src_slots, &dst_slots).unwrap();
        gpu.compact_kv_slots(&mut g_ks, &mut g_vs, &src_slots, &dst_slots).unwrap();
        assert_eq!(cpu.copy_to_host(&c_ks[0]).unwrap(), gpu.copy_to_host(&g_ks[0]).unwrap());
        assert_eq!(cpu.copy_to_host(&c_vs[0]).unwrap(), gpu.copy_to_host(&g_vs[0]).unwrap());
        assert_eq!(cpu.copy_to_host(&c_ks[1]).unwrap(), gpu.copy_to_host(&g_ks[1]).unwrap());
    }

    #[test]
    fn parity_cuda_marlin_w4a16_and_nvfp4_all_shapes() {
        let cpu = CpuBackend::new();
        let gpu = CudaBackend::new(0).unwrap();

        // 1. Marlin W4A16 Tensor-Core path (m > 8, K % 64 == 0, N % 64 == 0, gs % 32 == 0)
        // including cache-hit second pass and Split-K (K >= 2048)
        for (m, n, k, gs) in [(16usize, 128usize, 128usize, 64usize), (16, 64, 2048, 64)] {
            let ng = k / gs;
            let n8 = n / 8;
            let k8 = k / 8;
            let a_vals: Vec<f32> = (0..m * k).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
            let ca = upload_f32_as(&cpu, &a_vals, &[m, k], DType::F16);
            let ga = upload_f32_as(&gpu, &a_vals, &[m, k], DType::F16);

            // AWQ Int4
            let awq_qw: Vec<u32> = (0..k * n8).map(|i| 0x1357_2468u32.wrapping_add(i as u32 * 17)).collect();
            let awq_qz: Vec<u32> = vec![0x8888_8888u32; ng * n8];
            let awq_sc: Vec<f32> = (0..ng * n).map(|i| 0.02 + ((i % 7) as f32) * 0.005).collect();
            let cw_awq = QuantizedTensor::AwqInt4 {
                qweight: cpu.from_host_bytes(bytemuck::cast_slice(&awq_qw), Shape::from_dims(&[k, n8]), DType::U32).unwrap(),
                qzeros: cpu.from_host_bytes(bytemuck::cast_slice(&awq_qz), Shape::from_dims(&[ng, n8]), DType::U32).unwrap(),
                scales: upload_f32_as(&cpu, &awq_sc, &[ng, n], DType::F16),
                group_size: gs,
                out_features: n,
                in_features: k,
            };
            let gw_awq = QuantizedTensor::AwqInt4 {
                qweight: gpu.from_host_bytes(bytemuck::cast_slice(&awq_qw), Shape::from_dims(&[k, n8]), DType::U32).unwrap(),
                qzeros: gpu.from_host_bytes(bytemuck::cast_slice(&awq_qz), Shape::from_dims(&[ng, n8]), DType::U32).unwrap(),
                scales: upload_f32_as(&gpu, &awq_sc, &[ng, n], DType::F16),
                group_size: gs,
                out_features: n,
                in_features: k,
            };
            let mut co = cpu.alloc_zeros(Shape::from_dims(&[m, n]), DType::F16).unwrap();
            let mut go = gpu.alloc_zeros(Shape::from_dims(&[m, n]), DType::F16).unwrap();
            cpu.quant_matmul(&ca, &cw_awq, &mut co).unwrap();
            gpu.quant_matmul(&ga, &gw_awq, &mut go).unwrap();
            let tol = if k >= 2048 { 0.25 } else { 5e-2 };
            assert!(max_abs_diff(&cpu, &gpu, &co, &go) < tol, "marlin awq k={k}");
            // Repeat to exercise MarlinWeightCache hit
            gpu.quant_matmul(&ga, &gw_awq, &mut go).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &co, &go) < tol, "marlin awq cached k={k}");

            // GPTQ Int4 (g_idx = None) on k=128
            if k == 128 {
                let gptq_qw: Vec<u32> = (0..k8 * n).map(|i| 0x7654_3210u32.wrapping_add(i as u32 * 31)).collect();
                let gptq_qz: Vec<u32> = vec![0x7777_7777u32; ng * n8];
                let cw_gptq = QuantizedTensor::GptqInt4 {
                    qweight: cpu.from_host_bytes(bytemuck::cast_slice(&gptq_qw), Shape::from_dims(&[k8, n]), DType::U32).unwrap(),
                    qzeros: cpu.from_host_bytes(bytemuck::cast_slice(&gptq_qz), Shape::from_dims(&[ng, n8]), DType::U32).unwrap(),
                    scales: upload_f32_as(&cpu, &awq_sc, &[ng, n], DType::F16),
                    g_idx: None,
                    group_size: gs,
                    out_features: n,
                    in_features: k,
                };
                let gw_gptq = QuantizedTensor::GptqInt4 {
                    qweight: gpu.from_host_bytes(bytemuck::cast_slice(&gptq_qw), Shape::from_dims(&[k8, n]), DType::U32).unwrap(),
                    qzeros: gpu.from_host_bytes(bytemuck::cast_slice(&gptq_qz), Shape::from_dims(&[ng, n8]), DType::U32).unwrap(),
                    scales: upload_f32_as(&gpu, &awq_sc, &[ng, n], DType::F16),
                    g_idx: None,
                    group_size: gs,
                    out_features: n,
                    in_features: k,
                };
                cpu.quant_matmul(&ca, &cw_gptq, &mut co).unwrap();
                gpu.quant_matmul(&ga, &gw_gptq, &mut go).unwrap();
                assert!(max_abs_diff(&cpu, &gpu, &co, &go) < 5e-2, "marlin gptq");
            }

            // AffineInt4 (F16 and BF16 scales/biases)
            let aff_qw: Vec<u32> = (0..n * k8).map(|i| 0x1357_9BDFu32.wrapping_add(i as u32 * 13)).collect();
            let aff_sc: Vec<f32> = (0..n * ng).map(|i| 0.015 + ((i % 5) as f32) * 0.004).collect();
            let aff_bi: Vec<f32> = (0..n * ng).map(|i| -0.1 + ((i % 4) as f32) * 0.03).collect();
            for sb_dt in [DType::F16, DType::BF16] {
                let cw_aff = QuantizedTensor::AffineInt4 {
                    qweight: cpu.from_host_bytes(bytemuck::cast_slice(&aff_qw), Shape::from_dims(&[n, k8]), DType::U32).unwrap(),
                    scales: upload_f32_as(&cpu, &aff_sc, &[n, ng], sb_dt),
                    biases: upload_f32_as(&cpu, &aff_bi, &[n, ng], sb_dt),
                    group_size: gs,
                    out_features: n,
                    in_features: k,
                };
                let gw_aff = QuantizedTensor::AffineInt4 {
                    qweight: gpu.from_host_bytes(bytemuck::cast_slice(&aff_qw), Shape::from_dims(&[n, k8]), DType::U32).unwrap(),
                    scales: upload_f32_as(&gpu, &aff_sc, &[n, ng], sb_dt),
                    biases: upload_f32_as(&gpu, &aff_bi, &[n, ng], sb_dt),
                    group_size: gs,
                    out_features: n,
                    in_features: k,
                };
                cpu.quant_matmul(&ca, &cw_aff, &mut co).unwrap();
                gpu.quant_matmul(&ga, &gw_aff, &mut go).unwrap();
                assert!(max_abs_diff(&cpu, &gpu, &co, &go) < tol, "marlin affine4 k={k} sb={sb_dt}");
            }
        }

        // 2. NVFP4 across F32/F16/BF16 and m in [1, 4, 16, 33] with non-multiple-of-32 n=67
        let n = 67usize;
        let k = 128usize;
        let qd: Vec<u8> = (0..n * (k / 2)).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
        let valid_e4m3 = [0x34u8, 0x38, 0x3C, 0x40, 0x44];
        let sc: Vec<u8> = (0..n * (k / 16)).map(|i| valid_e4m3[i % valid_e4m3.len()]).collect();
        let cw_nv = QuantizedTensor::NvFp4 {
            qdata: cpu.from_host_bytes(&qd, Shape::from_dims(&[n, k / 2]), DType::U8).unwrap(),
            block_scales: cpu.from_host_bytes(&sc, Shape::from_dims(&[n, k / 16]), DType::F8E4M3).unwrap(),
            tensor_scale: 0.125,
            out_features: n,
            in_features: k,
        };
        let gw_nv = QuantizedTensor::NvFp4 {
            qdata: gpu.from_host_bytes(&qd, Shape::from_dims(&[n, k / 2]), DType::U8).unwrap(),
            block_scales: gpu.from_host_bytes(&sc, Shape::from_dims(&[n, k / 16]), DType::F8E4M3).unwrap(),
            tensor_scale: 0.125,
            out_features: n,
            in_features: k,
        };
        for dt in [DType::F32, DType::F16, DType::BF16] {
            for m in [1usize, 4, 16, 33] {
                let a_vals: Vec<f32> = (0..m * k).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
                let ca = upload_f32_as(&cpu, &a_vals, &[m, k], dt);
                let ga = upload_f32_as(&gpu, &a_vals, &[m, k], dt);
                let mut co = cpu.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                let mut go = gpu.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                cpu.quant_matmul(&ca, &cw_nv, &mut co).unwrap();
                gpu.quant_matmul(&ga, &gw_nv, &mut go).unwrap();
                let tol = if dt == DType::F32 { 2e-2 } else { 6e-2 };
                assert!(max_abs_diff(&cpu, &gpu, &co, &go) < tol, "nvfp4 dt={dt} m={m}");
            }
        }
    }

    #[test]
    fn parity_cuda_flash_prefill_tc_and_vec_decode() {
        let cpu = CpuBackend::new();
        let gpu = CudaBackend::new(0).unwrap();

        // 1. flash_attention_prefill_tc (total_q=80 >= 16, head_dim in {64, 128}, F16/BF16 KV, sw + softcap)
        for dt in [DType::F16, DType::BF16] {
            for head_dim in [64usize, 128usize] {
                let block_size = 16usize;
                let num_q_heads = 4usize;
                let num_kv_heads = 2usize;
                let seq_lens_v = vec![64i32, 40];
                let q_lens = [48usize, 32];
                let total_q = q_lens[0] + q_lens[1];
                let q_starts_v = vec![0i32, q_lens[0] as i32, total_q as i32];
                let max_num_blocks = 4usize;
                let num_blocks = 8usize;
                let bt_vals = vec![0i32, 2, 4, 6, 1, 3, 5, 7];

                let kc_vals: Vec<f32> = (0..num_blocks * num_kv_heads * block_size * head_dim)
                    .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
                    .collect();
                let vc_vals: Vec<f32> = (0..num_blocks * num_kv_heads * block_size * head_dim)
                    .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
                    .collect();
                let q_vals: Vec<f32> = (0..total_q * num_q_heads * head_dim)
                    .map(|i| ((i % 17) as f32 - 8.0) * 0.06)
                    .collect();

                let cq = upload_f32_as(&cpu, &q_vals, &[total_q, num_q_heads, head_dim], dt);
                let ckc = upload_f32_as(&cpu, &kc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
                let cvc = upload_f32_as(&cpu, &vc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
                let cbt = cpu.from_host_bytes(bytemuck::cast_slice(&bt_vals), Shape::from_dims(&[2, max_num_blocks]), DType::I32).unwrap();
                let cqs = cpu.from_host_bytes(bytemuck::cast_slice(&q_starts_v), Shape::from_dims(&[3]), DType::I32).unwrap();
                let csl = cpu.from_host_bytes(bytemuck::cast_slice(&seq_lens_v), Shape::from_dims(&[2]), DType::I32).unwrap();
                let mut cout = cpu.alloc_zeros(Shape::from_dims(&[total_q, num_q_heads, head_dim]), dt).unwrap();
                cpu.paged_attention_prefill(&cq, &ckc, &cvc, &cbt, &cqs, &csl, 1.0 / (head_dim as f32).sqrt(), Some(24), Some(30.0), None, &mut cout).unwrap();

                let gq = upload_f32_as(&gpu, &q_vals, &[total_q, num_q_heads, head_dim], dt);
                let gkc = upload_f32_as(&gpu, &kc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
                let gvc = upload_f32_as(&gpu, &vc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
                let gbt = gpu.from_host_bytes(bytemuck::cast_slice(&bt_vals), Shape::from_dims(&[2, max_num_blocks]), DType::I32).unwrap();
                let gqs = gpu.from_host_bytes(bytemuck::cast_slice(&q_starts_v), Shape::from_dims(&[3]), DType::I32).unwrap();
                let gsl = gpu.from_host_bytes(bytemuck::cast_slice(&seq_lens_v), Shape::from_dims(&[2]), DType::I32).unwrap();
                let mut gout = gpu.alloc_zeros(Shape::from_dims(&[total_q, num_q_heads, head_dim]), dt).unwrap();

                for use_hint in [true, false] {
                    gpu.set_step_attention_hints(if use_hint {
                        rinfer_core::StepAttentionHints {
                            decode_max_ctx: None,
                            prefill_max_q_len: Some(48),
                            prefill_num_seqs: Some(2),
                        }
                    } else {
                        rinfer_core::StepAttentionHints::default()
                    });
                    gpu.paged_attention_prefill(&gq, &gkc, &gvc, &gbt, &gqs, &gsl, 1.0 / (head_dim as f32).sqrt(), Some(24), Some(30.0), None, &mut gout).unwrap();
                    let diff = max_abs_diff(&cpu, &gpu, &cout, &gout);
                    let tol = if dt == DType::F16 { 1e-2 } else { 3e-2 };
                    assert!(diff < tol, "cuda flash_prefill_tc dt={dt} d={head_dim} hint={use_hint}: diff={diff}");
                }
            }
        }

        // 2. paged_attention_v2_vec fixed-split (num_seqs=1) and paged_attention_v1_vec multi-warp (num_seqs=16)
        for dt in [DType::F16, DType::BF16] {
            for head_dim in [64usize, 128usize, 256usize] {
                for ctx_len in [1usize, 33usize, 96usize, 129usize, 513usize, 640usize] {
                    let block_size = 16usize;
                    let blocks_per_seq = ctx_len.div_ceil(block_size);
                    let num_blocks = blocks_per_seq;
                    let num_q_heads = 4usize;
                    let num_kv_heads = 2usize;
                    let kc_vals: Vec<f32> = (0..num_blocks * num_kv_heads * block_size * head_dim)
                        .map(|i| ((i % 29) as f32 - 14.0) * 0.04)
                        .collect();
                    let vc_vals: Vec<f32> = (0..num_blocks * num_kv_heads * block_size * head_dim)
                        .map(|i| ((i % 17) as f32 - 8.0) * 0.04)
                        .collect();
                    let ckc = upload_f32_as(&cpu, &kc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
                    let cvc = upload_f32_as(&cpu, &vc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
                    let gkc = upload_f32_as(&gpu, &kc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
                    let gvc = upload_f32_as(&gpu, &vc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], dt);

                    for num_seqs in [1usize, 16usize] {
                        if num_seqs == 16 && (head_dim != 128 || !matches!(ctx_len, 33 | 129)) {
                            continue;
                        }
                        let mut bt_vals = Vec::with_capacity(num_seqs * blocks_per_seq);
                        for s in 0..num_seqs {
                            for b in 0..blocks_per_seq {
                                bt_vals.push(((blocks_per_seq - 1 - b + s) % num_blocks) as i32);
                            }
                        }
                        let cl_vals = vec![ctx_len as i32; num_seqs];
                        let q_vals: Vec<f32> = (0..num_seqs * num_q_heads * head_dim)
                            .map(|i| ((i % 13) as f32 - 6.0) * 0.06)
                            .collect();

                        let cq = upload_f32_as(&cpu, &q_vals, &[num_seqs, num_q_heads, head_dim], dt);
                        let cbt = cpu.from_host_bytes(bytemuck::cast_slice(&bt_vals), Shape::from_dims(&[num_seqs, blocks_per_seq]), DType::I32).unwrap();
                        let ccl = cpu.from_host_bytes(bytemuck::cast_slice(&cl_vals), Shape::from_dims(&[num_seqs]), DType::I32).unwrap();
                        let mut cout = cpu.alloc_zeros(Shape::from_dims(&[num_seqs, num_q_heads, head_dim]), dt).unwrap();
                        cpu.paged_attention_decode(&cq, &ckc, &cvc, &cbt, &ccl, 1.0 / (head_dim as f32).sqrt(), None, None, None, &mut cout).unwrap();

                        let gq = upload_f32_as(&gpu, &q_vals, &[num_seqs, num_q_heads, head_dim], dt);
                        let gbt = gpu.from_host_bytes(bytemuck::cast_slice(&bt_vals), Shape::from_dims(&[num_seqs, blocks_per_seq]), DType::I32).unwrap();
                        let gcl = gpu.from_host_bytes(bytemuck::cast_slice(&cl_vals), Shape::from_dims(&[num_seqs]), DType::I32).unwrap();
                        let mut gout = gpu.alloc_zeros(Shape::from_dims(&[num_seqs, num_q_heads, head_dim]), dt).unwrap();

                        for use_hint in [true, false] {
                            gpu.set_step_attention_hints(if use_hint {
                                rinfer_core::StepAttentionHints {
                                    decode_max_ctx: Some(ctx_len),
                                    prefill_max_q_len: None,
                                    prefill_num_seqs: None,
                                }
                            } else {
                                rinfer_core::StepAttentionHints::default()
                            });
                            gpu.paged_attention_decode(&gq, &gkc, &gvc, &gbt, &gcl, 1.0 / (head_dim as f32).sqrt(), None, None, None, &mut gout).unwrap();
                            let diff = max_abs_diff(&cpu, &gpu, &cout, &gout);
                            let tol = if dt == DType::F16 { 1e-2 } else { 3e-2 };
                            assert!(diff < tol, "cuda paged_attn_vec dt={dt} d={head_dim} seqs={num_seqs} ctx={ctx_len} hint={use_hint}: diff={diff}");
                        }
                    }
                }
            }
        }

        // 3. Vectorized F8E4M3 KV cache decode parity (odd ctx_len across v1_vec and v2_vec)
        for head_dim in [64usize, 128usize, 256usize] {
            for ctx_len in [33usize, 129usize, 513usize] {
                let block_size = 16usize;
                let num_blocks = ctx_len.div_ceil(block_size);
                let num_q_heads = 4usize;
                let num_kv_heads = 2usize;
                let bt_vals: Vec<i32> = (0..num_blocks as i32).rev().collect();
                let kc_vals: Vec<f32> = (0..num_blocks * num_kv_heads * block_size * head_dim)
                    .map(|i| ((i % 29) as f32 - 14.0) * 0.04)
                    .collect();
                let vc_vals: Vec<f32> = (0..num_blocks * num_kv_heads * block_size * head_dim)
                    .map(|i| ((i % 17) as f32 - 8.0) * 0.04)
                    .collect();
                let q_vals: Vec<f32> = (0..num_q_heads * head_dim)
                    .map(|i| ((i % 13) as f32 - 6.0) * 0.06)
                    .collect();

                let cq = upload_f32_as(&cpu, &q_vals, &[1, num_q_heads, head_dim], DType::BF16);
                let ckc = upload_f32_as(&cpu, &kc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F8E4M3);
                let cvc = upload_f32_as(&cpu, &vc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F8E4M3);
                let cbt = cpu.from_host_bytes(bytemuck::cast_slice(&bt_vals), Shape::from_dims(&[1, num_blocks]), DType::I32).unwrap();
                let ccl = cpu.from_host_bytes(bytemuck::cast_slice(&[ctx_len as i32]), Shape::from_dims(&[1]), DType::I32).unwrap();
                let mut cout = cpu.alloc_zeros(Shape::from_dims(&[1, num_q_heads, head_dim]), DType::BF16).unwrap();
                cpu.paged_attention_decode(&cq, &ckc, &cvc, &cbt, &ccl, 1.0 / (head_dim as f32).sqrt(), None, None, None, &mut cout).unwrap();

                let gq = upload_f32_as(&gpu, &q_vals, &[1, num_q_heads, head_dim], DType::BF16);
                let gkc = upload_f32_as(&gpu, &kc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F8E4M3);
                let gvc = upload_f32_as(&gpu, &vc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F8E4M3);
                let gbt = gpu.from_host_bytes(bytemuck::cast_slice(&bt_vals), Shape::from_dims(&[1, num_blocks]), DType::I32).unwrap();
                let gcl = gpu.from_host_bytes(bytemuck::cast_slice(&[ctx_len as i32]), Shape::from_dims(&[1]), DType::I32).unwrap();
                let mut gout = gpu.alloc_zeros(Shape::from_dims(&[1, num_q_heads, head_dim]), DType::BF16).unwrap();

                gpu.set_step_attention_hints(rinfer_core::StepAttentionHints {
                    decode_max_ctx: Some(ctx_len),
                    prefill_max_q_len: None,
                    prefill_num_seqs: None,
                });
                gpu.paged_attention_decode(&gq, &gkc, &gvc, &gbt, &gcl, 1.0 / (head_dim as f32).sqrt(), None, None, None, &mut gout).unwrap();
                let diff = max_abs_diff(&cpu, &gpu, &cout, &gout);
                assert!(diff < 5e-2, "cuda paged_attn_vec fp8 d={head_dim} ctx={ctx_len}: diff={diff}");
            }
        }
    }

    #[test]
    fn parity_cuda_fused_qkv_norm_rope_cache() {
        let Ok(gpu) = CudaBackend::new(0) else {
            return;
        };
        let cpu = CpuBackend::new();

        let t = 5usize;
        let num_q_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 64usize;
        let block_size = 16usize;
        let num_blocks = 2usize;
        let q_dim = num_q_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let total_dim = q_dim + 2 * kv_dim;

        let qkv_vals: Vec<f32> = (0..t * total_dim)
            .map(|i| ((i % 43) as f32 - 21.0) * 0.05)
            .collect();
        let qn_vals: Vec<f32> = (0..head_dim).map(|i| 0.9 + (i as f32) * 0.005).collect();
        let kn_vals: Vec<f32> = (0..head_dim).map(|i| 1.1 - (i as f32) * 0.004).collect();
        let pos_vals = [0i32, 128, 512, 1024, 4096];
        let slot_vals = [0i32, 3, -1, 17, 29];
        let rope = RopeConfig {
            theta: 500000.0,
            rotary_dim: head_dim,
            style: RopeStyle::NeoX,
            scaling: rinfer_core::RopeScaling::None,
        };
        let temp_tuning = Some((0.1f32, 256.0f32));
        let kv_scale = Some((1.25f32, 0.8f32));

        for dt in [DType::F32, DType::BF16] {
            let c_qkv = upload_f32_as(&cpu, &qkv_vals, &[t, total_dim], dt);
            let c_qn = upload_f32_as(&cpu, &qn_vals, &[head_dim], dt);
            let c_kn = upload_f32_as(&cpu, &kn_vals, &[head_dim], dt);
            let c_pos = cpu
                .from_host_bytes(bytemuck::cast_slice(&pos_vals), Shape::from_dims(&[t]), DType::I32)
                .unwrap();
            let c_slot = cpu
                .from_host_bytes(bytemuck::cast_slice(&slot_vals), Shape::from_dims(&[t]), DType::I32)
                .unwrap();
            let mut cf_q = cpu.alloc_zeros(Shape::from_dims(&[t, num_q_heads, head_dim]), dt).unwrap();
            let mut cf_kc = cpu
                .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F8E4M3)
                .unwrap();
            let mut cf_vc = cpu
                .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F8E4M3)
                .unwrap();
            cpu.fused_qkv_norm_rope_cache(
                &c_qkv, Some(&c_qn), Some(&c_kn), &c_pos, &c_slot, &rope, 1e-6, temp_tuning, kv_scale,
                num_q_heads, num_kv_heads, head_dim, &mut cf_q, &mut cf_kc, &mut cf_vc,
            ).unwrap();

            let g_qkv = upload_f32_as(&gpu, &qkv_vals, &[t, total_dim], dt);
            let g_qn = upload_f32_as(&gpu, &qn_vals, &[head_dim], dt);
            let g_kn = upload_f32_as(&gpu, &kn_vals, &[head_dim], dt);
            let g_pos = gpu
                .from_host_bytes(bytemuck::cast_slice(&pos_vals), Shape::from_dims(&[t]), DType::I32)
                .unwrap();
            let g_slot = gpu
                .from_host_bytes(bytemuck::cast_slice(&slot_vals), Shape::from_dims(&[t]), DType::I32)
                .unwrap();
            let mut gf_q = gpu.alloc_zeros(Shape::from_dims(&[t, num_q_heads, head_dim]), dt).unwrap();
            let mut gf_kc = gpu
                .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F8E4M3)
                .unwrap();
            let mut gf_vc = gpu
                .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F8E4M3)
                .unwrap();
            gpu.fused_qkv_norm_rope_cache(
                &g_qkv, Some(&g_qn), Some(&g_kn), &g_pos, &g_slot, &rope, 1e-6, temp_tuning, kv_scale,
                num_q_heads, num_kv_heads, head_dim, &mut gf_q, &mut gf_kc, &mut gf_vc,
            ).unwrap();

            let q_tol = if dt == DType::F32 { 1e-3 } else { 2e-2 };
            assert!(max_abs_diff(&cpu, &gpu, &cf_q, &gf_q) < q_tol);
            assert!(max_abs_diff(&cpu, &gpu, &cf_kc, &gf_kc) < 2e-1);
            assert!(max_abs_diff(&cpu, &gpu, &cf_vc, &gf_vc) < 2e-1);
        }
    }

    #[test]
    fn parity_cuda_turboquant3_and_cascade_attention() {
        let Ok(gpu) = CudaBackend::new(0) else {
            return;
        };
        let cpu = CpuBackend::new();

        let num_q_heads = 4usize;
        let num_kv_heads = 2usize;
        let block_size = 16usize;
        let num_blocks = 32usize;
        let head_dim = 64usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let kr = rinfer_core::tq3_k_row_bytes(head_dim);
        let vr = rinfer_core::tq3_v_row_bytes(head_dim);

        // 1) TurboQuant3 decode + prefill parity
        let ctx_len = 48usize;
        let bt3 = [0i32, 1, 2];
        let slots: Vec<i32> = (0..ctx_len)
            .map(|p| bt3[p / block_size] * block_size as i32 + (p % block_size) as i32)
            .collect();
        let prand = |idx: usize, salt: u32| -> f32 {
            let mut x = (idx as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(salt.wrapping_mul(2_246_822_519));
            x = (x ^ (x >> 16)).wrapping_mul(0x45d9_f3b);
            x ^= x >> 16;
            let u1 = ((x & 0xFFFF) as f32 / 32768.0) - 1.0;
            let u2 = (((x >> 16) & 0xFFFF) as f32 / 32768.0) - 1.0;
            (u1 + u2) * 0.7
        };
        let k_vals: Vec<f32> = (0..ctx_len * num_kv_heads * head_dim)
            .map(|i| prand(i, 1))
            .collect();
        let v_vals: Vec<f32> = (0..ctx_len * num_kv_heads * head_dim)
            .map(|i| prand(i, 2))
            .collect();
        let q_vals: Vec<f32> = (0..ctx_len * num_q_heads * head_dim)
            .map(|i| {
                let qh = (i / head_dim) % num_q_heads;
                let h_kv = qh / (num_q_heads / num_kv_heads);
                let d = i % head_dim;
                let k5 = k_vals[(5 * num_kv_heads + h_kv) * head_dim + d];
                1.2 * k5 + 0.4 * prand(i, 3)
            })
            .collect();

        let mut c_kc = cpu.alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, kr]), DType::U8).unwrap();
        let mut c_vc = cpu.alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, vr]), DType::U8).unwrap();
        let ck = upload_f32_as(&cpu, &k_vals, &[ctx_len, num_kv_heads, head_dim], DType::F32);
        let cv = upload_f32_as(&cpu, &v_vals, &[ctx_len, num_kv_heads, head_dim], DType::F32);
        let c_slots = cpu.from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[ctx_len]), DType::I32).unwrap();
        cpu.reshape_and_cache_tq3(&ck, &cv, &mut c_kc, &mut c_vc, &c_slots, head_dim).unwrap();
        let cq = upload_f32_as(&cpu, &q_vals, &[ctx_len, num_q_heads, head_dim], DType::F32);
        let cq_dec = upload_f32_as(&cpu, &q_vals[..num_q_heads * head_dim], &[1, num_q_heads, head_dim], DType::F32);
        let c_qs = cpu.from_host_bytes(bytemuck::cast_slice(&[0i32, ctx_len as i32]), Shape::from_dims(&[2]), DType::I32).unwrap();
        let cbt = cpu.from_host_bytes(bytemuck::cast_slice(&bt3), Shape::from_dims(&[1, 3]), DType::I32).unwrap();
        let ccl = cpu.from_host_bytes(bytemuck::cast_slice(&[ctx_len as i32]), Shape::from_dims(&[1]), DType::I32).unwrap();
        let mut c_pref = cpu.alloc_zeros(Shape::from_dims(&[ctx_len, num_q_heads, head_dim]), DType::F32).unwrap();
        let mut c_dec = cpu.alloc_zeros(Shape::from_dims(&[1, num_q_heads, head_dim]), DType::F32).unwrap();
        cpu.paged_attention_tq3_prefill(&cq, &c_kc, &c_vc, &cbt, &c_qs, &ccl, head_dim, scale, None, None, &mut c_pref).unwrap();
        cpu.paged_attention_tq3_decode(&cq_dec, &c_kc, &c_vc, &cbt, &ccl, head_dim, scale, None, None, &mut c_dec).unwrap();

        let mut g_kc = gpu.alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, kr]), DType::U8).unwrap();
        let mut g_vc = gpu.alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, vr]), DType::U8).unwrap();
        let gk = upload_f32_as(&gpu, &k_vals, &[ctx_len, num_kv_heads, head_dim], DType::F32);
        let gv = upload_f32_as(&gpu, &v_vals, &[ctx_len, num_kv_heads, head_dim], DType::F32);
        let g_slots = gpu.from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[ctx_len]), DType::I32).unwrap();
        gpu.reshape_and_cache_tq3(&gk, &gv, &mut g_kc, &mut g_vc, &g_slots, head_dim).unwrap();
        let gq = upload_f32_as(&gpu, &q_vals, &[ctx_len, num_q_heads, head_dim], DType::F32);
        let gq_dec = upload_f32_as(&gpu, &q_vals[..num_q_heads * head_dim], &[1, num_q_heads, head_dim], DType::F32);
        let g_qs = gpu.from_host_bytes(bytemuck::cast_slice(&[0i32, ctx_len as i32]), Shape::from_dims(&[2]), DType::I32).unwrap();
        let gbt = gpu.from_host_bytes(bytemuck::cast_slice(&bt3), Shape::from_dims(&[1, 3]), DType::I32).unwrap();
        let gcl = gpu.from_host_bytes(bytemuck::cast_slice(&[ctx_len as i32]), Shape::from_dims(&[1]), DType::I32).unwrap();
        let mut g_pref = gpu.alloc_zeros(Shape::from_dims(&[ctx_len, num_q_heads, head_dim]), DType::F32).unwrap();
        let mut g_dec = gpu.alloc_zeros(Shape::from_dims(&[1, num_q_heads, head_dim]), DType::F32).unwrap();
        gpu.paged_attention_tq3_prefill(&gq, &g_kc, &g_vc, &gbt, &g_qs, &gcl, head_dim, scale, None, None, &mut g_pref).unwrap();
        gpu.paged_attention_tq3_decode(&gq_dec, &g_kc, &g_vc, &gbt, &gcl, head_dim, scale, None, None, &mut g_dec).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &c_pref, &g_pref) < 1e-3);
        assert!(max_abs_diff(&cpu, &gpu, &c_dec, &g_dec) < 1e-3);

        // 2) Cascade Attention decode parity
        let prefix_blocks = 4usize;
        let prefix_len = prefix_blocks * block_size;
        let cas_ctx = [70i32, 80, 95, 112];
        let mut cas_bt = vec![0i32; 4 * 8];
        let mut next_b = 4i32;
        for s in 0..4usize {
            for b in 0..prefix_blocks {
                cas_bt[s * 8 + b] = b as i32;
            }
            for b in prefix_blocks..(cas_ctx[s] as usize).div_ceil(block_size) {
                cas_bt[s * 8 + b] = next_b;
                next_b += 1;
            }
        }
        let shared_bt: Vec<i32> = (0..prefix_blocks as i32).collect();
        let kc_f: Vec<f32> = (0..num_blocks * num_kv_heads * block_size * head_dim).map(|i| ((i % 47) as f32 - 23.0) * 0.04).collect();
        let vc_f: Vec<f32> = (0..num_blocks * num_kv_heads * block_size * head_dim).map(|i| ((i % 53) as f32 - 26.0) * 0.04).collect();
        let cq_cas = upload_f32_as(&cpu, &q_vals[..4 * num_q_heads * head_dim], &[4, num_q_heads, head_dim], DType::F32);
        let ckc_f = upload_f32_as(&cpu, &kc_f, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F32);
        let cvc_f = upload_f32_as(&cpu, &vc_f, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F32);
        let c_cas_bt = cpu.from_host_bytes(bytemuck::cast_slice(&cas_bt), Shape::from_dims(&[4, 8]), DType::I32).unwrap();
        let c_cas_cl = cpu.from_host_bytes(bytemuck::cast_slice(&cas_ctx), Shape::from_dims(&[4]), DType::I32).unwrap();
        let mut c_cas_ref = cpu.alloc_zeros(Shape::from_dims(&[4, num_q_heads, head_dim]), DType::F32).unwrap();
        cpu.paged_attention_decode(&cq_cas, &ckc_f, &cvc_f, &c_cas_bt, &c_cas_cl, scale, None, None, None, &mut c_cas_ref).unwrap();

        let gq_cas = upload_f32_as(&gpu, &q_vals[..4 * num_q_heads * head_dim], &[4, num_q_heads, head_dim], DType::F32);
        let gkc_f = upload_f32_as(&gpu, &kc_f, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F32);
        let gvc_f = upload_f32_as(&gpu, &vc_f, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F32);
        let g_cas_bt = gpu.from_host_bytes(bytemuck::cast_slice(&cas_bt), Shape::from_dims(&[4, 8]), DType::I32).unwrap();
        let g_cas_cl = gpu.from_host_bytes(bytemuck::cast_slice(&cas_ctx), Shape::from_dims(&[4]), DType::I32).unwrap();
        let g_sbt = gpu.from_host_bytes(bytemuck::cast_slice(&shared_bt), Shape::from_dims(&[prefix_blocks]), DType::I32).unwrap();
        let mut p_out = gpu.alloc_zeros(Shape::from_dims(&[4, num_q_heads, head_dim]), DType::F32).unwrap();
        let mut p_lse = gpu.alloc_zeros(Shape::from_dims(&[4, num_q_heads]), DType::F32).unwrap();
        let mut g_cas = gpu.alloc_zeros(Shape::from_dims(&[4, num_q_heads, head_dim]), DType::F32).unwrap();
        gpu.paged_attention_cascade_prefix(&gq_cas, &gkc_f, &gvc_f, &g_sbt, prefix_len, scale, None, None, &mut p_out, &mut p_lse).unwrap();
        gpu.paged_attention_cascade_suffix_merge(&gq_cas, &gkc_f, &gvc_f, &g_cas_bt, &g_cas_cl, prefix_len, &p_out, &p_lse, scale, None, None, &mut g_cas).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &c_cas_ref, &g_cas) < 1e-4);
    }

    #[test]
    fn parity_cuda_graph_capture_and_replay() {
        let Ok(gpu) = CudaBackend::new(0) else {
            return;
        };
        let cpu = CpuBackend::new();
        let a_vals: Vec<f32> = (0..64).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let b_vals: Vec<f32> = (0..32 * 64).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let ca = upload_f32_as(&cpu, &a_vals, &[1, 64], DType::F16);
        let cb = upload_f32_as(&cpu, &b_vals, &[32, 64], DType::F16);
        let mut co = cpu.alloc_zeros(Shape::from_dims(&[1, 32]), DType::F16).unwrap();
        cpu.matmul(&ca, &cb, &mut co).unwrap();

        let mut ga = upload_f32_as(&gpu, &a_vals, &[1, 64], DType::F16);
        let gb = upload_f32_as(&gpu, &b_vals, &[32, 64], DType::F16);
        let mut go = gpu.alloc_zeros(Shape::from_dims(&[1, 32]), DType::F16).unwrap();
        assert!(gpu.supports_cuda_graphs());
        gpu.begin_graph_capture().unwrap();
        gpu.matmul(&ga, &gb, &mut go).unwrap();
        assert!(gpu.end_graph_capture(42).unwrap());
        assert!(gpu.has_captured_graph(42));
        assert!(gpu.replay_graph(42).unwrap());
        assert!(max_abs_diff(&cpu, &gpu, &co, &go) < 5e-2);

        // Update bound input buffer in-place and replay the captured graph again
        let a2_vals: Vec<f32> = (0..64).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let ca2 = upload_f32_as(&cpu, &a2_vals, &[1, 64], DType::F16);
        let mut co2 = cpu.alloc_zeros(Shape::from_dims(&[1, 32]), DType::F16).unwrap();
        cpu.matmul(&ca2, &cb, &mut co2).unwrap();
        let a2_f16: Vec<half::f16> = a2_vals.iter().map(|&v| half::f16::from_f32(v)).collect();
        gpu.write_host_bytes_unsynced(&mut ga, bytemuck::cast_slice(&a2_f16)).unwrap();
        assert!(gpu.replay_graph(42).unwrap());
        assert!(max_abs_diff(&cpu, &gpu, &co2, &go) < 5e-2);
    }

    #[test]
    fn parity_inkling2_ops() {
        let Ok(gpu) = CudaBackend::new(0) else {
            return;
        };
        let cpu = CpuBackend::new();

        // 1. L2 clip + scale + log scale
        {
            let x_vals: Vec<f32> = (0..3 * 4 * 16).map(|i| ((i % 19) as f32 - 9.0) * 0.4).collect();
            let sc_vals: Vec<f32> = (0..4 * 16).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
            let pos = vec![0i32, 4, 16];
            let mut cx = upload_f32_as(&cpu, &x_vals, &[3, 4, 16], DType::BF16);
            let csc = upload_f32_as(&cpu, &sc_vals, &[4, 16], DType::BF16);
            let cpos = cpu.from_host_bytes(bytemuck::cast_slice(&pos), Shape::from_dims(&[3]), DType::I32).unwrap();
            cpu.inkling2_l2_clip_scale(&mut cx, Some(&csc), Some(&cpos), 5.0, 0.1, 4.0).unwrap();

            let mut gx = upload_f32_as(&gpu, &x_vals, &[3, 4, 16], DType::BF16);
            let gsc = upload_f32_as(&gpu, &sc_vals, &[4, 16], DType::BF16);
            let gpos = gpu.from_host_bytes(bytemuck::cast_slice(&pos), Shape::from_dims(&[3]), DType::I32).unwrap();
            gpu.inkling2_l2_clip_scale(&mut gx, Some(&gsc), Some(&gpos), 5.0, 0.1, 4.0).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cx, &gx) < 2e-2);
        }

        // 2. Unweighted RMSNorm + attn_res_mix (mixed BF16 + F32 states)
        {
            let s0_v: Vec<f32> = (0..2 * 64).map(|i| ((i % 11) as f32 - 5.0) * 0.2).collect();
            let s1_v: Vec<f32> = (0..2 * 64).map(|i| ((i % 13) as f32 - 6.0) * 0.15).collect();
            let q_v: Vec<f32> = (0..3 * 64).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
            let cs0 = upload_f32_as(&cpu, &s0_v, &[2, 64], DType::BF16);
            let cs1 = upload_f32_as(&cpu, &s1_v, &[2, 64], DType::F32);
            let cq = upload_f32_as(&cpu, &q_v, &[3, 64], DType::F32);
            let mut co = cpu.alloc_zeros(Shape::from_dims(&[3, 2, 64]), DType::F32).unwrap();
            cpu.inkling2_attn_res_mix(&[&cs0, &cs1], &cq, 1e-6, &mut co).unwrap();

            let gs0 = upload_f32_as(&gpu, &s0_v, &[2, 64], DType::BF16);
            let gs1 = upload_f32_as(&gpu, &s1_v, &[2, 64], DType::F32);
            let gq = upload_f32_as(&gpu, &q_v, &[3, 64], DType::F32);
            let mut go = gpu.alloc_zeros(Shape::from_dims(&[3, 2, 64]), DType::F32).unwrap();
            gpu.inkling2_attn_res_mix(&[&gs0, &gs1], &gq, 1e-6, &mut go).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &co, &go) < 1e-3);
        }

        // 3. Static & dynamic sconv (prefill + decode)
        {
            let x_v: Vec<f32> = (0..5 * 32).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
            let w_v: Vec<f32> = (0..32 * 4).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
            let sw_v: Vec<f32> = (0..4 * 32).map(|i| ((i % 5) as f32 - 2.0) * 0.2).collect();
            let dw_v: Vec<f32> = (0..5 * 2 * 4).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
            let qsl = vec![0i32, 3, 5];
            let slots = vec![1u32, 0];

            let cx = upload_f32_as(&cpu, &x_v, &[5, 32], DType::BF16);
            let cw = upload_f32_as(&cpu, &w_v, &[32, 4], DType::F32);
            let csw = upload_f32_as(&cpu, &sw_v, &[4, 32], DType::F32);
            let cdw = upload_f32_as(&cpu, &dw_v, &[5, 2, 4], DType::BF16);
            let cqsl = cpu.from_host_bytes(bytemuck::cast_slice(&qsl), Shape::from_dims(&[3]), DType::I32).unwrap();
            let csl = cpu.from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[2]), DType::U32).unwrap();
            let mut cpool = cpu.alloc_zeros(Shape::from_dims(&[4, 32, 3]), DType::F32).unwrap();
            let mut cout = cpu.alloc_zeros(Shape::from_dims(&[5, 32]), DType::BF16).unwrap();
            cpu.inkling2_sconv_static(&cx, &cw, &mut cpool, &csl, Some(&cqsl), 2, 4, &mut cout).unwrap();
            cpu.inkling2_sconv_dynamic(&cout.slice_outer(0, 2).unwrap(), &csw, &cdw.slice_outer(0, 2).unwrap(), &mut cpool, &csl, None, 2, 2, 4, &mut cpu.alloc_zeros(Shape::from_dims(&[2, 32]), DType::BF16).unwrap()).unwrap();

            let gx = upload_f32_as(&gpu, &x_v, &[5, 32], DType::BF16);
            let gw = upload_f32_as(&gpu, &w_v, &[32, 4], DType::F32);
            let gsw = upload_f32_as(&gpu, &sw_v, &[4, 32], DType::F32);
            let gdw = upload_f32_as(&gpu, &dw_v, &[5, 2, 4], DType::BF16);
            let gqsl = gpu.from_host_bytes(bytemuck::cast_slice(&qsl), Shape::from_dims(&[3]), DType::I32).unwrap();
            let gsl = gpu.from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[2]), DType::U32).unwrap();
            let mut gpool = gpu.alloc_zeros(Shape::from_dims(&[4, 32, 3]), DType::F32).unwrap();
            let mut gout = gpu.alloc_zeros(Shape::from_dims(&[5, 32]), DType::BF16).unwrap();
            gpu.inkling2_sconv_static(&gx, &gw, &mut gpool, &gsl, Some(&gqsl), 2, 4, &mut gout).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cout, &gout) < 2e-2);
            let mut cdyn = cpu.alloc_zeros(Shape::from_dims(&[2, 32]), DType::BF16).unwrap();
            let mut gdyn = gpu.alloc_zeros(Shape::from_dims(&[2, 32]), DType::BF16).unwrap();
            let mut cpool2 = cpu.alloc_zeros(Shape::from_dims(&[4, 32, 3]), DType::F32).unwrap();
            let mut gpool2 = gpu.alloc_zeros(Shape::from_dims(&[4, 32, 3]), DType::F32).unwrap();
            cpu.inkling2_sconv_dynamic(&cx.slice_outer(0, 2).unwrap(), &csw, &cdw.slice_outer(0, 2).unwrap(), &mut cpool2, &csl, None, 2, 2, 4, &mut cdyn).unwrap();
            gpu.inkling2_sconv_dynamic(&gx.slice_outer(0, 2).unwrap(), &gsw, &gdw.slice_outer(0, 2).unwrap(), &mut gpool2, &gsl, None, 2, 2, 4, &mut gdyn).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cdyn, &gdyn) < 2e-2);
        }

        // 4. Inkling2 PagedAttention decode (head_dim=128 vectorized fast path) + prefill
        {
            let b = 2usize;
            let hq = 4usize;
            let hkv = 2usize;
            let hd = 128usize;
            let bs = 16usize;
            let d_rel = 16usize;
            let rel_ext = 32usize;
            let num_blocks = 6usize;
            let q_v: Vec<f32> = (0..b * hq * hd).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
            let kc_v: Vec<f32> = (0..num_blocks * hkv * bs * hd).map(|i| ((i % 31) as f32 - 15.0) * 0.04).collect();
            let vc_v: Vec<f32> = (0..num_blocks * hkv * bs * hd).map(|i| ((i % 37) as f32 - 18.0) * 0.04).collect();
            let rs_v: Vec<f32> = (0..b * hq * d_rel).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
            let rp_v: Vec<f32> = (0..rel_ext * d_rel).map(|i| ((i % 19) as f32 - 9.0) * 0.08).collect();
            let sk_v = vec![0.2f32, -0.5, 1.1, 0.0, -1.2, 0.4, 0.7, -0.3];
            let bt = vec![0i32, 1, 2, 3, 4, 5];
            let ctx = vec![19i32, 25];
            let scale = (hd as f32).sqrt().recip();

            let cq = upload_f32_as(&cpu, &q_v, &[b, hq, hd], DType::BF16);
            let ckc = upload_f32_as(&cpu, &kc_v, &[num_blocks, hkv, bs, hd], DType::BF16);
            let cvc = upload_f32_as(&cpu, &vc_v, &[num_blocks, hkv, bs, hd], DType::BF16);
            let cbt = cpu.from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[2, 3]), DType::I32).unwrap();
            let ccl = cpu.from_host_bytes(bytemuck::cast_slice(&ctx), Shape::from_dims(&[2]), DType::I32).unwrap();
            let crs = upload_f32_as(&cpu, &rs_v, &[b, hq, d_rel], DType::BF16);
            let crp = upload_f32_as(&cpu, &rp_v, &[rel_ext, d_rel], DType::F32);
            let csk = upload_f32_as(&cpu, &sk_v, &[b, hq], DType::BF16);
            let mut cout = cpu.alloc_zeros(Shape::from_dims(&[b, hq, hd]), DType::BF16).unwrap();
            cpu.inkling2_paged_attention_decode(&cq, &ckc, &cvc, &cbt, &ccl, &crs, &crp, &csk, scale, Some(12), None, None, &mut cout).unwrap();

            let gq = upload_f32_as(&gpu, &q_v, &[b, hq, hd], DType::BF16);
            let gkc = upload_f32_as(&gpu, &kc_v, &[num_blocks, hkv, bs, hd], DType::BF16);
            let gvc = upload_f32_as(&gpu, &vc_v, &[num_blocks, hkv, bs, hd], DType::BF16);
            let gbt = gpu.from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[2, 3]), DType::I32).unwrap();
            let gcl = gpu.from_host_bytes(bytemuck::cast_slice(&ctx), Shape::from_dims(&[2]), DType::I32).unwrap();
            let grs = upload_f32_as(&gpu, &rs_v, &[b, hq, d_rel], DType::BF16);
            let grp = upload_f32_as(&gpu, &rp_v, &[rel_ext, d_rel], DType::F32);
            let gsk = upload_f32_as(&gpu, &sk_v, &[b, hq], DType::BF16);
            let mut gout = gpu.alloc_zeros(Shape::from_dims(&[b, hq, hd]), DType::BF16).unwrap();
            gpu.inkling2_paged_attention_decode(&gq, &gkc, &gvc, &gbt, &gcl, &grs, &grp, &gsk, scale, Some(12), None, None, &mut gout).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cout, &gout) < 2e-2);

            // Gated paged attention decode parity (gate: Some)
            let gate_v: Vec<f32> = (0..b * hq * hd).map(|i| ((i % 23) as f32 - 11.0) * 0.25).collect();
            let cgate = upload_f32_as(&cpu, &gate_v, &[b, hq * hd], DType::BF16);
            let ggate = upload_f32_as(&gpu, &gate_v, &[b, hq * hd], DType::BF16);
            cpu.inkling2_paged_attention_decode(&cq, &ckc, &cvc, &cbt, &ccl, &crs, &crp, &csk, scale, Some(12), None, Some(&cgate), &mut cout).unwrap();
            gpu.inkling2_paged_attention_decode(&gq, &gkc, &gvc, &gbt, &gcl, &grs, &grp, &gsk, scale, Some(12), None, Some(&ggate), &mut gout).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cout, &gout) < 2e-2);

            // Gated paged attention prefill parity (d128 vec + generic)
            let qsl_p = vec![0i32, 2, 3];
            let sl_p = vec![10i32, 8];
            let tp = 3usize;
            let qp_v: Vec<f32> = (0..tp * hq * hd).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
            let rsp_v: Vec<f32> = (0..tp * hq * d_rel).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
            let skp_v: Vec<f32> = (0..tp * hq).map(|i| (i as f32) * 0.2 - 0.5).collect();
            let gp_v: Vec<f32> = (0..tp * hq * hd).map(|i| ((i % 17) as f32 - 8.0) * 0.2).collect();
            let cqp = upload_f32_as(&cpu, &qp_v, &[tp, hq, hd], DType::BF16);
            let cqslp = cpu.from_host_bytes(bytemuck::cast_slice(&qsl_p), Shape::from_dims(&[3]), DType::I32).unwrap();
            let cslp = cpu.from_host_bytes(bytemuck::cast_slice(&sl_p), Shape::from_dims(&[2]), DType::I32).unwrap();
            let crsp = upload_f32_as(&cpu, &rsp_v, &[tp, hq, d_rel], DType::BF16);
            let cskp = upload_f32_as(&cpu, &skp_v, &[tp, hq], DType::BF16);
            let cgp = upload_f32_as(&cpu, &gp_v, &[tp, hq * hd], DType::BF16);
            let mut coutp = cpu.alloc_zeros(Shape::from_dims(&[tp, hq, hd]), DType::BF16).unwrap();
            cpu.inkling2_paged_attention_prefill(&cqp, &ckc, &cvc, &cbt, &cqslp, &cslp, &crsp, &crp, &cskp, scale, Some(12), None, Some(&cgp), &mut coutp).unwrap();

            let gqp = upload_f32_as(&gpu, &qp_v, &[tp, hq, hd], DType::BF16);
            let gqslp = gpu.from_host_bytes(bytemuck::cast_slice(&qsl_p), Shape::from_dims(&[3]), DType::I32).unwrap();
            let gslp = gpu.from_host_bytes(bytemuck::cast_slice(&sl_p), Shape::from_dims(&[2]), DType::I32).unwrap();
            let grsp = upload_f32_as(&gpu, &rsp_v, &[tp, hq, d_rel], DType::BF16);
            let gskp = upload_f32_as(&gpu, &skp_v, &[tp, hq], DType::BF16);
            let ggp = upload_f32_as(&gpu, &gp_v, &[tp, hq * hd], DType::BF16);
            let mut goutp = gpu.alloc_zeros(Shape::from_dims(&[tp, hq, hd]), DType::BF16).unwrap();
            gpu.inkling2_paged_attention_prefill(&gqp, &gkc, &gvc, &gbt, &gqslp, &gslp, &grsp, &grp, &gskp, scale, Some(12), None, Some(&ggp), &mut goutp).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &coutp, &goutp) < 2e-2);
        }

        // 5. Fused Inkling2 MoE NVFP4 & MXFP8
        {
            let t = 2usize;
            let h = 64usize;
            let inter = 32usize;
            let e = 4usize;
            let top_k = 2usize;
            let x_v: Vec<f32> = (0..t * h).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
            let eids = vec![1u32, 3, 2, 0];
            let wts = vec![2.5f32, 5.5, 4.0, 4.0];

            // NVFP4
            let w13_qd: Vec<u8> = (0..e * 2 * inter * (h / 2)).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
            let w13_sc: Vec<u8> = (0..e * 2 * inter * (h / 16)).map(|i| rinfer_core::f32_to_e4m3(0.05 + (i % 5) as f32 * 0.02)).collect();
            let w13_es = vec![0.4f32, 0.6, 0.5, 0.7];
            let w2_qd: Vec<u8> = (0..e * h * (inter / 2)).map(|i| ((i * 11 + 5) & 0xFF) as u8).collect();
            let w2_sc: Vec<u8> = (0..e * h * (inter / 16)).map(|i| rinfer_core::f32_to_e4m3(0.06 + (i % 4) as f32 * 0.02)).collect();
            let w2_es = vec![0.3f32, 0.5, 0.4, 0.6];

            let cx = upload_f32_as(&cpu, &x_v, &[t, h], DType::BF16);
            let ceids = cpu.from_host_bytes(bytemuck::cast_slice(&eids), Shape::from_dims(&[t, top_k]), DType::U32).unwrap();
            let cwts = cpu.from_host_bytes(bytemuck::cast_slice(&wts), Shape::from_dims(&[t, top_k]), DType::F32).unwrap();
            let mut cint = cpu.alloc_zeros(Shape::from_dims(&[t * top_k, inter]), DType::F32).unwrap();
            let mut cout = cpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::BF16).unwrap();
            cpu.inkling2_moe_nvfp4(
                &cx,
                &cpu.from_host_bytes(&w13_qd, Shape::from_dims(&[e, 2 * inter, h / 2]), DType::U8).unwrap(),
                &cpu.from_host_bytes(&w13_sc, Shape::from_dims(&[e, 2 * inter, h / 16]), DType::F8E4M3).unwrap(),
                &cpu.from_host_bytes(bytemuck::cast_slice(&w13_es), Shape::from_dims(&[e]), DType::F32).unwrap(),
                &cpu.from_host_bytes(&w2_qd, Shape::from_dims(&[e, h, inter / 2]), DType::U8).unwrap(),
                &cpu.from_host_bytes(&w2_sc, Shape::from_dims(&[e, h, inter / 16]), DType::F8E4M3).unwrap(),
                &cpu.from_host_bytes(bytemuck::cast_slice(&w2_es), Shape::from_dims(&[e]), DType::F32).unwrap(),
                &ceids, &cwts, 4.0, 25.0, &mut cint, &mut cout, false,
            ).unwrap();

            let gx = upload_f32_as(&gpu, &x_v, &[t, h], DType::BF16);
            let geids = gpu.from_host_bytes(bytemuck::cast_slice(&eids), Shape::from_dims(&[t, top_k]), DType::U32).unwrap();
            let gwts = gpu.from_host_bytes(bytemuck::cast_slice(&wts), Shape::from_dims(&[t, top_k]), DType::F32).unwrap();
            let mut gint = gpu.alloc_zeros(Shape::from_dims(&[t * top_k, inter]), DType::F32).unwrap();
            let mut gout = gpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::BF16).unwrap();
            gpu.inkling2_moe_nvfp4(
                &gx,
                &gpu.from_host_bytes(&w13_qd, Shape::from_dims(&[e, 2 * inter, h / 2]), DType::U8).unwrap(),
                &gpu.from_host_bytes(&w13_sc, Shape::from_dims(&[e, 2 * inter, h / 16]), DType::F8E4M3).unwrap(),
                &gpu.from_host_bytes(bytemuck::cast_slice(&w13_es), Shape::from_dims(&[e]), DType::F32).unwrap(),
                &gpu.from_host_bytes(&w2_qd, Shape::from_dims(&[e, h, inter / 2]), DType::U8).unwrap(),
                &gpu.from_host_bytes(&w2_sc, Shape::from_dims(&[e, h, inter / 16]), DType::F8E4M3).unwrap(),
                &gpu.from_host_bytes(bytemuck::cast_slice(&w2_es), Shape::from_dims(&[e]), DType::F32).unwrap(),
                &geids, &gwts, 4.0, 25.0, &mut gint, &mut gout, false,
            ).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cout, &gout) < 2e-2);

            // MXFP8
            let w13_f: Vec<u8> = (0..e * 2 * inter * h).map(|i| rinfer_core::f32_to_e4m3(((i % 15) as f32 - 7.0) * 0.25)).collect();
            let w13_ms = vec![125u8; e * 2 * inter * (h / 32)];
            let w2_f: Vec<u8> = (0..e * h * inter).map(|i| rinfer_core::f32_to_e4m3(((i % 13) as f32 - 6.0) * 0.25)).collect();
            let w2_ms = vec![125u8; e * h * (inter / 32)];
            cpu.inkling2_moe_mxfp8(
                &cx,
                &cpu.from_host_bytes(&w13_f, Shape::from_dims(&[e, 2 * inter, h]), DType::F8E4M3).unwrap(),
                &cpu.from_host_bytes(&w13_ms, Shape::from_dims(&[e, 2 * inter, h / 32]), DType::U8).unwrap(),
                &cpu.from_host_bytes(&w2_f, Shape::from_dims(&[e, h, inter]), DType::F8E4M3).unwrap(),
                &cpu.from_host_bytes(&w2_ms, Shape::from_dims(&[e, h, inter / 32]), DType::U8).unwrap(),
                &ceids, &cwts, 4.0, 25.0, &mut cint, &mut cout, false,
            ).unwrap();
            gpu.inkling2_moe_mxfp8(
                &gx,
                &gpu.from_host_bytes(&w13_f, Shape::from_dims(&[e, 2 * inter, h]), DType::F8E4M3).unwrap(),
                &gpu.from_host_bytes(&w13_ms, Shape::from_dims(&[e, 2 * inter, h / 32]), DType::U8).unwrap(),
                &gpu.from_host_bytes(&w2_f, Shape::from_dims(&[e, h, inter]), DType::F8E4M3).unwrap(),
                &gpu.from_host_bytes(&w2_ms, Shape::from_dims(&[e, h, inter / 32]), DType::U8).unwrap(),
                &geids, &gwts, 4.0, 25.0, &mut gint, &mut gout, false,
            ).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cout, &gout) < 2e-2);

            // T=8 grouped Tensor-Core path for both NVFP4 & MXFP8
            let t8 = 8usize;
            let x8_v: Vec<f32> = (0..t8 * h).map(|i| ((i % 19) as f32 - 9.0) * 0.08).collect();
            let eids8: Vec<u32> = (0..t8 * top_k).map(|i| ((i * 3 + 1) % e) as u32).collect();
            let wts8: Vec<f32> = (0..t8 * top_k).map(|i| 1.5 + (i % 4) as f32).collect();
            let cx8 = upload_f32_as(&cpu, &x8_v, &[t8, h], DType::BF16);
            let ceids8 = cpu.from_host_bytes(bytemuck::cast_slice(&eids8), Shape::from_dims(&[t8, top_k]), DType::U32).unwrap();
            let cwts8 = cpu.from_host_bytes(bytemuck::cast_slice(&wts8), Shape::from_dims(&[t8, top_k]), DType::F32).unwrap();
            let mut cint8 = cpu.alloc_zeros(Shape::from_dims(&[t8 * top_k, inter]), DType::F32).unwrap();
            let mut cout8 = cpu.alloc_zeros(Shape::from_dims(&[t8, h]), DType::BF16).unwrap();

            let gx8 = upload_f32_as(&gpu, &x8_v, &[t8, h], DType::BF16);
            let geids8 = gpu.from_host_bytes(bytemuck::cast_slice(&eids8), Shape::from_dims(&[t8, top_k]), DType::U32).unwrap();
            let gwts8 = gpu.from_host_bytes(bytemuck::cast_slice(&wts8), Shape::from_dims(&[t8, top_k]), DType::F32).unwrap();
            let mut gint8 = gpu.alloc_zeros(Shape::from_dims(&[t8 * top_k, inter]), DType::F32).unwrap();
            let mut gout8 = gpu.alloc_zeros(Shape::from_dims(&[t8, h]), DType::BF16).unwrap();

            cpu.inkling2_moe_nvfp4(
                &cx8,
                &cpu.from_host_bytes(&w13_qd, Shape::from_dims(&[e, 2 * inter, h / 2]), DType::U8).unwrap(),
                &cpu.from_host_bytes(&w13_sc, Shape::from_dims(&[e, 2 * inter, h / 16]), DType::F8E4M3).unwrap(),
                &cpu.from_host_bytes(bytemuck::cast_slice(&w13_es), Shape::from_dims(&[e]), DType::F32).unwrap(),
                &cpu.from_host_bytes(&w2_qd, Shape::from_dims(&[e, h, inter / 2]), DType::U8).unwrap(),
                &cpu.from_host_bytes(&w2_sc, Shape::from_dims(&[e, h, inter / 16]), DType::F8E4M3).unwrap(),
                &cpu.from_host_bytes(bytemuck::cast_slice(&w2_es), Shape::from_dims(&[e]), DType::F32).unwrap(),
                &ceids8, &cwts8, 4.0, 25.0, &mut cint8, &mut cout8, false,
            ).unwrap();
            gpu.inkling2_moe_nvfp4(
                &gx8,
                &gpu.from_host_bytes(&w13_qd, Shape::from_dims(&[e, 2 * inter, h / 2]), DType::U8).unwrap(),
                &gpu.from_host_bytes(&w13_sc, Shape::from_dims(&[e, 2 * inter, h / 16]), DType::F8E4M3).unwrap(),
                &gpu.from_host_bytes(bytemuck::cast_slice(&w13_es), Shape::from_dims(&[e]), DType::F32).unwrap(),
                &gpu.from_host_bytes(&w2_qd, Shape::from_dims(&[e, h, inter / 2]), DType::U8).unwrap(),
                &gpu.from_host_bytes(&w2_sc, Shape::from_dims(&[e, h, inter / 16]), DType::F8E4M3).unwrap(),
                &gpu.from_host_bytes(bytemuck::cast_slice(&w2_es), Shape::from_dims(&[e]), DType::F32).unwrap(),
                &geids8, &gwts8, 4.0, 25.0, &mut gint8, &mut gout8, false,
            ).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cout8, &gout8) < 5e-2);

            cpu.inkling2_moe_mxfp8(
                &cx8,
                &cpu.from_host_bytes(&w13_f, Shape::from_dims(&[e, 2 * inter, h]), DType::F8E4M3).unwrap(),
                &cpu.from_host_bytes(&w13_ms, Shape::from_dims(&[e, 2 * inter, h / 32]), DType::U8).unwrap(),
                &cpu.from_host_bytes(&w2_f, Shape::from_dims(&[e, h, inter]), DType::F8E4M3).unwrap(),
                &cpu.from_host_bytes(&w2_ms, Shape::from_dims(&[e, h, inter / 32]), DType::U8).unwrap(),
                &ceids8, &cwts8, 4.0, 25.0, &mut cint8, &mut cout8, false,
            ).unwrap();
            gpu.inkling2_moe_mxfp8(
                &gx8,
                &gpu.from_host_bytes(&w13_f, Shape::from_dims(&[e, 2 * inter, h]), DType::F8E4M3).unwrap(),
                &gpu.from_host_bytes(&w13_ms, Shape::from_dims(&[e, 2 * inter, h / 32]), DType::U8).unwrap(),
                &gpu.from_host_bytes(&w2_f, Shape::from_dims(&[e, h, inter]), DType::F8E4M3).unwrap(),
                &gpu.from_host_bytes(&w2_ms, Shape::from_dims(&[e, h, inter / 32]), DType::U8).unwrap(),
                &geids8, &gwts8, 4.0, 25.0, &mut gint8, &mut gout8, false,
            ).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cout8, &gout8) < 5e-2);

            // T=16 grouped Tensor-Core path for MXFP8 (W4) + T=1 fast path with hidden=128
            let t16 = 16usize;
            let x16_v: Vec<f32> = (0..t16 * h).map(|i| ((i % 23) as f32 - 11.0) * 0.06).collect();
            let eids16: Vec<u32> = (0..t16 * top_k).map(|i| ((i * 5 + 1) % e) as u32).collect();
            let wts16: Vec<f32> = (0..t16 * top_k).map(|i| 1.0 + (i % 4) as f32 * 0.5).collect();
            let cx16 = upload_f32_as(&cpu, &x16_v, &[t16, h], DType::BF16);
            let ceids16 = cpu.from_host_bytes(bytemuck::cast_slice(&eids16), Shape::from_dims(&[t16, top_k]), DType::U32).unwrap();
            let cwts16 = cpu.from_host_bytes(bytemuck::cast_slice(&wts16), Shape::from_dims(&[t16, top_k]), DType::F32).unwrap();
            let mut cint16 = cpu.alloc_zeros(Shape::from_dims(&[t16 * top_k, inter]), DType::F16).unwrap();
            let mut cout16 = cpu.alloc_zeros(Shape::from_dims(&[t16, h]), DType::BF16).unwrap();

            let gx16 = upload_f32_as(&gpu, &x16_v, &[t16, h], DType::BF16);
            let geids16 = gpu.from_host_bytes(bytemuck::cast_slice(&eids16), Shape::from_dims(&[t16, top_k]), DType::U32).unwrap();
            let gwts16 = gpu.from_host_bytes(bytemuck::cast_slice(&wts16), Shape::from_dims(&[t16, top_k]), DType::F32).unwrap();
            let mut gint16 = gpu.alloc_zeros(Shape::from_dims(&[t16 * top_k, inter]), DType::F16).unwrap();
            let mut gout16 = gpu.alloc_zeros(Shape::from_dims(&[t16, h]), DType::BF16).unwrap();

            cpu.inkling2_moe_mxfp8(
                &cx16,
                &cpu.from_host_bytes(&w13_f, Shape::from_dims(&[e, 2 * inter, h]), DType::F8E4M3).unwrap(),
                &cpu.from_host_bytes(&w13_ms, Shape::from_dims(&[e, 2 * inter, h / 32]), DType::U8).unwrap(),
                &cpu.from_host_bytes(&w2_f, Shape::from_dims(&[e, h, inter]), DType::F8E4M3).unwrap(),
                &cpu.from_host_bytes(&w2_ms, Shape::from_dims(&[e, h, inter / 32]), DType::U8).unwrap(),
                &ceids16, &cwts16, 4.0, 25.0, &mut cint16, &mut cout16, false,
            ).unwrap();
            gpu.inkling2_moe_mxfp8(
                &gx16,
                &gpu.from_host_bytes(&w13_f, Shape::from_dims(&[e, 2 * inter, h]), DType::F8E4M3).unwrap(),
                &gpu.from_host_bytes(&w13_ms, Shape::from_dims(&[e, 2 * inter, h / 32]), DType::U8).unwrap(),
                &gpu.from_host_bytes(&w2_f, Shape::from_dims(&[e, h, inter]), DType::F8E4M3).unwrap(),
                &gpu.from_host_bytes(&w2_ms, Shape::from_dims(&[e, h, inter / 32]), DType::U8).unwrap(),
                &geids16, &gwts16, 4.0, 25.0, &mut gint16, &mut gout16, false,
            ).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cout16, &gout16) < 5e-2);

            // Direct prezeroed F32 output path (used with fused mlp_sconv clear_x)
            let mut cout_f32 = cpu.alloc_zeros(Shape::from_dims(&[t16, h]), DType::F32).unwrap();
            let mut gout_f32 = gpu.alloc_zeros(Shape::from_dims(&[t16, h]), DType::F32).unwrap();
            cpu.inkling2_moe_mxfp8(
                &cx16,
                &cpu.from_host_bytes(&w13_f, Shape::from_dims(&[e, 2 * inter, h]), DType::F8E4M3).unwrap(),
                &cpu.from_host_bytes(&w13_ms, Shape::from_dims(&[e, 2 * inter, h / 32]), DType::U8).unwrap(),
                &cpu.from_host_bytes(&w2_f, Shape::from_dims(&[e, h, inter]), DType::F8E4M3).unwrap(),
                &cpu.from_host_bytes(&w2_ms, Shape::from_dims(&[e, h, inter / 32]), DType::U8).unwrap(),
                &ceids16, &cwts16, 4.0, 25.0, &mut cint16, &mut cout_f32, true,
            ).unwrap();
            gpu.inkling2_moe_mxfp8(
                &gx16,
                &gpu.from_host_bytes(&w13_f, Shape::from_dims(&[e, 2 * inter, h]), DType::F8E4M3).unwrap(),
                &gpu.from_host_bytes(&w13_ms, Shape::from_dims(&[e, 2 * inter, h / 32]), DType::U8).unwrap(),
                &gpu.from_host_bytes(&w2_f, Shape::from_dims(&[e, h, inter]), DType::F8E4M3).unwrap(),
                &gpu.from_host_bytes(&w2_ms, Shape::from_dims(&[e, h, inter / 32]), DType::U8).unwrap(),
                &geids16, &gwts16, 4.0, 25.0, &mut gint16, &mut gout_f32, true,
            ).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cout_f32, &gout_f32) < 5e-2);
        }
    }

    #[test]
    fn parity_cuda_inkling2_marlin_nvfp4() {
        let cpu = CpuBackend::new();
        let gpu = CudaBackend::new(0).unwrap();
        let h = 128usize;
        let inter = 64usize;
        let e = 8usize;
        let top_k = 4usize;

        let nibbles = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let mut w13_qd = vec![0u8; e * 2 * inter * (h / 2)];
        for (i, b) in w13_qd.iter_mut().enumerate() {
            let lo = nibbles[(i * 3 + 1) % 16];
            let hi = nibbles[(i * 7 + 2) % 16];
            *b = lo | (hi << 4);
        }
        let w13_sc: Vec<u8> = (0..e * 2 * inter * (h / 16))
            .map(|i| rinfer_core::f32_to_e4m3(0.5 + ((i % 5) as f32) * 0.25))
            .collect();
        let w13_es: Vec<f32> = (0..e).map(|i| 0.1 + 0.02 * i as f32).collect();

        let mut w2_qd = vec![0u8; e * h * (inter / 2)];
        for (i, b) in w2_qd.iter_mut().enumerate() {
            let lo = nibbles[(i * 5 + 3) % 16];
            let hi = nibbles[(i * 11 + 1) % 16];
            *b = lo | (hi << 4);
        }
        let w2_sc: Vec<u8> = (0..e * h * (inter / 16))
            .map(|i| rinfer_core::f32_to_e4m3(0.5 + ((i % 4) as f32) * 0.25))
            .collect();
        let w2_es: Vec<f32> = (0..e).map(|i| 0.12 + 0.015 * i as f32).collect();

        let cw13_qd = cpu.from_host_bytes(&w13_qd, Shape::from_dims(&[e, 2 * inter, h / 2]), DType::U8).unwrap();
        let cw13_sc = cpu.from_host_bytes(&w13_sc, Shape::from_dims(&[e, 2 * inter, h / 16]), DType::F8E4M3).unwrap();
        let cw13_es = cpu.from_host_bytes(bytemuck::cast_slice(&w13_es), Shape::from_dims(&[e]), DType::F32).unwrap();
        let cw2_qd = cpu.from_host_bytes(&w2_qd, Shape::from_dims(&[e, h, inter / 2]), DType::U8).unwrap();
        let cw2_sc = cpu.from_host_bytes(&w2_sc, Shape::from_dims(&[e, h, inter / 16]), DType::F8E4M3).unwrap();
        let cw2_es = cpu.from_host_bytes(bytemuck::cast_slice(&w2_es), Shape::from_dims(&[e]), DType::F32).unwrap();

        let gw13_qd_raw = gpu.from_host_bytes(&w13_qd, Shape::from_dims(&[e, 2 * inter, h / 2]), DType::U8).unwrap();
        let gw13_sc_raw = gpu.from_host_bytes(&w13_sc, Shape::from_dims(&[e, 2 * inter, h / 16]), DType::F8E4M3).unwrap();
        let gw2_qd_raw = gpu.from_host_bytes(&w2_qd, Shape::from_dims(&[e, h, inter / 2]), DType::U8).unwrap();
        let gw2_sc_raw = gpu.from_host_bytes(&w2_sc, Shape::from_dims(&[e, h, inter / 16]), DType::F8E4M3).unwrap();
        let (gw13_p, gw13_sp) = gpu.inkling2_repack_nvfp4(&gw13_qd_raw, &gw13_sc_raw).unwrap().unwrap();
        let (gw2_p, gw2_sp) = gpu.inkling2_repack_nvfp4(&gw2_qd_raw, &gw2_sc_raw).unwrap().unwrap();
        let gw13_es = gpu.from_host_bytes(bytemuck::cast_slice(&w13_es), Shape::from_dims(&[e]), DType::F32).unwrap();
        let gw2_es = gpu.from_host_bytes(bytemuck::cast_slice(&w2_es), Shape::from_dims(&[e]), DType::F32).unwrap();

        for t in [1usize, 2usize, 4usize, 5usize, 16usize, 64usize] {
            let x_v: Vec<f32> = (0..t * h).map(|i| ((i % 19) as f32 - 9.0) * 0.08).collect();
            let eids: Vec<u32> = (0..t * top_k).map(|i| ((i * 3 + 1) % e) as u32).collect();
            let wts: Vec<f32> = (0..t * top_k).map(|i| 0.5 + (i % 4) as f32 * 0.25).collect();
            let cx = upload_f32_as(&cpu, &x_v, &[t, h], DType::BF16);
            let ceids = cpu.from_host_bytes(bytemuck::cast_slice(&eids), Shape::from_dims(&[t, top_k]), DType::U32).unwrap();
            let cwts = cpu.from_host_bytes(bytemuck::cast_slice(&wts), Shape::from_dims(&[t, top_k]), DType::F32).unwrap();
            let mut cint = cpu.alloc_zeros(Shape::from_dims(&[t * top_k, inter]), DType::F16).unwrap();
            let mut cout = cpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::BF16).unwrap();
            cpu.inkling2_moe_nvfp4(&cx, &cw13_qd, &cw13_sc, &cw13_es, &cw2_qd, &cw2_sc, &cw2_es, &ceids, &cwts, 4.0, 25.0, &mut cint, &mut cout, false).unwrap();

            let gx = upload_f32_as(&gpu, &x_v, &[t, h], DType::BF16);
            let geids = gpu.from_host_bytes(bytemuck::cast_slice(&eids), Shape::from_dims(&[t, top_k]), DType::U32).unwrap();
            let gwts = gpu.from_host_bytes(bytemuck::cast_slice(&wts), Shape::from_dims(&[t, top_k]), DType::F32).unwrap();
            let mut gint = gpu.alloc_zeros(Shape::from_dims(&[t * top_k, inter]), DType::F16).unwrap();
            let mut gout = gpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::BF16).unwrap();
            gpu.inkling2_moe_nvfp4_marlin(&gx, &gw13_p, &gw13_sp, &gw13_es, &gw2_p, &gw2_sp, &gw2_es, &geids, &gwts, 4.0, 25.0, &mut gint, &mut gout, false).unwrap();

            let diff = max_abs_diff(&cpu, &gpu, &cout, &gout);
            assert!(diff < 6e-2, "inkling2 Marlin NVFP4 T={t} diff={diff}");

            // Direct prezeroed F32 output path (T=1/8/16)
            let mut cout_f32 = cpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::F32).unwrap();
            let mut gout_f32 = gpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::F32).unwrap();
            cpu.inkling2_moe_nvfp4(&cx, &cw13_qd, &cw13_sc, &cw13_es, &cw2_qd, &cw2_sc, &cw2_es, &ceids, &cwts, 4.0, 25.0, &mut cint, &mut cout_f32, true).unwrap();
            gpu.inkling2_moe_nvfp4_marlin(&gx, &gw13_p, &gw13_sp, &gw13_es, &gw2_p, &gw2_sp, &gw2_es, &geids, &gwts, 4.0, 25.0, &mut gint, &mut gout_f32, true).unwrap();
            let diff_f32 = max_abs_diff(&cpu, &gpu, &cout_f32, &gout_f32);
            assert!(diff_f32 < 6e-2, "inkling2 Marlin NVFP4 F32 prezeroed T={t} diff={diff_f32}");
        }

        // H=1536, top_k=8, T=1 wave-matched down_m1_n128 parity check
        {
            let h_wide = 1536usize;
            let i_sm = 256usize;
            let e_w = 16usize;
            let tk_w = 8usize;
            let w13_q_w: Vec<u8> = (0..e_w * 2 * i_sm * (h_wide / 2))
                .map(|idx| nibbles[(idx * 7 + 2) % 16] | (nibbles[(idx * 11 + 5) % 16] << 4))
                .collect();
            let w13_s_w: Vec<u8> = (0..e_w * 2 * i_sm * (h_wide / 16))
                .map(|idx| rinfer_core::f32_to_e4m3(0.5 + ((idx % 4) as f32) * 0.25))
                .collect();
            let w13_e_w: Vec<f32> = (0..e_w).map(|idx| 0.1 + 0.01 * idx as f32).collect();
            let w2_q_w: Vec<u8> = (0..e_w * h_wide * (i_sm / 2))
                .map(|idx| nibbles[(idx * 5 + 1) % 16] | (nibbles[(idx * 13 + 3) % 16] << 4))
                .collect();
            let w2_s_w: Vec<u8> = (0..e_w * h_wide * (i_sm / 16))
                .map(|idx| rinfer_core::f32_to_e4m3(0.5 + ((idx % 4) as f32) * 0.25))
                .collect();
            let w2_e_w: Vec<f32> = (0..e_w).map(|idx| 0.12 + 0.01 * idx as f32).collect();

            let cw13_q = cpu.from_host_bytes(&w13_q_w, Shape::from_dims(&[e_w, 2 * i_sm, h_wide / 2]), DType::U8).unwrap();
            let cw13_s = cpu.from_host_bytes(&w13_s_w, Shape::from_dims(&[e_w, 2 * i_sm, h_wide / 16]), DType::F8E4M3).unwrap();
            let cw13_e = cpu.from_host_bytes(bytemuck::cast_slice(&w13_e_w), Shape::from_dims(&[e_w]), DType::F32).unwrap();
            let cw2_q = cpu.from_host_bytes(&w2_q_w, Shape::from_dims(&[e_w, h_wide, i_sm / 2]), DType::U8).unwrap();
            let cw2_s = cpu.from_host_bytes(&w2_s_w, Shape::from_dims(&[e_w, h_wide, i_sm / 16]), DType::F8E4M3).unwrap();
            let cw2_e = cpu.from_host_bytes(bytemuck::cast_slice(&w2_e_w), Shape::from_dims(&[e_w]), DType::F32).unwrap();

            let gw13_qr = gpu.from_host_bytes(&w13_q_w, Shape::from_dims(&[e_w, 2 * i_sm, h_wide / 2]), DType::U8).unwrap();
            let gw13_sr = gpu.from_host_bytes(&w13_s_w, Shape::from_dims(&[e_w, 2 * i_sm, h_wide / 16]), DType::F8E4M3).unwrap();
            let gw2_qr = gpu.from_host_bytes(&w2_q_w, Shape::from_dims(&[e_w, h_wide, i_sm / 2]), DType::U8).unwrap();
            let gw2_sr = gpu.from_host_bytes(&w2_s_w, Shape::from_dims(&[e_w, h_wide, i_sm / 16]), DType::F8E4M3).unwrap();
            let (gw13_pw, gw13_sw) = gpu.inkling2_repack_nvfp4(&gw13_qr, &gw13_sr).unwrap().unwrap();
            let (gw2_pw, gw2_sw) = gpu.inkling2_repack_nvfp4(&gw2_qr, &gw2_sr).unwrap().unwrap();
            let gw13_ew = gpu.from_host_bytes(bytemuck::cast_slice(&w13_e_w), Shape::from_dims(&[e_w]), DType::F32).unwrap();
            let gw2_ew = gpu.from_host_bytes(bytemuck::cast_slice(&w2_e_w), Shape::from_dims(&[e_w]), DType::F32).unwrap();

            let x_w: Vec<f32> = (0..h_wide).map(|idx| ((idx % 19) as f32 - 9.0) * 0.08).collect();
            let eids_w: Vec<u32> = (0..tk_w).map(|idx| ((idx * 3 + 1) % e_w) as u32).collect();
            let wts_w: Vec<f32> = (0..tk_w).map(|idx| 0.5 + (idx % 4) as f32 * 0.25).collect();
            let cx = upload_f32_as(&cpu, &x_w, &[1, h_wide], DType::BF16);
            let ceids = cpu.from_host_bytes(bytemuck::cast_slice(&eids_w), Shape::from_dims(&[1, tk_w]), DType::U32).unwrap();
            let cwts = cpu.from_host_bytes(bytemuck::cast_slice(&wts_w), Shape::from_dims(&[1, tk_w]), DType::F32).unwrap();
            let mut cint = cpu.alloc_zeros(Shape::from_dims(&[tk_w, i_sm]), DType::F16).unwrap();
            let mut cout = cpu.alloc_zeros(Shape::from_dims(&[1, h_wide]), DType::F32).unwrap();
            cpu.inkling2_moe_nvfp4(&cx, &cw13_q, &cw13_s, &cw13_e, &cw2_q, &cw2_s, &cw2_e, &ceids, &cwts, 4.0, 25.0, &mut cint, &mut cout, true).unwrap();

            let gx = upload_f32_as(&gpu, &x_w, &[1, h_wide], DType::BF16);
            let geids = gpu.from_host_bytes(bytemuck::cast_slice(&eids_w), Shape::from_dims(&[1, tk_w]), DType::U32).unwrap();
            let gwts = gpu.from_host_bytes(bytemuck::cast_slice(&wts_w), Shape::from_dims(&[1, tk_w]), DType::F32).unwrap();
            let mut gint = gpu.alloc_zeros(Shape::from_dims(&[tk_w, i_sm]), DType::F16).unwrap();
            let mut gout = gpu.alloc_zeros(Shape::from_dims(&[1, h_wide]), DType::F32).unwrap();
            gpu.inkling2_moe_nvfp4_marlin(&gx, &gw13_pw, &gw13_sw, &gw13_ew, &gw2_pw, &gw2_sw, &gw2_ew, &geids, &gwts, 4.0, 25.0, &mut gint, &mut gout, true).unwrap();
            let diff_w = max_abs_diff(&cpu, &gpu, &cout, &gout);
            assert!(diff_w < 6e-2, "inkling2 Marlin NVFP4 H=1536 n128 diff={diff_w}");
        }
    }

    #[test]
    fn parity_cuda_inkling2_fused_ops_and_split_qgate() {
        let cpu = CpuBackend::new();
        let gpu = CudaBackend::new(0).unwrap();

        // 1. inkling2_dual_rmsnorm_concat + inkling2_fused_fg_message_gate
        let t = 3usize;
        let h = 128usize;
        let rank = 32usize;
        let hv: Vec<f32> = (0..t * h).map(|i| ((i % 23) as f32 - 11.0) * 0.08).collect();
        let mv: Vec<f32> = (0..t * h).map(|i| ((i % 19) as f32 - 9.0) * 0.08).collect();
        let ch = upload_f32_as(&cpu, &hv, &[t, h], DType::F32);
        let cm = upload_f32_as(&cpu, &mv, &[t, h], DType::F32);
        let gh = upload_f32_as(&gpu, &hv, &[t, h], DType::F32);
        let gm = upload_f32_as(&gpu, &mv, &[t, h], DType::F32);
        let mut ccat = cpu.alloc_zeros(Shape::from_dims(&[t, 2 * h]), DType::BF16).unwrap();
        let mut gcat = gpu.alloc_zeros(Shape::from_dims(&[t, 2 * h]), DType::BF16).unwrap();
        cpu.inkling2_dual_rmsnorm_concat(&ch, &cm, 1e-6, &mut ccat).unwrap();
        gpu.inkling2_dual_rmsnorm_concat(&gh, &gm, 1e-6, &mut gcat).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &ccat, &gcat) < 2e-2);

        let dv: Vec<f32> = (0..t * rank).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let fwv: Vec<f32> = (0..h * rank).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let gwv: Vec<f32> = (0..h * rank).map(|i| ((i % 15) as f32 - 7.0) * 0.05).collect();
        let cd = upload_f32_as(&cpu, &dv, &[t, rank], DType::BF16);
        let cfw = upload_f32_as(&cpu, &fwv, &[h, rank], DType::BF16);
        let cgw = upload_f32_as(&cpu, &gwv, &[h, rank], DType::BF16);
        let mut cfg_out = cpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::F32).unwrap();
        cpu.inkling2_fused_fg_message_gate(&ch, &cm, &cd, &cfw, &cgw, &mut cfg_out).unwrap();
        let gd = upload_f32_as(&gpu, &dv, &[t, rank], DType::BF16);
        let gfw = upload_f32_as(&gpu, &fwv, &[h, rank], DType::BF16);
        let ggw = upload_f32_as(&gpu, &gwv, &[h, rank], DType::BF16);
        let mut gfg_out = gpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::F32).unwrap();
        gpu.inkling2_fused_fg_message_gate(&gh, &gm, &gd, &gfw, &ggw, &mut gfg_out).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &cfg_out, &gfg_out) < 2e-2);

        // 1b. batched 3x F32 message gate (dual_rmsnorm_concat_3 + message_gate_down[_3] + fused_fg_3 + rmsnorm_3)
        let dw_v: Vec<f32> = (0..rank * 2 * h).map(|i| ((i % 21) as f32 - 10.0) * 0.04).collect();
        let nw_v: Vec<f32> = (0..h).map(|i| 0.8 + (i % 5) as f32 * 0.05).collect();
        let cdw = upload_f32_as(&cpu, &dw_v, &[rank, 2 * h], DType::BF16);
        let cnw = upload_f32_as(&cpu, &nw_v, &[h], DType::BF16);
        let gdw = upload_f32_as(&gpu, &dw_v, &[rank, 2 * h], DType::BF16);
        let gnw = upload_f32_as(&gpu, &nw_v, &[h], DType::BF16);

        let mut ccat3 = cpu.alloc_zeros(Shape::from_dims(&[3 * t, 2 * h]), DType::F32).unwrap();
        let mut cdown3 = cpu.alloc_zeros(Shape::from_dims(&[3 * t, rank]), DType::F32).unwrap();
        let mut gcat3 = gpu.alloc_zeros(Shape::from_dims(&[3 * t, 2 * h]), DType::F32).unwrap();
        let mut gdown3 = gpu.alloc_zeros(Shape::from_dims(&[3 * t, rank]), DType::F32).unwrap();
        cpu.inkling2_dual_rmsnorm_concat_3([&ch, &ch, &ch], [&cm, &cm, &cm], 1e-6, &mut ccat3).unwrap();
        gpu.inkling2_dual_rmsnorm_concat_3([&gh, &gh, &gh], [&gm, &gm, &gm], 1e-6, &mut gcat3).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &ccat3, &gcat3) < 1e-4);

        cpu.inkling2_message_gate_down_3(&ccat3, [&cdw, &cdw, &cdw], &mut cdown3).unwrap();
        gpu.inkling2_message_gate_down_3(&gcat3, [&gdw, &gdw, &gdw], &mut gdown3).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &cdown3, &gdown3) < 2e-2);

        let mut cdown1 = cpu.alloc_zeros(Shape::from_dims(&[t, rank]), DType::F32).unwrap();
        let mut gdown1 = gpu.alloc_zeros(Shape::from_dims(&[t, rank]), DType::F32).unwrap();
        cpu.inkling2_message_gate_down(&ccat3.slice_outer(0, t).unwrap(), &cdw, &mut cdown1).unwrap();
        gpu.inkling2_message_gate_down(&gcat3.slice_outer(0, t).unwrap(), &gdw, &mut gdown1).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &cdown1, &gdown1) < 2e-2);

        let mut co0 = cpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::F32).unwrap();
        let mut co1 = cpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::F32).unwrap();
        let mut co2 = cpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::F32).unwrap();
        let mut go0 = gpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::F32).unwrap();
        let mut go1 = gpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::F32).unwrap();
        let mut go2 = gpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::F32).unwrap();
        cpu.inkling2_fused_fg_message_gate_3(
            [&ch, &ch, &ch],
            [&cm, &cm, &cm],
            &cdown3,
            [&cfw, &cfw, &cfw],
            [&cgw, &cgw, &cgw],
            &mut [&mut co0, &mut co1, &mut co2],
        ).unwrap();
        gpu.inkling2_fused_fg_message_gate_3(
            [&gh, &gh, &gh],
            [&gm, &gm, &gm],
            &gdown3,
            [&gfw, &gfw, &gfw],
            [&ggw, &ggw, &ggw],
            &mut [&mut go0, &mut go1, &mut go2],
        ).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &co0, &go0) < 2e-2);
        assert!(max_abs_diff(&cpu, &gpu, &co1, &go1) < 2e-2);
        assert!(max_abs_diff(&cpu, &gpu, &co2, &go2) < 2e-2);

        let mut crn0 = cpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::BF16).unwrap();
        let mut crn1 = cpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::BF16).unwrap();
        let mut crn2 = cpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::BF16).unwrap();
        let mut grn0 = gpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::BF16).unwrap();
        let mut grn1 = gpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::BF16).unwrap();
        let mut grn2 = gpu.alloc_zeros(Shape::from_dims(&[t, h]), DType::BF16).unwrap();
        cpu.inkling2_rmsnorm_3([&co0, &co1, &co2], [&cnw, &cnw, &cnw], 1e-6, 0.0, &mut [&mut crn0, &mut crn1, &mut crn2]).unwrap();
        gpu.inkling2_rmsnorm_3([&go0, &go1, &go2], [&gnw, &gnw, &gnw], 1e-6, 0.0, &mut [&mut grn0, &mut grn1, &mut grn2]).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &crn0, &grn0) < 2e-2);
        assert!(max_abs_diff(&cpu, &gpu, &crn1, &grn1) < 2e-2);
        assert!(max_abs_diff(&cpu, &gpu, &crn2, &grn2) < 2e-2);

        // 2. inkling2_split_qgrs_l2_clip
        let nh = 4usize;
        let hd = 16usize;
        let d_rel = 8usize;
        let qd = nh * hd;
        let qgrs_cols = 2 * qd + nh * d_rel + nh;
        let qgrs_v: Vec<f32> = (0..2 * qgrs_cols).map(|i| ((i % 29) as f32 - 14.0) * 0.15).collect();
        let qs_v: Vec<f32> = (0..nh * hd).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let rs_v: Vec<f32> = (0..nh * d_rel).map(|i| 0.5 + (i % 5) as f32 * 0.1).collect();
        let pos_v = vec![12i32, 40];
        let cqgrs = upload_f32_as(&cpu, &qgrs_v, &[2, qgrs_cols], DType::BF16);
        let cqs = upload_f32_as(&cpu, &qs_v, &[nh, hd], DType::BF16);
        let crs = upload_f32_as(&cpu, &rs_v, &[nh, d_rel], DType::BF16);
        let cpos = cpu.from_host_bytes(bytemuck::cast_slice(&pos_v), Shape::from_dims(&[2]), DType::I32).unwrap();
        let (mut cq_o, mut cg_o, mut cr_o, mut cs_o) = (
            cpu.alloc_zeros(Shape::from_dims(&[2, qd]), DType::BF16).unwrap(),
            cpu.alloc_zeros(Shape::from_dims(&[2, qd]), DType::BF16).unwrap(),
            cpu.alloc_zeros(Shape::from_dims(&[2, nh * d_rel]), DType::BF16).unwrap(),
            cpu.alloc_zeros(Shape::from_dims(&[2, nh]), DType::BF16).unwrap(),
        );
        cpu.inkling2_split_qgrs_l2_clip(&cqgrs, &cqs, &crs, Some(&cpos), nh, hd, d_rel, 1.5, 1.2, 0.25, 16.0, &mut cq_o, &mut cg_o, &mut cr_o, &mut cs_o).unwrap();

        let gqgrs = upload_f32_as(&gpu, &qgrs_v, &[2, qgrs_cols], DType::BF16);
        let gqs = upload_f32_as(&gpu, &qs_v, &[nh, hd], DType::BF16);
        let grs = upload_f32_as(&gpu, &rs_v, &[nh, d_rel], DType::BF16);
        let gpos = gpu.from_host_bytes(bytemuck::cast_slice(&pos_v), Shape::from_dims(&[2]), DType::I32).unwrap();
        let (mut gq_o, mut gg_o, mut gr_o, mut gs_o) = (
            gpu.alloc_zeros(Shape::from_dims(&[2, qd]), DType::BF16).unwrap(),
            gpu.alloc_zeros(Shape::from_dims(&[2, qd]), DType::BF16).unwrap(),
            gpu.alloc_zeros(Shape::from_dims(&[2, nh * d_rel]), DType::BF16).unwrap(),
            gpu.alloc_zeros(Shape::from_dims(&[2, nh]), DType::BF16).unwrap(),
        );
        gpu.inkling2_split_qgrs_l2_clip(&gqgrs, &gqs, &grs, Some(&gpos), nh, hd, d_rel, 1.5, 1.2, 0.25, 16.0, &mut gq_o, &mut gg_o, &mut gr_o, &mut gs_o).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &cq_o, &gq_o) < 2e-2);
        assert!(max_abs_diff(&cpu, &gpu, &cg_o, &gg_o) < 2e-2);
        assert!(max_abs_diff(&cpu, &gpu, &cr_o, &gr_o) < 2e-2);
        assert!(max_abs_diff(&cpu, &gpu, &cs_o, &gs_o) < 2e-2);

        // 3. split_qgate_kv (per-head Q+Gate + KV, plus q_dim=0 KV-only)
        let kvd = 32usize;
        let fused_v: Vec<f32> = (0..t * (2 * qd + 2 * kvd)).map(|i| ((i % 41) as f32 - 20.0) * 0.1).collect();
        let cf = upload_f32_as(&cpu, &fused_v, &[t, 2 * qd + 2 * kvd], DType::BF16);
        let gf = upload_f32_as(&gpu, &fused_v, &[t, 2 * qd + 2 * kvd], DType::BF16);
        let (mut cqo, mut cgo, mut cko, mut cvo) = (
            cpu.alloc_zeros(Shape::from_dims(&[t, qd]), DType::BF16).unwrap(),
            cpu.alloc_zeros(Shape::from_dims(&[t, qd]), DType::BF16).unwrap(),
            cpu.alloc_zeros(Shape::from_dims(&[t, kvd]), DType::BF16).unwrap(),
            cpu.alloc_zeros(Shape::from_dims(&[t, kvd]), DType::BF16).unwrap(),
        );
        let (mut gqo, mut ggo, mut gko, mut gvo) = (
            gpu.alloc_zeros(Shape::from_dims(&[t, qd]), DType::BF16).unwrap(),
            gpu.alloc_zeros(Shape::from_dims(&[t, qd]), DType::BF16).unwrap(),
            gpu.alloc_zeros(Shape::from_dims(&[t, kvd]), DType::BF16).unwrap(),
            gpu.alloc_zeros(Shape::from_dims(&[t, kvd]), DType::BF16).unwrap(),
        );
        cpu.split_qgate_kv(&cf, qd, hd, kvd, &mut cqo, &mut cgo, Some(&mut cko), Some(&mut cvo)).unwrap();
        gpu.split_qgate_kv(&gf, qd, hd, kvd, &mut gqo, &mut ggo, Some(&mut gko), Some(&mut gvo)).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &cqo, &gqo) < 1e-3);
        assert!(max_abs_diff(&cpu, &gpu, &cgo, &ggo) < 1e-3);
        assert!(max_abs_diff(&cpu, &gpu, &cko, &gko) < 1e-3);
        assert!(max_abs_diff(&cpu, &gpu, &cvo, &gvo) < 1e-3);

        let kvo_v: Vec<f32> = (0..t * 2 * kvd).map(|i| ((i % 31) as f32 - 15.0) * 0.1).collect();
        let ckf = upload_f32_as(&cpu, &kvo_v, &[t, 2 * kvd], DType::BF16);
        let gkf = upload_f32_as(&gpu, &kvo_v, &[t, 2 * kvd], DType::BF16);
        cpu.split_qgate_kv(&ckf, 0, 1, kvd, &mut cqo, &mut cgo, Some(&mut cko), Some(&mut cvo)).unwrap();
        gpu.split_qgate_kv(&gkf, 0, 1, kvd, &mut gqo, &mut ggo, Some(&mut gko), Some(&mut gvo)).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &cko, &gko) < 1e-3);
        assert!(max_abs_diff(&cpu, &gpu, &cvo, &gvo) < 1e-3);

        // 4. inkling2_sconv_static_add_residual (prefill + decode, both attn_sconv and mlp_sconv modes)
        let sc_c = 64usize;
        let k_sz = 4usize;
        let max_slots = 4usize;
        let qsl = vec![0i32, 3, 5];
        let slots = vec![2u32, 0u32];
        let x_sv: Vec<f32> = (0..5 * sc_c).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let w_sv: Vec<f32> = (0..sc_c * k_sz).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
        let r_sv: Vec<f32> = (0..5 * sc_c).map(|i| ((i % 13) as f32 - 6.0) * 0.15).collect();

        for dt in [DType::BF16, DType::F16] {
            let mut cx_s = upload_f32_as(&cpu, &x_sv, &[5, sc_c], dt);
            let cw_s = upload_f32_as(&cpu, &w_sv, &[sc_c, k_sz], DType::F32);
            let cr_in = upload_f32_as(&cpu, &r_sv, &[5, sc_c], dt);
            let cqsl = cpu.from_host_bytes(bytemuck::cast_slice(&qsl), Shape::from_dims(&[3]), DType::I32).unwrap();
            let csl = cpu.from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[2]), DType::U32).unwrap();
            let mut cpool = cpu.alloc_zeros(Shape::from_dims(&[max_slots, sc_c, k_sz - 1]), DType::F32).unwrap();
            let mut cres = cpu.alloc_zeros(Shape::from_dims(&[5, sc_c]), DType::F32).unwrap();
            cpu.inkling2_sconv_static_add_residual(
                &mut cx_s, &cw_s, &mut cpool, &csl, Some(&cqsl), 2, k_sz, Some(&cr_in), &mut cres, None, false,
            ).unwrap();

            let mut gx_s = upload_f32_as(&gpu, &x_sv, &[5, sc_c], dt);
            let gw_s = upload_f32_as(&gpu, &w_sv, &[sc_c, k_sz], DType::F32);
            let gr_in = upload_f32_as(&gpu, &r_sv, &[5, sc_c], dt);
            let gqsl = gpu.from_host_bytes(bytemuck::cast_slice(&qsl), Shape::from_dims(&[3]), DType::I32).unwrap();
            let gsl = gpu.from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[2]), DType::U32).unwrap();
            let mut gpool = gpu.alloc_zeros(Shape::from_dims(&[max_slots, sc_c, k_sz - 1]), DType::F32).unwrap();
            let mut gres = gpu.alloc_zeros(Shape::from_dims(&[5, sc_c]), DType::F32).unwrap();
            gpu.inkling2_sconv_static_add_residual(
                &mut gx_s, &gw_s, &mut gpool, &gsl, Some(&gqsl), 2, k_sz, Some(&gr_in), &mut gres, None, false,
            ).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cres, &gres) < 1e-3);
            assert!(max_abs_diff(&cpu, &gpu, &cpool, &gpool) < 1e-4);

            // Decode with residual_in = None, out_dt = Some
            let mut cx_d = upload_f32_as(&cpu, &x_sv[0..2 * sc_c], &[2, sc_c], dt);
            let mut gx_d = upload_f32_as(&gpu, &x_sv[0..2 * sc_c], &[2, sc_c], dt);
            let mut cres_d = upload_f32_as(&cpu, &r_sv[0..2 * sc_c], &[2, sc_c], DType::F32);
            let mut gres_d = upload_f32_as(&gpu, &r_sv[0..2 * sc_c], &[2, sc_c], DType::F32);
            let mut cout_d = cpu.alloc_zeros(Shape::from_dims(&[2, sc_c]), dt).unwrap();
            let mut gout_d = gpu.alloc_zeros(Shape::from_dims(&[2, sc_c]), dt).unwrap();
            cpu.inkling2_sconv_static_add_residual(
                &mut cx_d, &cw_s, &mut cpool, &csl, None, 2, k_sz, None, &mut cres_d, Some(&mut cout_d), false,
            ).unwrap();
            gpu.inkling2_sconv_static_add_residual(
                &mut gx_d, &gw_s, &mut gpool, &gsl, None, 2, k_sz, None, &mut gres_d, Some(&mut gout_d), false,
            ).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cres_d, &gres_d) < 1e-3);
            assert!(max_abs_diff(&cpu, &gpu, &cout_d, &gout_d) < 2e-2);
        }

        // 4b. sconv_static_add_residual with F32 X + clear_x = true
        {
            let mut cx_f = upload_f32_as(&cpu, &x_sv[0..2 * sc_c], &[2, sc_c], DType::F32);
            let mut gx_f = upload_f32_as(&gpu, &x_sv[0..2 * sc_c], &[2, sc_c], DType::F32);
            let cw_s = upload_f32_as(&cpu, &w_sv, &[sc_c, k_sz], DType::F32);
            let gw_s = upload_f32_as(&gpu, &w_sv, &[sc_c, k_sz], DType::F32);
            let csl = cpu.from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[2]), DType::U32).unwrap();
            let gsl = gpu.from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[2]), DType::U32).unwrap();
            let mut cpool = cpu.alloc_zeros(Shape::from_dims(&[max_slots, sc_c, k_sz - 1]), DType::F32).unwrap();
            let mut gpool = gpu.alloc_zeros(Shape::from_dims(&[max_slots, sc_c, k_sz - 1]), DType::F32).unwrap();
            let mut cres = upload_f32_as(&cpu, &r_sv[0..2 * sc_c], &[2, sc_c], DType::F32);
            let mut gres = upload_f32_as(&gpu, &r_sv[0..2 * sc_c], &[2, sc_c], DType::F32);
            let mut cout = cpu.alloc_zeros(Shape::from_dims(&[2, sc_c]), DType::BF16).unwrap();
            let mut gout = gpu.alloc_zeros(Shape::from_dims(&[2, sc_c]), DType::BF16).unwrap();
            cpu.inkling2_sconv_static_add_residual(
                &mut cx_f, &cw_s, &mut cpool, &csl, None, 2, k_sz, None, &mut cres, Some(&mut cout), true,
            ).unwrap();
            gpu.inkling2_sconv_static_add_residual(
                &mut gx_f, &gw_s, &mut gpool, &gsl, None, 2, k_sz, None, &mut gres, Some(&mut gout), true,
            ).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cres, &gres) < 1e-4);
            assert!(max_abs_diff(&cpu, &gpu, &cout, &gout) < 2e-2);
            let gz_bytes = gpu.copy_to_host(&gx_f).unwrap();
            let gz: &[f32] = bytemuck::cast_slice(&gz_bytes);
            assert!(gz.iter().all(|&v| v == 0.0), "clear_x did not zero F32 X on GPU");
        }

        // 5. inkling2_kv_norm_and_cache (D=128 and D=16, BF16 and F16, with -1 slot skip)
        for &(kv_d, dt) in &[(128usize, DType::BF16), (16usize, DType::F16)] {
            let kv_t = 3usize;
            let h_kv = 2usize;
            let bs = 4usize;
            let num_blks = 3usize;
            let kv_k: Vec<f32> = (0..kv_t * h_kv * kv_d).map(|i| ((i % 29) as f32 - 14.0) * 0.4).collect();
            let kv_v: Vec<f32> = (0..kv_t * h_kv * kv_d).map(|i| ((i % 23) as f32 - 11.0) * 0.25).collect();
            let sm = vec![1i32, -1i32, 9i32];

            let ck = upload_f32_as(&cpu, &kv_k, &[kv_t, h_kv, kv_d], dt);
            let cv = upload_f32_as(&cpu, &kv_v, &[kv_t, h_kv, kv_d], dt);
            let csm = cpu.from_host_bytes(bytemuck::cast_slice(&sm), Shape::from_dims(&[kv_t]), DType::I32).unwrap();
            let mut ckc = cpu.alloc_zeros(Shape::from_dims(&[num_blks, h_kv, bs, kv_d]), dt).unwrap();
            let mut cvc = cpu.alloc_zeros(Shape::from_dims(&[num_blks, h_kv, bs, kv_d]), dt).unwrap();
            cpu.inkling2_kv_norm_and_cache(&ck, &cv, &mut ckc, &mut cvc, &csm, 22.627417, 1e-6, None).unwrap();

            let gk = upload_f32_as(&gpu, &kv_k, &[kv_t, h_kv, kv_d], dt);
            let gv = upload_f32_as(&gpu, &kv_v, &[kv_t, h_kv, kv_d], dt);
            let gsm = gpu.from_host_bytes(bytemuck::cast_slice(&sm), Shape::from_dims(&[kv_t]), DType::I32).unwrap();
            let mut gkc = gpu.alloc_zeros(Shape::from_dims(&[num_blks, h_kv, bs, kv_d]), dt).unwrap();
            let mut gvc = gpu.alloc_zeros(Shape::from_dims(&[num_blks, h_kv, bs, kv_d]), dt).unwrap();
            gpu.inkling2_kv_norm_and_cache(&gk, &gv, &mut gkc, &mut gvc, &gsm, 22.627417, 1e-6, None).unwrap();

            assert!(max_abs_diff(&cpu, &gpu, &ckc, &gkc) < 2e-2);
            assert!(max_abs_diff(&cpu, &gpu, &cvc, &gvc) < 2e-2);
        }

        // 6. inkling2_router_topk_fused (T=1 and T=4, E=64, top_k=8, F32 and BF16 gate_w)
        for gw_dt in [DType::F32, DType::BF16] {
            for rt in [1usize, 4usize] {
                let rh = 256usize;
                let re = 64usize;
                let rtopk = 8usize;
                let rx: Vec<f32> = (0..rt * rh).map(|i| ((i % 23) as f32 - 11.0) * 0.08).collect();
                let rgw: Vec<f32> = (0..re * rh).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
                let rgb: Vec<f32> = (0..re).map(|i| (i as f32) * 0.01 - 0.3).collect();

                let crx = upload_f32_as(&cpu, &rx, &[rt, rh], DType::BF16);
                let crgw = upload_f32_as(&cpu, &rgw, &[re, rh], gw_dt);
                let crgb = upload_f32_as(&cpu, &rgb, &[re], DType::F32);
                let mut ceids = cpu.alloc_zeros(Shape::from_dims(&[rt, rtopk]), DType::U32).unwrap();
                let mut cwts = cpu.alloc_zeros(Shape::from_dims(&[rt, rtopk]), DType::F32).unwrap();
                cpu.inkling2_router_topk_fused(&crx, &crgw, Some(&crgb), rtopk, true, true, 2.5, &mut ceids, &mut cwts).unwrap();

                let grx = upload_f32_as(&gpu, &rx, &[rt, rh], DType::BF16);
                let grgw = upload_f32_as(&gpu, &rgw, &[re, rh], gw_dt);
                let grgb = upload_f32_as(&gpu, &rgb, &[re], DType::F32);
                let mut geids = gpu.alloc_zeros(Shape::from_dims(&[rt, rtopk]), DType::U32).unwrap();
                let mut gwts = gpu.alloc_zeros(Shape::from_dims(&[rt, rtopk]), DType::F32).unwrap();
                gpu.inkling2_router_topk_fused(&grx, &grgw, Some(&grgb), rtopk, true, true, 2.5, &mut geids, &mut gwts).unwrap();

                let c_id_b = cpu.copy_to_host(&ceids).unwrap();
                let g_id_b = gpu.copy_to_host(&geids).unwrap();
                assert_eq!(c_id_b, g_id_b, "router_topk_fused expert ids mismatch (gw_dt={gw_dt}, rt={rt})");
                assert!(max_abs_diff(&cpu, &gpu, &cwts, &gwts) < 2e-3, "router_topk_fused wts mismatch (gw_dt={gw_dt}, rt={rt})");
            }
        }

        // 7. inkling2_message_gate_fused (F32 H/M, BF16 weights, rank=64)
        {
            let mgt = 2usize;
            let mgh = 256usize;
            let mgr = 64usize;
            let mghv: Vec<f32> = (0..mgt * mgh).map(|i| ((i % 23) as f32 - 11.0) * 0.08).collect();
            let mgmv: Vec<f32> = (0..mgt * mgh).map(|i| ((i % 19) as f32 - 9.0) * 0.09).collect();
            let mgdw: Vec<f32> = (0..mgr * 2 * mgh).map(|i| ((i % 17) as f32 - 8.0) * 0.04).collect();
            let mgfw: Vec<f32> = (0..mgh * mgr).map(|i| ((i % 13) as f32 - 6.0) * 0.06).collect();
            let mggw: Vec<f32> = (0..mgh * mgr).map(|i| ((i % 15) as f32 - 7.0) * 0.05).collect();

            let ch = upload_f32_as(&cpu, &mghv, &[mgt, mgh], DType::F32);
            let cm = upload_f32_as(&cpu, &mgmv, &[mgt, mgh], DType::F32);
            let cdw = upload_f32_as(&cpu, &mgdw, &[mgr, 2 * mgh], DType::BF16);
            let cfw = upload_f32_as(&cpu, &mgfw, &[mgh, mgr], DType::BF16);
            let cgw = upload_f32_as(&cpu, &mggw, &[mgh, mgr], DType::BF16);
            let mut cout = cpu.alloc_zeros(Shape::from_dims(&[mgt, mgh]), DType::F32).unwrap();
            cpu.inkling2_message_gate_fused(&ch, &cm, &cdw, &cfw, &cgw, 1e-6, &mut cout).unwrap();

            let gh = upload_f32_as(&gpu, &mghv, &[mgt, mgh], DType::F32);
            let gm = upload_f32_as(&gpu, &mgmv, &[mgt, mgh], DType::F32);
            let gdw = upload_f32_as(&gpu, &mgdw, &[mgr, 2 * mgh], DType::BF16);
            let gfw = upload_f32_as(&gpu, &mgfw, &[mgh, mgr], DType::BF16);
            let ggw = upload_f32_as(&gpu, &mggw, &[mgh, mgr], DType::BF16);
            let mut gout = gpu.alloc_zeros(Shape::from_dims(&[mgt, mgh]), DType::F32).unwrap();
            gpu.inkling2_message_gate_fused(&gh, &gm, &gdw, &gfw, &ggw, 1e-6, &mut gout).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &cout, &gout) < 2e-3);
        }

        // 8. inkling2_attn_res_mix_rmsnorm (Q=3 multi-query and Q=1 single-query, mixed state dtypes)
        {
            let art = 3usize;
            let arh = 256usize;
            let s0v: Vec<f32> = (0..art * arh).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
            let s1v: Vec<f32> = (0..art * arh).map(|i| ((i % 23) as f32 - 11.0) * 0.08).collect();
            let q3v: Vec<f32> = (0..3 * arh).map(|i| ((i % 17) as f32 - 8.0) * 0.09).collect();
            let nw0v: Vec<f32> = (0..arh).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
            let nw1v: Vec<f32> = (0..arh).map(|i| 0.9 + (i % 5) as f32 * 0.04).collect();
            let nw2v: Vec<f32> = (0..arh).map(|i| 0.7 + (i % 9) as f32 * 0.03).collect();

            let cs0 = upload_f32_as(&cpu, &s0v, &[art, arh], DType::BF16);
            let cs1 = upload_f32_as(&cpu, &s1v, &[art, arh], DType::F32);
            let cq3 = upload_f32_as(&cpu, &q3v, &[3, arh], DType::F32);
            let cnw0 = upload_f32_as(&cpu, &nw0v, &[arh], DType::BF16);
            let cnw1 = upload_f32_as(&cpu, &nw1v, &[arh], DType::BF16);
            let cnw2 = upload_f32_as(&cpu, &nw2v, &[arh], DType::BF16);
            let mut co0 = cpu.alloc_zeros(Shape::from_dims(&[art, arh]), DType::BF16).unwrap();
            let mut co1 = cpu.alloc_zeros(Shape::from_dims(&[art, arh]), DType::BF16).unwrap();
            let mut co2 = cpu.alloc_zeros(Shape::from_dims(&[art, arh]), DType::BF16).unwrap();
            cpu.inkling2_attn_res_mix_rmsnorm(
                &[&cs0, &cs1],
                &cq3,
                &[&cnw0, &cnw1, &cnw2],
                1e-6,
                &mut [&mut co0, &mut co1, &mut co2],
            ).unwrap();

            let gs0 = upload_f32_as(&gpu, &s0v, &[art, arh], DType::BF16);
            let gs1 = upload_f32_as(&gpu, &s1v, &[art, arh], DType::F32);
            let gq3 = upload_f32_as(&gpu, &q3v, &[3, arh], DType::F32);
            let gnw0 = upload_f32_as(&gpu, &nw0v, &[arh], DType::BF16);
            let gnw1 = upload_f32_as(&gpu, &nw1v, &[arh], DType::BF16);
            let gnw2 = upload_f32_as(&gpu, &nw2v, &[arh], DType::BF16);
            let mut go0 = gpu.alloc_zeros(Shape::from_dims(&[art, arh]), DType::BF16).unwrap();
            let mut go1 = gpu.alloc_zeros(Shape::from_dims(&[art, arh]), DType::BF16).unwrap();
            let mut go2 = gpu.alloc_zeros(Shape::from_dims(&[art, arh]), DType::BF16).unwrap();
            gpu.inkling2_attn_res_mix_rmsnorm(
                &[&gs0, &gs1],
                &gq3,
                &[&gnw0, &gnw1, &gnw2],
                1e-6,
                &mut [&mut go0, &mut go1, &mut go2],
            ).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &co0, &go0) < 2e-2);
            assert!(max_abs_diff(&cpu, &gpu, &co1, &go1) < 2e-2);
            assert!(max_abs_diff(&cpu, &gpu, &co2, &go2) < 2e-2);

            // 9. inkling2_attn_res_msg_gate_rmsnorm (Q=3 full, Q=3 shared_res_q=true, Q=1, and queries=None)
            let mgr_f = 32usize;
            let mv0: Vec<f32> = (0..art * arh).map(|i| ((i % 17) as f32 - 8.0) * 0.08).collect();
            let mv1: Vec<f32> = (0..art * arh).map(|i| ((i % 13) as f32 - 6.0) * 0.09).collect();
            let mv2: Vec<f32> = (0..art * arh).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
            let dw_v: Vec<f32> = (0..mgr_f * 2 * arh).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
            let fw_v: Vec<f32> = (0..arh * mgr_f).map(|i| ((i % 15) as f32 - 7.0) * 0.04).collect();
            let gw_v: Vec<f32> = (0..arh * mgr_f).map(|i| ((i % 21) as f32 - 10.0) * 0.04).collect();
            let cm0 = upload_f32_as(&cpu, &mv0, &[art, arh], DType::F32);
            let cm1 = upload_f32_as(&cpu, &mv1, &[art, arh], DType::F32);
            let cm2 = upload_f32_as(&cpu, &mv2, &[art, arh], DType::F32);
            let cdw = upload_f32_as(&cpu, &dw_v, &[mgr_f, 2 * arh], DType::BF16);
            let cfw = upload_f32_as(&cpu, &fw_v, &[arh, mgr_f], DType::BF16);
            let cgw = upload_f32_as(&cpu, &gw_v, &[arh, mgr_f], DType::BF16);
            let gm0 = upload_f32_as(&gpu, &mv0, &[art, arh], DType::F32);
            let gm1 = upload_f32_as(&gpu, &mv1, &[art, arh], DType::F32);
            let gm2 = upload_f32_as(&gpu, &mv2, &[art, arh], DType::F32);
            let gdw = upload_f32_as(&gpu, &dw_v, &[mgr_f, 2 * arh], DType::BF16);
            let gfw = upload_f32_as(&gpu, &fw_v, &[arh, mgr_f], DType::BF16);
            let ggw = upload_f32_as(&gpu, &gw_v, &[arh, mgr_f], DType::BF16);

            for (shared_q, use_q) in [(false, true), (true, true), (false, false)] {
                let cq_arg = if use_q { Some(&cq3) } else { None };
                let gq_arg = if use_q { Some(&gq3) } else { None };
                let cs_arg: &[&Tensor] = if use_q { &[&cs0, &cs1] } else { &[&cs0] };
                let gs_arg: &[&Tensor] = if use_q { &[&gs0, &gs1] } else { &[&gs0] };
                cpu.inkling2_attn_res_msg_gate_rmsnorm(
                    cs_arg,
                    cq_arg,
                    shared_q,
                    &[&cm0, &cm1, &cm2],
                    &[&cdw, &cdw, &cdw],
                    &[&cfw, &cfw, &cfw],
                    &[&cgw, &cgw, &cgw],
                    &[&cnw0, &cnw1, &cnw2],
                    1e-6,
                    &mut [&mut co0, &mut co1, &mut co2],
                ).unwrap();
                gpu.inkling2_attn_res_msg_gate_rmsnorm(
                    gs_arg,
                    gq_arg,
                    shared_q,
                    &[&gm0, &gm1, &gm2],
                    &[&gdw, &gdw, &gdw],
                    &[&gfw, &gfw, &gfw],
                    &[&ggw, &ggw, &ggw],
                    &[&gnw0, &gnw1, &gnw2],
                    1e-6,
                    &mut [&mut go0, &mut go1, &mut go2],
                ).unwrap();
                assert!(max_abs_diff(&cpu, &gpu, &co0, &go0) < 3e-2, "fused attn_res_msg shared={shared_q} use_q={use_q} o0");
                assert!(max_abs_diff(&cpu, &gpu, &co1, &go1) < 3e-2, "fused attn_res_msg shared={shared_q} use_q={use_q} o1");
                assert!(max_abs_diff(&cpu, &gpu, &co2, &go2) < 3e-2, "fused attn_res_msg shared={shared_q} use_q={use_q} o2");
            }
            // Q=1 case (MLP controller)
            let q1 = cq3.slice_outer(0, 1).unwrap();
            let gq1 = gq3.slice_outer(0, 1).unwrap();
            cpu.inkling2_attn_res_msg_gate_rmsnorm(&[&cs0, &cs1], Some(&q1), false, &[&cm0], &[&cdw], &[&cfw], &[&cgw], &[&cnw0], 1e-6, &mut [&mut co0]).unwrap();
            gpu.inkling2_attn_res_msg_gate_rmsnorm(&[&gs0, &gs1], Some(&gq1), false, &[&gm0], &[&gdw], &[&gfw], &[&ggw], &[&gnw0], 1e-6, &mut [&mut go0]).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &co0, &go0) < 3e-2, "fused attn_res_msg Q=1");

            // 10. inkling2_kv_sconv_norm_cache (Static and Dynamic decode)
            let ns_d = 2usize;
            let hkv = 2usize;
            let hd_d = 64usize;
            let kvd_d = hkv * hd_d;
            let k_sz_d = 4usize;
            let hist_d = k_sz_d - 1;
            let blk_sz = 8usize;
            let kpv: Vec<f32> = (0..ns_d * kvd_d).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
            let vpv: Vec<f32> = (0..ns_d * kvd_d).map(|i| ((i % 11) as f32 - 5.0) * 0.12).collect();
            let kswv: Vec<f32> = (0..k_sz_d * kvd_d).map(|i| 0.15 + ((i % 7) as f32 - 3.0) * 0.04).collect();
            let vswv: Vec<f32> = (0..k_sz_d * kvd_d).map(|i| 0.2 + ((i % 5) as f32 - 2.0) * 0.05).collect();
            let kdwv: Vec<f32> = (0..ns_d * hkv * k_sz_d).map(|i| ((i % 9) as f32 - 4.0) * 0.06).collect();
            let pool_init: Vec<f32> = (0..max_slots * kvd_d * hist_d).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
            let sl_d = [1u32, 3u32];
            let sm_d = [2i32, 11i32];

            let c_kp = upload_f32_as(&cpu, &kpv, &[ns_d, kvd_d], DType::BF16);
            let c_vp = upload_f32_as(&cpu, &vpv, &[ns_d, kvd_d], DType::BF16);
            let c_ksw = upload_f32_as(&cpu, &kswv, &[kvd_d, k_sz_d], DType::F32);
            let c_vsw_dyn = upload_f32_as(&cpu, &vswv, &[k_sz_d, kvd_d], DType::F32);
            let c_kdw = upload_f32_as(&cpu, &kdwv, &[ns_d, hkv, k_sz_d], DType::BF16);
            let mut c_kpool = upload_f32_as(&cpu, &pool_init, &[max_slots, kvd_d, hist_d], DType::F32);
            let mut c_vpool = upload_f32_as(&cpu, &pool_init, &[max_slots, kvd_d, hist_d], DType::F32);
            let mut c_kcache = cpu.alloc_zeros(Shape::from_dims(&[3, hkv, blk_sz, hd_d]), DType::BF16).unwrap();
            let mut c_vcache = cpu.alloc_zeros(Shape::from_dims(&[3, hkv, blk_sz, hd_d]), DType::BF16).unwrap();
            let c_sld = cpu.from_host_bytes(bytemuck::cast_slice(&sl_d), Shape::from_dims(&[ns_d]), DType::U32).unwrap();
            let c_smd = cpu.from_host_bytes(bytemuck::cast_slice(&sm_d), Shape::from_dims(&[ns_d]), DType::I32).unwrap();

            let g_kp = upload_f32_as(&gpu, &kpv, &[ns_d, kvd_d], DType::BF16);
            let g_vp = upload_f32_as(&gpu, &vpv, &[ns_d, kvd_d], DType::BF16);
            let g_ksw = upload_f32_as(&gpu, &kswv, &[kvd_d, k_sz_d], DType::F32);
            let g_vsw_dyn = upload_f32_as(&gpu, &vswv, &[k_sz_d, kvd_d], DType::F32);
            let g_kdw = upload_f32_as(&gpu, &kdwv, &[ns_d, hkv, k_sz_d], DType::BF16);
            let mut g_kpool = upload_f32_as(&gpu, &pool_init, &[max_slots, kvd_d, hist_d], DType::F32);
            let mut g_vpool = upload_f32_as(&gpu, &pool_init, &[max_slots, kvd_d, hist_d], DType::F32);
            let mut g_kcache = gpu.alloc_zeros(Shape::from_dims(&[3, hkv, blk_sz, hd_d]), DType::BF16).unwrap();
            let mut g_vcache = gpu.alloc_zeros(Shape::from_dims(&[3, hkv, blk_sz, hd_d]), DType::BF16).unwrap();
            let g_sld = gpu.from_host_bytes(bytemuck::cast_slice(&sl_d), Shape::from_dims(&[ns_d]), DType::U32).unwrap();
            let g_smd = gpu.from_host_bytes(bytemuck::cast_slice(&sm_d), Shape::from_dims(&[ns_d]), DType::I32).unwrap();

            cpu.inkling2_kv_sconv_norm_cache(
                &c_kp, &c_vp, &c_ksw, None, &c_vsw_dyn, Some(&c_kdw),
                &mut c_kpool, &mut c_vpool, &c_sld,
                &mut c_kcache, &mut c_vcache, &c_smd,
                hkv, hd_d, k_sz_d, 1.8, 1e-6, None,
            ).unwrap();
            gpu.inkling2_kv_sconv_norm_cache(
                &g_kp, &g_vp, &g_ksw, None, &g_vsw_dyn, Some(&g_kdw),
                &mut g_kpool, &mut g_vpool, &g_sld,
                &mut g_kcache, &mut g_vcache, &g_smd,
                hkv, hd_d, k_sz_d, 1.8, 1e-6, None,
            ).unwrap();
            assert!(max_abs_diff(&cpu, &gpu, &c_kcache, &g_kcache) < 2e-2, "kv_sconv_norm_cache K");
            assert!(max_abs_diff(&cpu, &gpu, &c_vcache, &g_vcache) < 2e-2, "kv_sconv_norm_cache V");
            assert!(max_abs_diff(&cpu, &gpu, &c_kpool, &g_kpool) < 1e-4, "kv_sconv_norm_cache Kpool");
            assert!(max_abs_diff(&cpu, &gpu, &c_vpool, &g_vpool) < 1e-4, "kv_sconv_norm_cache Vpool");
        }
    }

    #[test]
    fn parity_cuda_fp8_b128_vec1_and_tc() {
        let cpu = CpuBackend::new();
        let gpu = CudaBackend::new(0).unwrap();
        let n = 256usize;
        let k = 256usize;
        let w_fp8: Vec<u8> = (0..n * k)
            .map(|i| rinfer_core::f32_to_e4m3(((i % 19) as f32 - 9.0) * 0.5))
            .collect();

        for scales in [[1e-4f32, 2.5e-4, 5e-4, 1.5e-4], [0.05f32, 0.12, 0.08, 0.2]] {
            let cw = QuantizedTensor::Fp8E4M3 {
                weight: cpu.from_host_bytes(&w_fp8, Shape::from_dims(&[n, k]), DType::F8E4M3).unwrap(),
                scale_inv: upload_f32_as(&cpu, &scales, &[2, 2], DType::BF16),
                block_size: [128, 128],
                out_features: n,
                in_features: k,
            };
            let gw = QuantizedTensor::Fp8E4M3 {
                weight: gpu.from_host_bytes(&w_fp8, Shape::from_dims(&[n, k]), DType::F8E4M3).unwrap(),
                scale_inv: upload_f32_as(&gpu, &scales, &[2, 2], DType::BF16),
                block_size: [128, 128],
                out_features: n,
                in_features: k,
            };
            for dt in [DType::BF16, DType::F16] {
                for m in [1usize, 2, 4, 8, 16, 32, 64, 128, 135, 256] {
                    let a_v: Vec<f32> = (0..m * k).map(|i| ((i % 29) as f32 - 14.0) * 0.06).collect();
                    let ca = upload_f32_as(&cpu, &a_v, &[m, k], dt);
                    let ga = upload_f32_as(&gpu, &a_v, &[m, k], dt);
                    let mut co = cpu.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                    let mut go = gpu.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                    cpu.quant_matmul(&ca, &cw, &mut co).unwrap();
                    gpu.quant_matmul(&ga, &gw, &mut go).unwrap();
                    let diff = max_abs_diff(&cpu, &gpu, &co, &go);
                    assert!(diff < 5e-2, "fp8 b128 dt={dt} m={m} scale0={} diff={diff}", scales[0]);
                }
            }
        }
    }

    #[test]
    fn parity_cuda_fp8_b128_qwen38_shapes() {
        let cpu = CpuBackend::new();
        let gpu = CudaBackend::new(0).unwrap();
        let k = 5120usize;
        let sc_cols = k / 128;

        for n in [4096usize, 5120usize, 17408usize] {
            let sc_rows = n / 128;
            let w_fp8: Vec<u8> = (0..n * k)
                .map(|i| rinfer_core::f32_to_e4m3((((i * 13 + 3) % 23) as f32 - 11.0) * 0.25))
                .collect();
            let scales: Vec<f32> = (0..sc_rows * sc_cols)
                .map(|i| 0.002f32 + 0.001f32 * ((i % 4) as f32))
                .collect();

            let cw = QuantizedTensor::Fp8E4M3 {
                weight: cpu.from_host_bytes(&w_fp8, Shape::from_dims(&[n, k]), DType::F8E4M3).unwrap(),
                scale_inv: upload_f32_as(&cpu, &scales, &[sc_rows, sc_cols], DType::BF16),
                block_size: [128, 128],
                out_features: n,
                in_features: k,
            };
            let gw = QuantizedTensor::Fp8E4M3 {
                weight: gpu.from_host_bytes(&w_fp8, Shape::from_dims(&[n, k]), DType::F8E4M3).unwrap(),
                scale_inv: upload_f32_as(&gpu, &scales, &[sc_rows, sc_cols], DType::BF16),
                block_size: [128, 128],
                out_features: n,
                in_features: k,
            };

            for dt in [DType::BF16, DType::F16] {
                for m in [1usize, 2, 4, 8, 16, 32, 64, 128, 135, 256] {
                    let a_v: Vec<f32> = (0..m * k)
                        .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.015)
                        .collect();
                    let ca = upload_f32_as(&cpu, &a_v, &[m, k], dt);
                    let ga = upload_f32_as(&gpu, &a_v, &[m, k], dt);
                    let mut co = cpu.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                    let mut go = gpu.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                    cpu.quant_matmul(&ca, &cw, &mut co).unwrap();
                    gpu.quant_matmul(&ga, &gw, &mut go).unwrap();
                    let diff = max_abs_diff(&cpu, &gpu, &co, &go);
                    assert!(diff < 5e-2, "fp8 b128 qwen38 dt={dt} n={n} m={m} diff={diff}");
                }
            }
        }

        // Cover M=1 narrow-N Split-K (N=64, K=5120 -> quant_matmul_fp8_vec1_b128_splitk) + F32 scales for cublasLt cuda13
        {
            let n_nar = 128usize;
            let w_nar: Vec<u8> = (0..n_nar * k)
                .map(|i| rinfer_core::f32_to_e4m3((((i * 11 + 7) % 23) as f32 - 11.0) * 0.25))
                .collect();
            let sc_nar: Vec<f32> = (0..sc_cols).map(|i| 0.002f32 + 0.001f32 * ((i % 4) as f32)).collect();
            let cw_nar = QuantizedTensor::Fp8E4M3 {
                weight: cpu.from_host_bytes(&w_nar, Shape::from_dims(&[n_nar, k]), DType::F8E4M3).unwrap(),
                scale_inv: upload_f32_as(&cpu, &sc_nar, &[1, sc_cols], DType::F32),
                block_size: [128, 128],
                out_features: n_nar,
                in_features: k,
            };
            let gw_nar = QuantizedTensor::Fp8E4M3 {
                weight: gpu.from_host_bytes(&w_nar, Shape::from_dims(&[n_nar, k]), DType::F8E4M3).unwrap(),
                scale_inv: upload_f32_as(&gpu, &sc_nar, &[1, sc_cols], DType::F32),
                block_size: [128, 128],
                out_features: n_nar,
                in_features: k,
            };
            for m in [1usize, 32] {
                let a_v: Vec<f32> = (0..m * k).map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.015).collect();
                let ca = upload_f32_as(&cpu, &a_v, &[m, k], DType::BF16);
                let ga = upload_f32_as(&gpu, &a_v, &[m, k], DType::BF16);
                let mut co = cpu.alloc_zeros(Shape::from_dims(&[m, n_nar]), DType::BF16).unwrap();
                let mut go = gpu.alloc_zeros(Shape::from_dims(&[m, n_nar]), DType::BF16).unwrap();
                cpu.quant_matmul(&ca, &cw_nar, &mut co).unwrap();
                gpu.quant_matmul(&ga, &gw_nar, &mut go).unwrap();
                let diff = max_abs_diff(&cpu, &gpu, &co, &go);
                assert!(diff < 5e-2, "fp8 b128 narrow_splitk/lt m={m} diff={diff}");
            }
        }

        // Cover N > 16384 path (quant_matmul_fp8_vec_m_b128_1w and SK=1 small_m)
        let n_big = 16512usize;
        let k_sm = 256usize;
        let w_big: Vec<u8> = (0..n_big * k_sm)
            .map(|i| rinfer_core::f32_to_e4m3((((i * 13 + 3) % 23) as f32 - 11.0) * 0.25))
            .collect();
        let sc_big: Vec<f32> = (0..(n_big / 128) * (k_sm / 128))
            .map(|i| 0.01f32 + 0.002f32 * ((i % 4) as f32))
            .collect();
        let cw_big = QuantizedTensor::Fp8E4M3 {
            weight: cpu.from_host_bytes(&w_big, Shape::from_dims(&[n_big, k_sm]), DType::F8E4M3).unwrap(),
            scale_inv: upload_f32_as(&cpu, &sc_big, &[n_big / 128, k_sm / 128], DType::BF16),
            block_size: [128, 128],
            out_features: n_big,
            in_features: k_sm,
        };
        let gw_big = QuantizedTensor::Fp8E4M3 {
            weight: gpu.from_host_bytes(&w_big, Shape::from_dims(&[n_big, k_sm]), DType::F8E4M3).unwrap(),
            scale_inv: upload_f32_as(&gpu, &sc_big, &[n_big / 128, k_sm / 128], DType::BF16),
            block_size: [128, 128],
            out_features: n_big,
            in_features: k_sm,
        };
        for dt in [DType::BF16, DType::F16] {
            for m in [4usize, 12] {
                let a_v: Vec<f32> = (0..m * k_sm)
                    .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.03)
                    .collect();
                let ca = upload_f32_as(&cpu, &a_v, &[m, k_sm], dt);
                let ga = upload_f32_as(&gpu, &a_v, &[m, k_sm], dt);
                let mut co = cpu.alloc_zeros(Shape::from_dims(&[m, n_big]), dt).unwrap();
                let mut go = gpu.alloc_zeros(Shape::from_dims(&[m, n_big]), dt).unwrap();
                cpu.quant_matmul(&ca, &cw_big, &mut co).unwrap();
                gpu.quant_matmul(&ga, &gw_big, &mut go).unwrap();
                let diff = max_abs_diff(&cpu, &gpu, &co, &go);
                assert!(diff < 5e-2, "fp8 b128 big_n dt={dt} m={m} diff={diff}");
            }
        }
    }

    #[test]
    fn parity_cuda_gated_deltanet_batched_d128() {
        let cpu = CpuBackend::new();
        let gpu = CudaBackend::new(0).unwrap();
        let nkh = 2usize;
        let nvh = 4usize;
        let khd = 128usize;
        let vhd = 128usize;
        let ck = 4usize;
        let max_slots = 16usize;
        let key_dim = nkh * khd;
        let val_dim = nvh * vhd;
        let conv_dim = 2 * key_dim + val_dim;
        let qkvz_dim = conv_dim + val_dim;
        let ab_dim = 2 * nvh;
        let hist = ck - 1;

        let cw_v: Vec<f32> = (0..conv_dim * ck).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let al_v: Vec<f32> = (0..nvh).map(|i| -1.0 + 0.15 * i as f32).collect();
        let dtb_v: Vec<f32> = (0..nvh).map(|i| 0.05 * i as f32).collect();
        let nw_v: Vec<f32> = (0..vhd).map(|i| 0.8 + 0.002 * i as f32).collect();

        let c_cw = upload_f32_as(&cpu, &cw_v, &[conv_dim, ck], DType::F32);
        let c_al = upload_f32_as(&cpu, &al_v, &[nvh], DType::F32);
        let c_dtb = upload_f32_as(&cpu, &dtb_v, &[nvh], DType::F32);
        let c_nw = upload_f32_as(&cpu, &nw_v, &[vhd], DType::F32);
        let mut c_cp = cpu.alloc_zeros(Shape::from_dims(&[max_slots, conv_dim, hist]), DType::F32).unwrap();
        let mut c_sp = cpu.alloc_zeros(Shape::from_dims(&[max_slots, nvh, khd, vhd]), DType::F32).unwrap();

        let g_cw = upload_f32_as(&gpu, &cw_v, &[conv_dim, ck], DType::F32);
        let g_al = upload_f32_as(&gpu, &al_v, &[nvh], DType::F32);
        let g_dtb = upload_f32_as(&gpu, &dtb_v, &[nvh], DType::F32);
        let g_nw = upload_f32_as(&gpu, &nw_v, &[vhd], DType::F32);
        let mut g_cp = gpu.alloc_zeros(Shape::from_dims(&[max_slots, conv_dim, hist]), DType::F32).unwrap();
        let mut g_sp = gpu.alloc_zeros(Shape::from_dims(&[max_slots, nvh, khd, vhd]), DType::F32).unwrap();

        // 1. Short ragged prefill (2 seqs, QSL=[0, 3, 5], slots=[2, 0])
        let tp = 5usize;
        let qkvz_pv: Vec<f32> = (0..tp * qkvz_dim).map(|i| ((i % 29) as f32 - 14.0) * 0.04).collect();
        let ab_pv: Vec<f32> = (0..tp * ab_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let p_slots = [2u32, 0u32];
        let p_qsl = [0i32, 3, 5];

        let cqkvz_p = upload_f32_as(&cpu, &qkvz_pv, &[tp, qkvz_dim], DType::BF16);
        let cab_p = upload_f32_as(&cpu, &ab_pv, &[tp, ab_dim], DType::BF16);
        let cps = cpu.from_host_bytes(bytemuck::cast_slice(&p_slots), Shape::from_dims(&[2]), DType::U32).unwrap();
        let cqsl = cpu.from_host_bytes(bytemuck::cast_slice(&p_qsl), Shape::from_dims(&[3]), DType::I32).unwrap();
        let mut cco_p = cpu.alloc_zeros(Shape::from_dims(&[tp, conv_dim]), DType::F32).unwrap();
        let mut cout_p = cpu.alloc_zeros(Shape::from_dims(&[tp, val_dim]), DType::BF16).unwrap();
        cpu.gated_deltanet_batched(&cqkvz_p, &cab_p, &c_cw, &c_al, &c_dtb, &c_nw, &mut c_cp, &mut c_sp, &cps, Some(&cqsl), 2, nkh, nvh, khd, vhd, ck, Some(&mut cco_p), &mut cout_p).unwrap();

        let gqkvz_p = upload_f32_as(&gpu, &qkvz_pv, &[tp, qkvz_dim], DType::BF16);
        let gab_p = upload_f32_as(&gpu, &ab_pv, &[tp, ab_dim], DType::BF16);
        let gps = gpu.from_host_bytes(bytemuck::cast_slice(&p_slots), Shape::from_dims(&[2]), DType::U32).unwrap();
        let gqsl = gpu.from_host_bytes(bytemuck::cast_slice(&p_qsl), Shape::from_dims(&[3]), DType::I32).unwrap();
        let mut gco_p = gpu.alloc_zeros(Shape::from_dims(&[tp, conv_dim]), DType::F32).unwrap();
        let mut gout_p = gpu.alloc_zeros(Shape::from_dims(&[tp, val_dim]), DType::BF16).unwrap();
        gpu.gated_deltanet_batched(&gqkvz_p, &gab_p, &g_cw, &g_al, &g_dtb, &g_nw, &mut g_cp, &mut g_sp, &gps, Some(&gqsl), 2, nkh, nvh, khd, vhd, ck, Some(&mut gco_p), &mut gout_p).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &cout_p, &gout_p) < 1e-2);

        // 2. Long ragged prefill (seq_len=128..256, QSL=[0, 128, 384, 517], exercises BT=16 chunked path)
        let tp_long = 517usize;
        let qkvz_lpv: Vec<f32> = (0..tp_long * qkvz_dim).map(|i| (((i * 7) % 37) as f32 - 18.0) * 0.03).collect();
        let ab_lpv: Vec<f32> = (0..tp_long * ab_dim).map(|i| (((i * 5) % 17) as f32 - 8.0) * 0.08).collect();
        let lp_slots = [5u32, 11u32, 3u32];
        let lp_qsl = [0i32, 128, 384, 517];

        let cqkvz_lp = upload_f32_as(&cpu, &qkvz_lpv, &[tp_long, qkvz_dim], DType::BF16);
        let cab_lp = upload_f32_as(&cpu, &ab_lpv, &[tp_long, ab_dim], DType::BF16);
        let clps = cpu.from_host_bytes(bytemuck::cast_slice(&lp_slots), Shape::from_dims(&[3]), DType::U32).unwrap();
        let clqsl = cpu.from_host_bytes(bytemuck::cast_slice(&lp_qsl), Shape::from_dims(&[4]), DType::I32).unwrap();
        let mut cco_lp = cpu.alloc_zeros(Shape::from_dims(&[tp_long, conv_dim]), DType::F32).unwrap();
        let mut cout_lp = cpu.alloc_zeros(Shape::from_dims(&[tp_long, val_dim]), DType::BF16).unwrap();
        cpu.gated_deltanet_batched(&cqkvz_lp, &cab_lp, &c_cw, &c_al, &c_dtb, &c_nw, &mut c_cp, &mut c_sp, &clps, Some(&clqsl), 3, nkh, nvh, khd, vhd, ck, Some(&mut cco_lp), &mut cout_lp).unwrap();

        let gqkvz_lp = upload_f32_as(&gpu, &qkvz_lpv, &[tp_long, qkvz_dim], DType::BF16);
        let gab_lp = upload_f32_as(&gpu, &ab_lpv, &[tp_long, ab_dim], DType::BF16);
        let glps = gpu.from_host_bytes(bytemuck::cast_slice(&lp_slots), Shape::from_dims(&[3]), DType::U32).unwrap();
        let glqsl = gpu.from_host_bytes(bytemuck::cast_slice(&lp_qsl), Shape::from_dims(&[4]), DType::I32).unwrap();
        let mut gco_lp = gpu.alloc_zeros(Shape::from_dims(&[tp_long, conv_dim]), DType::F32).unwrap();
        let mut gout_lp = gpu.alloc_zeros(Shape::from_dims(&[tp_long, val_dim]), DType::BF16).unwrap();
        gpu.gated_deltanet_batched(&gqkvz_lp, &gab_lp, &g_cw, &g_al, &g_dtb, &g_nw, &mut g_cp, &mut g_sp, &glps, Some(&glqsl), 3, nkh, nvh, khd, vhd, ck, Some(&mut gco_lp), &mut gout_lp).unwrap();
        assert!(max_abs_diff(&cpu, &gpu, &cout_lp, &gout_lp) < 1e-2, "long prefill parity");

        // 3. Batched decode across num_seqs = 1..=16 with rotated slot assignments
        for n_seq in 1..=16usize {
            let qkvz_dv: Vec<f32> = (0..n_seq * qkvz_dim)
                .map(|i| (((i + n_seq * 13) % 31) as f32 - 15.0) * 0.05)
                .collect();
            let ab_dv: Vec<f32> = (0..n_seq * ab_dim)
                .map(|i| (((i + n_seq * 7) % 11) as f32 - 5.0) * 0.1)
                .collect();
            let d_slots: Vec<u32> = (0..n_seq).map(|s| ((max_slots - 1 - s + n_seq) % max_slots) as u32).collect();

            let cqkvz_d = upload_f32_as(&cpu, &qkvz_dv, &[n_seq, qkvz_dim], DType::BF16);
            let cab_d = upload_f32_as(&cpu, &ab_dv, &[n_seq, ab_dim], DType::BF16);
            let cds = cpu.from_host_bytes(bytemuck::cast_slice(&d_slots), Shape::from_dims(&[n_seq]), DType::U32).unwrap();
            let mut cco_d = cpu.alloc_zeros(Shape::from_dims(&[n_seq, conv_dim]), DType::F32).unwrap();
            let mut cout_d = cpu.alloc_zeros(Shape::from_dims(&[n_seq, val_dim]), DType::BF16).unwrap();
            cpu.gated_deltanet_batched(&cqkvz_d, &cab_d, &c_cw, &c_al, &c_dtb, &c_nw, &mut c_cp, &mut c_sp, &cds, None, n_seq, nkh, nvh, khd, vhd, ck, Some(&mut cco_d), &mut cout_d).unwrap();

            let gqkvz_d = upload_f32_as(&gpu, &qkvz_dv, &[n_seq, qkvz_dim], DType::BF16);
            let gab_d = upload_f32_as(&gpu, &ab_dv, &[n_seq, ab_dim], DType::BF16);
            let gds = gpu.from_host_bytes(bytemuck::cast_slice(&d_slots), Shape::from_dims(&[n_seq]), DType::U32).unwrap();
            let mut gco_d = gpu.alloc_zeros(Shape::from_dims(&[n_seq, conv_dim]), DType::F32).unwrap();
            let mut gout_d = gpu.alloc_zeros(Shape::from_dims(&[n_seq, val_dim]), DType::BF16).unwrap();
            gpu.gated_deltanet_batched(&gqkvz_d, &gab_d, &g_cw, &g_al, &g_dtb, &g_nw, &mut g_cp, &mut g_sp, &gds, None, n_seq, nkh, nvh, khd, vhd, ck, Some(&mut gco_d), &mut gout_d).unwrap();

            assert!(max_abs_diff(&cpu, &gpu, &cout_d, &gout_d) < 1e-2, "decode num_seqs={n_seq} parity");
        }

        assert!(max_abs_diff(&cpu, &gpu, &c_cp, &g_cp) < 1e-3);
        assert!(max_abs_diff(&cpu, &gpu, &c_sp, &g_sp) < 1e-3);

        // 4. Verify CUDA Graph capture & replay on a fresh backend (verifies pre-warmed gdn_o_f32)
        if gpu.supports_cuda_graphs() {
            let gpu2 = CudaBackend::new(0).unwrap();
            let g2_cw = upload_f32_as(&gpu2, &cw_v, &[conv_dim, ck], DType::F32);
            let g2_al = upload_f32_as(&gpu2, &al_v, &[nvh], DType::F32);
            let g2_dtb = upload_f32_as(&gpu2, &dtb_v, &[nvh], DType::F32);
            let g2_nw = upload_f32_as(&gpu2, &nw_v, &[vhd], DType::F32);
            let mut g2_cp = gpu2.alloc_zeros(Shape::from_dims(&[1, conv_dim, hist]), DType::F32).unwrap();
            let mut g2_sp = gpu2.alloc_zeros(Shape::from_dims(&[1, nvh, khd, vhd]), DType::F32).unwrap();
            let mut c2_cp = cpu.alloc_zeros(Shape::from_dims(&[1, conv_dim, hist]), DType::F32).unwrap();
            let mut c2_sp = cpu.alloc_zeros(Shape::from_dims(&[1, nvh, khd, vhd]), DType::F32).unwrap();

            let qkvz_g: Vec<f32> = (0..qkvz_dim).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
            let ab_g: Vec<f32> = (0..ab_dim).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
            let g_slot = [0u32];

            let cqkvz_g = upload_f32_as(&cpu, &qkvz_g, &[1, qkvz_dim], DType::BF16);
            let cab_g = upload_f32_as(&cpu, &ab_g, &[1, ab_dim], DType::BF16);
            let cs_g = cpu.from_host_bytes(bytemuck::cast_slice(&g_slot), Shape::from_dims(&[1]), DType::U32).unwrap();
            let mut cco_g = cpu.alloc_zeros(Shape::from_dims(&[1, conv_dim]), DType::F32).unwrap();
            let mut cout_g = cpu.alloc_zeros(Shape::from_dims(&[1, val_dim]), DType::BF16).unwrap();
            cpu.gated_deltanet_batched(&cqkvz_g, &cab_g, &c_cw, &c_al, &c_dtb, &c_nw, &mut c2_cp, &mut c2_sp, &cs_g, None, 1, nkh, nvh, khd, vhd, ck, Some(&mut cco_g), &mut cout_g).unwrap();

            let gqkvz_g = upload_f32_as(&gpu2, &qkvz_g, &[1, qkvz_dim], DType::BF16);
            let gab_g = upload_f32_as(&gpu2, &ab_g, &[1, ab_dim], DType::BF16);
            let gs_g = gpu2.from_host_bytes(bytemuck::cast_slice(&g_slot), Shape::from_dims(&[1]), DType::U32).unwrap();
            let mut gco_g = gpu2.alloc_zeros(Shape::from_dims(&[1, conv_dim]), DType::F32).unwrap();
            let mut gout_g = gpu2.alloc_zeros(Shape::from_dims(&[1, val_dim]), DType::BF16).unwrap();

            gpu2.begin_graph_capture().unwrap();
            gpu2.gated_deltanet_batched(&gqkvz_g, &gab_g, &g2_cw, &g2_al, &g2_dtb, &g2_nw, &mut g2_cp, &mut g2_sp, &gs_g, None, 1, nkh, nvh, khd, vhd, ck, Some(&mut gco_g), &mut gout_g).unwrap();
            assert!(gpu2.end_graph_capture(777).unwrap());
            assert!(gpu2.replay_graph(777).unwrap());
            assert!(max_abs_diff(&cpu, &gpu2, &cout_g, &gout_g) < 1e-2, "graph capture gdn parity");
        }
    }
}
