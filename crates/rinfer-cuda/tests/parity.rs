#[cfg(feature = "cuda")]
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
                (4, 64, 32),
                (8, 64, 48),
                (17, 64, 48),
                (64, 64, 64),
            ] {
                let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
                let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();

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
}
