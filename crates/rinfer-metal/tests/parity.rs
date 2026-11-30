#[cfg(target_os = "macos")]
mod metal_parity {
    use half::{bf16, f16};
    use rinfer_core::{
        f32_to_e4m3, read_f32_elem, ComputeBackend, Conv2dParams, DType, QuantizedTensor,
        RopeConfig, RopeScaling, RopeStyle, Shape, Tensor,
    };
    use rinfer_cpu::CpuBackend;
    use rinfer_metal::MetalBackend;

    fn max_abs_and_rel_diff(cpu: &CpuBackend, mtl: &MetalBackend, ct: &Tensor, mt: &Tensor) -> (f32, f32) {
        let cb = cpu.copy_to_host(ct).unwrap();
        let mb = mtl.copy_to_host(mt).unwrap();
        assert_eq!(ct.numel(), mt.numel());
        let mut max_d = 0.0f32;
        let mut max_rel = 0.0f32;
        for i in 0..ct.numel() {
            let cv = read_f32_elem(&cb, i, ct.dtype);
            let mv = read_f32_elem(&mb, i, mt.dtype);
            let d = (cv - mv).abs();
            if d > max_d {
                max_d = d;
            }
            let rel = d / cv.abs().max(1.0);
            if rel > max_rel {
                max_rel = rel;
            }
        }
        (max_d, max_rel)
    }

    fn max_abs_diff(cpu: &CpuBackend, mtl: &MetalBackend, ct: &Tensor, mt: &Tensor) -> f32 {
        max_abs_and_rel_diff(cpu, mtl, ct, mt).0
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
        let mtl = MetalBackend::new(0).unwrap();

        for dt in [DType::F32, DType::F16, DType::BF16] {
            for (m, k, n) in [
                (1usize, 64usize, 32usize),
                (1, 64, 4096),
                (4, 64, 32),
                (8, 64, 48),
                (17, 64, 48),
                (32, 64, 128),
                (64, 64, 128),
            ] {
                let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
                let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();

                let ca = upload_f32_as(&cpu, &a_data, &[m, k], dt);
                let cb = upload_f32_as(&cpu, &b_data, &[n, k], dt);
                let mut co = cpu.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                cpu.matmul(&ca, &cb, &mut co).unwrap();

                let ma = upload_f32_as(&mtl, &a_data, &[m, k], dt);
                let mb = upload_f32_as(&mtl, &b_data, &[n, k], dt);
                let mut mo = mtl.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                mtl.matmul(&ma, &mb, &mut mo).unwrap();

                let diff = max_abs_diff(&cpu, &mtl, &co, &mo);
                let tol = if dt == DType::F32 { 1e-4 } else { 5e-2 };
                assert!(diff < tol, "dt={dt} m={m} k={k} n={n} diff={diff}");
            }
        }
    }

    #[test]
    fn parity_quantized_matmuls() {
        let cpu = CpuBackend::new();
        let mtl = MetalBackend::new(0).unwrap();
        let m = 2usize;
        let k = 256usize;
        let n = 8usize;
        let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let ca = upload_f32_as(&cpu, &a_data, &[m, k], DType::F32);
        let ma = upload_f32_as(&mtl, &a_data, &[m, k], DType::F32);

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
        let m_q4 = mtl
            .from_host_bytes(&q4_bytes, Shape::from_dims(&[q4_bytes.len()]), DType::U8)
            .unwrap();
        let mut co = cpu.alloc_zeros(Shape::from_dims(&[m, n]), DType::F32).unwrap();
        let mut mo = mtl.alloc_zeros(Shape::from_dims(&[m, n]), DType::F32).unwrap();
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
        mtl.quant_matmul(
            &ma,
            &QuantizedTensor::GgufQ4_0 {
                data: m_q4.buffer,
                out_features: n,
                in_features: k,
            },
            &mut mo,
        )
        .unwrap();
        assert!(max_abs_diff(&cpu, &mtl, &co, &mo) < 1e-3);

        // Q4_K (1 superblock per row)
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
        let m_q4k = mtl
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
        mtl.quant_matmul(
            &ma,
            &QuantizedTensor::GgufQ4K {
                data: m_q4k.buffer,
                out_features: n,
                in_features: k,
            },
            &mut mo,
        )
        .unwrap();
        assert!(max_abs_diff(&cpu, &mtl, &co, &mo) < 1e-2);

        // FP8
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
        let mw_fp8 = QuantizedTensor::Fp8E4M3 {
            weight: mtl
                .from_host_bytes(&fp8_bytes, Shape::from_dims(&[n, k]), DType::F8E4M3)
                .unwrap(),
            scale_inv: upload_f32_as(&mtl, &sc, &[1], DType::F32),
            block_size: [0, 0],
            out_features: n,
            in_features: k,
        };
        cpu.quant_matmul(&ca, &cw_fp8, &mut co).unwrap();
        mtl.quant_matmul(&ma, &mw_fp8, &mut mo).unwrap();
        assert!(max_abs_diff(&cpu, &mtl, &co, &mo) < 1e-3);

        // MXFP4 (FP4 E2M1 nibbles + E8M0 block-32 exponents)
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
                mx_sc.push(125 + ((ni + b) % 4) as u8); // 2^-2 .. 2^1
            }
        }
        let cw_mx = QuantizedTensor::MxFp4 {
            blocks: cpu
                .from_host_bytes(&mx_blk, Shape::from_dims(&[n, k / 2]), DType::U8)
                .unwrap(),
            scales: cpu
                .from_host_bytes(&mx_sc, Shape::from_dims(&[n, k / 32]), DType::U8)
                .unwrap(),
            out_features: n,
            in_features: k,
        };
        let mw_mx = QuantizedTensor::MxFp4 {
            blocks: mtl
                .from_host_bytes(&mx_blk, Shape::from_dims(&[n, k / 2]), DType::U8)
                .unwrap(),
            scales: mtl
                .from_host_bytes(&mx_sc, Shape::from_dims(&[n, k / 32]), DType::U8)
                .unwrap(),
            out_features: n,
            in_features: k,
        };
        cpu.quant_matmul(&ca, &cw_mx, &mut co).unwrap();
        mtl.quant_matmul(&ma, &mw_mx, &mut mo).unwrap();
        assert!(max_abs_diff(&cpu, &mtl, &co, &mo) < 1e-3);
    }

    #[test]
    fn parity_paged_attention_v1_v2_and_prefill() {
        let cpu = CpuBackend::new();
        let mtl = MetalBackend::new(0).unwrap();

        let block_size = 16usize;
        let num_q_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 64usize;
        let ctx_len = 600usize; // triggers paged_attention_v2 (>512) on Metal!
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

        for b_ref in [&cpu as &dyn ComputeBackend, &mtl as &dyn ComputeBackend] {
            let _ = b_ref;
        }

        // CPU run
        let mut c_kc = cpu
            .alloc_zeros(
                Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]),
                DType::F32,
            )
            .unwrap();
        let mut c_vc = cpu
            .alloc_zeros(
                Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]),
                DType::F32,
            )
            .unwrap();
        let ck = upload_f32_as(&cpu, &k_data, &[ctx_len, num_kv_heads, head_dim], DType::F32);
        let cv = upload_f32_as(&cpu, &v_data, &[ctx_len, num_kv_heads, head_dim], DType::F32);
        let c_slots = cpu
            .from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[ctx_len]), DType::I32)
            .unwrap();
        cpu.reshape_and_cache(&ck, &cv, &mut c_kc, &mut c_vc, &c_slots, None)
            .unwrap();

        let cq = upload_f32_as(&cpu, &q_data, &[ctx_len, num_q_heads, head_dim], DType::F32);
        let c_bt = cpu
            .from_host_bytes(
                bytemuck::cast_slice(&bt),
                Shape::from_dims(&[1, bt.len()]),
                DType::I32,
            )
            .unwrap();
        let c_qs = cpu
            .from_host_bytes(
                bytemuck::cast_slice(&[0i32, ctx_len as i32]),
                Shape::from_dims(&[2]),
                DType::I32,
            )
            .unwrap();
        let c_sl = cpu
            .from_host_bytes(
                bytemuck::cast_slice(&[ctx_len as i32]),
                Shape::from_dims(&[1]),
                DType::I32,
            )
            .unwrap();
        let mut c_prefill = cpu
            .alloc_zeros(Shape::from_dims(&[ctx_len, num_q_heads, head_dim]), DType::F32)
            .unwrap();
        cpu.paged_attention_prefill(
            &cq,
            &c_kc,
            &c_vc,
            &c_bt,
            &c_qs,
            &c_sl,
            scale,
            Some(256),
            Some(30.0),
            None,
            &mut c_prefill,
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
            &cq_dec,
            &c_kc,
            &c_vc,
            &c_bt,
            &c_sl,
            scale,
            Some(256),
            Some(30.0),
            None,
            &mut c_dec,
        )
        .unwrap();

        // Metal run (batched inside begin_step / end_step_and_sync)
        mtl.begin_step().unwrap();
        let mut m_kc = mtl
            .alloc_zeros(
                Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]),
                DType::F32,
            )
            .unwrap();
        let mut m_vc = mtl
            .alloc_zeros(
                Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]),
                DType::F32,
            )
            .unwrap();
        let mk = upload_f32_as(&mtl, &k_data, &[ctx_len, num_kv_heads, head_dim], DType::F32);
        let mv = upload_f32_as(&mtl, &v_data, &[ctx_len, num_kv_heads, head_dim], DType::F32);
        let m_slots = mtl
            .from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[ctx_len]), DType::I32)
            .unwrap();
        mtl.reshape_and_cache(&mk, &mv, &mut m_kc, &mut m_vc, &m_slots, None)
            .unwrap();

        let mq = upload_f32_as(&mtl, &q_data, &[ctx_len, num_q_heads, head_dim], DType::F32);
        let m_bt = mtl
            .from_host_bytes(
                bytemuck::cast_slice(&bt),
                Shape::from_dims(&[1, bt.len()]),
                DType::I32,
            )
            .unwrap();
        let m_qs = mtl
            .from_host_bytes(
                bytemuck::cast_slice(&[0i32, ctx_len as i32]),
                Shape::from_dims(&[2]),
                DType::I32,
            )
            .unwrap();
        let m_sl = mtl
            .from_host_bytes(
                bytemuck::cast_slice(&[ctx_len as i32]),
                Shape::from_dims(&[1]),
                DType::I32,
            )
            .unwrap();
        let mut m_prefill = mtl
            .alloc_zeros(Shape::from_dims(&[ctx_len, num_q_heads, head_dim]), DType::F32)
            .unwrap();
        mtl.paged_attention_prefill(
            &mq,
            &m_kc,
            &m_vc,
            &m_bt,
            &m_qs,
            &m_sl,
            scale,
            Some(256),
            Some(30.0),
            None,
            &mut m_prefill,
        )
        .unwrap();

        let mq_dec = upload_f32_as(
            &mtl,
            &q_data[(ctx_len - 1) * num_q_heads * head_dim..],
            &[1, num_q_heads, head_dim],
            DType::F32,
        );
        let mut m_dec = mtl
            .alloc_zeros(Shape::from_dims(&[1, num_q_heads, head_dim]), DType::F32)
            .unwrap();
        mtl.paged_attention_decode(
            &mq_dec,
            &m_kc,
            &m_vc,
            &m_bt,
            &m_sl,
            scale,
            Some(256),
            Some(30.0),
            None,
            &mut m_dec,
        )
        .unwrap();
        mtl.end_step_and_sync().unwrap();

        let prefill_diff = max_abs_diff(&cpu, &mtl, &c_prefill, &m_prefill);
        let dec_diff = max_abs_diff(&cpu, &mtl, &c_dec, &m_dec);
        assert!(prefill_diff < 1e-4, "prefill_diff={prefill_diff}");
        assert!(dec_diff < 1e-4, "v2 dec_diff={dec_diff}");
    }

    #[test]
    fn parity_norms_rope_silu_conv2d_full_attn() {
        let cpu = CpuBackend::new();
        let mtl = MetalBackend::new(0).unwrap();

        // add_rmsnorm + qk_norm_rope + silu_mul
        let x_data: Vec<f32> = (0..128).map(|i| (i as f32) * 0.05 - 3.0).collect();
        let r_data: Vec<f32> = (0..128).map(|i| ((i % 5) as f32) * 0.1).collect();
        let w_data: Vec<f32> = (0..64).map(|i| 1.0 + (i as f32) * 0.01).collect();

        let mut cx = upload_f32_as(&cpu, &x_data, &[2, 64], DType::BF16);
        let cr = upload_f32_as(&cpu, &r_data, &[2, 64], DType::BF16);
        let cw = upload_f32_as(&cpu, &w_data, &[64], DType::BF16);
        let mut cno = cpu.alloc_zeros(Shape::from_dims(&[2, 64]), DType::BF16).unwrap();
        cpu.add_rmsnorm(&mut cx, &cr, &cw, 1e-6, 0.0, &mut cno).unwrap();

        let mut mx = upload_f32_as(&mtl, &x_data, &[2, 64], DType::BF16);
        let mr = upload_f32_as(&mtl, &r_data, &[2, 64], DType::BF16);
        let mw = upload_f32_as(&mtl, &w_data, &[64], DType::BF16);
        let mut mno = mtl.alloc_zeros(Shape::from_dims(&[2, 64]), DType::BF16).unwrap();
        mtl.add_rmsnorm(&mut mx, &mr, &mw, 1e-6, 0.0, &mut mno).unwrap();
        assert!(max_abs_diff(&cpu, &mtl, &cno, &mno) < 2e-2);

        // qk_norm_rope
        let qd: Vec<f32> = (0..2 * 4 * 32).map(|i| (i as f32) * 0.02 - 1.0).collect();
        let kd: Vec<f32> = (0..2 * 2 * 32).map(|i| (i as f32) * 0.03 - 1.0).collect();
        let nw: Vec<f32> = vec![1.2f32; 32];
        let pos = [5i32, 17];
        let rope = RopeConfig {
            theta: 1_000_000.0,
            rotary_dim: 32,
            style: RopeStyle::NeoX,
            scaling: RopeScaling::None,
        };
        let mut cq = upload_f32_as(&cpu, &qd, &[2, 4, 32], DType::F32);
        let mut ck = upload_f32_as(&cpu, &kd, &[2, 2, 32], DType::F32);
        let cnw = upload_f32_as(&cpu, &nw, &[32], DType::F32);
        let cpos = cpu
            .from_host_bytes(bytemuck::cast_slice(&pos), Shape::from_dims(&[2]), DType::I32)
            .unwrap();
        cpu.qk_norm_rope(&mut cq, &mut ck, Some(&cnw), Some(&cnw), &cpos, &rope, 1e-6)
            .unwrap();

        let mut mq = upload_f32_as(&mtl, &qd, &[2, 4, 32], DType::F32);
        let mut mk = upload_f32_as(&mtl, &kd, &[2, 2, 32], DType::F32);
        let mnw = upload_f32_as(&mtl, &nw, &[32], DType::F32);
        let mpos = mtl
            .from_host_bytes(bytemuck::cast_slice(&pos), Shape::from_dims(&[2]), DType::I32)
            .unwrap();
        mtl.qk_norm_rope(&mut mq, &mut mk, Some(&mnw), Some(&mnw), &mpos, &rope, 1e-6)
            .unwrap();
        assert!(max_abs_diff(&cpu, &mtl, &cq, &mq) < 1e-4);
        assert!(max_abs_diff(&cpu, &mtl, &ck, &mk) < 1e-4);

        // conv2d & group_norm
        let img: Vec<f32> = (0..1 * 4 * 6 * 6).map(|i| (i as f32) * 0.1).collect();
        let c_img = upload_f32_as(&cpu, &img, &[1, 4, 6, 6], DType::F32);
        let m_img = upload_f32_as(&mtl, &img, &[1, 4, 6, 6], DType::F32);
        let mut c_gn = cpu.alloc_zeros(Shape::from_dims(&[1, 4, 6, 6]), DType::F32).unwrap();
        let mut m_gn = mtl.alloc_zeros(Shape::from_dims(&[1, 4, 6, 6]), DType::F32).unwrap();
        cpu.group_norm(&c_img, 2, None, None, 1e-5, &mut c_gn).unwrap();
        mtl.group_norm(&m_img, 2, None, None, 1e-5, &mut m_gn).unwrap();
        assert!(max_abs_diff(&cpu, &mtl, &c_gn, &m_gn) < 1e-4);

        let kw: Vec<f32> = (0..2 * 4 * 3 * 3).map(|i| ((i % 5) as f32) * 0.2).collect();
        let c_kw = upload_f32_as(&cpu, &kw, &[2, 4, 3, 3], DType::F32);
        let m_kw = upload_f32_as(&mtl, &kw, &[2, 4, 3, 3], DType::F32);
        let params = Conv2dParams {
            stride: [1, 1],
            padding: [1, 1],
            dilation: [1, 1],
            groups: 1,
        };
        let mut c_cv = cpu.alloc_zeros(Shape::from_dims(&[1, 2, 6, 6]), DType::F32).unwrap();
        let mut m_cv = mtl.alloc_zeros(Shape::from_dims(&[1, 2, 6, 6]), DType::F32).unwrap();
        cpu.conv2d(&c_img, &c_kw, None, params, &mut c_cv).unwrap();
        mtl.conv2d(&m_img, &m_kw, None, params, &mut m_cv).unwrap();
        assert!(max_abs_diff(&cpu, &mtl, &c_cv, &m_cv) < 1e-4);

        // full_attention
        let fq: Vec<f32> = (0..2 * 5 * 4 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
        let c_fq = upload_f32_as(&cpu, &fq, &[2, 5, 4, 16], DType::F32);
        let m_fq = upload_f32_as(&mtl, &fq, &[2, 5, 4, 16], DType::F32);
        let mut c_fa = cpu.alloc_zeros(Shape::from_dims(&[2, 5, 4, 16]), DType::F32).unwrap();
        let mut m_fa = mtl.alloc_zeros(Shape::from_dims(&[2, 5, 4, 16]), DType::F32).unwrap();
        cpu.full_attention(&c_fq, &c_fq, &c_fq, 0.25, false, &mut c_fa).unwrap();
        mtl.full_attention(&m_fq, &m_fq, &m_fq, 0.25, false, &mut m_fa).unwrap();
        assert!(max_abs_diff(&cpu, &mtl, &c_fa, &m_fa) < 1e-5);
        let _ = (bf16::ZERO, f16::ZERO);
    }

    #[test]
    fn parity_layout_copy_and_argmax() {
        let cpu = CpuBackend::new();
        let mtl = MetalBackend::new(0).unwrap();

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

            // Metal batched step (verifying copy_tensor without sync barrier too)
            mtl.begin_step().unwrap();
            let m_qkv = upload_f32_as(&mtl, &qkv_data, &[t, total], dt);
            let mut m_qkv_copy = mtl.alloc(Shape::from_dims(&[t, total]), dt).unwrap();
            mtl.copy_tensor(&m_qkv, &mut m_qkv_copy).unwrap();
            let mut m_q = mtl.alloc(Shape::from_dims(&[t, qd]), dt).unwrap();
            let mut m_k = mtl.alloc(Shape::from_dims(&[t, kd]), dt).unwrap();
            let mut m_v = mtl.alloc(Shape::from_dims(&[t, vd]), dt).unwrap();
            mtl.split_qkv(&m_qkv_copy, qd, kd, vd, &mut m_q, &mut m_k, &mut m_v).unwrap();

            let mut m_cat = mtl.alloc(Shape::from_dims(&[t, kd + vd]), dt).unwrap();
            mtl.concat_last_dim(&m_k, &m_v, &mut m_cat).unwrap();

            let m_idx = mtl
                .from_host_bytes(bytemuck::cast_slice(&idx_vals), Shape::from_dims(&[3]), DType::U32)
                .unwrap();
            let mut m_sel = mtl.alloc(Shape::from_dims(&[3, qd]), dt).unwrap();
            mtl.select_rows(&m_q, &m_idx, &mut m_sel).unwrap();

            let mut m_argmax = mtl.alloc(Shape::from_dims(&[3]), DType::U32).unwrap();
            mtl.argmax_rows(&m_sel, &mut m_argmax).unwrap();
            mtl.end_step_and_sync().unwrap();

            assert!(max_abs_diff(&cpu, &mtl, &c_q, &m_q) < 1e-4);
            assert!(max_abs_diff(&cpu, &mtl, &c_k, &m_k) < 1e-4);
            assert!(max_abs_diff(&cpu, &mtl, &c_v, &m_v) < 1e-4);
            assert!(max_abs_diff(&cpu, &mtl, &c_cat, &m_cat) < 1e-4);
            assert!(max_abs_diff(&cpu, &mtl, &c_sel, &m_sel) < 1e-4);
            let c_ids = cpu.copy_to_host(&c_argmax).unwrap();
            let m_ids = mtl.copy_to_host(&m_argmax).unwrap();
            assert_eq!(c_ids, m_ids, "argmax mismatch for dt={dt}");
        }
    }

    #[test]
    fn parity_m2_flash_prefill_w8a8_moe_and_512d() {
        let cpu = CpuBackend::new();
        let mtl = MetalBackend::new(0).unwrap();

        // 1. Packed multi-sequence FlashPagedAttention prefill (crossing BQ=8 boundary, prefix cache, sliding window)
        for head_dim in [64usize, 128, 256, 512] {
            let num_q_heads = 4usize;
            let num_kv_heads = 2usize;
            let block_size = 16usize;
            // Seq 0: prefix 4 + query 11 = 15 tokens; Seq 1: prefix 0 + query 7 = 7 tokens -> total_q = 18
            let seq0_len = 15usize;
            let seq1_len = 7usize;
            let num_blocks = 2usize;
            let slots0: Vec<i32> = (0..seq0_len as i32).collect();
            let slots1: Vec<i32> = (16..16 + seq1_len as i32).collect();
            let mut all_slots = slots0.clone();
            all_slots.extend_from_slice(&slots1);

            let total_kv = seq0_len + seq1_len;
            let k_data: Vec<f32> = (0..total_kv * num_kv_heads * head_dim)
                .map(|i| (((i * 17) % 23) as f32 - 11.0) * 0.05)
                .collect();
            let v_data: Vec<f32> = (0..total_kv * num_kv_heads * head_dim)
                .map(|i| (((i * 13) % 19) as f32 - 9.0) * 0.05)
                .collect();

            // Queries cover seq0 tokens [4..15] (11 tokens) and seq1 tokens [0..7] (7 tokens) => total_q = 18
            let total_q = 18usize;
            let q_data: Vec<f32> = (0..total_q * num_q_heads * head_dim)
                .map(|i| (((i * 7) % 11) as f32 - 5.0) * 0.1)
                .collect();
            let bt = [0i32, 1i32]; // 2 seqs, max_blocks = 1
            let qs = [0i32, 11, 18];
            let sl = [15i32, 7];
            let scale = 1.0 / (head_dim as f32).sqrt();

            for kv_dt in [DType::BF16, DType::F16] {
                let mut c_kc = cpu
                    .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), kv_dt)
                    .unwrap();
                let mut c_vc = cpu
                    .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), kv_dt)
                    .unwrap();
                let ck = upload_f32_as(&cpu, &k_data, &[total_kv, num_kv_heads, head_dim], kv_dt);
                let cv = upload_f32_as(&cpu, &v_data, &[total_kv, num_kv_heads, head_dim], kv_dt);
                let c_slots = cpu
                    .from_host_bytes(bytemuck::cast_slice(&all_slots), Shape::from_dims(&[total_kv]), DType::I32)
                    .unwrap();
                cpu.reshape_and_cache(&ck, &cv, &mut c_kc, &mut c_vc, &c_slots, None).unwrap();

                let cq = upload_f32_as(&cpu, &q_data, &[total_q, num_q_heads, head_dim], kv_dt);
                let c_bt = cpu.from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[2, 1]), DType::I32).unwrap();
                let c_qs = cpu.from_host_bytes(bytemuck::cast_slice(&qs), Shape::from_dims(&[3]), DType::I32).unwrap();
                let c_sl = cpu.from_host_bytes(bytemuck::cast_slice(&sl), Shape::from_dims(&[2]), DType::I32).unwrap();
                let mut c_out = cpu.alloc_zeros(Shape::from_dims(&[total_q, num_q_heads, head_dim]), kv_dt).unwrap();
                cpu.paged_attention_prefill(&cq, &c_kc, &c_vc, &c_bt, &c_qs, &c_sl, scale, Some(8), Some(20.0), None, &mut c_out).unwrap();

                mtl.begin_step().unwrap();
                let mut m_kc = mtl
                    .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), kv_dt)
                    .unwrap();
                let mut m_vc = mtl
                    .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), kv_dt)
                    .unwrap();
                let mk = upload_f32_as(&mtl, &k_data, &[total_kv, num_kv_heads, head_dim], kv_dt);
                let mv = upload_f32_as(&mtl, &v_data, &[total_kv, num_kv_heads, head_dim], kv_dt);
                let m_slots = mtl
                    .from_host_bytes(bytemuck::cast_slice(&all_slots), Shape::from_dims(&[total_kv]), DType::I32)
                    .unwrap();
                mtl.reshape_and_cache(&mk, &mv, &mut m_kc, &mut m_vc, &m_slots, None).unwrap();

                let mq = upload_f32_as(&mtl, &q_data, &[total_q, num_q_heads, head_dim], kv_dt);
                let m_bt = mtl.from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[2, 1]), DType::I32).unwrap();
                let m_qs = mtl.from_host_bytes(bytemuck::cast_slice(&qs), Shape::from_dims(&[3]), DType::I32).unwrap();
                let m_sl = mtl.from_host_bytes(bytemuck::cast_slice(&sl), Shape::from_dims(&[2]), DType::I32).unwrap();
                let mut m_out = mtl.alloc_zeros(Shape::from_dims(&[total_q, num_q_heads, head_dim]), kv_dt).unwrap();
                mtl.paged_attention_prefill(&mq, &m_kc, &m_vc, &m_bt, &m_qs, &m_sl, scale, Some(8), Some(20.0), None, &mut m_out).unwrap();
                mtl.end_step_and_sync().unwrap();

                let diff = max_abs_diff(&cpu, &mtl, &c_out, &m_out);
                assert!(diff < 0.03, "flash prefill mismatch hd={head_dim} dt={kv_dt} diff={diff}");
            }
        }

        // 2. full_attention at head_dim = 512 (Gemma 4 global attention parity)
        let fq: Vec<f32> = (0..1 * 4 * 2 * 512).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect();
        let c_fq = upload_f32_as(&cpu, &fq, &[1, 4, 2, 512], DType::F32);
        let m_fq = upload_f32_as(&mtl, &fq, &[1, 4, 2, 512], DType::F32);
        let mut c_fa = cpu.alloc_zeros(Shape::from_dims(&[1, 4, 2, 512]), DType::F32).unwrap();
        let mut m_fa = mtl.alloc_zeros(Shape::from_dims(&[1, 4, 2, 512]), DType::F32).unwrap();
        cpu.full_attention(&c_fq, &c_fq, &c_fq, 1.0 / (512.0f32).sqrt(), true, &mut c_fa).unwrap();
        mtl.full_attention(&m_fq, &m_fq, &m_fq, 1.0 / (512.0f32).sqrt(), true, &mut m_fa).unwrap();
        assert!(max_abs_diff(&cpu, &mtl, &c_fa, &m_fa) < 1e-4);

        // 3. W8A8 dynamic FP8 quantize + matmul_fp8_w8a8 + write_host_bytes + scatter_add_weighted
        let (m, k, n) = (4usize, 64usize, 32usize);
        let a_data: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.03).sin()).collect();
        let w_raw: Vec<u8> = (0..n * k).map(|i| rinfer_core::dtype::f32_to_e4m3((((i % 11) as f32) - 5.0) * 0.25)).collect();
        let ws_data: Vec<f32> = (0..n).map(|i| 0.5 + (i as f32) * 0.01).collect();

        let c_a = upload_f32_as(&cpu, &a_data, &[m, k], DType::BF16);
        let mut c_afp8 = cpu.alloc(Shape::from_dims(&[m, k]), DType::F8E4M3).unwrap();
        let mut c_asc = cpu.alloc(Shape::from_dims(&[m]), DType::F32).unwrap();
        cpu.quantize_fp8_per_token(&c_a, &mut c_afp8, &mut c_asc).unwrap();
        let c_w = cpu.from_host_bytes(&w_raw, Shape::from_dims(&[n, k]), DType::F8E4M3).unwrap();
        let c_ws = cpu.from_host_bytes(bytemuck::cast_slice(&ws_data), Shape::from_dims(&[n]), DType::F32).unwrap();
        let mut c_mm = cpu.alloc_zeros(Shape::from_dims(&[m, n]), DType::BF16).unwrap();
        cpu.matmul_fp8_w8a8(&c_afp8, &c_asc, &c_w, &c_ws, [0, 0], &mut c_mm).unwrap();

        let mut m_a = upload_f32_as(&mtl, &a_data, &[m, k], DType::BF16);
        // Also exercise in-place write_host_bytes
        mtl.write_host_bytes(&mut m_a, &cpu.copy_to_host(&c_a).unwrap()).unwrap();
        let mut m_afp8 = mtl.alloc(Shape::from_dims(&[m, k]), DType::F8E4M3).unwrap();
        let mut m_asc = mtl.alloc(Shape::from_dims(&[m]), DType::F32).unwrap();
        mtl.quantize_fp8_per_token(&m_a, &mut m_afp8, &mut m_asc).unwrap();
        let m_w = mtl.from_host_bytes(&w_raw, Shape::from_dims(&[n, k]), DType::F8E4M3).unwrap();
        let m_ws = mtl.from_host_bytes(bytemuck::cast_slice(&ws_data), Shape::from_dims(&[n]), DType::F32).unwrap();
        let mut m_mm = mtl.alloc_zeros(Shape::from_dims(&[m, n]), DType::BF16).unwrap();
        mtl.matmul_fp8_w8a8(&m_afp8, &m_asc, &m_w, &m_ws, [0, 0], &mut m_mm).unwrap();
        assert!(max_abs_diff(&cpu, &mtl, &c_mm, &m_mm) < 0.05);

        // scatter_add_weighted parity
        let idx = [2u32, 0u32];
        let wts = [0.75f32, 0.25f32];
        let src_vals: Vec<f32> = (0..2 * n).map(|i| (i as f32) * 0.1).collect();
        let c_src = upload_f32_as(&cpu, &src_vals, &[2, n], DType::F32);
        let c_idx = cpu.from_host_bytes(bytemuck::cast_slice(&idx), Shape::from_dims(&[2]), DType::U32).unwrap();
        let c_wt = cpu.from_host_bytes(bytemuck::cast_slice(&wts), Shape::from_dims(&[2]), DType::F32).unwrap();
        cpu.zero_fill(&mut c_mm).unwrap();
        cpu.scatter_add_weighted(&c_src, &c_idx, &c_wt, &mut c_mm).unwrap();

        let m_src = upload_f32_as(&mtl, &src_vals, &[2, n], DType::F32);
        let m_idx = mtl.from_host_bytes(bytemuck::cast_slice(&idx), Shape::from_dims(&[2]), DType::U32).unwrap();
        let m_wt = mtl.from_host_bytes(bytemuck::cast_slice(&wts), Shape::from_dims(&[2]), DType::F32).unwrap();
        mtl.zero_fill(&mut m_mm).unwrap();
        mtl.scatter_add_weighted(&m_src, &m_idx, &m_wt, &mut m_mm).unwrap();
        assert!(max_abs_diff(&cpu, &mtl, &c_mm, &m_mm) < 1e-2);

        // 4. Two-stage large-vocab argmax_rows parity + 4-simdgroup BF16/F16 decode attention parity
        for dt in [DType::BF16, DType::F16] {
            let mut logits_vals = vec![-2.0f32; 8192];
            logits_vals[5437] = 6.5f32;
            let c_lg = upload_f32_as(&cpu, &logits_vals, &[1, 8192], dt);
            let m_lg = upload_f32_as(&mtl, &logits_vals, &[1, 8192], dt);
            let mut c_out = cpu.alloc_zeros(Shape::from_dims(&[1]), DType::U32).unwrap();
            let mut m_out = mtl.alloc_zeros(Shape::from_dims(&[1]), DType::U32).unwrap();
            cpu.argmax_rows(&c_lg, &mut c_out).unwrap();
            mtl.argmax_rows(&m_lg, &mut m_out).unwrap();
            let cb = cpu.copy_to_host(&c_out).unwrap();
            let mb = mtl.copy_to_host(&m_out).unwrap();
            assert_eq!(cb, mb, "large argmax parity failed for {dt}");
            assert_eq!(bytemuck::cast_slice::<u8, u32>(&mb)[0], 5437);

            // 4-sg decode attention parity (ctx=64, 16 Q / 8 KV heads, hd=128)
            let (ctx, bsz, hq, hkv, hd) = (64usize, 16usize, 16usize, 8usize, 128usize);
            let nblk = ctx.div_ceil(bsz);
            let kv_data: Vec<f32> = (0..ctx * hkv * hd).map(|i| ((i % 23) as f32 - 11.0) * 0.04).collect();
            let qv_data: Vec<f32> = (0..hq * hd).map(|i| ((i % 17) as f32 - 8.0) * 0.06).collect();
            let slots: Vec<i32> = (0..ctx as i32).collect();
            let bt: Vec<i32> = (0..nblk as i32).collect();

            let mut ck = cpu.alloc_zeros(Shape::from_dims(&[nblk, hkv, bsz, hd]), dt).unwrap();
            let mut cv = cpu.alloc_zeros(Shape::from_dims(&[nblk, hkv, bsz, hd]), dt).unwrap();
            let c_k = upload_f32_as(&cpu, &kv_data, &[ctx, hkv, hd], dt);
            let c_v = upload_f32_as(&cpu, &kv_data, &[ctx, hkv, hd], dt);
            let c_sl = cpu.from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[ctx]), DType::I32).unwrap();
            cpu.reshape_and_cache(&c_k, &c_v, &mut ck, &mut cv, &c_sl, None).unwrap();
            let c_q = upload_f32_as(&cpu, &qv_data, &[1, hq, hd], dt);
            let c_bt = cpu.from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[1, nblk]), DType::I32).unwrap();
            let c_cl = cpu.from_host_bytes(bytemuck::cast_slice(&[ctx as i32]), Shape::from_dims(&[1]), DType::I32).unwrap();
            let mut c_ao = cpu.alloc_zeros(Shape::from_dims(&[1, hq, hd]), dt).unwrap();
            cpu.paged_attention_decode(&c_q, &ck, &cv, &c_bt, &c_cl, 1.0 / (hd as f32).sqrt(), None, None, None, &mut c_ao).unwrap();

            let mut mk = mtl.alloc_zeros(Shape::from_dims(&[nblk, hkv, bsz, hd]), dt).unwrap();
            let mut mv = mtl.alloc_zeros(Shape::from_dims(&[nblk, hkv, bsz, hd]), dt).unwrap();
            let m_k = upload_f32_as(&mtl, &kv_data, &[ctx, hkv, hd], dt);
            let m_v = upload_f32_as(&mtl, &kv_data, &[ctx, hkv, hd], dt);
            let m_sl = mtl.from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[ctx]), DType::I32).unwrap();
            mtl.reshape_and_cache(&m_k, &m_v, &mut mk, &mut mv, &m_sl, None).unwrap();
            let m_q = upload_f32_as(&mtl, &qv_data, &[1, hq, hd], dt);
            let m_bt = mtl.from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[1, nblk]), DType::I32).unwrap();
            let m_cl = mtl.from_host_bytes(bytemuck::cast_slice(&[ctx as i32]), Shape::from_dims(&[1]), DType::I32).unwrap();
            let mut m_ao = mtl.alloc_zeros(Shape::from_dims(&[1, hq, hd]), dt).unwrap();
            mtl.paged_attention_decode(&m_q, &mk, &mv, &m_bt, &m_cl, 1.0 / (hd as f32).sqrt(), None, None, None, &mut m_ao).unwrap();

            assert!(max_abs_diff(&cpu, &mtl, &c_ao, &m_ao) < 0.02, "4-sg decode attn diff failed for {dt}");
        }
    }

    #[test]
    fn parity_quantized_all_shapes_and_gemm() {
        let cpu = CpuBackend::new();
        let mtl = MetalBackend::new(0).unwrap();
        let k = 256usize;

        for (m, n) in [
            (1usize, 64usize),
            (1, 1024),
            (2, 64),
            (3, 64),
            (4, 64),
            (8, 64),
            (35, 72),
            (65, 72),
        ] {
            for dt in [DType::F32, DType::F16, DType::BF16] {
                let a_data: Vec<f32> = (0..m * k)
                    .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.025)
                    .collect();
                let ca = upload_f32_as(&cpu, &a_data, &[m, k], dt);
                let ma = upload_f32_as(&mtl, &a_data, &[m, k], dt);
                let mut co = cpu.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                let mut mo = mtl.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                let (abs_tol, rel_tol) = match dt {
                    DType::F32 => (2e-2, 1e-3),
                    DType::F16 => (0.15, 0.01),
                    DType::BF16 => (0.25, 0.025),
                    _ => unreachable!(),
                };
                let check = |tag: &str, c_ref: &Tensor, m_ref: &Tensor| {
                    let (d, rel) = max_abs_and_rel_diff(&cpu, &mtl, c_ref, m_ref);
                    assert!(
                        d <= abs_tol || rel <= rel_tol,
                        "{tag} m={m} n={n} dt={dt} abs={d} rel={rel}"
                    );
                };

                // 1. GgufQ4_0
                let mut q4_0 = Vec::with_capacity(n * (k / 32) * 18);
                for ni in 0..n {
                    for bi in 0..(k / 32) {
                        q4_0.extend_from_slice(&f16::from_f32(0.08).to_le_bytes());
                        for l in 0..16 {
                            q4_0.push((((ni + bi + l) % 15) as u8) | ((((ni * 3 + l) % 15) as u8) << 4));
                        }
                    }
                }
                let cw = QuantizedTensor::GgufQ4_0 {
                    data: cpu.from_host_bytes(&q4_0, Shape::from_dims(&[q4_0.len()]), DType::U8).unwrap().buffer,
                    out_features: n,
                    in_features: k,
                };
                let mw = QuantizedTensor::GgufQ4_0 {
                    data: mtl.from_host_bytes(&q4_0, Shape::from_dims(&[q4_0.len()]), DType::U8).unwrap().buffer,
                    out_features: n,
                    in_features: k,
                };
                cpu.quant_matmul(&ca, &cw, &mut co).unwrap();
                mtl.quant_matmul(&ma, &mw, &mut mo).unwrap();
                check("Q4_0", &co, &mo);

                // 2. GgufQ4K
                let mut q4k = Vec::with_capacity(n * 144);
                for ni in 0..n {
                    q4k.extend_from_slice(&f16::from_f32(0.15).to_le_bytes());
                    q4k.extend_from_slice(&f16::from_f32(0.04).to_le_bytes());
                    for j in 0..12 {
                        q4k.push(((ni * 3 + j) % 60) as u8);
                    }
                    for j in 0..128 {
                        q4k.push(((ni * 5 + j * 3) & 0xFF) as u8);
                    }
                }
                let cw = QuantizedTensor::GgufQ4K {
                    data: cpu.from_host_bytes(&q4k, Shape::from_dims(&[q4k.len()]), DType::U8).unwrap().buffer,
                    out_features: n,
                    in_features: k,
                };
                let mw = QuantizedTensor::GgufQ4K {
                    data: mtl.from_host_bytes(&q4k, Shape::from_dims(&[q4k.len()]), DType::U8).unwrap().buffer,
                    out_features: n,
                    in_features: k,
                };
                cpu.quant_matmul(&ca, &cw, &mut co).unwrap();
                mtl.quant_matmul(&ma, &mw, &mut mo).unwrap();
                check("Q4_K", &co, &mo);

                // 3. GgufQ6K
                let mut q6k = Vec::with_capacity(n * 210);
                for ni in 0..n {
                    for j in 0..128 {
                        q6k.push(((ni * 7 + j * 11) & 0xFF) as u8);
                    }
                    for j in 0..64 {
                        q6k.push(((ni * 13 + j * 5) & 0xFF) as u8);
                    }
                    for j in 0..16 {
                        let s = (((ni + j) % 21) as i8) - 10;
                        q6k.push(s as u8);
                    }
                    q6k.extend_from_slice(&f16::from_f32(0.03).to_le_bytes());
                }
                let cw = QuantizedTensor::GgufQ6K {
                    data: cpu.from_host_bytes(&q6k, Shape::from_dims(&[q6k.len()]), DType::U8).unwrap().buffer,
                    out_features: n,
                    in_features: k,
                };
                let mw = QuantizedTensor::GgufQ6K {
                    data: mtl.from_host_bytes(&q6k, Shape::from_dims(&[q6k.len()]), DType::U8).unwrap().buffer,
                    out_features: n,
                    in_features: k,
                };
                cpu.quant_matmul(&ca, &cw, &mut co).unwrap();
                mtl.quant_matmul(&ma, &mw, &mut mo).unwrap();
                check("Q6_K", &co, &mo);

                // 4. GgufQ8_0
                let mut q8 = Vec::with_capacity(n * (k / 32) * 34);
                for ni in 0..n {
                    for bi in 0..(k / 32) {
                        q8.extend_from_slice(&f16::from_f32(0.02).to_le_bytes());
                        for l in 0..32 {
                            let v = (((ni * 5 + bi * 3 + l) % 31) as i8) - 15;
                            q8.push(v as u8);
                        }
                    }
                }
                let cw = QuantizedTensor::GgufQ8_0 {
                    data: cpu.from_host_bytes(&q8, Shape::from_dims(&[q8.len()]), DType::U8).unwrap().buffer,
                    out_features: n,
                    in_features: k,
                };
                let mw = QuantizedTensor::GgufQ8_0 {
                    data: mtl.from_host_bytes(&q8, Shape::from_dims(&[q8.len()]), DType::U8).unwrap().buffer,
                    out_features: n,
                    in_features: k,
                };
                cpu.quant_matmul(&ca, &cw, &mut co).unwrap();
                mtl.quant_matmul(&ma, &mw, &mut mo).unwrap();
                check("Q8_0", &co, &mo);

                // 5. MxFp4
                let mx_blk: Vec<u8> = (0..n * (k / 2)).map(|i| ((i * 11 + 3) & 0xFF) as u8).collect();
                let mx_sc: Vec<u8> = (0..n * (k / 32)).map(|i| 124 + (i % 5) as u8).collect();
                let cw = QuantizedTensor::MxFp4 {
                    blocks: cpu.from_host_bytes(&mx_blk, Shape::from_dims(&[n, k / 2]), DType::U8).unwrap(),
                    scales: cpu.from_host_bytes(&mx_sc, Shape::from_dims(&[n, k / 32]), DType::U8).unwrap(),
                    out_features: n,
                    in_features: k,
                };
                let mw = QuantizedTensor::MxFp4 {
                    blocks: mtl.from_host_bytes(&mx_blk, Shape::from_dims(&[n, k / 2]), DType::U8).unwrap(),
                    scales: mtl.from_host_bytes(&mx_sc, Shape::from_dims(&[n, k / 32]), DType::U8).unwrap(),
                    out_features: n,
                    in_features: k,
                };
                cpu.quant_matmul(&ca, &cw, &mut co).unwrap();
                mtl.quant_matmul(&ma, &mw, &mut mo).unwrap();
                check("MXFP4", &co, &mo);

                // 6. AwqInt4 (n is multiple of 8 in all pairs)
                let gs = 64usize;
                let ng = k / gs;
                let n8 = n / 8;
                let qw_awq: Vec<u32> = (0..k * n8).map(|i| 0x1357_2468u32.wrapping_add(i as u32 * 17)).collect();
                let qz_awq: Vec<u32> = vec![0x8888_8888u32; ng * n8];
                let sc_awq: Vec<f32> = (0..ng * n).map(|i| 0.03 + ((i % 7) as f32) * 0.01).collect();
                let cw = QuantizedTensor::AwqInt4 {
                    qweight: cpu.from_host_bytes(bytemuck::cast_slice(&qw_awq), Shape::from_dims(&[k, n8]), DType::U32).unwrap(),
                    qzeros: cpu.from_host_bytes(bytemuck::cast_slice(&qz_awq), Shape::from_dims(&[ng, n8]), DType::U32).unwrap(),
                    scales: upload_f32_as(&cpu, &sc_awq, &[ng, n], DType::F16),
                    group_size: gs,
                    out_features: n,
                    in_features: k,
                };
                let mw = QuantizedTensor::AwqInt4 {
                    qweight: mtl.from_host_bytes(bytemuck::cast_slice(&qw_awq), Shape::from_dims(&[k, n8]), DType::U32).unwrap(),
                    qzeros: mtl.from_host_bytes(bytemuck::cast_slice(&qz_awq), Shape::from_dims(&[ng, n8]), DType::U32).unwrap(),
                    scales: upload_f32_as(&mtl, &sc_awq, &[ng, n], DType::F16),
                    group_size: gs,
                    out_features: n,
                    in_features: k,
                };
                cpu.quant_matmul(&ca, &cw, &mut co).unwrap();
                mtl.quant_matmul(&ma, &mw, &mut mo).unwrap();
                check("AWQ", &co, &mo);

                // 7. FP8 weight-only (per-channel & 2D block) + W8A8 FP8
                let fp8_w: Vec<u8> = (0..n * k).map(|i| f32_to_e4m3(((i % 13) as f32 - 6.0) * 0.25)).collect();
                let w_sc_pc: Vec<f32> = (0..n).map(|i| 0.1 + ((i % 5) as f32) * 0.02).collect();
                let cw_fp8_pc = QuantizedTensor::Fp8E4M3 {
                    weight: cpu.from_host_bytes(&fp8_w, Shape::from_dims(&[n, k]), DType::F8E4M3).unwrap(),
                    scale_inv: upload_f32_as(&cpu, &w_sc_pc, &[n], DType::F16),
                    block_size: [0, 0],
                    out_features: n,
                    in_features: k,
                };
                let mw_fp8_pc = QuantizedTensor::Fp8E4M3 {
                    weight: mtl.from_host_bytes(&fp8_w, Shape::from_dims(&[n, k]), DType::F8E4M3).unwrap(),
                    scale_inv: upload_f32_as(&mtl, &w_sc_pc, &[n], DType::F16),
                    block_size: [0, 0],
                    out_features: n,
                    in_features: k,
                };
                cpu.quant_matmul(&ca, &cw_fp8_pc, &mut co).unwrap();
                mtl.quant_matmul(&ma, &mw_fp8_pc, &mut mo).unwrap();
                check("FP8 per-ch", &co, &mo);

                let (br, bc) = (32usize, 64usize);
                let (sr, sc) = (n.div_ceil(br), k.div_ceil(bc));
                let w_sc_2d: Vec<f32> = (0..sr * sc).map(|i| 0.08 + ((i % 7) as f32) * 0.02).collect();
                let cw_fp8_2d = QuantizedTensor::Fp8E4M3 {
                    weight: cpu.from_host_bytes(&fp8_w, Shape::from_dims(&[n, k]), DType::F8E4M3).unwrap(),
                    scale_inv: upload_f32_as(&cpu, &w_sc_2d, &[sr, sc], DType::F32),
                    block_size: [br, bc],
                    out_features: n,
                    in_features: k,
                };
                let mw_fp8_2d = QuantizedTensor::Fp8E4M3 {
                    weight: mtl.from_host_bytes(&fp8_w, Shape::from_dims(&[n, k]), DType::F8E4M3).unwrap(),
                    scale_inv: upload_f32_as(&mtl, &w_sc_2d, &[sr, sc], DType::F32),
                    block_size: [br, bc],
                    out_features: n,
                    in_features: k,
                };
                cpu.quant_matmul(&ca, &cw_fp8_2d, &mut co).unwrap();
                mtl.quant_matmul(&ma, &mw_fp8_2d, &mut mo).unwrap();
                check("FP8 2D-blk", &co, &mo);

                if m == 1 || m == 4 || m == 35 {
                    let a_fp8: Vec<u8> = (0..m * k).map(|i| f32_to_e4m3(((i % 11) as f32 - 5.0) * 0.3)).collect();
                    let a_sc: Vec<f32> = (0..m).map(|i| 0.1 + (i as f32) * 0.02).collect();
                    let ca8 = cpu.from_host_bytes(&a_fp8, Shape::from_dims(&[m, k]), DType::F8E4M3).unwrap();
                    let cas = upload_f32_as(&cpu, &a_sc, &[m], DType::F32);
                    let cw8 = cpu.from_host_bytes(&fp8_w, Shape::from_dims(&[n, k]), DType::F8E4M3).unwrap();
                    let cws = upload_f32_as(&cpu, &w_sc_2d, &[sr, sc], DType::F32);
                    cpu.matmul_fp8_w8a8(&ca8, &cas, &cw8, &cws, [br, bc], &mut co).unwrap();

                    let ma8 = mtl.from_host_bytes(&a_fp8, Shape::from_dims(&[m, k]), DType::F8E4M3).unwrap();
                    let mas = upload_f32_as(&mtl, &a_sc, &[m], DType::F32);
                    let mw8 = mtl.from_host_bytes(&fp8_w, Shape::from_dims(&[n, k]), DType::F8E4M3).unwrap();
                    let mws = upload_f32_as(&mtl, &w_sc_2d, &[sr, sc], DType::F32);
                    mtl.matmul_fp8_w8a8(&ma8, &mas, &mw8, &mws, [br, bc], &mut mo).unwrap();
                    check("W8A8 FP8 2D-blk", &co, &mo);
                }

                // 7b. MLX AffineInt4 (g64, BF16 and F16 scales/biases)
                let gs_aff = 64usize;
                let ng_aff = k / gs_aff;
                let aff_qw: Vec<u32> = (0..n * (k / 8)).map(|i| 0x1357_9BDFu32.wrapping_add(i as u32 * 17)).collect();
                let aff_sc: Vec<f32> = (0..n * ng_aff).map(|i| 0.015 + ((i % 7) as f32) * 0.004).collect();
                let aff_bi: Vec<f32> = (0..n * ng_aff).map(|i| -0.15 + ((i % 5) as f32) * 0.04).collect();
                for sb_dt in [DType::BF16, DType::F16] {
                    let c_aff = QuantizedTensor::AffineInt4 {
                        qweight: cpu.from_host_bytes(bytemuck::cast_slice(&aff_qw), Shape::from_dims(&[n, k / 8]), DType::U32).unwrap(),
                        scales: upload_f32_as(&cpu, &aff_sc, &[n, ng_aff], sb_dt),
                        biases: upload_f32_as(&cpu, &aff_bi, &[n, ng_aff], sb_dt),
                        group_size: gs_aff,
                        out_features: n,
                        in_features: k,
                    };
                    let m_aff = QuantizedTensor::AffineInt4 {
                        qweight: mtl.from_host_bytes(bytemuck::cast_slice(&aff_qw), Shape::from_dims(&[n, k / 8]), DType::U32).unwrap(),
                        scales: upload_f32_as(&mtl, &aff_sc, &[n, ng_aff], sb_dt),
                        biases: upload_f32_as(&mtl, &aff_bi, &[n, ng_aff], sb_dt),
                        group_size: gs_aff,
                        out_features: n,
                        in_features: k,
                    };
                    cpu.quant_matmul(&ca, &c_aff, &mut co).unwrap();
                    mtl.quant_matmul(&ma, &m_aff, &mut mo).unwrap();
                    check(&format!("Affine4 {sb_dt}"), &co, &mo);
                }
            }
        }

        // 8. quant_embedding_gather parity (Q4_K & Q6_K)
        let vocab = 8usize;
        let tok_ids = [5u32, 0u32, 7u32];
        let mut q4k = Vec::with_capacity(vocab * 144);
        let mut q6k = Vec::with_capacity(vocab * 210);
        for vi in 0..vocab {
            q4k.extend_from_slice(&f16::from_f32(0.25).to_le_bytes());
            q4k.extend_from_slice(&f16::from_f32(0.05).to_le_bytes());
            for j in 0..12 { q4k.push(((vi * 3 + j) % 60) as u8); }
            for j in 0..128 { q4k.push(((vi * 7 + j) & 0xFF) as u8); }

            for j in 0..128 { q6k.push(((vi * 5 + j) & 0xFF) as u8); }
            for j in 0..64 { q6k.push(((vi * 11 + j) & 0xFF) as u8); }
            for j in 0..16 { q6k.push((((vi + j) % 15) as i8 - 7) as u8); }
            q6k.extend_from_slice(&f16::from_f32(0.04).to_le_bytes());
        }
        let c_ids = cpu.from_host_bytes(bytemuck::cast_slice(&tok_ids), Shape::from_dims(&[3]), DType::U32).unwrap();
        let m_ids = mtl.from_host_bytes(bytemuck::cast_slice(&tok_ids), Shape::from_dims(&[3]), DType::U32).unwrap();
        let c_q4k_t = QuantizedTensor::GgufQ4K {
            data: cpu.from_host_bytes(&q4k, Shape::from_dims(&[q4k.len()]), DType::U8).unwrap().buffer,
            out_features: vocab,
            in_features: k,
        };
        let m_q4k_t = QuantizedTensor::GgufQ4K {
            data: mtl.from_host_bytes(&q4k, Shape::from_dims(&[q4k.len()]), DType::U8).unwrap().buffer,
            out_features: vocab,
            in_features: k,
        };
        let c_q6k_t = QuantizedTensor::GgufQ6K {
            data: cpu.from_host_bytes(&q6k, Shape::from_dims(&[q6k.len()]), DType::U8).unwrap().buffer,
            out_features: vocab,
            in_features: k,
        };
        let m_q6k_t = QuantizedTensor::GgufQ6K {
            data: mtl.from_host_bytes(&q6k, Shape::from_dims(&[q6k.len()]), DType::U8).unwrap().buffer,
            out_features: vocab,
            in_features: k,
        };
        let gs_emb = 64usize;
        let ng_emb = k / gs_emb;
        let aff_qw_e: Vec<u32> = (0..vocab * (k / 8)).map(|i| 0x2468_ACE0u32.wrapping_add(i as u32 * 23)).collect();
        let aff_sc_e: Vec<f32> = (0..vocab * ng_emb).map(|i| 0.02 + ((i % 9) as f32) * 0.005).collect();
        let aff_bi_e: Vec<f32> = (0..vocab * ng_emb).map(|i| -0.1 + ((i % 7) as f32) * 0.03).collect();
        let c_aff_t = QuantizedTensor::AffineInt4 {
            qweight: cpu.from_host_bytes(bytemuck::cast_slice(&aff_qw_e), Shape::from_dims(&[vocab, k / 8]), DType::U32).unwrap(),
            scales: upload_f32_as(&cpu, &aff_sc_e, &[vocab, ng_emb], DType::BF16),
            biases: upload_f32_as(&cpu, &aff_bi_e, &[vocab, ng_emb], DType::BF16),
            group_size: gs_emb,
            out_features: vocab,
            in_features: k,
        };
        let m_aff_t = QuantizedTensor::AffineInt4 {
            qweight: mtl.from_host_bytes(bytemuck::cast_slice(&aff_qw_e), Shape::from_dims(&[vocab, k / 8]), DType::U32).unwrap(),
            scales: upload_f32_as(&mtl, &aff_sc_e, &[vocab, ng_emb], DType::BF16),
            biases: upload_f32_as(&mtl, &aff_bi_e, &[vocab, ng_emb], DType::BF16),
            group_size: gs_emb,
            out_features: vocab,
            in_features: k,
        };
        for dt in [DType::F16, DType::BF16, DType::F32] {
            let mut ce = cpu.alloc_zeros(Shape::from_dims(&[3, k]), dt).unwrap();
            let mut me = mtl.alloc_zeros(Shape::from_dims(&[3, k]), dt).unwrap();
            cpu.quant_embedding_gather(&c_q4k_t, &c_ids, &mut ce).unwrap();
            mtl.quant_embedding_gather(&m_q4k_t, &m_ids, &mut me).unwrap();
            assert!(max_abs_diff(&cpu, &mtl, &ce, &me) < 2e-2, "q4k embed diff {dt}");

            cpu.quant_embedding_gather(&c_q6k_t, &c_ids, &mut ce).unwrap();
            mtl.quant_embedding_gather(&m_q6k_t, &m_ids, &mut me).unwrap();
            assert!(max_abs_diff(&cpu, &mtl, &ce, &me) < 2e-2, "q6k embed diff {dt}");

            cpu.quant_embedding_gather(&c_aff_t, &c_ids, &mut ce).unwrap();
            mtl.quant_embedding_gather(&m_aff_t, &m_ids, &mut me).unwrap();
            assert!(max_abs_diff(&cpu, &mtl, &ce, &me) < 2e-2, "affine4 embed diff {dt}");
        }

        // 9. Vectorized F16 & BF16 rmsnorm / add_rmsnorm parity
        for act_dt in [DType::F16, DType::BF16] {
            for hidden in [1024usize, 5120usize] {
                for w_dt in [DType::F32, act_dt] {
                    let rows = 5usize;
                    let x_vals: Vec<f32> = (0..rows * hidden).map(|i| ((i % 23) as f32 - 11.0) * 0.1).collect();
                    let r_vals: Vec<f32> = (0..rows * hidden).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
                    let w_vals: Vec<f32> = (0..hidden).map(|i| 0.5 + ((i % 11) as f32) * 0.1).collect();
                    let cx = upload_f32_as(&cpu, &x_vals, &[rows, hidden], act_dt);
                    let mx = upload_f32_as(&mtl, &x_vals, &[rows, hidden], act_dt);
                    let cr = upload_f32_as(&cpu, &r_vals, &[rows, hidden], act_dt);
                    let mr = upload_f32_as(&mtl, &r_vals, &[rows, hidden], act_dt);
                    let cw = upload_f32_as(&cpu, &w_vals, &[hidden], w_dt);
                    let mw = upload_f32_as(&mtl, &w_vals, &[hidden], w_dt);
                    let mut co = cpu.alloc_zeros(Shape::from_dims(&[rows, hidden]), act_dt).unwrap();
                    let mut mo = mtl.alloc_zeros(Shape::from_dims(&[rows, hidden]), act_dt).unwrap();
                    cpu.rmsnorm(&cx, &cw, 1e-6, 0.0, &mut co).unwrap();
                    mtl.rmsnorm(&mx, &mw, 1e-6, 0.0, &mut mo).unwrap();
                    assert!(max_abs_diff(&cpu, &mtl, &co, &mo) < 2e-2, "rmsnorm {act_dt} h={hidden} w={w_dt}");

                    let mut cx2 = upload_f32_as(&cpu, &x_vals, &[rows, hidden], act_dt);
                    let mut mx2 = upload_f32_as(&mtl, &x_vals, &[rows, hidden], act_dt);
                    cpu.add_rmsnorm(&mut cx2, &cr, &cw, 1e-6, 0.0, &mut co).unwrap();
                    mtl.add_rmsnorm(&mut mx2, &mr, &mw, 1e-6, 0.0, &mut mo).unwrap();
                    assert!(max_abs_diff(&cpu, &mtl, &co, &mo) < 2e-2, "add_rmsnorm out {act_dt} h={hidden} w={w_dt}");
                    assert!(max_abs_diff(&cpu, &mtl, &cx2, &mx2) < 2e-2, "add_rmsnorm x {act_dt} h={hidden} w={w_dt}");
                }
            }
        }

        // 10. Zero-copy mmap buffer creation + GPU read/compute verification on non-page-aligned file size
        {
            use std::io::Write;
            let tmp = std::env::temp_dir().join(format!("rinfer_mmap_parity_{}.bin", std::process::id()));
            // Intentionally non-page-multiple file (37,000 bytes) with 4-byte-aligned header + Q4_K weights
            let n_mm = 16usize;
            let gs_aff = 64usize;
            let ng_aff = k / gs_aff;
            let aff_qw_mm: Vec<u32> = (0..n_mm * (k / 8)).map(|i| 0x1357_9BDFu32.wrapping_add(i as u32 * 17)).collect();
            let aff_sc_mm: Vec<f32> = (0..n_mm * ng_aff).map(|i| 0.015 + ((i % 7) as f32) * 0.004).collect();
            let aff_bi_mm: Vec<f32> = (0..n_mm * ng_aff).map(|i| -0.15 + ((i % 5) as f32) * 0.04).collect();
            let w_bytes_len = n_mm * 144usize;
            let a_vals_mm: Vec<f32> = (0..k).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
            let a_f16_mm: Vec<f16> = a_vals_mm.iter().map(|&v| f16::from_f32(v)).collect();
            let mut file_buf = vec![0xAAu8; 20]; // offset 20 (mod 16 == 4, mod 4 == 0)
            file_buf.extend_from_slice(bytemuck::cast_slice(&aff_qw_mm));
            // Pad up to 37_000 bytes
            let sc_off = file_buf.len();
            assert_eq!(sc_off % 4, 0);
            let sc_bf16_mm: Vec<bf16> = aff_sc_mm.iter().map(|&v| bf16::from_f32(v)).collect();
            let bi_bf16_mm: Vec<bf16> = aff_bi_mm.iter().map(|&v| bf16::from_f32(v)).collect();
            file_buf.extend_from_slice(bytemuck::cast_slice(&sc_bf16_mm));
            let bi_off = file_buf.len();
            file_buf.extend_from_slice(bytemuck::cast_slice(&bi_bf16_mm));
            // Also store an F16 vector at 16-byte aligned offset
            while file_buf.len() % 16 != 0 {
                file_buf.push(0);
            }
            let a_off = file_buf.len();
            file_buf.extend_from_slice(bytemuck::cast_slice(&a_f16_mm));
            // Also store Q4_K block at 4-byte aligned offset
            let q4_off = file_buf.len();
            assert_eq!(q4_off % 4, 0);
            for ni in 0..n_mm {
                file_buf.extend_from_slice(&f16::from_f32(0.12).to_le_bytes());
                file_buf.extend_from_slice(&f16::from_f32(0.03).to_le_bytes());
                for j in 0..12 { file_buf.push(((ni * 3 + j) % 60) as u8); }
                for j in 0..128 { file_buf.push(((ni * 5 + j * 3) & 0xFF) as u8); }
            }
            while file_buf.len() < 37_000 {
                file_buf.push(0);
            }

            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                f.write_all(&file_buf).unwrap();
            }
            let f = std::fs::File::open(&tmp).unwrap();
            let mmap = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&f).unwrap() });
            let owner: std::sync::Arc<dyn std::any::Any + Send + Sync> = mmap.clone();

            let qw_t = unsafe {
                mtl.from_mmap_slice(
                    owner.clone(),
                    mmap.as_ptr(),
                    mmap.len(),
                    20,
                    n_mm * (k / 8) * 4,
                    4,
                    Shape::from_dims(&[n_mm, k / 8]),
                    DType::U32,
                )
            }.unwrap();
            let sc_t = unsafe {
                mtl.from_mmap_slice(
                    owner.clone(),
                    mmap.as_ptr(),
                    mmap.len(),
                    sc_off,
                    n_mm * ng_aff * 2,
                    4,
                    Shape::from_dims(&[n_mm, ng_aff]),
                    DType::BF16,
                )
            }.unwrap();
            let bi_t = unsafe {
                mtl.from_mmap_slice(
                    owner.clone(),
                    mmap.as_ptr(),
                    mmap.len(),
                    bi_off,
                    n_mm * ng_aff * 2,
                    4,
                    Shape::from_dims(&[n_mm, ng_aff]),
                    DType::BF16,
                )
            }.unwrap();
            let ma_mm = unsafe {
                mtl.from_mmap_slice(
                    owner.clone(),
                    mmap.as_ptr(),
                    mmap.len(),
                    a_off,
                    k * 2,
                    16,
                    Shape::from_dims(&[1, k]),
                    DType::F16,
                )
            }.unwrap();
            let q4_t = unsafe {
                mtl.from_mmap_slice(
                    owner,
                    mmap.as_ptr(),
                    mmap.len(),
                    q4_off,
                    w_bytes_len,
                    4,
                    Shape::from_dims(&[w_bytes_len]),
                    DType::U8,
                )
            }.unwrap();

            // Verify zero-copy active when on macOS mmap base is page-aligned
            let qw_mb = qw_t.buffer.downcast_ref::<rinfer_metal::context::MetalBuffer>().unwrap();
            assert_eq!(qw_mb.base_offset(), 20, "expected true zero-copy mmap base_offset=20");

            let ca_mm = upload_f32_as(&cpu, &a_vals_mm, &[1, k], DType::F16);
            let cw_aff_mm = QuantizedTensor::AffineInt4 {
                qweight: cpu.from_host_bytes(&file_buf[20..sc_off], Shape::from_dims(&[n_mm, k / 8]), DType::U32).unwrap(),
                scales: cpu.from_host_bytes(&file_buf[sc_off..bi_off], Shape::from_dims(&[n_mm, ng_aff]), DType::BF16).unwrap(),
                biases: cpu.from_host_bytes(&file_buf[bi_off..bi_off + n_mm * ng_aff * 2], Shape::from_dims(&[n_mm, ng_aff]), DType::BF16).unwrap(),
                group_size: gs_aff,
                out_features: n_mm,
                in_features: k,
            };
            let mw_aff_mm = QuantizedTensor::AffineInt4 {
                qweight: qw_t,
                scales: sc_t,
                biases: bi_t,
                group_size: gs_aff,
                out_features: n_mm,
                in_features: k,
            };
            let mut co_mm = cpu.alloc_zeros(Shape::from_dims(&[1, n_mm]), DType::F16).unwrap();
            let mut mo_mm = mtl.alloc_zeros(Shape::from_dims(&[1, n_mm]), DType::F16).unwrap();
            cpu.quant_matmul(&ca_mm, &cw_aff_mm, &mut co_mm).unwrap();
            mtl.quant_matmul(&ma_mm, &mw_aff_mm, &mut mo_mm).unwrap();
            assert!(max_abs_diff(&cpu, &mtl, &co_mm, &mo_mm) < 0.1, "mmap affine4 parity");

            let cw_q4_mm = QuantizedTensor::GgufQ4K {
                data: cpu.from_host_bytes(&file_buf[q4_off..q4_off + w_bytes_len], Shape::from_dims(&[w_bytes_len]), DType::U8).unwrap().buffer,
                out_features: n_mm,
                in_features: k,
            };
            let mw_q4_mm = QuantizedTensor::GgufQ4K {
                data: q4_t.buffer,
                out_features: n_mm,
                in_features: k,
            };
            cpu.quant_matmul(&ca_mm, &cw_q4_mm, &mut co_mm).unwrap();
            mtl.quant_matmul(&ma_mm, &mw_q4_mm, &mut mo_mm).unwrap();
            assert!(max_abs_diff(&cpu, &mtl, &co_mm, &mo_mm) < 0.1, "mmap q4k parity");

            let _ = std::fs::remove_file(&tmp);
        }
    }

    #[test]
    fn parity_sampling_penalties_and_bitmask() {
        let cpu = CpuBackend::new();
        let mtl = MetalBackend::new(0).unwrap();
        let b = 2usize;
        let v = 300usize;
        let h_stride = 4usize;
        let mask_words = v.div_ceil(32);

        let logits_data: Vec<f32> = (0..b * v)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.35)
            .collect();
        let h_toks = vec![3u32, 17, 105, u32::MAX, 0, 299, 42, u32::MAX];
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

        for dt in [DType::F32, DType::F16, DType::BF16] {
            let mut cl = upload_f32_as(&cpu, &logits_data, &[b, v], dt);
            let cht = cpu.from_host_bytes(bytemuck::cast_slice(&h_toks), Shape::from_dims(&[b, h_stride]), DType::U32).unwrap();
            let chc = cpu.from_host_bytes(bytemuck::cast_slice(&h_cnts), Shape::from_dims(&[b, h_stride]), DType::U32).unwrap();
            let crep = cpu.from_host_bytes(bytemuck::cast_slice(&rep), Shape::from_dims(&[b]), DType::F32).unwrap();
            let cfreq = cpu.from_host_bytes(bytemuck::cast_slice(&freq), Shape::from_dims(&[b]), DType::F32).unwrap();
            let cpres = cpu.from_host_bytes(bytemuck::cast_slice(&pres), Shape::from_dims(&[b]), DType::F32).unwrap();
            let cmask = cpu.from_host_bytes(bytemuck::cast_slice(&bitmask), Shape::from_dims(&[b, mask_words]), DType::U32).unwrap();

            cpu.apply_sampling_penalties(&mut cl, &cht, &chc, &crep, &cfreq, &cpres).unwrap();
            cpu.apply_token_bitmask(&mut cl, &cmask).unwrap();

            let mut ml = upload_f32_as(&mtl, &logits_data, &[b, v], dt);
            let mht = mtl.from_host_bytes(bytemuck::cast_slice(&h_toks), Shape::from_dims(&[b, h_stride]), DType::U32).unwrap();
            let mhc = mtl.from_host_bytes(bytemuck::cast_slice(&h_cnts), Shape::from_dims(&[b, h_stride]), DType::U32).unwrap();
            let mrep = mtl.from_host_bytes(bytemuck::cast_slice(&rep), Shape::from_dims(&[b]), DType::F32).unwrap();
            let mfreq = mtl.from_host_bytes(bytemuck::cast_slice(&freq), Shape::from_dims(&[b]), DType::F32).unwrap();
            let mpres = mtl.from_host_bytes(bytemuck::cast_slice(&pres), Shape::from_dims(&[b]), DType::F32).unwrap();
            let mmask = mtl.from_host_bytes(bytemuck::cast_slice(&bitmask), Shape::from_dims(&[b, mask_words]), DType::U32).unwrap();

            mtl.apply_sampling_penalties(&mut ml, &mht, &mhc, &mrep, &mfreq, &mpres).unwrap();
            mtl.apply_token_bitmask(&mut ml, &mmask).unwrap();

            let cb = cpu.copy_to_host(&cl).unwrap();
            let mb = mtl.copy_to_host(&ml).unwrap();
            for i in 0..b * v {
                let cv = read_f32_elem(&cb, i, dt);
                let mv = read_f32_elem(&mb, i, dt);
                if cv == f32::NEG_INFINITY {
                    assert_eq!(mv, f32::NEG_INFINITY, "mask mismatch idx={i} dt={dt}");
                } else {
                    let tol = if dt == DType::F32 { 1e-4 } else { 5e-2 };
                    assert!((cv - mv).abs() < tol, "penalty diff at {i} dt={dt}: cv={cv} mv={mv}");
                }
            }
        }
    }

    #[test]
    fn parity_sample_logits_greedy_and_nucleus() {
        let cpu = CpuBackend::new();
        let mtl = MetalBackend::new(0).unwrap();
        let b = 3usize;
        let v = 1024usize;

        let mut logits_data = vec![-20.0f32; b * v];
        // Row 0 (greedy): peak at 713
        logits_data[713] = 5.5;
        logits_data[100] = 5.2;
        // Row 1 (top_k=4, top_p=0.95): valid candidates are only [10, 20, 30, 40]
        logits_data[v + 10] = 6.0;
        logits_data[v + 20] = 5.5;
        logits_data[v + 30] = 5.0;
        logits_data[v + 40] = 4.5;
        logits_data[v + 50] = 4.0;
        // Row 2 (min_p=0.25, top_p=0.9): peak at 900, next 901 close, others small
        logits_data[2 * v + 900] = 8.0;
        logits_data[2 * v + 901] = 7.6;
        logits_data[2 * v + 902] = 4.0;

        let temps = vec![0.0f32, 0.8, 1.0];
        let top_ks = vec![0u32, 4, 0];
        let top_ps = vec![1.0f32, 0.95, 0.9];
        let min_ps = vec![0.0f32, 0.0, 0.25];

        let cl = upload_f32_as(&cpu, &logits_data, &[b, v], DType::F32);
        let ml = upload_f32_as(&mtl, &logits_data, &[b, v], DType::F32);

        for seed_base in [1u64, 42, 999, 1234567] {
            let seeds = vec![seed_base, seed_base + 1, seed_base + 2];
            let ct = cpu.from_host_bytes(bytemuck::cast_slice(&temps), Shape::from_dims(&[b]), DType::F32).unwrap();
            let ck = cpu.from_host_bytes(bytemuck::cast_slice(&top_ks), Shape::from_dims(&[b]), DType::U32).unwrap();
            let cp = cpu.from_host_bytes(bytemuck::cast_slice(&top_ps), Shape::from_dims(&[b]), DType::F32).unwrap();
            let cmp = cpu.from_host_bytes(bytemuck::cast_slice(&min_ps), Shape::from_dims(&[b]), DType::F32).unwrap();
            let cs = cpu.from_host_bytes(bytemuck::cast_slice(&seeds), Shape::from_dims(&[b]), DType::I64).unwrap();
            let mut co = cpu.alloc_zeros(Shape::from_dims(&[b]), DType::U32).unwrap();
            cpu.sample_logits(&cl, &ct, &ck, &cp, &cmp, &cs, &mut co).unwrap();

            let mt = mtl.from_host_bytes(bytemuck::cast_slice(&temps), Shape::from_dims(&[b]), DType::F32).unwrap();
            let mk = mtl.from_host_bytes(bytemuck::cast_slice(&top_ks), Shape::from_dims(&[b]), DType::U32).unwrap();
            let mp = mtl.from_host_bytes(bytemuck::cast_slice(&top_ps), Shape::from_dims(&[b]), DType::F32).unwrap();
            let mmp = mtl.from_host_bytes(bytemuck::cast_slice(&min_ps), Shape::from_dims(&[b]), DType::F32).unwrap();
            let ms = mtl.from_host_bytes(bytemuck::cast_slice(&seeds), Shape::from_dims(&[b]), DType::I64).unwrap();
            let mut mo = mtl.alloc_zeros(Shape::from_dims(&[b]), DType::U32).unwrap();
            mtl.sample_logits(&ml, &mt, &mk, &mp, &mmp, &ms, &mut mo).unwrap();

            let co_b = cpu.copy_to_host(&co).unwrap();
            let mo_b = mtl.copy_to_host(&mo).unwrap();
            let c_ids: &[u32] = bytemuck::cast_slice(&co_b);
            let m_ids: &[u32] = bytemuck::cast_slice(&mo_b);
            assert_eq!(c_ids[0], 713);
            assert_eq!(m_ids[0], 713);
            assert!([10, 20, 30, 40].contains(&c_ids[1]), "cpu top_k picked {}", c_ids[1]);
            assert!([10, 20, 30, 40].contains(&m_ids[1]), "mtl top_k picked {}", m_ids[1]);
            assert!([900, 901].contains(&c_ids[2]), "cpu min_p picked {}", c_ids[2]);
            assert!([900, 901].contains(&m_ids[2]), "mtl min_p picked {}", m_ids[2]);
            assert_eq!(c_ids, m_ids, "CPU and Metal SplitMix64 sampling mismatch for seed_base={seed_base}");
        }

        // Large vocab (V=151936) Split-V + Rejection sampling parity (peaked + flat uniform)
        let big_v = 151936usize;
        let big_b = 3usize;
        let mut big_logits = vec![-30.0f32; big_b * big_v];
        big_logits[70001] = 7.5;
        big_logits[123] = 7.1;
        big_logits[big_v + 40000] = 6.2;
        big_logits[big_v + 80000] = 5.9;
        big_logits[big_v + 120000] = 5.4;
        big_logits[big_v + 150000] = 4.9;
        // Row 2 left flat -30.0 (all 151936 ties -> fallback Gumbel-Max over Split-V chunks)
        let b_temps = vec![0.0f32, 0.85, 1.0];
        let b_ks = vec![0u32, 4, 32];
        let b_ps = vec![1.0f32, 0.95, 0.9];
        let b_mps = vec![0.0f32, 0.05, 0.05];
        let b_seeds = vec![11u64, 777, 999];
        let cbl = upload_f32_as(&cpu, &big_logits, &[big_b, big_v], DType::F32);
        let mbl = upload_f32_as(&mtl, &big_logits, &[big_b, big_v], DType::F32);
        let mut cbo = cpu.alloc_zeros(Shape::from_dims(&[big_b]), DType::U32).unwrap();
        let mut mbo = mtl.alloc_zeros(Shape::from_dims(&[big_b]), DType::U32).unwrap();
        cpu.sample_logits(
            &cbl,
            &cpu.from_host_bytes(bytemuck::cast_slice(&b_temps), Shape::from_dims(&[big_b]), DType::F32).unwrap(),
            &cpu.from_host_bytes(bytemuck::cast_slice(&b_ks), Shape::from_dims(&[big_b]), DType::U32).unwrap(),
            &cpu.from_host_bytes(bytemuck::cast_slice(&b_ps), Shape::from_dims(&[big_b]), DType::F32).unwrap(),
            &cpu.from_host_bytes(bytemuck::cast_slice(&b_mps), Shape::from_dims(&[big_b]), DType::F32).unwrap(),
            &cpu.from_host_bytes(bytemuck::cast_slice(&b_seeds), Shape::from_dims(&[big_b]), DType::I64).unwrap(),
            &mut cbo,
        ).unwrap();
        mtl.sample_logits(
            &mbl,
            &mtl.from_host_bytes(bytemuck::cast_slice(&b_temps), Shape::from_dims(&[big_b]), DType::F32).unwrap(),
            &mtl.from_host_bytes(bytemuck::cast_slice(&b_ks), Shape::from_dims(&[big_b]), DType::U32).unwrap(),
            &mtl.from_host_bytes(bytemuck::cast_slice(&b_ps), Shape::from_dims(&[big_b]), DType::F32).unwrap(),
            &mtl.from_host_bytes(bytemuck::cast_slice(&b_mps), Shape::from_dims(&[big_b]), DType::F32).unwrap(),
            &mtl.from_host_bytes(bytemuck::cast_slice(&b_seeds), Shape::from_dims(&[big_b]), DType::I64).unwrap(),
            &mut mbo,
        ).unwrap();
        let c_big: Vec<u32> = bytemuck::cast_slice(&cpu.copy_to_host(&cbo).unwrap()).to_vec();
        let m_big: Vec<u32> = bytemuck::cast_slice(&mtl.copy_to_host(&mbo).unwrap()).to_vec();
        assert_eq!(m_big[0], 70001);
        assert_eq!(m_big[1], c_big[1], "peaked V=151936 exact parity");
        assert!((m_big[2] as usize) < big_v);
    }

    #[test]
    fn test_metal_async_step_overlap() {
        let mtl = MetalBackend::new(0).unwrap();
        assert!(mtl.supports_async_steps());
        let n = 64usize;
        let sh = Shape::from_dims(&[2, n]);
        let a0: Vec<f32> = (0..2 * n).map(|i| i as f32 * 0.25).collect();
        let b0: Vec<f32> = (0..2 * n).map(|i| i as f32 * 0.5 + 1.0).collect();

        mtl.begin_step().unwrap();
        let t_a0 = mtl.from_host_bytes(bytemuck::cast_slice(&a0), sh, DType::F32).unwrap();
        let mut t_o0 = mtl.from_host_bytes(bytemuck::cast_slice(&b0), sh, DType::F32).unwrap();
        mtl.add_inplace(&mut t_o0, &t_a0).unwrap();
        let h0 = mtl.commit_step_async().unwrap();

        mtl.begin_step().unwrap();
        let t_a1 = mtl.from_host_bytes(bytemuck::cast_slice(&a0), sh, DType::F32).unwrap();
        let mut t_o1 = mtl.alloc_zeros(sh, DType::F32).unwrap();
        mtl.add_inplace(&mut t_o1, &t_a1).unwrap();
        mtl.add_inplace(&mut t_o1, &t_a1).unwrap();
        let h1 = mtl.commit_step_async().unwrap();

        h0.wait().unwrap();
        let r0_bytes = mtl.copy_to_host_unsynced(&t_o0).unwrap();
        let r0: &[f32] = bytemuck::cast_slice(&r0_bytes);
        for i in 0..2 * n {
            assert!((r0[i] - (a0[i] + b0[i])).abs() < 1e-5);
        }

        h1.wait().unwrap();
        let r1_bytes = mtl.copy_to_host_unsynced(&t_o1).unwrap();
        let r1: &[f32] = bytemuck::cast_slice(&r1_bytes);
        for i in 0..2 * n {
            assert!((r1[i] - 2.0 * a0[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn parity_paged_attention_tree_and_compact_kv_slots() {
        let cpu = CpuBackend::new();
        let mtl = MetalBackend::new(0).unwrap();

        let num_blocks = 8usize;
        let block_size = 4usize;
        let num_q_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 32usize;
        let prefix_len = 5usize;
        let n_tree = 6usize;
        // Branching tree: parents [-1, 0, 0, 1, 2, 3]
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
        let bt_vals = vec![2i32, 0, 5, 1]; // non-contiguous physical blocks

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
            cpu.paged_attention_tree(
                &cq,
                &ckc,
                &cvc,
                &cbt,
                prefix_len,
                &cmask,
                1.0 / (head_dim as f32).sqrt(),
                None,
                None,
                None,
                &mut cout,
            )
            .unwrap();

            let mq = upload_f32_as(&mtl, &q_data, &[n_tree, num_q_heads, head_dim], dt);
            let mkc = upload_f32_as(&mtl, &kc_data, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
            let mvc = upload_f32_as(&mtl, &vc_data, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
            let mbt = mtl.from_host_bytes(bytemuck::cast_slice(&bt_vals), Shape::from_dims(&[1, bt_vals.len()]), DType::I32).unwrap();
            let mmask = mtl.from_host_bytes(bytemuck::cast_slice(&mask), Shape::from_dims(&[n_tree, mask_words]), DType::U32).unwrap();
            let mut mout = mtl.alloc_zeros(Shape::from_dims(&[n_tree, num_q_heads, head_dim]), dt).unwrap();
            mtl.paged_attention_tree(
                &mq,
                &mkc,
                &mvc,
                &mbt,
                prefix_len,
                &mmask,
                1.0 / (head_dim as f32).sqrt(),
                None,
                None,
                None,
                &mut mout,
            )
            .unwrap();

            let diff = max_abs_diff(&cpu, &mtl, &cout, &mout);
            let tol = if dt == DType::F32 { 1e-4 } else { 5e-3 };
            assert!(diff < tol, "tree attention parity failed dt={dt}: diff={diff}");
        }

        // Test compact_kv_slots across standard GQA + overlapping slots + MLA placeholder v_cache
        let kc_data: Vec<f32> = (0..num_blocks * num_kv_heads * block_size * head_dim)
            .map(|i| i as f32 * 0.01)
            .collect();
        let vc_data: Vec<f32> = kc_data.iter().map(|v| -v).collect();
        let mla_dummy = vec![0.0f32; 1];

        let mut c_k_vec = vec![
            upload_f32_as(&cpu, &kc_data, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F16),
            upload_f32_as(&cpu, &kc_data[..num_blocks * block_size * head_dim], &[num_blocks, 1, block_size, head_dim], DType::F16),
        ];
        let mut c_v_vec = vec![
            upload_f32_as(&cpu, &vc_data, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F16),
            upload_f32_as(&cpu, &mla_dummy, &[1, 1, 1, 1], DType::F16),
        ];
        let mut m_k_vec = vec![
            upload_f32_as(&mtl, &kc_data, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F16),
            upload_f32_as(&mtl, &kc_data[..num_blocks * block_size * head_dim], &[num_blocks, 1, block_size, head_dim], DType::F16),
        ];
        let mut m_v_vec = vec![
            upload_f32_as(&mtl, &vc_data, &[num_blocks, num_kv_heads, block_size, head_dim], DType::F16),
            upload_f32_as(&mtl, &mla_dummy, &[1, 1, 1, 1], DType::F16),
        ];
        // Overlapping swap/compact: slots [5, 7, 6] -> [6, 5, 7]
        let src_slots = [5i32, 7, 6];
        let dst_slots = [6i32, 5, 7];
        cpu.compact_kv_slots(&mut c_k_vec, &mut c_v_vec, &src_slots, &dst_slots).unwrap();
        mtl.compact_kv_slots(&mut m_k_vec, &mut m_v_vec, &src_slots, &dst_slots).unwrap();
        assert_eq!(cpu.copy_to_host(&c_k_vec[0]).unwrap(), mtl.copy_to_host(&m_k_vec[0]).unwrap());
        assert_eq!(cpu.copy_to_host(&c_v_vec[0]).unwrap(), mtl.copy_to_host(&m_v_vec[0]).unwrap());
        assert_eq!(cpu.copy_to_host(&c_k_vec[1]).unwrap(), mtl.copy_to_host(&m_k_vec[1]).unwrap());
    }

    #[test]
    fn parity_nvfp4_matmul() {
        let cpu = CpuBackend::new();
        let mtl = MetalBackend::new(0).unwrap();

        let n = 67usize;
        let k = 128usize;
        let tensor_scale = 0.125f32;
        let qd: Vec<u8> = (0..n * (k / 2)).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
        // Valid positive E4M3 micro-scales (0x38 = 1.0, 0x3C = 1.5, 0x40 = 2.0, 0x34 = 0.75)
        let valid_e4m3 = [0x34u8, 0x38, 0x3C, 0x40, 0x44];
        let sc: Vec<u8> = (0..n * (k / 16))
            .map(|i| valid_e4m3[i % valid_e4m3.len()])
            .collect();

        let cw = QuantizedTensor::NvFp4 {
            qdata: cpu
                .from_host_bytes(&qd, Shape::from_dims(&[n, k / 2]), DType::U8)
                .unwrap(),
            block_scales: cpu
                .from_host_bytes(&sc, Shape::from_dims(&[n, k / 16]), DType::F8E4M3)
                .unwrap(),
            tensor_scale,
            out_features: n,
            in_features: k,
        };
        let mw = QuantizedTensor::NvFp4 {
            qdata: mtl
                .from_host_bytes(&qd, Shape::from_dims(&[n, k / 2]), DType::U8)
                .unwrap(),
            block_scales: mtl
                .from_host_bytes(&sc, Shape::from_dims(&[n, k / 16]), DType::F8E4M3)
                .unwrap(),
            tensor_scale,
            out_features: n,
            in_features: k,
        };

        for dt in [DType::F32, DType::F16, DType::BF16] {
            for m in [1usize, 4, 8, 17, 64] {
                let a_vals: Vec<f32> = (0..m * k)
                    .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
                    .collect();
                let ca = upload_f32_as(&cpu, &a_vals, &[m, k], dt);
                let ma = upload_f32_as(&mtl, &a_vals, &[m, k], dt);
                let mut co = cpu.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                let mut mo = mtl.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                cpu.quant_matmul(&ca, &cw, &mut co).unwrap();
                mtl.quant_matmul(&ma, &mw, &mut mo).unwrap();
                let diff = max_abs_diff(&cpu, &mtl, &co, &mo);
                let tol = if dt == DType::F32 {
                    1e-4
                } else if dt == DType::F16 {
                    2e-2
                } else {
                    6e-2
                };
                assert!(
                    diff < tol,
                    "NVFP4 parity mismatch dt={dt} m={m}: diff={diff}"
                );
            }
        }
    }

    #[test]
    fn parity_gptq_matmul_fast_and_gemm() {
        let cpu = CpuBackend::new();
        let mtl = MetalBackend::new(0).unwrap();

        let n = 128usize;
        let k = 128usize;
        let gs = 32usize;
        let k8 = k / 8;
        let n8 = n / 8;
        let groups = k / gs;

        let qw: Vec<u32> = (0..k8 * n)
            .map(|i| (i as u32).wrapping_mul(2246822519).wrapping_add(0x13579BDF))
            .collect();
        let qz: Vec<u32> = (0..groups * n8)
            .map(|i| (i as u32).wrapping_mul(3266489917) & 0x77777777)
            .collect();
        let sc_vals: Vec<f32> = (0..groups * n)
            .map(|i| 0.02 + ((i % 13) as f32) * 0.005)
            .collect();
        let gidx_vals: Vec<i32> = (0..k).map(|i| ((i * 7) % groups) as i32).collect();

        for dt in [DType::F16, DType::BF16] {
            let cw = QuantizedTensor::GptqInt4 {
                qweight: cpu
                    .from_host_bytes(bytemuck::cast_slice(&qw), Shape::from_dims(&[k8, n]), DType::U32)
                    .unwrap(),
                qzeros: cpu
                    .from_host_bytes(bytemuck::cast_slice(&qz), Shape::from_dims(&[groups, n8]), DType::U32)
                    .unwrap(),
                scales: upload_f32_as(&cpu, &sc_vals, &[groups, n], dt),
                g_idx: None,
                group_size: gs,
                out_features: n,
                in_features: k,
            };
            let mw = QuantizedTensor::GptqInt4 {
                qweight: mtl
                    .from_host_bytes(bytemuck::cast_slice(&qw), Shape::from_dims(&[k8, n]), DType::U32)
                    .unwrap(),
                qzeros: mtl
                    .from_host_bytes(bytemuck::cast_slice(&qz), Shape::from_dims(&[groups, n8]), DType::U32)
                    .unwrap(),
                scales: upload_f32_as(&mtl, &sc_vals, &[groups, n], dt),
                g_idx: None,
                group_size: gs,
                out_features: n,
                in_features: k,
            };

            for m in [1usize, 4, 8, 64] {
                let a_vals: Vec<f32> = (0..m * k)
                    .map(|i| ((i % 29) as f32 - 14.0) * 0.04)
                    .collect();
                let ca = upload_f32_as(&cpu, &a_vals, &[m, k], dt);
                let ma = upload_f32_as(&mtl, &a_vals, &[m, k], dt);
                let mut co = cpu.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                let mut mo = mtl.alloc_zeros(Shape::from_dims(&[m, n]), dt).unwrap();
                cpu.quant_matmul(&ca, &cw, &mut co).unwrap();
                mtl.quant_matmul(&ma, &mw, &mut mo).unwrap();
                let diff = max_abs_diff(&cpu, &mtl, &co, &mo);
                assert!(
                    diff < 5e-2,
                    "GPTQ parity mismatch dt={dt} m={m}: diff={diff}"
                );
            }

            // Also verify desc_act (g_idx = Some) with M=64 GEMM path
            let cw_gi = QuantizedTensor::GptqInt4 {
                qweight: cpu
                    .from_host_bytes(bytemuck::cast_slice(&qw), Shape::from_dims(&[k8, n]), DType::U32)
                    .unwrap(),
                qzeros: cpu
                    .from_host_bytes(bytemuck::cast_slice(&qz), Shape::from_dims(&[groups, n8]), DType::U32)
                    .unwrap(),
                scales: upload_f32_as(&cpu, &sc_vals, &[groups, n], dt),
                g_idx: Some(
                    cpu.from_host_bytes(bytemuck::cast_slice(&gidx_vals), Shape::from_dims(&[k]), DType::I32)
                        .unwrap(),
                ),
                group_size: gs,
                out_features: n,
                in_features: k,
            };
            let mw_gi = QuantizedTensor::GptqInt4 {
                qweight: mtl
                    .from_host_bytes(bytemuck::cast_slice(&qw), Shape::from_dims(&[k8, n]), DType::U32)
                    .unwrap(),
                qzeros: mtl
                    .from_host_bytes(bytemuck::cast_slice(&qz), Shape::from_dims(&[groups, n8]), DType::U32)
                    .unwrap(),
                scales: upload_f32_as(&mtl, &sc_vals, &[groups, n], dt),
                g_idx: Some(
                    mtl.from_host_bytes(bytemuck::cast_slice(&gidx_vals), Shape::from_dims(&[k]), DType::I32)
                        .unwrap(),
                ),
                group_size: gs,
                out_features: n,
                in_features: k,
            };
            let a_vals: Vec<f32> = (0..64 * k).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
            let ca = upload_f32_as(&cpu, &a_vals, &[64, k], dt);
            let ma = upload_f32_as(&mtl, &a_vals, &[64, k], dt);
            let mut co = cpu.alloc_zeros(Shape::from_dims(&[64, n]), dt).unwrap();
            let mut mo = mtl.alloc_zeros(Shape::from_dims(&[64, n]), dt).unwrap();
            cpu.quant_matmul(&ca, &cw_gi, &mut co).unwrap();
            mtl.quant_matmul(&ma, &mw_gi, &mut mo).unwrap();
            let diff = max_abs_diff(&cpu, &mtl, &co, &mo);
            assert!(diff < 5e-2, "GPTQ desc_act M=64 dt={dt} diff={diff}");
        }
    }

    #[test]
    fn parity_prefill_flash_mma() {
        let cpu = CpuBackend::new();
        let mtl = MetalBackend::new(0).unwrap();

        let num_q_heads = 4usize;
        let num_kv_heads = 2usize;
        let block_size = 16usize;
        let num_blocks = 12usize;
        // Seq 0: prefix 16 + query 40 = 56 tokens (4 blocks: 0..4)
        // Seq 1: prefix 8 + query 24 = 32 tokens (2 blocks: 4..6)
        let q0_len = 40usize;
        let q1_len = 24usize;
        let total_q = q0_len + q1_len; // 64 (>= 16 triggers MMA prefill)
        let qs = [0i32, q0_len as i32, total_q as i32];
        let sl = [56i32, 32];
        let bt = [
            0i32, 1, 2, 3,
            4, 5, 0, 0,
        ];
        let mut slots = Vec::with_capacity(56 + 32);
        for p in 0..56usize {
            slots.push((bt[p / block_size] as usize * block_size + (p % block_size)) as i32);
        }
        for p in 0..32usize {
            slots.push((bt[4 + p / block_size] as usize * block_size + (p % block_size)) as i32);
        }

        for head_dim in [64usize, 128] {
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            for kv_dt in [DType::BF16, DType::F16] {
                let n_kv_tok = 56 + 32;
                let k_data: Vec<f32> = (0..n_kv_tok * num_kv_heads * head_dim)
                    .map(|i| ((i % 37) as f32 - 18.0) * 0.04)
                    .collect();
                let v_data: Vec<f32> = (0..n_kv_tok * num_kv_heads * head_dim)
                    .map(|i| ((i % 31) as f32 - 15.0) * 0.04)
                    .collect();
                let q_data: Vec<f32> = (0..total_q * num_q_heads * head_dim)
                    .map(|i| ((i % 41) as f32 - 20.0) * 0.04)
                    .collect();

                let mut c_kc = cpu
                    .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), kv_dt)
                    .unwrap();
                let mut c_vc = cpu
                    .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), kv_dt)
                    .unwrap();
                let ck = upload_f32_as(&cpu, &k_data, &[n_kv_tok, num_kv_heads, head_dim], kv_dt);
                let cv = upload_f32_as(&cpu, &v_data, &[n_kv_tok, num_kv_heads, head_dim], kv_dt);
                let c_sl_map = cpu
                    .from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[n_kv_tok]), DType::I32)
                    .unwrap();
                cpu.reshape_and_cache(&ck, &cv, &mut c_kc, &mut c_vc, &c_sl_map, None)
                    .unwrap();

                let cq = upload_f32_as(&cpu, &q_data, &[total_q, num_q_heads, head_dim], kv_dt);
                let c_bt = cpu
                    .from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[2, 4]), DType::I32)
                    .unwrap();
                let c_qs = cpu
                    .from_host_bytes(bytemuck::cast_slice(&qs), Shape::from_dims(&[3]), DType::I32)
                    .unwrap();
                let c_sl = cpu
                    .from_host_bytes(bytemuck::cast_slice(&sl), Shape::from_dims(&[2]), DType::I32)
                    .unwrap();
                let mut c_out = cpu
                    .alloc_zeros(Shape::from_dims(&[total_q, num_q_heads, head_dim]), kv_dt)
                    .unwrap();
                cpu.paged_attention_prefill(
                    &cq,
                    &c_kc,
                    &c_vc,
                    &c_bt,
                    &c_qs,
                    &c_sl,
                    scale,
                    Some(32),
                    Some(25.0),
                    None,
                    &mut c_out,
                )
                .unwrap();

                mtl.begin_step().unwrap();
                let mut m_kc = mtl
                    .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), kv_dt)
                    .unwrap();
                let mut m_vc = mtl
                    .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), kv_dt)
                    .unwrap();
                let mk = upload_f32_as(&mtl, &k_data, &[n_kv_tok, num_kv_heads, head_dim], kv_dt);
                let mv = upload_f32_as(&mtl, &v_data, &[n_kv_tok, num_kv_heads, head_dim], kv_dt);
                let m_sl_map = mtl
                    .from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[n_kv_tok]), DType::I32)
                    .unwrap();
                mtl.reshape_and_cache(&mk, &mv, &mut m_kc, &mut m_vc, &m_sl_map, None)
                    .unwrap();

                let mq = upload_f32_as(&mtl, &q_data, &[total_q, num_q_heads, head_dim], kv_dt);
                let m_bt = mtl
                    .from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[2, 4]), DType::I32)
                    .unwrap();
                let m_qs = mtl
                    .from_host_bytes(bytemuck::cast_slice(&qs), Shape::from_dims(&[3]), DType::I32)
                    .unwrap();
                let m_sl = mtl
                    .from_host_bytes(bytemuck::cast_slice(&sl), Shape::from_dims(&[2]), DType::I32)
                    .unwrap();
                let mut m_out = mtl
                    .alloc_zeros(Shape::from_dims(&[total_q, num_q_heads, head_dim]), kv_dt)
                    .unwrap();
                mtl.paged_attention_prefill(
                    &mq,
                    &m_kc,
                    &m_vc,
                    &m_bt,
                    &m_qs,
                    &m_sl,
                    scale,
                    Some(32),
                    Some(25.0),
                    None,
                    &mut m_out,
                )
                .unwrap();
                mtl.end_step_and_sync().unwrap();

                let diff = max_abs_diff(&cpu, &mtl, &c_out, &m_out);
                assert!(
                    diff < 3e-2,
                    "prefill_flash_mma mismatch hd={head_dim} dt={kv_dt}: diff={diff}"
                );
            }
        }
    }

    #[test]
    fn parity_fused_qkv_norm_rope_cache() {
        let cpu = CpuBackend::new();
        let mtl = MetalBackend::new(0).unwrap();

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
            // CPU unfused reference + CPU fused vs Metal fused
            let c_qkv = upload_f32_as(&cpu, &qkv_vals, &[t, total_dim], dt);
            let c_qn = upload_f32_as(&cpu, &qn_vals, &[head_dim], dt);
            let c_kn = upload_f32_as(&cpu, &kn_vals, &[head_dim], dt);
            let c_pos = cpu
                .from_host_bytes(bytemuck::cast_slice(&pos_vals), Shape::from_dims(&[t]), DType::I32)
                .unwrap();
            let c_slot = cpu
                .from_host_bytes(bytemuck::cast_slice(&slot_vals), Shape::from_dims(&[t]), DType::I32)
                .unwrap();

            // 1) CPU reference pipeline
            let mut ref_q = cpu.alloc_zeros(Shape::from_dims(&[t, q_dim]), dt).unwrap();
            let mut ref_k = cpu.alloc_zeros(Shape::from_dims(&[t, kv_dim]), dt).unwrap();
            let mut ref_v = cpu.alloc_zeros(Shape::from_dims(&[t, kv_dim]), dt).unwrap();
            cpu.split_qkv(&c_qkv, q_dim, kv_dim, kv_dim, &mut ref_q, &mut ref_k, &mut ref_v).unwrap();
            let mut ref_q3 = ref_q.view_reshape(&[t, num_q_heads, head_dim]).unwrap();
            let mut ref_k3 = ref_k.view_reshape(&[t, num_kv_heads, head_dim]).unwrap();
            let ref_v3 = ref_v.view_reshape(&[t, num_kv_heads, head_dim]).unwrap();
            cpu.qk_norm_rope(&mut ref_q3, &mut ref_k3, Some(&c_qn), Some(&c_kn), &c_pos, &rope, 1e-6).unwrap();
            // Manual temperature tuning on ref_q3
            let rb = cpu.copy_to_host(&ref_q3).unwrap();
            let mut scaled = vec![0u8; rb.len()];
            for ti in 0..t {
                let p = pos_vals[ti] as f32;
                let mult = 1.0 + 0.1f32 * (((p + 1.0) / 256.0f32).floor().max(1.0)).ln().max(0.0);
                for elem in 0..q_dim {
                    let idx = ti * q_dim + elem;
                    rinfer_core::write_f32_elem(&mut scaled, idx, dt, rinfer_core::read_f32_elem(&rb, idx, dt) * mult);
                }
            }
            ref_q3 = cpu.from_host_bytes(&scaled, Shape::from_dims(&[t, num_q_heads, head_dim]), dt).unwrap();
            let mut ref_kc = cpu
                .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F8E4M3)
                .unwrap();
            let mut ref_vc = cpu
                .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F8E4M3)
                .unwrap();
            cpu.reshape_and_cache(&ref_k3, &ref_v3, &mut ref_kc, &mut ref_vc, &c_slot, kv_scale).unwrap();

            // 2) CPU fused
            let mut cf_q = cpu.alloc_zeros(Shape::from_dims(&[t, num_q_heads, head_dim]), dt).unwrap();
            let mut cf_kc = cpu
                .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F8E4M3)
                .unwrap();
            let mut cf_vc = cpu
                .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F8E4M3)
                .unwrap();
            cpu.fused_qkv_norm_rope_cache(
                &c_qkv,
                Some(&c_qn),
                Some(&c_kn),
                &c_pos,
                &c_slot,
                &rope,
                1e-6,
                temp_tuning,
                kv_scale,
                num_q_heads,
                num_kv_heads,
                head_dim,
                &mut cf_q,
                &mut cf_kc,
                &mut cf_vc,
            )
            .unwrap();

            // 3) Metal fused
            let m_qkv = upload_f32_as(&mtl, &qkv_vals, &[t, total_dim], dt);
            let m_qn = upload_f32_as(&mtl, &qn_vals, &[head_dim], dt);
            let m_kn = upload_f32_as(&mtl, &kn_vals, &[head_dim], dt);
            let m_pos = mtl
                .from_host_bytes(bytemuck::cast_slice(&pos_vals), Shape::from_dims(&[t]), DType::I32)
                .unwrap();
            let m_slot = mtl
                .from_host_bytes(bytemuck::cast_slice(&slot_vals), Shape::from_dims(&[t]), DType::I32)
                .unwrap();
            let mut mf_q = mtl.alloc_zeros(Shape::from_dims(&[t, num_q_heads, head_dim]), dt).unwrap();
            let mut mf_kc = mtl
                .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F8E4M3)
                .unwrap();
            let mut mf_vc = mtl
                .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F8E4M3)
                .unwrap();
            mtl.fused_qkv_norm_rope_cache(
                &m_qkv,
                Some(&m_qn),
                Some(&m_kn),
                &m_pos,
                &m_slot,
                &rope,
                1e-6,
                temp_tuning,
                kv_scale,
                num_q_heads,
                num_kv_heads,
                head_dim,
                &mut mf_q,
                &mut mf_kc,
                &mut mf_vc,
            )
            .unwrap();

            let q_tol = if dt == DType::F32 { 1e-3 } else { 2e-2 };
            let r_bytes = cpu.copy_to_host(&ref_q3).unwrap();
            let c_bytes = cpu.copy_to_host(&cf_q).unwrap();
            let q_ref_diff = (0..ref_q3.numel())
                .map(|i| (rinfer_core::read_f32_elem(&r_bytes, i, dt) - rinfer_core::read_f32_elem(&c_bytes, i, dt)).abs())
                .fold(0.0f32, f32::max);
            let q_mtl_diff = max_abs_diff(&cpu, &mtl, &cf_q, &mf_q);
            let kc_mtl_diff = max_abs_diff(&cpu, &mtl, &cf_kc, &mf_kc);
            let vc_mtl_diff = max_abs_diff(&cpu, &mtl, &cf_vc, &mf_vc);
            assert!(q_ref_diff < q_tol, "cpu fused Q diff={q_ref_diff}");
            assert!(q_mtl_diff < q_tol, "metal fused Q dt={dt} diff={q_mtl_diff}");
            assert!(kc_mtl_diff < 2e-1, "metal fused K_cache dt={dt} diff={kc_mtl_diff}");
            assert!(vc_mtl_diff < 2e-1, "metal fused V_cache dt={dt} diff={vc_mtl_diff}");
        }
    }

    #[test]
    fn parity_turboquant3_kv_attention() {
        let cpu = CpuBackend::new();
        let mtl = MetalBackend::new(0).unwrap();

        let num_q_heads = 4usize;
        let num_kv_heads = 2usize;
        let block_size = 16usize;
        let num_blocks = 4usize;
        let ctx_len = 48usize;
        let bt = [0i32, 1, 2];
        let slots: Vec<i32> = (0..ctx_len)
            .map(|p| bt[p / block_size] * block_size as i32 + (p % block_size) as i32)
            .collect();

        for head_dim in [64usize, 128] {
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let kr = rinfer_core::tq3_k_row_bytes(head_dim);
            let vr = rinfer_core::tq3_v_row_bytes(head_dim);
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
                    // Partially align query with key 5 so softmax focuses cleanly like real attention
                    let k5 = k_vals[(5 * num_kv_heads + h_kv) * head_dim + d];
                    1.2 * k5 + 0.4 * prand(i, 3)
                })
                .collect();

            // Exact FP32 reference for cosine-similarity check
            let mut ref_kc = cpu
                .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F32)
                .unwrap();
            let mut ref_vc = cpu
                .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]), DType::F32)
                .unwrap();
            let rk = upload_f32_as(&cpu, &k_vals, &[ctx_len, num_kv_heads, head_dim], DType::F32);
            let rv = upload_f32_as(&cpu, &v_vals, &[ctx_len, num_kv_heads, head_dim], DType::F32);
            let r_slots = cpu
                .from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[ctx_len]), DType::I32)
                .unwrap();
            cpu.reshape_and_cache(&rk, &rv, &mut ref_kc, &mut ref_vc, &r_slots, None)
                .unwrap();
            let rq = upload_f32_as(&cpu, &q_vals[..num_q_heads * head_dim], &[1, num_q_heads, head_dim], DType::F32);
            let rbt = cpu.from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[1, 3]), DType::I32).unwrap();
            let rcl = cpu.from_host_bytes(bytemuck::cast_slice(&[ctx_len as i32]), Shape::from_dims(&[1]), DType::I32).unwrap();
            let mut r_dec = cpu.alloc_zeros(Shape::from_dims(&[1, num_q_heads, head_dim]), DType::F32).unwrap();
            cpu.paged_attention_decode(&rq, &ref_kc, &ref_vc, &rbt, &rcl, scale, None, None, None, &mut r_dec).unwrap();
            let ref_bytes = cpu.copy_to_host(&r_dec).unwrap();
            let ref_f32: &[f32] = bytemuck::cast_slice(&ref_bytes);

            for dt in [DType::F32, DType::BF16] {
                let mut c_kc = cpu
                    .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, kr]), DType::U8)
                    .unwrap();
                let mut c_vc = cpu
                    .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, vr]), DType::U8)
                    .unwrap();
                let ck = upload_f32_as(&cpu, &k_vals, &[ctx_len, num_kv_heads, head_dim], dt);
                let cv = upload_f32_as(&cpu, &v_vals, &[ctx_len, num_kv_heads, head_dim], dt);
                cpu.reshape_and_cache_tq3(&ck, &cv, &mut c_kc, &mut c_vc, &r_slots, head_dim).unwrap();
                let cq = upload_f32_as(&cpu, &q_vals, &[ctx_len, num_q_heads, head_dim], dt);
                let cq_dec = upload_f32_as(&cpu, &q_vals[..num_q_heads * head_dim], &[1, num_q_heads, head_dim], dt);
                let c_qs = cpu.from_host_bytes(bytemuck::cast_slice(&[0i32, ctx_len as i32]), Shape::from_dims(&[2]), DType::I32).unwrap();
                let mut c_pref = cpu.alloc_zeros(Shape::from_dims(&[ctx_len, num_q_heads, head_dim]), dt).unwrap();
                let mut c_dec = cpu.alloc_zeros(Shape::from_dims(&[1, num_q_heads, head_dim]), dt).unwrap();
                cpu.paged_attention_tq3_prefill(&cq, &c_kc, &c_vc, &rbt, &c_qs, &rcl, head_dim, scale, None, None, &mut c_pref).unwrap();
                cpu.paged_attention_tq3_decode(&cq_dec, &c_kc, &c_vc, &rbt, &rcl, head_dim, scale, None, None, &mut c_dec).unwrap();

                mtl.begin_step().unwrap();
                let mut m_kc = mtl
                    .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, kr]), DType::U8)
                    .unwrap();
                let mut m_vc = mtl
                    .alloc_zeros(Shape::from_dims(&[num_blocks, num_kv_heads, block_size, vr]), DType::U8)
                    .unwrap();
                let mk = upload_f32_as(&mtl, &k_vals, &[ctx_len, num_kv_heads, head_dim], dt);
                let mv = upload_f32_as(&mtl, &v_vals, &[ctx_len, num_kv_heads, head_dim], dt);
                let m_slots = mtl.from_host_bytes(bytemuck::cast_slice(&slots), Shape::from_dims(&[ctx_len]), DType::I32).unwrap();
                mtl.reshape_and_cache_tq3(&mk, &mv, &mut m_kc, &mut m_vc, &m_slots, head_dim).unwrap();
                let mq = upload_f32_as(&mtl, &q_vals, &[ctx_len, num_q_heads, head_dim], dt);
                let mq_dec = upload_f32_as(&mtl, &q_vals[..num_q_heads * head_dim], &[1, num_q_heads, head_dim], dt);
                let mbt = mtl.from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[1, 3]), DType::I32).unwrap();
                let mcl = mtl.from_host_bytes(bytemuck::cast_slice(&[ctx_len as i32]), Shape::from_dims(&[1]), DType::I32).unwrap();
                let m_qs = mtl.from_host_bytes(bytemuck::cast_slice(&[0i32, ctx_len as i32]), Shape::from_dims(&[2]), DType::I32).unwrap();
                let mut m_pref = mtl.alloc_zeros(Shape::from_dims(&[ctx_len, num_q_heads, head_dim]), dt).unwrap();
                let mut m_dec = mtl.alloc_zeros(Shape::from_dims(&[1, num_q_heads, head_dim]), dt).unwrap();
                mtl.paged_attention_tq3_prefill(&mq, &m_kc, &m_vc, &mbt, &m_qs, &mcl, head_dim, scale, None, None, &mut m_pref).unwrap();
                mtl.paged_attention_tq3_decode(&mq_dec, &m_kc, &m_vc, &mbt, &mcl, head_dim, scale, None, None, &mut m_dec).unwrap();
                mtl.end_step_and_sync().unwrap();

                let tol = if dt == DType::F32 { 1e-3 } else { 2e-2 };
                let pref_diff = max_abs_diff(&cpu, &mtl, &c_pref, &m_pref);
                let dec_diff = max_abs_diff(&cpu, &mtl, &c_dec, &m_dec);
                assert!(pref_diff < tol, "tq3 prefill hd={head_dim} dt={dt} diff={pref_diff}");
                assert!(dec_diff < tol, "tq3 decode hd={head_dim} dt={dt} diff={dec_diff}");

                // Cosine similarity vs exact FP32 attention
                let mb = mtl.copy_to_host(&m_dec).unwrap();
                let mut dot = 0.0f64;
                let mut nr = 0.0f64;
                let mut nm = 0.0f64;
                for i in 0..num_q_heads * head_dim {
                    let a = ref_f32[i] as f64;
                    let b = rinfer_core::read_f32_elem(&mb, i, dt) as f64;
                    dot += a * b;
                    nr += a * a;
                    nm += b * b;
                }
                let cos = dot / (nr.sqrt() * nm.sqrt()).max(1e-12);
                assert!(cos > 0.96, "tq3 cosine similarity hd={head_dim} dt={dt} too low: {cos}");
            }
        }
    }

    #[test]
    fn parity_cascade_attention_decode() {
        let cpu = CpuBackend::new();
        let mtl = MetalBackend::new(0).unwrap();

        let num_seqs = 4usize;
        let num_q_heads = 4usize;
        let num_kv_heads = 2usize;
        let block_size = 16usize;
        let prefix_blocks = 4usize;
        let prefix_len = prefix_blocks * block_size; // 64
        let ctx_lens_v = [70i32, 80, 95, 112];
        let max_blks = 8usize;
        let num_blocks = 32usize;

        // Shared prefix blocks [0,1,2,3], per-seq suffix blocks distinct
        let mut bt = vec![0i32; num_seqs * max_blks];
        let mut next_blk = 4i32;
        for s in 0..num_seqs {
            for b in 0..prefix_blocks {
                bt[s * max_blks + b] = b as i32;
            }
            let needed = (ctx_lens_v[s] as usize).div_ceil(block_size);
            for b in prefix_blocks..needed {
                bt[s * max_blks + b] = next_blk;
                next_blk += 1;
            }
        }
        let shared_bt: Vec<i32> = (0..prefix_blocks as i32).collect();

        for head_dim in [64usize, 128] {
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            for dt in [DType::F32, DType::BF16] {
                let kc_vals: Vec<f32> = (0..num_blocks * num_kv_heads * block_size * head_dim)
                    .map(|i| ((i % 47) as f32 - 23.0) * 0.04)
                    .collect();
                let vc_vals: Vec<f32> = (0..num_blocks * num_kv_heads * block_size * head_dim)
                    .map(|i| ((i % 53) as f32 - 26.0) * 0.04)
                    .collect();
                let q_vals: Vec<f32> = (0..num_seqs * num_q_heads * head_dim)
                    .map(|i| ((i % 31) as f32 - 15.0) * 0.05)
                    .collect();

                // Standard CPU decode reference
                let cq = upload_f32_as(&cpu, &q_vals, &[num_seqs, num_q_heads, head_dim], dt);
                let ckc = upload_f32_as(&cpu, &kc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
                let cvc = upload_f32_as(&cpu, &vc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
                let cbt = cpu.from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[num_seqs, max_blks]), DType::I32).unwrap();
                let ccl = cpu.from_host_bytes(bytemuck::cast_slice(&ctx_lens_v), Shape::from_dims(&[num_seqs]), DType::I32).unwrap();
                let mut c_std = cpu.alloc_zeros(Shape::from_dims(&[num_seqs, num_q_heads, head_dim]), dt).unwrap();
                cpu.paged_attention_decode(&cq, &ckc, &cvc, &cbt, &ccl, scale, None, Some(20.0), None, &mut c_std).unwrap();

                // Metal Cascade Stage 1 + Stage 2
                mtl.begin_step().unwrap();
                let mq = upload_f32_as(&mtl, &q_vals, &[num_seqs, num_q_heads, head_dim], dt);
                let mkc = upload_f32_as(&mtl, &kc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
                let mvc = upload_f32_as(&mtl, &vc_vals, &[num_blocks, num_kv_heads, block_size, head_dim], dt);
                let mbt = mtl.from_host_bytes(bytemuck::cast_slice(&bt), Shape::from_dims(&[num_seqs, max_blks]), DType::I32).unwrap();
                let mcl = mtl.from_host_bytes(bytemuck::cast_slice(&ctx_lens_v), Shape::from_dims(&[num_seqs]), DType::I32).unwrap();
                let msbt = mtl.from_host_bytes(bytemuck::cast_slice(&shared_bt), Shape::from_dims(&[prefix_blocks]), DType::I32).unwrap();
                let mut p_out = mtl.alloc_zeros(Shape::from_dims(&[num_seqs, num_q_heads, head_dim]), DType::F32).unwrap();
                let mut p_lse = mtl.alloc_zeros(Shape::from_dims(&[num_seqs, num_q_heads]), DType::F32).unwrap();
                let mut m_cas = mtl.alloc_zeros(Shape::from_dims(&[num_seqs, num_q_heads, head_dim]), dt).unwrap();
                mtl.paged_attention_cascade_prefix(&mq, &mkc, &mvc, &msbt, prefix_len, scale, Some(20.0), None, &mut p_out, &mut p_lse).unwrap();
                mtl.paged_attention_cascade_suffix_merge(&mq, &mkc, &mvc, &mbt, &mcl, prefix_len, &p_out, &p_lse, scale, Some(20.0), None, &mut m_cas).unwrap();
                mtl.end_step_and_sync().unwrap();

                let diff = max_abs_diff(&cpu, &mtl, &c_std, &m_cas);
                let tol = if dt == DType::F32 { 1e-4 } else { 2e-2 };
                assert!(diff < tol, "cascade mismatch hd={head_dim} dt={dt} diff={diff}");
            }
        }
    }
}
