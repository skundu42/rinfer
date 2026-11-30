#[cfg(target_os = "macos")]
mod metal_parity {
    use half::{bf16, f16};
    use rinfer_core::{
        f32_to_e4m3, read_f32_elem, ComputeBackend, Conv2dParams, DType, QuantizedTensor,
        RopeConfig, RopeScaling, RopeStyle, Shape, Tensor,
    };
    use rinfer_cpu::CpuBackend;
    use rinfer_metal::MetalBackend;

    fn max_abs_diff(cpu: &CpuBackend, mtl: &MetalBackend, ct: &Tensor, mt: &Tensor) -> f32 {
        let cb = cpu.copy_to_host(ct).unwrap();
        let mb = mtl.copy_to_host(mt).unwrap();
        assert_eq!(ct.numel(), mt.numel());
        let mut max_d = 0.0f32;
        for i in 0..ct.numel() {
            let cv = read_f32_elem(&cb, i, ct.dtype);
            let mv = read_f32_elem(&mb, i, mt.dtype);
            let d = (cv - mv).abs();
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
        let mtl = MetalBackend::new(0).unwrap();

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
}
