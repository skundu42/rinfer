use half::f16;
use rinfer_core::{
    f32_to_e4m3, Communicator, ComputeBackend, Conv2dParams, DType, LocalChannelComm,
    QuantizedTensor, RopeConfig, RopeScaling, RopeStyle, Shape, Tensor,
};
use rinfer_cpu::CpuBackend;

fn make_f32(b: &CpuBackend, data: &[f32], shape: &[usize]) -> Tensor {
    b.from_host_bytes(
        bytemuck::cast_slice(data),
        Shape::from_dims(shape),
        DType::F32,
    )
    .unwrap()
}

fn read_f32(b: &CpuBackend, t: &Tensor) -> Vec<f32> {
    let bytes = b.copy_to_host(t).unwrap();
    bytemuck::cast_slice(&bytes).to_vec()
}

#[test]
fn test_cpu_matmul_gemv_and_gemm() {
    let b = CpuBackend::new();
    // M=1 GEMV and M=8 GEMM
    for m in [1usize, 8usize] {
        let k = 32;
        let n = 16;
        let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.25 - 0.5).collect();
        let bt_data: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32) * 0.1 - 0.3).collect();
        let a = make_f32(&b, &a_data, &[m, k]);
        let bt = make_f32(&b, &bt_data, &[n, k]);
        let mut out = b.alloc_zeros(Shape::from_dims(&[m, n]), DType::F32).unwrap();
        b.matmul(&a, &bt, &mut out).unwrap();
        let got = read_f32(&b, &out);
        for mi in 0..m {
            for ni in 0..n {
                let mut ref_v = 0.0f32;
                for ki in 0..k {
                    ref_v += a_data[mi * k + ki] * bt_data[ni * k + ki];
                }
                assert!(
                    (got[mi * n + ni] - ref_v).abs() < 1e-4,
                    "m={m} ({mi},{ni}): got={} ref={ref_v}",
                    got[mi * n + ni]
                );
            }
        }
    }
}

#[test]
fn test_cpu_quant_q4_0_q8_0_awq_gptq_fp8() {
    let b = CpuBackend::new();
    let m = 2usize;
    let k = 32usize;
    let n = 8usize;
    let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.05 - 0.8).collect();
    let a = make_f32(&b, &a_data, &[m, k]);

    // 1. Q4_0: 1 block per row (18 bytes)
    let mut q4_bytes = Vec::new();
    let mut ref_w_q4 = vec![0.0f32; n * k];
    for ni in 0..n {
        let scale = f16::from_f32(0.5);
        q4_bytes.extend_from_slice(&scale.to_le_bytes());
        for l in 0..16 {
            let q0 = ((ni + l) % 15) as u8;
            let q1 = ((ni * 2 + l) % 15) as u8;
            q4_bytes.push(q0 | (q1 << 4));
            ref_w_q4[ni * k + l] = (q0 as i32 - 8) as f32 * scale.to_f32();
            ref_w_q4[ni * k + 16 + l] = (q1 as i32 - 8) as f32 * scale.to_f32();
        }
    }
    let buf_q4 = b
        .from_host_bytes(&q4_bytes, Shape::from_dims(&[q4_bytes.len()]), DType::U8)
        .unwrap();
    let w_q4 = QuantizedTensor::GgufQ4_0 {
        data: buf_q4.buffer,
        out_features: n,
        in_features: k,
    };
    let mut out_q4 = b.alloc_zeros(Shape::from_dims(&[m, n]), DType::F32).unwrap();
    b.quant_matmul(&a, &w_q4, &mut out_q4).unwrap();
    let got_q4 = read_f32(&b, &out_q4);
    for mi in 0..m {
        for ni in 0..n {
            let r: f32 = (0..k).map(|ki| a_data[mi * k + ki] * ref_w_q4[ni * k + ki]).sum();
            assert!((got_q4[mi * n + ni] - r).abs() < 1e-4);
        }
    }

    // 2. Q8_0
    let mut q8_bytes = Vec::new();
    let mut ref_w_q8 = vec![0.0f32; n * k];
    for ni in 0..n {
        let scale = f16::from_f32(0.25);
        q8_bytes.extend_from_slice(&scale.to_le_bytes());
        for l in 0..32 {
            let q = ((ni * 3 + l) % 40) as i8 - 20;
            q8_bytes.push(q as u8);
            ref_w_q8[ni * k + l] = (q as f32) * scale.to_f32();
        }
    }
    let buf_q8 = b
        .from_host_bytes(&q8_bytes, Shape::from_dims(&[q8_bytes.len()]), DType::U8)
        .unwrap();
    let w_q8 = QuantizedTensor::GgufQ8_0 {
        data: buf_q8.buffer,
        out_features: n,
        in_features: k,
    };
    let mut out_q8 = b.alloc_zeros(Shape::from_dims(&[m, n]), DType::F32).unwrap();
    b.quant_matmul(&a, &w_q8, &mut out_q8).unwrap();
    let got_q8 = read_f32(&b, &out_q8);
    for mi in 0..m {
        for ni in 0..n {
            let r: f32 = (0..k).map(|ki| a_data[mi * k + ki] * ref_w_q8[ni * k + ki]).sum();
            assert!((got_q8[mi * n + ni] - r).abs() < 1e-4);
        }
    }

    // 3. AWQ INT4: group_size=32, K=32, N=8 -> qweight [32, 1] U32, qzeros [1, 1] U32, scales [1, 8] F32
    let awq_order = [0u32, 2, 4, 6, 1, 3, 5, 7]; // nibble i stores column awq_order[i]
    let mut qw_awq = vec![0u32; k];
    let mut ref_w_awq = vec![0.0f32; n * k];
    let z_vals = [8u32; 8];
    let mut qz_word = 0u32;
    for (nib, &col) in awq_order.iter().enumerate() {
        qz_word |= (z_vals[col as usize] & 0xF) << (nib * 4);
    }
    let scales_f32: Vec<f32> = (0..n).map(|ni| 0.1 * (ni as f32 + 1.0)).collect();
    for ki in 0..k {
        let mut word = 0u32;
        for (nib, &col) in awq_order.iter().enumerate() {
            let c = col as usize;
            let q = ((ki + c * 2) % 15) as u32;
            word |= (q & 0xF) << (nib * 4);
            ref_w_awq[c * k + ki] = (q as i32 - z_vals[c] as i32) as f32 * scales_f32[c];
        }
        qw_awq[ki] = word;
    }
    let w_awq = QuantizedTensor::AwqInt4 {
        qweight: b
            .from_host_bytes(bytemuck::cast_slice(&qw_awq), Shape::from_dims(&[k, 1]), DType::U32)
            .unwrap(),
        qzeros: b
            .from_host_bytes(bytemuck::cast_slice(&[qz_word]), Shape::from_dims(&[1, 1]), DType::U32)
            .unwrap(),
        scales: make_f32(&b, &scales_f32, &[1, n]),
        group_size: 32,
        out_features: n,
        in_features: k,
    };
    let mut out_awq = b.alloc_zeros(Shape::from_dims(&[m, n]), DType::F32).unwrap();
    b.quant_matmul(&a, &w_awq, &mut out_awq).unwrap();
    let got_awq = read_f32(&b, &out_awq);
    for mi in 0..m {
        for ni in 0..n {
            let r: f32 = (0..k).map(|ki| a_data[mi * k + ki] * ref_w_awq[ni * k + ki]).sum();
            assert!((got_awq[mi * n + ni] - r).abs() < 1e-4);
        }
    }

    // 4. FP8 E4M3FN
    let mut fp8_bytes = vec![0u8; n * k];
    let mut ref_w_fp8 = vec![0.0f32; n * k];
    let scale_inv = 0.5f32;
    for ni in 0..n {
        for ki in 0..k {
            let v = ((ni + ki) % 7) as f32 - 3.0;
            fp8_bytes[ni * k + ki] = f32_to_e4m3(v);
            ref_w_fp8[ni * k + ki] = v * scale_inv;
        }
    }
    let w_fp8 = QuantizedTensor::Fp8E4M3 {
        weight: b
            .from_host_bytes(&fp8_bytes, Shape::from_dims(&[n, k]), DType::F8E4M3)
            .unwrap(),
        scale_inv: make_f32(&b, &[scale_inv], &[1]),
        block_size: [0, 0],
        out_features: n,
        in_features: k,
    };
    let mut out_fp8 = b.alloc_zeros(Shape::from_dims(&[m, n]), DType::F32).unwrap();
    b.quant_matmul(&a, &w_fp8, &mut out_fp8).unwrap();
    let got_fp8 = read_f32(&b, &out_fp8);
    for mi in 0..m {
        for ni in 0..n {
            let r: f32 = (0..k).map(|ki| a_data[mi * k + ki] * ref_w_fp8[ni * k + ki]).sum();
            assert!((got_fp8[mi * n + ni] - r).abs() < 1e-4);
        }
    }

    // 5. MXFP4 (FP4 E2M1 nibbles + E8M0 block-32 scale)
    let mut mx_blk = vec![0u8; n * (k / 2)];
    let mut mx_sc = vec![0u8; n * (k / 32)];
    let mut ref_w_mx = vec![0.0f32; n * k];
    for ni in 0..n {
        for bi in 0..(k / 32) {
            let e = 126 + ((ni + bi) % 3) as u8;
            mx_sc[ni * (k / 32) + bi] = e;
            let sc = rinfer_core::e8m0_to_f32(e);
            for l in 0..16 {
                let q0 = ((ni + l) & 0x0F) as u8;
                let q1 = ((ni * 2 + l + 3) & 0x0F) as u8;
                mx_blk[ni * (k / 2) + bi * 16 + l] = q0 | (q1 << 4);
                ref_w_mx[ni * k + bi * 32 + l * 2] = rinfer_core::FP4_E2M1_LUT[q0 as usize] * sc;
                ref_w_mx[ni * k + bi * 32 + l * 2 + 1] = rinfer_core::FP4_E2M1_LUT[q1 as usize] * sc;
            }
        }
    }
    let w_mx = QuantizedTensor::MxFp4 {
        blocks: b
            .from_host_bytes(&mx_blk, Shape::from_dims(&[n, k / 2]), DType::U8)
            .unwrap(),
        scales: b
            .from_host_bytes(&mx_sc, Shape::from_dims(&[n, k / 32]), DType::U8)
            .unwrap(),
        out_features: n,
        in_features: k,
    };
    let mut out_mx = b.alloc_zeros(Shape::from_dims(&[m, n]), DType::F32).unwrap();
    b.quant_matmul(&a, &w_mx, &mut out_mx).unwrap();
    let got_mx = read_f32(&b, &out_mx);
    for mi in 0..m {
        for ni in 0..n {
            let r: f32 = (0..k).map(|ki| a_data[mi * k + ki] * ref_w_mx[ni * k + ki]).sum();
            assert!((got_mx[mi * n + ni] - r).abs() < 1e-4);
        }
    }
}

#[test]
fn test_cpu_paged_attention_prefill_and_decode() {
    let b = CpuBackend::new();
    let num_blocks = 4usize;
    let block_size = 4usize;
    let num_q_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 8usize;

    let mut kc = b
        .alloc_zeros(
            Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]),
            DType::F32,
        )
        .unwrap();
    let mut vc = b
        .alloc_zeros(
            Shape::from_dims(&[num_blocks, num_kv_heads, block_size, head_dim]),
            DType::F32,
        )
        .unwrap();

    // Prefill 3 tokens for 1 sequence into block 2 slots [8, 9, 10]
    let t = 3usize;
    let q_data: Vec<f32> = (0..t * num_q_heads * head_dim)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.1)
        .collect();
    let k_data: Vec<f32> = (0..t * num_kv_heads * head_dim)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
        .collect();
    let v_data: Vec<f32> = (0..t * num_kv_heads * head_dim)
        .map(|i| ((i % 5) as f32) * 0.2)
        .collect();

    let q = make_f32(&b, &q_data, &[t, num_q_heads, head_dim]);
    let k = make_f32(&b, &k_data, &[t, num_kv_heads, head_dim]);
    let v = make_f32(&b, &v_data, &[t, num_kv_heads, head_dim]);
    let slots = b
        .from_host_bytes(
            bytemuck::cast_slice(&[8i32, 9, 10]),
            Shape::from_dims(&[3]),
            DType::I32,
        )
        .unwrap();
    b.reshape_and_cache(&k, &v, &mut kc, &mut vc, &slots, None)
        .unwrap();

    let block_tables = b
        .from_host_bytes(
            bytemuck::cast_slice(&[2i32, 0]),
            Shape::from_dims(&[1, 2]),
            DType::I32,
        )
        .unwrap();
    let q_starts = b
        .from_host_bytes(
            bytemuck::cast_slice(&[0i32, 3]),
            Shape::from_dims(&[2]),
            DType::I32,
        )
        .unwrap();
    let seq_lens = b
        .from_host_bytes(
            bytemuck::cast_slice(&[3i32]),
            Shape::from_dims(&[1]),
            DType::I32,
        )
        .unwrap();
    let mut prefill_out = b
        .alloc_zeros(Shape::from_dims(&[t, num_q_heads, head_dim]), DType::F32)
        .unwrap();
    let scale = 1.0 / (head_dim as f32).sqrt();
    b.paged_attention_prefill(
        &q,
        &kc,
        &vc,
        &block_tables,
        &q_starts,
        &seq_lens,
        scale,
        None,
        None,
        None,
        &mut prefill_out,
    )
    .unwrap();
    let p_out = read_f32(&b, &prefill_out);

    // Now decode with query equal to token 2 -> must match prefill_out[2]
    let q_dec = make_f32(
        &b,
        &q_data[2 * num_q_heads * head_dim..],
        &[1, num_q_heads, head_dim],
    );
    let mut dec_out = b
        .alloc_zeros(Shape::from_dims(&[1, num_q_heads, head_dim]), DType::F32)
        .unwrap();
    b.paged_attention_decode(
        &q_dec,
        &kc,
        &vc,
        &block_tables,
        &seq_lens,
        scale,
        None,
        None,
        None,
        &mut dec_out,
    )
    .unwrap();
    let d_out = read_f32(&b, &dec_out);
    let p_last = &p_out[2 * num_q_heads * head_dim..];
    for i in 0..d_out.len() {
        assert!((d_out[i] - p_last[i]).abs() < 1e-5);
    }
}

#[test]
fn test_local_channel_comm_4_ranks() {
    let comms = LocalChannelComm::new_world(4);
    let handles: Vec<_> = comms
        .into_iter()
        .enumerate()
        .map(|(r, comm)| {
            std::thread::spawn(move || {
                let b = CpuBackend::new();
                let mut t = make_f32(&b, &[r as f32 + 1.0, (r as f32 + 1.0) * 2.0], &[1, 2]);
                comm.all_reduce_sum(&b, &mut t).unwrap();
                let reduced = read_f32(&b, &t);
                assert_eq!(reduced, vec![10.0, 20.0]);

                let part = make_f32(&b, &[r as f32, r as f32 + 10.0], &[1, 2]);
                let gathered = comm.all_gather(&b, &part, 1).unwrap();
                let g = read_f32(&b, &gathered);
                assert_eq!(g, vec![0.0, 10.0, 1.0, 11.0, 2.0, 12.0, 3.0, 13.0]);
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn test_cpu_norm_rope_conv2d() {
    let b = CpuBackend::new();
    let x = make_f32(&b, &[1.0, 2.0, 3.0, 4.0], &[1, 4]);
    let w = make_f32(&b, &[1.0, 1.0, 1.0, 1.0], &[4]);
    let mut out = b.alloc_zeros(Shape::from_dims(&[1, 4]), DType::F32).unwrap();
    b.rmsnorm(&x, &w, 1e-6, 0.0, &mut out).unwrap();
    let v = read_f32(&b, &out);
    let rms = ((1.0f32 + 4.0 + 9.0 + 16.0) / 4.0 + 1e-6).sqrt();
    assert!((v[0] - 1.0 / rms).abs() < 1e-5);

    // Conv2d 1x1x3x3 with 1x1x2x2 kernel
    let inp = make_f32(&b, &[1.0; 9], &[1, 1, 3, 3]);
    let kw = make_f32(&b, &[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]);
    let mut cout = b.alloc_zeros(Shape::from_dims(&[1, 1, 2, 2]), DType::F32).unwrap();
    b.conv2d(&inp, &kw, None, Conv2dParams::default(), &mut cout).unwrap();
    assert_eq!(read_f32(&b, &cout), vec![10.0, 10.0, 10.0, 10.0]);

    // QK-Norm + RoPE smoke
    let mut q = make_f32(&b, &[1.0; 8], &[1, 1, 8]);
    let mut k = make_f32(&b, &[1.0; 8], &[1, 1, 8]);
    let pos = b
        .from_host_bytes(bytemuck::cast_slice(&[3i32]), Shape::from_dims(&[1]), DType::I32)
        .unwrap();
    let rope = RopeConfig {
        theta: 10000.0,
        rotary_dim: 8,
        style: RopeStyle::NeoX,
        scaling: RopeScaling::None,
    };
    b.qk_norm_rope(&mut q, &mut k, None, None, &pos, &rope, 1e-6)
        .unwrap();
}

#[test]
fn test_m6_tcp_communicator_collectives_and_all_to_all() {
    use rinfer_core::{Communicator, TcpCommunicator};

    let comms = TcpCommunicator::new_local_world(2).unwrap();
    let handles: Vec<_> = comms
        .into_iter()
        .enumerate()
        .map(|(r, comm)| {
            std::thread::spawn(move || {
                let b = CpuBackend::new();

                // 1. AllReduce
                let mut t = make_f32(&b, &[r as f32 + 1.0, (r as f32 + 1.0) * 10.0], &[1, 2]);
                comm.all_reduce_sum(&b, &mut t).unwrap();
                assert_eq!(read_f32(&b, &t), vec![3.0, 30.0]);

                // 2. AllGather
                let part = make_f32(&b, &[100.0 + r as f32], &[1, 1]);
                let g = comm.all_gather(&b, &part, 1).unwrap();
                assert_eq!(read_f32(&b, &g), vec![100.0, 101.0]);

                // 3. Broadcast from rank 1
                let mut bcast = make_f32(&b, &[if r == 1 { 77.0 } else { 0.0 }], &[1]);
                comm.broadcast(&b, &mut bcast, 1).unwrap();
                assert_eq!(read_f32(&b, &bcast), vec![77.0]);

                // 4. Send/Recv
                if r == 0 {
                    let s = make_f32(&b, &[42.5, 99.5], &[2]);
                    comm.send(&b, &s, 1).unwrap();
                } else {
                    let mut rv = b.alloc_zeros(Shape::from_dims(&[2]), DType::F32).unwrap();
                    comm.recv(&b, &mut rv, 0).unwrap();
                    assert_eq!(read_f32(&b, &rv), vec![42.5, 99.5]);
                }

                // 5. All-to-All: rank r sends [r*10+0, r*10+1] -> rank 0 gets [0, 10], rank 1 gets [1, 11]
                let a2a_send = make_f32(&b, &[(r * 10) as f32, (r * 10 + 1) as f32], &[2]);
                let mut a2a_recv = b.alloc_zeros(Shape::from_dims(&[2]), DType::F32).unwrap();
                comm.all_to_all(&b, &a2a_send, &mut a2a_recv).unwrap();
                assert_eq!(
                    read_f32(&b, &a2a_recv),
                    if r == 0 { vec![0.0, 10.0] } else { vec![1.0, 11.0] }
                );
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}
