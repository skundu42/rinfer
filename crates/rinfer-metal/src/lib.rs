pub mod context;

#[cfg(target_os = "macos")]
mod backend_impl {
    use crate::context::{mtl_buf_of, set_bytes, set_tensor, MetalBuffer, MetalContext};
    use objc2_metal::{MTLComputeCommandEncoder, MTLDevice, MTLSize};
    use rinfer_core::{
        ComputeBackend, Conv2dParams, DType, DeviceBuffer, DeviceId, QuantizedTensor, Result,
        RinferError, RopeConfig, RopeScaling, RopeStyle, Shape, Tensor,
    };
    use std::sync::Arc;

    #[inline]
    fn dtype_code(dt: DType) -> Result<i32> {
        match dt {
            DType::F32 => Ok(0),
            DType::F16 => Ok(1),
            DType::BF16 => Ok(2),
            DType::F8E4M3 => Ok(3),
            DType::I32 => Ok(5),
            DType::U32 => Ok(6),
            DType::I64 => Ok(7),
            DType::U8 => Ok(4),
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GemmParams {
        m: u32,
        n: u32,
        k: u32,
        a_dtype: i32,
        b_dtype: i32,
        out_dtype: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QuantParams {
        m: u32,
        n: u32,
        k: u32,
        group_size: u32,
        block_rows: u32,
        block_cols: u32,
        scale_elems: u32,
        a_dtype: i32,
        scale_dtype: i32,
        out_dtype: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QuantEmbedParams {
        num_tokens: u32,
        hidden: u32,
        ids_dtype: i32,
        out_dtype: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ReshapeCacheParams {
        num_tokens: u32,
        num_kv_heads: u32,
        head_dim: u32,
        block_size: u32,
        kv_src_dtype: i32,
        cache_dtype: i32,
        k_inv_scale: f32,
        v_inv_scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CopyBlocksParams {
        num_pairs: u32,
        block_bytes: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PagedAttnParams {
        num_seqs: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        block_size: u32,
        max_num_blocks: u32,
        sliding_window: u32,
        scale: f32,
        logit_softcap: f32,
        k_scale: f32,
        v_scale: f32,
        q_dtype: i32,
        kv_dtype: i32,
        out_dtype: i32,
        partition_size: u32,
        max_num_partitions: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FullAttnParams {
        batch: u32,
        sq: u32,
        skv: u32,
        hq: u32,
        hkv: u32,
        head_dim: u32,
        scale: f32,
        is_causal: u32,
        q_dtype: i32,
        k_dtype: i32,
        v_dtype: i32,
        out_dtype: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct NormParams {
        rows: u32,
        hidden: u32,
        eps: f32,
        offset: f32,
        x_dtype: i32,
        r_dtype: i32,
        w_dtype: i32,
        b_dtype: i32,
        out_dtype: i32,
        has_weight: u32,
        has_bias: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GroupNormParams {
        batch: u32,
        channels: u32,
        num_groups: u32,
        hw: u32,
        eps: f32,
        x_dtype: i32,
        w_dtype: i32,
        b_dtype: i32,
        out_dtype: i32,
        has_weight: u32,
        has_bias: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AdaLnParams {
        rows: u32,
        hidden: u32,
        eps: f32,
        x_dtype: i32,
        sh_dtype: i32,
        sc_dtype: i32,
        out_dtype: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RopeParams {
        num_tokens: u32,
        num_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        theta: f32,
        eps: f32,
        style: u32,
        has_norm: u32,
        x_dtype: i32,
        norm_dtype: i32,
        pos_dtype: i32,
        scaling_kind: u32,
        factor: f32,
        low_freq_factor: f32,
        high_freq_factor: f32,
        orig_max_pos: f32,
        beta_fast: f32,
        beta_slow: f32,
        attn_factor: f32,
        sec0: u32,
        sec1: u32,
        sec2: u32,
        interleaved: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ActMulParams {
        rows: u32,
        inter: u32,
        in_dtype: i32,
        out_dtype: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct EmbedParams {
        num_tokens: u32,
        hidden: u32,
        tbl_dtype: i32,
        ids_dtype: i32,
        out_dtype: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ElemParams {
        count: u32,
        cols: u32,
        scalar: f32,
        mode: u32,
        a_dtype: i32,
        b_dtype: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Conv2dParamsGpu {
        batch: u32,
        cin: u32,
        h: u32,
        w: u32,
        cout: u32,
        kh: u32,
        kw: u32,
        oh: u32,
        ow: u32,
        stride_h: u32,
        stride_w: u32,
        pad_h: u32,
        pad_w: u32,
        dil_h: u32,
        dil_w: u32,
        groups: u32,
        has_bias: u32,
        in_dtype: i32,
        w_dtype: i32,
        b_dtype: i32,
        out_dtype: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct UpsampleParams {
        bc_total: u32,
        h: u32,
        w: u32,
        oh: u32,
        ow: u32,
        in_dtype: i32,
        out_dtype: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CopyBytesParams {
        num_bytes: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SplitQkvParams {
        t: u32,
        q_dim: u32,
        k_dim: u32,
        v_dim: u32,
        elem_bytes: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ConcatLastDimParams {
        t: u32,
        d0: u32,
        d1: u32,
        elem_bytes: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SelectRowsParams {
        num_out: u32,
        hidden: u32,
        elem_bytes: u32,
        idx_dtype: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ArgmaxRowsParams {
        rows: u32,
        cols: u32,
        logits_dtype: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ZeroBytesParams {
        num_bytes: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ScatterAddWeightedParams {
        num_rows: u32,
        hidden: u32,
        dst_rows: u32,
        src_dtype: i32,
        idx_dtype: i32,
        w_dtype: i32,
        dst_dtype: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Fp8QuantParams {
        rows: u32,
        cols: u32,
        x_dtype: i32,
        scale_dtype: i32,
    }

    fn build_rope_params(
        num_tokens: usize,
        num_heads: usize,
        head_dim: usize,
        x_dtype: DType,
        norm_dtype: Option<DType>,
        pos_dtype: DType,
        rope: &RopeConfig,
        eps: f32,
    ) -> Result<RopeParams> {
        let mut p = RopeParams {
            num_tokens: num_tokens as u32,
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rope.rotary_dim as u32,
            theta: rope.theta,
            eps,
            style: match rope.style {
                RopeStyle::NeoX => 0,
                RopeStyle::GptJ => 1,
            },
            has_norm: norm_dtype.is_some() as u32,
            x_dtype: dtype_code(x_dtype)?,
            norm_dtype: norm_dtype.map(dtype_code).transpose()?.unwrap_or(0),
            pos_dtype: dtype_code(pos_dtype)?,
            scaling_kind: 0,
            factor: 1.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            orig_max_pos: 8192.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attn_factor: 1.0,
            sec0: 16,
            sec1: 24,
            sec2: 24,
            interleaved: 0,
        };
        match &rope.scaling {
            RopeScaling::None => {}
            RopeScaling::Linear { factor } => {
                p.scaling_kind = 1;
                p.factor = *factor;
            }
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            } => {
                p.scaling_kind = 2;
                p.factor = *factor;
                p.low_freq_factor = *low_freq_factor;
                p.high_freq_factor = *high_freq_factor;
                p.orig_max_pos = *original_max_position_embeddings as f32;
            }
            RopeScaling::YaRN {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                attention_factor,
            } => {
                p.scaling_kind = 3;
                p.factor = *factor;
                p.orig_max_pos = *original_max_position_embeddings as f32;
                p.beta_fast = *beta_fast;
                p.beta_slow = *beta_slow;
                p.attn_factor = *attention_factor;
            }
            RopeScaling::MRope {
                sections,
                interleaved,
            } => {
                p.sec0 = sections[0] as u32;
                p.sec1 = sections[1] as u32;
                p.sec2 = sections[2] as u32;
                p.interleaved = *interleaved as u32;
            }
        }
        Ok(p)
    }

    fn mtl_size(x: usize, y: usize, z: usize) -> MTLSize {
        MTLSize {
            width: x,
            height: y,
            depth: z,
        }
    }

    fn read_shared_i32_slice(t: &Tensor) -> Result<Vec<i32>> {
        if !t.is_contiguous() {
            return Err(RinferError::ShapeMismatch(
                "metadata tensor must be contiguous".into(),
            ));
        }
        let (mb, off) = mtl_buf_of(t)?;
        let len = t.size_bytes();
        let bytes = unsafe { std::slice::from_raw_parts(mb.contents_ptr().add(off), len) };
        Ok(bytemuck::cast_slice(bytes).to_vec())
    }

    pub struct MetalBackend {
        ctx: Arc<MetalContext>,
    }

    impl MetalBackend {
        pub fn new(device_index: usize) -> Result<Self> {
            Ok(Self {
                ctx: Arc::new(MetalContext::new(device_index)?),
            })
        }

        fn dummy_buf(&self) -> Result<Tensor> {
            self.alloc(Shape::from_dims(&[1]), DType::U8)
        }
    }

    impl ComputeBackend for MetalBackend {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn device_id(&self) -> DeviceId {
            self.ctx.device_id
        }

        fn name(&self) -> &'static str {
            "metal (apple silicon unified memory)"
        }

        fn total_memory_bytes(&self) -> usize {
            self.ctx.device.recommendedMaxWorkingSetSize() as usize
        }

        fn free_memory_bytes(&self) -> usize {
            let total = self.total_memory_bytes();
            let used = self.ctx.device.currentAllocatedSize();
            total.saturating_sub(used)
        }

        fn begin_step(&self) -> Result<()> {
            self.ctx.begin_step()
        }

        fn end_step_and_sync(&self) -> Result<()> {
            self.ctx.end_step_and_sync()
        }

        fn alloc(&self, shape: Shape, dtype: DType) -> Result<Tensor> {
            let len_bytes = shape.numel() * dtype.size_bytes();
            let buf = MetalBuffer::alloc(
                &self.ctx.device,
                self.ctx.device_id,
                len_bytes.max(4),
                Arc::clone(&self.ctx.pool),
            )?;
            Tensor::from_buffer(DeviceBuffer::new(buf), shape, dtype)
        }

        fn alloc_zeros(&self, shape: Shape, dtype: DType) -> Result<Tensor> {
            let t = self.alloc(shape, dtype)?;
            let (mb, off) = mtl_buf_of(&t)?;
            let len = t.size_bytes();
            unsafe {
                std::ptr::write_bytes(mb.contents_ptr().add(off), 0, len);
            }
            Ok(t)
        }

        fn from_host_bytes(&self, bytes: &[u8], shape: Shape, dtype: DType) -> Result<Tensor> {
            let expected = shape.numel() * dtype.size_bytes();
            if bytes.len() != expected {
                return Err(RinferError::ShapeMismatch(format!(
                    "from_host_bytes len {} != expected {} for {} ({})",
                    bytes.len(),
                    expected,
                    shape,
                    dtype
                )));
            }
            let t = self.alloc(shape, dtype)?;
            let (mb, off) = mtl_buf_of(&t)?;
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), mb.contents_ptr().add(off), expected);
            }
            Ok(t)
        }

        unsafe fn from_mmap_slice(
            &self,
            owner: Arc<dyn std::any::Any + Send + Sync>,
            base_ptr: *const u8,
            total_len: usize,
            byte_offset: usize,
            slice_len: usize,
            min_align: usize,
            shape: Shape,
            dtype: DType,
        ) -> Result<Tensor> {
            let expected = shape.numel() * dtype.size_bytes();
            if slice_len != expected {
                return Err(RinferError::ShapeMismatch(format!(
                    "from_mmap_slice len {slice_len} != expected {expected} for {shape} ({dtype})"
                )));
            }
            if let Some(mb) = self.ctx.from_mmap_slice(
                owner,
                base_ptr,
                total_len,
                byte_offset,
                slice_len,
                min_align,
            ) {
                return Tensor::from_buffer(DeviceBuffer::new(mb), shape, dtype);
            }
            let slice = std::slice::from_raw_parts(base_ptr.add(byte_offset), slice_len);
            self.from_host_bytes(slice, shape, dtype)
        }

        fn copy_to_host(&self, tensor: &Tensor) -> Result<Vec<u8>> {
            if !tensor.is_contiguous() {
                return Err(RinferError::ShapeMismatch(
                    "copy_to_host requires contiguous tensor".into(),
                ));
            }
            self.ctx.sync_if_needed()?;
            let (mb, off) = mtl_buf_of(tensor)?;
            let len = tensor.size_bytes();
            let mut out = vec![0u8; len];
            unsafe {
                std::ptr::copy_nonoverlapping(mb.contents_ptr().add(off), out.as_mut_ptr(), len);
            }
            Ok(out)
        }

        fn copy_tensor(&self, src: &Tensor, dst: &mut Tensor) -> Result<()> {
            if src.shape != dst.shape || src.dtype != dst.dtype {
                return Err(RinferError::ShapeMismatch(
                    "copy_tensor shape/dtype mismatch".into(),
                ));
            }
            let len = src.size_bytes();
            if len == 0 {
                return Ok(());
            }
            let (sb, soff) = mtl_buf_of(src)?;
            let (db, doff) = mtl_buf_of(dst)?;
            let aligned16 = ((sb.contents_ptr() as usize + soff) & 15) == 0
                && ((db.contents_ptr() as usize + doff) & 15) == 0;
            let n_threads = if aligned16 {
                (len >> 4) + (len & 15)
            } else {
                len
            };
            let p = CopyBytesParams {
                num_bytes: len as u64,
            };
            self.ctx.dispatch(
                "copy_bytes_kernel",
                mtl_size(n_threads.div_ceil(256), 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, src, 0);
                    let _ = set_tensor(enc, dst, 1);
                    set_bytes(enc, &p, 2);
                },
            )
        }

        fn embedding_gather(&self, table: &Tensor, token_ids: &Tensor, out: &mut Tensor) -> Result<()> {
            let num_tokens = token_ids.numel();
            let hidden = table.shape.dim(1)?;
            if num_tokens == 0 {
                return Ok(());
            }
            let p = EmbedParams {
                num_tokens: num_tokens as u32,
                hidden: hidden as u32,
                tbl_dtype: dtype_code(table.dtype)?,
                ids_dtype: dtype_code(token_ids.dtype)?,
                out_dtype: dtype_code(out.dtype)?,
            };
            self.ctx.dispatch(
                "embedding_gather_kernel",
                mtl_size(hidden.div_ceil(256), num_tokens, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, table, 0);
                    let _ = set_tensor(enc, token_ids, 1);
                    let _ = set_tensor(enc, out, 2);
                    set_bytes(enc, &p, 3);
                },
            )
        }

        fn quant_embedding_gather(
            &self,
            table: &QuantizedTensor,
            token_ids: &Tensor,
            out: &mut Tensor,
        ) -> Result<()> {
            let num_tokens = token_ids.numel();
            let (_vocab, hidden) = table.dims();
            if num_tokens == 0 || hidden == 0 {
                return Ok(());
            }
            let p = QuantEmbedParams {
                num_tokens: num_tokens as u32,
                hidden: hidden as u32,
                ids_dtype: dtype_code(token_ids.dtype)?,
                out_dtype: dtype_code(out.dtype)?,
            };
            if let QuantizedTensor::AffineInt4 {
                qweight,
                scales,
                biases,
                group_size,
                ..
            } = table
            {
                let ng = hidden / *group_size;
                let qp = QuantParams {
                    m: num_tokens as u32,
                    n: _vocab as u32,
                    k: hidden as u32,
                    group_size: *group_size as u32,
                    block_rows: 0,
                    block_cols: dtype_code(biases.dtype)? as u32,
                    scale_elems: scales.numel() as u32,
                    a_dtype: 0,
                    scale_dtype: dtype_code(scales.dtype)?,
                    out_dtype: dtype_code(out.dtype)?,
                };
                return self.ctx.dispatch(
                    "quant_embedding_gather_affine4",
                    mtl_size(ng, num_tokens, 1),
                    mtl_size(32, 1, 1),
                    |enc| unsafe {
                        let _ = set_tensor(enc, qweight, 0);
                        let _ = set_tensor(enc, scales, 1);
                        let _ = set_tensor(enc, biases, 2);
                        let _ = set_tensor(enc, token_ids, 3);
                        let _ = set_tensor(enc, out, 4);
                        set_bytes(enc, &p, 5);
                        set_bytes(enc, &qp, 6);
                    },
                );
            }
            let (kname, data_buf, block_sz) = match table {
                QuantizedTensor::GgufQ4_0 { data, .. } => ("quant_embedding_gather_q4_0", data, 32usize),
                QuantizedTensor::GgufQ4K { data, .. } => ("quant_embedding_gather_q4_k", data, 256usize),
                QuantizedTensor::GgufQ6K { data, .. } => ("quant_embedding_gather_q6_k", data, 256usize),
                QuantizedTensor::GgufQ8_0 { data, .. } => ("quant_embedding_gather_q8_0", data, 32usize),
                other => {
                    return Err(RinferError::Unsupported(format!(
                        "Metal quant_embedding_gather unsupported for {:?}",
                        other.scheme()
                    )));
                }
            };
            let mb = data_buf.downcast_ref::<MetalBuffer>().ok_or_else(|| {
                RinferError::DeviceMismatch {
                    expected: "metal".into(),
                    got: data_buf.device().to_string(),
                }
            })?;
            let nb = hidden / block_sz;
            self.ctx.dispatch(
                kname,
                mtl_size(nb, num_tokens, 1),
                mtl_size(32, 1, 1),
                |enc| unsafe {
                    enc.setBuffer_offset_atIndex(Some(mb.mtl_buffer()), mb.base_offset(), 0);
                    let _ = set_tensor(enc, token_ids, 1);
                    let _ = set_tensor(enc, out, 2);
                    set_bytes(enc, &p, 3);
                },
            )
        }

        fn matmul(&self, a: &Tensor, b_t: &Tensor, out: &mut Tensor) -> Result<()> {
            let m = a.shape.dim(0)?;
            let k = a.shape.dim(1)?;
            let n = b_t.shape.dim(0)?;
            if k != b_t.shape.dim(1)? || out.shape.dim(0)? != m || out.shape.dim(1)? != n {
                return Err(RinferError::ShapeMismatch("metal::matmul mismatch".into()));
            }
            if m == 0 || n == 0 || k == 0 {
                return Ok(());
            }
            let p = GemmParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                a_dtype: dtype_code(a.dtype)?,
                b_dtype: dtype_code(b_t.dtype)?,
                out_dtype: dtype_code(out.dtype)?,
            };
            if m == 1 {
                let same_16bit = a.dtype == b_t.dtype && b_t.dtype == out.dtype && (k & 7) == 0;
                if same_16bit && a.dtype == DType::BF16 {
                    if n <= 2048 {
                        return self.ctx.dispatch(
                            "gemv_bf16_m1_smalln",
                            mtl_size(n.div_ceil(4), 1, 1),
                            mtl_size(32, 2, 1),
                            |enc| unsafe {
                                let _ = set_tensor(enc, a, 0);
                                let _ = set_tensor(enc, b_t, 1);
                                let _ = set_tensor(enc, out, 2);
                                set_bytes(enc, &p, 3);
                            },
                        );
                    } else {
                        return self.ctx.dispatch(
                            "gemv_bf16_m1_largen",
                            mtl_size(n.div_ceil(8), 1, 1),
                            mtl_size(32, 2, 1),
                            |enc| unsafe {
                                let _ = set_tensor(enc, a, 0);
                                let _ = set_tensor(enc, b_t, 1);
                                let _ = set_tensor(enc, out, 2);
                                set_bytes(enc, &p, 3);
                            },
                        );
                    }
                } else if same_16bit && a.dtype == DType::F16 {
                    if n <= 2048 {
                        return self.ctx.dispatch(
                            "gemv_f16_m1_smalln",
                            mtl_size(n.div_ceil(4), 1, 1),
                            mtl_size(32, 2, 1),
                            |enc| unsafe {
                                let _ = set_tensor(enc, a, 0);
                                let _ = set_tensor(enc, b_t, 1);
                                let _ = set_tensor(enc, out, 2);
                                set_bytes(enc, &p, 3);
                            },
                        );
                    } else {
                        return self.ctx.dispatch(
                            "gemv_f16_m1_largen",
                            mtl_size(n.div_ceil(8), 1, 1),
                            mtl_size(32, 2, 1),
                            |enc| unsafe {
                                let _ = set_tensor(enc, a, 0);
                                let _ = set_tensor(enc, b_t, 1);
                                let _ = set_tensor(enc, out, 2);
                                set_bytes(enc, &p, 3);
                            },
                        );
                    }
                }
                self.ctx.dispatch(
                    "gemv_generic",
                    mtl_size(n.div_ceil(16), 1, 1),
                    mtl_size(32, 4, 1),
                    |enc| unsafe {
                        let _ = set_tensor(enc, a, 0);
                        let _ = set_tensor(enc, b_t, 1);
                        let _ = set_tensor(enc, out, 2);
                        set_bytes(enc, &p, 3);
                    },
                )
            } else if m <= 4 {
                self.ctx.dispatch(
                    "gemv_batched_4",
                    mtl_size(n.div_ceil(4), 1, 1),
                    mtl_size(32, 4, 1),
                    |enc| unsafe {
                        let _ = set_tensor(enc, a, 0);
                        let _ = set_tensor(enc, b_t, 1);
                        let _ = set_tensor(enc, out, 2);
                        set_bytes(enc, &p, 3);
                    },
                )
            } else if m <= 8 {
                self.ctx.dispatch(
                    "gemv_batched_8",
                    mtl_size(n.div_ceil(4), 1, 1),
                    mtl_size(32, 4, 1),
                    |enc| unsafe {
                        let _ = set_tensor(enc, a, 0);
                        let _ = set_tensor(enc, b_t, 1);
                        let _ = set_tensor(enc, out, 2);
                        set_bytes(enc, &p, 3);
                    },
                )
            } else if m <= 16 {
                self.ctx.dispatch(
                    "gemv_batched_16",
                    mtl_size(n.div_ceil(4), 1, 1),
                    mtl_size(32, 4, 1),
                    |enc| unsafe {
                        let _ = set_tensor(enc, a, 0);
                        let _ = set_tensor(enc, b_t, 1);
                        let _ = set_tensor(enc, out, 2);
                        set_bytes(enc, &p, 3);
                    },
                )
            } else {
                let fast_16bit = a.dtype == b_t.dtype && b_t.dtype == out.dtype && (k & 3) == 0;
                if fast_16bit && a.dtype == DType::BF16 {
                    if m <= 48 {
                        return self.ctx.dispatch(
                            "gemm_bf16_32x64",
                            mtl_size(n.div_ceil(64), m.div_ceil(32), 1),
                            mtl_size(128, 1, 1),
                            |enc| unsafe {
                                let _ = set_tensor(enc, a, 0);
                                let _ = set_tensor(enc, b_t, 1);
                                let _ = set_tensor(enc, out, 2);
                                set_bytes(enc, &p, 3);
                            },
                        );
                    } else {
                        return self.ctx.dispatch(
                            "gemm_bf16_64x64",
                            mtl_size(n.div_ceil(64), m.div_ceil(64), 1),
                            mtl_size(128, 1, 1),
                            |enc| unsafe {
                                let _ = set_tensor(enc, a, 0);
                                let _ = set_tensor(enc, b_t, 1);
                                let _ = set_tensor(enc, out, 2);
                                set_bytes(enc, &p, 3);
                            },
                        );
                    }
                } else if fast_16bit && a.dtype == DType::F16 {
                    if m <= 48 {
                        return self.ctx.dispatch(
                            "gemm_f16_32x64",
                            mtl_size(n.div_ceil(64), m.div_ceil(32), 1),
                            mtl_size(128, 1, 1),
                            |enc| unsafe {
                                let _ = set_tensor(enc, a, 0);
                                let _ = set_tensor(enc, b_t, 1);
                                let _ = set_tensor(enc, out, 2);
                                set_bytes(enc, &p, 3);
                            },
                        );
                    } else {
                        return self.ctx.dispatch(
                            "gemm_f16_64x64",
                            mtl_size(n.div_ceil(64), m.div_ceil(64), 1),
                            mtl_size(128, 1, 1),
                            |enc| unsafe {
                                let _ = set_tensor(enc, a, 0);
                                let _ = set_tensor(enc, b_t, 1);
                                let _ = set_tensor(enc, out, 2);
                                set_bytes(enc, &p, 3);
                            },
                        );
                    }
                }
                let kernel = match (a.dtype, b_t.dtype) {
                    (DType::F32, DType::F32) => "gemm_f32_f32",
                    (DType::F16, DType::F16) => "gemm_f16_f16",
                    (DType::BF16, DType::BF16) => "gemm_bf16_bf16",
                    _ => "gemm_mixed",
                };
                self.ctx.dispatch(
                    kernel,
                    mtl_size(n.div_ceil(32), m.div_ceil(32), 1),
                    mtl_size(128, 1, 1),
                    |enc| unsafe {
                        let _ = set_tensor(enc, a, 0);
                        let _ = set_tensor(enc, b_t, 1);
                        let _ = set_tensor(enc, out, 2);
                        set_bytes(enc, &p, 3);
                    },
                )
            }
        }

        fn quant_matmul(&self, a: &Tensor, w: &QuantizedTensor, out: &mut Tensor) -> Result<()> {
            let m = a.shape.dim(0)?;
            let k = a.shape.dim(1)?;
            let (n, wk) = w.dims();
            if k != wk || out.shape.dim(0)? != m || out.shape.dim(1)? != n {
                return Err(RinferError::ShapeMismatch("quant_matmul mismatch".into()));
            }
            if m == 0 || n == 0 || k == 0 {
                return Ok(());
            }
            let grid_generic = mtl_size(n.div_ceil(4), m, 1);
            let tg_generic = mtl_size(32, 4, 1);
            let grid_gemm = mtl_size(n.div_ceil(32), m.div_ceil(32), 1);
            let tg_gemm = mtl_size(128, 1, 1);
            let same_typed_m1 =
                m == 1 && a.dtype == out.dtype && matches!(a.dtype, DType::F16 | DType::BF16 | DType::F32);

            match w {
                QuantizedTensor::GgufQ4_0 { data, .. } => {
                    let mb = data.downcast_ref::<MetalBuffer>().ok_or_else(|| {
                        RinferError::DeviceMismatch {
                            expected: "metal".into(),
                            got: data.device().to_string(),
                        }
                    })?;
                    let p = QuantParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        group_size: 32,
                        block_rows: 0,
                        block_cols: 0,
                        scale_elems: 0,
                        a_dtype: dtype_code(a.dtype)?,
                        scale_dtype: 0,
                        out_dtype: dtype_code(out.dtype)?,
                    };
                    let (kname, grid, tg) = if same_typed_m1 && (k % 32) == 0 {
                        let kn = match a.dtype {
                            DType::F16 => "quant_matmul_q4_0_m1_f16_r2",
                            DType::BF16 => "quant_matmul_q4_0_m1_bf16_r2",
                            _ => "quant_matmul_q4_0_m1_f32_r2",
                        };
                        (kn, mtl_size(n.div_ceil(4), 1, 1), mtl_size(32, 2, 1))
                    } else if m <= 8 && (k % 32) == 0 {
                        ("quant_matmul_q4_0_batched_8", mtl_size(n.div_ceil(4), 1, 1), tg_generic)
                    } else if m > 8 && (k % 32) == 0 {
                        ("quant_gemm_q4_0", grid_gemm, tg_gemm)
                    } else {
                        ("quant_matmul_q4_0", grid_generic, tg_generic)
                    };
                    self.ctx.dispatch(kname, grid, tg, |enc| unsafe {
                        let _ = set_tensor(enc, a, 0);
                        enc.setBuffer_offset_atIndex(Some(mb.mtl_buffer()), mb.base_offset(), 1);
                        let _ = set_tensor(enc, out, 2);
                        set_bytes(enc, &p, 3);
                    })
                }
                QuantizedTensor::GgufQ4K { data, .. } => {
                    let mb = data.downcast_ref::<MetalBuffer>().ok_or_else(|| {
                        RinferError::DeviceMismatch {
                            expected: "metal".into(),
                            got: data.device().to_string(),
                        }
                    })?;
                    let p = QuantParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        group_size: 256,
                        block_rows: 0,
                        block_cols: 0,
                        scale_elems: 0,
                        a_dtype: dtype_code(a.dtype)?,
                        scale_dtype: 0,
                        out_dtype: dtype_code(out.dtype)?,
                    };
                    let (kname, grid, tg) = if same_typed_m1 && (k % 256) == 0 {
                        if n >= 1024 {
                            let kn = match a.dtype {
                                DType::F16 => "quant_matmul_q4_k_m1_f16_r4",
                                DType::BF16 => "quant_matmul_q4_k_m1_bf16_r4",
                                _ => "quant_matmul_q4_k_m1_f32_r4",
                            };
                            (kn, mtl_size(n.div_ceil(8), 1, 1), mtl_size(32, 2, 1))
                        } else {
                            let kn = match a.dtype {
                                DType::F16 => "quant_matmul_q4_k_m1_f16_r2",
                                DType::BF16 => "quant_matmul_q4_k_m1_bf16_r2",
                                _ => "quant_matmul_q4_k_m1_f32_r2",
                            };
                            (kn, mtl_size(n.div_ceil(4), 1, 1), mtl_size(32, 2, 1))
                        }
                    } else if m <= 4 && (k % 256) == 0 {
                        let kn = if a.dtype == DType::F16 && out.dtype == DType::F16 {
                            "quant_matmul_q4_k_b4_f16"
                        } else {
                            "quant_matmul_q4_k_batched_4"
                        };
                        (kn, mtl_size(n.div_ceil(4), 1, 1), tg_generic)
                    } else if m <= 8 && (k % 256) == 0 {
                        ("quant_matmul_q4_k_batched_8", mtl_size(n.div_ceil(4), 1, 1), tg_generic)
                    } else if m > 48 && a.dtype == DType::F16 && (k % 256) == 0 {
                        (
                            "quant_gemm_q4_k_64x64_f16",
                            mtl_size(n.div_ceil(64), m.div_ceil(64), 1),
                            tg_gemm,
                        )
                    } else if m > 8 && a.dtype == DType::F16 && (k % 256) == 0 {
                        (
                            "quant_gemm_q4_k_32x64_f16",
                            mtl_size(n.div_ceil(64), m.div_ceil(32), 1),
                            tg_gemm,
                        )
                    } else if m > 8 && (k % 256) == 0 {
                        ("quant_gemm_q4_k_f32", grid_gemm, tg_gemm)
                    } else {
                        ("quant_matmul_q4_k", grid_generic, tg_generic)
                    };
                    self.ctx.dispatch(kname, grid, tg, |enc| unsafe {
                        let _ = set_tensor(enc, a, 0);
                        enc.setBuffer_offset_atIndex(Some(mb.mtl_buffer()), mb.base_offset(), 1);
                        let _ = set_tensor(enc, out, 2);
                        set_bytes(enc, &p, 3);
                    })
                }
                QuantizedTensor::GgufQ6K { data, .. } => {
                    let mb = data.downcast_ref::<MetalBuffer>().ok_or_else(|| {
                        RinferError::DeviceMismatch {
                            expected: "metal".into(),
                            got: data.device().to_string(),
                        }
                    })?;
                    let p = QuantParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        group_size: 256,
                        block_rows: 0,
                        block_cols: 0,
                        scale_elems: 0,
                        a_dtype: dtype_code(a.dtype)?,
                        scale_dtype: 0,
                        out_dtype: dtype_code(out.dtype)?,
                    };
                    let (kname, grid, tg) = if same_typed_m1 && (k % 256) == 0 {
                        if n >= 1024 {
                            let kn = match a.dtype {
                                DType::F16 => "quant_matmul_q6_k_m1_f16_r4",
                                DType::BF16 => "quant_matmul_q6_k_m1_bf16_r4",
                                _ => "quant_matmul_q6_k_m1_f32_r4",
                            };
                            (kn, mtl_size(n.div_ceil(8), 1, 1), mtl_size(32, 2, 1))
                        } else {
                            let kn = match a.dtype {
                                DType::F16 => "quant_matmul_q6_k_m1_f16_r2",
                                DType::BF16 => "quant_matmul_q6_k_m1_bf16_r2",
                                _ => "quant_matmul_q6_k_m1_f32_r2",
                            };
                            (kn, mtl_size(n.div_ceil(4), 1, 1), mtl_size(32, 2, 1))
                        }
                    } else if m <= 4 && (k % 256) == 0 {
                        let kn = if a.dtype == DType::F16 && out.dtype == DType::F16 {
                            "quant_matmul_q6_k_b4_f16"
                        } else {
                            "quant_matmul_q6_k_batched_4"
                        };
                        (kn, mtl_size(n.div_ceil(4), 1, 1), tg_generic)
                    } else if m <= 8 && (k % 256) == 0 {
                        ("quant_matmul_q6_k_batched_8", mtl_size(n.div_ceil(4), 1, 1), tg_generic)
                    } else if m > 48 && a.dtype == DType::F16 && (k % 256) == 0 {
                        (
                            "quant_gemm_q6_k_64x64_f16",
                            mtl_size(n.div_ceil(64), m.div_ceil(64), 1),
                            tg_gemm,
                        )
                    } else if m > 8 && a.dtype == DType::F16 && (k % 256) == 0 {
                        (
                            "quant_gemm_q6_k_32x64_f16",
                            mtl_size(n.div_ceil(64), m.div_ceil(32), 1),
                            tg_gemm,
                        )
                    } else if m > 8 && (k % 256) == 0 {
                        ("quant_gemm_q6_k_f32", grid_gemm, tg_gemm)
                    } else {
                        ("quant_matmul_q6_k", grid_generic, tg_generic)
                    };
                    self.ctx.dispatch(kname, grid, tg, |enc| unsafe {
                        let _ = set_tensor(enc, a, 0);
                        enc.setBuffer_offset_atIndex(Some(mb.mtl_buffer()), mb.base_offset(), 1);
                        let _ = set_tensor(enc, out, 2);
                        set_bytes(enc, &p, 3);
                    })
                }
                QuantizedTensor::GgufQ8_0 { data, .. } => {
                    let mb = data.downcast_ref::<MetalBuffer>().ok_or_else(|| {
                        RinferError::DeviceMismatch {
                            expected: "metal".into(),
                            got: data.device().to_string(),
                        }
                    })?;
                    let p = QuantParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        group_size: 32,
                        block_rows: 0,
                        block_cols: 0,
                        scale_elems: 0,
                        a_dtype: dtype_code(a.dtype)?,
                        scale_dtype: 0,
                        out_dtype: dtype_code(out.dtype)?,
                    };
                    let (kname, grid, tg) = if same_typed_m1 && (k % 32) == 0 {
                        let kn = match a.dtype {
                            DType::F16 => "quant_matmul_q8_0_m1_f16_r2",
                            DType::BF16 => "quant_matmul_q8_0_m1_bf16_r2",
                            _ => "quant_matmul_q8_0_m1_f32_r2",
                        };
                        (kn, mtl_size(n.div_ceil(4), 1, 1), mtl_size(32, 2, 1))
                    } else if m <= 8 && (k % 32) == 0 {
                        ("quant_matmul_q8_0_batched_8", mtl_size(n.div_ceil(4), 1, 1), tg_generic)
                    } else if m > 8 && (k % 32) == 0 {
                        ("quant_gemm_q8_0", grid_gemm, tg_gemm)
                    } else {
                        ("quant_matmul_q8_0", grid_generic, tg_generic)
                    };
                    self.ctx.dispatch(kname, grid, tg, |enc| unsafe {
                        let _ = set_tensor(enc, a, 0);
                        enc.setBuffer_offset_atIndex(Some(mb.mtl_buffer()), mb.base_offset(), 1);
                        let _ = set_tensor(enc, out, 2);
                        set_bytes(enc, &p, 3);
                    })
                }
                QuantizedTensor::AwqInt4 {
                    qweight,
                    qzeros,
                    scales,
                    group_size,
                    ..
                } => {
                    let p = QuantParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        group_size: *group_size as u32,
                        block_rows: 0,
                        block_cols: 0,
                        scale_elems: scales.numel() as u32,
                        a_dtype: dtype_code(a.dtype)?,
                        scale_dtype: dtype_code(scales.dtype)?,
                        out_dtype: dtype_code(out.dtype)?,
                    };
                    let gs_ok = *group_size > 0 && (k % *group_size) == 0 && (n % 8) == 0;
                    let (kname, grid, tg) = if m == 1 && gs_ok {
                        ("quant_matmul_awq_m1", mtl_size((n / 8).div_ceil(16), 1, 1), mtl_size(16, 8, 1))
                    } else if m <= 4 && gs_ok {
                        ("quant_matmul_awq_batched_4", mtl_size((n / 8).div_ceil(16), 1, 1), mtl_size(16, 8, 1))
                    } else if m <= 8 && gs_ok {
                        ("quant_matmul_awq_batched_8", mtl_size((n / 8).div_ceil(16), 1, 1), mtl_size(16, 8, 1))
                    } else if m > 8 && (n % 8) == 0 && *group_size > 0 {
                        let kn = if a.dtype == DType::F16 {
                            "quant_gemm_awq_f16"
                        } else {
                            "quant_gemm_awq_f32"
                        };
                        (kn, grid_gemm, tg_gemm)
                    } else {
                        ("quant_matmul_awq", grid_generic, tg_generic)
                    };
                    self.ctx.dispatch(kname, grid, tg, |enc| unsafe {
                        let _ = set_tensor(enc, a, 0);
                        let _ = set_tensor(enc, qweight, 1);
                        let _ = set_tensor(enc, qzeros, 2);
                        let _ = set_tensor(enc, scales, 3);
                        let _ = set_tensor(enc, out, 4);
                        set_bytes(enc, &p, 5);
                    })
                }
                QuantizedTensor::GptqInt4 {
                    qweight,
                    qzeros,
                    scales,
                    g_idx,
                    group_size,
                    ..
                } => {
                    let dummy = self.dummy_buf()?;
                    let gi = g_idx.as_ref().unwrap_or(&dummy);
                    let p = QuantParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        group_size: *group_size as u32,
                        block_rows: g_idx.is_some() as u32,
                        block_cols: 0,
                        scale_elems: scales.numel() as u32,
                        a_dtype: dtype_code(a.dtype)?,
                        scale_dtype: dtype_code(scales.dtype)?,
                        out_dtype: dtype_code(out.dtype)?,
                    };
                    self.ctx.dispatch("quant_matmul_gptq", grid_generic, tg_generic, |enc| unsafe {
                        let _ = set_tensor(enc, a, 0);
                        let _ = set_tensor(enc, qweight, 1);
                        let _ = set_tensor(enc, qzeros, 2);
                        let _ = set_tensor(enc, scales, 3);
                        let _ = set_tensor(enc, gi, 4);
                        let _ = set_tensor(enc, out, 5);
                        set_bytes(enc, &p, 6);
                    })
                }
                QuantizedTensor::Fp8E4M3 {
                    weight,
                    scale_inv,
                    block_size,
                    ..
                } => {
                    let p = QuantParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        group_size: 0,
                        block_rows: block_size[0] as u32,
                        block_cols: block_size[1] as u32,
                        scale_elems: scale_inv.numel() as u32,
                        a_dtype: dtype_code(a.dtype)?,
                        scale_dtype: dtype_code(scale_inv.dtype)?,
                        out_dtype: dtype_code(out.dtype)?,
                    };
                    let (kname, g, tg) = if m == 1 {
                        ("quant_matmul_fp8_vec1", mtl_size(n.div_ceil(16), 1, 1), tg_generic)
                    } else if m <= 4 {
                        let kn = if a.dtype == DType::F16 && out.dtype == DType::F16 && (k & 3) == 0 {
                            "quant_matmul_fp8_b4_f16"
                        } else {
                            "quant_matmul_fp8_batched_4"
                        };
                        (kn, mtl_size(n.div_ceil(4), 1, 1), tg_generic)
                    } else if m <= 8 {
                        ("quant_matmul_fp8_batched_8", mtl_size(n.div_ceil(4), 1, 1), tg_generic)
                    } else if m > 48 && a.dtype == DType::F16 {
                        (
                            "quant_gemm_fp8_64x64_f16",
                            mtl_size(n.div_ceil(64), m.div_ceil(64), 1),
                            tg_gemm,
                        )
                    } else {
                        ("quant_gemm_fp8", grid_gemm, tg_gemm)
                    };
                    self.ctx.dispatch(kname, g, tg, |enc| unsafe {
                        let _ = set_tensor(enc, a, 0);
                        let _ = set_tensor(enc, weight, 1);
                        let _ = set_tensor(enc, scale_inv, 2);
                        let _ = set_tensor(enc, out, 3);
                        set_bytes(enc, &p, 4);
                    })
                }
                QuantizedTensor::MxFp4 { blocks, scales, .. } => {
                    let p = QuantParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        group_size: 32,
                        block_rows: 0,
                        block_cols: 0,
                        scale_elems: scales.numel() as u32,
                        a_dtype: dtype_code(a.dtype)?,
                        scale_dtype: 0,
                        out_dtype: dtype_code(out.dtype)?,
                    };
                    let (kname, grid, tg) = if same_typed_m1 && (k % 32) == 0 {
                        if n > 2048 {
                            let kn = match a.dtype {
                                DType::F16 => "quant_matmul_mxfp4_m1_f16_r4",
                                DType::BF16 => "quant_matmul_mxfp4_m1_bf16_r4",
                                _ => "quant_matmul_mxfp4_m1_f32_r4",
                            };
                            (kn, mtl_size(n.div_ceil(8), 1, 1), mtl_size(32, 2, 1))
                        } else {
                            let kn = match a.dtype {
                                DType::F16 => "quant_matmul_mxfp4_m1_f16_r2",
                                DType::BF16 => "quant_matmul_mxfp4_m1_bf16_r2",
                                _ => "quant_matmul_mxfp4_m1_f32_r2",
                            };
                            (kn, mtl_size(n.div_ceil(4), 1, 1), mtl_size(32, 2, 1))
                        }
                    } else if m <= 4 && (k % 32) == 0 {
                        let kn = if a.dtype == DType::F16 && out.dtype == DType::F16 {
                            "quant_matmul_mxfp4_b4_f16"
                        } else {
                            "quant_matmul_mxfp4_batched_4"
                        };
                        (kn, mtl_size(n.div_ceil(4), 1, 1), tg_generic)
                    } else if m <= 8 && (k % 32) == 0 {
                        ("quant_matmul_mxfp4_batched_8", mtl_size(n.div_ceil(4), 1, 1), tg_generic)
                    } else if m > 48 && a.dtype == DType::F16 && (k % 32) == 0 {
                        (
                            "quant_gemm_mxfp4_64x64_f16",
                            mtl_size(n.div_ceil(64), m.div_ceil(64), 1),
                            tg_gemm,
                        )
                    } else if m > 8 && (k % 32) == 0 {
                        let kn = if a.dtype == DType::F16 {
                            "quant_gemm_mxfp4_f16"
                        } else {
                            "quant_gemm_mxfp4_f32"
                        };
                        (kn, grid_gemm, tg_gemm)
                    } else {
                        ("quant_matmul_mxfp4", grid_generic, tg_generic)
                    };
                    self.ctx.dispatch(kname, grid, tg, |enc| unsafe {
                        let _ = set_tensor(enc, a, 0);
                        let _ = set_tensor(enc, blocks, 1);
                        let _ = set_tensor(enc, scales, 2);
                        let _ = set_tensor(enc, out, 3);
                        set_bytes(enc, &p, 4);
                    })
                }
                QuantizedTensor::AffineInt4 {
                    qweight,
                    scales,
                    biases,
                    group_size,
                    ..
                } => {
                    let p = QuantParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        group_size: *group_size as u32,
                        block_rows: 0,
                        block_cols: dtype_code(biases.dtype)? as u32,
                        scale_elems: scales.numel() as u32,
                        a_dtype: dtype_code(a.dtype)?,
                        scale_dtype: dtype_code(scales.dtype)?,
                        out_dtype: dtype_code(out.dtype)?,
                    };
                    let gs_ok = *group_size >= 32 && (*group_size % 32) == 0 && (k % *group_size) == 0;
                    let (kname, grid, tg) = if same_typed_m1 && gs_ok {
                        if n >= 1024 {
                            let kn = match a.dtype {
                                DType::BF16 => "quant_matmul_affine4_m1_bf16_r4",
                                DType::F16 => "quant_matmul_affine4_m1_f16_r4",
                                _ => "quant_matmul_affine4_m1_f32_r4",
                            };
                            (kn, mtl_size(n.div_ceil(8), 1, 1), mtl_size(32, 2, 1))
                        } else {
                            let kn = match a.dtype {
                                DType::BF16 => "quant_matmul_affine4_m1_bf16_r2",
                                DType::F16 => "quant_matmul_affine4_m1_f16_r2",
                                _ => "quant_matmul_affine4_m1_f32_r2",
                            };
                            (kn, mtl_size(n.div_ceil(4), 1, 1), mtl_size(32, 2, 1))
                        }
                    } else if m <= 4 && gs_ok {
                        let kn = if a.dtype == DType::BF16 && out.dtype == DType::BF16 {
                            "quant_matmul_affine4_b4_bf16"
                        } else if a.dtype == DType::F16 && out.dtype == DType::F16 {
                            "quant_matmul_affine4_b4_f16"
                        } else {
                            "quant_matmul_affine4_batched_8"
                        };
                        (kn, mtl_size(n.div_ceil(4), 1, 1), tg_generic)
                    } else if m <= 8 && gs_ok {
                        ("quant_matmul_affine4_batched_8", mtl_size(n.div_ceil(4), 1, 1), tg_generic)
                    } else if m > 48 && a.dtype == DType::BF16 && gs_ok {
                        (
                            "quant_gemm_affine4_64x64_bf16",
                            mtl_size(n.div_ceil(64), m.div_ceil(64), 1),
                            tg_gemm,
                        )
                    } else if m > 8 && a.dtype == DType::BF16 && gs_ok {
                        (
                            "quant_gemm_affine4_32x64_bf16",
                            mtl_size(n.div_ceil(64), m.div_ceil(32), 1),
                            tg_gemm,
                        )
                    } else if m > 48 && a.dtype == DType::F16 && gs_ok {
                        (
                            "quant_gemm_affine4_64x64_f16",
                            mtl_size(n.div_ceil(64), m.div_ceil(64), 1),
                            tg_gemm,
                        )
                    } else if m > 8 && a.dtype == DType::F16 && gs_ok {
                        (
                            "quant_gemm_affine4_32x64_f16",
                            mtl_size(n.div_ceil(64), m.div_ceil(32), 1),
                            tg_gemm,
                        )
                    } else if m > 8 && gs_ok {
                        ("quant_gemm_affine4_f32", grid_gemm, tg_gemm)
                    } else {
                        ("quant_matmul_affine4", grid_generic, tg_generic)
                    };
                    self.ctx.dispatch(kname, grid, tg, |enc| unsafe {
                        let _ = set_tensor(enc, a, 0);
                        let _ = set_tensor(enc, qweight, 1);
                        let _ = set_tensor(enc, scales, 2);
                        let _ = set_tensor(enc, biases, 3);
                        let _ = set_tensor(enc, out, 4);
                        set_bytes(enc, &p, 5);
                    })
                }
            }
        }

        fn rmsnorm(
            &self,
            x: &Tensor,
            weight: &Tensor,
            eps: f32,
            offset: f32,
            out: &mut Tensor,
        ) -> Result<()> {
            let hidden = x.shape.dim(x.shape.rank() - 1)?;
            let rows = x.numel() / hidden;
            if rows == 0 {
                return Ok(());
            }
            let p = NormParams {
                rows: rows as u32,
                hidden: hidden as u32,
                eps,
                offset,
                x_dtype: dtype_code(x.dtype)?,
                r_dtype: 0,
                w_dtype: dtype_code(weight.dtype)?,
                b_dtype: 0,
                out_dtype: dtype_code(out.dtype)?,
                has_weight: 1,
                has_bias: 0,
            };
            let kname = if x.dtype == DType::F16
                && out.dtype == DType::F16
                && matches!(weight.dtype, DType::F32 | DType::F16)
                && (hidden & 3) == 0
            {
                "rmsnorm_f16_kernel"
            } else if x.dtype == DType::BF16
                && out.dtype == DType::BF16
                && matches!(weight.dtype, DType::F32 | DType::BF16)
                && (hidden & 3) == 0
            {
                "rmsnorm_bf16_kernel"
            } else {
                "rmsnorm_kernel"
            };
            self.ctx.dispatch(
                kname,
                mtl_size(rows, 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, x, 0);
                    let _ = set_tensor(enc, weight, 1);
                    let _ = set_tensor(enc, out, 2);
                    set_bytes(enc, &p, 3);
                },
            )
        }

        fn add_rmsnorm(
            &self,
            x: &mut Tensor,
            residual: &Tensor,
            weight: &Tensor,
            eps: f32,
            offset: f32,
            norm_out: &mut Tensor,
        ) -> Result<()> {
            let hidden = x.shape.dim(x.shape.rank() - 1)?;
            let rows = x.numel() / hidden;
            if rows == 0 {
                return Ok(());
            }
            let p = NormParams {
                rows: rows as u32,
                hidden: hidden as u32,
                eps,
                offset,
                x_dtype: dtype_code(x.dtype)?,
                r_dtype: dtype_code(residual.dtype)?,
                w_dtype: dtype_code(weight.dtype)?,
                b_dtype: 0,
                out_dtype: dtype_code(norm_out.dtype)?,
                has_weight: 1,
                has_bias: 0,
            };
            let kname = if x.dtype == DType::F16
                && residual.dtype == DType::F16
                && norm_out.dtype == DType::F16
                && matches!(weight.dtype, DType::F32 | DType::F16)
                && (hidden & 3) == 0
            {
                "add_rmsnorm_f16_kernel"
            } else if x.dtype == DType::BF16
                && residual.dtype == DType::BF16
                && norm_out.dtype == DType::BF16
                && matches!(weight.dtype, DType::F32 | DType::BF16)
                && (hidden & 3) == 0
            {
                "add_rmsnorm_bf16_kernel"
            } else {
                "add_rmsnorm_kernel"
            };
            self.ctx.dispatch(
                kname,
                mtl_size(rows, 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, x, 0);
                    let _ = set_tensor(enc, residual, 1);
                    let _ = set_tensor(enc, weight, 2);
                    let _ = set_tensor(enc, norm_out, 3);
                    set_bytes(enc, &p, 4);
                },
            )
        }

        fn qk_norm_rope(
            &self,
            q: &mut Tensor,
            k: &mut Tensor,
            q_norm: Option<&Tensor>,
            k_norm: Option<&Tensor>,
            positions: &Tensor,
            rope: &RopeConfig,
            eps: f32,
        ) -> Result<()> {
            let t = q.shape.dim(0)?;
            if t == 0 {
                return Ok(());
            }
            let hq = q.shape.dim(1)?;
            let d = q.shape.dim(2)?;
            let hk = k.shape.dim(1)?;
            let dummy = self.dummy_buf()?;

            let pq = build_rope_params(
                t,
                hq,
                d,
                q.dtype,
                q_norm.map(|n| n.dtype),
                positions.dtype,
                rope,
                eps,
            )?;
            self.ctx.dispatch(
                "qk_norm_rope_kernel",
                mtl_size(hq, t, 1),
                mtl_size(32, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, q, 0);
                    let _ = set_tensor(enc, q_norm.unwrap_or(&dummy), 1);
                    let _ = set_tensor(enc, positions, 2);
                    set_bytes(enc, &pq, 3);
                },
            )?;

            let pk = build_rope_params(
                t,
                hk,
                d,
                k.dtype,
                k_norm.map(|n| n.dtype),
                positions.dtype,
                rope,
                eps,
            )?;
            self.ctx.dispatch(
                "qk_norm_rope_kernel",
                mtl_size(hk, t, 1),
                mtl_size(32, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, k, 0);
                    let _ = set_tensor(enc, k_norm.unwrap_or(&dummy), 1);
                    let _ = set_tensor(enc, positions, 2);
                    set_bytes(enc, &pk, 3);
                },
            )
        }

        fn mrope(
            &self,
            q: &mut Tensor,
            k: &mut Tensor,
            q_norm: Option<&Tensor>,
            k_norm: Option<&Tensor>,
            positions_3d: &Tensor,
            rope: &RopeConfig,
            eps: f32,
        ) -> Result<()> {
            let t = q.shape.dim(0)?;
            if t == 0 {
                return Ok(());
            }
            let hq = q.shape.dim(1)?;
            let d = q.shape.dim(2)?;
            let hk = k.shape.dim(1)?;
            let dummy = self.dummy_buf()?;

            let pq = build_rope_params(
                t,
                hq,
                d,
                q.dtype,
                q_norm.map(|n| n.dtype),
                positions_3d.dtype,
                rope,
                eps,
            )?;
            self.ctx.dispatch(
                "mrope_kernel",
                mtl_size(hq, t, 1),
                mtl_size(32, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, q, 0);
                    let _ = set_tensor(enc, q_norm.unwrap_or(&dummy), 1);
                    let _ = set_tensor(enc, positions_3d, 2);
                    set_bytes(enc, &pq, 3);
                },
            )?;

            let pk = build_rope_params(
                t,
                hk,
                d,
                k.dtype,
                k_norm.map(|n| n.dtype),
                positions_3d.dtype,
                rope,
                eps,
            )?;
            self.ctx.dispatch(
                "mrope_kernel",
                mtl_size(hk, t, 1),
                mtl_size(32, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, k, 0);
                    let _ = set_tensor(enc, k_norm.unwrap_or(&dummy), 1);
                    let _ = set_tensor(enc, positions_3d, 2);
                    set_bytes(enc, &pk, 3);
                },
            )
        }

        fn silu_mul(&self, gate_up: &Tensor, out: &mut Tensor) -> Result<()> {
            let rank = gate_up.shape.rank();
            let inter = out.shape.dim(rank - 1)?;
            let rows = out.numel() / inter;
            if rows == 0 || inter == 0 {
                return Ok(());
            }
            let p = ActMulParams {
                rows: rows as u32,
                inter: inter as u32,
                in_dtype: dtype_code(gate_up.dtype)?,
                out_dtype: dtype_code(out.dtype)?,
            };
            let work_items = if gate_up.dtype == out.dtype
                && (gate_up.dtype == DType::BF16 || gate_up.dtype == DType::F16)
                && (inter & 3) == 0
            {
                rows * (inter >> 2)
            } else {
                rows * inter
            };
            self.ctx.dispatch(
                "silu_mul_1d_kernel",
                mtl_size(work_items.div_ceil(256), 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, gate_up, 0);
                    let _ = set_tensor(enc, out, 1);
                    set_bytes(enc, &p, 2);
                },
            )
        }

        fn gelu_mul(&self, gate_up: &Tensor, out: &mut Tensor) -> Result<()> {
            let rank = gate_up.shape.rank();
            let inter = out.shape.dim(rank - 1)?;
            let rows = out.numel() / inter;
            if rows == 0 || inter == 0 {
                return Ok(());
            }
            let p = ActMulParams {
                rows: rows as u32,
                inter: inter as u32,
                in_dtype: dtype_code(gate_up.dtype)?,
                out_dtype: dtype_code(out.dtype)?,
            };
            let work_items = if gate_up.dtype == out.dtype
                && (gate_up.dtype == DType::BF16 || gate_up.dtype == DType::F16)
                && (inter & 3) == 0
            {
                rows * (inter >> 2)
            } else {
                rows * inter
            };
            self.ctx.dispatch(
                "gelu_mul_1d_kernel",
                mtl_size(work_items.div_ceil(256), 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, gate_up, 0);
                    let _ = set_tensor(enc, out, 1);
                    set_bytes(enc, &p, 2);
                },
            )
        }

        fn add_inplace(&self, a: &mut Tensor, b: &Tensor) -> Result<()> {
            let n = a.numel();
            if n == 0 {
                return Ok(());
            }
            let p = ElemParams {
                count: n as u32,
                cols: 0,
                scalar: 0.0,
                mode: 0,
                a_dtype: dtype_code(a.dtype)?,
                b_dtype: dtype_code(b.dtype)?,
            };
            self.ctx.dispatch(
                "add_inplace_kernel",
                mtl_size(n.div_ceil(256), 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, a, 0);
                    let _ = set_tensor(enc, b, 1);
                    set_bytes(enc, &p, 2);
                },
            )
        }

        fn add_bias_inplace(&self, a: &mut Tensor, bias: &Tensor) -> Result<()> {
            let n = a.numel();
            let cols = a.shape.dim(a.shape.rank() - 1)?;
            if n == 0 {
                return Ok(());
            }
            let p = ElemParams {
                count: n as u32,
                cols: cols as u32,
                scalar: 0.0,
                mode: 0,
                a_dtype: dtype_code(a.dtype)?,
                b_dtype: dtype_code(bias.dtype)?,
            };
            self.ctx.dispatch(
                "add_bias_inplace_kernel",
                mtl_size(n.div_ceil(256), 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, a, 0);
                    let _ = set_tensor(enc, bias, 1);
                    set_bytes(enc, &p, 2);
                },
            )
        }

        fn scale_inplace(&self, a: &mut Tensor, scale: f32) -> Result<()> {
            let n = a.numel();
            if n == 0 {
                return Ok(());
            }
            let p = ElemParams {
                count: n as u32,
                cols: 0,
                scalar: scale,
                mode: 0,
                a_dtype: dtype_code(a.dtype)?,
                b_dtype: 0,
            };
            self.ctx.dispatch(
                "scale_inplace_kernel",
                mtl_size(n.div_ceil(256), 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, a, 0);
                    set_bytes(enc, &p, 1);
                },
            )
        }

        fn cast_dtype(&self, src: &Tensor, dst: &mut Tensor) -> Result<()> {
            let n = src.numel();
            if n == 0 {
                return Ok(());
            }
            let p = ElemParams {
                count: n as u32,
                cols: 0,
                scalar: 0.0,
                mode: 0,
                a_dtype: dtype_code(src.dtype)?,
                b_dtype: dtype_code(dst.dtype)?,
            };
            self.ctx.dispatch(
                "cast_dtype_kernel",
                mtl_size(n.div_ceil(256), 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, src, 0);
                    let _ = set_tensor(enc, dst, 1);
                    set_bytes(enc, &p, 2);
                },
            )
        }

        fn split_qkv(
            &self,
            qkv: &Tensor,
            q_dim: usize,
            k_dim: usize,
            v_dim: usize,
            q: &mut Tensor,
            k: &mut Tensor,
            v: &mut Tensor,
        ) -> Result<()> {
            let t = qkv.shape.dim(0)?;
            let total = q_dim + k_dim + v_dim;
            if t == 0 || total == 0 {
                return Ok(());
            }
            if qkv.shape.dim(1)? != total
                || q.shape.as_slice() != [t, q_dim]
                || k.shape.as_slice() != [t, k_dim]
                || (v_dim > 0 && v.shape.as_slice() != [t, v_dim])
                || q.dtype != qkv.dtype
                || k.dtype != qkv.dtype
                || (v_dim > 0 && v.dtype != qkv.dtype)
            {
                return Err(RinferError::ShapeMismatch("split_qkv mismatch".into()));
            }
            let p = SplitQkvParams {
                t: t as u32,
                q_dim: q_dim as u32,
                k_dim: k_dim as u32,
                v_dim: v_dim as u32,
                elem_bytes: qkv.dtype.size_bytes() as u32,
            };
            self.ctx.dispatch(
                "split_qkv_kernel",
                mtl_size(total.div_ceil(256), t, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, qkv, 0);
                    let _ = set_tensor(enc, q, 1);
                    let _ = set_tensor(enc, k, 2);
                    let _ = set_tensor(enc, v, 3);
                    set_bytes(enc, &p, 4);
                },
            )
        }

        fn concat_last_dim(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
            let t = a.shape.dim(0)?;
            let d0 = a.shape.dim(1)?;
            let d1 = b.shape.dim(1)?;
            let total = d0 + d1;
            if t == 0 || total == 0 {
                return Ok(());
            }
            if b.shape.dim(0)? != t
                || out.shape.as_slice() != [t, total]
                || a.dtype != b.dtype
                || out.dtype != a.dtype
            {
                return Err(RinferError::ShapeMismatch("concat_last_dim mismatch".into()));
            }
            let p = ConcatLastDimParams {
                t: t as u32,
                d0: d0 as u32,
                d1: d1 as u32,
                elem_bytes: a.dtype.size_bytes() as u32,
            };
            self.ctx.dispatch(
                "concat_last_dim_kernel",
                mtl_size(total.div_ceil(256), t, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, a, 0);
                    let _ = set_tensor(enc, b, 1);
                    let _ = set_tensor(enc, out, 2);
                    set_bytes(enc, &p, 3);
                },
            )
        }

        fn select_rows(&self, src: &Tensor, indices: &Tensor, out: &mut Tensor) -> Result<()> {
            let num_out = indices.numel();
            let hidden = src.shape.dim(1)?;
            if num_out == 0 || hidden == 0 {
                return Ok(());
            }
            if out.shape.as_slice() != [num_out, hidden] || out.dtype != src.dtype {
                return Err(RinferError::ShapeMismatch("select_rows mismatch".into()));
            }
            let p = SelectRowsParams {
                num_out: num_out as u32,
                hidden: hidden as u32,
                elem_bytes: src.dtype.size_bytes() as u32,
                idx_dtype: dtype_code(indices.dtype)?,
            };
            self.ctx.dispatch(
                "select_rows_kernel",
                mtl_size(hidden.div_ceil(256), num_out, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, src, 0);
                    let _ = set_tensor(enc, indices, 1);
                    let _ = set_tensor(enc, out, 2);
                    set_bytes(enc, &p, 3);
                },
            )
        }

        fn argmax_rows(&self, logits: &Tensor, out_ids: &mut Tensor) -> Result<()> {
            let rows = logits.shape.dim(0)?;
            let cols = logits.shape.dim(1)?;
            if rows == 0 {
                return Ok(());
            }
            if out_ids.numel() != rows || out_ids.dtype != DType::U32 {
                return Err(RinferError::ShapeMismatch("argmax_rows mismatch".into()));
            }
            if cols >= 4096 {
                let num_parts = 64usize;
                let part_vals = self.alloc(Shape::from_dims(&[rows, num_parts]), DType::F32)?;
                let part_ids = self.alloc(Shape::from_dims(&[rows, num_parts]), DType::U32)?;
                let p_part = ArgmaxRowsParams {
                    rows: rows as u32,
                    cols: cols as u32,
                    logits_dtype: dtype_code(logits.dtype)?,
                };
                self.ctx.dispatch(
                    "argmax_rows_part_kernel",
                    mtl_size(num_parts, rows, 1),
                    mtl_size(256, 1, 1),
                    |enc| unsafe {
                        let _ = set_tensor(enc, logits, 0);
                        let _ = set_tensor(enc, &part_vals, 1);
                        let _ = set_tensor(enc, &part_ids, 2);
                        set_bytes(enc, &p_part, 3);
                    },
                )?;
                let p_red = ArgmaxRowsParams {
                    rows: rows as u32,
                    cols: num_parts as u32,
                    logits_dtype: 0,
                };
                return self.ctx.dispatch(
                    "argmax_rows_reduce_kernel",
                    mtl_size(rows, 1, 1),
                    mtl_size(64, 1, 1),
                    |enc| unsafe {
                        let _ = set_tensor(enc, &part_vals, 0);
                        let _ = set_tensor(enc, &part_ids, 1);
                        let _ = set_tensor(enc, out_ids, 2);
                        set_bytes(enc, &p_red, 3);
                    },
                );
            }
            let p = ArgmaxRowsParams {
                rows: rows as u32,
                cols: cols as u32,
                logits_dtype: dtype_code(logits.dtype)?,
            };
            self.ctx.dispatch(
                "argmax_rows_kernel",
                mtl_size(rows, 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, logits, 0);
                    let _ = set_tensor(enc, out_ids, 1);
                    set_bytes(enc, &p, 2);
                },
            )
        }

        fn reshape_and_cache(
            &self,
            k: &Tensor,
            v: &Tensor,
            k_cache: &mut Tensor,
            v_cache: &mut Tensor,
            slot_mapping: &Tensor,
            kv_scale: Option<(f32, f32)>,
        ) -> Result<()> {
            let num_tokens = k.shape.dim(0)?;
            let num_kv_heads = k.shape.dim(1)?;
            let head_dim = k.shape.dim(2)?;
            let block_size = k_cache.shape.dim(2)?;
            if num_tokens == 0 {
                return Ok(());
            }
            let (k_inv, v_inv) = match kv_scale {
                Some((ks, vs)) => (1.0 / ks.max(1e-8), 1.0 / vs.max(1e-8)),
                None => (1.0, 1.0),
            };
            let p = ReshapeCacheParams {
                num_tokens: num_tokens as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                block_size: block_size as u32,
                kv_src_dtype: dtype_code(k.dtype)?,
                cache_dtype: dtype_code(k_cache.dtype)?,
                k_inv_scale: k_inv,
                v_inv_scale: v_inv,
            };
            self.ctx.dispatch(
                "reshape_and_cache",
                mtl_size(head_dim.div_ceil(16), num_kv_heads, num_tokens),
                mtl_size(16, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, k, 0);
                    let _ = set_tensor(enc, v, 1);
                    let _ = set_tensor(enc, k_cache, 2);
                    let _ = set_tensor(enc, v_cache, 3);
                    let _ = set_tensor(enc, slot_mapping, 4);
                    set_bytes(enc, &p, 5);
                },
            )
        }

        fn paged_attention_decode(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            block_tables: &Tensor,
            context_lens: &Tensor,
            scale: f32,
            sliding_window: Option<usize>,
            logit_softcap: Option<f32>,
            kv_scale: Option<(f32, f32)>,
            out: &mut Tensor,
        ) -> Result<()> {
            let num_seqs = q.shape.dim(0)?;
            let num_q_heads = q.shape.dim(1)?;
            let head_dim = q.shape.dim(2)?;
            let num_kv_heads = k_cache.shape.dim(1)?;
            let block_size = k_cache.shape.dim(2)?;
            let max_num_blocks = block_tables.shape.dim(1)?;
            if num_seqs == 0 {
                return Ok(());
            }

            // Read CPU-written context_lens directly from StorageModeShared without breaking command batching.
            let ctx_lens_slice = read_shared_i32_slice(context_lens)?;
            let max_ctx = ctx_lens_slice.iter().copied().max().unwrap_or(0).max(0) as usize;
            let (ks, vs) = kv_scale.unwrap_or((1.0, 1.0));

            let fast_4sg = max_ctx <= 512
                && max_ctx >= 16
                && num_seqs <= 8
                && (k_cache.dtype == DType::BF16 || k_cache.dtype == DType::F16)
                && head_dim <= 128
                && (head_dim & 3) == 0;
            if fast_4sg {
                let p = PagedAttnParams {
                    num_seqs: num_seqs as u32,
                    num_q_heads: num_q_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    block_size: block_size as u32,
                    max_num_blocks: max_num_blocks as u32,
                    sliding_window: sliding_window.unwrap_or(0) as u32,
                    scale,
                    logit_softcap: logit_softcap.unwrap_or(0.0),
                    k_scale: ks,
                    v_scale: vs,
                    q_dtype: dtype_code(q.dtype)?,
                    kv_dtype: dtype_code(k_cache.dtype)?,
                    out_dtype: dtype_code(out.dtype)?,
                    partition_size: max_ctx as u32,
                    max_num_partitions: 1,
                };
                return self.ctx.dispatch(
                    "paged_attention_v1_4sg",
                    mtl_size(num_q_heads, num_seqs, 1),
                    mtl_size(128, 1, 1),
                    |enc| unsafe {
                        let _ = set_tensor(enc, q, 0);
                        let _ = set_tensor(enc, k_cache, 1);
                        let _ = set_tensor(enc, v_cache, 2);
                        let _ = set_tensor(enc, block_tables, 3);
                        let _ = set_tensor(enc, context_lens, 4);
                        let _ = set_tensor(enc, out, 5);
                        set_bytes(enc, &p, 6);
                    },
                );
            }

            let partition_size = if num_seqs <= 4 { 128usize } else { 256usize };

            if max_ctx <= partition_size {
                let p = PagedAttnParams {
                    num_seqs: num_seqs as u32,
                    num_q_heads: num_q_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    block_size: block_size as u32,
                    max_num_blocks: max_num_blocks as u32,
                    sliding_window: sliding_window.unwrap_or(0) as u32,
                    scale,
                    logit_softcap: logit_softcap.unwrap_or(0.0),
                    k_scale: ks,
                    v_scale: vs,
                    q_dtype: dtype_code(q.dtype)?,
                    kv_dtype: dtype_code(k_cache.dtype)?,
                    out_dtype: dtype_code(out.dtype)?,
                    partition_size: partition_size as u32,
                    max_num_partitions: 1,
                };
                self.ctx.dispatch(
                    "paged_attention_v1",
                    mtl_size(num_q_heads, num_seqs, 1),
                    mtl_size(32, 1, 1),
                    |enc| unsafe {
                        let _ = set_tensor(enc, q, 0);
                        let _ = set_tensor(enc, k_cache, 1);
                        let _ = set_tensor(enc, v_cache, 2);
                        let _ = set_tensor(enc, block_tables, 3);
                        let _ = set_tensor(enc, context_lens, 4);
                        let _ = set_tensor(enc, out, 5);
                        set_bytes(enc, &p, 6);
                    },
                )
            } else {
                let max_parts = max_ctx.div_ceil(partition_size);
                let tmp_out = self.alloc(
                    Shape::from_dims(&[num_seqs, num_q_heads, max_parts, head_dim]),
                    DType::F32,
                )?;
                let tmp_max = self.alloc(
                    Shape::from_dims(&[num_seqs, num_q_heads, max_parts]),
                    DType::F32,
                )?;
                let tmp_sum = self.alloc(
                    Shape::from_dims(&[num_seqs, num_q_heads, max_parts]),
                    DType::F32,
                )?;
                let p = PagedAttnParams {
                    num_seqs: num_seqs as u32,
                    num_q_heads: num_q_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    block_size: block_size as u32,
                    max_num_blocks: max_num_blocks as u32,
                    sliding_window: sliding_window.unwrap_or(0) as u32,
                    scale,
                    logit_softcap: logit_softcap.unwrap_or(0.0),
                    k_scale: ks,
                    v_scale: vs,
                    q_dtype: dtype_code(q.dtype)?,
                    kv_dtype: dtype_code(k_cache.dtype)?,
                    out_dtype: dtype_code(out.dtype)?,
                    partition_size: partition_size as u32,
                    max_num_partitions: max_parts as u32,
                };
                self.ctx.dispatch(
                    "paged_attention_v2",
                    mtl_size(num_q_heads, num_seqs, max_parts),
                    mtl_size(32, 1, 1),
                    |enc| unsafe {
                        let _ = set_tensor(enc, q, 0);
                        let _ = set_tensor(enc, k_cache, 1);
                        let _ = set_tensor(enc, v_cache, 2);
                        let _ = set_tensor(enc, block_tables, 3);
                        let _ = set_tensor(enc, context_lens, 4);
                        let _ = set_tensor(enc, &tmp_out, 5);
                        let _ = set_tensor(enc, &tmp_max, 6);
                        let _ = set_tensor(enc, &tmp_sum, 7);
                        set_bytes(enc, &p, 8);
                    },
                )?;
                self.ctx.dispatch(
                    "paged_attention_v2_reduce",
                    mtl_size(num_q_heads, num_seqs, 1),
                    mtl_size(32, 1, 1),
                    |enc| unsafe {
                        let _ = set_tensor(enc, &tmp_out, 0);
                        let _ = set_tensor(enc, &tmp_max, 1);
                        let _ = set_tensor(enc, &tmp_sum, 2);
                        let _ = set_tensor(enc, context_lens, 3);
                        let _ = set_tensor(enc, out, 4);
                        set_bytes(enc, &p, 5);
                    },
                )
            }
        }

        fn paged_attention_prefill(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            block_tables: &Tensor,
            query_start_loc: &Tensor,
            seq_lens: &Tensor,
            scale: f32,
            sliding_window: Option<usize>,
            logit_softcap: Option<f32>,
            kv_scale: Option<(f32, f32)>,
            out: &mut Tensor,
        ) -> Result<()> {
            let total_q = q.shape.dim(0)?;
            if total_q == 0 {
                return Ok(());
            }
            let num_q_heads = q.shape.dim(1)?;
            let head_dim = q.shape.dim(2)?;
            let num_kv_heads = k_cache.shape.dim(1)?;
            let block_size = k_cache.shape.dim(2)?;
            let max_num_blocks = block_tables.shape.dim(1)?;

            let q_starts = read_shared_i32_slice(query_start_loc)?;
            let s_lens = read_shared_i32_slice(seq_lens)?;
            let num_seqs = s_lens.len();
            let (ks, vs) = kv_scale.unwrap_or((1.0, 1.0));

            if head_dim <= 128 && (head_dim & 3) == 0 {
                let p = PagedAttnParams {
                    num_seqs: num_seqs as u32,
                    num_q_heads: num_q_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    block_size: block_size as u32,
                    max_num_blocks: max_num_blocks as u32,
                    sliding_window: sliding_window.unwrap_or(0) as u32,
                    scale,
                    logit_softcap: logit_softcap.unwrap_or(0.0),
                    k_scale: ks,
                    v_scale: vs,
                    q_dtype: dtype_code(q.dtype)?,
                    kv_dtype: dtype_code(k_cache.dtype)?,
                    out_dtype: dtype_code(out.dtype)?,
                    partition_size: total_q as u32,
                    max_num_partitions: 1,
                };
                return self.ctx.dispatch(
                    "paged_attention_prefill_flash",
                    mtl_size(num_q_heads, total_q.div_ceil(8), 1),
                    mtl_size(256, 1, 1),
                    |enc| unsafe {
                        let _ = set_tensor(enc, q, 0);
                        let _ = set_tensor(enc, k_cache, 1);
                        let _ = set_tensor(enc, v_cache, 2);
                        let _ = set_tensor(enc, block_tables, 3);
                        let _ = set_tensor(enc, query_start_loc, 4);
                        let _ = set_tensor(enc, seq_lens, 5);
                        let _ = set_tensor(enc, out, 6);
                        set_bytes(enc, &p, 7);
                    },
                );
            }

            let mut tok_seq_pos = vec![0u32; total_q * 2];
            for seq in 0..num_seqs {
                let q0 = q_starts[seq] as usize;
                let q1 = q_starts[seq + 1] as usize;
                let q_len = q1 - q0;
                let total_ctx = s_lens[seq] as usize;
                let prefix_len = total_ctx.saturating_sub(q_len);
                for off in 0..q_len {
                    let t = q0 + off;
                    tok_seq_pos[t * 2] = seq as u32;
                    tok_seq_pos[t * 2 + 1] = (prefix_len + off) as u32;
                }
            }
            let tok_meta_t = self.from_host_bytes(
                bytemuck::cast_slice(&tok_seq_pos),
                Shape::from_dims(&[total_q, 2]),
                DType::U32,
            )?;

            let p = PagedAttnParams {
                num_seqs: num_seqs as u32,
                num_q_heads: num_q_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                block_size: block_size as u32,
                max_num_blocks: max_num_blocks as u32,
                sliding_window: sliding_window.unwrap_or(0) as u32,
                scale,
                logit_softcap: logit_softcap.unwrap_or(0.0),
                k_scale: ks,
                v_scale: vs,
                q_dtype: dtype_code(q.dtype)?,
                kv_dtype: dtype_code(k_cache.dtype)?,
                out_dtype: dtype_code(out.dtype)?,
                partition_size: 512,
                max_num_partitions: 1,
            };
            self.ctx.dispatch(
                "paged_attention_prefill",
                mtl_size(num_q_heads, total_q, 1),
                mtl_size(32, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, q, 0);
                    let _ = set_tensor(enc, k_cache, 1);
                    let _ = set_tensor(enc, v_cache, 2);
                    let _ = set_tensor(enc, block_tables, 3);
                    let _ = set_tensor(enc, &tok_meta_t, 4);
                    let _ = set_tensor(enc, out, 5);
                    set_bytes(enc, &p, 6);
                },
            )
        }

        fn copy_blocks(
            &self,
            k_caches: &mut [Tensor],
            v_caches: &mut [Tensor],
            block_pairs: &[(u32, u32)],
        ) -> Result<()> {
            if block_pairs.is_empty() {
                return Ok(());
            }
            let mut flat = Vec::with_capacity(block_pairs.len() * 2);
            for &(s, d) in block_pairs {
                flat.push(s);
                flat.push(d);
            }
            let pairs_t = self.from_host_bytes(
                bytemuck::cast_slice(&flat),
                Shape::from_dims(&[block_pairs.len(), 2]),
                DType::U32,
            )?;
            for (kc, vc) in k_caches.iter_mut().zip(v_caches.iter_mut()) {
                let num_blocks = kc.shape.dim(0)?;
                let block_bytes = (kc.numel() / num_blocks) * kc.dtype.size_bytes();
                let p = CopyBlocksParams {
                    num_pairs: block_pairs.len() as u32,
                    block_bytes: block_bytes as u32,
                };
                self.ctx.dispatch(
                    "copy_blocks",
                    mtl_size(block_bytes.div_ceil(256), block_pairs.len(), 1),
                    mtl_size(256, 1, 1),
                    |enc| unsafe {
                        let _ = set_tensor(enc, kc, 0);
                        let _ = set_tensor(enc, &pairs_t, 1);
                        set_bytes(enc, &p, 2);
                    },
                )?;
                let v_block_bytes = (vc.numel() / num_blocks) * vc.dtype.size_bytes();
                let pv = CopyBlocksParams {
                    num_pairs: block_pairs.len() as u32,
                    block_bytes: v_block_bytes as u32,
                };
                self.ctx.dispatch(
                    "copy_blocks",
                    mtl_size(v_block_bytes.div_ceil(256), block_pairs.len(), 1),
                    mtl_size(256, 1, 1),
                    |enc| unsafe {
                        let _ = set_tensor(enc, vc, 0);
                        let _ = set_tensor(enc, &pairs_t, 1);
                        set_bytes(enc, &pv, 2);
                    },
                )?;
            }
            Ok(())
        }

        fn layer_norm(
            &self,
            x: &Tensor,
            weight: Option<&Tensor>,
            bias: Option<&Tensor>,
            eps: f32,
            out: &mut Tensor,
        ) -> Result<()> {
            let hidden = x.shape.dim(x.shape.rank() - 1)?;
            let rows = x.numel() / hidden;
            if rows == 0 {
                return Ok(());
            }
            let dummy = self.dummy_buf()?;
            let p = NormParams {
                rows: rows as u32,
                hidden: hidden as u32,
                eps,
                offset: 0.0,
                x_dtype: dtype_code(x.dtype)?,
                r_dtype: 0,
                w_dtype: weight.map(|w| dtype_code(w.dtype)).transpose()?.unwrap_or(0),
                b_dtype: bias.map(|b| dtype_code(b.dtype)).transpose()?.unwrap_or(0),
                out_dtype: dtype_code(out.dtype)?,
                has_weight: weight.is_some() as u32,
                has_bias: bias.is_some() as u32,
            };
            self.ctx.dispatch(
                "layer_norm_kernel",
                mtl_size(rows, 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, x, 0);
                    let _ = set_tensor(enc, weight.unwrap_or(&dummy), 1);
                    let _ = set_tensor(enc, bias.unwrap_or(&dummy), 2);
                    let _ = set_tensor(enc, out, 3);
                    set_bytes(enc, &p, 4);
                },
            )
        }

        fn group_norm(
            &self,
            x: &Tensor,
            num_groups: usize,
            weight: Option<&Tensor>,
            bias: Option<&Tensor>,
            eps: f32,
            out: &mut Tensor,
        ) -> Result<()> {
            let b = x.shape.dim(0)?;
            let c = x.shape.dim(1)?;
            let h = x.shape.dim(2)?;
            let w = x.shape.dim(3)?;
            let dummy = self.dummy_buf()?;
            let p = GroupNormParams {
                batch: b as u32,
                channels: c as u32,
                num_groups: num_groups as u32,
                hw: (h * w) as u32,
                eps,
                x_dtype: dtype_code(x.dtype)?,
                w_dtype: weight.map(|wt| dtype_code(wt.dtype)).transpose()?.unwrap_or(0),
                b_dtype: bias.map(|bt| dtype_code(bt.dtype)).transpose()?.unwrap_or(0),
                out_dtype: dtype_code(out.dtype)?,
                has_weight: weight.is_some() as u32,
                has_bias: bias.is_some() as u32,
            };
            self.ctx.dispatch(
                "group_norm_kernel",
                mtl_size(b * num_groups, 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, x, 0);
                    let _ = set_tensor(enc, weight.unwrap_or(&dummy), 1);
                    let _ = set_tensor(enc, bias.unwrap_or(&dummy), 2);
                    let _ = set_tensor(enc, out, 3);
                    set_bytes(enc, &p, 4);
                },
            )
        }

        fn gelu_inplace(&self, x: &mut Tensor, approx_tanh: bool) -> Result<()> {
            let n = x.numel();
            if n == 0 {
                return Ok(());
            }
            let p = ElemParams {
                count: n as u32,
                cols: 0,
                scalar: 0.0,
                mode: approx_tanh as u32,
                a_dtype: dtype_code(x.dtype)?,
                b_dtype: 0,
            };
            self.ctx.dispatch(
                "gelu_inplace_kernel",
                mtl_size(n.div_ceil(256), 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, x, 0);
                    set_bytes(enc, &p, 1);
                },
            )
        }

        fn silu_inplace(&self, x: &mut Tensor) -> Result<()> {
            let n = x.numel();
            if n == 0 {
                return Ok(());
            }
            let p = ElemParams {
                count: n as u32,
                cols: 0,
                scalar: 0.0,
                mode: 0,
                a_dtype: dtype_code(x.dtype)?,
                b_dtype: 0,
            };
            self.ctx.dispatch(
                "silu_inplace_kernel",
                mtl_size(n.div_ceil(256), 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, x, 0);
                    set_bytes(enc, &p, 1);
                },
            )
        }

        fn conv2d(
            &self,
            input: &Tensor,
            weight: &Tensor,
            bias: Option<&Tensor>,
            params: Conv2dParams,
            out: &mut Tensor,
        ) -> Result<()> {
            let b = input.shape.dim(0)?;
            let cin = input.shape.dim(1)?;
            let h = input.shape.dim(2)?;
            let w = input.shape.dim(3)?;
            let cout = weight.shape.dim(0)?;
            let kh = weight.shape.dim(2)?;
            let kw = weight.shape.dim(3)?;
            let oh = out.shape.dim(2)?;
            let ow = out.shape.dim(3)?;
            let dummy = self.dummy_buf()?;
            let p = Conv2dParamsGpu {
                batch: b as u32,
                cin: cin as u32,
                h: h as u32,
                w: w as u32,
                cout: cout as u32,
                kh: kh as u32,
                kw: kw as u32,
                oh: oh as u32,
                ow: ow as u32,
                stride_h: params.stride[0] as u32,
                stride_w: params.stride[1] as u32,
                pad_h: params.padding[0] as u32,
                pad_w: params.padding[1] as u32,
                dil_h: params.dilation[0] as u32,
                dil_w: params.dilation[1] as u32,
                groups: params.groups.max(1) as u32,
                has_bias: bias.is_some() as u32,
                in_dtype: dtype_code(input.dtype)?,
                w_dtype: dtype_code(weight.dtype)?,
                b_dtype: bias.map(|bt| dtype_code(bt.dtype)).transpose()?.unwrap_or(0),
                out_dtype: dtype_code(out.dtype)?,
            };
            self.ctx.dispatch(
                "conv2d_kernel",
                mtl_size(ow.div_ceil(16), oh.div_ceil(16), b * cout),
                mtl_size(16, 16, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, input, 0);
                    let _ = set_tensor(enc, weight, 1);
                    let _ = set_tensor(enc, bias.unwrap_or(&dummy), 2);
                    let _ = set_tensor(enc, out, 3);
                    set_bytes(enc, &p, 4);
                },
            )
        }

        fn upsample_nearest_2x(&self, input: &Tensor, out: &mut Tensor) -> Result<()> {
            let b = input.shape.dim(0)?;
            let c = input.shape.dim(1)?;
            let h = input.shape.dim(2)?;
            let w = input.shape.dim(3)?;
            let oh = out.shape.dim(2)?;
            let ow = out.shape.dim(3)?;
            let p = UpsampleParams {
                bc_total: (b * c) as u32,
                h: h as u32,
                w: w as u32,
                oh: oh as u32,
                ow: ow as u32,
                in_dtype: dtype_code(input.dtype)?,
                out_dtype: dtype_code(out.dtype)?,
            };
            self.ctx.dispatch(
                "upsample_nearest_2x_kernel",
                mtl_size(ow.div_ceil(16), oh.div_ceil(16), b * c),
                mtl_size(16, 16, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, input, 0);
                    let _ = set_tensor(enc, out, 1);
                    set_bytes(enc, &p, 2);
                },
            )
        }

        fn full_attention(
            &self,
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            scale: f32,
            is_causal: bool,
            out: &mut Tensor,
        ) -> Result<()> {
            let batch = q.shape.dim(0)?;
            let sq = q.shape.dim(1)?;
            let hq = q.shape.dim(2)?;
            let d = q.shape.dim(3)?;
            let skv = k.shape.dim(1)?;
            let hkv = k.shape.dim(2)?;
            let p = FullAttnParams {
                batch: batch as u32,
                sq: sq as u32,
                skv: skv as u32,
                hq: hq as u32,
                hkv: hkv as u32,
                head_dim: d as u32,
                scale,
                is_causal: is_causal as u32,
                q_dtype: dtype_code(q.dtype)?,
                k_dtype: dtype_code(k.dtype)?,
                v_dtype: dtype_code(v.dtype)?,
                out_dtype: dtype_code(out.dtype)?,
            };
            self.ctx.dispatch(
                "full_attention",
                mtl_size(hq, sq, batch),
                mtl_size(32, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, q, 0);
                    let _ = set_tensor(enc, k, 1);
                    let _ = set_tensor(enc, v, 2);
                    let _ = set_tensor(enc, out, 3);
                    set_bytes(enc, &p, 4);
                },
            )
        }

        fn ada_ln_zero(
            &self,
            x: &Tensor,
            shift: &Tensor,
            scale: &Tensor,
            eps: f32,
            out: &mut Tensor,
        ) -> Result<()> {
            let hidden = x.shape.dim(x.shape.rank() - 1)?;
            let rows = x.numel() / hidden;
            if rows == 0 {
                return Ok(());
            }
            let p = AdaLnParams {
                rows: rows as u32,
                hidden: hidden as u32,
                eps,
                x_dtype: dtype_code(x.dtype)?,
                sh_dtype: dtype_code(shift.dtype)?,
                sc_dtype: dtype_code(scale.dtype)?,
                out_dtype: dtype_code(out.dtype)?,
            };
            self.ctx.dispatch(
                "ada_ln_zero_kernel",
                mtl_size(rows, 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, x, 0);
                    let _ = set_tensor(enc, shift, 1);
                    let _ = set_tensor(enc, scale, 2);
                    let _ = set_tensor(enc, out, 3);
                    set_bytes(enc, &p, 4);
                },
            )
        }

        fn write_host_bytes(&self, dst: &mut Tensor, bytes: &[u8]) -> Result<()> {
            if !dst.is_contiguous() {
                return Err(RinferError::ShapeMismatch(
                    "write_host_bytes requires contiguous tensor".into(),
                ));
            }
            let (mb, off) = mtl_buf_of(dst)?;
            if bytes.len() > dst.size_bytes() {
                return Err(RinferError::ShapeMismatch(format!(
                    "write_host_bytes len {} > dst len {}",
                    bytes.len(),
                    dst.size_bytes()
                )));
            }
            if bytes.is_empty() {
                return Ok(());
            }
            self.ctx.sync_if_needed()?;
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), mb.contents_ptr().add(off), bytes.len());
            }
            Ok(())
        }

        fn zero_fill(&self, tensor: &mut Tensor) -> Result<()> {
            let len = tensor.size_bytes();
            if len == 0 {
                return Ok(());
            }
            let (mb, off) = mtl_buf_of(tensor)?;
            let aligned16 = ((mb.contents_ptr() as usize + off) & 15) == 0;
            let n_threads = if aligned16 {
                (len >> 4) + (len & 15)
            } else {
                len
            };
            let p = ZeroBytesParams {
                num_bytes: len as u64,
            };
            self.ctx.dispatch(
                "zero_bytes_kernel",
                mtl_size(n_threads.div_ceil(256), 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, tensor, 0);
                    set_bytes(enc, &p, 1);
                },
            )
        }

        fn scatter_add_weighted(
            &self,
            src: &Tensor,
            indices: &Tensor,
            weights: &Tensor,
            dst: &mut Tensor,
        ) -> Result<()> {
            let num_rows = src.shape.dim(0)?;
            let hidden = src.shape.dim(1)?;
            let dst_rows = dst.shape.dim(0)?;
            if num_rows == 0 || hidden == 0 {
                return Ok(());
            }
            let p = ScatterAddWeightedParams {
                num_rows: num_rows as u32,
                hidden: hidden as u32,
                dst_rows: dst_rows as u32,
                src_dtype: dtype_code(src.dtype)?,
                idx_dtype: dtype_code(indices.dtype)?,
                w_dtype: dtype_code(weights.dtype)?,
                dst_dtype: dtype_code(dst.dtype)?,
            };
            self.ctx.dispatch(
                "scatter_add_weighted_kernel",
                mtl_size(hidden.div_ceil(16), num_rows.div_ceil(16), 1),
                mtl_size(16, 16, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, src, 0);
                    let _ = set_tensor(enc, indices, 1);
                    let _ = set_tensor(enc, weights, 2);
                    let _ = set_tensor(enc, dst, 3);
                    set_bytes(enc, &p, 4);
                },
            )
        }

        fn quantize_fp8_per_token(
            &self,
            x: &Tensor,
            out_fp8: &mut Tensor,
            out_scales: &mut Tensor,
        ) -> Result<()> {
            let rows = x.shape.dim(0)?;
            let cols = x.shape.dim(1)?;
            if rows == 0 || cols == 0 {
                return Ok(());
            }
            let p = Fp8QuantParams {
                rows: rows as u32,
                cols: cols as u32,
                x_dtype: dtype_code(x.dtype)?,
                scale_dtype: dtype_code(out_scales.dtype)?,
            };
            self.ctx.dispatch(
                "quantize_fp8_per_token_kernel",
                mtl_size(rows, 1, 1),
                mtl_size(256, 1, 1),
                |enc| unsafe {
                    let _ = set_tensor(enc, x, 0);
                    let _ = set_tensor(enc, out_fp8, 1);
                    let _ = set_tensor(enc, out_scales, 2);
                    set_bytes(enc, &p, 3);
                },
            )
        }

        fn matmul_fp8_w8a8(
            &self,
            a_fp8: &Tensor,
            a_scales: &Tensor,
            w_fp8: &Tensor,
            w_scale_inv: &Tensor,
            block_size: [usize; 2],
            out: &mut Tensor,
        ) -> Result<()> {
            let m = a_fp8.shape.dim(0)?;
            let k = a_fp8.shape.dim(1)?;
            let n = w_fp8.shape.dim(0)?;
            if m == 0 || n == 0 || k == 0 {
                return Ok(());
            }
            let p = QuantParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                group_size: 0,
                block_rows: block_size[0] as u32,
                block_cols: block_size[1] as u32,
                scale_elems: w_scale_inv.numel() as u32,
                a_dtype: dtype_code(a_scales.dtype)?,
                scale_dtype: dtype_code(w_scale_inv.dtype)?,
                out_dtype: dtype_code(out.dtype)?,
            };
            let (kname, grid, tg) = if m == 1 {
                ("matmul_fp8_w8a8_vec1", mtl_size(n.div_ceil(16), 1, 1), mtl_size(32, 4, 1))
            } else if m <= 4 {
                ("matmul_fp8_w8a8_batched_4", mtl_size(n.div_ceil(4), 1, 1), mtl_size(32, 4, 1))
            } else if m <= 8 {
                ("matmul_fp8_w8a8_batched_8", mtl_size(n.div_ceil(4), 1, 1), mtl_size(32, 4, 1))
            } else {
                ("matmul_fp8_w8a8_gemm", mtl_size(n.div_ceil(32), m.div_ceil(32), 1), mtl_size(128, 1, 1))
            };
            self.ctx.dispatch(
                kname,
                grid,
                tg,
                |enc| unsafe {
                    let _ = set_tensor(enc, a_fp8, 0);
                    let _ = set_tensor(enc, a_scales, 1);
                    let _ = set_tensor(enc, w_fp8, 2);
                    let _ = set_tensor(enc, w_scale_inv, 3);
                    let _ = set_tensor(enc, out, 4);
                    set_bytes(enc, &p, 5);
                },
            )
        }
    }
}

#[cfg(target_os = "macos")]
pub use backend_impl::MetalBackend;

#[cfg(not(target_os = "macos"))]
pub struct MetalBackend;

#[cfg(not(target_os = "macos"))]
impl MetalBackend {
    pub fn new(_device_index: usize) -> rinfer_core::Result<Self> {
        Err(rinfer_core::RinferError::Unsupported(
            "Metal backend is only available on macOS".into(),
        ))
    }
}
