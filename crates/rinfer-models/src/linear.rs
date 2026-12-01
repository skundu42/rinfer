use rinfer_core::{
    Communicator, ComputeBackend, DType, QuantScheme, QuantizedTensor, Result, RinferError, Shape,
    Tensor,
};
use rinfer_formats::{EitherWeight, WeightSource};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParallelMode {
    Replicated,
    ColumnParallel,
    RowParallel,
}

pub enum WeightKind {
    Dense(Tensor),
    Quantized(QuantizedTensor),
}

/// Unified dense/quantized linear layer (`out = x @ W^T + bias`), with TP support.
pub struct Linear {
    pub weight: WeightKind,
    pub bias: Option<Tensor>,
    pub parallel: ParallelMode,
    pub out_features: usize,
    pub in_features: usize,
}

impl Linear {
    pub fn from_dense(weight: Tensor, bias: Option<Tensor>, parallel: ParallelMode) -> Result<Self> {
        let out_features = weight.shape.dim(0)?;
        let in_features = weight.shape.dim(1)?;
        Ok(Self {
            weight: WeightKind::Dense(weight),
            bias,
            parallel,
            out_features,
            in_features,
        })
    }

    pub fn from_quantized(
        qt: QuantizedTensor,
        bias: Option<Tensor>,
        parallel: ParallelMode,
    ) -> Self {
        let (out_features, in_features) = qt.dims();
        Self {
            weight: WeightKind::Quantized(qt),
            bias,
            parallel,
            out_features,
            in_features,
        }
    }

    pub fn forward(
        &self,
        backend: &dyn ComputeBackend,
        comm: &dyn Communicator,
        x: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        match &self.weight {
            WeightKind::Dense(w) => backend.matmul(x, w, out)?,
            WeightKind::Quantized(qt) => backend.quant_matmul(x, qt, out)?,
        }
        if self.parallel == ParallelMode::RowParallel && comm.world_size() > 1 {
            comm.all_reduce_sum(backend, out)?;
        }
        if let Some(b) = &self.bias {
            backend.add_bias_inplace(out, b)?;
        }
        Ok(())
    }

    pub fn size_bytes(&self) -> usize {
        let wb = match &self.weight {
            WeightKind::Dense(t) => t.size_bytes(),
            WeightKind::Quantized(qt) => qt.size_bytes(),
        };
        wb + self.bias.as_ref().map_or(0, |b| b.size_bytes())
    }
}

pub fn load_linear(
    source: &WeightSource,
    prefix: &str,
    has_bias: bool,
    parallel: ParallelMode,
    tp_rank: usize,
    tp_size: usize,
    backend: &dyn ComputeBackend,
) -> Result<Linear> {
    let tp_dim = match parallel {
        ParallelMode::Replicated => None,
        ParallelMode::ColumnParallel => Some(0),
        ParallelMode::RowParallel => Some(1),
    };

    let bias = if has_bias && source.contains(&format!("{prefix}.bias")) {
        let b_name = format!("{prefix}.bias");
        if parallel == ParallelMode::ColumnParallel && tp_size > 1 {
            let full = match source {
                WeightSource::Safetensors { archive, .. } => {
                    archive.info(&b_name).unwrap().shape[0]
                }
                WeightSource::Gguf { archive } => {
                    let rn = archive.resolve_name(&b_name).unwrap();
                    archive.tensors[rn].shape[0]
                }
            };
            let shard = full / tp_size;
            Some(source.load_tensor_slice(&b_name, 0, tp_rank * shard, (tp_rank + 1) * shard, backend)?)
        } else {
            Some(source.load_tensor(&b_name, backend)?)
        }
    } else {
        None
    };

    match source {
        WeightSource::Safetensors { archive, quant_cfg } => {
            if quant_cfg.quant_method.is_some()
                || quant_cfg.mode.is_some()
                || (archive.contains(&format!("{prefix}.scales"))
                    && archive.contains(&format!("{prefix}.biases")))
            {
                if let Some(qt) = archive.try_load_quantized_linear(
                    prefix,
                    quant_cfg,
                    tp_dim,
                    tp_rank,
                    tp_size,
                    backend,
                )? {
                    return Ok(Linear::from_quantized(qt, bias, parallel));
                }
            }
            let w_name = format!("{prefix}.weight");
            let w = if let Some(d) = tp_dim {
                if tp_size > 1 {
                    let info = archive.info(&w_name).ok_or_else(|| {
                        RinferError::FormatError(format!("missing tensor '{w_name}'"))
                    })?;
                    let shard = info.shape[d] / tp_size;
                    archive.load_tensor_slice(
                        &w_name,
                        d,
                        tp_rank * shard,
                        (tp_rank + 1) * shard,
                        backend,
                    )?
                } else {
                    archive.load_tensor(&w_name, backend)?
                }
            } else {
                archive.load_tensor(&w_name, backend)?
            };
            Linear::from_dense(w, bias, parallel)
        }
        WeightSource::Gguf { archive } => {
            let w_name = format!("{prefix}.weight");
            let real = archive
                .resolve_name(&w_name)
                .ok_or_else(|| RinferError::FormatError(format!("missing GGUF tensor '{w_name}'")))?;
            let info = &archive.tensors[real];
            let row_range = match tp_dim {
                Some(0) if tp_size > 1 => {
                    let shard = info.shape[0] / tp_size;
                    Some((tp_rank * shard, (tp_rank + 1) * shard))
                }
                Some(1) if tp_size > 1 => {
                    return Err(RinferError::Unsupported(
                        "GGUF TP currently requires dim-0 row sharding; use Safetensors for RowParallel TP".into(),
                    ));
                }
                _ => None,
            };
            match archive.load_dense_or_quant(&w_name, row_range, backend)? {
                EitherWeight::Dense(w) => Linear::from_dense(w, bias, parallel),
                EitherWeight::Quantized(qt) => Ok(Linear::from_quantized(qt, bias, parallel)),
            }
        }
    }
}

/// Concatenates dense or same-scheme quantized `Linears` along output dimension `0`
/// for fused QKV or Gate+Up projections.
pub fn try_fuse_linears(
    parts: Vec<Linear>,
    backend: &dyn ComputeBackend,
) -> Result<std::result::Result<Linear, Vec<Linear>>> {
    if parts.is_empty() {
        return Ok(Err(parts));
    }
    let parallel = parts[0].parallel;
    let in_features = parts[0].in_features;
    if parts
        .iter()
        .any(|p| p.in_features != in_features || p.parallel != parallel)
    {
        return Ok(Err(parts));
    }

    let all_dense = parts
        .iter()
        .all(|p| matches!(p.weight, WeightKind::Dense(_)));
    if all_dense {
        let dtype = match &parts[0].weight {
            WeightKind::Dense(t) => t.dtype,
            _ => unreachable!(),
        };
        if parts.iter().any(|p| match &p.weight {
            WeightKind::Dense(t) => t.dtype != dtype,
            _ => true,
        }) {
            return Ok(Err(parts));
        }
        let total_out: usize = parts.iter().map(|p| p.out_features).sum();
        let has_any_bias = parts.iter().any(|p| p.bias.is_some());

        let mut w_bytes = Vec::with_capacity(total_out * in_features * dtype.size_bytes());
        let mut b_bytes = Vec::new();
        for p in &parts {
            if let WeightKind::Dense(w) = &p.weight {
                w_bytes.extend_from_slice(&backend.copy_to_host(w)?);
            }
            if has_any_bias {
                if let Some(b) = &p.bias {
                    b_bytes.extend_from_slice(&backend.copy_to_host(b)?);
                } else {
                    b_bytes.extend(std::iter::repeat_n(0u8, p.out_features * dtype.size_bytes()));
                }
            }
        }
        let fused_w = backend.from_host_bytes(&w_bytes, Shape::new(&[total_out, in_features])?, dtype)?;
        let fused_b = if has_any_bias {
            Some(backend.from_host_bytes(&b_bytes, Shape::new(&[total_out])?, dtype)?)
        } else {
            None
        };
        return Ok(Ok(Linear::from_dense(fused_w, fused_b, parallel)?));
    }

    let first_scheme = match &parts[0].weight {
        WeightKind::Quantized(qt) => qt.scheme(),
        WeightKind::Dense(_) => return Ok(Err(parts)),
    };
    let all_same_quant = parts.iter().all(|p| match &p.weight {
        WeightKind::Quantized(qt) => qt.scheme() == first_scheme,
        WeightKind::Dense(_) => false,
    });
    if !all_same_quant {
        return Ok(Err(parts));
    }

    let has_any_bias = parts.iter().any(|p| p.bias.is_some());
    let total_out: usize = parts.iter().map(|p| p.out_features).sum();

    let fused_qt = match first_scheme {
        QuantScheme::GgufQ4_0
        | QuantScheme::GgufQ4K
        | QuantScheme::GgufQ6K
        | QuantScheme::GgufQ8_0 => {
            let mut fused_bytes = Vec::new();
            for p in &parts {
                let data = match &p.weight {
                    WeightKind::Quantized(
                        QuantizedTensor::GgufQ4_0 { data, .. }
                        | QuantizedTensor::GgufQ4K { data, .. }
                        | QuantizedTensor::GgufQ6K { data, .. }
                        | QuantizedTensor::GgufQ8_0 { data, .. },
                    ) => data,
                    _ => unreachable!(),
                };
                let tmp = Tensor::from_buffer(
                    data.clone(),
                    Shape::new(&[data.len_bytes()])?,
                    DType::U8,
                )?;
                fused_bytes.extend_from_slice(&backend.copy_to_host(&tmp)?);
            }
            let buf_t = backend.from_host_bytes(
                &fused_bytes,
                Shape::new(&[fused_bytes.len()])?,
                DType::U8,
            )?;
            match first_scheme {
                QuantScheme::GgufQ4_0 => QuantizedTensor::GgufQ4_0 {
                    data: buf_t.buffer,
                    out_features: total_out,
                    in_features,
                },
                QuantScheme::GgufQ4K => QuantizedTensor::GgufQ4K {
                    data: buf_t.buffer,
                    out_features: total_out,
                    in_features,
                },
                QuantScheme::GgufQ6K => QuantizedTensor::GgufQ6K {
                    data: buf_t.buffer,
                    out_features: total_out,
                    in_features,
                },
                QuantScheme::GgufQ8_0 => QuantizedTensor::GgufQ8_0 {
                    data: buf_t.buffer,
                    out_features: total_out,
                    in_features,
                },
                _ => unreachable!(),
            }
        }
        QuantScheme::MxFp4 => {
            let mut blk_bytes = Vec::new();
            let mut sc_bytes = Vec::new();
            for p in &parts {
                if let WeightKind::Quantized(QuantizedTensor::MxFp4 { blocks, scales, .. }) = &p.weight
                {
                    blk_bytes.extend_from_slice(&backend.copy_to_host(blocks)?);
                    sc_bytes.extend_from_slice(&backend.copy_to_host(scales)?);
                }
            }
            let blocks = backend.from_host_bytes(
                &blk_bytes,
                Shape::new(&[total_out, in_features / 2])?,
                DType::U8,
            )?;
            let scales = backend.from_host_bytes(
                &sc_bytes,
                Shape::new(&[total_out, in_features / 32])?,
                DType::U8,
            )?;
            QuantizedTensor::MxFp4 {
                blocks,
                scales,
                out_features: total_out,
                in_features,
            }
        }
        QuantScheme::NvFp4 => {
            let (ts0, sc_dtype) = match &parts[0].weight {
                WeightKind::Quantized(QuantizedTensor::NvFp4 {
                    tensor_scale,
                    block_scales,
                    ..
                }) => (*tensor_scale, block_scales.dtype),
                _ => unreachable!(),
            };
            let ts_match = parts.iter().all(|p| match &p.weight {
                WeightKind::Quantized(QuantizedTensor::NvFp4 {
                    tensor_scale,
                    block_scales,
                    ..
                }) => (*tensor_scale - ts0).abs() <= 1e-12 && block_scales.dtype == sc_dtype,
                _ => false,
            });
            if !ts_match {
                return Ok(Err(parts));
            }
            let mut qd_bytes = Vec::new();
            let mut sc_bytes = Vec::new();
            for p in &parts {
                if let WeightKind::Quantized(QuantizedTensor::NvFp4 {
                    qdata,
                    block_scales,
                    ..
                }) = &p.weight
                {
                    qd_bytes.extend_from_slice(&backend.copy_to_host(qdata)?);
                    sc_bytes.extend_from_slice(&backend.copy_to_host(block_scales)?);
                }
            }
            let qdata = backend.from_host_bytes(
                &qd_bytes,
                Shape::new(&[total_out, in_features / 2])?,
                DType::U8,
            )?;
            let block_scales = backend.from_host_bytes(
                &sc_bytes,
                Shape::new(&[total_out, in_features / 16])?,
                sc_dtype,
            )?;
            QuantizedTensor::NvFp4 {
                qdata,
                block_scales,
                tensor_scale: ts0,
                out_features: total_out,
                in_features,
            }
        }
        QuantScheme::AwqInt4 => {
            let (gs, sc_dtype) = match &parts[0].weight {
                WeightKind::Quantized(QuantizedTensor::AwqInt4 {
                    group_size, scales, ..
                }) => (*group_size, scales.dtype),
                _ => unreachable!(),
            };
            let ok = parts.iter().all(|p| match &p.weight {
                WeightKind::Quantized(QuantizedTensor::AwqInt4 {
                    group_size,
                    scales,
                    out_features,
                    ..
                }) => *group_size == gs && scales.dtype == sc_dtype && (*out_features % 8) == 0,
                _ => false,
            });
            if !ok || gs == 0 || (in_features % gs) != 0 {
                return Ok(Err(parts));
            }
            let ng = in_features / gs;
            let total_n8 = total_out / 8;
            let mut part_qw = Vec::with_capacity(parts.len());
            let mut part_qz = Vec::with_capacity(parts.len());
            let mut part_sc = Vec::with_capacity(parts.len());
            for p in &parts {
                if let WeightKind::Quantized(QuantizedTensor::AwqInt4 {
                    qweight,
                    qzeros,
                    scales,
                    out_features,
                    ..
                }) = &p.weight
                {
                    part_qw.push((backend.copy_to_host(qweight)?, *out_features / 8 * 4));
                    part_qz.push((backend.copy_to_host(qzeros)?, *out_features / 8 * 4));
                    part_sc.push((
                        backend.copy_to_host(scales)?,
                        *out_features * sc_dtype.size_bytes(),
                    ));
                }
            }
            let mut qw_all = Vec::with_capacity(in_features * total_n8 * 4);
            for k_row in 0..in_features {
                for (bytes, rb) in &part_qw {
                    qw_all.extend_from_slice(&bytes[k_row * rb..(k_row + 1) * rb]);
                }
            }
            let mut qz_all = Vec::with_capacity(ng * total_n8 * 4);
            let mut sc_all = Vec::with_capacity(ng * total_out * sc_dtype.size_bytes());
            for g in 0..ng {
                for (bytes, rb) in &part_qz {
                    qz_all.extend_from_slice(&bytes[g * rb..(g + 1) * rb]);
                }
                for (bytes, rb) in &part_sc {
                    sc_all.extend_from_slice(&bytes[g * rb..(g + 1) * rb]);
                }
            }
            let qweight = backend.from_host_bytes(
                &qw_all,
                Shape::new(&[in_features, total_n8])?,
                DType::U32,
            )?;
            let qzeros =
                backend.from_host_bytes(&qz_all, Shape::new(&[ng, total_n8])?, DType::U32)?;
            let scales =
                backend.from_host_bytes(&sc_all, Shape::new(&[ng, total_out])?, sc_dtype)?;
            QuantizedTensor::AwqInt4 {
                qweight,
                qzeros,
                scales,
                group_size: gs,
                out_features: total_out,
                in_features,
            }
        }
        QuantScheme::Fp8E4M3 => {
            let (bs0, sc_dtype) = match &parts[0].weight {
                WeightKind::Quantized(QuantizedTensor::Fp8E4M3 {
                    block_size,
                    scale_inv,
                    ..
                }) => (*block_size, scale_inv.dtype),
                _ => unreachable!(),
            };
            let [br, _bc] = bs0;
            let same_meta = parts.iter().all(|p| match &p.weight {
                WeightKind::Quantized(QuantizedTensor::Fp8E4M3 {
                    block_size,
                    scale_inv,
                    out_features,
                    ..
                }) => {
                    *block_size == bs0
                        && scale_inv.dtype == sc_dtype
                        && if br > 0 {
                            (*out_features % br) == 0 && scale_inv.shape.rank() == 2
                        } else {
                            scale_inv.numel() == *out_features || scale_inv.numel() == 1
                        }
                }
                _ => false,
            });
            if !same_meta {
                return Ok(Err(parts));
            }
            if br > 0 {
                let sc_cols = match &parts[0].weight {
                    WeightKind::Quantized(QuantizedTensor::Fp8E4M3 { scale_inv, .. }) => {
                        scale_inv.shape.dim(1)?
                    }
                    _ => unreachable!(),
                };
                if parts.iter().any(|p| match &p.weight {
                    WeightKind::Quantized(QuantizedTensor::Fp8E4M3 { scale_inv, .. }) => {
                        scale_inv.shape.dim(1).unwrap_or(0) != sc_cols
                    }
                    _ => true,
                }) {
                    return Ok(Err(parts));
                }
                let mut w_bytes = Vec::with_capacity(total_out * in_features);
                let mut s_bytes = Vec::new();
                let mut total_sc_rows = 0usize;
                for p in &parts {
                    if let WeightKind::Quantized(QuantizedTensor::Fp8E4M3 {
                        weight, scale_inv, ..
                    }) = &p.weight
                    {
                        w_bytes.extend_from_slice(&backend.copy_to_host(weight)?);
                        s_bytes.extend_from_slice(&backend.copy_to_host(scale_inv)?);
                        total_sc_rows += scale_inv.shape.dim(0)?;
                    }
                }
                let weight = backend.from_host_bytes(
                    &w_bytes,
                    Shape::new(&[total_out, in_features])?,
                    DType::F8E4M3,
                )?;
                let scale_inv = backend.from_host_bytes(
                    &s_bytes,
                    Shape::new(&[total_sc_rows, sc_cols])?,
                    sc_dtype,
                )?;
                QuantizedTensor::Fp8E4M3 {
                    weight,
                    scale_inv,
                    block_size: bs0,
                    out_features: total_out,
                    in_features,
                }
            } else {
                // Per-tensor scalar (numel == 1 for all parts) or per-row scale (numel == out_features)
                let per_row = parts.iter().all(|p| match &p.weight {
                    WeightKind::Quantized(QuantizedTensor::Fp8E4M3 {
                        scale_inv,
                        out_features,
                        ..
                    }) => scale_inv.numel() == *out_features,
                    _ => false,
                });
                let per_tensor = parts.iter().all(|p| match &p.weight {
                    WeightKind::Quantized(QuantizedTensor::Fp8E4M3 { scale_inv, .. }) => {
                        scale_inv.numel() == 1
                    }
                    _ => false,
                });
                if !per_row && !per_tensor {
                    return Ok(Err(parts));
                }
                if per_tensor {
                    let s0 = match &parts[0].weight {
                        WeightKind::Quantized(QuantizedTensor::Fp8E4M3 { scale_inv, .. }) => {
                            backend.copy_to_host(scale_inv)?
                        }
                        _ => unreachable!(),
                    };
                    for p in &parts[1..] {
                        if let WeightKind::Quantized(QuantizedTensor::Fp8E4M3 {
                            scale_inv, ..
                        }) = &p.weight
                        {
                            if backend.copy_to_host(scale_inv)? != s0 {
                                return Ok(Err(parts));
                            }
                        }
                    }
                }
                let mut w_bytes = Vec::with_capacity(total_out * in_features);
                let mut s_bytes = Vec::with_capacity(if per_row {
                    total_out * sc_dtype.size_bytes()
                } else {
                    0
                });
                for p in &parts {
                    if let WeightKind::Quantized(QuantizedTensor::Fp8E4M3 {
                        weight, scale_inv, ..
                    }) = &p.weight
                    {
                        w_bytes.extend_from_slice(&backend.copy_to_host(weight)?);
                        if per_row {
                            s_bytes.extend_from_slice(&backend.copy_to_host(scale_inv)?);
                        }
                    }
                }
                let weight = backend.from_host_bytes(
                    &w_bytes,
                    Shape::new(&[total_out, in_features])?,
                    DType::F8E4M3,
                )?;
                let scale_inv = if per_row {
                    backend.from_host_bytes(&s_bytes, Shape::new(&[total_out])?, sc_dtype)?
                } else {
                    match &parts[0].weight {
                        WeightKind::Quantized(QuantizedTensor::Fp8E4M3 { scale_inv, .. }) => {
                            scale_inv.clone()
                        }
                        _ => unreachable!(),
                    }
                };
                QuantizedTensor::Fp8E4M3 {
                    weight,
                    scale_inv,
                    block_size: [0, 0],
                    out_features: total_out,
                    in_features,
                }
            }
        }
        QuantScheme::AffineInt4 => {
            let (gs, sc_dtype, bi_dtype) = match &parts[0].weight {
                WeightKind::Quantized(QuantizedTensor::AffineInt4 {
                    group_size,
                    scales,
                    biases,
                    ..
                }) => (*group_size, scales.dtype, biases.dtype),
                _ => unreachable!(),
            };
            let ok = gs > 0
                && (in_features % gs) == 0
                && (in_features % 8) == 0
                && parts.iter().all(|p| match &p.weight {
                    WeightKind::Quantized(QuantizedTensor::AffineInt4 {
                        group_size,
                        scales,
                        biases,
                        ..
                    }) => *group_size == gs && scales.dtype == sc_dtype && biases.dtype == bi_dtype,
                    _ => false,
                });
            if !ok {
                return Ok(Err(parts));
            }
            let ng = in_features / gs;
            let k8 = in_features / 8;
            let mut qw_bytes = Vec::new();
            let mut sc_bytes = Vec::new();
            let mut bi_bytes = Vec::new();
            for p in &parts {
                if let WeightKind::Quantized(QuantizedTensor::AffineInt4 {
                    qweight,
                    scales,
                    biases,
                    ..
                }) = &p.weight
                {
                    qw_bytes.extend_from_slice(&backend.copy_to_host(qweight)?);
                    sc_bytes.extend_from_slice(&backend.copy_to_host(scales)?);
                    bi_bytes.extend_from_slice(&backend.copy_to_host(biases)?);
                }
            }
            let qweight =
                backend.from_host_bytes(&qw_bytes, Shape::new(&[total_out, k8])?, DType::U32)?;
            let scales =
                backend.from_host_bytes(&sc_bytes, Shape::new(&[total_out, ng])?, sc_dtype)?;
            let biases =
                backend.from_host_bytes(&bi_bytes, Shape::new(&[total_out, ng])?, bi_dtype)?;
            QuantizedTensor::AffineInt4 {
                qweight,
                scales,
                biases,
                group_size: gs,
                out_features: total_out,
                in_features,
            }
        }
        QuantScheme::GptqInt4 => return Ok(Err(parts)),
    };

    let fused_b = if has_any_bias {
        let mut b_dtype = None;
        for p in &parts {
            if let Some(b) = &p.bias {
                b_dtype = Some(b.dtype);
                break;
            }
        }
        let dt = b_dtype.unwrap();
        let mut b_bytes = Vec::new();
        for p in &parts {
            if let Some(b) = &p.bias {
                b_bytes.extend_from_slice(&backend.copy_to_host(b)?);
            } else {
                b_bytes.extend(std::iter::repeat_n(0u8, p.out_features * dt.size_bytes()));
            }
        }
        Some(backend.from_host_bytes(&b_bytes, Shape::new(&[total_out])?, dt)?)
    } else {
        None
    };

    Ok(Ok(Linear::from_quantized(fused_qt, fused_b, parallel)))
}
