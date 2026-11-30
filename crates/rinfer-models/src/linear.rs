use rinfer_core::{
    Communicator, ComputeBackend, QuantizedTensor, Result, RinferError, Shape, Tensor,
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
            if quant_cfg.quant_method.is_some() {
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

/// Concatenates dense `Linears` along output dimension `0` for fused QKV or Gate+Up projections.
pub fn try_fuse_linears(
    parts: Vec<Linear>,
    backend: &dyn ComputeBackend,
) -> Result<std::result::Result<Linear, Vec<Linear>>> {
    let all_dense = parts
        .iter()
        .all(|p| matches!(p.weight, WeightKind::Dense(_)));
    if !all_dense {
        return Ok(Err(parts));
    }
    let dtype = match &parts[0].weight {
        WeightKind::Dense(t) => t.dtype,
        _ => unreachable!(),
    };
    let in_features = parts[0].in_features;
    let total_out: usize = parts.iter().map(|p| p.out_features).sum();
    let parallel = parts[0].parallel;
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
    Ok(Ok(Linear::from_dense(fused_w, fused_b, parallel)?))
}
