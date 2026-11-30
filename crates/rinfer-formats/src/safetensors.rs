use memmap2::Mmap;
use rinfer_core::{
    read_f32_elem, ComputeBackend, DType, QuantScheme, QuantizedTensor, Result, RinferError, Shape,
    Tensor,
};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct SafetensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub file_idx: usize,
    pub byte_start: usize,
    pub byte_end: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct RawTensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug, Clone, Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

/// Optional HuggingFace `quantization_config` / `quantization` block in `config.json`.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct QuantizationConfig {
    pub quant_method: Option<String>,
    pub mode: Option<String>,
    pub bits: Option<usize>,
    pub group_size: Option<usize>,
    pub weight_block_size: Option<[usize; 2]>,
    pub desc_act: Option<bool>,
}

/// Zero-copy memory-mapped Safetensors reader supporting single & sharded files.
pub struct SafetensorsArchive {
    mmaps: Vec<Arc<Mmap>>,
    pub tensors: HashMap<String, SafetensorInfo>,
}

impl SafetensorsArchive {
    pub fn open_dir_or_file(path: &Path) -> Result<Self> {
        if path.is_file() {
            return Self::open_files(&[path.to_path_buf()]);
        }
        let index_path = path.join("model.safetensors.index.json");
        if index_path.exists() {
            let txt = std::fs::read_to_string(&index_path)?;
            let idx: IndexJson = serde_json::from_str(&txt)
                .map_err(|e| RinferError::FormatError(format!("invalid index.json: {e}")))?;
            let mut unique_files: Vec<String> = idx.weight_map.values().cloned().collect();
            unique_files.sort();
            unique_files.dedup();
            let paths: Vec<PathBuf> = unique_files.iter().map(|f| path.join(f)).collect();
            return Self::open_files(&paths);
        }
        let single = path.join("model.safetensors");
        if single.exists() {
            return Self::open_files(&[single]);
        }
        // Fallback: collect all *.safetensors sorted
        let mut found: Vec<PathBuf> = std::fs::read_dir(path)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .collect();
        found.sort();
        if found.is_empty() {
            return Err(RinferError::FormatError(format!(
                "no .safetensors files found in {}",
                path.display()
            )));
        }
        Self::open_files(&found)
    }

    pub fn open_files(files: &[PathBuf]) -> Result<Self> {
        let mut mmaps = Vec::with_capacity(files.len());
        let mut tensors = HashMap::new();

        for (file_idx, path) in files.iter().enumerate() {
            let f = File::open(path)?;
            let mmap = unsafe { Mmap::map(&f)? };
            if mmap.len() < 8 {
                return Err(RinferError::FormatError(format!(
                    "safetensors file too small: {}",
                    path.display()
                )));
            }
            let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let data_base = 8 + hdr_len;
            if data_base > mmap.len() {
                return Err(RinferError::FormatError("safetensors header truncated".into()));
            }
            let hdr_str = std::str::from_utf8(&mmap[8..data_base])
                .map_err(|e| RinferError::FormatError(format!("header utf8: {e}")))?;
            let raw_map: HashMap<String, serde_json::Value> = serde_json::from_str(hdr_str)
                .map_err(|e| RinferError::FormatError(format!("header json: {e}")))?;

            for (name, val) in raw_map {
                if name == "__metadata__" {
                    continue;
                }
                let entry: RawTensorHeader = serde_json::from_value(val).map_err(|e| {
                    RinferError::FormatError(format!("tensor header '{name}': {e}"))
                })?;
                let dtype = parse_safetensors_dtype(&entry.dtype)?;
                let byte_start = data_base + entry.data_offsets[0];
                let byte_end = data_base + entry.data_offsets[1];
                if byte_end > mmap.len() || byte_start > byte_end {
                    return Err(RinferError::FormatError(format!(
                        "tensor '{name}' offsets out of bounds"
                    )));
                }
                tensors.insert(
                    name,
                    SafetensorInfo {
                        dtype,
                        shape: entry.shape,
                        file_idx,
                        byte_start,
                        byte_end,
                    },
                );
            }
            mmaps.push(Arc::new(mmap));
        }

        Ok(Self { mmaps, tensors })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Option<&SafetensorInfo> {
        self.tensors.get(name)
    }

    pub fn raw_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| RinferError::FormatError(format!("missing tensor '{name}'")))?;
        Ok(&self.mmaps[info.file_idx][info.byte_start..info.byte_end])
    }

    pub fn load_tensor_aligned(
        &self,
        name: &str,
        min_align: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<Tensor> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| RinferError::FormatError(format!("missing tensor '{name}'")))?;
        let mmap = &self.mmaps[info.file_idx];
        let shape = Shape::new(&info.shape)?;
        let len = info.byte_end - info.byte_start;
        let owner: Arc<dyn std::any::Any + Send + Sync> = mmap.clone();
        unsafe {
            backend.from_mmap_slice(
                owner,
                mmap.as_ptr(),
                mmap.len(),
                info.byte_start,
                len,
                min_align,
                shape,
                info.dtype,
            )
        }
    }

    pub fn load_tensor(&self, name: &str, backend: &dyn ComputeBackend) -> Result<Tensor> {
        self.load_tensor_aligned(name, 16, backend)
    }

    /// Loads a contiguous slice `[start..end]` along `dim` (`0` or `1`) directly from mmap
    /// without materializing the full unsharded tensor (for Tensor Parallelism).
    pub fn load_tensor_slice(
        &self,
        name: &str,
        dim: usize,
        start: usize,
        end: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<Tensor> {
        self.load_tensor_slice_aligned(name, dim, start, end, 16, backend)
    }

    pub fn load_tensor_slice_aligned(
        &self,
        name: &str,
        dim: usize,
        start: usize,
        end: usize,
        min_align: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<Tensor> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| RinferError::FormatError(format!("missing tensor '{name}'")))?;
        if dim >= info.shape.len() || start > end || end > info.shape[dim] {
            return Err(RinferError::ShapeMismatch(format!(
                "slice dim={dim} [{start}..{end}] invalid for tensor '{name}' {:?}",
                info.shape
            )));
        }
        let mmap = &self.mmaps[info.file_idx];
        let src = &mmap[info.byte_start..info.byte_end];
        let elem_bytes = info.dtype.size_bytes();
        let mut out_dims = info.shape.clone();
        out_dims[dim] = end - start;
        let out_shape = Shape::new(&out_dims)?;

        if dim == 0 {
            let row_elems: usize = info.shape[1..].iter().product::<usize>().max(1);
            let row_bytes = row_elems * elem_bytes;
            let slice_off = info.byte_start + start * row_bytes;
            let slice_len = (end - start) * row_bytes;
            let owner: Arc<dyn std::any::Any + Send + Sync> = mmap.clone();
            return unsafe {
                backend.from_mmap_slice(
                    owner,
                    mmap.as_ptr(),
                    mmap.len(),
                    slice_off,
                    slice_len,
                    min_align,
                    out_shape,
                    info.dtype,
                )
            };
        }

        // General dim > 0 slice
        let outer: usize = info.shape[..dim].iter().product();
        let full_dim = info.shape[dim];
        let slice_dim = end - start;
        let inner: usize = info.shape[dim + 1..].iter().product::<usize>().max(1);
        let copy_bytes = slice_dim * inner * elem_bytes;
        let mut buf = vec![0u8; outer * copy_bytes];
        for o in 0..outer {
            let src_off = (o * full_dim + start) * inner * elem_bytes;
            let dst_off = o * copy_bytes;
            buf[dst_off..dst_off + copy_bytes].copy_from_slice(&src[src_off..src_off + copy_bytes]);
        }
        backend.from_host_bytes(&buf, out_shape, info.dtype)
    }

    /// Attempts to load a quantized linear weight (`prefix` e.g. `model.layers.0.self_attn.q_proj`)
    /// according to `quant_cfg` (supports AWQ, GPTQ, FP8).
    pub fn try_load_quantized_linear(
        &self,
        prefix: &str,
        quant_cfg: &QuantizationConfig,
        tp_dim: Option<usize>,
        tp_rank: usize,
        tp_size: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<Option<QuantizedTensor>> {
        let method = quant_cfg
            .quant_method
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase();
        let gs = quant_cfg.group_size.unwrap_or(128);

        if method == "awq" {
            let qw_name = format!("{prefix}.qweight");
            let qz_name = format!("{prefix}.qzeros");
            let sc_name = format!("{prefix}.scales");
            if !self.contains(&qw_name) {
                return Ok(None);
            }
            let qw_info = self.info(&qw_name).unwrap().clone();
            let k = qw_info.shape[0];
            let n_full = qw_info.shape[1] * 8;
            // For AWQ, qweight is [K, N/8], qzeros [K/g, N/8], scales [K/g, N].
            // ColumnParallel slices dim=1; RowParallel slices dim=0 (if divisible by group_size).
            let (qw, qz, sc, n_out, k_in) = match tp_dim {
                Some(0) if tp_size > 1 => {
                    // ColumnParallel -> shard N (dim 1 of qweight/qzeros/scales)
                    let n8_shard = (n_full / 8) / tp_size;
                    let n_shard = n_full / tp_size;
                    let qw = self.load_tensor_slice(
                        &qw_name,
                        1,
                        tp_rank * n8_shard,
                        (tp_rank + 1) * n8_shard,
                        backend,
                    )?;
                    let qz = self.load_tensor_slice(
                        &qz_name,
                        1,
                        tp_rank * n8_shard,
                        (tp_rank + 1) * n8_shard,
                        backend,
                    )?;
                    let sc = self.load_tensor_slice(
                        &sc_name,
                        1,
                        tp_rank * n_shard,
                        (tp_rank + 1) * n_shard,
                        backend,
                    )?;
                    (qw, qz, sc, n_shard, k)
                }
                Some(1) if tp_size > 1 => {
                    // RowParallel -> shard K (dim 0)
                    let k_shard = k / tp_size;
                    let g_shard = k_shard / gs;
                    let qw = self.load_tensor_slice(
                        &qw_name,
                        0,
                        tp_rank * k_shard,
                        (tp_rank + 1) * k_shard,
                        backend,
                    )?;
                    let qz = self.load_tensor_slice(
                        &qz_name,
                        0,
                        tp_rank * g_shard,
                        (tp_rank + 1) * g_shard,
                        backend,
                    )?;
                    let sc = self.load_tensor_slice(
                        &sc_name,
                        0,
                        tp_rank * g_shard,
                        (tp_rank + 1) * g_shard,
                        backend,
                    )?;
                    (qw, qz, sc, n_full, k_shard)
                }
                _ => (
                    self.load_tensor(&qw_name, backend)?,
                    self.load_tensor(&qz_name, backend)?,
                    self.load_tensor(&sc_name, backend)?,
                    n_full,
                    k,
                ),
            };
            return Ok(Some(QuantizedTensor::AwqInt4 {
                qweight: qw,
                qzeros: qz,
                scales: sc,
                group_size: gs,
                out_features: n_out,
                in_features: k_in,
            }));
        }

        if method == "gptq" {
            let qw_name = format!("{prefix}.qweight");
            let qz_name = format!("{prefix}.qzeros");
            let sc_name = format!("{prefix}.scales");
            let gi_name = format!("{prefix}.g_idx");
            if !self.contains(&qw_name) {
                return Ok(None);
            }
            let qw_info = self.info(&qw_name).unwrap().clone();
            let k_full = qw_info.shape[0] * 8;
            let n_full = qw_info.shape[1];
            let (qw, qz, sc, gi, n_out, k_in) = match tp_dim {
                Some(0) if tp_size > 1 => {
                    let n_shard = n_full / tp_size;
                    let n8_shard = n_shard / 8;
                    let qw = self.load_tensor_slice(
                        &qw_name,
                        1,
                        tp_rank * n_shard,
                        (tp_rank + 1) * n_shard,
                        backend,
                    )?;
                    let qz = self.load_tensor_slice(
                        &qz_name,
                        1,
                        tp_rank * n8_shard,
                        (tp_rank + 1) * n8_shard,
                        backend,
                    )?;
                    let sc = self.load_tensor_slice(
                        &sc_name,
                        1,
                        tp_rank * n_shard,
                        (tp_rank + 1) * n_shard,
                        backend,
                    )?;
                    let gi = if self.contains(&gi_name) && quant_cfg.desc_act.unwrap_or(false) {
                        Some(self.load_tensor(&gi_name, backend)?)
                    } else {
                        None
                    };
                    (qw, qz, sc, gi, n_shard, k_full)
                }
                _ => {
                    let gi = if self.contains(&gi_name) && quant_cfg.desc_act.unwrap_or(false) {
                        Some(self.load_tensor(&gi_name, backend)?)
                    } else {
                        None
                    };
                    (
                        self.load_tensor(&qw_name, backend)?,
                        self.load_tensor(&qz_name, backend)?,
                        self.load_tensor(&sc_name, backend)?,
                        gi,
                        n_full,
                        k_full,
                    )
                }
            };
            return Ok(Some(QuantizedTensor::GptqInt4 {
                qweight: qw,
                qzeros: qz,
                scales: sc,
                g_idx: gi,
                group_size: gs,
                out_features: n_out,
                in_features: k_in,
            }));
        }

        if method == "fp8" {
            let w_name = format!("{prefix}.weight");
            if !self.contains(&w_name) {
                return Ok(None);
            }
            let info = self.info(&w_name).unwrap().clone();
            if info.dtype != DType::F8E4M3 {
                return Ok(None);
            }
            let sc_name = if self.contains(&format!("{prefix}.weight_scale_inv")) {
                format!("{prefix}.weight_scale_inv")
            } else {
                format!("{prefix}.weight_scale")
            };
            let blk = quant_cfg.weight_block_size.unwrap_or([0, 0]);
            let n_full = info.shape[0];
            let k_full = info.shape[1];
            let (w_t, sc_t, n_out, k_in) = match tp_dim {
                Some(d) if tp_size > 1 => {
                    let len = info.shape[d];
                    let shard = len / tp_size;
                    let w_t = self.load_tensor_slice(
                        &w_name,
                        d,
                        tp_rank * shard,
                        (tp_rank + 1) * shard,
                        backend,
                    )?;
                    let sc_info = self.info(&sc_name).unwrap().clone();
                    let sc_t = if sc_info.shape.len() == 2 && blk[d] > 0 {
                        let sc_shard = sc_info.shape[d] / tp_size;
                        self.load_tensor_slice(
                            &sc_name,
                            d,
                            tp_rank * sc_shard,
                            (tp_rank + 1) * sc_shard,
                            backend,
                        )?
                    } else {
                        self.load_tensor(&sc_name, backend)?
                    };
                    if d == 0 {
                        (w_t, sc_t, shard, k_full)
                    } else {
                        (w_t, sc_t, n_full, shard)
                    }
                }
                _ => (
                    self.load_tensor(&w_name, backend)?,
                    self.load_tensor(&sc_name, backend)?,
                    n_full,
                    k_full,
                ),
            };
            return Ok(Some(QuantizedTensor::Fp8E4M3 {
                weight: w_t,
                scale_inv: sc_t,
                block_size: blk,
                out_features: n_out,
                in_features: k_in,
            }));
        }

        if method == "nvfp4" {
            let qd_name = if self.contains(&format!("{prefix}.weight")) {
                format!("{prefix}.weight")
            } else {
                format!("{prefix}.weight_packed")
            };
            let sc_name = if self.contains(&format!("{prefix}.weight_scale")) {
                format!("{prefix}.weight_scale")
            } else {
                format!("{prefix}.scales")
            };
            if !self.contains(&qd_name) || !self.contains(&sc_name) {
                return Ok(None);
            }
            let ts_name = if self.contains(&format!("{prefix}.weight_scale_2")) {
                Some(format!("{prefix}.weight_scale_2"))
            } else if self.contains(&format!("{prefix}.tensor_scale")) {
                Some(format!("{prefix}.tensor_scale"))
            } else {
                None
            };
            let tensor_scale = if let Some(ref ts_n) = ts_name {
                let info = self.info(ts_n).unwrap().clone();
                read_f32_elem(self.raw_bytes(ts_n)?, 0, info.dtype)
            } else {
                1.0f32
            };
            let qd_info = self.info(&qd_name).unwrap().clone();
            let sc_info = self.info(&sc_name).unwrap().clone();
            let n_full = qd_info.shape[0];
            let k_full = qd_info.shape[1] * 2;
            let (qdata, block_scales, n_out, k_in) = match tp_dim {
                Some(0) if tp_size > 1 => {
                    let shard_n = n_full / tp_size;
                    let qdata = self.load_tensor_slice(
                        &qd_name,
                        0,
                        tp_rank * shard_n,
                        (tp_rank + 1) * shard_n,
                        backend,
                    )?;
                    let block_scales = self.load_tensor_slice(
                        &sc_name,
                        0,
                        tp_rank * shard_n,
                        (tp_rank + 1) * shard_n,
                        backend,
                    )?;
                    (qdata, block_scales, shard_n, k_full)
                }
                Some(1) if tp_size > 1 => {
                    let k2_shard = qd_info.shape[1] / tp_size;
                    let sc_shard = sc_info.shape[1] / tp_size;
                    let qdata = self.load_tensor_slice(
                        &qd_name,
                        1,
                        tp_rank * k2_shard,
                        (tp_rank + 1) * k2_shard,
                        backend,
                    )?;
                    let block_scales = self.load_tensor_slice(
                        &sc_name,
                        1,
                        tp_rank * sc_shard,
                        (tp_rank + 1) * sc_shard,
                        backend,
                    )?;
                    (qdata, block_scales, n_full, k2_shard * 2)
                }
                _ => (
                    self.load_tensor(&qd_name, backend)?,
                    self.load_tensor(&sc_name, backend)?,
                    n_full,
                    k_full,
                ),
            };
            return Ok(Some(QuantizedTensor::NvFp4 {
                qdata,
                block_scales,
                tensor_scale,
                out_features: n_out,
                in_features: k_in,
            }));
        }

        if method == "mxfp4" || method == "fp4" {
            let blk_name = if self.contains(&format!("{prefix}.blocks")) {
                format!("{prefix}.blocks")
            } else {
                format!("{prefix}.weight_packed")
            };
            let sc_name = if self.contains(&format!("{prefix}.scales")) {
                format!("{prefix}.scales")
            } else {
                format!("{prefix}.weight_scale")
            };
            if !self.contains(&blk_name) || !self.contains(&sc_name) {
                return Ok(None);
            }
            let blk_info = self.info(&blk_name).unwrap().clone();
            let sc_info = self.info(&sc_name).unwrap().clone();
            let n_full = blk_info.shape[0];
            let k_full = blk_info.shape[1] * 2;
            let (blocks, scales, n_out, k_in) = match tp_dim {
                Some(0) if tp_size > 1 => {
                    let shard_n = n_full / tp_size;
                    let blocks = self.load_tensor_slice(
                        &blk_name,
                        0,
                        tp_rank * shard_n,
                        (tp_rank + 1) * shard_n,
                        backend,
                    )?;
                    let scales = self.load_tensor_slice(
                        &sc_name,
                        0,
                        tp_rank * shard_n,
                        (tp_rank + 1) * shard_n,
                        backend,
                    )?;
                    (blocks, scales, shard_n, k_full)
                }
                Some(1) if tp_size > 1 => {
                    let k2_shard = blk_info.shape[1] / tp_size;
                    let sc_shard = sc_info.shape[1] / tp_size;
                    let blocks = self.load_tensor_slice(
                        &blk_name,
                        1,
                        tp_rank * k2_shard,
                        (tp_rank + 1) * k2_shard,
                        backend,
                    )?;
                    let scales = self.load_tensor_slice(
                        &sc_name,
                        1,
                        tp_rank * sc_shard,
                        (tp_rank + 1) * sc_shard,
                        backend,
                    )?;
                    (blocks, scales, n_full, k2_shard * 2)
                }
                _ => (
                    self.load_tensor(&blk_name, backend)?,
                    self.load_tensor(&sc_name, backend)?,
                    n_full,
                    k_full,
                ),
            };
            return Ok(Some(QuantizedTensor::MxFp4 {
                blocks,
                scales,
                out_features: n_out,
                in_features: k_in,
            }));
        }

        let is_affine_4 = method == "affine"
            || quant_cfg.mode.as_deref() == Some("affine")
            || (method.is_empty()
                && self.contains(&format!("{prefix}.scales"))
                && self.contains(&format!("{prefix}.biases")));
        if is_affine_4 {
            let qw_name = format!("{prefix}.weight");
            let sc_name = format!("{prefix}.scales");
            let bi_name = format!("{prefix}.biases");
            if let (Some(qw_info), Some(sc_info), Some(bi_info)) = (
                self.info(&qw_name).cloned(),
                self.info(&sc_name).cloned(),
                self.info(&bi_name).cloned(),
            ) {
                if qw_info.dtype == DType::U32
                    && qw_info.shape.len() == 2
                    && sc_info.shape.len() == 2
                    && sc_info.shape == bi_info.shape
                    && qw_info.shape[0] == sc_info.shape[0]
                    && sc_info.shape[1] > 0
                {
                    let n_full = qw_info.shape[0];
                    let k_full = qw_info.shape[1] * 8;
                    if k_full % sc_info.shape[1] == 0 {
                        let detected_gs = k_full / sc_info.shape[1];
                        let (qw, sc, bi, n_out, k_in) = match tp_dim {
                            Some(0) if tp_size > 1 => {
                                let n_shard = n_full / tp_size;
                                let r0 = tp_rank * n_shard;
                                let r1 = (tp_rank + 1) * n_shard;
                                (
                                    self.load_tensor_slice_aligned(&qw_name, 0, r0, r1, 4, backend)?,
                                    self.load_tensor_slice_aligned(&sc_name, 0, r0, r1, 4, backend)?,
                                    self.load_tensor_slice_aligned(&bi_name, 0, r0, r1, 4, backend)?,
                                    n_shard,
                                    k_full,
                                )
                            }
                            Some(1) if tp_size > 1 => {
                                let k8_shard = qw_info.shape[1] / tp_size;
                                let ng_shard = sc_info.shape[1] / tp_size;
                                (
                                    self.load_tensor_slice_aligned(
                                        &qw_name,
                                        1,
                                        tp_rank * k8_shard,
                                        (tp_rank + 1) * k8_shard,
                                        4,
                                        backend,
                                    )?,
                                    self.load_tensor_slice_aligned(
                                        &sc_name,
                                        1,
                                        tp_rank * ng_shard,
                                        (tp_rank + 1) * ng_shard,
                                        4,
                                        backend,
                                    )?,
                                    self.load_tensor_slice_aligned(
                                        &bi_name,
                                        1,
                                        tp_rank * ng_shard,
                                        (tp_rank + 1) * ng_shard,
                                        4,
                                        backend,
                                    )?,
                                    n_full,
                                    k8_shard * 8,
                                )
                            }
                            _ => (
                                self.load_tensor_aligned(&qw_name, 4, backend)?,
                                self.load_tensor_aligned(&sc_name, 4, backend)?,
                                self.load_tensor_aligned(&bi_name, 4, backend)?,
                                n_full,
                                k_full,
                            ),
                        };
                        return Ok(Some(QuantizedTensor::AffineInt4 {
                            qweight: qw,
                            scales: sc,
                            biases: bi,
                            group_size: detected_gs,
                            out_features: n_out,
                            in_features: k_in,
                        }));
                    }
                }
            }
        }

        let _ = QuantScheme::AwqInt4;
        Ok(None)
    }

    /// Loads an MLX-style quantized embedding/weight tensor (e.g. `model.embed_tokens.weight`) if
    /// companion `.scales` + `.biases` exist alongside `U32` packed weights.
    pub fn try_load_affine_quant_tensor(
        &self,
        weight_key: &str,
        quant_cfg: &QuantizationConfig,
        backend: &dyn ComputeBackend,
    ) -> Result<Option<QuantizedTensor>> {
        let Some(prefix) = weight_key.strip_suffix(".weight") else {
            return Ok(None);
        };
        if !self.contains(&format!("{prefix}.scales")) || !self.contains(&format!("{prefix}.biases")) {
            return Ok(None);
        }
        self.try_load_quantized_linear(prefix, quant_cfg, None, 0, 1, backend)
    }
}

fn parse_safetensors_dtype(s: &str) -> Result<DType> {
    match s {
        "F32" => Ok(DType::F32),
        "F16" => Ok(DType::F16),
        "BF16" => Ok(DType::BF16),
        "F8_E4M3" => Ok(DType::F8E4M3),
        "U8" => Ok(DType::U8),
        "I32" => Ok(DType::I32),
        "U32" => Ok(DType::U32),
        "I64" => Ok(DType::I64),
        other => Err(RinferError::FormatError(format!(
            "unsupported safetensors dtype '{other}'"
        ))),
    }
}
