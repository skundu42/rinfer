use memmap2::Mmap;
use rinfer_core::{ComputeBackend, DType, QuantScheme, QuantizedTensor, Result, RinferError, Shape, Tensor};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q4K = 12,
    Q6K = 14,
    BF16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            14 => Ok(Self::Q6K),
            30 => Ok(Self::BF16),
            other => Err(RinferError::FormatError(format!(
                "unsupported ggml tensor type {other}"
            ))),
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q8_0 => 32,
            Self::Q4K | Self::Q6K => 256,
        }
    }

    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }

    pub fn quant_scheme(self) -> Option<QuantScheme> {
        match self {
            Self::Q4_0 => Some(QuantScheme::GgufQ4_0),
            Self::Q4K => Some(QuantScheme::GgufQ4K),
            Self::Q6K => Some(QuantScheme::GgufQ6K),
            Self::Q8_0 => Some(QuantScheme::GgufQ8_0),
            Self::F32 | Self::F16 | Self::BF16 => None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::U8(v) => Some(*v as u64),
            GgufValue::U16(v) => Some(*v as u64),
            GgufValue::U32(v) => Some(*v as u64),
            GgufValue::U64(v) => Some(*v),
            GgufValue::I32(v) if *v >= 0 => Some(*v as u64),
            GgufValue::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::F32(v) => Some(*v),
            GgufValue::F64(v) => Some(*v as f32),
            GgufValue::U32(v) => Some(*v as f32),
            GgufValue::I32(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            GgufValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// Shape in row-major `[outer, ..., inner]` order (reversed from GGUF's `ne[]`).
    pub shape: Vec<usize>,
    pub ggml_type: GgmlType,
    pub byte_offset: usize,
    pub byte_len: usize,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            return Err(RinferError::FormatError("unexpected EOF in GGUF".into()));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_str(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        let b = self.read_bytes(len)?;
        std::str::from_utf8(b)
            .map(|s| s.to_string())
            .map_err(|e| RinferError::FormatError(format!("gguf utf8: {e}")))
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::Str(self.read_str()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()? as usize;
                let mut arr = Vec::with_capacity(len.min(65536));
                for _ in 0..len {
                    arr.push(self.read_value(elem_type)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(RinferError::FormatError(format!(
                "unknown GGUF metadata type {other}"
            ))),
        }
    }
}

/// Zero-copy memory-mapped GGUF v2/v3 file reader.
pub struct GgufArchive {
    mmap: Arc<Mmap>,
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub canonical_map: HashMap<String, String>,
    pub data_offset: usize,
}

impl GgufArchive {
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path)?;
        let mmap = unsafe { Mmap::map(&f)? };
        let mut cur = Cursor {
            data: &mmap,
            pos: 0,
        };
        let magic = cur.read_u32()?;
        if magic != GGUF_MAGIC {
            return Err(RinferError::FormatError(format!(
                "invalid GGUF magic {magic:#x}"
            )));
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(RinferError::FormatError(format!(
                "unsupported GGUF version {version}"
            )));
        }
        let tensor_count = cur.read_u64()? as usize;
        let kv_count = cur.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let k = cur.read_str()?;
            let vt = cur.read_u32()?;
            let v = cur.read_value(vt)?;
            metadata.insert(k, v);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;

        let mut raw_tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.read_str()?;
            let n_dims = cur.read_u32()? as usize;
            let mut ne = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                ne.push(cur.read_u64()? as usize);
            }
            // Reverse ne[] -> row-major shape
            ne.reverse();
            let ggml_type = GgmlType::from_u32(cur.read_u32()?)?;
            let rel_offset = cur.read_u64()? as usize;
            let numel: usize = ne.iter().product();
            let bs = ggml_type.block_size();
            let ts = ggml_type.type_size();
            let byte_len = (numel / bs) * ts;
            raw_tensors.push((name, ne, ggml_type, rel_offset, byte_len));
        }

        let data_offset = cur.pos.div_ceil(alignment) * alignment;
        let mut tensors = HashMap::with_capacity(tensor_count);
        let mut canonical_map = HashMap::with_capacity(tensor_count);

        for (name, shape, ggml_type, rel_offset, byte_len) in raw_tensors {
            let byte_offset = data_offset + rel_offset;
            if byte_offset + byte_len > mmap.len() {
                return Err(RinferError::FormatError(format!(
                    "GGUF tensor '{name}' exceeds file size"
                )));
            }
            if let Some(canon) = gguf_to_hf_name(&name) {
                canonical_map.insert(canon, name.clone());
            }
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    shape,
                    ggml_type,
                    byte_offset,
                    byte_len,
                },
            );
        }

        Ok(Self {
            mmap: Arc::new(mmap),
            version,
            metadata,
            tensors,
            canonical_map,
            data_offset,
        })
    }

    pub fn resolve_name<'a>(&'a self, name: &'a str) -> Option<&'a str> {
        if self.tensors.contains_key(name) {
            return Some(name);
        }
        self.canonical_map.get(name).map(|s| s.as_str())
    }

    pub fn arch(&self) -> &str {
        self.metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
    }

    pub fn load_dense_or_quant(
        &self,
        name: &str,
        row_range: Option<(usize, usize)>,
        backend: &dyn ComputeBackend,
    ) -> Result<EitherWeight> {
        let real = self
            .resolve_name(name)
            .ok_or_else(|| RinferError::FormatError(format!("missing GGUF tensor '{name}'")))?;
        let info = &self.tensors[real];

        let (start_row, end_row, full_rows) = if let Some((s, e)) = row_range {
            (s, e, info.shape[0])
        } else if !info.shape.is_empty() {
            (0, info.shape[0], info.shape[0])
        } else {
            (0, 1, 1)
        };

        let (slice_off, slice_len) = if row_range.is_some() && !info.shape.is_empty() {
            let row_bytes = info.byte_len / full_rows;
            (info.byte_offset + start_row * row_bytes, (end_row - start_row) * row_bytes)
        } else {
            (info.byte_offset, info.byte_len)
        };

        let mut out_shape = info.shape.clone();
        if !out_shape.is_empty() && row_range.is_some() {
            out_shape[0] = end_row - start_row;
        }

        let load_slice = |min_align: usize, shape: Shape, dtype: DType| -> Result<Tensor> {
            let owner: Arc<dyn std::any::Any + Send + Sync> = self.mmap.clone();
            unsafe {
                backend.from_mmap_slice(
                    owner,
                    self.mmap.as_ptr(),
                    self.mmap.len(),
                    slice_off,
                    slice_len,
                    min_align,
                    shape,
                    dtype,
                )
            }
        };

        match info.ggml_type {
            GgmlType::F32 => Ok(EitherWeight::Dense(load_slice(
                16,
                Shape::new(&out_shape)?,
                DType::F32,
            )?)),
            GgmlType::F16 => Ok(EitherWeight::Dense(load_slice(
                16,
                Shape::new(&out_shape)?,
                DType::F16,
            )?)),
            GgmlType::BF16 => Ok(EitherWeight::Dense(load_slice(
                16,
                Shape::new(&out_shape)?,
                DType::BF16,
            )?)),
            GgmlType::Q4_0 | GgmlType::Q4K | GgmlType::Q6K | GgmlType::Q8_0 => {
                if out_shape.len() != 2 {
                    return Err(RinferError::FormatError(format!(
                        "quantized GGUF tensor '{name}' expected 2D, got {:?}",
                        out_shape
                    )));
                }
                let out_f = out_shape[0];
                let in_f = out_shape[1];
                let buf_t = load_slice(4, Shape::new(&[slice_len])?, DType::U8)?;
                let qt = match info.ggml_type {
                    GgmlType::Q4_0 => QuantizedTensor::GgufQ4_0 {
                        data: buf_t.buffer,
                        out_features: out_f,
                        in_features: in_f,
                    },
                    GgmlType::Q4K => QuantizedTensor::GgufQ4K {
                        data: buf_t.buffer,
                        out_features: out_f,
                        in_features: in_f,
                    },
                    GgmlType::Q6K => QuantizedTensor::GgufQ6K {
                        data: buf_t.buffer,
                        out_features: out_f,
                        in_features: in_f,
                    },
                    GgmlType::Q8_0 => QuantizedTensor::GgufQ8_0 {
                        data: buf_t.buffer,
                        out_features: out_f,
                        in_features: in_f,
                    },
                    _ => unreachable!(),
                };
                Ok(EitherWeight::Quantized(qt))
            }
        }
    }
}

pub enum EitherWeight {
    Dense(Tensor),
    Quantized(QuantizedTensor),
}

/// Translates standard GGUF tensor names (`blk.N.*`) into HuggingFace canonical keys (`model.layers.N.*`).
pub fn gguf_to_hf_name(gguf_name: &str) -> Option<String> {
    match gguf_name {
        "token_embd.weight" => Some("model.embed_tokens.weight".into()),
        "output_norm.weight" => Some("model.norm.weight".into()),
        "output.weight" => Some("lm_head.weight".into()),
        _ => {
            let rest = gguf_name.strip_prefix("blk.")?;
            let (layer, tail) = rest.split_once('.')?;
            let suffix = match tail {
                "attn_norm.weight" => "input_layernorm.weight",
                "attn_q.weight" => "self_attn.q_proj.weight",
                "attn_q.bias" => "self_attn.q_proj.bias",
                "attn_k.weight" => "self_attn.k_proj.weight",
                "attn_k.bias" => "self_attn.k_proj.bias",
                "attn_v.weight" => "self_attn.v_proj.weight",
                "attn_v.bias" => "self_attn.v_proj.bias",
                "attn_output.weight" => "self_attn.o_proj.weight",
                "attn_q_norm.weight" => "self_attn.q_norm.weight",
                "attn_k_norm.weight" => "self_attn.k_norm.weight",
                "ffn_norm.weight" => "post_attention_layernorm.weight",
                "ffn_gate.weight" => "mlp.gate_proj.weight",
                "ffn_up.weight" => "mlp.up_proj.weight",
                "ffn_down.weight" => "mlp.down_proj.weight",
                _ => return None,
            };
            Some(format!("model.layers.{layer}.{suffix}"))
        }
    }
}
