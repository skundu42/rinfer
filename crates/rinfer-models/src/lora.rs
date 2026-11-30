use rinfer_core::{
    read_f32_elem, write_f32_elem, Communicator, ComputeBackend, DType, Result, RinferError, Shape,
    Tensor,
};
use rinfer_formats::{load_lora_weights, LoraTarget, LoraWeights};
use std::collections::HashMap;
use std::path::Path;

pub struct LoraPair {
    pub a: Tensor, // [rank, in_local]
    pub b: Tensor, // [out_local_or_full, rank]
    pub rank: usize,
}

pub struct LoadedLoraAdapter {
    pub id: u32,
    pub name: String,
    pub scaling: f32,
    pub layers: HashMap<(usize, LoraTarget), LoraPair>,
}

/// Multi-LoRA registry holding device-resident LoRA `(A, B)` pairs per layer and target.
#[derive(Default)]
pub struct LoraRegistry {
    adapters: HashMap<String, LoadedLoraAdapter>,
    id_to_name: HashMap<u32, String>,
    next_id: u32,
}

fn upload_and_cast(
    backend: &dyn ComputeBackend,
    bytes: &[u8],
    shape: &[usize],
    src_dt: DType,
    dst_dt: DType,
) -> Result<Tensor> {
    let t = backend.from_host_bytes(bytes, Shape::new(shape)?, src_dt)?;
    if src_dt == dst_dt {
        Ok(t)
    } else {
        let mut o = backend.alloc(Shape::new(shape)?, dst_dt)?;
        backend.cast_dtype(&t, &mut o)?;
        Ok(o)
    }
}

fn slice_tensor_rows(
    raw: &[u8],
    dt: DType,
    rows: usize,
    cols: usize,
    r0: usize,
    r_cnt: usize,
) -> Vec<u8> {
    let es = dt.size_bytes();
    let _ = rows;
    let start = r0 * cols * es;
    let end = (r0 + r_cnt) * cols * es;
    raw[start..end].to_vec()
}

fn slice_tensor_cols(raw: &[u8], dt: DType, rows: usize, cols: usize, c0: usize, c_cnt: usize) -> Vec<u8> {
    let es = dt.size_bytes();
    let mut out = Vec::with_capacity(rows * c_cnt * es);
    for r in 0..rows {
        let start = (r * cols + c0) * es;
        out.extend_from_slice(&raw[start..start + c_cnt * es]);
    }
    out
}

impl LoraRegistry {
    pub fn new() -> Self {
        Self {
            adapters: HashMap::new(),
            id_to_name: HashMap::new(),
            next_id: 1,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    pub fn resolve_id(&self, name: &str) -> Option<u32> {
        self.adapters.get(name).map(|a| a.id)
    }

    pub fn list(&self) -> Vec<String> {
        let mut v: Vec<String> = self.adapters.keys().cloned().collect();
        v.sort();
        v
    }

    pub fn get_by_id(&self, id: u32) -> Option<&LoadedLoraAdapter> {
        let name = self.id_to_name.get(&id)?;
        self.adapters.get(name)
    }

    pub fn unload(&mut self, name: &str) -> bool {
        if let Some(a) = self.adapters.remove(name) {
            self.id_to_name.remove(&a.id);
            true
        } else {
            false
        }
    }

    pub fn insert_loaded(&mut self, adapter: LoadedLoraAdapter) {
        if let Some(old) = self.adapters.remove(&adapter.name) {
            self.id_to_name.remove(&old.id);
        }
        self.id_to_name.insert(adapter.id, adapter.name.clone());
        self.adapters.insert(adapter.name.clone(), adapter);
    }

    pub fn alloc_id(&mut self) -> u32 {
        let id = self.next_id.max(1);
        self.next_id = id + 1;
        id
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_from_dir(
        &mut self,
        name: String,
        dir: &Path,
        backend: &dyn ComputeBackend,
        dst_dt: DType,
        start_layer: usize,
        end_layer: usize,
        tp_rank: usize,
        tp_size: usize,
    ) -> Result<u32> {
        let weights = load_lora_weights(dir)?;
        self.load_from_weights(
            name,
            &weights,
            backend,
            dst_dt,
            start_layer,
            end_layer,
            tp_rank,
            tp_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_from_weights(
        &mut self,
        name: String,
        weights: &LoraWeights,
        backend: &dyn ComputeBackend,
        dst_dt: DType,
        start_layer: usize,
        end_layer: usize,
        tp_rank: usize,
        tp_size: usize,
    ) -> Result<u32> {
        let scaling = weights.config.scaling();
        let tp_size = tp_size.max(1);
        let mut layers = HashMap::new();

        for (&(layer_idx, target), (raw_a, raw_b)) in &weights.pairs {
            if layer_idx < start_layer || layer_idx >= end_layer {
                continue;
            }
            if raw_a.shape.len() != 2 || raw_b.shape.len() != 2 {
                return Err(RinferError::ShapeMismatch(
                    "LoRA weights must be 2D matrices".into(),
                ));
            }
            let r = raw_a.shape[0];
            let in_full = raw_a.shape[1];
            let out_full = raw_b.shape[0];

            let (a_t, b_t) = if tp_size == 1 {
                (
                    upload_and_cast(backend, &raw_a.bytes, &[r, in_full], raw_a.dtype, dst_dt)?,
                    upload_and_cast(backend, &raw_b.bytes, &[out_full, r], raw_b.dtype, dst_dt)?,
                )
            } else {
                match target {
                    LoraTarget::OProj | LoraTarget::DownProj => {
                        let in_local = in_full / tp_size;
                        let a_sub = slice_tensor_cols(
                            &raw_a.bytes,
                            raw_a.dtype,
                            r,
                            in_full,
                            tp_rank * in_local,
                            in_local,
                        );
                        (
                            upload_and_cast(backend, &a_sub, &[r, in_local], raw_a.dtype, dst_dt)?,
                            upload_and_cast(backend, &raw_b.bytes, &[out_full, r], raw_b.dtype, dst_dt)?,
                        )
                    }
                    _ => {
                        let out_local = out_full / tp_size;
                        let b_sub = slice_tensor_rows(
                            &raw_b.bytes,
                            raw_b.dtype,
                            out_full,
                            r,
                            tp_rank * out_local,
                            out_local,
                        );
                        (
                            upload_and_cast(backend, &raw_a.bytes, &[r, in_full], raw_a.dtype, dst_dt)?,
                            upload_and_cast(backend, &b_sub, &[out_local, r], raw_b.dtype, dst_dt)?,
                        )
                    }
                }
            };

            layers.insert(
                (layer_idx, target),
                LoraPair {
                    a: a_t,
                    b: b_t,
                    rank: r,
                },
            );
        }

        let id = self.alloc_id();
        self.insert_loaded(LoadedLoraAdapter {
            id,
            name,
            scaling,
            layers,
        });
        Ok(id)
    }
}

/// Applies heterogeneous Multi-LoRA SGMV delta in place: `out += sum_a scaling_a * (x @ A_a^T) @ B_a^T`.
#[allow(clippy::too_many_arguments)]
pub fn apply_lora_sgmv(
    b: &dyn ComputeBackend,
    tp_comm: &dyn Communicator,
    lora_ids: Option<&[Option<u32>]>,
    registry: &LoraRegistry,
    layer_idx: usize,
    target: LoraTarget,
    x: &Tensor,
    out: &mut Tensor,
    row_parallel: bool,
) -> Result<()> {
    if registry.is_empty() {
        return Ok(());
    }
    let Some(ids) = lora_ids else {
        return Ok(());
    };
    let t = x.shape.dim(0)?;
    let in_dim = x.shape.dim(1)?;
    let out_dim = out.shape.dim(1)?;
    if t == 0 || ids.len() != t {
        return Ok(());
    }

    // Group token indices by active adapter id that actually targets `(layer_idx, target)`
    let mut by_adapter: HashMap<u32, Vec<u32>> = HashMap::new();
    for (ti, &aid_opt) in ids.iter().enumerate() {
        if let Some(aid) = aid_opt {
            if let Some(ad) = registry.get_by_id(aid) {
                if ad.layers.contains_key(&(layer_idx, target)) {
                    by_adapter.entry(aid).or_default().push(ti as u32);
                }
            }
        }
    }
    if by_adapter.is_empty() {
        return Ok(());
    }

    let dt = x.dtype;
    let mut rank_partial = if row_parallel && tp_comm.world_size() > 1 {
        Some(b.alloc_zeros(Shape::new(&[t, out_dim])?, dt)?)
    } else {
        None
    };

    for (aid, token_idx) in by_adapter {
        let Some(ad) = registry.get_by_id(aid) else {
            continue;
        };
        let Some(pair) = ad.layers.get(&(layer_idx, target)) else {
            continue;
        };
        let n_sub = token_idx.len();
        let idx_t = b.from_host_bytes(bytemuck::cast_slice(&token_idx), Shape::new(&[n_sub])?, DType::U32)?;
        let w_ones = vec![ad.scaling; n_sub];
        let w_t = b.from_host_bytes(bytemuck::cast_slice(&w_ones), Shape::new(&[n_sub])?, DType::F32)?;

        let x_sub = if n_sub == t && token_idx.iter().enumerate().all(|(i, &idx)| i as u32 == idx) {
            x.clone()
        } else {
            let mut sx = b.alloc(Shape::new(&[n_sub, in_dim])?, dt)?;
            b.select_rows(x, &idx_t, &mut sx)?;
            sx
        };

        let mut tmp = b.alloc(Shape::new(&[n_sub, pair.rank])?, dt)?;
        b.matmul(&x_sub, &pair.a, &mut tmp)?;
        let mut delta = b.alloc(Shape::new(&[n_sub, out_dim])?, dt)?;
        b.matmul(&tmp, &pair.b, &mut delta)?;

        if let Some(ref mut rp) = rank_partial {
            b.scatter_add_weighted(&delta, &idx_t, &w_t, rp)?;
        } else {
            b.scatter_add_weighted(&delta, &idx_t, &w_t, out)?;
        }
    }

    if let Some(mut rp) = rank_partial {
        tp_comm.all_reduce_sum(b, &mut rp)?;
        b.add_inplace(out, &rp)?;
    }

    let _ = (read_f32_elem, write_f32_elem);
    Ok(())
}
