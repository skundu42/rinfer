use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use image::imageops::FilterType;
use image::GenericImageView;
use rinfer_core::{Result, RinferError};

#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    /// Normalized CHW/patchified pixels ready for the vision encoder.
    pub pixels_f32: Vec<f32>,
    /// `(grid_t, grid_h, grid_w)` in patch units (before spatial merge).
    pub grid_thw: [usize; 3],
    pub width: usize,
    pub height: usize,
    /// Deterministic 128-bit content hash for APC KV prefix caching.
    pub mm_hash: u128,
}

/// Decodes raw image bytes or a `data:image/...;base64,...` URL string into raw bytes.
pub fn decode_image_source(src: &str) -> Result<Vec<u8>> {
    if let Some(rest) = src.strip_prefix("data:") {
        let (_, b64) = rest
            .split_once(";base64,")
            .ok_or_else(|| RinferError::InvalidArgument("invalid data: URL".into()))?;
        return BASE64
            .decode(b64.trim())
            .map_err(|e| RinferError::InvalidArgument(format!("base64 decode: {e}")));
    }
    let p = std::path::Path::new(src);
    if p.exists() {
        return Ok(std::fs::read(p)?);
    }
    Err(RinferError::InvalidArgument(format!(
        "image source not found or unsupported URL: {src}"
    )))
}

/// Computes a 128-bit content hash over image bytes for APC prefix caching.
pub fn hash_image_bytes(bytes: &[u8]) -> u128 {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x9e3779b97f4a7c15;
    for chunk in bytes.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        let v = u64::from_le_bytes(buf);
        h1 = (h1 ^ v).wrapping_mul(0xbf58476d1ce4e5b9);
        h1 ^= h1 >> 30;
        h2 = (h2 ^ v.rotate_left(17)).wrapping_mul(0x94d049bb133111eb);
        h2 ^= h2 >> 27;
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

/// Smart aspect-ratio-preserving resize to multiples of `factor` (`patch_size * spatial_merge_size`).
pub fn smart_resize(
    width: usize,
    height: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    let mut h_bar = ((height as f64 / factor as f64).round() as usize).max(1) * factor;
    let mut w_bar = ((width as f64 / factor as f64).round() as usize).max(1) * factor;
    let px = h_bar * w_bar;
    if px > max_pixels {
        let beta = (px as f64 / max_pixels as f64).sqrt();
        h_bar = ((height as f64 / beta / factor as f64).floor() as usize).max(1) * factor;
        w_bar = ((width as f64 / beta / factor as f64).floor() as usize).max(1) * factor;
    } else if px < min_pixels {
        let beta = (min_pixels as f64 / px as f64).sqrt();
        h_bar = ((height as f64 * beta / factor as f64).ceil() as usize).max(1) * factor;
        w_bar = ((width as f64 * beta / factor as f64).ceil() as usize).max(1) * factor;
    }
    (w_bar, h_bar)
}

/// Decodes and preprocesses an image into normalized RGB patches `[num_patches, C * temporal * ps * ps]`.
pub fn preprocess_image_patches(
    bytes: &[u8],
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
    min_pixels: usize,
    max_pixels: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<PreprocessedImage> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| RinferError::InvalidArgument(format!("invalid image bytes: {e}")))?;
    let (orig_w, orig_h) = img.dimensions();
    let factor = patch_size * spatial_merge_size.max(1);
    let (w, h) = smart_resize(
        orig_w as usize,
        orig_h as usize,
        factor,
        min_pixels,
        max_pixels,
    );
    let resized = img.resize_exact(w as u32, h as u32, FilterType::CatmullRom);
    let rgb = resized.to_rgb8();

    let grid_h = h / patch_size;
    let grid_w = w / patch_size;
    let merge = spatial_merge_size.max(1);
    let patch_dim = 3 * temporal_patch_size * patch_size * patch_size;
    let mut pixels_f32 = Vec::with_capacity(grid_h * grid_w * patch_dim);

    // Emit patches in spatial-merge-grouped order: (gh/merge, gw/merge, mh, mw)
    // matching Qwen2.5-VL / Qwen3-VL PatchMerger order!
    let mh_blocks = grid_h / merge;
    let mw_blocks = grid_w / merge;
    for bh in 0..mh_blocks {
        for bw in 0..mw_blocks {
            for mh in 0..merge {
                for mw in 0..merge {
                    let py = (bh * merge + mh) * patch_size;
                    let px = (bw * merge + mw) * patch_size;
                    for _t in 0..temporal_patch_size {
                        for c in 0..3 {
                            for dy in 0..patch_size {
                                for dx in 0..patch_size {
                                    let p = rgb.get_pixel((px + dx) as u32, (py + dy) as u32);
                                    let v = (p[c] as f32 / 255.0 - mean[c]) / std[c];
                                    pixels_f32.push(v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(PreprocessedImage {
        pixels_f32,
        grid_thw: [1, grid_h, grid_w],
        width: w,
        height: h,
        mm_hash: hash_image_bytes(bytes),
    })
}
