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

/// Decodes raw image bytes, local path, `file://` URL, `http://` URL, or `data:image/...;base64,...` URL.
pub fn decode_image_source(src: &str) -> Result<Vec<u8>> {
    if let Some(rest) = src.strip_prefix("data:") {
        let (_, b64) = rest
            .split_once(";base64,")
            .ok_or_else(|| RinferError::InvalidArgument("invalid data: URL".into()))?;
        return BASE64
            .decode(b64.trim())
            .map_err(|e| RinferError::InvalidArgument(format!("base64 decode: {e}")));
    }
    if let Some(file_path) = src.strip_prefix("file://") {
        let p = std::path::Path::new(file_path);
        if p.exists() {
            return Ok(std::fs::read(p)?);
        }
        return Err(RinferError::InvalidArgument(format!(
            "file:// image path not found: {file_path}"
        )));
    }
    if let Some(after_scheme) = src.strip_prefix("http://") {
        return fetch_http_image(after_scheme, src);
    }
    let p = std::path::Path::new(src);
    if p.exists() {
        return Ok(std::fs::read(p)?);
    }
    Err(RinferError::InvalidArgument(format!(
        "image source not found or unsupported URL: {src}"
    )))
}

fn fetch_http_image(after_scheme: &str, full_url: &str) -> Result<Vec<u8>> {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::Duration;

    let (host_port, path) = match after_scheme.split_once('/') {
        Some((hp, p)) => (hp, format!("/{p}")),
        None => (after_scheme, "/".to_string()),
    };
    let addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };
    let mut stream = TcpStream::connect(&addr)
        .map_err(|e| RinferError::InvalidArgument(format!("http fetch '{full_url}': {e}")))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host_port}\r\nAccept: image/*,*/*\r\nConnection: close\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| RinferError::InvalidArgument(format!("http write '{full_url}': {e}")))?;

    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| RinferError::InvalidArgument(format!("http read '{full_url}': {e}")))?;

    let split_pos = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| RinferError::InvalidArgument(format!("malformed HTTP response for '{full_url}'")))?;
    let headers = String::from_utf8_lossy(&raw[..split_pos]);
    let status_line = headers.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") && !status_line.ends_with(" 200") {
        return Err(RinferError::InvalidArgument(format!(
            "HTTP error fetching '{full_url}': {status_line}"
        )));
    }
    let body = &raw[split_pos + 4..];
    let is_chunked = headers
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    if is_chunked {
        let mut decoded = Vec::new();
        let mut cursor = 0usize;
        while cursor < body.len() {
            let Some(crlf) = body[cursor..].windows(2).position(|w| w == b"\r\n") else {
                break;
            };
            let hex_str = std::str::from_utf8(&body[cursor..cursor + crlf])
                .unwrap_or("0")
                .trim();
            let sz = usize::from_str_radix(hex_str, 16).unwrap_or(0);
            cursor += crlf + 2;
            if sz == 0 || cursor + sz > body.len() {
                break;
            }
            decoded.extend_from_slice(&body[cursor..cursor + sz]);
            cursor += sz + 2;
        }
        Ok(decoded)
    } else {
        Ok(body.to_vec())
    }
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

/// Decodes and preprocesses a single image into normalized RGB patches `[num_patches, C * temporal * ps * ps]`.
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
    preprocess_video_patches(
        &[bytes.to_vec()],
        patch_size,
        temporal_patch_size,
        spatial_merge_size,
        min_pixels,
        max_pixels,
        mean,
        std,
    )
}

/// Decodes and preprocesses 1 or more video frames into spatiotemporal patches
/// with `grid_t = frames.len().div_ceil(temporal_patch_size.max(1))` in spatial-merge-grouped order.
pub fn preprocess_video_patches(
    frames: &[Vec<u8>],
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
    min_pixels: usize,
    max_pixels: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<PreprocessedImage> {
    if frames.is_empty() {
        return Err(RinferError::InvalidArgument(
            "video frame list must not be empty".into(),
        ));
    }
    let first_img = image::load_from_memory(&frames[0])
        .map_err(|e| RinferError::InvalidArgument(format!("invalid image bytes: {e}")))?;
    let (orig_w, orig_h) = first_img.dimensions();
    let factor = patch_size * spatial_merge_size.max(1);
    let (w, h) = smart_resize(
        orig_w as usize,
        orig_h as usize,
        factor,
        min_pixels,
        max_pixels,
    );

    let mut rgb_frames = Vec::with_capacity(frames.len());
    let mut combined_hash_bytes = Vec::new();
    for (idx, fbytes) in frames.iter().enumerate() {
        combined_hash_bytes.extend_from_slice(&hash_image_bytes(fbytes).to_le_bytes());
        let img = if idx == 0 {
            first_img.clone()
        } else {
            image::load_from_memory(fbytes)
                .map_err(|e| RinferError::InvalidArgument(format!("invalid frame {idx}: {e}")))?
        };
        rgb_frames.push(
            img.resize_exact(w as u32, h as u32, FilterType::CatmullRom)
                .to_rgb8(),
        );
    }

    let tps = temporal_patch_size.max(1);
    while rgb_frames.len() % tps != 0 {
        if let Some(last) = rgb_frames.last().cloned() {
            rgb_frames.push(last);
        }
    }
    let grid_t = (rgb_frames.len() / tps).max(1);
    let grid_h = h / patch_size;
    let grid_w = w / patch_size;
    let merge = spatial_merge_size.max(1);
    let patch_dim = 3 * tps * patch_size * patch_size;
    let mut pixels_f32 = Vec::with_capacity(grid_t * grid_h * grid_w * patch_dim);

    let mh_blocks = grid_h / merge;
    let mw_blocks = grid_w / merge;
    for gt_idx in 0..grid_t {
        for bh in 0..mh_blocks {
            for bw in 0..mw_blocks {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let py = (bh * merge + mh) * patch_size;
                        let px = (bw * merge + mw) * patch_size;
                        for dt in 0..tps {
                            let rgb = &rgb_frames[gt_idx * tps + dt];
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
    }

    Ok(PreprocessedImage {
        pixels_f32,
        grid_thw: [grid_t, grid_h, grid_w],
        width: w,
        height: h,
        mm_hash: hash_image_bytes(&combined_hash_bytes),
    })
}
