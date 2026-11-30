use crate::preprocess::{decode_image_source, hash_image_bytes};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use rinfer_core::{
    read_f32_elem, write_f32_elem, ComputeBackend, Conv2dParams, DType, Result, RinferError, Shape,
    Tensor,
};
use rinfer_formats::WeightSource;
use rinfer_models::{AudioEncoder, EncodedAudio};
use serde::Deserialize;
use std::f32::consts::PI;
use std::path::Path;

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 400;
pub const FFT_SIZE: usize = 512;
pub const HOP_LENGTH: usize = 160;

/// Decodes raw audio bytes, data URL, base64 string, `file://`, `http://`, or local path.
pub fn decode_audio_source(src: &str) -> Result<Vec<u8>> {
    if src.starts_with("data:")
        || src.starts_with("file://")
        || src.starts_with("http://")
        || Path::new(src).exists()
    {
        return decode_image_source(src);
    }
    BASE64
        .decode(src.trim())
        .map_err(|e| RinferError::InvalidArgument(format!("audio base64 decode: {e}")))
}

/// Encodes mono f32 samples `[-1.0, 1.0]` as a standard 16-bit PCM WAV byte vector.
pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

/// Decodes a RIFF/WAVE audio buffer (PCM 8/16/24/32-bit or IEEE float32, any channel count/rate)
/// into mono `f32` samples resampled to `16,000 Hz`.
pub fn decode_wav_mono_16k(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(RinferError::InvalidArgument(
            "expected RIFF/WAVE audio file".into(),
        ));
    }
    let mut cursor = 12usize;
    let mut audio_format = 1u16;
    let mut num_channels = 1u16;
    let mut sample_rate = SAMPLE_RATE as u32;
    let mut bits_per_sample = 16u16;
    let mut pcm_data: Option<&[u8]> = None;

    while cursor + 8 <= bytes.len() {
        let id = &bytes[cursor..cursor + 4];
        let size = u32::from_le_bytes([
            bytes[cursor + 4],
            bytes[cursor + 5],
            bytes[cursor + 6],
            bytes[cursor + 7],
        ]) as usize;
        let payload_start = cursor + 8;
        let payload_end = (payload_start + size).min(bytes.len());
        if id == b"fmt " && payload_end - payload_start >= 16 {
            let p = &bytes[payload_start..payload_end];
            audio_format = u16::from_le_bytes([p[0], p[1]]);
            num_channels = u16::from_le_bytes([p[2], p[3]]).max(1);
            sample_rate = u32::from_le_bytes([p[4], p[5], p[6], p[7]]).max(1);
            bits_per_sample = u16::from_le_bytes([p[14], p[15]]);
        } else if id == b"data" {
            pcm_data = Some(&bytes[payload_start..payload_end]);
            break;
        }
        cursor = payload_start + size + (size & 1);
    }

    let data = pcm_data
        .ok_or_else(|| RinferError::InvalidArgument("WAV missing data chunk".into()))?;
    let ch = num_channels as usize;
    let bps = (bits_per_sample / 8) as usize;
    if bps == 0 {
        return Err(RinferError::InvalidArgument("invalid WAV bits_per_sample=0".into()));
    }
    let frame_stride = ch * bps;
    let num_frames = data.len() / frame_stride.max(1);
    let mut mono = Vec::with_capacity(num_frames);

    for f in 0..num_frames {
        let mut acc = 0.0f32;
        for c in 0..ch {
            let off = f * frame_stride + c * bps;
            let val = match (audio_format, bits_per_sample) {
                (1, 8) => (data[off] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([data[off], data[off + 1]]) as f32 / 32768.0,
                (1, 24) => {
                    let sign = if data[off + 2] & 0x80 != 0 { 0xFFu8 } else { 0u8 };
                    let v = i32::from_le_bytes([data[off], data[off + 1], data[off + 2], sign]);
                    v as f32 / 8_388_608.0
                }
                (1, 32) => {
                    i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
                        as f32
                        / 2_147_483_648.0
                }
                (3, 32) => {
                    f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
                }
                _ => {
                    return Err(RinferError::Unsupported(format!(
                        "unsupported WAV format={audio_format}, bits={bits_per_sample}"
                    )))
                }
            };
            acc += val;
        }
        mono.push(acc / ch as f32);
    }

    if sample_rate as usize == SAMPLE_RATE || mono.is_empty() {
        return Ok(mono);
    }

    let out_len =
        ((mono.len() as f64) * (SAMPLE_RATE as f64 / sample_rate as f64)).round() as usize;
    let out_len = out_len.max(1);
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * (sample_rate as f64 / SAMPLE_RATE as f64);
        let idx = (pos.floor() as usize).min(mono.len() - 1);
        let next = (idx + 1).min(mono.len() - 1);
        let frac = (pos - idx as f64) as f32;
        resampled.push(mono[idx] * (1.0 - frac) + mono[next] * frac);
    }
    Ok(resampled)
}

/// Iterative in-place Radix-2 Cooley-Tukey FFT (`len` must be a power of 2).
fn fft_radix2(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = -2.0 * PI / (len as f32);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        for start in (0..n).step_by(len) {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let t_re = re[start + k + half] * w_re - im[start + k + half] * w_im;
                let t_im = re[start + k + half] * w_im + im[start + k + half] * w_re;
                re[start + k] = u_re + t_re;
                im[start + k] = u_im + t_im;
                re[start + k + half] = u_re - t_re;
                im[start + k + half] = u_im - t_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
        }
        len <<= 1;
    }
}

fn hz_to_mel_slaney(hz: f32) -> f32 {
    let f_min = 0.0f32;
    let f_sp = 200.0f32 / 3.0f32;
    let min_log_hz = 1000.0f32;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f32).ln() / 27.0f32;
    if hz >= min_log_hz {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    } else {
        (hz - f_min) / f_sp
    }
}

fn mel_to_hz_slaney(mel: f32) -> f32 {
    let f_min = 0.0f32;
    let f_sp = 200.0f32 / 3.0f32;
    let min_log_hz = 1000.0f32;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f32).ln() / 27.0f32;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        f_min + f_sp * mel
    }
}

fn build_mel_filterbank(num_mels: usize, n_freqs: usize, sr: usize) -> Vec<f32> {
    let f_max = (sr as f32) * 0.5;
    let mel_min = hz_to_mel_slaney(0.0);
    let mel_max = hz_to_mel_slaney(f_max);
    let mel_pts: Vec<f32> = (0..(num_mels + 2))
        .map(|i| mel_to_hz_slaney(mel_min + (mel_max - mel_min) * (i as f32) / ((num_mels + 1) as f32)))
        .collect();
    let fft_freqs: Vec<f32> = (0..n_freqs)
        .map(|k| (k as f32) * (sr as f32) / (FFT_SIZE as f32))
        .collect();

    let mut fb = vec![0.0f32; num_mels * n_freqs];
    for m in 0..num_mels {
        let lower = mel_pts[m];
        let center = mel_pts[m + 1];
        let upper = mel_pts[m + 2];
        let enorm = 2.0 / (upper - lower).max(1e-12);
        for k in 0..n_freqs {
            let f = fft_freqs[k];
            let up_slope = (f - lower) / (center - lower).max(1e-12);
            let down_slope = (upper - f) / (upper - center).max(1e-12);
            fb[m * n_freqs + k] = up_slope.min(down_slope).max(0.0) * enorm;
        }
    }
    fb
}

/// Computes Whisper-compatible normalized log10-mel spectrogram `[num_mel_bins, n_frames]`
/// over mono `16,000 Hz` samples using Hann window (`N_FFT=400`, `HOP=160`) and `FFT_SIZE=512`.
pub fn compute_log_mel_spectrogram(samples: &[f32], num_mel_bins: usize) -> (Vec<f32>, usize) {
    let n_freqs = FFT_SIZE / 2 + 1;
    let hann: Vec<f32> = (0..N_FFT)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f32) / (N_FFT as f32)).cos()))
        .collect();
    let fb = build_mel_filterbank(num_mel_bins, n_freqs, SAMPLE_RATE);

    let padded_len = samples.len() + N_FFT;
    let half_pad = N_FFT / 2;
    let mut padded = vec![0.0f32; padded_len];
    if !samples.is_empty() {
        let end = (half_pad + samples.len()).min(padded_len);
        padded[half_pad..end].copy_from_slice(&samples[..(end - half_pad)]);
    }

    let n_frames = ((padded_len.saturating_sub(N_FFT)) / HOP_LENGTH).max(1);
    let mut mel = vec![0.0f32; num_mel_bins * n_frames];
    let mut re = vec![0.0f32; FFT_SIZE];
    let mut im = vec![0.0f32; FFT_SIZE];
    let mut power = vec![0.0f32; n_freqs];

    for t in 0..n_frames {
        let start = t * HOP_LENGTH;
        re.fill(0.0);
        im.fill(0.0);
        for i in 0..N_FFT {
            if start + i < padded.len() {
                re[i] = padded[start + i] * hann[i];
            }
        }
        fft_radix2(&mut re, &mut im);
        for k in 0..n_freqs {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }
        for m in 0..num_mel_bins {
            let row = &fb[m * n_freqs..(m + 1) * n_freqs];
            let mut sum = 0.0f32;
            for (k, &p) in power.iter().enumerate() {
                sum += row[k] * p;
            }
            mel[m * n_frames + t] = sum.max(1e-10).log10();
        }
    }

    let max_val = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let floor = max_val - 8.0;
    for v in &mut mel {
        *v = (v.max(floor) + 4.0) / 4.0;
    }
    (mel, n_frames)
}

#[derive(Debug, Clone, Deserialize)]
pub struct WhisperAudioConfig {
    #[serde(default = "def_mels")]
    pub num_mel_bins: usize,
    #[serde(default = "def_d_model")]
    pub d_model: usize,
    #[serde(default = "def_enc_layers")]
    pub encoder_layers: usize,
    #[serde(default = "def_heads")]
    pub encoder_attention_heads: usize,
    #[serde(default = "def_ffn")]
    pub encoder_ffn_dim: usize,
    #[serde(default = "def_max_pos")]
    pub max_source_positions: usize,
    #[serde(default)]
    pub out_hidden_size: Option<usize>,
}

fn def_mels() -> usize { 80 }
fn def_d_model() -> usize { 384 }
fn def_enc_layers() -> usize { 4 }
fn def_heads() -> usize { 6 }
fn def_ffn() -> usize { 1536 }
fn def_max_pos() -> usize { 1500 }

struct WhisperDense {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl WhisperDense {
    fn forward(&self, b: &dyn ComputeBackend, x: &Tensor, out: &mut Tensor) -> Result<()> {
        b.matmul(x, &self.weight, out)?;
        if let Some(bias) = &self.bias {
            b.add_bias_inplace(out, bias)?;
        }
        Ok(())
    }
}

struct WhisperEncoderLayer {
    self_attn_norm_w: Tensor,
    self_attn_norm_b: Option<Tensor>,
    q_proj: WhisperDense,
    k_proj: WhisperDense,
    v_proj: WhisperDense,
    out_proj: WhisperDense,
    ffn_norm_w: Tensor,
    ffn_norm_b: Option<Tensor>,
    fc1: WhisperDense,
    fc2: WhisperDense,
}

/// Whisper / Qwen2-Audio Convolutional + Transformer Audio Encoder.
pub struct WhisperAudioEncoder {
    pub cfg: WhisperAudioConfig,
    conv1_w: Tensor, // [d_model, num_mel_bins, 1, 3]
    conv1_b: Option<Tensor>,
    conv2_w: Tensor, // [d_model, d_model, 1, 3]
    conv2_b: Option<Tensor>,
    embed_positions: Tensor, // [max_source_positions, d_model]
    layers: Vec<WhisperEncoderLayer>,
    layer_norm_w: Tensor,
    layer_norm_b: Option<Tensor>,
    projector: Option<WhisperDense>,
    compute_dtype: DType,
}

fn build_sinusoidal_pos(max_len: usize, d_model: usize) -> Vec<f32> {
    let half = d_model / 2;
    let log_timescale = (10_000.0f32).ln() / (half.max(1).saturating_sub(1).max(1) as f32);
    let mut out = vec![0.0f32; max_len * d_model];
    for p in 0..max_len {
        for i in 0..half {
            let inv = (-(i as f32) * log_timescale).exp();
            let ang = (p as f32) * inv;
            out[p * d_model + i] = ang.sin();
            out[p * d_model + half + i] = ang.cos();
        }
    }
    out
}

fn load_cast(source: &WeightSource, name: &str, backend: &dyn ComputeBackend, dt: DType) -> Result<Tensor> {
    let t = source.load_tensor(name, backend)?;
    if t.dtype == dt {
        return Ok(t);
    }
    let mut dst = backend.alloc(t.shape, dt)?;
    backend.cast_dtype(&t, &mut dst)?;
    Ok(dst)
}

fn make_det(backend: &dyn ComputeBackend, seed: u64, dims: &[usize], scale: f32, dt: DType) -> Result<Tensor> {
    let n: usize = dims.iter().product();
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
        vals.push(u * scale);
    }
    let f32_t = backend.from_host_bytes(bytemuck::cast_slice(&vals), Shape::new(dims)?, DType::F32)?;
    if dt == DType::F32 {
        Ok(f32_t)
    } else {
        let mut dst = backend.alloc(Shape::new(dims)?, dt)?;
        backend.cast_dtype(&f32_t, &mut dst)?;
        Ok(dst)
    }
}

fn make_const(backend: &dyn ComputeBackend, val: f32, dims: &[usize], dt: DType) -> Result<Tensor> {
    let n: usize = dims.iter().product();
    let vals = vec![val; n];
    let f32_t = backend.from_host_bytes(bytemuck::cast_slice(&vals), Shape::new(dims)?, DType::F32)?;
    if dt == DType::F32 {
        Ok(f32_t)
    } else {
        let mut dst = backend.alloc(Shape::new(dims)?, dt)?;
        backend.cast_dtype(&f32_t, &mut dst)?;
        Ok(dst)
    }
}

impl WhisperAudioEncoder {
    pub fn from_synthetic(
        cfg: WhisperAudioConfig,
        backend: &dyn ComputeBackend,
        dt: DType,
    ) -> Result<Self> {
        let d = cfg.d_model;
        let conv1_w = make_det(backend, 11, &[d, cfg.num_mel_bins, 1, 3], 0.04, dt)?;
        let conv1_b = Some(make_const(backend, 0.0, &[d], dt)?);
        let conv2_w = make_det(backend, 12, &[d, d, 1, 3], 0.04, dt)?;
        let conv2_b = Some(make_const(backend, 0.0, &[d], dt)?);

        let sin_pos = build_sinusoidal_pos(cfg.max_source_positions, d);
        let pos_f32 = backend.from_host_bytes(
            bytemuck::cast_slice(&sin_pos),
            Shape::new(&[cfg.max_source_positions, d])?,
            DType::F32,
        )?;
        let embed_positions = if dt == DType::F32 {
            pos_f32
        } else {
            let mut p = backend.alloc(pos_f32.shape, dt)?;
            backend.cast_dtype(&pos_f32, &mut p)?;
            p
        };

        let mut layers = Vec::with_capacity(cfg.encoder_layers);
        for l in 0..cfg.encoder_layers {
            let s = (l as u64 + 1) * 500;
            let dense = |off: u64, rows: usize, cols: usize| -> Result<WhisperDense> {
                Ok(WhisperDense {
                    weight: make_det(backend, s + off, &[rows, cols], 0.04, dt)?,
                    bias: Some(make_const(backend, 0.0, &[rows], dt)?),
                })
            };
            layers.push(WhisperEncoderLayer {
                self_attn_norm_w: make_const(backend, 1.0, &[d], dt)?,
                self_attn_norm_b: Some(make_const(backend, 0.0, &[d], dt)?),
                q_proj: dense(1, d, d)?,
                k_proj: dense(2, d, d)?,
                v_proj: dense(3, d, d)?,
                out_proj: dense(4, d, d)?,
                ffn_norm_w: make_const(backend, 1.0, &[d], dt)?,
                ffn_norm_b: Some(make_const(backend, 0.0, &[d], dt)?),
                fc1: dense(5, cfg.encoder_ffn_dim, d)?,
                fc2: dense(6, d, cfg.encoder_ffn_dim)?,
            });
        }

        let projector = match cfg.out_hidden_size {
            Some(oh) => Some(WhisperDense {
                weight: make_det(backend, 9001, &[oh, d], 0.04, dt)?,
                bias: Some(make_const(backend, 0.0, &[oh], dt)?),
            }),
            None => None,
        };

        Ok(Self {
            cfg,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            embed_positions,
            layers,
            layer_norm_w: make_const(backend, 1.0, &[d], dt)?,
            layer_norm_b: Some(make_const(backend, 0.0, &[d], dt)?),
            projector,
            compute_dtype: dt,
        })
    }

    pub fn load(
        cfg: WhisperAudioConfig,
        source: &WeightSource,
        backend: &dyn ComputeBackend,
        dt: DType,
    ) -> Result<Self> {
        let pfx = if source.contains("audio_tower.conv1.weight") {
            "audio_tower"
        } else if source.contains("model.encoder.conv1.weight") {
            "model.encoder"
        } else {
            "encoder"
        };
        let d = cfg.d_model;
        let conv1_raw = load_cast(source, &format!("{pfx}.conv1.weight"), backend, dt)?;
        let conv1_w = conv1_raw.view_reshape(&[d, cfg.num_mel_bins, 1, 3])?;
        let conv1_b = if source.contains(&format!("{pfx}.conv1.bias")) {
            Some(load_cast(source, &format!("{pfx}.conv1.bias"), backend, dt)?)
        } else {
            None
        };
        let conv2_raw = load_cast(source, &format!("{pfx}.conv2.weight"), backend, dt)?;
        let conv2_w = conv2_raw.view_reshape(&[d, d, 1, 3])?;
        let conv2_b = if source.contains(&format!("{pfx}.conv2.bias")) {
            Some(load_cast(source, &format!("{pfx}.conv2.bias"), backend, dt)?)
        } else {
            None
        };

        let embed_positions = if source.contains(&format!("{pfx}.embed_positions.weight")) {
            load_cast(source, &format!("{pfx}.embed_positions.weight"), backend, dt)?
        } else {
            let sin_pos = build_sinusoidal_pos(cfg.max_source_positions, d);
            let p_f32 = backend.from_host_bytes(
                bytemuck::cast_slice(&sin_pos),
                Shape::new(&[cfg.max_source_positions, d])?,
                DType::F32,
            )?;
            if dt == DType::F32 {
                p_f32
            } else {
                let mut out = backend.alloc(p_f32.shape, dt)?;
                backend.cast_dtype(&p_f32, &mut out)?;
                out
            }
        };

        let ld = |name: &str| -> Result<WhisperDense> {
            let weight = load_cast(source, &format!("{name}.weight"), backend, dt)?;
            let bias = if source.contains(&format!("{name}.bias")) {
                Some(load_cast(source, &format!("{name}.bias"), backend, dt)?)
            } else {
                None
            };
            Ok(WhisperDense { weight, bias })
        };

        let mut layers = Vec::with_capacity(cfg.encoder_layers);
        for i in 0..cfg.encoder_layers {
            let lp = format!("{pfx}.layers.{i}");
            layers.push(WhisperEncoderLayer {
                self_attn_norm_w: load_cast(source, &format!("{lp}.self_attn_layer_norm.weight"), backend, dt)?,
                self_attn_norm_b: if source.contains(&format!("{lp}.self_attn_layer_norm.bias")) {
                    Some(load_cast(source, &format!("{lp}.self_attn_layer_norm.bias"), backend, dt)?)
                } else {
                    None
                },
                q_proj: ld(&format!("{lp}.self_attn.q_proj"))?,
                k_proj: ld(&format!("{lp}.self_attn.k_proj"))?,
                v_proj: ld(&format!("{lp}.self_attn.v_proj"))?,
                out_proj: ld(&format!("{lp}.self_attn.out_proj"))?,
                ffn_norm_w: load_cast(source, &format!("{lp}.final_layer_norm.weight"), backend, dt)?,
                ffn_norm_b: if source.contains(&format!("{lp}.final_layer_norm.bias")) {
                    Some(load_cast(source, &format!("{lp}.final_layer_norm.bias"), backend, dt)?)
                } else {
                    None
                },
                fc1: ld(&format!("{lp}.fc1"))?,
                fc2: ld(&format!("{lp}.fc2"))?,
            });
        }

        let layer_norm_w = load_cast(source, &format!("{pfx}.layer_norm.weight"), backend, dt)?;
        let layer_norm_b = if source.contains(&format!("{pfx}.layer_norm.bias")) {
            Some(load_cast(source, &format!("{pfx}.layer_norm.bias"), backend, dt)?)
        } else {
            None
        };

        let projector = if source.contains("multi_modal_projector.linear.weight") {
            Some(ld("multi_modal_projector.linear")?)
        } else {
            None
        };

        Ok(Self {
            cfg,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            embed_positions,
            layers,
            layer_norm_w,
            layer_norm_b,
            projector,
            compute_dtype: dt,
        })
    }

    pub fn forward_mel(&self, mel: &[f32], n_frames: usize, backend: &dyn ComputeBackend) -> Result<(Vec<f32>, usize)> {
        let dt = self.compute_dtype;
        let d = self.cfg.d_model;
        let n_mels = self.cfg.num_mel_bins;
        if n_frames == 0 || mel.len() < n_mels * n_frames {
            return Err(RinferError::InvalidArgument("invalid mel input".into()));
        }

        backend.begin_step()?;
        let mel_f32 = backend.from_host_bytes(
            bytemuck::cast_slice(&mel[..n_mels * n_frames]),
            Shape::new(&[1, n_mels, 1, n_frames])?,
            DType::F32,
        )?;
        let mel_in = if dt == DType::F32 {
            mel_f32
        } else {
            let mut m = backend.alloc(mel_f32.shape, dt)?;
            backend.cast_dtype(&mel_f32, &mut m)?;
            m
        };

        // Conv1 (stride=1, pad=1) + GELU
        let mut c1 = backend.alloc(Shape::new(&[1, d, 1, n_frames])?, dt)?;
        backend.conv2d(
            &mel_in,
            &self.conv1_w,
            self.conv1_b.as_ref(),
            Conv2dParams {
                stride: [1, 1],
                padding: [0, 1],
                dilation: [1, 1],
                groups: 1,
            },
            &mut c1,
        )?;
        backend.gelu_inplace(&mut c1, true)?;

        // Conv2 (stride=2, pad=1) + GELU -> out_len = (n_frames + 2 - 3)/2 + 1 = (n_frames - 1)/2 + 1
        let out_frames = (n_frames + 2 - 3) / 2 + 1;
        let mut c2 = backend.alloc(Shape::new(&[1, d, 1, out_frames])?, dt)?;
        backend.conv2d(
            &c1,
            &self.conv2_w,
            self.conv2_b.as_ref(),
            Conv2dParams {
                stride: [1, 2],
                padding: [0, 1],
                dilation: [1, 1],
                groups: 1,
            },
            &mut c2,
        )?;
        backend.gelu_inplace(&mut c2, true)?;

        // Transpose [1, d, 1, out_frames] -> [out_frames, d]
        backend.end_step_and_sync()?;
        let c2_raw = backend.copy_to_host(&c2)?;
        let mut h_bytes = vec![0u8; out_frames * d * dt.size_bytes()];
        for t in 0..out_frames {
            for ch in 0..d {
                let v = read_f32_elem(&c2_raw, ch * out_frames + t, dt);
                write_f32_elem(&mut h_bytes, t * d + ch, dt, v);
            }
        }
        backend.begin_step()?;
        let mut hidden = backend.from_host_bytes(&h_bytes, Shape::new(&[out_frames, d])?, dt)?;

        // Add sinusoidal/learned positional embeddings
        let pos_len = out_frames.min(self.cfg.max_source_positions);
        let pos_slice = self.embed_positions.slice_outer(0, pos_len)?;
        if pos_len == out_frames {
            backend.add_inplace(&mut hidden, &pos_slice)?;
        } else {
            let mut h_sub = hidden.slice_outer(0, pos_len)?;
            backend.add_inplace(&mut h_sub, &pos_slice)?;
        }

        let n_heads = self.cfg.encoder_attention_heads;
        let head_dim = d / n_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut norm_buf = backend.alloc(Shape::new(&[out_frames, d])?, dt)?;
        let mut q = backend.alloc(Shape::new(&[out_frames, d])?, dt)?;
        let mut k = backend.alloc(Shape::new(&[out_frames, d])?, dt)?;
        let mut v = backend.alloc(Shape::new(&[out_frames, d])?, dt)?;
        let mut attn_out_4d = backend.alloc(Shape::new(&[1, out_frames, n_heads, head_dim])?, dt)?;
        let mut o_out = backend.alloc(Shape::new(&[out_frames, d])?, dt)?;
        let mut fc1_out = backend.alloc(Shape::new(&[out_frames, self.cfg.encoder_ffn_dim])?, dt)?;
        let mut fc2_out = backend.alloc(Shape::new(&[out_frames, d])?, dt)?;

        for layer in &self.layers {
            backend.layer_norm(
                &hidden,
                Some(&layer.self_attn_norm_w),
                layer.self_attn_norm_b.as_ref(),
                1e-5,
                &mut norm_buf,
            )?;
            layer.q_proj.forward(backend, &norm_buf, &mut q)?;
            layer.k_proj.forward(backend, &norm_buf, &mut k)?;
            layer.v_proj.forward(backend, &norm_buf, &mut v)?;

            let q_4d = q.view_reshape(&[1, out_frames, n_heads, head_dim])?;
            let k_4d = k.view_reshape(&[1, out_frames, n_heads, head_dim])?;
            let v_4d = v.view_reshape(&[1, out_frames, n_heads, head_dim])?;
            backend.full_attention(&q_4d, &k_4d, &v_4d, scale, false, &mut attn_out_4d)?;

            let attn_2d = attn_out_4d.view_reshape(&[out_frames, d])?;
            layer.out_proj.forward(backend, &attn_2d, &mut o_out)?;
            backend.add_inplace(&mut hidden, &o_out)?;

            backend.layer_norm(
                &hidden,
                Some(&layer.ffn_norm_w),
                layer.ffn_norm_b.as_ref(),
                1e-5,
                &mut norm_buf,
            )?;
            layer.fc1.forward(backend, &norm_buf, &mut fc1_out)?;
            backend.gelu_inplace(&mut fc1_out, true)?;
            layer.fc2.forward(backend, &fc1_out, &mut fc2_out)?;
            backend.add_inplace(&mut hidden, &fc2_out)?;
        }

        backend.layer_norm(
            &hidden,
            Some(&self.layer_norm_w),
            self.layer_norm_b.as_ref(),
            1e-5,
            &mut norm_buf,
        )?;

        let final_t = if let Some(proj) = &self.projector {
            let out_dim = proj.weight.shape.dim(0)?;
            let mut p = backend.alloc(Shape::new(&[out_frames, out_dim])?, dt)?;
            proj.forward(backend, &norm_buf, &mut p)?;
            p
        } else {
            norm_buf
        };

        let out_dim = final_t.shape.dim(1)?;
        let out_f32 = if final_t.dtype == DType::F32 {
            final_t
        } else {
            let mut f = backend.alloc(Shape::new(&[out_frames, out_dim])?, DType::F32)?;
            backend.cast_dtype(&final_t, &mut f)?;
            f
        };
        backend.end_step_and_sync()?;
        let bytes = backend.copy_to_host(&out_f32)?;
        Ok((bytemuck::cast_slice(&bytes).to_vec(), out_frames))
    }

    pub fn try_load_from_dir(
        dir: &Path,
        source: &WeightSource,
        backend: &dyn ComputeBackend,
        compute_dtype: DType,
    ) -> Result<Option<Self>> {
        let cfg_path = dir.join("config.json");
        if !cfg_path.exists() {
            return Ok(None);
        }
        let root: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path)?).unwrap_or_default();
        let mt = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let audio_val = if let Some(ac) = root.get("audio_config") {
            ac.clone()
        } else if mt.contains("whisper") {
            root.clone()
        } else {
            return Ok(None);
        };
        let mut acfg: WhisperAudioConfig = serde_json::from_value(audio_val)
            .map_err(|e| RinferError::ConfigError(format!("audio_config: {e}")))?;
        if acfg.out_hidden_size.is_none() {
            acfg.out_hidden_size = root
                .get("text_config")
                .and_then(|t| t.get("hidden_size"))
                .and_then(|h| h.as_u64())
                .map(|v| v as usize);
        }
        Ok(Some(Self::load(acfg, source, backend, compute_dtype)?))
    }
}

impl AudioEncoder for WhisperAudioEncoder {
    fn encode_audio(&self, audios_bytes: &[Vec<u8>], backend: &dyn ComputeBackend) -> Result<EncodedAudio> {
        let mut all_emb = Vec::new();
        let mut total_frames = 0usize;
        let mut hashes = Vec::with_capacity(audios_bytes.len());
        for bytes in audios_bytes {
            let samples = decode_wav_mono_16k(bytes)?;
            let (mel, n_frames) = compute_log_mel_spectrogram(&samples, self.cfg.num_mel_bins);
            let (emb, out_frames) = self.forward_mel(&mel, n_frames, backend)?;
            all_emb.extend_from_slice(&emb);
            total_frames += out_frames;
            hashes.push(hash_image_bytes(bytes));
        }
        Ok(EncodedAudio {
            embeddings_f32: all_emb,
            num_frames: total_frames,
            mm_hashes: hashes,
        })
    }
}
