use crate::engine::EngineHandle;
use crate::sampler::SamplingParams;
use crate::scheduler::StreamDelta;
use rinfer_core::{Result, RinferError};
use rinfer_kv::SeqHybridState;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngineRole {
    #[default]
    Standalone,
    Prefill,
    Decode,
}

impl EngineRole {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "standalone" | "" => Ok(Self::Standalone),
            "prefill" | "p" => Ok(Self::Prefill),
            "decode" | "d" => Ok(Self::Decode),
            other => Err(RinferError::InvalidArgument(format!(
                "unknown --role '{other}' (expected standalone|prefill|decode)"
            ))),
        }
    }
}

/// Wire payload transferred over TCP from a Prefill node to a Decode node.
#[derive(Debug, Clone)]
pub struct DisaggKvTransfer {
    pub prompt_tokens: Vec<u32>,
    pub first_token: u32,
    pub block_size: usize,
    pub kv_blocks_per_layer: Vec<(Vec<u8>, Vec<u8>)>,
    pub hybrid_state: Option<SeqHybridState>,
}

impl DisaggKvTransfer {
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(self.prompt_tokens.len() as u32).to_le_bytes());
        for &tok in &self.prompt_tokens {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        out.extend_from_slice(&self.first_token.to_le_bytes());
        out.extend_from_slice(&(self.block_size as u32).to_le_bytes());
        out.extend_from_slice(&(self.kv_blocks_per_layer.len() as u32).to_le_bytes());
        for (k, v) in &self.kv_blocks_per_layer {
            out.extend_from_slice(&(k.len() as u32).to_le_bytes());
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            out.extend_from_slice(k);
            out.extend_from_slice(v);
        }
        match &self.hybrid_state {
            Some(hs) => {
                let hb = hs.encode_bytes();
                out.push(1);
                out.extend_from_slice(&(hb.len() as u32).to_le_bytes());
                out.extend_from_slice(&hb);
            }
            None => out.push(0),
        }
        out
    }

    pub fn decode_bytes(data: &[u8]) -> Result<Self> {
        let mut cur = 0usize;
        let read_u32 = |c: &mut usize| -> Result<u32> {
            if *c + 4 > data.len() {
                return Err(RinferError::FormatError("truncated DisaggKvTransfer".into()));
            }
            let v = u32::from_le_bytes([data[*c], data[*c + 1], data[*c + 2], data[*c + 3]]);
            *c += 4;
            Ok(v)
        };
        let n_toks = read_u32(&mut cur)? as usize;
        let mut prompt_tokens = Vec::with_capacity(n_toks);
        for _ in 0..n_toks {
            prompt_tokens.push(read_u32(&mut cur)?);
        }
        let first_token = read_u32(&mut cur)?;
        let block_size = read_u32(&mut cur)? as usize;
        let n_layers = read_u32(&mut cur)? as usize;
        let mut kv_blocks_per_layer = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let kl = read_u32(&mut cur)? as usize;
            let vl = read_u32(&mut cur)? as usize;
            if cur + kl + vl > data.len() {
                return Err(RinferError::FormatError("truncated KV payload".into()));
            }
            let k = data[cur..cur + kl].to_vec();
            let v = data[cur + kl..cur + kl + vl].to_vec();
            cur += kl + vl;
            kv_blocks_per_layer.push((k, v));
        }
        if cur >= data.len() {
            return Err(RinferError::FormatError("missing hybrid state flag".into()));
        }
        let has_hs = data[cur] != 0;
        cur += 1;
        let hybrid_state = if has_hs {
            let hlen = read_u32(&mut cur)? as usize;
            if cur + hlen > data.len() {
                return Err(RinferError::FormatError("truncated hybrid bytes".into()));
            }
            Some(SeqHybridState::decode_bytes(&data[cur..cur + hlen])?)
        } else {
            None
        };
        Ok(Self {
            prompt_tokens,
            first_token,
            block_size,
            kv_blocks_per_layer,
            hybrid_state,
        })
    }
}

fn write_msg(stream: &mut TcpStream, bytes: &[u8]) -> Result<()> {
    stream
        .write_all(&(bytes.len() as u64).to_le_bytes())
        .map_err(|e| RinferError::CommError(e.to_string()))?;
    if !bytes.is_empty() {
        stream
            .write_all(bytes)
            .map_err(|e| RinferError::CommError(e.to_string()))?;
    }
    Ok(())
}

fn read_msg(stream: &mut TcpStream) -> Result<Vec<u8>> {
    let mut lb = [0u8; 8];
    stream
        .read_exact(&mut lb)
        .map_err(|e| RinferError::CommError(e.to_string()))?;
    let len = u64::from_le_bytes(lb) as usize;
    let mut buf = vec![0u8; len];
    if len > 0 {
        stream
            .read_exact(&mut buf)
            .map_err(|e| RinferError::CommError(e.to_string()))?;
    }
    Ok(buf)
}

/// Disaggregated Prefill TCP server exporting computed KV cache + hybrid states.
pub struct PrefillKvServer {
    pub addr: SocketAddr,
}

impl PrefillKvServer {
    pub fn spawn(bind_addr: &str, engine: EngineHandle) -> Result<Self> {
        let listener = TcpListener::bind(bind_addr)
            .map_err(|e| RinferError::CommError(format!("bind prefill server {bind_addr}: {e}")))?;
        let addr = listener
            .local_addr()
            .map_err(|e| RinferError::CommError(e.to_string()))?;
        std::thread::Builder::new()
            .name("rinfer-disagg-prefill".into())
            .spawn(move || {
                for stream in listener.incoming().flatten() {
                    let eng = engine.clone();
                    std::thread::spawn(move || {
                        let mut s = stream;
                        let _ = s.set_nodelay(true);
                        if let Ok(req_bytes) = read_msg(&mut s) {
                            if req_bytes.len() >= 4 {
                                let n = u32::from_le_bytes([
                                    req_bytes[0],
                                    req_bytes[1],
                                    req_bytes[2],
                                    req_bytes[3],
                                ]) as usize;
                                let mut toks = Vec::with_capacity(n);
                                for i in 0..n {
                                    let off = 4 + i * 4;
                                    if off + 4 <= req_bytes.len() {
                                        toks.push(u32::from_le_bytes([
                                            req_bytes[off],
                                            req_bytes[off + 1],
                                            req_bytes[off + 2],
                                            req_bytes[off + 3],
                                        ]));
                                    }
                                }
                                if let Ok(xfer) = eng.prefill_and_export_kv(&toks) {
                                    let payload = xfer.encode_bytes();
                                    let _ = write_msg(&mut s, &payload);
                                }
                            }
                        }
                    });
                }
            })
            .map_err(|e| RinferError::BackendError(format!("spawn disagg server: {e}")))?;
        Ok(Self { addr })
    }
}

/// Disaggregated Decode TCP client fetching prefilled KV state from a Prefill node.
pub struct DecodeKvClient;

impl DecodeKvClient {
    pub fn fetch_prefill(peer_addr: &str, prompt_tokens: &[u32]) -> Result<DisaggKvTransfer> {
        let mut s = TcpStream::connect(peer_addr)
            .map_err(|e| RinferError::CommError(format!("connect prefill peer {peer_addr}: {e}")))?;
        let _ = s.set_nodelay(true);
        let mut req = Vec::with_capacity(4 + prompt_tokens.len() * 4);
        req.extend_from_slice(&(prompt_tokens.len() as u32).to_le_bytes());
        for &t in prompt_tokens {
            req.extend_from_slice(&t.to_le_bytes());
        }
        write_msg(&mut s, &req)?;
        let resp = read_msg(&mut s)?;
        DisaggKvTransfer::decode_bytes(&resp)
    }

    pub fn decode_remote_prompt(
        peer_addr: &str,
        decode_engine: &EngineHandle,
        prompt_tokens: &[u32],
        sampling: SamplingParams,
    ) -> Result<mpsc::UnboundedReceiver<StreamDelta>> {
        let xfer = Self::fetch_prefill(peer_addr, prompt_tokens)?;
        decode_engine.decode_from_imported_kv(xfer, sampling)
    }
}
