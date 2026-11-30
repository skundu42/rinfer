use minijinja::{context, Environment};
use rinfer_core::{Result, RinferError};
use rinfer_formats::{GgufArchive, ResolvedModel};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use tokenizers::Tokenizer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Deserialize)]
struct TokenizerConfigJson {
    chat_template: Option<serde_json::Value>,
    bos_token: Option<serde_json::Value>,
    eos_token: Option<serde_json::Value>,
}

fn extract_token_str(val: Option<&serde_json::Value>) -> Option<String> {
    let v = val?;
    if let Some(s) = v.as_str() {
        Some(s.to_string())
    } else if let Some(obj) = v.as_object() {
        obj.get("content").and_then(|c| c.as_str()).map(|s| s.to_string())
    } else {
        None
    }
}

enum TokenizerBackend {
    Hf(Box<Tokenizer>),
    GgufBpe {
        vocab: Vec<String>,
        tok_to_id: HashMap<String, u32>,
    },
}

/// Unified Tokenizer + Jinja2 chat template renderer + UTF-8 incremental streaming decoder.
pub struct RinferTokenizer {
    inner: TokenizerBackend,
    chat_template: Option<String>,
    bos_token: Option<String>,
    eos_token: Option<String>,
}

impl RinferTokenizer {
    pub fn load(resolved: &ResolvedModel) -> Result<Self> {
        match resolved {
            ResolvedModel::SafetensorsDir(dir) => Self::from_hf_dir(dir),
            ResolvedModel::GgufFile(file) => {
                let dir = file.parent().unwrap_or_else(|| Path::new("."));
                if dir.join("tokenizer.json").exists() {
                    return Self::from_hf_dir(dir);
                }
                let gguf = GgufArchive::open(file)?;
                Self::from_gguf(&gguf)
            }
        }
    }

    pub fn from_hf_dir(dir: &Path) -> Result<Self> {
        let tok_path = dir.join("tokenizer.json");
        let tok = Tokenizer::from_file(&tok_path).map_err(|e| {
            RinferError::TokenizerError(format!("failed loading {}: {e}", tok_path.display()))
        })?;

        let mut chat_template = None;
        let mut bos_token = None;
        let mut eos_token = None;
        let cfg_path = dir.join("tokenizer_config.json");
        if cfg_path.exists() {
            if let Ok(txt) = std::fs::read_to_string(&cfg_path) {
                if let Ok(cfg) = serde_json::from_str::<TokenizerConfigJson>(&txt) {
                    bos_token = extract_token_str(cfg.bos_token.as_ref());
                    eos_token = extract_token_str(cfg.eos_token.as_ref());
                    if let Some(ct) = cfg.chat_template {
                        chat_template = match ct {
                            serde_json::Value::String(s) => Some(s),
                            serde_json::Value::Array(arr) => arr
                                .iter()
                                .find(|e| e.get("name").and_then(|n| n.as_str()) == Some("default"))
                                .or_else(|| arr.first())
                                .and_then(|e| e.get("template"))
                                .and_then(|t| t.as_str())
                                .map(|s| s.to_string()),
                            _ => None,
                        };
                    }
                }
            }
        }
        // Check standalone chat_template.jinja if present
        let jinja_path = dir.join("chat_template.jinja");
        if chat_template.is_none() && jinja_path.exists() {
            chat_template = std::fs::read_to_string(&jinja_path).ok();
        }

        Ok(Self {
            inner: TokenizerBackend::Hf(Box::new(tok)),
            chat_template,
            bos_token,
            eos_token,
        })
    }

    pub fn from_gguf(gguf: &GgufArchive) -> Result<Self> {
        let arr = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                RinferError::TokenizerError(
                    "GGUF has no embedded tokenizer.ggml.tokens and no tokenizer.json nearby"
                        .into(),
                )
            })?;
        let mut vocab = Vec::with_capacity(arr.len());
        let mut tok_to_id = HashMap::with_capacity(arr.len());
        for (i, v) in arr.iter().enumerate() {
            let s = v.as_str().unwrap_or("").to_string();
            tok_to_id.insert(s.clone(), i as u32);
            vocab.push(s);
        }
        let chat_template = gguf
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        Ok(Self {
            inner: TokenizerBackend::GgufBpe { vocab, tok_to_id },
            chat_template,
            bos_token: None,
            eos_token: None,
        })
    }

    pub fn from_hf_tokenizer(tok: Tokenizer, chat_template: Option<String>) -> Self {
        Self {
            inner: TokenizerBackend::Hf(Box::new(tok)),
            chat_template,
            bos_token: None,
            eos_token: None,
        }
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        match &self.inner {
            TokenizerBackend::Hf(tok) => {
                let enc = tok
                    .encode(text, add_special_tokens)
                    .map_err(|e| RinferError::TokenizerError(format!("encode: {e}")))?;
                Ok(enc.get_ids().to_vec())
            }
            TokenizerBackend::GgufBpe { vocab, tok_to_id } => {
                // Greedy longest-match fallback over GGUF vocab (handles ▁/Ġ spaces cleanly)
                let norm = text.replace(' ', "▁");
                let mut ids = Vec::new();
                let mut pos = 0usize;
                let max_tok_len = vocab.iter().map(|s| s.len()).max().unwrap_or(16).min(32);
                while pos < norm.len() {
                    let mut matched = false;
                    let max_end = (pos + max_tok_len).min(norm.len());
                    for end in (pos + 1..=max_end).rev() {
                        if !norm.is_char_boundary(end) {
                            continue;
                        }
                        if let Some(&id) = tok_to_id.get(&norm[pos..end]) {
                            ids.push(id);
                            pos = end;
                            matched = true;
                            break;
                        }
                    }
                    if !matched {
                        let ch = norm[pos..].chars().next().unwrap();
                        pos += ch.len_utf8();
                        if let Some(&id) = tok_to_id.get(&ch.to_string()) {
                            ids.push(id);
                        }
                    }
                }
                Ok(ids)
            }
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        match &self.inner {
            TokenizerBackend::Hf(tok) => tok
                .decode(ids, skip_special_tokens)
                .map_err(|e| RinferError::TokenizerError(format!("decode: {e}"))),
            TokenizerBackend::GgufBpe { vocab, .. } => {
                let mut s = String::new();
                for &id in ids {
                    if let Some(piece) = vocab.get(id as usize) {
                        s.push_str(&piece.replace('▁', " ").replace('Ġ', " "));
                    }
                }
                Ok(s)
            }
        }
    }

    pub fn render_chat_template(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
    ) -> String {
        if let Some(tpl) = &self.chat_template {
            let mut env = Environment::new();
            env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
            if env.add_template("chat", tpl).is_ok() {
                if let Ok(tmpl) = env.get_template("chat") {
                    let ctx = match enable_thinking {
                        Some(th) => context!(
                            messages => messages,
                            add_generation_prompt => add_generation_prompt,
                            enable_thinking => th,
                            bos_token => self.bos_token.as_deref().unwrap_or(""),
                            eos_token => self.eos_token.as_deref().unwrap_or(""),
                        ),
                        None => context!(
                            messages => messages,
                            add_generation_prompt => add_generation_prompt,
                            bos_token => self.bos_token.as_deref().unwrap_or(""),
                            eos_token => self.eos_token.as_deref().unwrap_or(""),
                        ),
                    };
                    if let Ok(mut rendered) = tmpl.render(ctx) {
                        if enable_thinking == Some(false)
                            && !rendered.contains("<think>")
                            && tpl.contains("enable_thinking")
                        {
                            rendered.push_str("<think>\n\n</think>\n\n");
                        }
                        return rendered;
                    }
                }
            }
        }

        // ChatML fallback
        let mut out = String::new();
        for m in messages {
            out.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content));
        }
        if add_generation_prompt {
            out.push_str("<|im_start|>assistant\n");
            if enable_thinking == Some(false) {
                out.push_str("<think>\n\n</think>\n\n");
            }
        }
        out
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match &self.inner {
            TokenizerBackend::Hf(tok) => tok.token_to_id(token),
            TokenizerBackend::GgufBpe { tok_to_id, .. } => tok_to_id.get(token).copied(),
        }
    }
}

/// Incremental UTF-8-safe streaming detokenizer using prefix diffing on `decode()`.
pub struct StreamingDecoder<'a> {
    tok: &'a RinferTokenizer,
    tokens: Vec<u32>,
    printed_len: usize,
}

impl<'a> StreamingDecoder<'a> {
    pub fn new(tok: &'a RinferTokenizer) -> Self {
        Self {
            tok,
            tokens: Vec::new(),
            printed_len: 0,
        }
    }

    pub fn push(&mut self, token_id: u32) -> Result<String> {
        self.tokens.push(token_id);
        let full = self.tok.decode(&self.tokens, true)?;
        if full.len() <= self.printed_len {
            return Ok(String::new());
        }
        let delta = &full[self.printed_len..];
        // Avoid emitting Unicode replacement char U+FFFD from partial UTF-8 sequences
        if delta.ends_with('\u{FFFD}') {
            let trimmed = delta.trim_end_matches('\u{FFFD}');
            self.printed_len += trimmed.len();
            return Ok(trimmed.to_string());
        }
        let out = delta.to_string();
        self.printed_len = full.len();
        Ok(out)
    }
}
