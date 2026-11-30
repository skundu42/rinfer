use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize)]
pub struct ModelCard {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelsResponse {
    pub object: &'static str,
    pub data: Vec<ModelCard>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrlSpec },
    InputAudio { input_audio: InputAudioSpec },
    VideoUrl { video_url: VideoUrlSpec },
}

#[derive(Debug, Clone, Deserialize)]
pub struct ImageUrlSpec {
    pub url: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InputAudioSpec {
    pub data: String,
    pub format: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VideoUrlSpec {
    pub url: Option<String>,
    pub frames: Option<Vec<String>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiChatMessage {
    pub role: String,
    pub content: MessageContent,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopInput {
    One(String),
    Many(Vec<String>),
}

impl StopInput {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            StopInput::One(s) => vec![s],
            StopInput::Many(v) => v,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<OpenAiChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub max_tokens: Option<usize>,
    pub max_completion_tokens: Option<usize>,
    pub stop: Option<StopInput>,
    pub seed: Option<u64>,
    pub n: Option<usize>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub enable_thinking: Option<bool>,
    pub tools: Option<Vec<serde_json::Value>>,
    pub tool_choice: Option<serde_json::Value>,
    pub logit_bias: Option<HashMap<u32, f32>>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<usize>,
    pub response_format: Option<serde_json::Value>,
    pub guided_json: Option<serde_json::Value>,
    pub guided_regex: Option<String>,
    pub guided_choice: Option<Vec<String>>,
    pub guided_grammar: Option<String>,
    pub priority: Option<i32>,
    pub beam_width: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    pub model: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub max_tokens: Option<usize>,
    pub stop: Option<StopInput>,
    pub seed: Option<u64>,
    pub n: Option<usize>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub logit_bias: Option<HashMap<u32, f32>>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<usize>,
    pub guided_json: Option<serde_json::Value>,
    pub guided_regex: Option<String>,
    pub guided_choice: Option<Vec<String>>,
    pub guided_grammar: Option<String>,
    pub priority: Option<i32>,
    pub beam_width: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: ToolFunctionCall,
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamToolFunctionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamToolCallDelta {
    pub index: usize,
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: StreamToolFunctionDelta,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatResponseMessage {
    pub role: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TopLogprobItem {
    pub token: String,
    pub logprob: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ContentLogprob {
    pub token: String,
    pub logprob: f32,
    pub top_logprobs: Vec<TopLogprobItem>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChoiceLogprobs {
    pub content: Vec<ContentLogprob>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatResponseMessage,
    pub finish_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChoiceLogprobs>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<StreamToolCallDelta>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatStreamChoice {
    pub index: usize,
    pub delta: ChatDelta,
    pub finish_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChoiceLogprobs>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatStreamChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionChoice {
    pub index: usize,
    pub text: String,
    pub finish_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChoiceLogprobs>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TokenizeRequest {
    pub model: Option<String>,
    pub prompt: String,
    #[serde(default = "default_true")]
    pub add_special_tokens: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenizeResponse {
    pub count: usize,
    pub max_model_len: usize,
    pub tokens: Vec<u32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DetokenizeRequest {
    pub model: Option<String>,
    pub tokens: Vec<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DetokenizeResponse {
    pub prompt: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesRequest {
    pub model: Option<String>,
    pub input: serde_json::Value,
    pub instructions: Option<String>,
    #[serde(default)]
    pub stream: bool,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_output_tokens: Option<usize>,
    pub tools: Option<Vec<serde_json::Value>>,
    pub text: Option<serde_json::Value>,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchJob {
    pub id: String,
    pub object: &'static str,
    pub endpoint: String,
    pub status: String,
    pub created_at: u64,
    pub request_counts: BatchRequestCounts,
    pub results: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BatchRequestCounts {
    pub total: usize,
    pub completed: usize,
    pub failed: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CreateBatchRequest {
    pub endpoint: String,
    pub requests: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ImageGenerationRequest {
    pub prompt: String,
    pub model: Option<String>,
    pub n: Option<usize>,
    pub size: Option<String>,
    pub response_format: Option<String>,
    pub steps: Option<usize>,
    pub guidance_scale: Option<f32>,
    pub seed: Option<u64>,
    pub negative_prompt: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageDataItem {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageGenerationResponse {
    pub created: u64,
    pub data: Vec<ImageDataItem>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TagMode {
    Content,
    Thinking,
    ToolCall,
}

#[derive(Debug, Default)]
pub struct ParsedDelta {
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ToolCall>,
}

/// Streaming parser extracting `<think>...</think>` into `reasoning_content`
/// and `<tool_call>...</tool_call>` into structured OpenAI `ToolCall`s across arbitrary chunk boundaries.
pub struct StreamTagParser {
    mode: TagMode,
    pending: String,
    tool_buf: String,
    next_tool_idx: usize,
}

impl Default for StreamTagParser {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamTagParser {
    pub fn new() -> Self {
        Self {
            mode: TagMode::Content,
            pending: String::new(),
            tool_buf: String::new(),
            next_tool_idx: 0,
        }
    }

    fn longest_suffix_prefix(text: &str, tags: &[&str]) -> usize {
        let max_keep = tags.iter().map(|t| t.len() - 1).max().unwrap_or(0);
        let bytes = text.as_bytes();
        let start_search = bytes.len().saturating_sub(max_keep);
        for i in start_search..bytes.len() {
            let tail = &text[i..];
            if tags.iter().any(|tag| tag.starts_with(tail)) {
                return tail.len();
            }
        }
        0
    }

    fn parse_tool_json(&mut self, raw: &str) -> Option<ToolCall> {
        let trimmed = raw.trim();
        let v: serde_json::Value = serde_json::from_str(trimmed).ok()?;
        let name = v.get("name")?.as_str()?.to_string();
        let args_val = v.get("arguments").cloned().unwrap_or(serde_json::json!({}));
        let arguments = if let Some(s) = args_val.as_str() {
            s.to_string()
        } else {
            args_val.to_string()
        };
        let id = format!("call_{}", self.next_tool_idx);
        self.next_tool_idx += 1;
        Some(ToolCall {
            id,
            kind: "function",
            function: ToolFunctionCall { name, arguments },
        })
    }

    pub fn push(&mut self, chunk: &str) -> ParsedDelta {
        self.pending.push_str(chunk);
        let mut out = ParsedDelta::default();

        loop {
            match self.mode {
                TagMode::Content => {
                    let think_pos = self.pending.find("<think>");
                    let tool_pos = self.pending.find("<tool_call>");
                    match (think_pos, tool_pos) {
                        (Some(ti), Some(ci)) if ci < ti => {
                            out.content.push_str(&self.pending[..ci]);
                            self.pending.drain(..ci + "<tool_call>".len());
                            self.tool_buf.clear();
                            self.mode = TagMode::ToolCall;
                        }
                        (Some(ti), _) => {
                            out.content.push_str(&self.pending[..ti]);
                            self.pending.drain(..ti + "<think>".len());
                            self.mode = TagMode::Thinking;
                        }
                        (None, Some(ci)) => {
                            out.content.push_str(&self.pending[..ci]);
                            self.pending.drain(..ci + "<tool_call>".len());
                            self.tool_buf.clear();
                            self.mode = TagMode::ToolCall;
                        }
                        (None, None) => {
                            let hold = Self::longest_suffix_prefix(
                                &self.pending,
                                &["<think>", "<tool_call>"],
                            );
                            let emit_len = self.pending.len() - hold;
                            if emit_len > 0 {
                                out.content.push_str(&self.pending[..emit_len]);
                                self.pending.drain(..emit_len);
                            }
                            break;
                        }
                    }
                }
                TagMode::Thinking => {
                    if let Some(end) = self.pending.find("</think>") {
                        out.reasoning_content.push_str(&self.pending[..end]);
                        self.pending.drain(..end + "</think>".len());
                        self.mode = TagMode::Content;
                    } else {
                        let hold = Self::longest_suffix_prefix(&self.pending, &["</think>"]);
                        let emit_len = self.pending.len() - hold;
                        if emit_len > 0 {
                            out.reasoning_content.push_str(&self.pending[..emit_len]);
                            self.pending.drain(..emit_len);
                        }
                        break;
                    }
                }
                TagMode::ToolCall => {
                    if let Some(end) = self.pending.find("</tool_call>") {
                        self.tool_buf.push_str(&self.pending[..end]);
                        self.pending.drain(..end + "</tool_call>".len());
                        let raw = std::mem::take(&mut self.tool_buf);
                        if let Some(tc) = self.parse_tool_json(&raw) {
                            out.tool_calls.push(tc);
                        } else {
                            out.content.push_str("<tool_call>");
                            out.content.push_str(&raw);
                            out.content.push_str("</tool_call>");
                        }
                        self.mode = TagMode::Content;
                    } else {
                        let hold = Self::longest_suffix_prefix(&self.pending, &["</tool_call>"]);
                        let emit_len = self.pending.len() - hold;
                        if emit_len > 0 {
                            self.tool_buf.push_str(&self.pending[..emit_len]);
                            self.pending.drain(..emit_len);
                        }
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> ParsedDelta {
        let mut out = ParsedDelta::default();
        if !self.pending.is_empty() || !self.tool_buf.is_empty() {
            let tail = std::mem::take(&mut self.pending);
            match self.mode {
                TagMode::Content => out.content.push_str(&tail),
                TagMode::Thinking => out.reasoning_content.push_str(&tail),
                TagMode::ToolCall => {
                    self.tool_buf.push_str(&tail);
                    let raw = std::mem::take(&mut self.tool_buf);
                    if let Some(tc) = self.parse_tool_json(&raw) {
                        out.tool_calls.push(tc);
                    } else {
                        out.content.push_str("<tool_call>");
                        out.content.push_str(&raw);
                    }
                }
            }
        }
        out
    }
}

/// Parses complete text into `(reasoning_content, content, tool_calls)`.
/// Supports `<think>...</think>`, `<thought>...</thought>`, `<tool_call>...</tool_call>`,
/// Mistral `[TOOL_CALLS][...]`, Llama-3 `<|python_tag|>...`, and Hermes/Qwen `<function=name>{...}</function>`.
pub fn parse_reasoning_and_tools(full: &str) -> (Option<String>, Option<String>, Option<Vec<ToolCall>>) {
    // Normalize `<thought>` / `</thought>` to `<think>` / `</think>` for reasoning extraction
    let normalized = full
        .replace("<thought>", "<think>")
        .replace("</thought>", "</think>");

    let mut parser = StreamTagParser::new();
    let d1 = parser.push(&normalized);
    let d2 = parser.finish();
    let reasoning = format!("{}{}", d1.reasoning_content, d2.reasoning_content);
    let mut content = format!("{}{}", d1.content, d2.content);
    let mut tools = d1.tool_calls;
    tools.extend(d2.tool_calls);

    // Additional tool formats: Mistral `[TOOL_CALLS]`
    if let Some(pos) = content.find("[TOOL_CALLS]") {
        let rest = content[pos + "[TOOL_CALLS]".len()..].trim();
        if let Ok(arr) = serde_json::from_str::<Vec<serde_json::Value>>(rest) {
            for item in arr {
                if let Some(name) = item.get("name").and_then(|v| v.as_str()) {
                    let args = item.get("arguments").cloned().unwrap_or(serde_json::json!({}));
                    tools.push(ToolCall {
                        id: format!("call_{}", tools.len()),
                        kind: "function",
                        function: ToolFunctionCall {
                            name: name.to_string(),
                            arguments: if let Some(s) = args.as_str() {
                                s.to_string()
                            } else {
                                args.to_string()
                            },
                        },
                    });
                }
            }
            content.truncate(pos);
        }
    }

    // Llama-3 `<|python_tag|>{...}`
    if let Some(pos) = content.find("<|python_tag|>") {
        let rest = content[pos + "<|python_tag|>".len()..].trim();
        if let Ok(obj) = serde_json::from_str::<serde_json::Value>(rest) {
            if let Some(name) = obj.get("name").and_then(|v| v.as_str()) {
                let args = obj
                    .get("parameters")
                    .or_else(|| obj.get("arguments"))
                    .cloned()
                    .unwrap_or(serde_json::json!({}));
                tools.push(ToolCall {
                    id: format!("call_{}", tools.len()),
                    kind: "function",
                    function: ToolFunctionCall {
                        name: name.to_string(),
                        arguments: if let Some(s) = args.as_str() {
                            s.to_string()
                        } else {
                            args.to_string()
                        },
                    },
                });
                content.truncate(pos);
            }
        }
    }

    // XML `<function=name>{...}</function>`
    while let Some(pos) = content.find("<function=") {
        let after = &content[pos + "<function=".len()..];
        let Some(gt) = after.find('>') else { break };
        let fn_name = after[..gt].trim().to_string();
        let body = &after[gt + 1..];
        let Some(end) = body.find("</function>") else { break };
        let args_str = body[..end].trim().to_string();
        let total_end = pos + "<function=".len() + gt + 1 + end + "</function>".len();
        tools.push(ToolCall {
            id: format!("call_{}", tools.len()),
            kind: "function",
            function: ToolFunctionCall {
                name: fn_name,
                arguments: if args_str.is_empty() {
                    "{}".into()
                } else {
                    args_str
                },
            },
        });
        content.replace_range(pos..total_end, "");
    }

    let r_trim = reasoning.trim();
    let c_trim = content.trim();
    (
        if r_trim.is_empty() { None } else { Some(r_trim.to_string()) },
        if c_trim.is_empty() && !tools.is_empty() {
            None
        } else {
            Some(c_trim.to_string())
        },
        if tools.is_empty() { None } else { Some(tools) },
    )
}

/// Applies OpenAI `tool_choice` (`"none"`, `"required"`, `{"type":"function","function":{"name":"..."}}`).
pub fn apply_tool_choice(
    tools: Option<Vec<ToolCall>>,
    tool_choice: Option<&serde_json::Value>,
) -> Option<Vec<ToolCall>> {
    let Some(tc_val) = tool_choice else {
        return tools;
    };
    if let Some(s) = tc_val.as_str() {
        if s == "none" {
            return None;
        }
        return tools;
    }
    if let Some(target_name) = tc_val
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(|n| n.as_str())
    {
        return tools.and_then(|v| {
            let filtered: Vec<ToolCall> = v
                .into_iter()
                .filter(|c| c.function.name == target_name)
                .collect();
            if filtered.is_empty() {
                None
            } else {
                Some(filtered)
            }
        });
    }
    tools
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Many(Vec<String>),
    Tokens(Vec<u32>),
    TokenBatches(Vec<Vec<u32>>),
}

#[derive(Debug, Deserialize)]
pub struct EmbeddingsRequest {
    pub model: Option<String>,
    pub input: EmbeddingInput,
    pub encoding_format: Option<String>,
    pub dimensions: Option<usize>,
    pub pooling_type: Option<String>,
    pub normalize: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum EmbeddingVectorValue {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingData {
    pub object: &'static str,
    pub embedding: EmbeddingVectorValue,
    pub index: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingUsage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingsResponse {
    pub object: &'static str,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum RerankDocumentInput {
    Text(String),
    Object { text: String },
}

impl RerankDocumentInput {
    pub fn as_text(&self) -> &str {
        match self {
            Self::Text(s) => s.as_str(),
            Self::Object { text } => text.as_str(),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct RerankRequest {
    pub model: Option<String>,
    pub query: String,
    pub documents: Vec<RerankDocumentInput>,
    pub top_n: Option<usize>,
    pub return_documents: Option<bool>,
}

#[derive(Debug, Serialize)]
pub struct RerankDocumentText {
    pub text: String,
}

#[derive(Debug, Serialize)]
pub struct RerankResult {
    pub index: usize,
    pub relevance_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<RerankDocumentText>,
}

#[derive(Debug, Serialize)]
pub struct RerankResponse {
    pub id: String,
    pub model: String,
    pub results: Vec<RerankResult>,
    pub usage: EmbeddingUsage,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ScoreInput {
    Single(String),
    Many(Vec<String>),
}

impl ScoreInput {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ScoreRequest {
    pub model: Option<String>,
    pub text_1: ScoreInput,
    pub text_2: ScoreInput,
}

#[derive(Debug, Serialize)]
pub struct ScoreItem {
    pub object: &'static str,
    pub index: usize,
    pub score: f32,
}

#[derive(Debug, Serialize)]
pub struct ScoreResponse {
    pub id: String,
    pub object: &'static str,
    pub model: String,
    pub data: Vec<ScoreItem>,
    pub usage: EmbeddingUsage,
}

#[derive(Debug, Deserialize)]
pub struct PoolingRequest {
    pub model: Option<String>,
    pub input: EmbeddingInput,
    pub pooling_type: Option<String>,
    pub normalize: Option<bool>,
    pub dimensions: Option<usize>,
    pub encoding_format: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct TranscriptionJsonRequest {
    pub file_base64: String,
    pub model: Option<String>,
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub response_format: Option<String>,
    pub temperature: Option<f32>,
}

#[derive(Debug, Serialize)]
pub struct TranscriptionResponse {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<f32>,
}
