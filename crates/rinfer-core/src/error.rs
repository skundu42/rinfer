use thiserror::Error;

/// Unified error type across the entire `rinfer-engine` workspace.
#[derive(Debug, Error)]
pub enum RinferError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),

    #[error("dtype mismatch: expected {expected}, got {got}")]
    DTypeMismatch { expected: String, got: String },

    #[error("device mismatch: expected {expected}, got {got}")]
    DeviceMismatch { expected: String, got: String },

    #[error("unsupported operation or feature: {0}")]
    Unsupported(String),

    #[error("out of device memory / KV blocks: {0}")]
    OutOfMemory(String),

    #[error("format / weight loading error: {0}")]
    FormatError(String),

    #[error("model configuration error: {0}")]
    ConfigError(String),

    #[error("tokenizer error: {0}")]
    TokenizerError(String),

    #[error("backend execution error: {0}")]
    BackendError(String),

    #[error("communicator error: {0}")]
    CommError(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, RinferError>;
