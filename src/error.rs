use std::collections::HashMap;

use thiserror::Error;

/// Error types for the LocalAI bridge.
#[derive(Debug, Error)]
pub enum BridgeError {
    /// Model not found in configuration.
    #[error("Model not found: {0}")]
    ModelNotFound(String),

    /// Model is not currently loaded.
    #[error("Model not loaded: {0}")]
    ModelNotLoaded(String),

    /// Failed to spawn server process.
    #[error("Failed to spawn server: {0}")]
    ServerSpawn(String),

    /// Server did not become ready within the timeout.
    #[error("Server timeout: {0}")]
    ServerTimeout(String),

    /// Server process crashed unexpectedly.
    #[error("Server crashed: {0}")]
    ServerCrash(String),

    /// Server crashed and failed to restart.
    #[error("Server crashed and failed to restart: {0}")]
    ServerCrashRecovery(String),

    /// Model is already loaded.
    #[error("Model already loaded: {0}")]
    AlreadyExists(String),

    /// Options entry has invalid format (expected key:value).
    #[error("Invalid Options entry: {0}")]
    InvalidOptionsEntry(String),

    /// Health check response missing loaded=true.
    #[error("Health check: server not loaded")]
    HealthCheck(String),

    /// Failed to build PolyStrata JSON config.
    #[error("Config build error: {0}")]
    ConfigBuild(String),

    /// Failed to create tokenizer directory.
    #[error("Failed to create tokenizer directory: {0}")]
    TokenizerDirCreate(String),

    /// Tokenizer extraction from GGUF failed.
    #[error("Tokenizer extraction failed: {0}")]
    TokenizerExtract(String),

    #[error("Config validation error: {0}")]
    ConfigValidation(String),

    /// Generation timed out after {0}s.
    #[error("Generation timed out after {0}s")]
    GenerationTimeout(f64),

    /// Tool call limit exceeded (max 8): {0}.
    #[error("Tool call limit exceeded (max 8): {0}")]
    ToolCallLimit(u32),

    /// Server health check failed during auto-restart.
    #[error("Server health check failed during auto-restart")]
    AutoRestartHealthCheckFailed,

    /// OpenAI API error with structured fields.
    #[error("OpenAI API error (status {status}): {message}")]
    OpenAIError {
        status: u16,
        message: String,
        type_: Option<String>,
        code: Option<String>,
    },

    /// HTTP error from the PolyStrata server.
    #[error("HTTP error {0}: {1}")]
    HttpError(u16, String),

    /// SSE parse error.
    #[error("SSE parse error: {0}")]
    SSEParseError(String),

    /// Server process exited with a non-zero code.
    #[error("Server exited with code {exit_code}: {details}")]
    ServerExit {
        exit_code: i32,
        details: String,
    },

    /// Server crashed and was terminated by a signal.
    #[error("Server killed by signal {signal}: {details}")]
    ServerSignal {
        signal: i32,
        details: String,
    },

    /// HTTP request error (network, timeout, etc.).
    #[error("HTTP request error: {0}")]
    HttpRequest(#[source] reqwest::Error),

    /// Internal/genai error.
    #[error("Internal error: {0}")]
    Internal(String),
}

impl BridgeError {
    /// Convert a genai error into a BridgeError.
    ///
    /// genai errors may carry an HTTP status code when the failure
    /// came from an HTTP response. Extract that for structured error reporting.
    pub(crate) fn from_genai(err: genai::Error) -> Self {
        if let Some(status) = err.status() {
            BridgeError::OpenAIError {
                status: status.as_u16(),
                message: err.to_string(),
                type_: None,
                code: None,
            }
        } else {
            BridgeError::Internal(format!("genai error: {}", err))
        }
    }
}

impl From<reqwest::Error> for BridgeError {
    fn from(err: reqwest::Error) -> Self {
        BridgeError::HttpRequest(err)
    }
}

impl From<std::io::Error> for BridgeError {
    fn from(err: std::io::Error) -> Self {
        BridgeError::ServerCrash(err.to_string())
    }
}

impl From<async_openai::error::OpenAIError> for BridgeError {
    fn from(err: async_openai::error::OpenAIError) -> Self {
        match err {
            async_openai::error::OpenAIError::ApiError(api_err) => {
                BridgeError::OpenAIError {
                    status: api_err.status_code.as_u16(),
                    message: api_err.api_error.message,
                    type_: api_err.api_error.r#type,
                    code: api_err.api_error.code,
                }
            }
            async_openai::error::OpenAIError::Reqwest(e) => {
                BridgeError::SSEParseError(e.to_string())
            }
            async_openai::error::OpenAIError::JSONDeserialize(e, _) => {
                BridgeError::SSEParseError(e.to_string())
            }
            async_openai::error::OpenAIError::StreamError(e) => {
                BridgeError::SSEParseError(e.to_string())
            }
            async_openai::error::OpenAIError::FileSaveError(msg) => {
                BridgeError::SSEParseError(msg)
            }
            async_openai::error::OpenAIError::FileReadError(msg) => {
                BridgeError::SSEParseError(msg)
            }
            async_openai::error::OpenAIError::InvalidArgument(msg) => {
                BridgeError::SSEParseError(msg)
            }
        }
    }
}

impl From<BridgeError> for tonic::Status {
    fn from(err: BridgeError) -> Self {
        match err {
            BridgeError::ModelNotFound(_) | BridgeError::ModelNotLoaded(_) => {
                tonic::Status::not_found(err.to_string())
            }
            BridgeError::ServerSpawn(_) | BridgeError::ServerTimeout(_) => {
                tonic::Status::internal(err.to_string())
            }
            BridgeError::ServerCrash(_) | BridgeError::HttpRequest(_) => {
                tonic::Status::unavailable(err.to_string())
            }
            BridgeError::AlreadyExists(_) => tonic::Status::already_exists(err.to_string()),
            BridgeError::InvalidOptionsEntry(_) | BridgeError::ConfigValidation(_) => {
                tonic::Status::invalid_argument(err.to_string())
            }
            BridgeError::Internal(_) => tonic::Status::internal(err.to_string()),
            BridgeError::ServerCrashRecovery(_)
            | BridgeError::AutoRestartHealthCheckFailed
            | BridgeError::HealthCheck(_)
            | BridgeError::ConfigBuild(_)
            | BridgeError::TokenizerDirCreate(_)
            | BridgeError::TokenizerExtract(_)
            | BridgeError::ServerExit { .. }
            | BridgeError::ServerSignal { .. } => tonic::Status::unavailable(err.to_string()),
            BridgeError::GenerationTimeout(_) => tonic::Status::deadline_exceeded(err.to_string()),
            BridgeError::ToolCallLimit(_) => tonic::Status::invalid_argument(err.to_string()),
            BridgeError::HttpError(_, _) => tonic::Status::internal(err.to_string()),
            BridgeError::OpenAIError { status, message, .. } => {
                if status >= 500 {
                    tonic::Status::internal(message.clone())
                } else if status >= 400 {
                    tonic::Status::invalid_argument(message.clone())
                } else {
                    tonic::Status::internal(message.clone())
                }
            }
            BridgeError::SSEParseError(_) => tonic::Status::data_loss(err.to_string()),
        }
    }
}

/// Statistics from engine generation, parsed from DONE/BDONE lines.
/// Kept for backward compatibility with tests.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineStats {
    /// Number of tokens generated.
    pub generated: u32,
    /// Engine processing time in milliseconds.
    pub engine_ms: f64,
    /// Total processing time in milliseconds.
    pub total_ms: f64,
}

impl std::fmt::Display for EngineStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "generated={}, engine_ms={:.2}, total_ms={:.2}",
            self.generated, self.engine_ms, self.total_ms
        )
    }
}

/// Output from the engine process, parsed from stdout lines.
/// Kept for backward compatibility with tests.
#[derive(Debug, Clone, PartialEq)]
pub enum EngineOutput {
    /// A single token in solo mode.
    Token(u32),
    /// A single token in batch mode with slot ID.
    BatchToken(u32, u32),
    /// Generation done in solo mode.
    Done(String, EngineStats),
    /// Generation done in batch mode.
    BatchDone(u32, String, EngineStats),
    /// Prefill progress update.
    Prefill(u32),
    /// Engine info key-value pairs.
    Info(HashMap<String, String>),
    /// Engine is ready for requests.
    Ready(u32, bool),
    /// Error from the engine.
    Error(String),
    /// Batch slot admission result.
    BatchAdmission(u32, bool),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_stats_display() {
        let stats = EngineStats {
            generated: 42,
            engine_ms: 150.5,
            total_ms: 200.0,
        };
        let display = format!("{}", stats);
        assert!(display.contains("generated=42"));
        assert!(display.contains("engine_ms=150.50"));
        assert!(display.contains("total_ms=200.00"));
    }

    #[test]
    fn error_to_tonic_status() {
        let err = BridgeError::ModelNotFound("test".to_string());
        let status: tonic::Status = err.into();
        assert_eq!(status.code(), tonic::Code::NotFound);

        let err = BridgeError::ServerSpawn("test".to_string());
        let status: tonic::Status = err.into();
        assert_eq!(status.code(), tonic::Code::Internal);
    }

    #[test]
    fn server_crash_maps_to_unavailable() {
        let err = BridgeError::ServerCrash("crashed".to_string());
        let status: tonic::Status = err.into();
        assert_eq!(status.code(), tonic::Code::Unavailable);
    }

    #[test]
    fn config_validation_maps_to_invalid_argument() {
        let err = BridgeError::ConfigValidation("bad engine".to_string());
        let status: tonic::Status = err.into();
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
    }

    #[test]
    fn tokenizer_extract_maps_to_unavailable() {
        let err = BridgeError::TokenizerExtract("test extraction failure".to_string());
        let status: tonic::Status = err.into();
        assert_eq!(status.code(), tonic::Code::Unavailable);
    }

    #[test]
    fn server_exit_maps_to_unavailable() {
        let err = BridgeError::ServerExit {
            exit_code: 1,
            details: "abnormal exit".to_string(),
        };
        let status: tonic::Status = err.into();
        assert_eq!(status.code(), tonic::Code::Unavailable);
        assert!(status.message().contains("1"));
    }

    #[test]
    fn server_signal_maps_to_unavailable() {
        let err = BridgeError::ServerSignal {
            signal: 9,
            details: "killed by SIGKILL".to_string(),
        };
        let status: tonic::Status = err.into();
        assert_eq!(status.code(), tonic::Code::Unavailable);
        assert!(status.message().contains("9"));
    }

    #[test]
    fn server_exit_display() {
        let err = BridgeError::ServerExit {
            exit_code: 137,
            details: "OOM killed".to_string(),
        };
        let display = format!("{}", err);
        assert!(display.contains("137"));
        assert!(display.contains("OOM killed"));
    }

    #[test]
    fn server_signal_display() {
        let err = BridgeError::ServerSignal {
            signal: 11,
            details: "segmentation fault".to_string(),
        };
        let display = format!("{}", err);
        assert!(display.contains("11"));
        assert!(display.contains("segmentation fault"));
    }
}
