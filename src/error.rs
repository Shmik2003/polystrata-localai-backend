use std::collections::HashMap;

use thiserror::Error;

/// Error types for the LocalAI bridge.
#[derive(Debug, Error)]
pub enum BridgeError {
    /// Failed to read configuration file.
    #[error("Failed to read config: {0}: {1}")]
    ConfigRead(String, #[source] std::io::Error),

    /// Failed to parse configuration file.
    #[error("Failed to parse config: {0}: {1}")]
    ConfigParse(String, String),

    /// Model not found in configuration.
    #[error("Model not found: {0}")]
    ModelNotFound(String),

    /// Model is not currently loaded.
    #[error("Model not loaded: {0}")]
    ModelNotLoaded(String),

    /// Failed to spawn engine process.
    #[error("Failed to spawn engine: {0}")]
    EngineSpawn(String),

    /// Engine did not become ready within the timeout.
    #[error("Engine timeout: {0}")]
    EngineTimeout(String),

    /// Engine process crashed unexpectedly.
    #[error("Engine crashed: {0}")]
    EngineCrash(String),

    /// Protocol error in engine communication.
    #[error("Protocol error: {0}")]
    ProtocolError(String),

    /// Vision encoding error.
    #[error("Vision error: {0}")]
    VisionError(String),

    /// Tool call parsing error.
    #[error("Tool call error: {0}")]
    ToolCallError(String),
}

impl From<BridgeError> for tonic::Status {
    fn from(err: BridgeError) -> Self {
        match err {
            BridgeError::ConfigRead(_, _)
            | BridgeError::ConfigParse(_, _) => {
                tonic::Status::internal(err.to_string())
            }
            BridgeError::ModelNotFound(_) | BridgeError::ModelNotLoaded(_) => {
                tonic::Status::not_found(err.to_string())
            }
            BridgeError::EngineSpawn(_)
            | BridgeError::EngineTimeout(_)
            | BridgeError::EngineCrash(_) => {
                tonic::Status::unavailable(err.to_string())
            }
            BridgeError::ProtocolError(_) => {
                tonic::Status::data_loss(err.to_string())
            }
            BridgeError::VisionError(_) => {
                tonic::Status::internal(err.to_string())
            }
            BridgeError::ToolCallError(_) => {
                tonic::Status::internal(err.to_string())
            }
        }
    }
}

/// Statistics from engine generation, parsed from DONE/BDONE lines.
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
}
