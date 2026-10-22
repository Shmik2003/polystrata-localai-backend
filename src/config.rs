//! Model configuration types.
//!
//! Defines `ModelConfig`, `MultiModelConfig`, `EngineType`, `ModelFamily`,
//! `ToolCallFormat`, and `VisionConfig` from the spec.

use serde::{Deserialize, Serialize};

use crate::error::BridgeError;

/// Type of inference engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineType {
    Strata,
    StrataPoly,
}

/// Model family, determines tool-call format and chat template.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFamily {
    Qwen4Exp,
    Qwen35Moe,
    Glm5Next,
    DeepSeek4,
    Lfm2Moe,
    Gemma4,
}

/// Tool call format used by the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallFormat {
    NativeXml,
    Glm5,
    Gemma4,
    DeepSeek,
    Lfm2,
}

/// Vision encoder configuration.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VisionConfig {
    /// Path to the vision encoder executable.
    pub exe: Option<String>,
    /// Path to the MMProj file.
    pub mmproj: Option<String>,
    /// Path to the vision model.
    pub model: Option<String>,
    /// Whether to use GPU for encoding.
    #[serde(default)]
    pub gpu: bool,
    /// Maximum tokens for vision encoding.
    #[serde(default = "default_vision_max_tokens")]
    pub max_tokens: usize,
    /// Number of threads for vision encoding.
    #[serde(default = "default_vision_threads")]
    pub threads: usize,
}

const fn default_vision_max_tokens() -> usize {
    512
}

const fn default_vision_threads() -> usize {
    4
}

/// Configuration for a single model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Human-readable model name.
    pub model_name: String,
    /// Engine type (strata or strata-poly).
    pub engine_type: EngineType,
    /// Model family (determines tool-call format, chat template).
    pub model_family: ModelFamily,
    /// Path to the engine executable.
    pub exe: String,
    /// Additional arguments to pass to the engine.
    #[serde(default)]
    pub args: Vec<String>,
    /// Path to the tokenizer directory.
    pub tokenizer: Option<String>,
    /// Tool call format for this model.
    pub tool_call_format: ToolCallFormat,
    /// Chat template name for this model.
    pub chat_template: Option<String>,
    /// Stop tokens (token IDs).
    #[serde(default)]
    pub stop_tokens: Vec<u32>,
    /// Maximum number of parallel requests (1-8).
    #[serde(default = "default_parallel")]
    pub parallel: u32,
    /// Vision encoder configuration (optional).
    #[serde(default)]
    pub vision: Option<VisionConfig>,
    /// Working directory for the engine process.
    pub cwd: Option<String>,
    /// Additional environment variables.
    #[serde(default)]
    pub env: std::collections::HashMap<String, String>,
    /// Library directories (e.g., for GPU drivers).
    #[serde(default)]
    pub lib_dirs: Vec<String>,
    /// Backend variant (hip, cuda, etc.).
    pub backend: Option<String>,
    /// Log file path for engine stderr.
    pub log: Option<String>,
}

const fn default_parallel() -> u32 {
    1
}

/// Multi-model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiModelConfig {
    /// List of model configurations.
    pub models: Vec<ModelConfig>,
    /// Default model name (must match one of the models).
    pub default_model: Option<String>,
    /// Maximum time in seconds to wait for model switching.
    #[serde(default = "default_max_switch_timeout")]
    pub max_switch_timeout: f64,
}

const fn default_max_switch_timeout() -> f64 {
    300.0
}

impl MultiModelConfig {
    /// Load and parse a multi-model config from a JSON file.
    pub fn from_file(path: &str) -> Result<Self, crate::error::BridgeError> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| crate::error::BridgeError::ConfigRead(path.to_string(), e))?;

        let config: Self =
            serde_json::from_str(&content).map_err(|e| crate::error::BridgeError::ConfigParse(path.to_string(), e.to_string()))?;

        config.validate()?;
        Ok(config)
    }

    /// Validate the configuration.
    fn validate(&self) -> Result<(), BridgeError> {
        if self.models.is_empty() {
            return Err(BridgeError::ConfigParse(
                "default".to_string(),
                "At least one model must be configured".to_string(),
            ));
        }

        for model in &self.models {
            if model.model_name.is_empty() {
                return Err(BridgeError::ConfigParse(
                    model.model_name.clone(),
                    "model_name must be non-empty".to_string(),
                ));
            }

            if !std::path::Path::new(&model.exe).exists() {
                return Err(BridgeError::ConfigParse(
                    model.model_name.clone(),
                    format!("exe path does not exist: {}", model.exe),
                ));
            }

            if model.parallel < 1 || model.parallel > 8 {
                return Err(BridgeError::ConfigParse(
                    model.model_name.clone(),
                    format!(
                        "parallel must be 1-8, got {}",
                        model.parallel
                    ),
                ));
            }
        }

        Ok(())
    }
}
