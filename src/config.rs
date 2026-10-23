//! Model configuration types for v3 (PolyStrata HTTP server architecture).
//!
//! Defines `ModelConfig`, `MultiModelConfig`, and `ExternalBackendsConfig`
//! for the v3 server-based configuration format.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::error::BridgeError;

/// Configuration for a single model backed by a PolyStrata HTTP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Human-readable model name.
    pub model_name: String,
    /// Engine type ("strata" or "strata-poly").
    pub engine: String,
    /// Model family (e.g., "qwen4exp", "qwen35moe", "glm5-next").
    pub model_family: String,
    /// Path to the PolyStrata server config JSON file.
    pub config_file: String,
    /// Port for the PolyStrata HTTP server.
    pub port: u16,
    /// Path to the Python executable for the server.
    pub python_exe: String,
    /// Path to the server script (e.g., "serve/server.py").
    pub server_script: String,
    /// Timeout in seconds for server ready check.
    #[serde(default = "default_ready_timeout")]
    pub ready_timeout_secs: f64,
    /// Additional environment variables.
    #[serde(default)]
    pub env: HashMap<String, String>,
}

fn default_ready_timeout() -> f64 {
    180.0
}

/// Configuration for the PolyStrata HTTP server process.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    /// Model name for HashMap keying.
    pub model_name: String,
    /// Path to the Python executable.
    pub python_exe: String,
    /// Path to the server script.
    pub server_script: String,
    /// Path to the model config JSON.
    pub model_config: String,
    /// Port to bind the server to.
    pub port: u16,
    /// Host to bind the server to.
    #[serde(default = "default_host")]
    pub host: String,
    /// Timeout in seconds for server ready check.
    #[serde(default = "default_ready_timeout")]
    pub ready_timeout_secs: f64,
    /// Additional environment variables.
    #[serde(default)]
    pub env: HashMap<String, String>,
    /// Engine type ("strata" or "strata-poly").
    #[serde(default = "default_engine")]
    pub engine: String,
}

fn default_host() -> String {
    "127.0.0.1".to_string()
}

fn default_engine() -> String {
    "strata".to_string()
}

impl ServerConfig {
    /// Create a ServerConfig from a ModelConfig.
    pub fn from_model_config(model: &ModelConfig) -> Self {
        Self {
            model_name: model.model_name.clone(),
            python_exe: model.python_exe.clone(),
            server_script: model.server_script.clone(),
            model_config: model.config_file.clone(),
            port: model.port,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: model.ready_timeout_secs,
            env: model.env.clone(),
            engine: model.engine.clone(),
        }
    }

    /// Get the base URL for this server.
    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
    }

    /// Get the health check URL.
    pub fn health_url(&self) -> String {
        format!("{}/health", self.base_url())
    }

    /// Get the API URL.
    pub fn api_url(&self) -> String {
        format!("{}/v1/chat/completions", self.base_url())
    }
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

fn default_max_switch_timeout() -> f64 {
    120.0
}

/// External backends configuration for multi-bridge setups.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExternalBackendsConfig(pub HashMap<String, String>);

impl MultiModelConfig {
    /// Load and parse a multi-model config from a JSON file.
    pub fn from_file(path: &str) -> Result<Self, BridgeError> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| BridgeError::ConfigRead(path.to_string(), e))?;

        let config: Self =
            serde_json::from_str(&content).map_err(|e| BridgeError::ConfigParse(path.to_string(), e.to_string()))?;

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

            if !std::path::Path::new(&model.python_exe).exists() {
                return Err(BridgeError::ConfigParse(
                    model.model_name.clone(),
                    format!("python_exe path does not exist: {}", model.python_exe),
                ));
            }

            if !model.engine.is_empty() && !model.engine.starts_with("strata") {
                return Err(BridgeError::ConfigParse(
                    model.model_name.clone(),
                    format!("unknown engine: {}", model.engine),
                ));
            }
        }

        if let Some(ref default_model) = self.default_model {
            if !self.models.iter().any(|m| &m.model_name == default_model) {
                return Err(BridgeError::ConfigParse(
                    "default".to_string(),
                    format!("default_model '{}' not found in models list", default_model),
                ));
            }
        }

        Ok(())
    }

    /// Get a model's configuration by name.
    pub fn get_model(&self, name: &str) -> Result<&ModelConfig, BridgeError> {
        self.models
            .iter()
            .find(|m| m.model_name == name)
            .ok_or_else(|| BridgeError::ModelNotFound(name.to_string()))
    }

    /// Get the server config for a model.
    pub fn get_server_config(&self, name: &str) -> Result<ServerConfig, BridgeError> {
        let model = self.get_model(name)?;
        Ok(ServerConfig::from_model_config(model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    fn make_test_config_json() -> NamedTempFile {
        let mut file = NamedTempFile::new().unwrap();
        writeln!(
            file,
            r#"{{
                "models": [
                    {{
                        "model_name": "qwen3.8",
                        "engine": "strata",
                        "model_family": "qwen4exp",
                        "config_file": "/tmp/strata-qwen3.8.json",
                        "port": 8080,
                        "python_exe": "/usr/bin/python3",
                        "server_script": "serve/server.py"
                    }}
                ],
                "default_model": "qwen3.8"
            }}"#
        ).unwrap();
        file
    }

    #[test]
    fn test_validation_passes() {
        let file = make_test_config_json();
        let config = MultiModelConfig::from_file(file.path().to_str().unwrap()).unwrap();
        assert_eq!(config.models.len(), 1);
        assert_eq!(config.default_model.as_deref(), Some("qwen3.8"));
    }

    #[test]
    fn test_model_not_found() {
        let file = make_test_config_json();
        let config = MultiModelConfig::from_file(file.path().to_str().unwrap()).unwrap();
        assert!(config.get_model("nonexistent").is_err());
    }

    #[test]
    fn test_server_config_from_model() {
        let model = ModelConfig {
            model_name: "test".to_string(),
            engine: "strata".to_string(),
            model_family: "qwen4exp".to_string(),
            config_file: "/tmp/test.json".to_string(),
            port: 8080,
            python_exe: "/usr/bin/python3".to_string(),
            server_script: "serve/server.py".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
        };
        let server_config = ServerConfig::from_model_config(&model);
        assert_eq!(server_config.port, 8080);
        assert_eq!(server_config.base_url(), "http://127.0.0.1:8080");
    }

    #[test]
    fn test_empty_model_name_fails_validation() {
        let mut file = NamedTempFile::new().unwrap();
        writeln!(
            file,
            r#"{{
                "models": [
                    {{
                        "model_name": "",
                        "engine": "strata",
                        "model_family": "qwen4exp",
                        "config_file": "/tmp/test.json",
                        "port": 8080,
                        "python_exe": "/usr/bin/python3",
                        "server_script": "serve/server.py"
                    }}
                ]
            }}"#
        ).unwrap();
        let result = MultiModelConfig::from_file(file.path().to_str().unwrap());
        assert!(result.is_err());
    }

    #[test]
    fn test_empty_models_fails_validation() {
        let mut file = NamedTempFile::new().unwrap();
        writeln!(file, r#"{{"models": [], "default_model": null}}"#).unwrap();
        let result = MultiModelConfig::from_file(file.path().to_str().unwrap());
        assert!(result.is_err());
    }
}
