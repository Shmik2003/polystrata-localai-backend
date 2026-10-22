//! Model registry — auto-discovery and management of model configurations.
//!
//! Provides a unified interface for looking up and managing model configurations.

use crate::config::MultiModelConfig;
use crate::error::BridgeError;

/// Registry of available models, backed by a multi-model configuration.
pub struct ModelRegistry {
    config: MultiModelConfig,
}

impl ModelRegistry {
    /// Create a new ModelRegistry from a multi-model configuration.
    pub fn new(config: MultiModelConfig) -> Self {
        Self { config }
    }

    /// Get a reference to the underlying configuration.
    pub fn config(&self) -> &MultiModelConfig {
        &self.config
    }

    /// Get a model's configuration by name.
    pub fn get_model(&self, name: &str) -> Result<&crate::config::ModelConfig, BridgeError> {
        self.config
            .models
            .iter()
            .find(|m| m.model_name == name)
            .ok_or_else(|| BridgeError::ModelNotFound(name.to_string()))
    }

    /// List all available model names.
    pub fn list_models(&self) -> Vec<String> {
        self.config
            .models
            .iter()
            .map(|m| m.model_name.clone())
            .collect()
    }

    /// Check if a model exists in the registry.
    pub fn has_model(&self, name: &str) -> bool {
        self.config.models.iter().any(|m| m.model_name == name)
    }

    /// Get the default model name, if configured.
    pub fn default_model(&self) -> Option<&str> {
        self.config.default_model.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn make_test_config() -> MultiModelConfig {
        MultiModelConfig {
            models: vec![
                crate::config::ModelConfig {
                    model_name: "qwen3.8".to_string(),
                    engine: "strata".to_string(),
                    model_family: "qwen4exp".to_string(),
                    config_file: "strata-qwen3.8.json".to_string(),
                    port: 8080,
                    python_exe: "/usr/bin/python3".to_string(),
                    server_script: "serve/server.py".to_string(),
                    ready_timeout_secs: 180.0,
                    env: HashMap::new(),
                },
                crate::config::ModelConfig {
                    model_name: "qwen3.6".to_string(),
                    engine: "strata-poly".to_string(),
                    model_family: "qwen35moe".to_string(),
                    config_file: "strata-poly-qwen3.6.json".to_string(),
                    port: 8081,
                    python_exe: "/usr/bin/python3".to_string(),
                    server_script: "serve/server.py".to_string(),
                    ready_timeout_secs: 180.0,
                    env: HashMap::new(),
                },
            ],
            default_model: Some("qwen3.8".to_string()),
            max_switch_timeout: 300.0,
        }
    }

    #[test]
    fn registry_creation() {
        let registry = ModelRegistry::new(make_test_config());
        assert_eq!(registry.list_models().len(), 2);
    }

    #[test]
    fn get_model() {
        let registry = ModelRegistry::new(make_test_config());
        let model = registry.get_model("qwen3.8").unwrap();
        assert_eq!(model.model_name, "qwen3.8");
        assert_eq!(model.port, 8080);
    }

    #[test]
    fn model_not_found() {
        let registry = ModelRegistry::new(make_test_config());
        let result = registry.get_model("nonexistent");
        assert!(result.is_err());
    }

    #[test]
    fn has_model() {
        let registry = ModelRegistry::new(make_test_config());
        assert!(registry.has_model("qwen3.8"));
        assert!(!registry.has_model("nonexistent"));
    }

    #[test]
    fn default_model() {
        let registry = ModelRegistry::new(make_test_config());
        assert_eq!(registry.default_model(), Some("qwen3.8"));
    }
}
