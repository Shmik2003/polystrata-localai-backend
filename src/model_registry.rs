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
                    engine_type: crate::config::EngineType::Strata,
                    model_family: crate::config::ModelFamily::Qwen4Exp,
                    exe: "/tmp/fake_exe".to_string(),
                    args: vec![],
                    tokenizer: None,
                    tool_call_format: crate::config::ToolCallFormat::NativeXml,
                    chat_template: None,
                    stop_tokens: vec![],
                    parallel: 1,
                    vision: None,
                    cwd: None,
                    env: HashMap::new(),
                    lib_dirs: vec![],
                    backend: None,
                    log: None,
                },
                crate::config::ModelConfig {
                    model_name: "qwen3.6".to_string(),
                    engine_type: crate::config::EngineType::StrataPoly,
                    model_family: crate::config::ModelFamily::Qwen35Moe,
                    exe: "/tmp/fake_exe".to_string(),
                    args: vec![],
                    tokenizer: None,
                    tool_call_format: crate::config::ToolCallFormat::NativeXml,
                    chat_template: None,
                    stop_tokens: vec![],
                    parallel: 4,
                    vision: None,
                    cwd: None,
                    env: HashMap::new(),
                    lib_dirs: vec![],
                    backend: None,
                    log: None,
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
        assert_eq!(model.parallel, 1);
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
