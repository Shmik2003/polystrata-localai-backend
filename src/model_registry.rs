//! Model registry — auto-discovery and management of model configurations.
//!
//! Provides a unified interface for discovering models from PolyStrata config
//! files via glob-based auto-discovery and looking up model information.

use std::collections::HashMap;

use glob::glob;

use crate::config::{MultiModelConfig, ServerConfig};

/// Information about a discovered model.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    /// Model name.
    pub model_name: String,
    /// Engine type ("strata" or "strata-poly").
    pub engine: String,
    /// Model family (e.g., "qwen4exp", "qwen35moe").
    pub model_family: String,
    /// Path to the model config file.
    pub config_file: String,
    /// Port the server runs on.
    pub port: u16,
    /// Context length.
    pub context_length: u32,
    /// Quantization format.
    pub quantization: String,
    /// Whether the model supports vision.
    pub supports_vision: bool,
    /// Whether the model supports tool calls.
    pub supports_tool_call: bool,
}

/// Registry of available models, backed by glob-based auto-discovery.
pub struct ModelRegistry {
    polystrata_dir: String,
    models: HashMap<String, ModelInfo>,
}

impl ModelRegistry {
    /// Create a new ModelRegistry that auto-discovers models from the PolyStrata directory.
    pub fn new(polystrata_dir: &str) -> Self {
        let mut registry = Self {
            polystrata_dir: polystrata_dir.to_string(),
            models: HashMap::new(),
        };
        registry.discover_models();
        registry
    }

    /// Auto-discover models by scanning `strata-*-models.json` files
    /// and a `models.json` fallback.
    fn discover_models(&mut self) {
        // Scan for MultiModelConfig files (strata-*-models.json pattern)
        let pattern = format!("{}/strata-*-models.json", self.polystrata_dir);
        for path in glob(&pattern).expect("Failed to read glob pattern").flatten()
        {
            if let Ok(multi_config) = MultiModelConfig::from_file(path.to_str().unwrap()) {
                for model_config in &multi_config.models {
                    let server_config =
                        ServerConfig::from_model_config(model_config);
                    self.models.insert(
                        model_config.model_name.clone(),
                        ModelInfo {
                            model_name: model_config.model_name.clone(),
                            engine: model_config.engine.clone(),
                            model_family: model_config.model_family.clone(),
                            config_file: model_config.config_file.clone(),
                            port: server_config.port,
                            context_length: 32768,
                            quantization: "unknown".to_string(),
                            supports_vision: true,
                            supports_tool_call: true,
                        },
                    );
                }
            } else {
                tracing::debug!("Skipping non-MultiModelConfig file: {:?}", path);
            }
        }

        // Fallback: also check for models.json in the polystrata_dir
        let models_json = format!("{}/models.json", self.polystrata_dir);
        if std::path::Path::new(&models_json).exists() {
            if let Ok(multi_config) = MultiModelConfig::from_file(&models_json) {
                for model_config in &multi_config.models {
                    if !self.models.contains_key(&model_config.model_name) {
                        let server_config =
                            ServerConfig::from_model_config(model_config);
                        self.models.insert(
                            model_config.model_name.clone(),
                            ModelInfo {
                                model_name: model_config.model_name.clone(),
                                engine: model_config.engine.clone(),
                                model_family: model_config.model_family.clone(),
                                config_file: model_config.config_file.clone(),
                                port: server_config.port,
                                context_length: 32768,
                                quantization: "unknown".to_string(),
                                supports_vision: true,
                                supports_tool_call: true,
                            },
                        );
                    }
                }
            }
        }
    }

    /// List all discovered models.
    pub fn list_models(&self) -> Vec<&ModelInfo> {
        self.models.values().collect()
    }

    /// Get a model's info by name.
    pub fn get_by_name(&self, name: &str) -> Option<&ModelInfo> {
        self.models.get(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn make_discovery_dir() -> TempDir {
        let dir = TempDir::new().unwrap();
        // Create a MultiModelConfig file matching the strata-*-models.json pattern
        let config_path = dir.path().join("strata-qwen3.8-models.json");
        std::fs::write(
            &config_path,
            r#"{
                "models": [
                    {
                        "model_name": "qwen3.8-flash-next",
                        "engine": "strata",
                        "model_family": "qwen4exp",
                        "config_file": "strata-qwen3.8.json",
                        "port": 8080,
                        "python_exe": "/usr/bin/python3",
                        "server_script": "serve/server.py"
                    }
                ],
                "default_model": "qwen3.8-flash-next"
            }"#,
        )
        .unwrap();
        dir
    }

    #[test]
    fn discover_models() {
        let dir = make_discovery_dir();
        let registry = ModelRegistry::new(dir.path().to_str().unwrap());
        assert_eq!(registry.list_models().len(), 1);
        let model = registry.get_by_name("qwen3.8-flash-next").unwrap();
        assert_eq!(model.engine, "strata");
        assert_eq!(model.port, 8080);
        assert_eq!(model.context_length, 32768);
    }

    #[test]
    fn no_models_found() {
        let dir = TempDir::new().unwrap();
        let registry = ModelRegistry::new(dir.path().to_str().unwrap());
        assert_eq!(registry.list_models().len(), 0);
        assert!(registry.get_by_name("nonexistent").is_none());
    }

    #[test]
    fn model_info_fields() {
        let dir = make_discovery_dir();
        let registry = ModelRegistry::new(dir.path().to_str().unwrap());
        let model = registry.get_by_name("qwen3.8-flash-next").unwrap();
        assert_eq!(model.model_name, "qwen3.8-flash-next");
        assert_eq!(model.engine, "strata");
        assert_eq!(model.model_family, "qwen4exp");
        assert!(model.supports_vision);
        assert!(model.supports_tool_call);
    }
}
