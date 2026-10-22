use std::collections::HashMap;
use std::sync::Arc;

use strata_localai_backend::config::{ModelConfig, MultiModelConfig};
use strata_localai_backend::model_registry::ModelRegistry;

/// Helper: create an in-memory config for testing.
fn make_test_config() -> MultiModelConfig {
    MultiModelConfig {
        models: vec![ModelConfig {
            model_name: "test-model".to_string(),
            engine: "strata".to_string(),
            model_family: "qwen4exp".to_string(),
            config_file: "strata-test.json".to_string(),
            port: 8080,
            python_exe: "/usr/bin/python3".to_string(),
            server_script: "serve/server.py".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
        }],
        default_model: Some("test-model".to_string()),
        max_switch_timeout: 300.0,
    }
}

#[test]
fn health_returns_ok() {
    let config = make_test_config();
    let registry = Arc::new(ModelRegistry::new(config));

    // Verify the registry was created successfully
    assert_eq!(registry.list_models().len(), 1);
    assert!(registry.has_model("test-model"));
}
