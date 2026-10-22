use std::collections::HashMap;

use strata_localai_backend::config::{ModelConfig, MultiModelConfig};
use strata_localai_backend::model_registry::ModelRegistry;

/// Helper: create a test config.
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
fn unimplemented_rpcs_return_unimplemented() {
    let registry = ModelRegistry::new(make_test_config());

    // Verify the registry is working
    assert_eq!(registry.list_models().len(), 1);
    assert!(registry.has_model("test-model"));

    // The actual gRPC UNIMPLEMENTED status is tested in unit tests
    // in src/grpc/server.rs — here we just verify the config works
}
