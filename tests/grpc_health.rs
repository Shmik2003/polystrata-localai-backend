use std::sync::Arc;

use strata_localai_backend::model_registry::ModelRegistry;

/// Helper: create a temp directory with a strata config file for testing.
fn make_discovery_dir() -> tempfile::TempDir {
    let dir = tempfile::TempDir::new().unwrap();
    let config_path = dir.path().join("strata-test-models.json");
    std::fs::write(
        &config_path,
        r#"{
            "models": [
                {
                    "model_name": "test-model",
                    "engine": "strata",
                    "model_family": "qwen4exp",
                    "config_file": "strata-test.json",
                    "port": 8080,
                    "python_exe": "/usr/bin/python3",
                    "server_script": "serve/server.py"
                }
            ],
            "default_model": "test-model"
        }"#,
    )
    .unwrap();
    dir
}

#[test]
fn health_returns_ok() {
    let dir = make_discovery_dir();
    let registry = Arc::new(ModelRegistry::new(dir.path().to_str().unwrap()));

    // Verify the registry was created successfully
    assert_eq!(registry.list_models().len(), 1);
    assert!(registry.get_by_name("test-model").is_some());
}
