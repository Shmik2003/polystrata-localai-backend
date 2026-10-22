use std::collections::HashMap;
use std::sync::Arc;

use strata_localai_backend::config::{
    EngineType, ModelConfig, ModelFamily, MultiModelConfig, ToolCallFormat,
};
use strata_localai_backend::model_registry::ModelRegistry;

/// Helper: create an in-memory config for testing.
fn make_test_config() -> MultiModelConfig {
    MultiModelConfig {
        models: vec![ModelConfig {
            model_name: "test-model".to_string(),
            engine_type: EngineType::Strata,
            model_family: ModelFamily::Qwen4Exp,
            exe: "/tmp/fake_exe".to_string(),
            args: vec![],
            tokenizer: None,
            tool_call_format: ToolCallFormat::NativeXml,
            chat_template: None,
            stop_tokens: vec![],
            parallel: 1,
            vision: None,
            cwd: None,
            env: HashMap::new(),
            lib_dirs: vec![],
            backend: None,
            log: None,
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
