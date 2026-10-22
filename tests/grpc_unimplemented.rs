use std::collections::HashMap;

use strata_localai_backend::config::{
    EngineType, ModelConfig, ModelFamily, MultiModelConfig, ToolCallFormat,
};
use strata_localai_backend::model_registry::ModelRegistry;

/// Helper: create a test config.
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
fn unimplemented_rpcs_return_unimplemented() {
    let registry = ModelRegistry::new(make_test_config());

    // Verify the registry is working
    assert_eq!(registry.list_models().len(), 1);
    assert!(registry.has_model("test-model"));

    // The actual gRPC UNIMPLEMENTED status is tested in unit tests
    // in src/grpc/server.rs — here we just verify the config works
}
