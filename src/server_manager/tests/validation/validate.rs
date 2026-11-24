use crate::error::BridgeError;

use super::super::*;

#[test]
fn validate_config_empty_model_name_fails() {
    let config = ServerConfig::builder()
        .engine("/home/user/Progs/PolyStrata/engine/strata")
        .model_file("/tmp/test.gguf")
        .build();
    // Override model_name to empty via direct field access (no builder method for this)
    let mut config = config;
    config.model_name = "".to_string();
    assert!(
        matches!(validate_config(&config), Err(BridgeError::ConfigValidation(msg)) if msg.contains("model_name"))
    );
}

#[test]
fn validate_config_valid_config_passes() {
    let config = ServerConfig::builder()
        .engine("/home/user/Progs/PolyStrata/engine/strata")
        .model_file("/models/qwen3.8.gguf")
        .build();
    assert!(validate_config(&config).is_ok());
}

#[test]
fn validate_config_args_non_empty() {
    let config = ServerConfig::builder()
        .engine("/home/user/Progs/PolyStrata/engine/strata")
        .model_file("/models/test.gguf")
        .build();
    let json = build_polystrata_config(&config);
    let args = json["args"].as_array().unwrap();
    assert!(args.len() >= 6);
}
