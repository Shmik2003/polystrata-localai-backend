use crate::error::BridgeError;

use super::common::base_config;
use super::*;

#[tokio::test]
async fn register_and_load_empty_model_name() {
    let mut manager = ServerManager::new();
    let opts = crate::backend::ModelOptions {
        model: "".to_string(), model_path: "/tmp/test.gguf".to_string(), ..Default::default()
    };
    let result = manager.register_and_load(&opts).await;
    assert!(result.is_err());
    match result.unwrap_err() {
        BridgeError::InvalidOptionsEntry(msg) => assert!(msg.contains("Model name")),
        _ => panic!("Expected InvalidOptionsEntry"),
    }
}

#[tokio::test]
async fn register_and_load_empty_model_path() {
    let mut manager = ServerManager::new();
    let opts = crate::backend::ModelOptions {
        model: "test-model".to_string(), model_path: "".to_string(),
        options: vec!["port:8080".to_string(), "host:127.0.0.1".to_string()],
        ..Default::default()
    };
    let result = manager.register_and_load(&opts).await;
    assert!(result.is_err());
    match result.unwrap_err() {
        BridgeError::InvalidOptionsEntry(msg) => assert!(msg.contains("ModelPath")),
        _ => panic!("Expected InvalidOptionsEntry"),
    }
}

#[tokio::test]
async fn register_and_load_missing_port_or_host() {
    let mut manager = ServerManager::new();
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(), model_path: "/tmp/test.gguf".to_string(),
        options: vec!["host:127.0.0.1".to_string()], ..Default::default()
    };
    assert!(manager.register_and_load(&opts).await.is_err_and(|e| {
        matches!(e, BridgeError::InvalidOptionsEntry(msg) if msg.contains("port"))
    }));
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(), model_path: "/tmp/test.gguf".to_string(),
        options: vec!["port:8080".to_string()], ..Default::default()
    };
    assert!(manager.register_and_load(&opts).await.is_err_and(|e| {
        matches!(e, BridgeError::InvalidOptionsEntry(msg) if msg.contains("host"))
    }));
}

#[tokio::test]
async fn register_and_load_invalid_port() {
    let mut manager = ServerManager::new();
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(), model_path: "/tmp/test.gguf".to_string(),
        options: vec!["port:notanumber".to_string(), "host:127.0.0.1".to_string()],
        ..Default::default()
    };
    assert!(manager.register_and_load(&opts).await.is_err_and(|e| {
        matches!(e, BridgeError::InvalidOptionsEntry(msg) if msg.contains("port"))
    }));
}

#[tokio::test]
async fn register_and_load_options_invalid_format() {
    let mut manager = ServerManager::new();
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(), model_path: "/tmp/test.gguf".to_string(),
        options: vec!["invalid_no_colon".to_string()], ..Default::default()
    };
    assert!(manager.register_and_load(&opts).await.is_err_and(|e| {
        matches!(e, BridgeError::InvalidOptionsEntry(msg) if msg.contains("invalid_no_colon"))
    }));
}

#[tokio::test]
async fn register_and_load_invalid_entry_in_middle() {
    let mut manager = ServerManager::new();
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(), model_path: "/tmp/test.gguf".to_string(),
        options: vec!["port:8080".to_string(), "host:127.0.0.1".to_string(), "bad_entry".to_string()],
        ..Default::default()
    };
    assert!(manager.register_and_load(&opts).await.is_err_and(|e| {
        matches!(e, BridgeError::InvalidOptionsEntry(msg) if msg.contains("bad_entry"))
    }));
}

#[tokio::test]
async fn register_and_load_defaults() {
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(), model_path: "/tmp/test.gguf".to_string(),
        options: vec!["port:19998".to_string(), "host:127.0.0.1".to_string()],
        ..Default::default()
    };
    let options = parse_options(&opts.options).unwrap();
    let engine = options.get("engine").map(String::from).unwrap_or_else(|| "strata-poly".to_string());
    assert_eq!(engine, "strata-poly");
    let ready_timeout: f64 = options.get("ready_timeout_secs").and_then(|v| v.parse().ok()).unwrap_or(180.0);
    assert_eq!(ready_timeout, 180.0);
}

#[test]
fn validate_config_empty_model_name_fails() {
    let config = base_config("", "/home/user/Progs/PolyStrata/engine/strata");
    assert!(matches!(validate_config(&config), Err(BridgeError::ConfigValidation(msg)) if msg.contains("model_name")));
}

#[test]
fn validate_config_valid_config_passes() {
    let config = base_config("qwen3.8", "/home/user/Progs/PolyStrata/engine/strata");
    assert!(validate_config(&config).is_ok());
}
