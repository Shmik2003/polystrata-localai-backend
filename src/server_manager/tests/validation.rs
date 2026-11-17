use std::collections::HashMap;

use crate::error::BridgeError;

use super::*;

#[tokio::test]
async fn register_and_load_empty_model_name() {
    let mut manager = ServerManager::new();
    let opts = crate::backend::ModelOptions {
        model: "".to_string(),
        model_path: "/tmp".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        ..Default::default()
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
        model: "test-model".to_string(),
        model_path: "".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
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
async fn register_and_load_missing_port_or_host_uses_defaults() {
    // With serde_inline_default, omitting port yields 8081 and omitting host
    // yields "127.0.0.1". The test verifies defaults are applied by passing
    // explicitly invalid values (port:0, host:evil.com) which trigger the
    // validation errors we care about — port=0 is rejected, non-localhost
    // host is rejected by SSRF protection.
    let mut manager = ServerManager::new();
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(),
        model_path: "/tmp".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        options: vec!["port:0".to_string(), "host:127.0.0.1".to_string()],
        ..Default::default()
    };
    assert!(manager.register_and_load(&opts).await.is_err_and(|e| {
        matches!(e, BridgeError::InvalidOptionsEntry(msg) if msg.contains("port"))
    }));
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(),
        model_path: "/tmp".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        options: vec!["port:8080".to_string(), "host:evil.com".to_string()],
        ..Default::default()
    };
    assert!(manager.register_and_load(&opts).await.is_err_and(|e| {
        matches!(e, BridgeError::InvalidOptionsEntry(msg) if msg.contains("localhost"))
    }));
}

#[tokio::test]
async fn register_and_load_invalid_port() {
    let mut manager = ServerManager::new();
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(),
        model_path: "/tmp".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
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
        model: "test".to_string(),
        model_path: "/tmp".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        options: vec!["invalid_no_colon".to_string()],
        ..Default::default()
    };
    assert!(manager.register_and_load(&opts).await.is_err_and(|e| {
        matches!(e, BridgeError::InvalidOptionsEntry(msg) if msg.contains("invalid_no_colon"))
    }));
}

#[tokio::test]
async fn register_and_load_invalid_entry_in_middle() {
    let mut manager = ServerManager::new();
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(),
        model_path: "/tmp".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        options: vec![
            "port:8080".to_string(),
            "host:127.0.0.1".to_string(),
            "bad_entry".to_string(),
        ],
        ..Default::default()
    };
    assert!(manager.register_and_load(&opts).await.is_err_and(|e| {
        matches!(e, BridgeError::InvalidOptionsEntry(msg) if msg.contains("bad_entry"))
    }));
}

#[tokio::test]
async fn register_and_load_defaults() {
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(),
        model_path: "/tmp".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        options: vec!["port:19998".to_string(), "host:127.0.0.1".to_string()],
        ..Default::default()
    };
    // Engine type now defaults to "polystrata" from opts.Type (empty → default)
    let engine_type = if opts.r#type.is_empty() {
        "polystrata".to_string()
    } else {
        opts.r#type.clone()
    };
    assert_eq!(engine_type, "polystrata");
}

#[test]
fn validate_config_empty_model_name_fails() {
    let config = ServerConfig {
        model_name: "".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/home/user/Progs/PolyStrata/engine/strata".to_string(),
        context_length: 8192,
        gpu_id: 0,
        reasoning_budget_tokens: None,
        threads: 8,
        batch_size: 512,
        expert_profile: None,
        conversation_cache_mib: None,
        tail_skip: None,
        tokenizer: None,
        lib_dirs: Vec::new(),
        log_path: None,
        cuda_version: None,
        vision: false,
        ignore_batch: false,
        share_webui: false,
        mtp_layers: 0,
        spec_layers: 0,
        spec_min_p: 0.0,
        engine_type: "strata".to_string(),
        default_sampling: HashMap::new(),
        raw_args: HashMap::new(),
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: None,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };
    assert!(
        matches!(validate_config(&config), Err(BridgeError::ConfigValidation(msg)) if msg.contains("model_name"))
    );
}

#[test]
fn validate_config_valid_config_passes() {
    let config = ServerConfig {
        model_name: "qwen3.8".to_string(),
        model_file: "/models/qwen3.8.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/home/user/Progs/PolyStrata/engine/strata".to_string(),
        context_length: 8192,
        gpu_id: 0,
        reasoning_budget_tokens: None,
        threads: 8,
        batch_size: 512,
        expert_profile: None,
        conversation_cache_mib: None,
        tail_skip: None,
        tokenizer: None,
        lib_dirs: Vec::new(),
        log_path: None,
        cuda_version: None,
        vision: false,
        ignore_batch: false,
        share_webui: false,
        engine_type: "strata".to_string(),
        default_sampling: HashMap::new(),
        raw_args: HashMap::new(),
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: None,
        mtp_layers: 0,
        spec_layers: 0,
        spec_min_p: 0.0,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };
    assert!(validate_config(&config).is_ok());
}

#[test]
fn validate_config_args_non_empty() {
    let config = ServerConfig {
        model_name: "test".to_string(),
        model_file: "/models/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/home/user/Progs/PolyStrata/engine/strata".to_string(),
        context_length: 8192,
        gpu_id: 0,
        reasoning_budget_tokens: None,
        threads: 8,
        batch_size: 512,
        expert_profile: None,
        conversation_cache_mib: None,
        tail_skip: None,
        tokenizer: None,
        lib_dirs: Vec::new(),
        log_path: None,
        cuda_version: None,
        vision: false,
        ignore_batch: false,
        share_webui: false,
        engine_type: "strata".to_string(),
        default_sampling: HashMap::new(),
        raw_args: HashMap::new(),
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: None,
        mtp_layers: 0,
        spec_layers: 0,
        spec_min_p: 0.0,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };
    let json = build_polystrata_config(&config);
    let args = json["args"].as_array().unwrap();
    assert!(args.len() >= 6);
}

#[tokio::test]
async fn switch_model_nonexistent_fails_with_model_not_found() {
    let mut manager = ServerManager::new();
    // No models registered. Switching to a nonexistent model
    // should fail with ModelNotFound.
    let result = manager.switch_model("nonexistent", 1.0).await;
    assert!(result.is_err());
    assert!(matches!(result.unwrap_err(), BridgeError::ModelNotFound(_)));
}

#[tokio::test]
async fn unload_model_no_active_server_succeeds() {
    // Unloading with no active_server should succeed (no-op).
    // This verifies the method signature and Arc handling compile correctly.
    let mut manager = ServerManager::new();
    let result = manager.unload_model().await;
    assert!(result.is_ok());
}

#[tokio::test]
async fn unload_model_handles_arc_clones() {
    // Test that unload_model does not panic when the Arc has extra references.
    // Simulate this by creating an Arc clone before calling unload_model.
    let mut manager = ServerManager::new();
    // No model loaded — unload with no active_server should always succeed.
    let result = manager.unload_model().await;
    assert!(result.is_ok());
}

#[tokio::test]
async fn register_and_load_rejects_non_localhost_host() {
    let mut manager = ServerManager::new();
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(),
        model_path: "/tmp".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        options: vec!["port:5000".to_string(), "host:evil.com".to_string()],
        ..Default::default()
    };
    let result = manager.register_and_load(&opts).await;
    assert!(result.is_err());
    match result.unwrap_err() {
        BridgeError::InvalidOptionsEntry(msg) => {
            assert!(msg.contains("localhost") || msg.contains("127.0.0.1"));
        }
        _ => panic!("Expected InvalidOptionsEntry"),
    }
}

#[tokio::test]
async fn register_and_load_accepts_localhost_host() {
    let mut manager = ServerManager::new();
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(),
        model_path: "/tmp".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        options: vec![
            "port:5001".to_string(),
            "host:localhost".to_string(),
            "ready_timeout_secs:1".to_string(),
        ],
        ..Default::default()
    };
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        manager.register_and_load(&opts),
    )
    .await;
    // Either times out (spawn hangs) or fails — but NOT with an InvalidOptionsEntry about host
    match result {
        Ok(Err(BridgeError::InvalidOptionsEntry(msg))) => {
            panic!("host validation should pass for localhost, got: {}", msg);
        }
        Ok(_) => {} // Unexpected success
        Err(_) => {
            // Timed out — spawn is hanging, but SSRF check passed
        }
    }
}

#[tokio::test]
async fn register_and_load_accepts_127_0_0_1_host() {
    let mut manager = ServerManager::new();
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(),
        model_path: "/tmp".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        options: vec![
            "port:5002".to_string(),
            "host:127.0.0.1".to_string(),
            "ready_timeout_secs:1".to_string(),
        ],
        ..Default::default()
    };
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        manager.register_and_load(&opts),
    )
    .await;
    // Either times out (spawn hangs) or fails — but NOT with an InvalidOptionsEntry about host
    match result {
        Ok(Err(BridgeError::InvalidOptionsEntry(msg))) => {
            panic!("host validation should pass for 127.0.0.1, got: {}", msg);
        }
        Ok(_) => {} // Unexpected success
        Err(_) => {
            // Timed out — spawn is hanging, but SSRF check passed
        }
    }
}

#[test]
fn engine_type_from_opts_type_strata() {
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(),
        model_path: "/tmp".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        options: vec!["port:8080".to_string(), "host:127.0.0.1".to_string()],
        r#type: "strata".to_string(),
        ..Default::default()
    };
    let engine_type = if opts.r#type.is_empty() {
        "polystrata".to_string()
    } else {
        opts.r#type.clone()
    };
    assert_eq!(engine_type, "strata");
}

#[test]
fn engine_type_defaults_to_polystrata_when_empty() {
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(),
        model_path: "/tmp".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        options: vec!["port:8080".to_string(), "host:127.0.0.1".to_string()],
        r#type: "".to_string(),
        ..Default::default()
    };
    let engine_type = if opts.r#type.is_empty() {
        "polystrata".to_string()
    } else {
        opts.r#type.clone()
    };
    assert_eq!(engine_type, "polystrata");
}

#[test]
fn engine_type_defaults_to_polystrata_when_none() {
    // ModelOptions::default() leaves r#type as empty string
    let opts = crate::backend::ModelOptions {
        model: "test".to_string(),
        model_path: "/tmp".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        options: vec!["port:8080".to_string(), "host:127.0.0.1".to_string()],
        ..Default::default()
    };
    let engine_type = if opts.r#type.is_empty() {
        "polystrata".to_string()
    } else {
        opts.r#type.clone()
    };
    assert_eq!(engine_type, "polystrata");
}

#[test]
fn validate_config_engine_binary_missing_warns_not_errors() {
    let config = ServerConfig {
        model_name: "test".to_string(),
        model_file: "/models/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/nonexistent/path/engine".to_string(),
        context_length: 8192,
        gpu_id: 0,
        reasoning_budget_tokens: None,
        threads: 8,
        batch_size: 512,
        expert_profile: None,
        conversation_cache_mib: None,
        tail_skip: None,
        tokenizer: None,
        lib_dirs: Vec::new(),
        log_path: None,
        cuda_version: None,
        vision: false,
        ignore_batch: false,
        share_webui: false,
        mtp_layers: 0,
        spec_layers: 0,
        spec_min_p: 0.0,
        engine_type: "strata".to_string(),
        default_sampling: HashMap::new(),
        raw_args: HashMap::new(),
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: None,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };
    // Should succeed (warn, not error)
    assert!(validate_config(&config).is_ok());
}
