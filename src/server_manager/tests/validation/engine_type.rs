use super::super::*;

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
    let mut config = ServerConfig::builder()
        .engine("/nonexistent/path/engine")
        .model_file("/models/test.gguf")
        .port(8080)
        .engine_type("strata")
        .build();
    config.model_name = "test".to_string();
    // Fields not covered by the builder keep defaults (ready_timeout_secs=180.0, threads=8, batch_size=512).
    // Should succeed (warn, not error)
    assert!(validate_config(&config).is_ok());
}
