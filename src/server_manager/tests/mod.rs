mod common;
mod engine {
    pub mod config_basic;
    pub mod config_misc;
    pub mod config_sampling;
    pub mod config_vision;
    pub mod resolve;
}
mod validation {
    pub mod engine_type;
    pub mod lifecycle;
    pub mod register;
    pub mod validate;
}

use std::collections::HashMap;

use crate::backend::ModelOptions;
use crate::error::BridgeError;

use super::*;
use common::make_opts;

use crate::server_manager::builders::server_config_defaults;

#[test]
fn server_config_base_url() {
    let mut config = server_config_defaults();
    config.model_name = "test-model".to_string();
    config.model_file = "/tmp".to_string();
    config.context_length = 131_072;
    assert_eq!(config.base_url(), "http://127.0.0.1:8080");
    assert_eq!(config.health_url(), "http://127.0.0.1:8080/health");
}

#[test]
fn parse_options_valid_entries() {
    let entries = vec![
        "key1:value1".to_string(),
        "key2:value2".to_string(),
        "key3:value3".to_string(),
    ];
    let result = parse_options(&entries).unwrap();
    assert_eq!(result.len(), 3);
    assert_eq!(result.get("key1").unwrap(), "value1");
    assert_eq!(result.get("key2").unwrap(), "value2");
}

#[test]
fn parse_options_split_on_first_colon_and_whitespace() {
    let entries = vec![
        "lib_dirs:/usr/lib:/opt/lib".to_string(),
        "key : value ".to_string(),
    ];
    let result = parse_options(&entries).unwrap();
    assert_eq!(result.get("lib_dirs").unwrap(), "/usr/lib:/opt/lib");
    assert_eq!(result.get("key").unwrap(), "value");
}

#[test]
fn parse_options_duplicate_keys_last_wins() {
    let entries = vec!["key:first".to_string(), "key:second".to_string()];
    let result = parse_options(&entries).unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result.get("key").unwrap(), "second");
}

#[test]
fn parse_options_empty_and_invalid() {
    assert!(parse_options(&[]).unwrap().is_empty());
    assert!(parse_options(&[String::new(), ":value".to_string()]).is_err());
}

#[test]
fn parse_options_invalid_format_no_colon() {
    let result = parse_options(&["invalid_entry_no_colon".to_string()]);
    assert!(result.is_err());
    match result {
        Err(BridgeError::InvalidOptionsEntry(msg)) => {
            assert!(msg.contains("invalid_entry_no_colon"));
        }
        _ => panic!("Expected InvalidOptionsEntry"),
    }
}

#[test]
fn parse_options_case_sensitive_and_mixed_keys() {
    let entries = vec![
        "Key:value1".to_string(),
        "key:value2".to_string(),
        "port:8080".to_string(),
        "host:127.0.0.1".to_string(),
        "pooling:none".to_string(),
        "use_jinja:true".to_string(),
        "custom_unknown:some_value".to_string(),
    ];
    let result = parse_options(&entries).unwrap();
    assert_eq!(result.len(), 7);
    assert_eq!(result.get("Key").unwrap(), "value1");
    assert_eq!(result.get("key").unwrap(), "value2");
    assert_eq!(result.get("port").unwrap(), "8080");
    assert_eq!(result.get("host").unwrap(), "127.0.0.1");
}

#[test]
fn server_config_from_model_options_basic() {
    let opts = make_opts(
        "test-model",
        "/models/test.gguf",
        vec!["port:9000", "host:0.0.0.0"],
    );
    let options = parse_options(&opts.options).unwrap();
    let config = ServerConfig::from_model_options(
        &opts,
        9000,
        "0.0.0.0",
        "strata",
        60.0,
        None,
        None,
        None,
        None,
        Vec::new(),
        None,
        None,
        false,
        None,  // mm_proj (from LocalAI proto MMProto field)
        None,  // vision_exe
        None,  // vision_gpu
        None,  // vision_max_tokens
        None,  // vision_threads
        false,
        false,
        false,
        0,
        0,
        0.0,
        "strata".to_string(),
        HashMap::new(),
        options,
        0,
        None,
        "python3".to_string(),
        "serve/server.py".to_string(),
        None,
        None,
        false,
        None,
    );
    assert_eq!(config.model_name, "test-model");
    assert_eq!(config.model_file, "/models/test.gguf/test-model");
    assert_eq!(config.port, 9000);
    assert_eq!(config.host, "0.0.0.0");
    assert_eq!(config.engine, "strata");
    assert_eq!(config.context_length, 8192);
    assert_eq!(config.threads, 4);
    assert_eq!(config.batch_size, 256);
    assert_eq!(config.gpu_id, 0);
}

#[test]
fn server_config_from_model_options_min_values() {
    let opts = make_opts("min-test", "/models/min.gguf", vec![]);
    let opts = ModelOptions {
        context_size: 0,
        ngpu_layers: 0,
        threads: 0,
        n_batch: 0,
        seed: 0,
        main_gpu: "0".to_string(),
        options: vec![],
        env_vars: HashMap::new(),
        ..opts
    };
    let options = HashMap::new();
    let config = ServerConfig::from_model_options(
        &opts,
        8080,
        "127.0.0.1",
        "strata",
        180.0,
        None,
        None,
        None,
        None,
        Vec::new(),
        None,
        None,
        false,
        None,  // mm_proj (from LocalAI proto MMProto field)
        None,  // vision_exe
        None,  // vision_gpu
        None,  // vision_max_tokens
        None,  // vision_threads
        false,
        false,
        false,
        0,
        0,
        0.0,
        "strata".to_string(),
        HashMap::new(),
        options,
        0,
        None,
        "python3".to_string(),
        "serve/server.py".to_string(),
        None,
        None,
        false,
        None,
    );
    assert_eq!(config.context_length, 1);
    assert_eq!(config.threads, 1);
    assert_eq!(config.batch_size, 1);
}

#[test]
fn server_config_from_model_options_gpu_id() {
    let opts = make_opts("test", "/tmp/test.gguf", vec!["gpu_id:1"]);
    let options = parse_model_options(&opts.options).unwrap();
    let config = ServerConfig::from_model_options(
        &opts,
        8080,
        "127.0.0.1",
        "strata",
        180.0,
        None,
        None,
        None,
        None,
        Vec::new(),
        None,
        None,
        false,
        None,  // mm_proj (from LocalAI proto MMProto field)
        None,  // vision_exe
        None,  // vision_gpu
        None,  // vision_max_tokens
        None,  // vision_threads
        false,
        false,
        false,
        0,
        0,
        0.0,
        "strata".to_string(),
        HashMap::new(),
        options.clone().raw_args,
        options.gpu_id.0,
        None,
        "python3".to_string(),
        "serve/server.py".to_string(),
        None,
        None,
        false,
        None,
    );
    assert_eq!(config.gpu_id, 1);

    // Parse failure fallback
    let opts2 = make_opts("test2", "/tmp/test2.gguf", vec!["gpu_id:bad"]);
    let options2 = parse_model_options(&opts2.options).unwrap();
    let config2 = ServerConfig::from_model_options(
        &opts2,
        8080,
        "127.0.0.1",
        "strata",
        180.0,
        None,
        None,
        None,
        None,
        Vec::new(),
        None,
        None,
        false,
        None,  // mm_proj (from LocalAI proto MMProto field)
        None,  // vision_exe
        None,  // vision_gpu
        None,  // vision_max_tokens
        None,  // vision_threads
        false,
        false,
        false,
        0,
        0,
        0.0,
        "strata".to_string(),
        HashMap::new(),
        options2.raw_args,
        options2.gpu_id.0,
        None,
        "python3".to_string(),
        "serve/server.py".to_string(),
        None,
        None,
        false,
        None,
    );
    assert_eq!(config2.gpu_id, 0);
}
