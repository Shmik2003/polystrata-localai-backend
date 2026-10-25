mod common;
mod engine;
mod validation;

use std::collections::HashMap;

use crate::error::BridgeError;

use super::*;

#[test]
fn server_config_base_url() {
    let config = ServerConfig {
        model_name: "test-model".to_string(), model_path: "/tmp/test.gguf".to_string(),
        port: 8080, host: "127.0.0.1".to_string(), ready_timeout_secs: 180.0,
        env: HashMap::new(), engine: "strata".to_string(), context_length: 131072,
        gpu_id: 0, threads: 8, batch_size: 512, expert_profile: None,
        conversation_cache_mib: None, tail_skip: None, tokenizer: None,
        lib_dirs: Vec::new(), log_path: None, cuda_version: None,
        vision: false, mtp_layers: 0, spec_layers: 0, spec_min_p: 0.0,
        python_exe: "python3".to_string(), server_script: "serve/server.py".to_string(),
    };
    assert_eq!(config.base_url(), "http://127.0.0.1:8080");
    assert_eq!(config.health_url(), "http://127.0.0.1:8080/health");
    assert_eq!(config.api_url(), "http://127.0.0.1:8080/v1/chat/completions");
}

#[test]
fn parse_options_valid_entries() {
    let entries = vec!["key1:value1".to_string(), "key2:value2".to_string(), "key3:value3".to_string()];
    let result = parse_options(&entries).unwrap();
    assert_eq!(result.len(), 3);
    assert_eq!(result.get("key1").unwrap(), "value1");
    assert_eq!(result.get("key2").unwrap(), "value2");
}

#[test]
fn parse_options_split_on_first_colon_and_whitespace() {
    let entries = vec!["lib_dirs:/usr/lib:/opt/lib".to_string(), "key : value ".to_string()];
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
    assert!(parse_options(&["".to_string(), ":value".to_string()]).is_err());
}

#[test]
fn parse_options_invalid_format_no_colon() {
    let result = parse_options(&["invalid_entry_no_colon".to_string()]);
    assert!(result.is_err());
    match result {
        Err(BridgeError::InvalidOptionsEntry(msg)) => assert!(msg.contains("invalid_entry_no_colon")),
        _ => panic!("Expected InvalidOptionsEntry"),
    }
}

#[test]
fn parse_options_case_sensitive_and_mixed_keys() {
    let entries = vec!["Key:value1".to_string(), "key:value2".to_string(),
        "port:8080".to_string(), "host:127.0.0.1".to_string(),
        "pooling:none".to_string(), "use_jinja:true".to_string(),
        "custom_unknown:some_value".to_string(),
    ];
    let result = parse_options(&entries).unwrap();
    assert_eq!(result.len(), 7);
    assert_eq!(result.get("Key").unwrap(), "value1");
    assert_eq!(result.get("key").unwrap(), "value2");
    assert_eq!(result.get("port").unwrap(), "8080");
    assert_eq!(result.get("host").unwrap(), "127.0.0.1");
}
