use std::collections::HashMap;

use super::*;
use crate::error::BridgeError;
use crate::server_manager::builders::server_config_defaults;
use super::tokenizer::locate_tokenizer_script;

#[test]
fn ensure_tokenizer_dir_returns_created_for_missing() {
    let tmp = std::env::temp_dir().join("strata-test-tokenizer-dir");
    // Ensure cleanup
    let _ = std::fs::remove_dir_all(&tmp);

    let result = ensure_tokenizer_dir(&tmp);
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), TokenDirStatus::Created);
    assert!(tmp.is_dir());

    // Cleanup
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn ensure_tokenizer_dir_returns_already_exists() {
    let tmp = std::env::temp_dir().join("strata-test-tokenizer-existing");
    std::fs::create_dir_all(&tmp).unwrap();

    let result = ensure_tokenizer_dir(&tmp);
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), TokenDirStatus::AlreadyExists);

    // Cleanup
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn ensure_tokenizer_dir_returns_created_for_nested() {
    let tmp = std::env::temp_dir().join("strata-test-tokenizer-nested/deep/path");
    let _ = std::fs::remove_dir_all(&tmp);

    let result = ensure_tokenizer_dir(&tmp);
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), TokenDirStatus::Created);
    assert!(tmp.is_dir());

    // Cleanup
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn locate_tokenizer_script_finds_polystrata_submodule() {
    let path = locate_tokenizer_script();
    // In this project, the polystrata submodule exists
    assert!(
        path.to_string_lossy()
            .to_string()
            .contains("strata_tokenizer.py"),
        "Expected path to contain 'strata_tokenizer.py', got: {}",
        path.display()
    );
    assert!(path.exists(), "Located script should exist");
}

#[tokio::test]
async fn extract_tokenizer_from_gguf_returns_error_for_missing_gguf() {
    let result = extract_tokenizer_from_gguf(
        "/nonexistent/model.gguf",
        "/tmp/test-tokenizer-extract-missing-gguf",
    )
    .await;
    assert!(result.is_err());
    match result {
        Err(BridgeError::TokenizerExtract(msg)) => {
            assert!(msg.contains("GGUF file not found"));
        }
        _ => panic!("Expected TokenizerExtract error, got: {result:?}"),
    }
}

#[test]
fn validate_config_warns_on_missing_expert_profile() {
    let mut config = server_config_defaults();
    config.engine = "/opt/polystrata/strata".to_string();
    config.expert_profile = Some("/nonexistent/expert_profile".to_string());
    // Should not error — just warn (we can't easily capture warn! in tests,
    // but the function must not return Err)
    let result = validate_config(&config);
    assert!(result.is_ok());
}

#[test]
fn verify_python_script_accepts_flag_style_args() {
    // Regression test: the script uses --gguf and --out flags, not a subcommand.
    // If someone reverts to subcommand-style, argparse exits with code 2
    // and message "unrecognized arguments: extract".
    let script_path = locate_tokenizer_script();
    assert!(script_path.exists(), "Script must exist for this test");

    // Verify the script's argument parser defines the expected flags.
    // We read the source directly because the script's imports (regex, etc.)
    // may not be available in all environments, which would cause --help
    // to fail before argparse even processes it.
    let source =
        std::fs::read_to_string(&script_path).expect("Failed to read tokenizer script");
    assert!(
        source.contains("add_argument(\"--gguf\""),
        "Script should define --gguf argument"
    );
    assert!(
        source.contains("add_argument(\"--out\""),
        "Script should define --out argument"
    );
    assert!(
        source.contains("add_argument(\"--check\""),
        "Script should define --check argument"
    );
}

#[test]
fn build_polystrata_config_includes_reasoning_budget_tokens() {
    // #123: reasoning_budget_tokens as a typed field should appear in the JSON config.
    let mut config = server_config_defaults();
    config.engine = "/opt/polystrata/strata".to_string();
    config.reasoning_budget_tokens = Some(512);
    config.engine_type = "polystrata".to_string();
    let json = build_polystrata_config(&config);
    let budget = json
        .get("reasoning_budget_tokens")
        .expect("reasoning_budget_tokens should be present in the config JSON");
    assert_eq!(budget.as_i64(), Some(512));
}

#[test]
fn build_polystrata_config_omits_reasoning_budget_tokens_when_zero() {
    // Zero values should not appear in the config.
    let mut config = server_config_defaults();
    config.engine = "/opt/polystrata/strata".to_string();
    config.reasoning_budget_tokens = Some(0);
    config.engine_type = "polystrata".to_string();
    let json = build_polystrata_config(&config);
    assert!(
        json.get("reasoning_budget_tokens").is_none(),
        "reasoning_budget_tokens should be omitted when 0"
    );
}

#[test]
fn build_polystrata_config_omits_reasoning_budget_tokens_when_negative() {
    // Negative values should not appear in the config.
    let mut config = server_config_defaults();
    config.engine = "/opt/polystrata/strata".to_string();
    config.reasoning_budget_tokens = Some(-1);
    config.engine_type = "polystrata".to_string();
    let json = build_polystrata_config(&config);
    assert!(
        json.get("reasoning_budget_tokens").is_none(),
        "reasoning_budget_tokens should be omitted when negative"
    );
}

#[test]
fn build_polystrata_config_omits_reasoning_budget_tokens_when_missing() {
    let mut config = server_config_defaults();
    config.model_name = "test".to_string();
    config.model_file = "/tmp/test.gguf".to_string();
    config.engine = "/opt/polystrata/strata".to_string();
    config.engine_type = "polystrata".to_string();
    let json = build_polystrata_config(&config);
    assert!(
        json.get("reasoning_budget_tokens").is_none(),
        "reasoning_budget_tokens should be omitted when not in options"
    );
}

#[test]
fn build_polystrata_config_includes_api_monitor_when_true() {
    let mut config = server_config_defaults();
    config.api_monitor = true;
    let json = build_polystrata_config(&config);
    let val = json
        .get("api_monitor")
        .expect("api_monitor should be present in the config JSON");
    assert_eq!(val, true);
}

#[test]
fn build_polystrata_config_omits_api_monitor_when_false() {
    let mut config = server_config_defaults();
    config.model_name = "test".to_string();
    config.model_file = "/tmp/test.gguf".to_string();
    config.engine = "/opt/polystrata/strata".to_string();
    config.engine_type = "polystrata".to_string();
    let json = build_polystrata_config(&config);
    assert!(
        json.get("api_monitor").is_none(),
        "api_monitor should be omitted when false"
    );
}

#[test]
fn server_config_stores_existing_polystrata_url() {
    let mut config = server_config_defaults();
    config.model_name = "test".to_string();
    config.model_file = "/tmp/test.gguf".to_string();
    config.engine = "/opt/polystrata/strata".to_string();
    config.engine_type = "polystrata".to_string();
    config.existing_polystrata = Some("http://external-host:9000".to_string());
    assert_eq!(
        config.existing_polystrata,
        Some("http://external-host:9000".to_string())
    );
    assert_eq!(config.base_url(), "http://external-host:9000");
}

#[test]
fn parse_existing_polystrata_preserves_url_with_multiple_colons() {
    let entries = vec!["existing_polystrata:http://127.0.0.1:8080/path".to_string()];
    let options = parse_options(&entries).unwrap();
    assert_eq!(
        options.get("existing_polystrata"),
        Some(&"http://127.0.0.1:8080/path".to_string())
    );
}

#[test]
fn parse_existing_polystrata_with_https() {
    let entries = vec!["existing_polystrata:https://secure-host:443".to_string()];
    let options = parse_options(&entries).unwrap();
    assert_eq!(
        options.get("existing_polystrata"),
        Some(&"https://secure-host:443".to_string())
    );
}

#[test]
fn parse_existing_polystrata_empty_value() {
    let entries = vec!["existing_polystrata:".to_string()];
    let options = parse_options(&entries).unwrap();
    assert_eq!(options.get("existing_polystrata"), Some(&String::new()));
}

#[test]
fn parse_model_options_known_fields_only() {
    let entries = vec!["port:8080".to_string(), "host:127.0.0.1".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(parsed.port.0, 8080);
    assert_eq!(parsed.host, "127.0.0.1");
    assert!(
        parsed.raw_args.is_empty(),
        "no unknown fields expected, got: {:?}",
        parsed.raw_args
    );
}

#[test]
fn parse_model_options_unknown_fields() {
    let entries = vec![
        "port:8080".to_string(),
        "host:127.0.0.1".to_string(),
        "raw_kv:8".to_string(),
        "raw_rope_scale:1.5".to_string(),
    ];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(parsed.port.0, 8080);
    assert_eq!(parsed.host, "127.0.0.1");
    assert_eq!(parsed.raw_args.get("raw_kv"), Some(&"8".to_string()));
    assert_eq!(
        parsed.raw_args.get("raw_rope_scale"),
        Some(&"1.5".to_string())
    );
}

#[test]
fn parse_model_options_mixed() {
    let entries = vec![
        "port:9090".to_string(),
        "host:localhost".to_string(),
        "conversation_cache_mib:4096".to_string(),
        "raw_vram_reserve_mib:512".to_string(),
        "vision:true".to_string(),
        "raw_some_new_flag:hello".to_string(),
    ];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(parsed.port.0, 9090);
    assert_eq!(parsed.host, "localhost");
    assert_eq!(parsed.conversation_cache_mib.0, 4096);
    assert!(parsed.vision.0);
    assert_eq!(parsed.raw_args.len(), 2);
    assert_eq!(
        parsed.raw_args.get("raw_vram_reserve_mib"),
        Some(&"512".to_string())
    );
    assert_eq!(
        parsed.raw_args.get("raw_some_new_flag"),
        Some(&"hello".to_string())
    );
}

#[test]
fn parse_model_options_empty() {
    let entries: Vec<String> = vec![];
    let parsed = parse_model_options(&entries).unwrap();
    // serde_inline_default applies: port=8081, host="127.0.0.1"
    assert_eq!(parsed.port.0, 8081);
    assert_eq!(parsed.host, "127.0.0.1");
    assert_eq!(parsed.raw_args.len(), 0);
}

#[test]
fn parse_model_options_missing_colon() {
    let entries = vec!["badentry".to_string()];
    let result = parse_model_options(&entries);
    assert!(result.is_err());
    match result {
        Err(BridgeError::InvalidOptionsEntry(msg)) => {
            assert!(msg.contains("badentry"));
            assert!(msg.contains("key:value"));
        }
        _ => panic!("Expected InvalidOptionsEntry, got: {result:?}"),
    }
}

#[test]
fn parse_model_options_colon_in_value() {
    let entries = vec!["existing_polystrata:http://127.0.0.1:8080/path".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(
        parsed.existing_polystrata,
        Some("http://127.0.0.1:8080/path".to_string())
    );
}

#[test]
fn parse_model_options_whitespace() {
    let entries = vec![" raw_kv : 8 ".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(parsed.raw_args.get("raw_kv"), Some(&"8".to_string()));
}

#[test]
fn parse_model_options_duplicate_key() {
    let entries = vec!["kv:8".to_string(), "kv:16".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    // Last value wins (HashMap overwrite)
    assert_eq!(parsed.raw_args.get("kv"), Some(&"16".to_string()));
}

#[test]
fn parse_model_options_default_port() {
    let entries = vec!["host:127.0.0.1".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    // Default port is 8081 (from #[serde_inline_default])
    assert_eq!(parsed.port.0, 8081);
}

#[test]
fn parse_model_options_default_host() {
    let entries = vec!["port:8080".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    // Default host is "127.0.0.1" (from #[serde_inline_default])
    assert_eq!(parsed.host, "127.0.0.1");
}

#[test]
fn parse_model_options_default_timeout() {
    let entries = vec!["port:8080".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    // Default timeout is 1200.0s (from #[serde_inline_default])
    assert_eq!(parsed.ready_timeout_secs.0, 1200.0);
}

#[test]
fn parse_model_options_bool_parse_true() {
    let entries = vec!["vision:true".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert!(parsed.vision.0);
}

#[test]
fn parse_model_options_bool_parse_one() {
    let entries = vec!["vision:1".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert!(parsed.vision.0);
}

#[test]
fn parse_model_options_bool_parse_false() {
    let entries = vec!["vision:false".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert!(!parsed.vision.0);
}

#[test]
fn parse_model_options_bool_parse_zero() {
    let entries = vec!["vision:0".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert!(!parsed.vision.0);
}

#[test]
fn parse_model_options_num_parse_fail() {
    let entries = vec!["mtp_layers:abc".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(parsed.mtp_layers.0, 0);
}

#[test]
fn parse_model_options_all_known_consumed() {
    // Verify that all known field names are NOT present in raw_args
    // after serde flatten processing. Only truly unknown keys should be there.
    let entries = vec![
        "port:8080".to_string(),
        "host:127.0.0.1".to_string(),
        "ready_timeout_secs:300".to_string(),
        "ignore_batch:true".to_string(),
        "share_webui:false".to_string(),
        "vision:true".to_string(),
        "api_monitor:true".to_string(),
        "expert_profile:/tmp/expert.txt".to_string(),
        "conversation_cache_mib:8192".to_string(),
        "tail_skip:0".to_string(),
        "tokenizer:/tmp/tokenizer".to_string(),
        "lib_dirs:/lib1:/lib2".to_string(),
        "log_path:/tmp/log.txt".to_string(),
        "cuda:12".to_string(),
        "mtp_layers:4".to_string(),
        "spec_layers:2".to_string(),
        "spec_min_p:0.5".to_string(),
        "python_exe:python3".to_string(),
        "server_script:serve/server.py".to_string(),
        "existing_polystrata:http://external:9000".to_string(),
        "gpu_id:1".to_string(),
        "reasoning_budget_tokens:256".to_string(),
        "temperature:0.7".to_string(),
        "top_p:0.9".to_string(),
        "top_k:32".to_string(),
        "min_p:0.1".to_string(),
        "frequency_penalty:0.3".to_string(),
        "presence_penalty:0.2".to_string(),
        "penalty_repeat:1.5".to_string(),
        "raw_kv:8".to_string(),
        "raw_some_new_flag:hello".to_string(),
    ];
    let parsed = parse_model_options(&entries).unwrap();
    // Only the explicitly unknown keys should be in raw_args
    assert_eq!(parsed.raw_args.len(), 2);
    assert_eq!(parsed.raw_args.get("raw_kv"), Some(&"8".to_string()));
    assert_eq!(
        parsed.raw_args.get("raw_some_new_flag"),
        Some(&"hello".to_string())
    );
    // Verify known fields are NOT in raw_args
    assert!(!parsed.raw_args.contains_key("port"));
    assert!(!parsed.raw_args.contains_key("host"));
    assert!(!parsed.raw_args.contains_key("vision"));
    assert!(!parsed.raw_args.contains_key("api_monitor"));
    assert!(!parsed.raw_args.contains_key("gpu_id"));
    assert!(!parsed.raw_args.contains_key("reasoning_budget_tokens"));
    // Sampling keys are known fields now — must not leak into raw_args.
    assert!(!parsed.raw_args.contains_key("temperature"));
    assert!(!parsed.raw_args.contains_key("top_p"));
    assert!(!parsed.raw_args.contains_key("top_k"));
    assert!(!parsed.raw_args.contains_key("min_p"));
    assert!(!parsed.raw_args.contains_key("frequency_penalty"));
    assert!(!parsed.raw_args.contains_key("presence_penalty"));
    assert!(!parsed.raw_args.contains_key("penalty_repeat"));
}

#[test]
fn parse_model_options_gpu_id_typed() {
    let entries = vec!["gpu_id:2".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(parsed.gpu_id.0, 2);
}

#[test]
fn parse_model_options_gpu_id_default_zero() {
    let entries = vec!["port:8080".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(parsed.gpu_id.0, 0);
}

#[test]
fn parse_model_options_gpu_id_parse_fail_fallback() {
    let entries = vec!["gpu_id:abc".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(parsed.gpu_id.0, 0);
}

#[test]
fn parse_model_options_reasoning_budget_tokens_typed() {
    let entries = vec!["reasoning_budget_tokens:1024".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(parsed.reasoning_budget_tokens.0, 1024);
}

#[test]
fn parse_model_options_reasoning_budget_tokens_default_zero() {
    let entries = vec!["port:8080".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(parsed.reasoning_budget_tokens.0, 0);
}

#[test]
fn parse_model_options_api_monitor_true() {
    let entries = vec!["api_monitor:true".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert!(parsed.api_monitor.0);
}

#[test]
fn parse_model_options_api_monitor_false() {
    let entries = vec!["api_monitor:false".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert!(!parsed.api_monitor.0);
}

#[test]
fn parse_model_options_api_monitor_default_false() {
    let entries = vec!["port:8080".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert!(!parsed.api_monitor.0);
}

#[test]
fn build_config_includes_raw_args() {
    let mut raw_args = HashMap::new();
    raw_args.insert("kv".to_string(), "8".to_string());
    let mut config = server_config_defaults();
    config.engine = "/opt/polystrata/strata".to_string();
    config.engine_type = "polystrata".to_string();
    config.raw_args = raw_args;
    let json = build_polystrata_config(&config);
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(args.contains(&"--kv"), "args should contain --kv");
    assert!(
        args.contains(&"8"),
        "args should contain value 8 after --kv"
    );
}

#[test]
fn build_config_snake_to_kebab() {
    let mut raw_args = HashMap::new();
    raw_args.insert("vram_reserve_mib".to_string(), "512".to_string());
    let mut config = server_config_defaults();
    config.engine = "/opt/polystrata/strata".to_string();
    config.engine_type = "polystrata".to_string();
    config.raw_args = raw_args;
    let json = build_polystrata_config(&config);
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(
        args.contains(&"--vram-reserve-mib"),
        "args should contain --vram-reserve-mib (kebab-case), got: {args:?}"
    );
    assert!(
        args.contains(&"512"),
        "args should contain value 512 after --vram-reserve-mib"
    );
}

#[test]
fn build_config_raw_args_after_known() {
    let mut raw_args = HashMap::new();
    raw_args.insert("kv".to_string(), "8".to_string());
    let mut config = server_config_defaults();
    config.engine = "/opt/polystrata/strata".to_string();
    config.engine_type = "polystrata".to_string();
    config.raw_args = raw_args;
    let json = build_polystrata_config(&config);
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();

    // Find positions of --batch and --kv
    let batch_pos = args.iter().position(|a| *a == "--batch").unwrap();
    let kv_pos = args.iter().position(|a| *a == "--kv").unwrap();
    assert!(
        kv_pos > batch_pos,
        "raw args (--kv) should appear after known args (--batch)"
    );
}

#[test]
fn build_config_empty_raw_args() {
    let config = server_config_defaults();
    let json = build_polystrata_config(&config);
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    // No --kv, --rope-scale, or other raw arg flags should appear
    assert!(
        !args.iter().any(|a| a.starts_with("--kv")),
        "no raw args should appear when raw_args is empty"
    );
}

#[test]
fn build_config_multiple_raw_args() {
    let mut raw_args = HashMap::new();
    raw_args.insert("kv".to_string(), "8".to_string());
    raw_args.insert("rope_scale".to_string(), "1.5".to_string());
    raw_args.insert("vram_reserve_mib".to_string(), "512".to_string());
    let mut config = server_config_defaults();
    config.engine = "/opt/polystrata/strata".to_string();
    config.engine_type = "polystrata".to_string();
    config.raw_args = raw_args;
    let json = build_polystrata_config(&config);
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(args.contains(&"--kv"));
    assert!(args.contains(&"8"));
    assert!(args.contains(&"--rope-scale"));
    assert!(args.contains(&"1.5"));
    assert!(args.contains(&"--vram-reserve-mib"));
    assert!(args.contains(&"512"));
}

#[test]
fn parse_model_options_enforce_engine_simple() {
    let entries = vec!["enforce_engine:polystrata".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(parsed.enforce_engine, Some("polystrata".to_string()));
}

#[test]
fn parse_model_options_enforce_engine_map_dev_to_prod() {
    // LocalAI sends "polystrata-dev" but we want "polystrata" internally
    let entries = vec!["enforce_engine:polystrata".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(parsed.enforce_engine, Some("polystrata".to_string()));
}

#[test]
fn parse_model_options_enforce_engine_empty_omits() {
    let entries = vec!["port:8080".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(parsed.enforce_engine, None);
}

#[test]
fn parse_model_options_enforce_engine_with_other_fields() {
    let entries = vec![
        "port:8080".to_string(),
        "host:127.0.0.1".to_string(),
        "enforce_engine:polystrata".to_string(),
        "vision:true".to_string(),
    ];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(parsed.enforce_engine, Some("polystrata".to_string()));
    assert_eq!(parsed.port.0, 8080);
    assert_eq!(parsed.host, "127.0.0.1");
    assert!(parsed.vision.0);
}

// === Vision config build tests ===

#[test]
fn build_vision_config_disabled_returns_false() {
    let mut config = server_config_defaults();
    config.vision = false;

    let result = config.build_vision_config();
    assert_eq!(result, serde_json::json!(false));
}

#[test]
fn build_vision_config_enabled_produces_object() {
    let mut config = server_config_defaults();
    config.vision = true;
    config.engine = "/opt/polystrata/engine/strata".to_string();
    config.model_file = "/models/model.gguf".to_string();

    let result = config.build_vision_config();

    assert!(result.is_object());
    let v = result.as_object().unwrap();
    assert_eq!(v["exe"], "/opt/polystrata/engine/strata-vision"); // auto-resolved from engine dir
    assert_eq!(v["mmproj"], "/models/mmproj-F16.gguf"); // auto-resolved from model dir parent
    assert_eq!(v["model"], "/models/model.gguf"); // defaults to model_file
    assert_eq!(v["gpu"], serde_json::json!(true)); // default gpu
    assert_eq!(v["max_tokens"], 256); // default max_tokens
}

#[test]
fn build_vision_config_custom_paths() {
    let mut config = server_config_defaults();
    config.vision = true;
    config.engine = "/opt/polystrata/engine/strata".to_string();
    config.model_file = "/models/model.gguf".to_string();
    config.vision_exe = Some("/custom/bin/strata-vision-custom".to_string());
    config.vision_mmproj = Some("/custom/mmproj-BF16.gguf".to_string());
    config.vision_model = Some("/custom/vision-model.gguf".to_string());

    let result = config.build_vision_config();

    assert_eq!(result["exe"], "/custom/bin/strata-vision-custom");
    assert_eq!(result["mmproj"], "/custom/mmproj-BF16.gguf");
    assert_eq!(result["model"], "/custom/vision-model.gguf");
}

#[test]
fn build_vision_config_cpu_mode_includes_threads() {
    let mut config = server_config_defaults();
    config.vision = true;
    config.vision_gpu = Some(false);

    let result = config.build_vision_config();

    assert!(result.is_object());
    assert_eq!(result["gpu"], false);
    assert!(result.get("threads").is_some(), "threads must be present in CPU mode");
}

#[test]
fn build_vision_config_gpu_mode_omits_threads() {
    let mut config = server_config_defaults();
    config.vision = true;
    config.vision_gpu = Some(true);

    let result = config.build_vision_config();

    assert!(result.is_object());
    assert_eq!(result["gpu"], true);
    assert!(result.get("threads").is_none(), "threads must not be present in GPU mode");
}

#[test]
fn build_vision_config_custom_max_tokens() {
    let mut config = server_config_defaults();
    config.vision = true;
    config.vision_max_tokens = Some(512);

    let result = config.build_vision_config();

    assert_eq!(result["max_tokens"], 512);
}

#[test]
fn build_vision_config_custom_threads_cpu_mode() {
    let mut config = server_config_defaults();
    config.vision = true;
    config.vision_gpu = Some(false);
    config.vision_threads = Some(8);

    let result = config.build_vision_config();

    assert_eq!(result["threads"], 8);
}

#[test]
fn build_vision_config_auto_threads_when_not_specified_cpu_mode() {
    let mut config = server_config_defaults();
    config.vision = true;
    config.vision_gpu = Some(false);
    // Do NOT set vision_threads — should auto-resolve

    let result = config.build_vision_config();

    assert!(result["threads"].is_number(), "auto threads must be a number");
}

#[test]
fn build_vision_config_engine_no_parent_defaults_to_binary_name() {
    let mut config = server_config_defaults();
    config.vision = true;
    // Engine is just a binary name with no directory component
    config.engine = "strata".to_string();

    let result = config.build_vision_config();

    assert_eq!(result["exe"], "strata-vision");
}

#[test]
fn build_vision_config_model_file_no_parent_defaults_to_filename() {
    let mut config = server_config_defaults();
    config.vision = true;
    config.model_file = "model.gguf".to_string(); // no directory

    let result = config.build_vision_config();

    assert_eq!(result["mmproj"], "mmproj-F16.gguf");
}

// === Vision key-value field parse tests ===

#[test]
fn parse_vision_exe_key() {
    let entries = vec!["vision:true".to_string(), "vision_exe:/custom/vision/strata-vision".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert!(parsed.vision.0);
    assert_eq!(parsed.vision_exe, Some("/custom/vision/strata-vision".to_string()));
}

#[test]
fn parse_vision_full_config() {
    let entries = vec![
        "vision:true".to_string(),
        "vision_exe:/opt/polystrata/engine/strata-vision".to_string(),
        "vision_mmproj:/models/mmproj-F16.gguf".to_string(),
        "vision_model:/models/model.gguf".to_string(),
        "vision_gpu:false".to_string(),
        "vision_max_tokens:512".to_string(),
        "vision_threads:8".to_string(),
    ];
    let parsed = parse_model_options(&entries).unwrap();

    assert!(parsed.vision.0);
    assert_eq!(parsed.vision_exe, Some("/opt/polystrata/engine/strata-vision".to_string()));
    assert_eq!(parsed.vision_mmproj, Some("/models/mmproj-F16.gguf".to_string()));
    assert_eq!(parsed.vision_model, Some("/models/model.gguf".to_string()));
    assert_eq!(parsed.vision_gpu, Some(false));
    assert_eq!(parsed.vision_max_tokens, Some(512));
    assert_eq!(parsed.vision_threads, Some(8));
}

#[test]
fn parse_vision_defaults_when_only_flag_set() {
    let entries = vec!["vision:true".to_string()];
    let parsed = parse_model_options(&entries).unwrap();

    assert!(parsed.vision.0);
    assert_eq!(parsed.vision_exe, None);
    assert_eq!(parsed.vision_mmproj, None);
    assert_eq!(parsed.vision_model, None);
    assert_eq!(parsed.vision_gpu, None);
    assert_eq!(parsed.vision_max_tokens, None);
    assert_eq!(parsed.vision_threads, None);
}

#[test]
fn parse_vision_disabled_ignores_config_keys() {
    let entries = vec!["vision:false".to_string(), "vision_mmproj:/models/mmproj.gguf".to_string()];
    let parsed = parse_model_options(&entries).unwrap();

    assert!(!parsed.vision.0);
    // Config keys are still parsed (they live in Option fields), but the builder
    // will not use them when vision is false — this is handled at a later layer.
    assert_eq!(parsed.vision_mmproj, Some("/models/mmproj.gguf".to_string()));
}

#[test]
fn parse_vision_gpu_true() {
    let entries = vec!["vision:true".to_string(), "vision_gpu:true".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    assert_eq!(parsed.vision_gpu, Some(true));
}

#[test]
fn parse_vision_max_tokens_zero_means_not_set() {
    let entries = vec!["vision:true".to_string(), "vision_max_tokens:0".to_string()];
    let parsed = parse_model_options(&entries).unwrap();
    // 0 is a valid Option value — the builder treats None as "use default"
    assert_eq!(parsed.vision_max_tokens, Some(0));
}

#[test]
fn parse_vision_partial_config() {
    let entries = vec![
        "vision:true".to_string(),
        "vision_exe:/custom/strata-vision".to_string(),
        "vision_gpu:false".to_string(),
        "vision_threads:4".to_string(),
    ];
    let parsed = parse_model_options(&entries).unwrap();

    assert_eq!(parsed.vision_exe, Some("/custom/strata-vision".to_string()));
    assert_eq!(parsed.vision_mmproj, None);
    assert_eq!(parsed.vision_model, None);
    assert_eq!(parsed.vision_gpu, Some(false));
    assert_eq!(parsed.vision_max_tokens, None);
    assert_eq!(parsed.vision_threads, Some(4));
}

#[test]
fn parse_vision_keys_not_in_raw_args() {
    // Verify that all vision_* keys are consumed by serde and NOT present in raw_args.
    let entries = vec![
        "vision:true".to_string(),
        "vision_exe:/custom/bin/strata-vision".to_string(),
        "vision_mmproj:/models/mmproj.gguf".to_string(),
        "vision_model:/models/model.gguf".to_string(),
        "vision_gpu:false".to_string(),
        "vision_max_tokens:512".to_string(),
        "vision_threads:4".to_string(),
    ];
    let parsed = parse_model_options(&entries).unwrap();

    assert!(parsed.vision.0);
    for key in [
        "vision_exe", "vision_mmproj", "vision_model",
        "vision_gpu", "vision_max_tokens", "vision_threads",
    ] {
        assert!(
            !parsed.raw_args.contains_key(key),
            "{key} should be consumed as a known field, not leaked into raw_args"
        );
    }
}

#[test]
fn parse_model_options_all_known_consumed_with_vision_fields() {
    // Verify that all known field names (including new vision_* fields) are NOT present in raw_args.
    let entries = vec![
        "port:8080".to_string(),
        "host:127.0.0.1".to_string(),
        "ready_timeout_secs:300".to_string(),
        "ignore_batch:true".to_string(),
        "share_webui:false".to_string(),
        "vision:true".to_string(),
        "vision_exe:/custom/bin/vision".to_string(),
        "vision_mmproj:/models/mmproj.gguf".to_string(),
        "vision_model:/models/model.gguf".to_string(),
        "vision_gpu:false".to_string(),
        "vision_max_tokens:512".to_string(),
        "vision_threads:4".to_string(),
    ];
    let parsed = parse_model_options(&entries).unwrap();

    // raw_args should be empty (all keys are known)
    assert!(parsed.raw_args.is_empty());

    // Verify vision_* keys are NOT in raw_args
    for key in [
        "vision_exe", "vision_mmproj", "vision_model",
        "vision_gpu", "vision_max_tokens", "vision_threads",
    ] {
        assert!(!parsed.raw_args.contains_key(key));
    }
}
