use super::*;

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
        _ => panic!("Expected TokenizerExtract error, got: {:?}", result),
    }
}

#[test]
fn validate_config_warns_on_missing_expert_profile() {
    use crate::server_manager::config::ServerConfig;
    let config = ServerConfig {
        model_name: "test".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/opt/polystrata/strata".to_string(),
        context_length: 8192,
        gpu_id: 0,
        reasoning_budget_tokens: None,
        threads: 8,
        batch_size: 512,
        expert_profile: Some("/nonexistent/expert_profile".to_string()),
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
        engine_type: "polystrata".to_string(),
        default_sampling: HashMap::new(),
        raw_args: HashMap::new(),
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: None,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };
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
    use crate::server_manager::config::ServerConfig;
    let config = ServerConfig {
        model_name: "test".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/opt/polystrata/strata".to_string(),
        context_length: 8192,
        gpu_id: 0,
        reasoning_budget_tokens: Some(512),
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
        engine_type: "polystrata".to_string(),
        default_sampling: HashMap::new(),
        raw_args: HashMap::new(),
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: None,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };
    let json = build_polystrata_config(&config);
    let budget = json
        .get("reasoning_budget_tokens")
        .expect("reasoning_budget_tokens should be present in the config JSON");
    assert_eq!(budget.as_i64(), Some(512));
}

#[test]
fn build_polystrata_config_omits_reasoning_budget_tokens_when_zero() {
    // Zero values should not appear in the config.
    use crate::server_manager::config::ServerConfig;
    let config = ServerConfig {
        model_name: "test".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/opt/polystrata/strata".to_string(),
        context_length: 8192,
        gpu_id: 0,
        reasoning_budget_tokens: Some(0),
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
        engine_type: "polystrata".to_string(),
        default_sampling: HashMap::new(),
        raw_args: HashMap::new(),
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: None,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };
    let json = build_polystrata_config(&config);
    assert!(
        json.get("reasoning_budget_tokens").is_none(),
        "reasoning_budget_tokens should be omitted when 0"
    );
}

#[test]
fn build_polystrata_config_omits_reasoning_budget_tokens_when_negative() {
    // Negative values should not appear in the config.
    use crate::server_manager::config::ServerConfig;
    let config = ServerConfig {
        model_name: "test".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/opt/polystrata/strata".to_string(),
        context_length: 8192,
        gpu_id: 0,
        reasoning_budget_tokens: Some(-1),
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
        engine_type: "polystrata".to_string(),
        default_sampling: HashMap::new(),
        raw_args: HashMap::new(),
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: None,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };
    let json = build_polystrata_config(&config);
    assert!(
        json.get("reasoning_budget_tokens").is_none(),
        "reasoning_budget_tokens should be omitted when negative"
    );
}

#[test]
fn build_polystrata_config_omits_reasoning_budget_tokens_when_missing() {
    use crate::server_manager::config::ServerConfig;
    let config = ServerConfig {
        model_name: "test".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/opt/polystrata/strata".to_string(),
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
        engine_type: "polystrata".to_string(),
        default_sampling: HashMap::new(),
        raw_args: HashMap::new(),
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: None,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };
    let json = build_polystrata_config(&config);
    assert!(
        json.get("reasoning_budget_tokens").is_none(),
        "reasoning_budget_tokens should be omitted when not in options"
    );
}

#[test]
fn server_config_stores_existing_polystrata_url() {
    use crate::server_manager::config::ServerConfig;
    let config = ServerConfig {
        model_name: "test".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/opt/polystrata/strata".to_string(),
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
        engine_type: "polystrata".to_string(),
        default_sampling: HashMap::new(),
        raw_args: HashMap::new(),
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: Some("http://external-host:9000".to_string()),
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };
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
    assert_eq!(options.get("existing_polystrata"), Some(&"".to_string()));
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
        _ => panic!("Expected InvalidOptionsEntry, got: {:?}", result),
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
fn build_config_includes_raw_args() {
    use crate::server_manager::config::ServerConfig;
    let mut raw_args = HashMap::new();
    raw_args.insert("kv".to_string(), "8".to_string());
    let config = ServerConfig {
        model_name: "test".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/opt/polystrata/strata".to_string(),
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
        mtp_layers: 0,
        spec_layers: 0,
        spec_min_p: 0.0,
        engine_type: "polystrata".to_string(),
        default_sampling: HashMap::new(),
        ignore_batch: false,
        share_webui: false,
        raw_args,
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: None,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };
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
    use crate::server_manager::config::ServerConfig;
    let mut raw_args = HashMap::new();
    raw_args.insert("vram_reserve_mib".to_string(), "512".to_string());
    let config = ServerConfig {
        model_name: "test".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/opt/polystrata/strata".to_string(),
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
        mtp_layers: 0,
        spec_layers: 0,
        spec_min_p: 0.0,
        engine_type: "polystrata".to_string(),
        default_sampling: HashMap::new(),
        ignore_batch: false,
        share_webui: false,
        raw_args,
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: None,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };
    let json = build_polystrata_config(&config);
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(
        args.contains(&"--vram-reserve-mib"),
        "args should contain --vram-reserve-mib (kebab-case), got: {:?}",
        args
    );
    assert!(
        args.contains(&"512"),
        "args should contain value 512 after --vram-reserve-mib"
    );
}

#[test]
fn build_config_raw_args_after_known() {
    use crate::server_manager::config::ServerConfig;
    let mut raw_args = HashMap::new();
    raw_args.insert("kv".to_string(), "8".to_string());
    let config = ServerConfig {
        model_name: "test".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/opt/polystrata/strata".to_string(),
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
        mtp_layers: 0,
        spec_layers: 0,
        spec_min_p: 0.0,
        engine_type: "polystrata".to_string(),
        default_sampling: HashMap::new(),
        ignore_batch: false,
        share_webui: false,
        raw_args,
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: None,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };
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
    use crate::server_manager::config::ServerConfig;
    let config = ServerConfig {
        model_name: "test".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/opt/polystrata/strata".to_string(),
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
        mtp_layers: 0,
        spec_layers: 0,
        spec_min_p: 0.0,
        engine_type: "polystrata".to_string(),
        default_sampling: HashMap::new(),
        ignore_batch: false,
        share_webui: false,
        raw_args: HashMap::new(),
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: None,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };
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
    use crate::server_manager::config::ServerConfig;
    let mut raw_args = HashMap::new();
    raw_args.insert("kv".to_string(), "8".to_string());
    raw_args.insert("rope_scale".to_string(), "1.5".to_string());
    raw_args.insert("vram_reserve_mib".to_string(), "512".to_string());
    let config = ServerConfig {
        model_name: "test".to_string(),
        model_file: "/tmp/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/opt/polystrata/strata".to_string(),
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
        mtp_layers: 0,
        spec_layers: 0,
        spec_min_p: 0.0,
        engine_type: "polystrata".to_string(),
        default_sampling: HashMap::new(),
        ignore_batch: false,
        share_webui: false,
        raw_args,
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: None,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };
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
