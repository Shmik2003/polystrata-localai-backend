use std::collections::HashMap;

use strata_localai_backend::server_manager::{
    build_polystrata_config, write_config_to_temp, ServerConfig,
};

fn make_strata_config() -> ServerConfig {
    ServerConfig {
        model_name: "qwen3.8".to_string(),
        model_file: "/models/qwen3.8-flash-next-Q2_0-00001-of-00004.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/home/user/Progs/PolyStrata/engine/strata".to_string(),
        context_length: 8192,
        gpu_id: 0,
        threads: 8,
        batch_size: 512,
        expert_profile: Some("/models/expert-profile.bin".to_string()),
        conversation_cache_mib: None,
        tail_skip: None,
        tokenizer: Some("/home/user/Progs/PolyStrata/pack/full/tokenizer".to_string()),
        lib_dirs: vec!["/usr/lib".to_string(), "/opt/lib".to_string()],
        log_path: Some("/var/log/strata.log".to_string()),
        cuda_version: Some(12),
        vision: true,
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
        reasoning_budget_tokens: None,
        existing_polystrata: None,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    }
}

#[test]
fn config_delivery_strata_produces_valid_json() {
    let config = make_strata_config();
    let json = build_polystrata_config(&config);

    // Validate top-level keys
    assert!(json.get("exe").is_some());
    assert!(json.get("args").is_some());
    assert!(json.get("cwd").is_some());
    assert!(json.get("tokenizer").is_some());
    assert!(json.get("model_name").is_some());
    assert!(json.get("gpu").is_some());
    assert!(json.get("env").is_some());
    assert!(json.get("cuda").is_some());
    assert!(json.get("vision").is_some());

    // Validate args contain required entries
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(args.contains(&"--native"));
    assert!(args.contains(&"/models/qwen3.8-flash-next-Q2_0-00001-of-00004.gguf"));
    assert!(args.contains(&"--max-context"));
    assert!(args.contains(&"8192"));
    assert!(args.contains(&"--prefill"));
    assert!(args.contains(&"auto"));
    assert!(args.contains(&"--threads"));
    assert!(args.contains(&"8"));
}

#[test]
fn config_delivery_strata_poly_produces_valid_json() {
    let config = ServerConfig {
        engine: "/home/user/Progs/PolyStrata/engine-poly/strata-poly".to_string(),
        model_file: "/models/glm5.3.pack".to_string(),
        conversation_cache_mib: Some(1024),
        tail_skip: Some(10),
        engine_type: "polystrata".to_string(),
        ..make_strata_config()
    };

    let json = build_polystrata_config(&config);

    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(args.contains(&"--pack"));
    assert!(args.contains(&"--conversation-cache-mib"));
    assert!(args.contains(&"1024"));
    assert!(args.contains(&"--tail-skip"));
    assert!(args.contains(&"10"));
    assert!(!args.contains(&"--native"));
    assert!(!args.contains(&"--expert-profile"));
}

#[test]
fn config_delivery_strata_full_spec_compliance() {
    let config = ServerConfig {
        model_name: "qwen3.8-flash-next".to_string(),
        model_file: "/models/qwen3.8-flash-next-Q2_0-00001-of-00004.gguf".to_string(),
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
        expert_profile: Some("/models/expert-profile.bin".to_string()),
        conversation_cache_mib: None,
        tail_skip: None,
        tokenizer: Some("/home/user/Progs/PolyStrata/pack/full/tokenizer".to_string()),
        lib_dirs: vec!["/usr/lib".to_string(), "/opt/lib".to_string()],
        log_path: Some("/var/log/strata-qwen3.8.log".to_string()),
        cuda_version: Some(12),
        vision: true,
        ignore_batch: false,
        share_webui: false,
        mtp_layers: 4,
        spec_layers: 4,
        spec_min_p: 0.5,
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

    let json = build_polystrata_config(&config);

    // Verify all SETUP_KEYS present
    assert!(json.get("exe").is_some());
    assert!(json.get("args").is_some());
    assert!(json.get("cwd").is_some());
    assert!(json.get("tokenizer").is_some());
    assert!(json.get("model_name").is_some());
    assert!(json.get("display_name").is_some());
    assert!(json.get("log").is_some());
    assert!(json.get("lib_dirs").is_some());
    assert!(json.get("port").is_some());
    assert!(json.get("host").is_some());
    assert!(json.get("gpu").is_some());
    assert!(json.get("env").is_some());
    assert!(json.get("vision").is_some());
    assert!(json.get("cuda").is_some());

    // Verify exe path
    assert_eq!(json["exe"], "/home/user/Progs/PolyStrata/engine/strata");

    // Verify CWD
    assert_eq!(json["cwd"], "/home/user/Progs/PolyStrata");

    // Verify all args
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();

    // Required strata args
    assert!(args.contains(&"--native"));
    assert!(args.contains(&"/models/qwen3.8-flash-next-Q2_0-00001-of-00004.gguf"));
    assert!(args.contains(&"--max-context"));
    assert!(args.contains(&"8192"));
    assert!(args.contains(&"--prefill"));
    assert!(args.contains(&"auto"));
    assert!(args.contains(&"--threads"));
    assert!(args.contains(&"8"));
    assert!(args.contains(&"--batch"));
    assert!(args.contains(&"512"));

    // Optional strata args
    assert!(args.contains(&"--expert-profile"));
    assert!(args.contains(&"/models/expert-profile.bin"));
    assert!(args.contains(&"--expert-cache"));
    assert!(args.contains(&"auto"));
    assert!(args.contains(&"--mtp"));
    assert!(args.contains(&"4"));
    assert!(args.contains(&"--spec"));
    assert!(args.contains(&"4"));
    assert!(args.contains(&"--spec-min-p"));
    assert!(args.contains(&"0.5"));

    // Verify vision is boolean true
    assert_eq!(json["vision"], true);

    // Verify display_name matches model_name
    assert_eq!(json["display_name"], "qwen3.8-flash-next");
}

#[test]
fn config_delivery_strata_poly_full_spec_compliance() {
    let config = ServerConfig {
        model_name: "glm5.3-flash".to_string(),
        model_file: "/models/glm5.3.pack".to_string(),
        port: 8081,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/home/user/Progs/PolyStrata/engine-poly/strata-poly".to_string(),
        context_length: 32768,
        gpu_id: 0,
        threads: 4,
        batch_size: 256,
        expert_profile: None,
        conversation_cache_mib: Some(1024),
        tail_skip: Some(10),
        tokenizer: None,
        lib_dirs: Vec::new(),
        log_path: None,
        cuda_version: None,
        vision: false,
        ignore_batch: false,
        share_webui: false,
        engine_type: "polystrata".to_string(),
        default_sampling: HashMap::new(),
        raw_args: HashMap::new(),
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        mtp_layers: 0,
        spec_layers: 0,
        spec_min_p: 0.0,
        existing_polystrata: None,
        reasoning_budget_tokens: None,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    };

    let json = build_polystrata_config(&config);

    // Verify CWD
    assert_eq!(json["cwd"], "/home/user/Progs/PolyStrata");

    // Verify args
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();

    // Required strata-poly args
    assert!(args.contains(&"--pack"));
    assert!(args.contains(&"/models/glm5.3.pack"));
    assert!(args.contains(&"--max-context"));
    assert!(args.contains(&"32768"));
    assert!(args.contains(&"--prefill"));
    assert!(args.contains(&"auto"));
    assert!(args.contains(&"--threads"));
    assert!(args.contains(&"4"));
    assert!(args.contains(&"--batch"));
    assert!(args.contains(&"256"));

    // Optional strata-poly args
    assert!(args.contains(&"--conversation-cache-mib"));
    assert!(args.contains(&"1024"));
    assert!(args.contains(&"--tail-skip"));
    assert!(args.contains(&"10"));

    // Verify NO strata-specific args
    assert!(!args.contains(&"--native"));
    assert!(!args.contains(&"--expert-profile"));
    assert!(!args.contains(&"--mtp"));
    assert!(!args.contains(&"--spec"));
    assert!(!args.contains(&"--expert-cache"));

    // Verify vision is boolean false
    assert_eq!(json["vision"], false);
}

#[tokio::test]
async fn config_delivery_temp_file_exists_and_cleaned_up() {
    let config = make_strata_config();
    let json = build_polystrata_config(&config);
    let (tmpfile, path) = write_config_to_temp(&json).unwrap();

    // File exists
    assert!(std::path::Path::new(&path).exists());

    // File contains valid JSON
    let content = std::fs::read_to_string(&path).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&content).unwrap();
    assert_eq!(parsed["model_name"], "qwen3.8");

    // File is cleaned up after drop
    drop(tmpfile);
    assert!(!std::path::Path::new(&path).exists());
}
