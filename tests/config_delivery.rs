use std::collections::HashMap;

use strata_localai_backend::server_manager::{
    SamplingConfig, ServerConfig, build_polystrata_config, write_config_to_temp,
};

fn make_strata_config() -> ServerConfig {
    ServerConfig {
        model_name: "qwen3.8".to_string(),
        model_path: "/models/qwen3.8-flash-next-Q2_0-00001-of-00004.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/home/user/Progs/PolyStrata/engine/strata".to_string(),
        context_length: 8192,
        n_gpu_layers: -1,
        gpu_id: 0,
        threads: 8,
        batch_size: 512,
        seed: 0,
        expert_profile: Some("/models/expert-profile.bin".to_string()),
        conversation_cache_mib: None,
        tail_skip: None,
        tokenizer: Some("/home/user/Progs/PolyStrata/pack/full/tokenizer".to_string()),
        lib_dirs: vec!["/usr/lib".to_string(), "/opt/lib".to_string()],
        log_path: Some("/var/log/strata.log".to_string()),
        cuda_version: Some(12),
        vision: true,
        mtp_layers: 0,
        spec_layers: 0,
        spec_min_p: 0.0,
        default_sampling: SamplingConfig {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            min_p: 0.0,
        },
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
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
    let args: Vec<&str> = json["args"].as_array().unwrap()
        .iter().map(|v| v.as_str().unwrap()).collect();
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
        model_path: "/models/glm5.3.pack".to_string(),
        conversation_cache_mib: Some(1024),
        tail_skip: Some(10),
        ..make_strata_config()
    };

    let json = build_polystrata_config(&config);

    let args: Vec<&str> = json["args"].as_array().unwrap()
        .iter().map(|v| v.as_str().unwrap()).collect();
    assert!(args.contains(&"--pack"));
    assert!(args.contains(&"--conversation-cache-mib"));
    assert!(args.contains(&"1024"));
    assert!(args.contains(&"--tail-skip"));
    assert!(args.contains(&"10"));
    assert!(!args.contains(&"--native"));
    assert!(!args.contains(&"--expert-profile"));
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
