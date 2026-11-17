//! Shared test fixtures for server_manager tests.

use std::collections::HashMap;

use crate::backend::ModelOptions;

/// Build a default ServerConfig for validate_config tests.
#[allow(dead_code)]
pub fn base_config(model_name: &str, engine: &str) -> super::super::config::ServerConfig {
    super::super::config::ServerConfig {
        model_name: model_name.to_string(),
        model_file: "/models/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: engine.to_string(),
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
        }
}

/// Build a ModelOptions for register_and_load tests.
pub fn make_opts(model: &str, model_path: &str, options: Vec<&str>) -> ModelOptions {
    ModelOptions {
        model: model.to_string(),
        model_path: model_path.to_string(),
        model_file: format!("{}/{}", model_path, model).to_string(),
        context_size: 8192,
        ngpu_layers: -1,
        threads: 4,
        n_batch: 256,
        seed: 42,
        main_gpu: "0".to_string(),
        options: options.into_iter().map(String::from).collect(),
        env_vars: HashMap::new(),
        ..Default::default()
    }
}

/// Build a strata engine config for build_polystrata_config tests.
pub fn strata_config() -> super::super::config::ServerConfig {
    super::super::config::ServerConfig {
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
        expert_profile: Some("/models/expert-profile.bin".to_string()),
        conversation_cache_mib: None,
        tail_skip: None,
        tokenizer: Some("/models/tokenizer".to_string()),
        lib_dirs: vec!["/usr/lib".to_string()],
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
            existing_polystrata: None,
            mock_scripts: None,
            mock_lazy: false,
            enforce_engine: None,
        }
}

/// Build a strata-poly engine config for build_polystrata_config tests.
pub fn poly_config() -> super::super::config::ServerConfig {
    super::super::config::ServerConfig {
        model_name: "qwen3.6-35b-a3b-ud-q4_k_m".to_string(),
        model_file: "/models/qwen36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf".to_string(),
        port: 8081,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "/home/user/Progs/PolyStrata/engine-poly/strata-poly".to_string(),
        context_length: 131072,
        gpu_id: 0,
        reasoning_budget_tokens: None,
        threads: 8,
        batch_size: 512,
        expert_profile: Some("/models/qwen36/expert-profile.txt".to_string()),
        conversation_cache_mib: Some(8192),
        tail_skip: Some(6),
        tokenizer: Some("/models/qwen36/tokenizer".to_string()),
        lib_dirs: vec!["/usr/local/cuda-12.9/lib64".to_string()],
        log_path: Some("/var/log/strata-qwen36.log".to_string()),
        cuda_version: Some(12),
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
        }
}
