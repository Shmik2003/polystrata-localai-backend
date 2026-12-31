//! Default `ServerConfig` and `ModelOptions` constructors for tests.

use crate::backend::ModelOptions;
use crate::server_manager::config::ServerConfig;
use std::collections::HashMap;

/// Full `ServerConfig` populated with the exact prior default values.
///
/// Fields that a test needs to change are overridden through
/// `ServerConfigBuilder`; everything else keeps the value here so builders
/// match every old literal byte-for-byte.
#[must_use]
pub fn server_config_defaults() -> ServerConfig {
    ServerConfig {
        model_name: "test-model".to_string(),
        model_file: "/models/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 1200.0,
        env: HashMap::new(),
        engine: "strata".to_string(),
        context_length: 8192,
        gpu_id: 0,
        reasoning_budget_tokens: None,
        threads: 8,
        batch_size: 512,
        expert_profile: None,
        conversation_cache_mib: Some(8192),
        tail_skip: None,
        tokenizer: None,
        lib_dirs: Vec::new(),
        log_path: None,
        cuda_version: None,
        vision: true,
        // === Vision encoder configuration ===
        mm_proj: None,
        vision_exe: None,
        vision_gpu: Some(true),
        vision_max_tokens: None,
        vision_threads: None,
        ignore_batch: false,
        share_webui: false,
        api_monitor: false,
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

/// Default `ModelOptions` for tests (a tonic-generated type).
#[must_use]
pub fn model_options_defaults() -> ModelOptions {
    ModelOptions {
        model: "test-model".to_string(),
        model_path: "/models".to_string(),
        model_file: "/models/test.gguf".to_string(),
        context_size: 8192,
        ngpu_layers: -1,
        threads: 4,
        n_batch: 256,
        seed: 42,
        main_gpu: "0".to_string(),
        env_vars: HashMap::new(),
        ..Default::default()
    }
}

/// Helper mirroring the old inline `make_opts`: build `ModelOptions` for a model,
/// overriding `model` / `model_path` / `options` on top of the defaults.
#[must_use]
pub fn model_options(model: &str, model_path: &str, options: &[&str]) -> ModelOptions {
    ModelOptions {
        model: model.to_string(),
        model_path: model_path.to_string(),
        model_file: format!("{model_path}/{model}"),
        options: options
            .iter()
            .map(std::string::ToString::to_string)
            .collect(),
        ..model_options_defaults()
    }
}
