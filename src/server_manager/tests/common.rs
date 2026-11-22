//! Shared test fixtures for server_manager tests.

use std::collections::HashMap;

use crate::backend::ModelOptions;
use crate::server_manager::builders::{model_options, server_config_defaults};

/// Build a default ServerConfig for validate_config tests.
#[allow(dead_code)]
pub fn base_config(model_name: &str, engine: &str) -> super::super::config::ServerConfig {
    let mut config = server_config_defaults();
    config.model_name = model_name.to_string();
    config.engine = engine.to_string();
    config
}

/// Build a ModelOptions for register_and_load tests.
pub fn make_opts(model: &str, model_path: &str, options: Vec<&str>) -> ModelOptions {
    let mut opts = model_options(model, model_path, &options);
    opts.context_size = 8192;
    opts.ngpu_layers = -1;
    opts.threads = 4;
    opts.n_batch = 256;
    opts.seed = 42;
    opts.main_gpu = "0".to_string();
    opts
}

/// Build a strata engine config for build_polystrata_config tests.
pub fn strata_config() -> super::super::config::ServerConfig {
    let mut c = server_config_defaults();
    c.model_name = "qwen3.8".to_string();
    c.model_file = "/models/qwen3.8.gguf".to_string();
    c.engine = "/home/user/Progs/PolyStrata/engine/strata".to_string();
    c.expert_profile = Some("/models/expert-profile.bin".to_string());
    c.tokenizer = Some("/models/tokenizer".to_string());
    c.lib_dirs = vec!["/usr/lib".to_string()];
    c.log_path = Some("/var/log/strata.log".to_string());
    c.cuda_version = Some(12);
    c.vision = true;
    c
}

/// Build a strata-poly engine config for build_polystrata_config tests.
pub fn poly_config() -> super::super::config::ServerConfig {
    let mut c = server_config_defaults();
    c.model_name = "qwen3.6-35b-a3b-ud-q4_k_m".to_string();
    c.model_file = "/models/qwen36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf".to_string();
    c.port = 8081;
    c.engine = "/home/user/Progs/PolyStrata/engine-poly/strata-poly".to_string();
    c.context_length = 131072;
    c.expert_profile = Some("/models/qwen36/expert-profile.txt".to_string());
    c.conversation_cache_mib = Some(8192);
    c.tail_skip = Some(6);
    c.tokenizer = Some("/models/qwen36/tokenizer".to_string());
    c.lib_dirs = vec!["/usr/local/cuda-12.9/lib64".to_string()];
    c.log_path = Some("/var/log/strata-qwen36.log".to_string());
    c.cuda_version = Some(12);
    c.engine_type = "polystrata".to_string();
    c
}
