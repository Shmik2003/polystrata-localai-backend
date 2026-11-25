//! Build a [`ServerConfig`] from parsed [`crate::config_builder::ParsedOptions`] and model options.

use std::collections::HashMap;

use super::super::config::ServerConfig;

/// Build a `ServerConfig` from parsed options and the original `ModelOptions`.
///
/// This extracts all fields from `parsed` (which came from `parse_model_options`)
/// and constructs a fully-typed `ServerConfig` with proper defaults and SSRF checks.
#[expect(clippy::too_many_arguments)]
pub(super) fn build_config(
    opts: &crate::backend::ModelOptions,
    port: u16,
    host: &str,
    engine: &str,
    ready_timeout_secs: f64,
    expert_profile: Option<String>,
    conversation_cache_mib: Option<u32>,
    tail_skip: Option<u32>,
    tokenizer: Option<String>,
    lib_dirs: Vec<String>,
    log_path: Option<String>,
    cuda_version: Option<u32>,
    vision: bool,
    ignore_batch: bool,
    share_webui: bool,
    api_monitor: bool,
    mtp_layers: u32,
    spec_layers: u32,
    spec_min_p: f32,
    engine_type: String,
    default_sampling: HashMap<String, String>,
    raw_args: HashMap<String, String>,
    gpu_id: u32,
    reasoning_budget_tokens: Option<i64>,
    python_exe: String,
    server_script: String,
    existing_polystrata: Option<String>,
    mock_scripts: Option<Vec<String>>,
    mock_lazy: bool,
    enforce_engine: Option<String>,
) -> ServerConfig {
    ServerConfig::from_model_options(
        opts,
        port,
        host,
        engine,
        ready_timeout_secs,
        expert_profile,
        conversation_cache_mib,
        tail_skip,
        tokenizer,
        lib_dirs,
        log_path,
        cuda_version,
        vision,
        ignore_batch,
        share_webui,
        api_monitor,
        mtp_layers,
        spec_layers,
        spec_min_p,
        engine_type,
        default_sampling,
        raw_args,
        gpu_id,
        reasoning_budget_tokens,
        python_exe,
        server_script,
        existing_polystrata,
        mock_scripts,
        mock_lazy,
        enforce_engine,
    )
}
