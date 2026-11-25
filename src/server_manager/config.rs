//! Server configuration built from gRPC `ModelOptions`.

use std::collections::HashMap;

/// Server configuration built from gRPC `ModelOptions`.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub model_name: String,
    pub model_file: String,
    pub port: u16,
    pub host: String,
    pub ready_timeout_secs: f64,
    pub env: HashMap<String, String>,
    pub engine: String,
    pub context_length: u32,
    pub gpu_id: u32,
    pub reasoning_budget_tokens: Option<i64>,
    pub threads: u32,
    pub batch_size: u32,
    pub expert_profile: Option<String>,
    pub conversation_cache_mib: Option<u32>,
    pub tail_skip: Option<u32>,
    pub tokenizer: Option<String>,
    pub lib_dirs: Vec<String>,
    pub log_path: Option<String>,
    pub cuda_version: Option<u32>,
    pub vision: bool,
    pub ignore_batch: bool,
    pub share_webui: bool,
    pub api_monitor: bool,
    pub mtp_layers: u32,
    pub spec_layers: u32,
    pub spec_min_p: f32,
    pub engine_type: String,
    pub default_sampling: HashMap<String, String>,
    /// Arbitrary engine arguments forwarded from unknown options entries.
    /// Each entry is a `snake_case` key that will be converted to kebab-case
    /// and passed to the engine as `--kebab-case key value`.
    pub raw_args: HashMap<String, String>,
    pub python_exe: String,
    pub server_script: String,
    pub existing_polystrata: Option<String>,
    /// If Some, spawn with --engine mock instead of --engine strata.
    /// The value is a list of response scripts; the first request gets script[0],
    /// second gets script[1], etc. The last script repeats for all subsequent requests.
    pub mock_scripts: Option<Vec<String>>,
    /// If true, the mock server uses --lazy mode (unloaded until first request).
    pub mock_lazy: bool,
    /// If Some, override the resolved engine name with this value.
    /// For example, when `LocalAI` sends "polystrata-dev" but we need "polystrata"
    /// internally, this enforces the engine name to the specified value.
    pub enforce_engine: Option<String>,
}

impl ServerConfig {
    #[must_use]
    pub fn base_url(&self) -> String {
        if let Some(ref url) = self.existing_polystrata {
            url.clone()
        } else {
            format!("http://{}:{}", self.host, self.port)
        }
    }

    #[must_use]
    pub fn health_url(&self) -> String {
        format!("{}/health", self.base_url())
    }

    #[must_use]
    pub fn cwd(&self) -> String {
        super::config_builder::resolve_engine_cwd(&self.engine)
    }
}

impl ServerConfig {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_model_options(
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
    ) -> Self {
        Self {
            model_name: opts.model.clone(),
            model_file: opts.model_file.clone(),
            port,
            host: host.to_string(),
            ready_timeout_secs,
            env: opts.env_vars.clone(),
            engine: engine.to_string(),
            context_length: opts.context_size.max(1) as u32,
            gpu_id,
            reasoning_budget_tokens,
            threads: opts.threads.max(1) as u32,
            batch_size: opts.n_batch.max(1) as u32,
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
            python_exe,
            server_script,
            existing_polystrata,
            mock_scripts,
            mock_lazy,
            enforce_engine,
        }
    }
}
