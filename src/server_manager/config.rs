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
    // === Vision encoder configuration ===
    /// Path to mmproj file from LocalAI's ModelOptions.MMProj (proto field 41).
    /// Used as primary source; auto-detected from model dir when not provided.
    pub mm_proj: Option<String>,
    pub vision_exe: Option<String>,
    pub vision_gpu: Option<bool>,
    pub vision_max_tokens: Option<u32>,
    pub vision_threads: Option<u32>,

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

    /// Build the vision config value for the PolyStrata JSON config.
    ///
    /// Returns `false` when vision is disabled (backward compatible with existing consumers),
    /// or a full JSON object when enabled with resolved paths and defaults.
    #[must_use]
    pub fn build_vision_config(&self) -> serde_json::Value {
        if !self.vision {
            return serde_json::json!(false);
        }

        // Resolve exe: explicit > auto from engine dir > hardcoded default.
        let exe = self.vision_exe.clone().unwrap_or_else(|| {
            std::path::Path::new(&self.engine)
                .parent()
                .and_then(|p| {
                    let s = p.to_string_lossy();
                    if s.is_empty() { None } else { Some(format!("{s}/strata-vision")) }
                })
                .unwrap_or_else(|| "strata-vision".to_string())
        });

        // Resolve mmproj: proto-provided (from LocalAI) > auto from model dir.
        let mmproj = self.mm_proj.clone().filter(|s| !s.is_empty()).unwrap_or_else(|| {
            std::path::Path::new(&self.model_file)
                .parent()
                .and_then(|p| {
                    let s = p.to_string_lossy();
                    if s.is_empty() { None } else { Some(format!("{s}/mmproj-F16.gguf")) }
                })
                .unwrap_or_else(|| "mmproj-F16.gguf".to_string())
        });

        // Vision encoder uses the same GGUF as text generation.
        let model = self.model_file.clone();

        // GPU flag: explicit > default true.
        let gpu = self.vision_gpu.unwrap_or(true);

        // Max tokens per image: explicit > standard default.
        let max_tokens = self.vision_max_tokens.unwrap_or(256);

        // Threads: only included when in CPU mode (gpu=false).
        let threads = if !gpu {
            self.vision_threads.or_else(|| {
                Some((std::thread::available_parallelism()
                    .map(|n| n.get() / 2)
                    .unwrap_or(4) as u32)
                    .max(1))
            })
        } else {
            None        };

        // Build the JSON object. Only include "threads" when in CPU mode.
        let mut map = serde_json::Map::new();
        map.insert("exe".to_string(), serde_json::json!(exe));
        map.insert("mmproj".to_string(), serde_json::json!(mmproj));
        map.insert("model".to_string(), serde_json::json!(model));
        map.insert("gpu".to_string(), serde_json::json!(gpu));
        map.insert("max_tokens".to_string(), serde_json::json!(max_tokens));

        if let Some(threads) = threads {
            map.insert("threads".to_string(), serde_json::json!(threads));
        }

        serde_json::Value::Object(map)
    }
}

impl ServerConfig {
    #[allow(clippy::too_many_arguments)]    #[must_use]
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
        mm_proj: Option<String>,
        vision_exe: Option<String>,
        vision_gpu: Option<bool>,
        vision_max_tokens: Option<u32>,
        vision_threads: Option<u32>,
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
            mm_proj,
            vision_exe,
            vision_gpu,
            vision_max_tokens,
            vision_threads,
            ignore_batch,            share_webui,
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
