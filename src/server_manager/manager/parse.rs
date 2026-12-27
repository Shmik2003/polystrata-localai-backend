//! Parse and validate `ModelOptions` fields into typed values.

use std::collections::HashMap;

use tracing::debug;

use super::extract::{extract_fields, resolve_target_dir};
use super::sampling::build_sampling_defaults;
use crate::error::BridgeError;

/// Parsed and validated fields extracted from `ModelOptions`.
pub(super) struct ParsedFields {
    pub port: u16,
    pub host: String,
    pub engine: String,
    pub engine_type: String,
    pub ready_timeout_secs: f64,
    pub ignore_batch: bool,
    pub share_webui: bool,
    pub vision: bool,
    // === Vision encoder configuration ===
    pub vision_exe: Option<String>,
    pub vision_gpu: Option<bool>,
    pub vision_max_tokens: Option<u32>,
    pub vision_threads: Option<u32>,
    pub api_monitor: bool,
    pub expert_profile: Option<String>,
    pub conversation_cache_mib: Option<u32>,
    pub tail_skip: Option<u32>,
    pub tokenizer: Option<String>,
    pub lib_dirs: Vec<String>,
    pub log_path: Option<String>,
    pub cuda_version: Option<u32>,
    pub mtp_layers: u32,
    pub spec_layers: u32,
    pub spec_min_p: f32,
    pub gpu_id: u32,
    pub reasoning_budget_tokens: Option<i64>,
    pub python_exe: String,
    pub server_script: String,
    pub existing_polystrata: Option<String>,
    pub mock_scripts: Option<Vec<String>>,
    pub mock_lazy: bool,
    pub enforce_engine: Option<String>,
    pub raw_args: HashMap<String, String>,
    pub default_sampling: HashMap<String, String>,
}

/// Resolve the engine binary name from LocalAI's engine type and optional override.
///
/// Only `"strata"` selects the native engine; everything else is PolyStrata.
/// LocalAI's backend name stays `"polystrata"`; the binary PolyStrata ships — and
/// the name `serve/server.py`'s `poly_engine()` recognizes — is `"strata-poly"`.
pub(super) fn resolve_engine_name(engine_type: &str, enforce_engine: Option<&str>) -> String {
    let resolved = if engine_type == "strata" {
        "strata"
    } else {
        "polystrata"
    };
    let engine = enforce_engine.unwrap_or(resolved);
    if engine == "polystrata" {
        "strata-poly".to_string()
    } else {
        engine.to_string()
    }
}

/// Parse and validate `ModelOptions` into typed fields.
pub(super) async fn parse_and_validate(
    opts: &crate::backend::ModelOptions,
) -> Result<ParsedFields, BridgeError> {
    let model_name = &opts.model;
    if model_name.is_empty() {
        return Err(BridgeError::InvalidOptionsEntry(
            "Model name is required".to_string(),
        ));
    }
    if opts.model_path.is_empty() {
        return Err(BridgeError::InvalidOptionsEntry(
            "ModelPath is required".to_string(),
        ));
    }
    if opts.model_file.is_empty() {
        return Err(BridgeError::InvalidOptionsEntry(
            "ModelFile is required".to_string(),
        ));
    }

    let parsed = super::super::config_builder::parse_model_options(&opts.options)?;

    // Validate required fields
    if parsed.port.0 == 0 {
        return Err(BridgeError::InvalidOptionsEntry(
            "port is required in Options".to_string(),
        ));
    }
    if parsed.host.is_empty() {
        return Err(BridgeError::InvalidOptionsEntry(
            "host is required in Options".to_string(),
        ));
    }
    let port: u16 = parsed.port.0;
    let raw_host = &parsed.host;

    // SSRF protection: only allow localhost
    if raw_host != "localhost" && raw_host != "127.0.0.1" {
        return Err(BridgeError::InvalidOptionsEntry(format!(
            "host must be 'localhost' or '127.0.0.1', got '{raw_host}'"
        )));
    }

    let engine_type = if opts.r#type.is_empty() {
        "polystrata".to_string()
    } else {
        opts.r#type.clone()
    };

    let default_engine = if engine_type == "strata" {
        "strata"
    } else {
        "polystrata"
    };
    let engine = resolve_engine_name(&engine_type, parsed.enforce_engine.as_deref());
    if let Some(ref overridden) = parsed.enforce_engine {
        debug!(
            original_engine = %default_engine,
            enforce_engine = %overridden,
            engine = %engine,
            "Overriding engine via enforce_engine"
        );
    }

    let target_dir = resolve_target_dir(&opts.model_file);
    let partial = extract_fields(&target_dir, &parsed, &opts.model_file, &engine_type, &engine, port).await?;

    debug!(model = %model_name, port = partial.port, host = %partial.host, engine = %partial.engine,
        engine_type = %partial.engine_type,
        context_length = opts.context_size.max(1) as u32, n_gpu_layers = opts.ngpu_layers,
        threads = opts.threads.max(1) as u32, batch_size = opts.n_batch.max(1) as u32,
        seed = opts.seed as u32, main_gpu = opts.main_gpu.parse::<u32>().unwrap_or(0),
        ready_timeout_secs = partial.ready_timeout_secs, expert_profile = ?partial.expert_profile,
        conversation_cache_mib = ?partial.conversation_cache_mib, tail_skip = ?partial.tail_skip,
        tokenizer = ?partial.tokenizer, lib_dirs = ?partial.lib_dirs, log_path = ?partial.log_path,
        cuda_version = ?partial.cuda_version, vision = partial.vision, mtp_layers = partial.mtp_layers,
        spec_layers = partial.spec_layers, spec_min_p = partial.spec_min_p,
        gpu_id = partial.gpu_id, reasoning_budget_tokens = ?partial.reasoning_budget_tokens,
        existing_polystrata = ?parsed.existing_polystrata,
        "Parsed ServerConfig from ModelOptions");

    Ok(ParsedFields {
        port: partial.port,
        host: partial.host,
        engine: partial.engine,
        engine_type: partial.engine_type,
        ready_timeout_secs: partial.ready_timeout_secs,
        ignore_batch: partial.ignore_batch,
        share_webui: partial.share_webui,
        vision: partial.vision,
        vision_exe: partial.vision_exe,
        vision_gpu: partial.vision_gpu,
        vision_max_tokens: partial.vision_max_tokens,
        vision_threads: partial.vision_threads,        api_monitor: partial.api_monitor,
        expert_profile: partial.expert_profile,
        conversation_cache_mib: partial.conversation_cache_mib,
        tail_skip: partial.tail_skip,
        tokenizer: partial.tokenizer,
        lib_dirs: partial.lib_dirs,
        log_path: partial.log_path,
        cuda_version: partial.cuda_version,
        mtp_layers: partial.mtp_layers,
        spec_layers: partial.spec_layers,
        spec_min_p: partial.spec_min_p,
        gpu_id: partial.gpu_id,
        reasoning_budget_tokens: partial.reasoning_budget_tokens,
        python_exe: parsed.python_exe.clone(),
        server_script: parsed.server_script.clone(),
        existing_polystrata: parsed.existing_polystrata.clone(),
        mock_scripts: parsed.mock_scripts.clone(),
        mock_lazy: parsed.mock_lazy.0,
        enforce_engine: parsed.enforce_engine.clone(),
        raw_args: parsed.raw_args.clone(),
        default_sampling: build_sampling_defaults(&parsed),
    })
}
