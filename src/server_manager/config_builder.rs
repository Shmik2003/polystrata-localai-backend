//! Configuration building helpers for server_manager.

use std::collections::HashMap;
use std::path::Path;

use tracing::{debug, warn};

use crate::error::BridgeError;

pub fn parse_options(entries: &[String]) -> Result<HashMap<String, String>, BridgeError> {
    let mut options = HashMap::new();
    for entry in entries {
        let (k, v) = entry.split_once(':').ok_or_else(|| {
            BridgeError::InvalidOptionsEntry(format!("{entry} (expected key:value)"))
        })?;
        let key = k.trim().to_string();
        let value = v.trim().to_string();
        options.insert(key.clone(), value.clone());
        debug!("Options key: {}={}", key, value);
    }
    Ok(options)
}

pub(crate) fn resolve_engine_cwd(engine_exe: &str) -> String {
    Path::new(engine_exe)
        .parent()
        .and_then(|p| p.parent())
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| {
            std::env::current_dir()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default()
        })
}

pub(crate) fn resolve_engine_exe(engine_path: &str) -> Result<String, BridgeError> {
    let basename = Path::new(engine_path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| engine_path.to_string());

    match basename.as_str() {
        "strata" | "strata-poly" => Ok(engine_path.to_string()),
        _ => Err(BridgeError::ConfigValidation(format!(
            "unknown engine '{}': only 'strata' and 'strata-poly' are allowed",
            basename
        ))),
    }
}

pub(crate) fn validate_config(config: &super::config::ServerConfig) -> Result<(), BridgeError> {
    if config.model_name.is_empty() {
        return Err(BridgeError::ConfigValidation(
            "model_name must not be empty".to_string(),
        ));
    }

    resolve_engine_exe(&config.engine)?;

    let cwd = config.cwd();
    if !Path::new(&cwd).is_dir() {
        warn!("cwd '{}' does not exist (engine may fail to start)", cwd);
    }

    if let Some(ref tokenizer) = config.tokenizer {
        if !Path::new(tokenizer).exists() {
            warn!("tokenizer path '{}' does not exist", tokenizer);
        }
    }

    Ok(())
}

pub(crate) fn build_polystrata_config(config: &super::config::ServerConfig) -> serde_json::Value {
    let engine_type = Path::new(&config.engine)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| config.engine.clone());

    let args: Vec<String> = if engine_type == "strata" {
        let mut a = vec![
            "--native".to_string(),
            config.model_path.clone(),
            "--max-context".to_string(),
            config.context_length.to_string(),
            "--prefill".to_string(),
            "auto".to_string(),
        ];
        if let Some(ref expert_profile) = config.expert_profile {
            a.push("--expert-profile".to_string());
            a.push(expert_profile.clone());
        }
        if config.mtp_layers > 0 {
            a.push("--mtp".to_string());
            a.push(config.mtp_layers.to_string());
        }
        a.push("--expert-cache".to_string());
        a.push("auto".to_string());
        if config.spec_layers > 0 {
            a.push("--spec".to_string());
            a.push(config.spec_layers.to_string());
        }
        if config.spec_min_p > 0.0 && config.spec_min_p <= 1.0 {
            a.push("--spec-min-p".to_string());
            a.push(format!("{:.1}", config.spec_min_p));
        }
        a.push("--threads".to_string());
        a.push(config.threads.to_string());
        a.push("--batch".to_string());
        a.push(config.batch_size.to_string());
        a
    } else {
        let mut a = vec![
            "--pack".to_string(),
            config.model_path.clone(),
            "--max-context".to_string(),
            config.context_length.to_string(),
            "--prefill".to_string(),
            "auto".to_string(),
        ];
        if let Some(mib) = config.conversation_cache_mib {
            a.push("--conversation-cache-mib".to_string());
            a.push(mib.to_string());
        }
        if let Some(skip) = config.tail_skip {
            a.push("--tail-skip".to_string());
            a.push(skip.to_string());
        }
        a.push("--threads".to_string());
        a.push(config.threads.to_string());
        a.push("--batch".to_string());
        a.push(config.batch_size.to_string());
        a
    };

    let cwd = resolve_engine_cwd(&config.engine);

    serde_json::json!({
        "exe": config.engine.clone(),
        "args": args,
        "cwd": cwd,
        "tokenizer": config.tokenizer.clone().unwrap_or_default(),
        "model_name": config.model_name.clone(),
        "display_name": config.model_name.clone(),
        "log": config.log_path.clone().unwrap_or_default(),
        "lib_dirs": config.lib_dirs.clone(),
        "port": config.port,
        "host": config.host.clone(),
        "gpu": config.gpu_id,
        "env": config.env.clone(),
        "vision": config.vision,
        "cuda": config.cuda_version,
    })
}

pub fn write_config_to_temp(
    config: &serde_json::Value,
) -> Result<(tempfile::NamedTempFile, String), BridgeError> {
    let json_str = serde_json::to_string_pretty(config)
        .map_err(|e| BridgeError::ConfigBuild(format!("Failed to serialize config: {e}")))?;

    let tmpfile = tempfile::NamedTempFile::new()
        .map_err(|e| BridgeError::ConfigBuild(format!("Failed to create temp file: {e}")))?;

    let path = tmpfile.path().to_string_lossy().to_string();

    std::fs::write(&path, &json_str).map_err(|e| {
        BridgeError::ConfigBuild(format!("Failed to write config to temp file: {e}"))
    })?;

    Ok((tmpfile, path))
}
