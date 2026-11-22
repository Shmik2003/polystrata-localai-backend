//! Config building helpers: model name extraction, polystrata config assembly, temp file writing.

use std::path::Path;

use crate::error::BridgeError;

use crate::server_manager::config::ServerConfig;

/// Extract a short model name from a path or bare identifier.
///
/// If the input contains a `/`, takes the file stem (last component, no extension).
/// Otherwise returns the input unchanged.
pub(super) fn extract_model_name(name: &str) -> String {
    if name.contains('/') {
        Path::new(name)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| name.to_string())
    } else {
        name.to_string()
    }
}

/// Build the CLI argument vector for a server config, choosing between strata-native and polystrata modes.
fn build_engine_args(config: &ServerConfig) -> Vec<String> {
    let is_native = config.engine_type == "strata";
    let ignore_batch = config.ignore_batch;

    if is_native {
        let mut a = vec![
            "--native".to_string(),
            config.model_file.clone(),
            "--max-context".to_string(),
            config.context_length.to_string(),
            "--prefill".to_string(),
            "auto".to_string(),
        ];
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
        if config.threads != 1 {
            a.push("--threads".to_string());
            a.push(config.threads.to_string());
        }
        if !ignore_batch {
            a.push("--batch".to_string());
            a.push(config.batch_size.to_string());
        }
        a
    } else {
        let mut a = vec![
            "--model".to_string(),
            config.model_file.clone(),
            "--max-context".to_string(),
            config.context_length.to_string(),
        ];
        if let Some(mib) = config.conversation_cache_mib {
            a.push("--conversation-cache-mib".to_string());
            a.push(mib.to_string());
        }
        if let Some(skip) = config.tail_skip {
            a.push("--tail-skip".to_string());
            a.push(skip.to_string());
        }
        if config.threads != 1 {
            a.push("--threads".to_string());
            a.push(config.threads.to_string());
        }
        if !ignore_batch {
            a.push("--batch".to_string());
            a.push(config.batch_size.to_string());
        }
        a
    }
}

/// Build the full polystrata config JSON value from a [`ServerConfig`].
pub fn build_polystrata_config(config: &ServerConfig) -> serde_json::Value {
    let ignore_batch = config.ignore_batch;
    let share_webui = config.share_webui;
    let engine_host = if share_webui {
        "0.0.0.0".to_string()
    } else {
        config.host.clone()
    };
    tracing::debug!(
        ignore_batch = ignore_batch,
        share_webui = share_webui,
        "Optional parameters parsed for model '{}'",
        config.model_name
    );

    // Build CLI args (strata-native vs polystrata).
    let mut args = build_engine_args(config);

    // Expert profile — shared for both engine types.
    if let Some(ref expert_profile) = config.expert_profile {
        args.push("--expert-profile".to_string());
        args.push(expert_profile.clone());
    }

    // Forward ALL raw_args as engine arguments.
    // Keys are in snake_case; converted to kebab-case for the engine.
    for (snake_key, value) in &config.raw_args {
        let arg_name = snake_key.replace('_', "-");
        tracing::debug!(name = %arg_name, value = %value, "Raw argument with name");
        args.push(format!("--{}", arg_name));
        args.push(value.clone());
    }

    let cwd = super::validate::resolve_engine_cwd(&config.engine);

    // Build sampling object from default_sampling map.
    let sampling: serde_json::Value = {
        let mut obj = serde_json::Map::new();
        for (k, v) in &config.default_sampling {
            let num_val = if let Ok(n) = v.parse::<i64>() {
                // Integer value like "20"
                serde_json::Value::Number(serde_json::Number::from(n))
            } else if let Ok(f) = v.parse::<f64>() {
                // Float value like "0.7" or "-0.5"
                serde_json::Number::from_f64(f)
                    .map(serde_json::Value::Number)
                    .unwrap_or_else(|| serde_json::Value::Number(serde_json::Number::from(0)))
            } else {
                // Unparseable, fall back to 0
                serde_json::Value::Number(serde_json::Number::from(0))
            };
            obj.insert(k.clone(), num_val);
        }
        serde_json::Value::Object(obj)
    };

    let mut config_json: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
    config_json.insert("exe".to_string(), serde_json::json!(config.engine.clone()));
    config_json.insert("args".to_string(), serde_json::json!(args));
    config_json.insert("cwd".to_string(), serde_json::json!(cwd));
    config_json.insert(
        "tokenizer".to_string(),
        serde_json::json!(config.tokenizer.clone().unwrap_or_else(|| {
            Path::new(&config.model_file)
                .parent()
                .map(|p| format!("{}/tokenizer", p.to_string_lossy()))
                .unwrap_or_default()
        })),
    );
    config_json.insert(
        "model_name".to_string(),
        serde_json::json!(extract_model_name(&config.model_name)),
    );
    config_json.insert(
        "display_name".to_string(),
        serde_json::json!(extract_model_name(&config.model_name)),
    );
    config_json.insert(
        "log".to_string(),
        serde_json::json!(config.log_path.clone().unwrap_or_default()),
    );
    config_json.insert(
        "lib_dirs".to_string(),
        serde_json::json!(config.lib_dirs.clone()),
    );
    config_json.insert("port".to_string(), serde_json::json!(config.port));
    config_json.insert("host".to_string(), serde_json::json!(engine_host));
    config_json.insert("fit_max_tokens".to_string(), serde_json::json!(true));
    config_json.insert("gpu".to_string(), serde_json::json!(config.gpu_id));
    config_json.insert("env".to_string(), serde_json::json!(config.env.clone()));
    config_json.insert("vision".to_string(), serde_json::json!(config.vision));
    config_json.insert("cuda".to_string(), serde_json::json!(config.cuda_version));
    config_json.insert("sampling".to_string(), sampling);

    // #123: reasoning_budget_tokens as a model-level default.
    // When present in options (positive integer), included in the config
    // so the PolyStrata server applies it to every request.
    if let Some(budget) = config.reasoning_budget_tokens
        && budget > 0
    {
        config_json.insert(
            "reasoning_budget_tokens".to_string(),
            serde_json::json!(budget),
        );
    }

    serde_json::Value::Object(config_json)
}

/// Write a JSON config value to a temporary file.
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
