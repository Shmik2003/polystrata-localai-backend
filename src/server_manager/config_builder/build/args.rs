//! Helper functions for building engine CLI arguments and extracting model names.

use std::path::Path;

use crate::server_manager::config::ServerConfig;

/// Extract a short model name from a path or bare identifier.
///
/// If the input contains a `/`, takes the file stem (last component, no extension).
/// Otherwise returns the input unchanged.
pub(super) fn extract_model_name(name: &str) -> String {
    if name.contains('/') {
        Path::new(name)
            .file_stem().map_or_else(|| name.to_string(), |s| s.to_string_lossy().to_string())
    } else {
        name.to_string()
    }
}

/// Build the CLI argument vector for a server config, choosing between strata-native and polystrata modes.
pub(super) fn build_engine_args(config: &ServerConfig) -> Vec<String> {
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
        // The native engine reads pictures only when started with --vision:
        // a request carrying images fails with "ERR this engine was started
        // without --vision" otherwise (engine/src/program/generate.cpp).
        // strata-poly has no such flag — unknown options exit with code 2 —
        // so this stays in the native branch.
        if config.vision {
            a.push("--vision".to_string());
            // Keep VRAM free for the GPU encoder, matching setup's default
            // (VISION["gpu"]["reserve_mib"] = 700). The server adds this
            // reserve only as part of its fallback for configs *without*
            // --vision, so once we write the flag we write the reserve too.
            // Skip it when the user set one via raw_args (forwarded as
            // --vram-reserve-mib after this function).
            let gpu = config.vision_gpu.unwrap_or(true);
            if gpu && !config.raw_args.contains_key("vram_reserve_mib") {
                a.push("--vram-reserve-mib".to_string());
                a.push("700".to_string());
            }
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
