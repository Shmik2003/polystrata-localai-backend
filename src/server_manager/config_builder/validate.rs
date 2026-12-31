//! Configuration validation logic for `server_manager`.

use std::path::Path;

use tracing::warn;

use crate::server_manager::config::ServerConfig;
use crate::error::BridgeError;

/// Resolve the working directory for an engine binary.
///
/// Walks up two parent directories from the engine executable path.
/// Falls back to `CARGO_MANIFEST_DIR` or the current working directory.
#[must_use]
pub fn resolve_engine_cwd(engine_exe: &str) -> String {
    Path::new(engine_exe)
        .parent()
        .and_then(|p| p.parent()).map_or_else(|| {
            std::env::current_dir()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default()
        }, |p| p.to_string_lossy().to_string())
}

/// Validate a [`ServerConfig`] before spawning the engine.
///
/// Checks that required paths exist (cwd, tokenizer, `expert_profile`, engine binary).
/// Missing paths produce warnings but do not prevent startup — the engine may create them.
///
/// # Errors
///
/// Returns [`BridgeError::ConfigValidation`] if required fields are empty or invalid.
pub fn validate_config(config: &ServerConfig) -> Result<(), BridgeError> {
    if config.model_name.is_empty() {
        return Err(BridgeError::ConfigValidation(
            "model_name must not be empty".to_string(),
        ));
    }

    let cwd = config.cwd();
    if !Path::new(&cwd).is_dir() {
        warn!("cwd '{}' does not exist (engine may fail to start)", cwd);
    }

    if let Some(ref tokenizer) = config.tokenizer
        && !Path::new(tokenizer).exists()
    {
        warn!("tokenizer path '{}' does not exist", tokenizer);
    }

    if let Some(ref expert_profile) = config.expert_profile
        && !Path::new(expert_profile).exists()
    {
        warn!(
            expert_profile = %expert_profile,
            "expert_profile path does not exist (may be auto-created by engine)"
        );
    }

    if !Path::new(&config.engine).exists() {
        warn!(
            engine = %config.engine,
            "engine binary does not exist (server may fail to start)"
        );
    }

    Ok(())
}
