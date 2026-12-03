//! Extract typed fields from parsed `ModelOptions`.

use std::path::{Path, PathBuf};

use tracing::debug;

use super::super::config_builder::{ensure_tokenizer_dir, extract_tokenizer_from_gguf, TokenDirStatus};
use crate::error::BridgeError;

/// Partial parsed fields extracted from `ModelOptions` (before sampling defaults).
pub(super) struct PartialFields {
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
    pub vision_mmproj: Option<String>,
    pub vision_model: Option<String>,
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
}

/// Resolve the target directory from a model file path.
pub(super) fn resolve_target_dir(model_file: &str) -> PathBuf {
    let model_file_buf = Path::new(model_file);
    if model_file_buf.is_file() {
        model_file_buf.parent().map_or_else(|| model_file_buf.to_path_buf(), std::path::Path::to_path_buf)
    } else {
        model_file_buf.to_path_buf()
    }
}

/// Extract fields from parsed options (tokenizer, `expert_profile`, etc.).
pub(super) async fn extract_fields(
    target_dir: &Path,
    parsed: &super::super::config_builder::ParsedOptions,
    gguf_path: &str,
    engine_type: &str,
    engine: &str,
    port: u16,
) -> Result<PartialFields, BridgeError> {
    let expert_profile = match &parsed.expert_profile {
        Some(v) => Some(v.clone()),
        None => Some(target_dir.join("expert_profile.txt").to_string_lossy().to_string()),
    };

    let conversation_cache_mib = if parsed.conversation_cache_mib.0 != 0 {
        Some(parsed.conversation_cache_mib.0)
    } else {
        None
    };

    let tail_skip = if parsed.tail_skip.0 != 0 {
        Some(parsed.tail_skip.0)
    } else {
        None
    };

    let tokenizer = resolve_tokenizer(target_dir, parsed.tokenizer.as_deref(), gguf_path).await?;

    let cuda_version = if parsed.cuda.0 != 0 {
        Some(parsed.cuda.0)
    } else {
        None
    };

    let reasoning_budget_tokens = if parsed.reasoning_budget_tokens.0 > 0 {
        Some(parsed.reasoning_budget_tokens.0)
    } else {
        None
    };

    Ok(PartialFields {
        port,
        host: parsed.host.clone(),
        engine: engine.to_string(),
        engine_type: engine_type.to_string(),
        ready_timeout_secs: parsed.ready_timeout_secs.0,
        ignore_batch: parsed.ignore_batch.0,
        share_webui: parsed.share_webui.0,
        vision: parsed.vision.0,
        vision_exe: parsed.vision_exe.clone(),
        vision_mmproj: parsed.vision_mmproj.clone(),
        vision_model: parsed.vision_model.clone(),
        vision_gpu: parsed.vision_gpu,
        vision_max_tokens: parsed.vision_max_tokens,
        vision_threads: parsed.vision_threads,
        api_monitor: parsed.api_monitor.0,
        expert_profile,
        conversation_cache_mib,
        tail_skip,
        tokenizer,
        lib_dirs: parsed.lib_dirs.clone(),
        log_path: parsed.log_path.clone(),
        cuda_version,
        mtp_layers: parsed.mtp_layers.0,
        spec_layers: parsed.spec_layers.0,
        spec_min_p: parsed.spec_min_p.0,
        gpu_id: parsed.gpu_id.0,
        reasoning_budget_tokens,
    })
}

/// Resolve the tokenizer path, creating and extracting if needed.
async fn resolve_tokenizer(
    target_dir: &Path,
    tokenizer: Option<&str>,
    gguf_path: &str,
) -> Result<Option<String>, BridgeError> {
    if let Some(v) = tokenizer { Ok(Some(v.to_string())) } else {
        let tokenizer_path = target_dir.join("tokenizer").to_string_lossy().to_string();
        let status = ensure_tokenizer_dir(Path::new(&tokenizer_path))?;
        debug!(
            tokenizer_dir = %tokenizer_path,
            status = ?status,
            "Tokenizer directory ready"
        );
        if matches!(status, TokenDirStatus::Created) {
            extract_tokenizer_from_gguf(gguf_path, target_dir.to_string_lossy().as_ref()).await?;
        }
        Ok(Some(tokenizer_path))
    }
}
