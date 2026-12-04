//! Model registration: parse `ModelOptions`, build config, and register it.

use std::sync::Arc;

use tracing::info;

use crate::error::BridgeError;
use super::parse::{parse_and_validate, ParsedFields};

/// Parse [`crate::backend::ModelOptions`] into a [`super::super::config::ServerConfig`],
/// register it, and load the model if another model is currently active.
pub(super) async fn register_and_load(
    manager: &mut super::ServerManager,
    opts: &crate::backend::ModelOptions,
) -> Result<(), BridgeError> {
    let model_name = &opts.model;
    let parsed = parse_and_validate(opts).await?;

    let config = build_config(parsed, opts);

    manager.models.insert(config.model_name.clone(), config.clone());
    if let Some((current_name, _)) = &manager.active_server
        && current_name != model_name
    {
        super::lifecycle::unload_model(manager).await?;
    }
    let handle = super::super::handle::ServerHandle::create(&config).await?;
    manager.active_server = Some((config.model_name.clone(), Arc::new(handle)));
    info!(
        model = %config.model_name,
        engine = %config.engine,
        address = %config.base_url(),
        "Model loaded successfully"
    );
    Ok(())
}

/// Build a `ServerConfig` from parsed fields and the original `ModelOptions`.
fn build_config(parsed: ParsedFields, opts: &crate::backend::ModelOptions) -> super::super::config::ServerConfig {
    super::build::build_config(
        opts,
        parsed.port,
        &parsed.host,
        &parsed.engine,
        parsed.ready_timeout_secs,
        parsed.expert_profile,
        parsed.conversation_cache_mib,
        parsed.tail_skip,
        parsed.tokenizer,
        parsed.lib_dirs,
        parsed.log_path,
        parsed.cuda_version,
        parsed.vision,
        (!opts.mm_proj.is_empty()).then(|| opts.mm_proj.clone()),
        parsed.vision_exe,
        parsed.vision_gpu,
        parsed.vision_max_tokens,
        parsed.vision_threads,        parsed.ignore_batch,
        parsed.share_webui,
        parsed.api_monitor,
        parsed.mtp_layers,
        parsed.spec_layers,
        parsed.spec_min_p,
        parsed.engine_type,
        parsed.default_sampling,
        parsed.raw_args,
        parsed.gpu_id,
        parsed.reasoning_budget_tokens,
        parsed.python_exe,
        parsed.server_script,
        parsed.existing_polystrata,
        parsed.mock_scripts,
        parsed.mock_lazy,
        parsed.enforce_engine,
    )
}
