//! Server lifecycle operations: load, unload, switch, drain.

use std::sync::Arc;

use tracing::{debug, error, info, warn};

use crate::error::BridgeError;

use super::ServerManager;

/// Wait for the active server to drain (become idle) up to a deadline.
///
/// # Errors
///
/// Never returns an error; always succeeds.
pub(super) async fn drain_active(manager: &mut ServerManager, timeout: f64) -> Result<(), BridgeError> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs_f64(timeout);
    while std::time::Instant::now() < deadline {
        if manager.active_server.is_none() {
            return Ok(());
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    Ok(())
}

/// Load a previously registered model into the active server slot.
///
/// # Errors
///
/// Returns [`BridgeError::ModelNotFound`] if the model is not registered,
/// or [`BridgeError::ServerCreation`] if the engine fails to start.
pub(super) async fn load_model(manager: &mut ServerManager, model_name: &str) -> Result<(), BridgeError> {
    if let Some((current_name, _)) = &manager.active_server {
        if current_name == model_name {
            return Ok(());
        }
        unload_model(manager).await?;
    }
    let config = manager
        .models
        .get(model_name)
        .ok_or_else(|| BridgeError::ModelNotFound(model_name.to_string()))?;
    let handle = super::super::handle::ServerHandle::create(config).await?;
    manager.active_server = Some((model_name.to_string(), Arc::new(handle)));
    info!("Model '{}' loaded on {}", model_name, config.base_url());
    Ok(())
}

/// Unload the currently active model.
///
/// # Errors
///
/// Never returns an error; always succeeds.
pub(super) async fn unload_model(manager: &mut ServerManager) -> Result<(), BridgeError> {
    if let Some((model_name, handle)) = manager.active_server.take() {
        // HealthMonitor::active_server() returns a clone of Arc<ServerHandle>.
        // Arc::try_unwrap fails when such clones exist. In that case, we drop
        // the Arc and rely on the health monitor to clean up the process on
        // its next health check cycle.
        match Arc::try_unwrap(handle) {
            Ok(mut handle) => {
                if let Err(e) = handle.terminate().await {
                    tracing::error!("Failed to terminate server for '{}': {}", model_name, e);
                }
            }
            Err(_handle) => {
                debug!(
                    model = %model_name,
                    "unload_model: deferred to health monitor (Arc has extra references)"
                );
            }
        }
        info!("Model '{}' unloaded", model_name);
    }
    Ok(())
}

/// Switch to a different model: drain, unload, load, with rollback on failure.
pub(super) async fn switch_model(
    manager: &mut ServerManager,
    model_name: &str,
    timeout: f64,
) -> Result<(), BridgeError> {
    info!(
        from_model = ?manager.active_server.as_ref().map(|(n, _)| n.as_str()),
        to_model = model_name,
        "Switching model"
    );

    drain_active(manager, timeout).await?;
    let old_model = manager.active_server.as_ref().map(|(name, _)| name.clone());
    unload_model(manager).await?;

    match load_model(manager, model_name).await {
        Ok(()) => {
            info!(from_model = ?old_model, to_model = model_name, "Model switch completed");
            Ok(())
        }
        Err(e) => {
            warn!(from_model = ?old_model, to_model = model_name, error = %e,
                  "Model switch failed");
            if let Some(old) = old_model {
                match load_model(manager, &old).await {
                    Ok(()) => warn!(
                        "Switch to '{}' failed, rolled back to '{}' (error: {})",
                        model_name, old, e
                    ),
                    Err(rollback_err) => {
                        error!(
                            "Switch failed and rollback also failed: switch={}, rollback={}",
                            e, rollback_err
                        );
                        return Err(BridgeError::ServerCrash(format!(
                            "Switch to '{model_name}' failed: {e}. Rollback to '{old}' also failed: {rollback_err}"
                        )));
                    }
                }
            }
            Err(e)
        }
    }
}
