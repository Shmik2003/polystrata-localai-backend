//! Health check loop: waits for a spawned server to become ready.

use std::sync::Arc;

use tokio::sync::broadcast;
use tokio::sync::mpsc;

use super::core::{HealthResponse, ServerHandle, ServerState};
use super::exit::ExitInfo;
use super::super::handle_mode::{ServerHandleMode, ServerHandleSpawned};
use super::super::config::ServerConfig;
use crate::error::BridgeError;

/// Wait for a spawned server to become ready via health checks.
#[expect(clippy::too_many_arguments)]
pub(super) async fn wait_until_ready(
    health_url: String,
    api_url: String,
    config: &ServerConfig,
    state: Arc<tokio::sync::watch::Sender<ServerState>>,
    exit_rx: mpsc::UnboundedReceiver<ExitInfo>,
    exit_tx: mpsc::UnboundedSender<ExitInfo>,
    exit_broadcast_tx: broadcast::Sender<ExitInfo>,
    pid: Option<u32>,
    mut config_file: Option<tempfile::NamedTempFile>,
) -> Result<ServerHandle, BridgeError> {
    let start = std::time::Instant::now();
    let timeout = std::time::Duration::from_secs_f64(config.ready_timeout_secs);

    let health_client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()
        .map_err(|e| BridgeError::HealthCheck(format!("Failed to build health client: {e}")))?;

    let mut health_attempts = 0u32;
    loop {
        if start.elapsed() > timeout {
            tracing::error!(
                pid = pid,
                timeout_secs = config.ready_timeout_secs,
                "Server did not become ready within timeout"
            );
            // Force kill the process on timeout.
            #[cfg(unix)]
            {
                if let Some(pid) = pid {
                    let _ = tokio::process::Command::new("kill")
                        .arg("-KILL")
                        .arg(pid.to_string())
                        .output()
                        .await;
                }
            }
            return Err(BridgeError::ServerTimeout(format!(
                "Server did not become ready within {}s",
                config.ready_timeout_secs
            )));
        }

        // If the watcher task already detected process exit, fail fast
        if matches!(*state.borrow(), ServerState::Crashed { .. }) {
            tracing::error!(pid = pid, "Engine died during startup health checks");
            return Err(BridgeError::ServerCrash(
                "Engine exited before becoming ready".to_string(),
            ));
        }

        health_attempts += 1;
        match health_client.get(&health_url).send().await {
            Ok(resp) => {
                if resp.status().is_success() {
                    let body: HealthResponse = resp.json().await.map_err(|e| {
                        BridgeError::HealthCheck(format!(
                            "Failed to parse health response: {e}"
                        ))
                    })?;
                    if body.loaded {
                        tracing::info!(
                            pid = pid,
                            health_attempts = health_attempts,
                            ready_secs = start.elapsed().as_secs_f64(),
                            "Server ready on {}",
                            api_url
                        );

                        let mode = if config.mock_scripts.is_some() {
                            ServerHandleMode::Mock {
                                base_url: api_url.clone(),
                            }
                        } else {
                            ServerHandleMode::Spawned(ServerHandleSpawned)
                        };

                        return Ok(ServerHandle {
                            health_url,
                            api_url,
                            config: config.clone(),
                            mode,
                            config_file: config_file.take(),
                            pid,
                            state,
                            exit_rx: Some(exit_rx),
                            exit_tx: Some(exit_tx),
                            exit_broadcast_tx: Some(exit_broadcast_tx),
                        });
                    }
                    tracing::debug!(
                        pid = pid,
                        health_attempts = health_attempts,
                        "Server health check: not loaded yet (attempt {health_attempts})"
                    );
                } else {
                    tracing::debug!(pid = pid, status = %resp.status(),
                           "Server health check: non-success status");
                }
            }
            Err(e) => {
                tracing::debug!(pid = pid, health_attempts = health_attempts, error = %e,
                       "Health check connection error (will retry)");
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
}
