//! Connected (external) server creation for handle.

use std::sync::Arc;

use crate::error::BridgeError;
use tracing::info;

use super::super::config::ServerConfig;
use super::super::handle_mode::ServerHandleMode;
use super::core::{HealthResponse, ServerHandle, ServerState};

/// Create a handle to an already-running external `PolyStrata` server.
pub(super) async fn create_connected(
    config: &ServerConfig,
    base_url: &str,
) -> Result<ServerHandle, BridgeError> {
    // Validate the URL has a scheme
    if !base_url.starts_with("http://") && !base_url.starts_with("https://") {
        return Err(BridgeError::ConfigBuild(format!(
            "existing_polystrata URL must start with http:// or https://, got: {base_url}"
        )));
    }

    let health_url = format!("{base_url}/health");
    let api_url = base_url.to_string();

    // Verify the external server is reachable. Create state before health check
    // so the monitor task can transition it on failure.
    let state = Arc::new(tokio::sync::watch::Sender::new(ServerState::Ready {
        since: std::time::Instant::now(),
    }));

    let health_client = reqwest::Client::builder()
        .http1_only()
        .timeout(std::time::Duration::from_secs(5))
        .build()
        .map_err(|e| BridgeError::HealthCheck(format!("Failed to build health client: {e}")))?;

    match health_client.get(&health_url).send().await {
        Ok(resp) if resp.status().is_success() => {
            let body: HealthResponse = resp.json().await.map_err(|e| {
                BridgeError::HealthCheck(format!("Failed to parse health response: {e}"))
            })?;
            if body.loaded {
                info!(
                    external_url = %base_url,
                    "Connected to external PolyStrata server"
                );

                // Spawn background health monitor for connected servers.
                let state_for_monitor = state.clone();
                let health_url_clone = health_url.clone();
                tokio::spawn(async move {
                    let client = reqwest::Client::builder()
                        .http1_only()
                        .timeout(std::time::Duration::from_secs(3))
                        .build()
                        .expect("health check client");

                    let mut interval = tokio::time::interval(std::time::Duration::from_secs(10));
                    loop {
                        interval.tick().await;

                        match client.get(&health_url_clone).send().await {
                            Ok(resp) if resp.status().is_success() => {
                                // Engine is alive — ensure state is Ready (recovers from transient failures)
                                let _ = state_for_monitor.send_replace(ServerState::Ready {
                                    since: std::time::Instant::now(),
                                });
                            }
                            Ok(_) | Err(_) => {
                                tracing::error!(url = %health_url_clone, "Connected engine health check failed");
                                let _ = state_for_monitor.send_replace(ServerState::Crashed {
                                    exit_info: None,
                                    detected_at: std::time::Instant::now(),
                                });
                                break; // Stop monitoring — state is terminal (no auto-restart)
                            }
                        }
                    }
                });

                return Ok(ServerHandle {
                    health_url,
                    api_url,
                    config: config.clone(),
                    mode: ServerHandleMode::Connected {
                        base_url: base_url.to_string(),
                    },
                    config_file: None,
                    pid: None,
                    state,
                    exit_rx: None,
                    exit_tx: None,
                    exit_broadcast_tx: None,
                });
            }
            Err(BridgeError::HealthCheck(
                "External server health check: not loaded".to_string(),
            ))
        }
        Ok(resp) => {
            Err(BridgeError::HealthCheck(format!(
                "External server health check returned status {}",
                resp.status()
            )))
        }
        Err(e) => Err(BridgeError::HealthCheck(format!(
            "External server unreachable at {base_url}: {e}"
        ))),
    }
}
