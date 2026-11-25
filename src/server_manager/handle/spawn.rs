//! Spawned server creation logic.

use std::sync::Arc;

use tokio::io::AsyncBufReadExt;
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};

use crate::error::BridgeError;

use super::super::config::ServerConfig;
use super::core::{ServerHandle, ServerState};
use super::exit::ExitInfo;
use super::health::wait_until_ready;
use super::process::build_command_and_config;

/// Spawn a new server process and wait for it to become ready.
///
/// # Errors
///
/// Returns [`BridgeError::ConfigValidation`] if the config is invalid,
/// [`BridgeError::ServerSpawn`] if the process fails to start,
/// or [`BridgeError::ServerNotReady`] if the server does not become ready in time.
pub(super) async fn create_spawned(config: &ServerConfig) -> Result<ServerHandle, BridgeError> {
    super::super::config_builder::validate_config(config)?;

    let (mut command, mut config_file) = build_command_and_config(config)?;

    // ── Spawn process & watcher (shared) ─────────────────────────────
    let mut process = command
        .spawn()
        .map_err(|e| BridgeError::ServerSpawn(format!("Failed to spawn server: {e}")))?;

    let pid = process.id();
    info!(pid = ?pid, "Server process spawned");

    // Capture and log subprocess stdout
    let stdout_handle = process.stdout.take().expect("stdout piped");
    tokio::spawn(async move {
        let reader = tokio::io::BufReader::new(stdout_handle);
        let mut lines = reader.lines();
        while let Ok(Some(line)) = lines.next_line().await {
            debug!(
                pid = pid,
                source = "stdout",
                "Server subprocess output: {}",
                line
            );
        }
    });

    // Capture and log subprocess stderr
    let stderr_handle = process.stderr.take().expect("stderr piped");
    tokio::spawn(async move {
        let reader = tokio::io::BufReader::new(stderr_handle);
        let mut lines = reader.lines();
        while let Ok(Some(line)) = lines.next_line().await {
            error!(
                pid = pid,
                source = "stderr",
                "Server subprocess error output: {}",
                line
            );
        }
    });

    let health_url = config.health_url();
    let api_url = config.base_url();

    // Create shared state and exit notification channel.
    let state = Arc::new(tokio::sync::watch::Sender::new(ServerState::Ready {
        since: std::time::Instant::now(),
    }));
    let (exit_tx, exit_rx) = mpsc::unbounded_channel::<ExitInfo>();
    let (exit_broadcast_tx, _) = tokio::sync::broadcast::channel::<ExitInfo>(16);

    // Clone handles for the watcher task.
    let state_for_watcher = state.clone();
    let watcher_exit_tx = exit_tx.clone();
    let watcher_exit_broadcast = exit_broadcast_tx.clone();

    // Spawn watcher task that monitors process exit.
    tokio::spawn(async move {
        match process.wait().await {
            Ok(status) => {
                let exit_info_val = ExitInfo::from_status(&status);
                let _ = state_for_watcher.send_replace(ServerState::Crashed {
                    exit_info: Some(exit_info_val.clone()),
                    detected_at: std::time::Instant::now(),
                });
                let _ = watcher_exit_tx.send(exit_info_val.clone());
                let _ = watcher_exit_broadcast.send(exit_info_val);
            }
            Err(e) => {
                warn!(error = %e, "Watcher: process wait failed");
                let synthetic = ExitInfo {
                    exit_code: -1,
                    signal: None,
                    exited_at: std::time::SystemTime::now(),
                    was_clean: false,
                };
                let _ = state_for_watcher.send_replace(ServerState::Crashed {
                    exit_info: Some(synthetic.clone()),
                    detected_at: std::time::Instant::now(),
                });
                let _ = watcher_exit_tx.send(synthetic.clone());
                let _ = watcher_exit_broadcast.send(synthetic);
            }
        }
    });

    // Wait for the server to become ready (health check loop).
    wait_until_ready(
        health_url,
        api_url,
        config,
        state,
        exit_rx,
        exit_tx,
        exit_broadcast_tx,
        pid,
        config_file.take(),
    )
    .await
}
