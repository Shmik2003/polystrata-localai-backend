//! Handle to a running PolyStrata server process.

use std::sync::Arc;
use tokio::io::AsyncBufReadExt;
use tokio::sync::broadcast;
use tokio::sync::mpsc;
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;
use tracing::{debug, error, info, warn};

use crate::error::BridgeError;

/// Captured exit information from a terminated PolyStrata subprocess.
#[derive(Debug, Clone, PartialEq)]
pub struct ExitInfo {
    /// The process exit code (0 = success, non-zero = error).
    /// On Unix, signal-based deaths use negative codes.
    pub exit_code: i32,
    /// The signal that terminated the process (Unix only, None on Windows).
    pub signal: Option<i32>,
    /// When the process exited.
    pub exited_at: std::time::SystemTime,
    /// Whether the process exited cleanly (exit code 0).
    pub was_clean: bool,
}

impl ExitInfo {
    pub(super) fn from_status(status: &std::process::ExitStatus) -> Self {
        Self {
            exit_code: status.code().unwrap_or(-1),
            #[cfg(unix)]
            signal: status.signal(),
            #[cfg(not(unix))]
            signal: None,
            exited_at: std::time::SystemTime::now(),
            was_clean: status.code() == Some(0),
        }
    }
}

/// Lifecycle state of the PolyStrata engine backing a ServerHandle.
#[derive(Debug, Clone, PartialEq)]
pub enum ServerState {
    /// Engine is running and healthy. Ready to accept requests.
    Ready {
        since: std::time::Instant,
    },
    /// Engine has died or unreachable. No new requests allowed.
    /// Contains exit information for spawned servers; None for externally-detected crashes.
    Crashed {
        exit_info: Option<ExitInfo>,
        detected_at: std::time::Instant,
    },
}

pub struct ServerHandle {
    pub health_url: String,
    pub api_url: String,
    pub config: super::config::ServerConfig,
    pub mode: super::handle_mode::ServerHandleMode,
    config_file: Option<tempfile::NamedTempFile>,
    /// PID of the spawned subprocess. None for connected (external) servers.
    pub(super) pid: Option<u32>,

    /// Shared state sender for the engine lifecycle. Watched by health monitors and exposed via helper methods.
    pub state: Arc<tokio::sync::watch::Sender<ServerState>>,

    /// Exit notification channel receiver.
    pub(super) exit_rx: Option<mpsc::UnboundedReceiver<ExitInfo>>,

    /// Exit notification channel sender.
    #[expect(dead_code)]
    pub(super) exit_tx: Option<mpsc::UnboundedSender<ExitInfo>>,

    /// Broadcast channel for exit notifications (multi-consumer).
    pub(super) exit_broadcast_tx: Option<broadcast::Sender<ExitInfo>>,
}

#[derive(serde::Deserialize)]
struct HealthResponse {
    loaded: bool,
}

impl ServerHandle {
    /// Derive the bind host for the subprocess: when `share_webui` is true, use `0.0.0.0`;
    /// otherwise fall back to the config's own host (always `127.0.0.1` after SSRF validation).
    fn bind_host(config: &super::config::ServerConfig) -> String {
        if config.share_webui {
            "0.0.0.0".to_string()
        } else {
            config.host.clone()
        }
    }

    pub async fn create(config: &super::config::ServerConfig) -> Result<Self, BridgeError> {
        if let Some(ref existing_url) = config.existing_polystrata {
            Self::create_connected(config, existing_url).await
        } else {
            Self::create_spawned(config).await
        }
    }

    async fn create_spawned(config: &super::config::ServerConfig) -> Result<Self, BridgeError> {
        super::config_builder::validate_config(config)?;

        let is_mock = config.mock_scripts.is_some();

        // ── Build command & config_file (mock vs production) ─────────────
        // Returns (command, config_file_holder) where config_file_holder
        // keeps the NamedTempFile alive so it isn't deleted until the handle is dropped.
        let (mut command, mut config_file) = if is_mock {
            // Mock mode: spawn with --engine mock and scripted responses
            let host = Self::bind_host(config);
            info!(
                python_exe = %config.python_exe, server_script = %config.server_script,
                port = config.port, host = %host,
                script_count = config.mock_scripts.as_ref().unwrap().len(),
                "Spawning PolyStrata mock server"
            );

            let mut cmd = tokio::process::Command::new(&config.python_exe);
            cmd.arg(&config.server_script)
                .arg("--engine")
                .arg("mock")
                .arg("--port")
                .arg(config.port.to_string())
                .arg("--host")
                .arg(&host);

            for script in config.mock_scripts.as_ref().unwrap() {
                cmd.arg("--script").arg(script);
            }

            if config.mock_lazy {
                cmd.arg("--lazy");
            }

            cmd.current_dir(config.cwd());
            cmd.env("PYTHONUNBUFFERED", "1");
            // No LD_LIBRARY_PATH needed for mock
            for (key, value) in &config.env {
                cmd.env(key, value);
            }
            cmd.stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());

            (cmd, None)
        } else {
            // Production mode
            let json_config = super::config_builder::build_polystrata_config(config);
            let config_json = serde_json::to_string_pretty(&json_config)
                .expect("serialize polystrata config to JSON");
            let (config_file, config_path) =
                super::config_builder::write_config_to_temp(&json_config)?;

            debug!(
                model = %config.model_name,
                config_path = %config_path,
                config = %config_json,
                "PolyStrata config"
            );

            let host = Self::bind_host(config);
            let mut cmd = tokio::process::Command::new(&config.python_exe);
            cmd.arg(&config.server_script)
                .arg("--engine")
                .arg("strata")
                .arg("--config")
                .arg(&config_path)
                .arg("--port")
                .arg(config.port.to_string())
                .arg("--host")
                .arg(&host);

            info!(
                python_exe = %config.python_exe, server_script = %config.server_script,
                engine = %config.engine, config_path = %config_path,
                port = config.port, host = %host,
                "Spawning PolyStrata HTTP server"
            );

            cmd.current_dir(config.cwd());
            cmd.env("PYTHONUNBUFFERED", "1");
            if !config.lib_dirs.is_empty() {
                cmd.env("LD_LIBRARY_PATH", config.lib_dirs.join(":"));
            }
            for (key, value) in &config.env {
                cmd.env(key, value);
            }
            cmd.stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());

            (cmd, Some(config_file))
        };

        // ── Spawn process & watcher (shared) ─────────────────────────────
        let mut process = command
            .spawn()
            .map_err(|e| BridgeError::ServerSpawn(format!("Failed to spawn server: {e}")))?;

        let pid = process.id();
        if is_mock {
            info!(pid = ?pid, "Mock server process spawned");
        } else {
            info!(pid = ?pid, "Server process spawned");
        }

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
        let (exit_broadcast_tx, _) = broadcast::channel::<ExitInfo>(16);

        // Clone handles for the watcher task.
        let state_for_watcher = state.clone();
        let watcher_exit_tx = exit_tx.clone();
        let watcher_exit_broadcast = exit_broadcast_tx.clone();

        // Spawn watcher task that monitors process exit.
        // The watcher takes ownership of the Child process, calls wait(),
        // and stores the exit info in the shared state.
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

        let start = std::time::Instant::now();
        let timeout = std::time::Duration::from_secs_f64(config.ready_timeout_secs);

        let health_client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .map_err(|e| BridgeError::HealthCheck(format!("Failed to build health client: {e}")))?;

        let mut health_attempts = 0u32;
        loop {
            if start.elapsed() > timeout {
                error!(
                    pid = pid,
                    timeout_secs = config.ready_timeout_secs,
                    "Server did not become ready within timeout"
                );
                // Force kill the process on timeout.
                // The watcher task owns the Child, so we use the kill command.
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
            // instead of spinning until timeout.
            if matches!(*state.borrow(), ServerState::Crashed { .. }) {
                error!(pid = pid, "Engine died during startup health checks");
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
                            info!(
                                pid = pid,
                                health_attempts = health_attempts,
                                ready_secs = start.elapsed().as_secs_f64(),
                                "Server ready on {}",
                                api_url
                            );

                            let mode = if is_mock {
                                super::handle_mode::ServerHandleMode::Mock {
                                    base_url: api_url.clone(),
                                }
                            } else {
                                super::handle_mode::ServerHandleMode::Spawned(
                                    super::handle_mode::ServerHandleSpawned,
                                )
                            };

                            return Ok(Self {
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
                        debug!(
                            pid = pid,
                            health_attempts = health_attempts,
                            "Server health check: not loaded yet (attempt {health_attempts})"
                        );
                    } else {
                        debug!(pid = pid, status = %resp.status(),
                               "Server health check: non-success status");
                    }
                }
                Err(e) => {
                    debug!(pid = pid, health_attempts = health_attempts, error = %e,
                           "Health check connection error (will retry)");
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }
    }

    async fn create_connected(
        config: &super::config::ServerConfig,
        base_url: &str,
    ) -> Result<Self, BridgeError> {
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

                    return Ok(Self {
                        health_url,
                        api_url,
                        config: config.clone(),
                        mode: super::handle_mode::ServerHandleMode::Connected {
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

    /// Returns true if the engine is in Crashed state.
    /// Fast, lock-free read — used by every RPC handler as first check.
    pub fn is_crashed(&self) -> bool {
        matches!(*self.state.borrow(), ServerState::Crashed { .. })
    }

    /// Returns exit info if the engine has crashed (spawned servers only).
    pub fn crash_info(&self) -> Option<ExitInfo> {
        let state = self.state.borrow();
        match &*state {
            ServerState::Crashed {
                exit_info: Some(info),
                ..
            } => Some(info.clone()),
            _ => None,
        }
    }

    /// Transition the state to Crashed. Called by watcher task or health monitor.
    #[expect(dead_code)]
    pub(super) fn mark_crashed(&self, exit_info: Option<ExitInfo>) {
        let now = std::time::Instant::now();
        let _ = self.state.send_replace(ServerState::Crashed {
            exit_info,
            detected_at: now,
        });
    }

    #[must_use = "must await to handle potential errors"]
    pub async fn terminate(&mut self) -> Result<(), BridgeError> {
        // Connected (external) servers are not managed — no-op
        if self.mode.is_connected() {
            return Ok(());
        }

        self.config_file.take();
        let pid = self.pid;

        if let Some(pid) = pid {
            info!(pid = pid, "Sending SIGTERM to server process");
            #[cfg(unix)]
            {
                let _ = tokio::process::Command::new("kill")
                    .arg("-TERM")
                    .arg(pid.to_string())
                    .output()
                    .await;

                // Wait for exit notification from the watcher task.
                if let Some(ref mut rx) = self.exit_rx {
                    match tokio::time::timeout(
                        std::time::Duration::from_secs(30),
                        rx.recv(),
                    )
                    .await
                    {
                        Ok(Some(_)) => {
                            info!(pid = pid, "Server terminated gracefully");
                            return Ok(());
                        }
                        Ok(None) => {
                            warn!(pid = pid, "Exit channel closed unexpectedly");
                        }
                        Err(_) => {
                            error!(pid = pid, "Server did not exit within 30s, force killing");
                        }
                    }
                }
            }
        }

        // Force kill with SIGKILL.
        if let Some(pid) = pid {
            info!(pid = pid, "Sending SIGKILL to server process");
            #[cfg(unix)]
            {
                let _ = tokio::process::Command::new("kill")
                    .arg("-KILL")
                    .arg(pid.to_string())
                    .output()
                    .await;
            }

            if let Some(ref mut rx) = self.exit_rx {
                match tokio::time::timeout(
                    std::time::Duration::from_secs(30),
                    rx.recv(),
                )
                .await
                {
                    Ok(Some(_)) => {
                        info!(pid = pid, "Server force-killed");
                        return Ok(());
                    }
                    Ok(None) => {
                        return Err(BridgeError::ServerCrash(
                            "Exit channel closed unexpectedly".to_string(),
                        ));
                    }
                    Err(_) => {
                        return Err(BridgeError::ServerCrash(
                            "Server did not exit after SIGKILL".to_string(),
                        ));
                    }
                }
            }
        }

        Err(BridgeError::ServerCrash("Failed to terminate server".to_string()))
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        if self.config_file.is_some() {
            tracing::info!(
                api_url = %self.api_url,
                "ServerHandle dropped (config file cleaned up)"
            );
        }
        self.config_file.take();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_info_from_status_clean_exit() {
        // We can't directly create an ExitStatus, but we can use the
        // process exit status of this own test process.
        let status = std::process::Command::new("true")
            .status()
            .expect("failed to execute true");
        let exit_info = ExitInfo::from_status(&status);
        assert!(exit_info.was_clean);
        assert_eq!(exit_info.exit_code, 0);
    }

    #[test]
    fn exit_info_from_status_nonzero_exit() {
        let status = std::process::Command::new("sh")
            .args(["-c", "exit 42"])
            .status()
            .expect("failed to execute sh");
        let exit_info = ExitInfo::from_status(&status);
        assert!(!exit_info.was_clean);
        assert_eq!(exit_info.exit_code, 42);
    }

    #[test]
    fn exit_info_from_status_nonzero_exit_other() {
        let status = std::process::Command::new("sh")
            .args(["-c", "exit 1"])
            .status()
            .expect("failed to execute sh");
        let exit_info = ExitInfo::from_status(&status);
        assert!(!exit_info.was_clean);
        assert_eq!(exit_info.exit_code, 1);
    }

    #[cfg(unix)]
    #[test]
    fn exit_info_from_status_signal_death() {
        use std::os::unix::process::ExitStatusExt;
        // Kill a background process with SIGKILL (signal 9)
        let mut child = std::process::Command::new("sleep")
            .arg("10")
            .spawn()
            .expect("failed to spawn sleep");
        let pid = child.id();
        assert!(nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(pid as i32),
            nix::sys::signal::SIGKILL
        )
        .is_ok());
        let status = child.wait().expect("failed to wait on sleep");
        assert!(status.signal().is_some());
        let exit_info = ExitInfo::from_status(&status);
        assert!(!exit_info.was_clean);
        assert_eq!(exit_info.signal, Some(9)); // SIGKILL = 9
    }

    #[test]
    fn exit_info_exited_at_is_set() {
        let status = std::process::Command::new("true")
            .status()
            .expect("failed to execute true");
        let exit_info = ExitInfo::from_status(&status);
        // exited_at should be a valid time close to now
        let now = std::time::SystemTime::now();
        let elapsed = now
            .duration_since(exit_info.exited_at)
            .unwrap_or_default();
        assert!(elapsed.as_millis() < 1000, "exited_at should be recent");
    }

    #[test]
    fn handle_mode_enum_spawned_variant() {
        use crate::server_manager::handle_mode::ServerHandleMode;
        let mode = ServerHandleMode::Spawned(
            crate::server_manager::handle_mode::ServerHandleSpawned,
        );
        assert!(!mode.is_connected());
        assert!(matches!(mode, ServerHandleMode::Spawned(_)));
    }

    #[test]
    fn handle_mode_enum_connected_variant() {
        use crate::server_manager::handle_mode::ServerHandleMode;
        let mode = ServerHandleMode::Connected {
            base_url: "http://external:8080".to_string(),
        };
        assert!(mode.is_connected());
        assert!(matches!(mode, ServerHandleMode::Connected { .. }));
    }
}
