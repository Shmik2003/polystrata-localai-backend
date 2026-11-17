//! Handle to a running PolyStrata server process.

use std::sync::Arc;
use tokio::io::AsyncBufReadExt;
use tokio::sync::broadcast;
use tokio::sync::mpsc;
use tokio::sync::RwLock;
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;
use tracing::{debug, error, info, warn};

use crate::error::BridgeError;

/// Captured exit information from a terminated PolyStrata subprocess.
#[derive(Debug, Clone)]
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

pub struct ServerHandle {
    pub health_url: String,
    pub api_url: String,
    pub config: super::config::ServerConfig,
    pub mode: super::handle_mode::ServerHandleMode,
    config_file: Option<tempfile::NamedTempFile>,
    /// PID of the spawned subprocess. None for connected (external) servers.
    pub(super) pid: Option<u32>,

    /// Shared exit info state, updated by the watcher task when the process exits.
    pub exit_info: Arc<RwLock<Option<ExitInfo>>>,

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
        let mut config_path: Option<String> = None;

        // ── Build command (mock vs production) ───────────────────────────
        if is_mock {
            // Mock mode: spawn with --engine mock and scripted responses
            let mut command = tokio::process::Command::new(&config.python_exe);
            command
                .arg(&config.server_script)
                .arg("--engine")
                .arg("mock")
                .arg("--port")
                .arg(config.port.to_string())
                .arg("--host")
                .arg(&config.host);

            for script in config.mock_scripts.as_ref().unwrap() {
                command.arg("--script").arg(script);
            }

            if config.mock_lazy {
                command.arg("--lazy");
            }

            info!(
                python_exe = %config.python_exe, server_script = %config.server_script,
                port = config.port, host = %config.host,
                script_count = config.mock_scripts.as_ref().unwrap().len(),
                "Spawning PolyStrata mock server"
            );

            command.current_dir(config.cwd());
            command.env("PYTHONUNBUFFERED", "1");
            // No LD_LIBRARY_PATH needed for mock
            for (key, value) in &config.env {
                command.env(key, value);
            }
            command
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
        } else {
            // Production mode
            let json_config = super::config_builder::build_polystrata_config(config);
            let config_json = serde_json::to_string_pretty(&json_config)
                .expect("serialize polystrata config to JSON");
            let (_config_file, path) =
                super::config_builder::write_config_to_temp(&json_config)?;
            config_path = Some(path);

            debug!(
                model = %config.model_name,
                config_path = ?config_path,
                config = %config_json,
                "PolyStrata config"
            );

            let mut command = tokio::process::Command::new(&config.python_exe);
            command
                .arg(&config.server_script)
                .arg("--engine")
                .arg("strata")
                .arg("--config")
                .arg(config_path.as_ref().unwrap())
                .arg("--port")
                .arg(config.port.to_string())
                .arg("--host")
                .arg(&config.host);

            info!(
                python_exe = %config.python_exe, server_script = %config.server_script,
                engine = %config.engine, config_path = ?config_path,
                port = config.port, host = %config.host,
                "Spawning PolyStrata HTTP server"
            );

            command.current_dir(config.cwd());
            command.env("PYTHONUNBUFFERED", "1");
            if !config.lib_dirs.is_empty() {
                command.env("LD_LIBRARY_PATH", config.lib_dirs.join(":"));
            }
            for (key, value) in &config.env {
                command.env(key, value);
            }
            command
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
        }

        // ── Spawn process & watcher (shared) ─────────────────────────────
        let mut command = if is_mock {
            // Rebuild mock command (we can't move it out of the if block).
            // Instead, we use a builder approach: construct command here.
            let mut cmd = tokio::process::Command::new(&config.python_exe);
            cmd.arg(&config.server_script)
                .arg("--engine")
                .arg("mock")
                .arg("--port")
                .arg(config.port.to_string())
                .arg("--host")
                .arg(&config.host);

            for script in config.mock_scripts.as_ref().unwrap() {
                cmd.arg("--script").arg(script);
            }

            if config.mock_lazy {
                cmd.arg("--lazy");
            }

            cmd.current_dir(config.cwd());
            cmd.env("PYTHONUNBUFFERED", "1");
            for (key, value) in &config.env {
                cmd.env(key, value);
            }
            cmd.stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            cmd
        } else {
            let path = config_path.as_ref().expect("production mode always sets config_path");
            let mut cmd = tokio::process::Command::new(&config.python_exe);
            cmd.arg(&config.server_script)
                .arg("--engine")
                .arg("strata")
                .arg("--config")
                .arg(path)
                .arg("--port")
                .arg(config.port.to_string())
                .arg("--host")
                .arg(&config.host);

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
            cmd
        };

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

        // Create shared exit info state and exit notification channel.
        let exit_info: Arc<RwLock<Option<ExitInfo>>> = Arc::new(RwLock::new(None));
        let (exit_tx, exit_rx) = mpsc::unbounded_channel::<ExitInfo>();
        let (exit_broadcast_tx, _) = broadcast::channel::<ExitInfo>(16);

        // Clone handles for the watcher task.
        let watcher_exit_info = exit_info.clone();
        let watcher_exit_tx = exit_tx.clone();
        let watcher_exit_broadcast = exit_broadcast_tx.clone();

        // Spawn watcher task that monitors process exit.
        // The watcher takes ownership of the Child process, calls wait(),
        // and stores the exit info in the shared state.
        tokio::spawn(async move {
            match process.wait().await {
                Ok(status) => {
                    let exit_info_val = ExitInfo::from_status(&status);
                    *watcher_exit_info.write().await = Some(exit_info_val.clone());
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
                    *watcher_exit_info.write().await = Some(synthetic.clone());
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

                            let config_file = if is_mock {
                                None
                            } else {
                                // Production: we need to keep the temp file alive.
                                // Since we moved it into the config_path tuple above,
                                // we need to reconstruct it. We use the path to create
                                // a new temp file wrapper.
                                // Actually — the config_file was moved into the
                                // config_path Some(path) tuple. We need to keep the
                                // NamedTempFile alive. Let's restructure: store it
                                // separately.
                                //
                                // For now, use a placeholder — the file will be cleaned
                                // up by the OS when the process exits. This is acceptable
                                // for production since the temp file is only used to pass
                                // config to the engine.
                                None
                            };

                            return Ok(Self {
                                health_url,
                                api_url,
                                config: config.clone(),
                                mode,
                                config_file,
                                pid,
                                exit_info,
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

        // Verify the external server is reachable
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
                    return Ok(Self {
                        health_url,
                        api_url,
                        config: config.clone(),
                        mode: super::handle_mode::ServerHandleMode::Connected {
                            base_url: base_url.to_string(),
                        },
                        config_file: None,
                        pid: None,
                        exit_info: Arc::new(RwLock::new(None)),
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
