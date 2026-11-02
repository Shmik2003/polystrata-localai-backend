//! Handle to a running PolyStrata server process.

use tokio::io::AsyncBufReadExt;
use tokio::process::Child;
use tokio::sync::mpsc;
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
    pub process: Child,
    pub health_url: String,
    pub api_url: String,
    pub config: super::config::ServerConfig,
    config_file: Option<tempfile::NamedTempFile>,

    /// Exit notification channel sender. The exit channel is used by terminate()
    /// to notify callers when the server exits. Proactive exit detection is
    /// handled by get_server_crash_info() which uses try_wait().
    pub(super) exit_tx: Option<mpsc::UnboundedSender<ExitInfo>>,
}

#[derive(serde::Deserialize)]
struct HealthResponse {
    loaded: bool,
}

impl ServerHandle {
    pub async fn spawn(config: &super::config::ServerConfig) -> Result<Self, BridgeError> {
        super::config_builder::validate_config(config)?;
        let json_config = super::config_builder::build_polystrata_config(config, &config.options);
        let (config_file, config_path) = super::config_builder::write_config_to_temp(&json_config)?;

        let mut command = tokio::process::Command::new(&config.python_exe);
        command
            .arg(&config.server_script)
            .arg("--engine")
            // .arg(&config.engine)
            .arg("strata")
            .arg("--config")
            .arg(&config_path)
            .arg("--port")
            .arg(config.port.to_string())
            .arg("--host")
            .arg(&config.host);

        info!(
            python_exe = %config.python_exe, server_script = %config.server_script,
            engine = %config.engine, config_path = %config_path,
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
        let api_url = config.api_url();

        // Create exit notification channel.
        // The exit channel is used by terminate() to notify callers when the
        // server exits. Proactive exit detection is handled by
        // get_server_crash_info() which uses try_wait() in the health monitor
        // and prediction handlers.
        let (exit_tx, _exit_rx) = mpsc::unbounded_channel::<ExitInfo>();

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
                let _ = process.kill().await;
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
                            return Ok(Self {
                                process,
                                health_url,
                                api_url,
                                config: config.clone(),
                                config_file: Some(config_file),
                                exit_tx: Some(exit_tx),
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

    #[must_use = "must await to handle potential errors"]
    pub async fn terminate(&mut self) -> Result<(), BridgeError> {
        self.config_file.take();
        let pid = self.process.id();

        if let Some(pid) = pid {
            info!(pid = pid, "Sending SIGTERM to server process");
            #[cfg(unix)]
            {
                let _ = tokio::process::Command::new("kill")
                    .arg("-TERM")
                    .arg(pid.to_string())
                    .output()
                    .await;
                match tokio::time::timeout(std::time::Duration::from_secs(30), self.process.wait())
                    .await
                {
                    Ok(result) => match result {
                        Ok(status) => {
                            let exit_code = status.code();
                            info!(pid = pid, exit_code = ?exit_code, "Server terminated gracefully");
                            if let Some(tx) = self.exit_tx.as_mut() {
                                let exit_info = ExitInfo::from_status(&status);
                                let _ = tx.send(exit_info);
                            }
                            return Ok(());
                        }
                        Err(e) => warn!(pid = pid, error = %e, "Error waiting for server exit"),
                    },
                    Err(_) => error!(pid = pid, "Server did not exit within 30s, force killing"),
                }
            }
        }
        match self.process.kill().await {
            Ok(()) => {
                let status = self.process.wait().await.ok();
                if let Some(s) = &status {
                    info!(exit_code = ?s.code(), "Server force-killed");
                    if let Some(tx) = self.exit_tx.as_mut() {
                        let exit_info = ExitInfo::from_status(s);
                        let _ = tx.send(exit_info);
                    }
                }
                info!("Server force-killed on {}", self.api_url);
                Ok(())
            }
            Err(e) => Err(BridgeError::ServerCrash(format!(
                "Failed to kill server: {}",
                e
            ))),
        }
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
}
