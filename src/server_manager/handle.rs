//! Handle to a running PolyStrata server process.

use tokio::io::AsyncBufReadExt;
use tokio::process::Child;
use tracing::{debug, error, info, warn};

use crate::error::BridgeError;

pub struct ServerHandle {
    pub process: Child,
    pub health_url: String,
    pub api_url: String,
    pub config: super::config::ServerConfig,
    config_file: Option<tempfile::NamedTempFile>,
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

        let pid = process.id().unwrap_or(0);
        info!(pid = pid, "Server process spawned");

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
                            info!(pid = pid, exit_code = ?status.code(), "Server terminated gracefully");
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
                let _ = self.process.wait().await;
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
