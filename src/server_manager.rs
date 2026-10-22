//! Server manager for PolyStrata HTTP server process lifecycle.
//!
//! Manages spawning, health checking, and terminating the Python-based
//! PolyStrata server process, and provides the base URL for HTTP communication.

use std::collections::HashMap;
use std::sync::Arc;

use tokio::process::Child;
use tokio::sync::Mutex;
use tracing::{info, warn};

use crate::config::ServerConfig;
use crate::error::BridgeError;

/// Handle to a running PolyStrata server process.
pub struct ServerHandle {
    /// The child process.
    pub process: Child,
    /// The base URL for HTTP communication.
    pub base_url: String,
    /// The server configuration.
    pub config: ServerConfig,
}

impl ServerHandle {
    /// Spawn a new PolyStrata server process and wait for it to become ready.
    pub async fn spawn(config: &ServerConfig) -> Result<Self, BridgeError> {
        let mut command = tokio::process::Command::new(&config.python_exe);
        command
            .arg(&config.server_script)
            .arg("--engine")
            .arg("strata")
            .arg("--config")
            .arg(&config.model_config)
            .arg("--port")
            .arg(config.port.to_string())
            .arg("--host")
            .arg(&config.host)
            .current_dir(
                std::env::current_dir().map_err(|e| BridgeError::ServerSpawn(e.to_string()))?,
            );

        // Set environment variables
        for (key, value) in &config.env {
            command.env(key, value);
        }

        // Also pass relevant environment variables from the model config
        command
            .env("PYTHONUNBUFFERED", "1")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());

        let mut process = command
            .spawn()
            .map_err(|e| BridgeError::ServerSpawn(format!("Failed to spawn server: {}", e)))?;

        let base_url = config.base_url();
        let health_url = config.health_url();

        // Poll health endpoint until ready or timeout
        let start = std::time::Instant::now();
        let timeout = std::time::Duration::from_secs_f64(config.ready_timeout_secs);

        loop {
            if start.elapsed() > timeout {
                // Kill the process on timeout
                let _ = process.kill().await;
                return Err(BridgeError::ServerTimeout(format!(
                    "Server did not become ready within {}s",
                    config.ready_timeout_secs
                )));
            }

            // Try to connect to the health endpoint
            match reqwest::get(&health_url).await {
                Ok(resp) => {
                    if resp.status().is_success() {
                        let health: crate::http_client::HealthResponse = match resp.json().await {
                            Ok(h) => h,
                            Err(_) => {
                                // Server is up but health response not yet available, wait a bit
                                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                                continue;
                            }
                        };

                        if health.loaded {
                            info!(
                                "Server ready on {} after {:.2}s",
                                base_url,
                                start.elapsed().as_secs_f64()
                            );
                            return Ok(Self {
                                process,
                                base_url,
                                config: config.clone(),
                            });
                        }
                    }
                }
                Err(_) => {
                    // Server not ready yet, wait and retry
                    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                }
            }
        }
    }

    /// Terminate the server process gracefully.
    pub async fn terminate(&mut self) -> Result<(), BridgeError> {
        // Send SIGTERM first if possible
        #[cfg(unix)]
        {
            if let Some(pid) = self.process.id() {
                // Try to send SIGTERM via command
                let _ = tokio::process::Command::new("kill")
                    .arg("-TERM")
                    .arg(pid.to_string())
                    .output()
                    .await;

                // Wait for process to exit gracefully
                match tokio::time::timeout(
                    std::time::Duration::from_secs(30),
                    self.process.wait(),
                )
                .await
                {
                    Ok(result) => match result {
                        Ok(status) => {
                            info!(
                                "Server terminated gracefully on {} with status: {:?}",
                                self.base_url, status
                            );
                            return Ok(());
                        }
                        Err(e) => {
                            warn!("Error waiting for server exit: {}", e);
                        }
                    },
                    Err(_) => {
                        warn!("Server did not exit within 30s, force killing");
                    }
                }
            }
        }

        // Force kill if SIGTERM didn't work or on non-Unix
        match self.process.kill().await {
            Ok(()) => {
                let _ = self.process.wait().await;
                info!("Server force-killed on {}", self.base_url);
                Ok(())
            }
            Err(e) => Err(BridgeError::ServerCrash(format!(
                "Failed to kill server: {}",
                e
            ))),
        }
    }
}

/// Manager for PolyStrata server processes.
pub struct ServerManager {
    /// Available model configurations.
    models: HashMap<String, ServerConfig>,
    /// Currently active server.
    active_server: Option<(String, Arc<Mutex<ServerHandle>>)>,
}

impl ServerManager {
    /// Create a new ServerManager from model configurations.
    pub fn new(configs: Vec<ServerConfig>) -> Self {
        let models: HashMap<String, ServerConfig> = configs
            .into_iter()
            .map(|config| (config.model_config.clone(), config))
            .collect();

        Self {
            models,
            active_server: None,
        }
    }

    /// Load a model by starting its server.
    pub async fn load_model(&mut self, model_config: &str) -> Result<(), BridgeError> {
        // If different model is already loaded, unload it first
        if let Some((current_config, _)) = &self.active_server {
            if current_config != model_config {
                self.unload_model().await?;
            } else {
                // Already loaded
                return Ok(());
            }
        }

        let config = self
            .models
            .get(model_config)
            .ok_or_else(|| BridgeError::ModelNotFound(model_config.to_string()))?;

        let handle = ServerHandle::spawn(config).await?;
        self.active_server = Some((
            model_config.to_string(),
            Arc::new(Mutex::new(handle)),
        ));

        info!("Model '{}' loaded on {}", model_config, config.base_url());
        Ok(())
    }

    /// Unload the currently loaded model.
    pub async fn unload_model(&mut self) -> Result<(), BridgeError> {
        if let Some((model_config, handle)) = self.active_server.take() {
            let mut server = handle.lock().await;
            server.terminate().await?;
            info!("Model '{}' unloaded", model_config);
        }
        Ok(())
    }

    /// Switch to a different model.
    pub async fn switch_model(
        &mut self,
        model_config: &str,
        timeout: f64,
    ) -> Result<(), BridgeError> {
        let _ = timeout; // For now, just unload then load

        // Unload current model
        self.unload_model().await?;

        // Load new model
        self.load_model(model_config).await
    }

    /// Get the base URL of the currently active server.
    pub async fn get_server_url(&self) -> Result<String, BridgeError> {
        match &self.active_server {
            Some((_, handle)) => {
                let locked = handle.lock().await;
                Ok(locked.base_url.clone())
            }
            None => Err(BridgeError::ModelNotLoaded(
                "No model is currently loaded".to_string(),
            )),
        }
    }

    /// Get the HTTP client for the currently active server.
    pub async fn get_http_client(&self) -> Result<crate::http_client::PolyStrataHttpClient, BridgeError> {
        let base_url = self.get_server_url().await?;
        Ok(crate::http_client::PolyStrataHttpClient::new(base_url))
    }

    /// List all available model names.
    pub fn list_models(&self) -> Vec<String> {
        self.models.keys().cloned().collect()
    }

    /// Check if a model is configured.
    pub fn has_model(&self, model_config: &str) -> bool {
        self.models.contains_key(model_config)
    }

    /// Check if a model is currently loaded.
    pub fn is_model_loaded(&self, model_config: &str) -> bool {
        self.active_server
            .as_ref()
            .map(|(config, _)| config == model_config)
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_server_configs() -> Vec<ServerConfig> {
        vec![
            ServerConfig {
                python_exe: "/usr/bin/python3".to_string(),
                server_script: "serve/server.py".to_string(),
                model_config: "strata-qwen3.8.json".to_string(),
                port: 8080,
                host: "127.0.0.1".to_string(),
                ready_timeout_secs: 180.0,
                env: HashMap::new(),
            },
            ServerConfig {
                python_exe: "/usr/bin/python3".to_string(),
                server_script: "serve/server.py".to_string(),
                model_config: "strata-poly-qwen3.6.json".to_string(),
                port: 8081,
                host: "127.0.0.1".to_string(),
                ready_timeout_secs: 180.0,
                env: HashMap::new(),
            },
        ]
    }

    #[test]
    fn manager_creation() {
        let configs = make_test_server_configs();
        let manager = ServerManager::new(configs);
        assert_eq!(manager.list_models().len(), 2);
    }

    #[test]
    fn manager_has_model() {
        let configs = make_test_server_configs();
        let manager = ServerManager::new(configs);
        assert!(manager.has_model("strata-qwen3.8.json"));
        assert!(!manager.has_model("nonexistent.json"));
    }

    #[test]
    fn manager_no_model_loaded() {
        let configs = make_test_server_configs();
        let manager = ServerManager::new(configs);
        assert!(!manager.is_model_loaded("strata-qwen3.8.json"));
    }

    #[test]
    fn server_config_base_url() {
        let config = ServerConfig {
            python_exe: "/usr/bin/python3".to_string(),
            server_script: "serve/server.py".to_string(),
            model_config: "strata.json".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
        };
        assert_eq!(config.base_url(), "http://127.0.0.1:8080");
        assert_eq!(config.health_url(), "http://127.0.0.1:8080/health");
        assert_eq!(config.api_url(), "http://127.0.0.1:8080/v1/chat/completions");
    }
}
