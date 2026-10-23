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
    /// The health check URL.
    pub health_url: String,
    /// The API URL.
    pub api_url: String,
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
            .arg(&config.engine)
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

        let health_url = config.health_url();
        let api_url = config.api_url();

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
                        let body = resp.text().await.map_err(|e| {
                            crate::error::BridgeError::HealthCheck(format!("Failed to read health body: {e}"))
                        })?;
                        if body.contains("\"loaded\"") && body.contains("true") {
                            info!(
                                "Server ready on {} after {:.2}s",
                                api_url,
                                start.elapsed().as_secs_f64()
                            );
                            return Ok(Self {
                                process,
                                health_url,
                                api_url,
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
                                self.api_url, status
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

/// Manager for PolyStrata server processes.
pub struct ServerManager {
    /// Available model configurations.
    models: HashMap<String, ServerConfig>,
    /// Currently active server (model_name, handle).
    active_server: Option<(String, Arc<ServerHandle>)>,
    /// Lock for model switching operations.
    switch_lock: Arc<Mutex<()>>,
}

impl ServerManager {
    /// Create a new ServerManager from model configurations.
    pub fn new(configs: Vec<ServerConfig>) -> Self {
        let models: HashMap<String, ServerConfig> = configs
            .into_iter()
            .map(|config| (config.model_name.clone(), config))
            .collect();

        Self {
            models,
            active_server: None,
            switch_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Drain the active server (wait for it to become unloaded).
    pub async fn drain_active(&mut self, timeout: f64) -> Result<(), BridgeError> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs_f64(timeout);
        while std::time::Instant::now() < deadline {
            if self.active_server.is_none() {
                return Ok(());
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        Ok(())
    }

    /// Load a model by starting its server.
    pub async fn load_model(&mut self, model_name: &str) -> Result<(), BridgeError> {
        // If different model is already loaded, unload it first
        if let Some((current_name, _)) = &self.active_server {
            if current_name != model_name {
                self.unload_model().await?;
            } else {
                // Already loaded
                return Ok(());
            }
        }

        let config = self
            .models
            .get(model_name)
            .ok_or_else(|| BridgeError::ModelNotFound(model_name.to_string()))?;

        let handle = ServerHandle::spawn(config).await?;
        self.active_server = Some((model_name.to_string(), Arc::new(handle)));
        info!("Model '{}' loaded on {}", model_name, config.base_url());
        Ok(())
    }

    /// Unload the currently loaded model.
    pub async fn unload_model(&mut self) -> Result<(), BridgeError> {
        if let Some((model_name, handle)) = self.active_server.take() {
            let mut handle = Arc::try_unwrap(handle)
                .map_err(|_| BridgeError::ServerCrash("Failed to unwrap Arc".to_string()))?;
            handle.process.kill().await?;
            handle.process.wait().await?;
            info!("Model '{}' unloaded", model_name);
        }
        Ok(())
    }

    /// Switch to a different model.
    pub async fn switch_model(&mut self, model_name: &str, timeout: f64) -> Result<(), BridgeError> {
        let switch_lock = self.switch_lock.clone();
        let _guard = switch_lock.lock().await;
        self.drain_active(timeout).await?;
        let old_model = self.active_server.as_ref().map(|(name, _)| name.clone());
        self.unload_model().await?;
        match self.load_model(model_name).await {
            Ok(()) => Ok(()),
            Err(e) => {
                if let Some(old) = old_model {
                    warn!("Switch to '{}' failed, rolling back to '{}'", model_name, old);
                    let _ = self.load_model(&old).await;
                }
                Err(e)
            }
        }
    }

    /// Get the server handle for a specific model.
    pub async fn get_server(&self, model_name: &str) -> Result<Arc<ServerHandle>, BridgeError> {
        if let Some((name, handle)) = &self.active_server {
            if name == model_name {
                return Ok(handle.clone());
            }
        }
        Err(BridgeError::ModelNotLoaded(model_name.to_string()))
    }

    /// Get the base URL of the currently active server.
    pub async fn get_server_url(&self) -> Result<String, BridgeError> {
        match &self.active_server {
            Some((_, handle)) => Ok(handle.api_url.clone()),
            None => Err(BridgeError::ModelNotLoaded(
                "No model is currently loaded".to_string(),
            )),
        }
    }

    /// Get the HTTP client for the currently active server.
    pub async fn get_http_client(&self) -> Result<crate::http_client::PolyStrataHttpClient, BridgeError> {
        match &self.active_server {
            Some((_, handle)) => {
                Ok(crate::http_client::PolyStrataHttpClient::new(handle.api_url.clone()))
            }
            None => Err(BridgeError::ModelNotLoaded(
                "No model is currently loaded".to_string(),
            )),
        }
    }

    /// List all available model names.
    pub fn list_models(&self) -> Vec<String> {
        self.models.keys().cloned().collect()
    }

    /// Check if a model is configured.
    pub fn has_model(&self, model_name: &str) -> bool {
        self.models.contains_key(model_name)
    }

    /// Check if a model is currently loaded.
    pub fn is_model_loaded(&self, model_name: &str) -> bool {
        self.active_server
            .as_ref()
            .map(|(name, _)| name == model_name)
            .unwrap_or(false)
    }

    /// Attempt to restart the active server (auto-restart on crash).
    pub async fn auto_restart(&mut self, _timeout: f64) -> Result<(), BridgeError> {
        if let Some((model_name, _)) = &self.active_server {
            let model_name = model_name.clone();
            self.unload_model().await?;
            // Small delay before restart
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            self.load_model(&model_name).await?;
            Ok(())
        } else {
            Err(BridgeError::ServerCrashRecovery(
                "No active server to restart".to_string(),
            ))
        }
    }

    /// Get a reference to the active server (for health monitoring).
    pub fn active_server(&self) -> Option<&(String, Arc<ServerHandle>)> {
        self.active_server.as_ref()
    }
}

/// Health monitor handle that shares the same underlying [`ServerManager`].
pub struct HealthMonitor {
    /// Shared manager reference.
    pub manager: Arc<Mutex<ServerManager>>,
}

impl HealthMonitor {
    /// Create a new health monitor from a shared manager.
    pub fn new(manager: Arc<Mutex<ServerManager>>) -> Self {
        Self { manager }
    }

    /// Get a reference to the active server (for health monitoring).
    ///
    /// Returns owned values to avoid holding the lock across a boundary.
    pub fn active_server(&self) -> Option<(String, Arc<ServerHandle>)> {
        let guard = self.manager.blocking_lock();
        guard.active_server().map(|(name, handle)| (name.clone(), handle.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_server_configs() -> Vec<ServerConfig> {
        vec![
            ServerConfig {
                model_name: "qwen3.8-flash-next".to_string(),
                python_exe: "/usr/bin/python3".to_string(),
                server_script: "serve/server.py".to_string(),
                model_config: "strata-qwen3.8.json".to_string(),
                port: 8080,
                host: "127.0.0.1".to_string(),
                ready_timeout_secs: 180.0,
                env: HashMap::new(),
                engine: "strata".to_string(),
            },
            ServerConfig {
                model_name: "qwen3.6-35b-a3b".to_string(),
                python_exe: "/usr/bin/python3".to_string(),
                server_script: "serve/server.py".to_string(),
                model_config: "strata-poly-qwen3.6.json".to_string(),
                port: 8081,
                host: "127.0.0.1".to_string(),
                ready_timeout_secs: 180.0,
                env: HashMap::new(),
                engine: "strata-poly".to_string(),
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
        assert!(manager.has_model("qwen3.8-flash-next"));
        assert!(manager.has_model("qwen3.6-35b-a3b"));
        assert!(!manager.has_model("nonexistent"));
    }

    #[test]
    fn manager_no_model_loaded() {
        let configs = make_test_server_configs();
        let manager = ServerManager::new(configs);
        assert!(!manager.is_model_loaded("qwen3.8-flash-next"));
    }

    #[test]
    fn server_config_base_url() {
        let config = ServerConfig {
            model_name: "test-model".to_string(),
            python_exe: "/usr/bin/python3".to_string(),
            server_script: "serve/server.py".to_string(),
            model_config: "strata.json".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "strata".to_string(),
        };
        assert_eq!(config.base_url(), "http://127.0.0.1:8080");
        assert_eq!(config.health_url(), "http://127.0.0.1:8080/health");
        assert_eq!(config.api_url(), "http://127.0.0.1:8080/v1/chat/completions");
    }
}
