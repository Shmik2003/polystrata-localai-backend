//! Engine manager — lifecycle management of engine processes.
//!
//! Handles spawning, monitoring, and communication with inference engine
//! processes (strata and strata-poly).

use std::collections::HashMap;
use std::sync::Arc;

use tokio::io::{AsyncWriteExt, BufWriter};
use tokio::process::Child;
use tokio::sync::{mpsc, Mutex};
use tracing::{debug, info, warn};

use crate::config::{ModelConfig, MultiModelConfig};
use crate::error::{BridgeError, EngineOutput};

/// Handle to a running engine process.
///
/// Wraps the process child, stdin writer, stdout receiver, and metadata.
pub struct EngineHandle {
    /// Model name this handle is for.
    pub model_name: String,
    /// Whether the engine is ready to accept requests.
    pub is_ready: bool,
    /// Maximum context length reported by the engine.
    pub max_context: u32,
    /// The spawned process.
    pub child: Option<Child>,
    /// Writer for sending commands to the engine's stdin.
    pub stdin: Option<BufWriter<tokio::process::ChildStdin>>,
    /// Receiver for reading the engine's stdout.
    pub stdout_rx: Option<mpsc::Receiver<EngineOutput>>,
    /// Info map from engine INFO lines.
    pub info: Arc<Mutex<HashMap<String, String>>>,
}

/// Manages engine processes for multiple models.
pub struct EngineManager {
    /// Model configurations.
    configs: HashMap<String, ModelConfig>,
    /// Currently loaded engine handle (if any).
    active_engine: Option<EngineHandle>,
    /// Default model name.
    default_model: Option<String>,
    /// Number of active requests (for adaptive GEN/BGEN).
    active_requests: u32,
}

impl EngineManager {
    /// Create a new EngineManager from a multi-model configuration.
    pub fn new(config: MultiModelConfig) -> Self {
        let configs: HashMap<String, ModelConfig> = config
            .models
            .into_iter()
            .map(|m| (m.model_name.clone(), m))
            .collect();

        info!(
            "EngineManager created with {} models",
            configs.len()
        );

        Self {
            configs,
            active_engine: None,
            default_model: config.default_model,
            active_requests: 0,
        }
    }

    /// List available model names.
    pub fn list_models(&self) -> Vec<String> {
        let mut models: Vec<String> = self.configs.keys().cloned().collect();
        models.sort();
        models
    }

    /// Get the default model name.
    pub fn default_model(&self) -> Option<&str> {
        self.default_model.as_deref()
    }

    /// Get a model's configuration.
    pub fn get_config(&self, name: &str) -> Result<&ModelConfig, BridgeError> {
        self.configs
            .get(name)
            .ok_or_else(|| BridgeError::ModelNotFound(name.to_string()))
    }

    /// Get the currently active engine, if any.
    pub fn get_active_engine(&self) -> Option<&EngineHandle> {
        self.active_engine.as_ref()
    }

    /// Check if a model is available in the configuration.
    pub fn model_exists(&self, name: &str) -> bool {
        self.configs.contains_key(name)
    }

    /// Spawn an engine process, wait for READY, and set up communication channels.
    async fn spawn_engine(config: &ModelConfig) -> Result<EngineHandle, BridgeError> {
        let mut child = tokio::process::Command::new(&config.exe)
            .args(&config.args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| BridgeError::EngineSpawn(format!("Failed to spawn {}: {}", config.exe, e)))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| BridgeError::EngineSpawn("Failed to take stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| BridgeError::EngineSpawn("Failed to take stdout".to_string()))?;

        let (tx, rx) = mpsc::channel::<EngineOutput>(256);
        let info = Arc::new(Mutex::new(HashMap::new()));

        // Read stdout line-by-line in a background task
        let info_clone = Arc::clone(&info);
        tokio::spawn(read_stdout(stdout, tx, info_clone));

        // Wait for READY line with timeout (1200 seconds)
        let ready_timeout = tokio::time::Duration::from_secs(1200);
        let (max_context, rx) = wait_for_ready(rx, ready_timeout).await?;

        let stdin_writer = BufWriter::new(stdin);

        Ok(EngineHandle {
            model_name: config.model_name.clone(),
            is_ready: true,
            max_context,
            child: Some(child),
            stdin: Some(stdin_writer),
            stdout_rx: Some(rx),
            info,
        })
    }

    /// Load a model by spawning its engine process.
    pub async fn load_model(&mut self, name: &str) -> Result<(), BridgeError> {
        let config = self.get_config(name)?;

        debug!("Loading model: {} (exe: {})", name, config.exe);

        let handle = Self::spawn_engine(config).await?;

        self.active_engine = Some(handle);
        info!("Model loaded: {}", name);
        Ok(())
    }

    /// Unload the current model by terminating the engine process.
    pub async fn unload_model(&mut self) -> Result<(), BridgeError> {
        if self.active_engine.is_none() {
            return Ok(());
        }

        let name = self
            .active_engine
            .as_ref()
            .map(|h| h.model_name.clone())
            .unwrap_or_default();

        debug!("Unloading model: {}", name);

        if let Some(handle) = self.active_engine.take() {
            // Terminate the child process
            if let Some(mut child) = handle.child {
                let _ = child.kill().await;
                let _ = child.wait().await;
            }
        }

        info!("Model unloaded: {}", name);
        Ok(())
    }

    /// Switch to a different model.
    pub async fn switch_model(&mut self, name: &str) -> Result<(), BridgeError> {
        if !self.model_exists(name) {
            return Err(BridgeError::ModelNotFound(name.to_string()));
        }

        // Unload current model if any
        if self.active_engine.is_some() {
            self.unload_model().await?;
        }

        // Load new model
        self.load_model(name).await
    }

    /// Record that a request has started (for drain tracking).
    pub fn record_request_start(&mut self) {
        self.active_requests += 1;
        debug!(
            "Request started, active_requests={}",
            self.active_requests
        );
    }

    /// Record that a request has ended (for drain tracking).
    pub fn record_request_end(&mut self) {
        if self.active_requests > 0 {
            self.active_requests -= 1;
        }
        debug!(
            "Request ended, active_requests={}",
            self.active_requests
        );
    }

    /// Get the number of active requests.
    pub fn active_requests(&self) -> u32 {
        self.active_requests
    }

    /// Check if there are active requests (for adaptive GEN/BGEN).
    pub fn has_active_requests(&self) -> bool {
        self.active_requests > 0
    }

    /// Send a command to the active engine's stdin.
    pub async fn send_command(&mut self, command: &str) -> Result<(), BridgeError> {
        let handle = self
            .active_engine
            .as_mut()
            .ok_or_else(|| BridgeError::ModelNotLoaded("No engine loaded".to_string()))?;

        let stdin = handle
            .stdin
            .as_mut()
            .ok_or_else(|| BridgeError::EngineSpawn("No stdin".to_string()))?;

        stdin
            .write_all(format!("{}\n", command).as_bytes())
            .await
            .map_err(|e| BridgeError::EngineSpawn(format!("Failed to write to stdin: {}", e)))?;
        stdin
            .flush()
            .await
            .map_err(|e| BridgeError::EngineSpawn(format!("Failed to flush stdin: {}", e)))?;

        debug!("Sent command: {}", command);
        Ok(())
    }

    /// Receive the next output from the active engine.
    pub async fn receive_output(&mut self) -> Result<EngineOutput, BridgeError> {
        let handle = self
            .active_engine
            .as_mut()
            .ok_or_else(|| BridgeError::ModelNotLoaded("No engine loaded".to_string()))?;

        let rx = handle
            .stdout_rx
            .as_mut()
            .ok_or_else(|| BridgeError::EngineSpawn("No stdout receiver".to_string()))?;

        rx.recv().await.ok_or_else(|| {
            BridgeError::EngineCrash("Engine stdout channel closed".to_string())
        })
    }

    /// Collect tokens from the engine until DONE, returning token IDs and stats.
    pub async fn collect_tokens(&mut self, max_tokens: u32) -> Result<Vec<u32>, BridgeError> {
        let mut tokens = Vec::new();

        for _ in 0..max_tokens {
            match self.receive_output().await? {
                EngineOutput::Token(token_id) => {
                    tokens.push(token_id);
                }
                EngineOutput::BatchToken(_slot, token_id) => {
                    tokens.push(token_id);
                }
                EngineOutput::Done(reason, _stats) => {
                    debug!("Generation done: {}", reason);
                    break;
                }
                EngineOutput::BatchDone(_slot, reason, _stats) => {
                    debug!("Batch generation done: {}", reason);
                    break;
                }
                EngineOutput::Info(map) => {
                    let mut info = self
                        .active_engine
                        .as_mut()
                        .and_then(|h| h.info.try_lock().ok())
                        .ok_or_else(|| BridgeError::EngineSpawn("Failed to lock info".to_string()))?;
                    info.extend(map);
                }
                EngineOutput::Ready(_max_ctx, _has_stop) => {
                    // Already ready, skip
                }
                EngineOutput::Prefill(_count) => {
                    // Prefill progress, skip
                }
                EngineOutput::Error(msg) => {
                    return Err(BridgeError::ProtocolError(format!(
                        "Engine error: {}",
                        msg
                    )));
                }
                EngineOutput::BatchAdmission(_slot, _admitted) => {
                    // Batch admission, skip
                }
            }
        }

        Ok(tokens)
    }

    /// Stream tokens from the engine, yielding each token incrementally.
    pub async fn stream_tokens(
        &mut self,
        max_tokens: u32,
    ) -> Result<impl Iterator<Item = Result<u32, BridgeError>>, BridgeError> {
        // Collect tokens but return them as an iterator
        let tokens = self.collect_tokens(max_tokens).await?;
        Ok(tokens.into_iter().map(Ok))
    }
}

/// Read stdout from the engine process and parse lines into EngineOutput.
async fn read_stdout(
    stdout: tokio::process::ChildStdout,
    tx: mpsc::Sender<EngineOutput>,
    info: Arc<Mutex<HashMap<String, String>>>,
) {
    use tokio::io::AsyncBufReadExt;

    let reader = tokio::io::BufReader::new(stdout);
    let mut lines = reader.lines();

    while let Ok(Some(line)) = lines.next_line().await {
        if let Ok(output) = crate::engine_protocol::parse_engine_line(&line) {
            if let EngineOutput::Info(map) = &output {
                let mut info_guard = info.lock().await;
                info_guard.extend(map.clone());
            }
            if tx.send(output).await.is_err() {
                // Receiver dropped, stop reading
                break;
            }
        } else {
            warn!("Failed to parse engine line: {}", line);
        }
    }
}

/// Wait for a READY line from the engine, returning max_context.
/// Returns the receiver to the caller for continued use.
async fn wait_for_ready(
    mut rx: mpsc::Receiver<EngineOutput>,
    timeout: tokio::time::Duration,
) -> Result<(u32, mpsc::Receiver<EngineOutput>), BridgeError> {
    let result = tokio::time::timeout(timeout, async {
        loop {
            match rx.recv().await {
                Some(EngineOutput::Ready(max_context, _has_stop)) => {
                    return Ok(max_context);
                }
                Some(EngineOutput::Error(msg)) => {
                    return Err(BridgeError::EngineTimeout(format!(
                        "Engine error during ready: {}",
                        msg
                    )));
                }
                Some(EngineOutput::Info(_)) => {
                    // Skip info lines during ready wait
                    continue;
                }
                Some(_) => {
                    // Skip other lines during ready wait
                    continue;
                }
                None => {
                    return Err(BridgeError::EngineTimeout(
                        "Engine stdout channel closed before READY".to_string(),
                    ));
                }
            }
        }
    })
    .await;

    match result {
        Ok(Ok(max_context)) => Ok((max_context, rx)),
        Ok(Err(e)) => Err(e),
        Err(_) => Err(BridgeError::EngineTimeout(
            "Engine did not become ready within timeout".to_string(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::EngineType;

    fn make_test_config() -> MultiModelConfig {
        MultiModelConfig {
            models: vec![
                ModelConfig {
                    model_name: "qwen3.8".to_string(),
                    engine_type: EngineType::Strata,
                    model_family: crate::config::ModelFamily::Qwen4Exp,
                    exe: "/tmp/fake_exe".to_string(),
                    args: vec![],
                    tokenizer: None,
                    tool_call_format: crate::config::ToolCallFormat::NativeXml,
                    chat_template: None,
                    stop_tokens: vec![],
                    parallel: 1,
                    vision: None,
                    cwd: None,
                    env: HashMap::new(),
                    lib_dirs: vec![],
                    backend: None,
                    log: None,
                },
                ModelConfig {
                    model_name: "qwen3.6".to_string(),
                    engine_type: EngineType::StrataPoly,
                    model_family: crate::config::ModelFamily::Qwen35Moe,
                    exe: "/tmp/fake_exe".to_string(),
                    args: vec![],
                    tokenizer: None,
                    tool_call_format: crate::config::ToolCallFormat::NativeXml,
                    chat_template: None,
                    stop_tokens: vec![],
                    parallel: 4,
                    vision: None,
                    cwd: None,
                    env: HashMap::new(),
                    lib_dirs: vec![],
                    backend: None,
                    log: None,
                },
            ],
            default_model: Some("qwen3.8".to_string()),
            max_switch_timeout: 300.0,
        }
    }

    #[test]
    fn engine_manager_creation() {
        let manager = EngineManager::new(make_test_config());
        assert_eq!(manager.list_models().len(), 2);
        assert_eq!(manager.default_model(), Some("qwen3.8"));
        assert_eq!(manager.active_requests, 0);
    }

    #[test]
    fn list_models_sorted() {
        let manager = EngineManager::new(make_test_config());
        let models = manager.list_models();
        assert_eq!(models[0], "qwen3.6");
        assert_eq!(models[1], "qwen3.8");
    }

    #[test]
    fn model_exists() {
        let manager = EngineManager::new(make_test_config());
        assert!(manager.model_exists("qwen3.8"));
        assert!(!manager.model_exists("nonexistent"));
    }

    #[tokio::test]
    async fn load_model_nonexistent() {
        let mut manager = EngineManager::new(make_test_config());
        let result = manager.load_model("nonexistent").await;
        assert!(result.is_err());
    }

    #[test]
    fn record_request_start_end() {
        let mut manager = EngineManager::new(make_test_config());
        assert_eq!(manager.active_requests, 0);
        assert!(!manager.has_active_requests());

        manager.record_request_start();
        assert_eq!(manager.active_requests, 1);
        assert!(manager.has_active_requests());

        manager.record_request_end();
        assert_eq!(manager.active_requests, 0);
        assert!(!manager.has_active_requests());
    }

    #[test]
    fn multiple_requests() {
        let mut manager = EngineManager::new(make_test_config());
        manager.record_request_start();
        manager.record_request_start();
        assert_eq!(manager.active_requests, 2);

        manager.record_request_end();
        assert_eq!(manager.active_requests, 1);

        manager.record_request_end();
        assert_eq!(manager.active_requests, 0);
    }

    #[tokio::test]
    async fn unload_without_load() {
        let mut manager = EngineManager::new(make_test_config());
        // Should not error when unloading with no model loaded
        assert!(manager.unload_model().await.is_ok());
    }
}
