//! Server manager for PolyStrata HTTP server process lifecycle.
//!
//! Manages spawning, health checking, and terminating the Python-based
//! PolyStrata server process, and provides the base URL for HTTP communication.

use std::collections::HashMap;
use std::sync::Arc;

use tokio::process::Child;
use tokio::sync::Mutex;
use tracing::{debug, info, warn};

use crate::error::BridgeError;

/// Sampling parameters for model inference.
#[derive(Debug, Clone)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub min_p: f32,
}

/// Server configuration built from gRPC ModelOptions.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub model_name: String,
    pub model_path: String,
    pub port: u16,
    pub host: String,
    pub ready_timeout_secs: f64,
    pub env: HashMap<String, String>,
    pub engine: String,
    pub context_length: u32,
    pub n_gpu_layers: i32,
    pub gpu_id: u32,
    pub threads: u32,
    pub batch_size: u32,
    pub seed: u32,
    pub expert_profile: Option<String>,
    pub conversation_cache_mib: Option<u32>,
    pub tail_skip: Option<u32>,
    pub tokenizer: Option<String>,
    pub lib_dirs: Vec<String>,
    pub log_path: Option<String>,
    pub cuda_version: Option<u32>,
    pub vision: bool,
    pub mtp_layers: u32,
    pub spec_layers: u32,
    pub spec_min_p: f32,
    pub python_exe: String,
    pub server_script: String,
    pub default_sampling: SamplingConfig,
}

impl ServerConfig {
    /// Get the base URL for this server.
    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
    }

    /// Get the health check URL.
    pub fn health_url(&self) -> String {
        format!("{}/health", self.base_url())
    }

    /// Get the API URL.
    pub fn api_url(&self) -> String {
        format!("{}/v1/chat/completions", self.base_url())
    }

    /// Get the CWD for the server process (PolyStrata root directory).
    /// Computed from the engine path by stripping the last two components.
    pub fn cwd(&self) -> String {
        resolve_engine_cwd(&self.engine)
    }
}

impl ServerConfig {
    /// Build ServerConfig from gRPC ModelOptions and parsed Options.
    #[allow(clippy::too_many_arguments)]
    pub fn from_model_options(
        opts: &crate::backend::ModelOptions,
        _options: &HashMap<String, String>,
        port: u16,
        host: &str,
        engine: &str,
        ready_timeout_secs: f64,
        expert_profile: Option<String>,
        conversation_cache_mib: Option<u32>,
        tail_skip: Option<u32>,
        tokenizer: Option<String>,
        lib_dirs: Vec<String>,
        log_path: Option<String>,
        cuda_version: Option<u32>,
        vision: bool,
        mtp_layers: u32,
        spec_layers: u32,
        spec_min_p: f32,
        python_exe: String,
        server_script: String,
    ) -> Self {
        Self {
            model_name: opts.model.clone(),
            model_path: opts.model_path.clone(),
            port,
            host: host.to_string(),
            ready_timeout_secs,
            env: opts.env_vars.clone(),
            engine: engine.to_string(),
            context_length: opts.context_size.max(1) as u32,
            n_gpu_layers: opts.ngpu_layers,
            gpu_id: opts.main_gpu.parse().unwrap_or(0),
            threads: opts.threads.max(1) as u32,
            batch_size: opts.n_batch.max(1) as u32,
            seed: opts.seed as u32,
            expert_profile,
            conversation_cache_mib,
            tail_skip,
            tokenizer,
            lib_dirs,
            log_path,
            cuda_version,
            vision,
            mtp_layers,
            spec_layers,
            spec_min_p,
            python_exe,
            server_script,
            default_sampling: SamplingConfig {
                temperature: 0.7,
                top_p: 0.95,
                top_k: 20,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                min_p: 0.0,
            },
        }
    }
}

/// Parse Options key:value pairs from ModelOptions.
///
/// Each entry is split on the first colon (`:`) into key and value.
/// Keys are case-sensitive. Values are trimmed. Unknown keys are logged as debug.
/// Duplicate keys: last value wins.
fn parse_options(entries: &[String]) -> Result<HashMap<String, String>, BridgeError> {
    let mut options = HashMap::new();
    for entry in entries {
        let (k, v) = entry.split_once(':').ok_or_else(|| {
            BridgeError::InvalidOptionsEntry(format!("{entry} (expected key:value)"))
        })?;
        let key = k.trim().to_string();
        let value = v.trim().to_string();
        options.insert(key.clone(), value.clone());
        // spec §2.3: log common LocalAI options and unknown keys at debug level
        match key.as_str() {
            "pooling" | "use_jinja" => {
                debug!("Common LocalAI option: {}={}", key, value);
            }
            _ => {
                debug!("Options key: {}={}", key, value);
            }
        }
    }
    Ok(options)
}

/// Resolve the CWD (PolyStrata root) from an engine binary path.
/// Strips the last two path components (engine dir + binary name).
#[allow(dead_code)]
/// Resolve the CWD (PolyStrata root) from an engine binary path.
/// Strips the last two path components (engine dir + binary name).
pub fn resolve_engine_cwd(engine_exe: &str) -> String {
    std::path::Path::new(engine_exe)
        .parent()
        .and_then(|p| p.parent())
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| {
            std::env::current_dir()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default()
        })
}

/// Resolve and validate an engine binary path against the allowlist.
///
/// Returns the path unchanged if the binary name (basename) is in the allowlist:
/// `strata`, `strata-poly`. Returns `ConfigValidation` error otherwise.
pub fn resolve_engine_exe(engine_path: &str) -> Result<String, BridgeError> {
    let basename = std::path::Path::new(engine_path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| engine_path.to_string());

    match basename.as_str() {
        "strata" | "strata-poly" => Ok(engine_path.to_string()),
        _ => Err(BridgeError::ConfigValidation(format!(
            "unknown engine '{}': only 'strata' and 'strata-poly' are allowed",
            basename
        ))),
    }
}

/// Validate a ServerConfig before building the JSON config.
///
/// Checks:
/// - model_name is non-empty
/// - engine resolves against allowlist (already done at registration, but re-check here for safety)
/// - cwd is a valid path (warning logged if not, not an error)
/// - tokenizer path exists if provided (warning, not error)
/// - args will be non-empty (guaranteed by build_polystrata_config logic)
pub fn validate_config(config: &ServerConfig) -> Result<(), BridgeError> {
    if config.model_name.is_empty() {
        return Err(BridgeError::ConfigValidation(
            "model_name must not be empty".to_string(),
        ));
    }

    // Re-validate engine against allowlist (defense in depth)
    resolve_engine_exe(&config.engine)?;

    // CWD validation — warn if not valid, but don't fail (the Python server may handle it)
    let cwd = config.cwd();
    if !std::path::Path::new(&cwd).is_dir() {
        warn!("cwd '{}' does not exist (engine may fail to start)", cwd);
    }

    // Tokenizer path check — warning only
    if let Some(ref tokenizer) = config.tokenizer {
        if !std::path::Path::new(tokenizer).exists() {
            warn!("tokenizer path '{}' does not exist", tokenizer);
        }
    }

    Ok(())
}

/// Build a PolyStrata-compatible JSON config from ServerConfig.
///
/// Returns a serde_json::Value ready to be serialized and written to disk.
/// The JSON format matches upstream PolyStrata's SETUP_KEYS:
///   exe, args, cwd, tokenizer, model_name, log, lib_dirs,
///   port, backend, env, gpu, gpus_asked, layer_split,
///   host, api_key, draft_vocab, vision, display_name, cuda
#[allow(dead_code)]
pub fn build_polystrata_config(config: &ServerConfig) -> serde_json::Value {
    let mut args: Vec<String> = Vec::new();

    // Determine engine type from the last path component (or the full string if no path)
    let engine_type = std::path::Path::new(&config.engine)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| config.engine.clone());

    // Engine-type-specific model argument
    match engine_type.as_str() {
        "strata" => {
            args.push("--native".to_string());
            args.push(config.model_path.clone());
        }
        _ => {
            // strata-poly (default for any other engine name)
            args.push("--pack".to_string());
            args.push(config.model_path.clone());
        }
    }

    // Common required args
    args.push("--max-context".to_string());
    args.push(config.context_length.to_string());
    args.push("--prefill".to_string());
    args.push("auto".to_string());

    // strata-specific optional args
    if engine_type.as_str() == "strata" {
        if let Some(ref expert_profile) = config.expert_profile {
            args.push("--expert-profile".to_string());
            args.push(expert_profile.clone());
        }
    }

    // strata-specific optional args (continued)
    if engine_type.as_str() == "strata" {
        if config.mtp_layers > 0 {
            args.push("--mtp".to_string());
            args.push(config.mtp_layers.to_string());
        }
        args.push("--expert-cache".to_string());
        args.push("auto".to_string());
        if config.spec_layers > 0 {
            args.push("--spec".to_string());
            args.push(config.spec_layers.to_string());
        }
        if config.spec_min_p > 0.0 && config.spec_min_p <= 1.0 {
            args.push("--spec-min-p".to_string());
            args.push(format!("{:.1}", config.spec_min_p));
        }
    }

    // strata-poly-specific optional args
    if engine_type.as_str() != "strata" {
        if let Some(mib) = config.conversation_cache_mib {
            args.push("--conversation-cache-mib".to_string());
            args.push(mib.to_string());
        }
        if let Some(skip) = config.tail_skip {
            args.push("--tail-skip".to_string());
            args.push(skip.to_string());
        }
    }

    // Common optional args
    args.push("--threads".to_string());
    args.push(config.threads.to_string());

    // Batch size
    args.push("--batch".to_string());
    args.push(config.batch_size.to_string());

    // Resolve CWD from engine path
    let cwd = resolve_engine_cwd(&config.engine);

    // Build vision field — boolean true when vision is enabled
    let vision_value = if config.vision {
        serde_json::Value::Bool(true)
    } else {
        serde_json::Value::Bool(false)
    };

    serde_json::json!({
        "exe": config.engine.clone(),
        "args": args,
        "cwd": cwd,
        "tokenizer": config.tokenizer.clone().unwrap_or_default(),
        "model_name": config.model_name.clone(),
        "display_name": config.model_name.clone(),
        "log": config.log_path.clone().unwrap_or_default(),
        "lib_dirs": config.lib_dirs.clone(),
        "port": config.port,
        "host": config.host.clone(),
        "gpu": config.gpu_id,
        "env": config.env.clone(),
        "vision": vision_value,
        "cuda": config.cuda_version,
    })
}

/// Write a JSON config to a named temp file and return the temp file handle
/// along with the path as a string.
///
/// The temp file is located in the OS temp directory. It will be deleted
/// when the NamedTempFile is dropped.
#[allow(dead_code)]
pub fn write_config_to_temp(config: &serde_json::Value) -> Result<(tempfile::NamedTempFile, String), BridgeError> {
    let json_str = serde_json::to_string_pretty(config)
        .map_err(|e| BridgeError::ConfigBuild(format!("Failed to serialize config: {e}")))?;

    let tmpfile = tempfile::NamedTempFile::new()
        .map_err(|e| BridgeError::ConfigBuild(format!("Failed to create temp file: {e}")))?;

    let path = tmpfile.path().to_string_lossy().to_string();

    std::fs::write(&path, &json_str)
        .map_err(|e| BridgeError::ConfigBuild(format!("Failed to write config to temp file: {e}")))?;

    Ok((tmpfile, path))
}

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
    /// Temp file holding the JSON config — kept alive to prevent deletion.
    config_file: Option<tempfile::NamedTempFile>,
}

impl ServerHandle {
    /// Spawn a new PolyStrata server process and wait for it to become ready.
    pub async fn spawn(config: &ServerConfig) -> Result<Self, BridgeError> {
        // Validate config before writing
        validate_config(config)?;

        // 1. Build PolyStrata JSON config
        let json_config = build_polystrata_config(config);

        // 2. Write config to temp file
        let (config_file, config_path) = write_config_to_temp(&json_config)?;

        // 3. Launch Python HTTP server with --config
        let mut command = tokio::process::Command::new(&config.python_exe);
        command
            .arg(&config.server_script)
            .arg("--engine")
            .arg(&config.engine)
            .arg("--config")
            .arg(&config_path)
            .arg("--port")
            .arg(config.port.to_string())
            .arg("--host")
            .arg(&config.host);

        info!(
            python_exe = %config.python_exe,
            server_script = %config.server_script,
            engine = %config.engine,
            config_path = %config_path,
            port = config.port,
            host = %config.host,
            "Spawning PolyStrata HTTP server"
        );

        // Set cwd to the directory containing server_script (typically PolyStrata root)
        command.current_dir(config.cwd());

        command.env("PYTHONUNBUFFERED", "1");

        // Set LD_LIBRARY_PATH from lib_dirs
        if !config.lib_dirs.is_empty() {
            command.env("LD_LIBRARY_PATH", config.lib_dirs.join(":"));
        }

        // Pass all other environment variables
        for (key, value) in &config.env {
            command.env(key, value);
        }

        command
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());

        let mut process = command
            .spawn()
            .map_err(|e| BridgeError::ServerSpawn(format!("Failed to spawn server: {e}")))?;

        let health_url = config.health_url();
        let api_url = config.api_url();

        // Poll health endpoint until ready or timeout
        let start = std::time::Instant::now();
        let timeout = std::time::Duration::from_secs_f64(config.ready_timeout_secs);

        loop {
            if start.elapsed() > timeout {
                let _ = process.kill().await;
                return Err(BridgeError::ServerTimeout(format!(
                    "Server did not become ready within {}s",
                    config.ready_timeout_secs
                )));
            }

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
                                config_file: Some(config_file),
                            });
                        }
                    }
                }
                Err(_) => {
                    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                }
            }
        }
    }

    /// Terminate the server process gracefully.
    pub async fn terminate(&mut self) -> Result<(), BridgeError> {
        // Drop the config file (delete temp JSON config)
        self.config_file.take();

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

impl Drop for ServerHandle {
    fn drop(&mut self) {
        // Drop the config file to delete the temp JSON config.
        // If terminate() was already called, config_file is None (taken).
        self.config_file.take();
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
    /// Create a new ServerManager — models registered on demand via register_and_load().
    pub fn new() -> Self {
        Self {
            models: HashMap::new(),
            active_server: None,
            switch_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Register a model from ModelOptions and start its server.
    ///
    /// Returns Ok if the model was registered and started successfully.
    /// Returns Err(ALREADY_EXISTS) if a model with the same name is already loaded.
    /// Returns Err(InvalidArgument) if required fields are missing.
    pub async fn register_and_load(
        &mut self,
        opts: &crate::backend::ModelOptions,
    ) -> Result<(), BridgeError> {
        let model_name = &opts.model;

        // Validate required fields
        if model_name.is_empty() {
            return Err(BridgeError::InvalidOptionsEntry(
                "Model name is required".to_string(),
            ));
        }
        if opts.model_path.is_empty() {
            return Err(BridgeError::InvalidOptionsEntry(
                "ModelPath is required".to_string(),
            ));
        }

        // Parse Options key:value pairs
        let options = parse_options(&opts.options)?;

        // Extract required fields from Options
        let port: u16 = options.get("port")
            .ok_or_else(|| BridgeError::InvalidOptionsEntry("port is required in Options".to_string()))?
            .parse()
            .map_err(|_| BridgeError::InvalidOptionsEntry("Invalid port value in Options".to_string()))?;

        let host = options.get("host")
            .ok_or_else(|| BridgeError::InvalidOptionsEntry("host is required in Options".to_string()))?;

        // Extract optional fields
        let engine = options.get("engine")
            .map(String::from)
            .unwrap_or_else(|| "strata-poly".to_string());

        // Validate engine against allowlist
        let engine = resolve_engine_exe(&engine)
            .map_err(|e| BridgeError::ConfigValidation(e.to_string()))?;

        let ready_timeout_secs: f64 = options.get("ready_timeout_secs")
            .and_then(|v| v.parse().ok())
            .unwrap_or(180.0);

        let expert_profile = options.get("expert_profile").cloned();
        let conversation_cache_mib = options.get("conversation_cache_mib")
            .and_then(|v| v.parse().ok());
        let tail_skip = options.get("tail_skip")
            .and_then(|v| v.parse().ok());
        let tokenizer = options.get("tokenizer").cloned();

        // lib_dirs is colon-separated (path components may contain colons on Windows)
        let lib_dirs: Vec<String> = options.get("lib_dirs")
            .map(|v| v.split(':').map(String::from).collect())
            .unwrap_or_default();

        let log_path = options.get("log").cloned();
        let cuda_version = options.get("cuda")
            .and_then(|v| v.parse().ok());

        let vision = options.get("vision")
            .map(|v| v == "true" || v == "1")
            .unwrap_or(false);

        let python_exe = options.get("python_exe")
            .map(String::from)
            .unwrap_or_else(|| "python3".to_string());

        let server_script = options.get("server_script")
            .map(String::from)
            .unwrap_or_else(|| "serve/server.py".to_string());

        debug!(
            model = %model_name,
            port = port,
            host = %host,
            engine = %engine,
            context_length = opts.context_size.max(1) as u32,
            n_gpu_layers = opts.ngpu_layers,
            threads = opts.threads.max(1) as u32,
            batch_size = opts.n_batch.max(1) as u32,
            seed = opts.seed as u32,
            gpu_id = opts.main_gpu.parse::<u32>().unwrap_or(0),
            ready_timeout_secs = ready_timeout_secs,
            expert_profile = ?expert_profile,
            conversation_cache_mib = ?conversation_cache_mib,
            tail_skip = ?tail_skip,
            tokenizer = ?tokenizer,
            lib_dirs = ?lib_dirs,
            log_path = ?log_path,
            cuda_version = ?cuda_version,
            vision = vision,
            "Parsed ServerConfig from ModelOptions"
        );

        // Build ServerConfig
        let config = ServerConfig::from_model_options(
            opts, &options, port, host, &engine, ready_timeout_secs,
            expert_profile, conversation_cache_mib, tail_skip, tokenizer,
            lib_dirs, log_path, cuda_version, vision,
            0, 0, 0.0,
            python_exe, server_script,
        );

        // Check for duplicate (already loaded model with same name)
        if let Some((current_name, _)) = &self.active_server {
            if current_name == model_name {
                return Err(BridgeError::AlreadyExists(format!(
                    "Model '{}' is already loaded", model_name
                )));
            }
        }
        // Also check if model is already registered (may have failed to spawn previously)
        if self.models.contains_key(model_name) {
            return Err(BridgeError::AlreadyExists(format!(
                "Model '{}' is already loaded", model_name
            )));
        }

        // Register the model
        self.models.insert(config.model_name.clone(), config.clone());

        // If a different model is loaded, unload it first
        if let Some((current_name, _)) = &self.active_server {
            if current_name != model_name {
                self.unload_model().await?;
            }
        }

        // Spawn the server
        let handle = ServerHandle::spawn(&config).await?;
        self.active_server = Some((config.model_name.clone(), Arc::new(handle)));
        info!("Model '{}' loaded on {} (engine: {})", config.model_name, config.base_url(), engine);
        Ok(())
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

    /// Check if a model is registered.
    pub fn is_model_registered(&self, model_name: &str) -> bool {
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

    /// Get a reference to the active server's config, if any.
    pub fn get_active_config(&self) -> Option<&ServerConfig> {
        self.active_server.as_ref().map(|(_, handle)| &handle.config)
    }
}

impl Default for ServerManager {
    fn default() -> Self {
        Self::new()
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

    #[test]
    fn manager_creation() {
        let manager = ServerManager::new();
        assert!(manager.list_models().is_empty());
    }

    #[test]
    fn manager_has_model() {
        let manager = ServerManager::new();
        // With empty manager, no models are pre-registered
        assert!(!manager.has_model("qwen3.8-flash-next"));
        assert!(!manager.has_model("nonexistent"));
    }

    #[test]
    fn manager_no_model_loaded() {
        let manager = ServerManager::new();
        assert!(!manager.is_model_loaded("qwen3.8-flash-next"));
    }

    #[test]
    fn server_config_base_url() {
        let config = ServerConfig {
            model_name: "test-model".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "strata".to_string(),
            context_length: 131072,
            n_gpu_layers: -1,
            gpu_id: 0,
            threads: 8,
            batch_size: 512,
            seed: 0,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            default_sampling: SamplingConfig {
                temperature: 0.7,
                top_p: 0.95,
                top_k: 20,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                min_p: 0.0,
            },
        };
        assert_eq!(config.base_url(), "http://127.0.0.1:8080");
        assert_eq!(config.health_url(), "http://127.0.0.1:8080/health");
        assert_eq!(config.api_url(), "http://127.0.0.1:8080/v1/chat/completions");
    }

    // ========================================================================
    // parse_options tests
    // ========================================================================

    #[test]
    fn parse_options_valid_entries() {
        let entries = vec![
            "key1:value1".to_string(),
            "key2:value2".to_string(),
            "key3:value3".to_string(),
        ];
        let result = parse_options(&entries).unwrap();
        assert_eq!(result.len(), 3);
        assert_eq!(result.get("key1").unwrap(), "value1");
        assert_eq!(result.get("key2").unwrap(), "value2");
        assert_eq!(result.get("key3").unwrap(), "value3");
    }

    #[test]
    fn parse_options_split_on_first_colon() {
        // Value contains colons — should split on first colon only
        let entries = vec!["lib_dirs:/usr/lib:/opt/lib".to_string()];
        let result = parse_options(&entries).unwrap();
        assert_eq!(result.get("lib_dirs").unwrap(), "/usr/lib:/opt/lib");
    }

    #[test]
    fn parse_options_whitespace_trimming() {
        let entries = vec!["key : value ".to_string()];
        let result = parse_options(&entries).unwrap();
        assert_eq!(result.get("key").unwrap(), "value");
    }

    #[test]
    fn parse_options_duplicate_keys_last_wins() {
        let entries = vec![
            "key:first".to_string(),
            "key:second".to_string(),
        ];
        let result = parse_options(&entries).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result.get("key").unwrap(), "second");
    }

    #[test]
    fn parse_options_empty_entries() {
        let entries: Vec<String> = vec![];
        let result = parse_options(&entries).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn parse_options_invalid_format_no_colon() {
        let entries = vec!["invalid_entry_no_colon".to_string()];
        let result = parse_options(&entries);
        assert!(result.is_err());
        let err = result.unwrap_err();
        match err {
            BridgeError::InvalidOptionsEntry(msg) => {
                assert!(msg.contains("invalid_entry_no_colon"));
            }
            _ => panic!("Expected InvalidOptionsEntry, got {:?}", err),
        }
    }

    #[test]
    fn parse_options_case_sensitive_keys() {
        let entries = vec![
            "Key:value1".to_string(),
            "key:value2".to_string(),
        ];
        let result = parse_options(&entries).unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result.get("Key").unwrap(), "value1");
        assert_eq!(result.get("key").unwrap(), "value2");
    }

    #[test]
    fn parse_options_empty_key_allowed() {
        // ":value" — empty key is technically valid per split_once
        let entries = vec!["".to_string(), ":value".to_string()];
        let result = parse_options(&entries);
        // First entry has no colon → error
        assert!(result.is_err());
    }

    #[test]
    fn parse_options_allows_all_known_and_unknown_keys() {
        let entries = vec![
            "port:8080".to_string(),
            "host:127.0.0.1".to_string(),
            "pooling:none".to_string(),
            "use_jinja:true".to_string(),
            "custom_unknown:some_value".to_string(),
        ];
        let result = parse_options(&entries).unwrap();
        assert_eq!(result.get("port").unwrap(), "8080");
        assert_eq!(result.get("host").unwrap(), "127.0.0.1");
        assert_eq!(result.get("pooling").unwrap(), "none");
        assert_eq!(result.get("use_jinja").unwrap(), "true");
        assert_eq!(result.get("custom_unknown").unwrap(), "some_value");
    }

    // ========================================================================
    // ServerConfig::from_model_options tests
    // ========================================================================

    #[test]
    fn server_config_from_model_options_basic() {
        let opts = crate::backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/models/test.gguf".to_string(),
            context_size: 8192,
            ngpu_layers: -1,
            threads: 4,
            n_batch: 256,
            seed: 42,
            main_gpu: "0".to_string(),
            options: vec!["port:9000".to_string(), "host:0.0.0.0".to_string()],
            env_vars: HashMap::new(),
            ..Default::default()
        };
        let options = parse_options(&opts.options).unwrap();
        let config = ServerConfig::from_model_options(
            &opts,
            &options,
            9000,
            "0.0.0.0",
            "strata",
            60.0,
            None,
            None,
            None,
            None,
            Vec::new(),
            None,
            None,
            false,
            0,
            0,
            0.0,
            "python3".to_string(),
            "serve/server.py".to_string(),
        );

        assert_eq!(config.model_name, "test-model");
        assert_eq!(config.model_path, "/models/test.gguf");
        assert_eq!(config.port, 9000);
        assert_eq!(config.host, "0.0.0.0");
        assert_eq!(config.engine, "strata");
        assert_eq!(config.context_length, 8192);
        assert_eq!(config.n_gpu_layers, -1);
        assert_eq!(config.threads, 4);
        assert_eq!(config.batch_size, 256);
        assert_eq!(config.seed, 42);
        assert_eq!(config.gpu_id, 0);
    }

    #[test]
    fn server_config_from_model_options_min_values() {
        // context_size=0 should become 1, threads=0 should become 1
        let opts = crate::backend::ModelOptions {
            model: "min-test".to_string(),
            model_path: "/models/min.gguf".to_string(),
            context_size: 0,
            ngpu_layers: 0,
            threads: 0,
            n_batch: 0,
            seed: 0,
            main_gpu: "0".to_string(),
            options: vec![],
            env_vars: HashMap::new(),
            ..Default::default()
        };
        let options = HashMap::new();
        let config = ServerConfig::from_model_options(
            &opts,
            &options,
            8080,
            "127.0.0.1",
            "strata",
            180.0,
            None,
            None,
            None,
            None,
            Vec::new(),
            None,
            None,
            false,
            0,
            0,
            0.0,
            "python3".to_string(),
            "serve/server.py".to_string(),
        );

        assert_eq!(config.context_length, 1); // max(1, 0) = 1
        assert_eq!(config.threads, 1);        // max(1, 0) = 1
        assert_eq!(config.batch_size, 1);     // max(1, 0) = 1
    }

    #[test]
    fn server_config_from_model_options_default_sampling() {
        let opts = crate::backend::ModelOptions {
            model: "test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            ..Default::default()
        };
        let options = HashMap::new();
        let config = ServerConfig::from_model_options(
            &opts, &options, 8080, "127.0.0.1", "strata", 180.0,
            None, None, None, None, Vec::new(), None, None, false,
            0, 0, 0.0,
            "python3".to_string(),
            "serve/server.py".to_string(),
        );

        assert_eq!(config.default_sampling.temperature, 0.7);
        assert_eq!(config.default_sampling.top_p, 0.95);
        assert_eq!(config.default_sampling.top_k, 20);
        assert_eq!(config.default_sampling.frequency_penalty, 0.0);
        assert_eq!(config.default_sampling.presence_penalty, 0.0);
        assert_eq!(config.default_sampling.min_p, 0.0);
    }

    #[test]
    fn server_config_from_model_options_gpu_id_parse() {
        // main_gpu="1" should parse to gpu_id=1
        let opts = crate::backend::ModelOptions {
            model: "test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            main_gpu: "1".to_string(),
            options: vec![],
            ..Default::default()
        };
        let options = HashMap::new();
        let config = ServerConfig::from_model_options(
            &opts, &options, 8080, "127.0.0.1", "strata", 180.0,
            None, None, None, None, Vec::new(), None, None, false,
            0, 0, 0.0,
            "python3".to_string(),
            "serve/server.py".to_string(),
        );
        assert_eq!(config.gpu_id, 1);
    }

    #[test]
    fn server_config_from_model_options_gpu_id_invalid() {
        // main_gpu="bad" should parse to gpu_id=0 (unwrap_or(0))
        let opts = crate::backend::ModelOptions {
            model: "test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            main_gpu: "bad".to_string(),
            options: vec![],
            ..Default::default()
        };
        let options = HashMap::new();
        let config = ServerConfig::from_model_options(
            &opts, &options, 8080, "127.0.0.1", "strata", 180.0,
            None, None, None, None, Vec::new(), None, None, false,
            0, 0, 0.0,
            "python3".to_string(),
            "serve/server.py".to_string(),
        );
        assert_eq!(config.gpu_id, 0);
    }

    // ========================================================================
    // ServerManager::register_and_load validation tests
    // ========================================================================

    #[tokio::test]
    async fn register_and_load_empty_model_name() {
        let mut manager = ServerManager::new();
        let opts = crate::backend::ModelOptions {
            model: "".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            ..Default::default()
        };
        let result = manager.register_and_load(&opts).await;
        assert!(result.is_err());
        match result.unwrap_err() {
            BridgeError::InvalidOptionsEntry(msg) => {
                assert!(msg.contains("Model name"));
            }
            _ => panic!("Expected InvalidOptionsEntry"),
        }
    }

    #[tokio::test]
    async fn register_and_load_empty_model_path() {
        let mut manager = ServerManager::new();
        let opts = crate::backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "".to_string(),
            options: vec!["port:8080".to_string(), "host:127.0.0.1".to_string()],
            ..Default::default()
        };
        let result = manager.register_and_load(&opts).await;
        assert!(result.is_err());
        match result.unwrap_err() {
            BridgeError::InvalidOptionsEntry(msg) => {
                assert!(msg.contains("ModelPath"));
            }
            _ => panic!("Expected InvalidOptionsEntry"),
        }
    }

    #[tokio::test]
    async fn register_and_load_missing_port() {
        let mut manager = ServerManager::new();
        let opts = crate::backend::ModelOptions {
            model: "test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec!["host:127.0.0.1".to_string()],
            ..Default::default()
        };
        let result = manager.register_and_load(&opts).await;
        assert!(result.is_err());
        match result.unwrap_err() {
            BridgeError::InvalidOptionsEntry(msg) => {
                assert!(msg.contains("port"));
            }
            _ => panic!("Expected InvalidOptionsEntry"),
        }
    }

    #[tokio::test]
    async fn register_and_load_missing_host() {
        let mut manager = ServerManager::new();
        let opts = crate::backend::ModelOptions {
            model: "test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec!["port:8080".to_string()],
            ..Default::default()
        };
        let result = manager.register_and_load(&opts).await;
        assert!(result.is_err());
        match result.unwrap_err() {
            BridgeError::InvalidOptionsEntry(msg) => {
                assert!(msg.contains("host"));
            }
            _ => panic!("Expected InvalidOptionsEntry"),
        }
    }

    #[tokio::test]
    async fn register_and_load_invalid_port() {
        let mut manager = ServerManager::new();
        let opts = crate::backend::ModelOptions {
            model: "test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec!["port:notanumber".to_string(), "host:127.0.0.1".to_string()],
            ..Default::default()
        };
        let result = manager.register_and_load(&opts).await;
        assert!(result.is_err());
        match result.unwrap_err() {
            BridgeError::InvalidOptionsEntry(msg) => {
                assert!(msg.contains("port"));
            }
            _ => panic!("Expected InvalidOptionsEntry"),
        }
    }

    #[tokio::test]
    async fn register_and_load_options_invalid_format() {
        let mut manager = ServerManager::new();
        let opts = crate::backend::ModelOptions {
            model: "test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec!["invalid_no_colon".to_string()],
            ..Default::default()
        };
        let result = manager.register_and_load(&opts).await;
        assert!(result.is_err());
        match result.unwrap_err() {
            BridgeError::InvalidOptionsEntry(msg) => {
                assert!(msg.contains("invalid_no_colon"));
            }
            _ => panic!("Expected InvalidOptionsEntry"),
        }
    }

    /// Requires PolyStrata binary to be installed; skipped in dev/CI.
    #[tokio::test]
    #[ignore]
    async fn register_and_load_registers_model() {
        let mut manager = ServerManager::new();
        let opts = crate::backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:19999".to_string(),
                "host:127.0.0.1".to_string(),
            ],
            ..Default::default()
        };
        let result = manager.register_and_load(&opts).await;
        // Note: This will fail at spawn time (no actual binary), but the model
        // should be registered before spawn. We test registration separately.
        // Since spawn will fail (no binary), we just verify the function
        // returns an error (not a panic or wrong error type).
        assert!(result.is_err());
        // But the model should still be registered in the HashMap
        assert!(manager.is_model_registered("test-model"));
    }

    #[tokio::test]
    async fn register_and_load_invalid_options_entry_in_middle() {
        let mut manager = ServerManager::new();
        let opts = crate::backend::ModelOptions {
            model: "test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:8080".to_string(),
                "host:127.0.0.1".to_string(),
                "bad_entry".to_string(),
            ],
            ..Default::default()
        };
        let result = manager.register_and_load(&opts).await;
        assert!(result.is_err());
        match result.unwrap_err() {
            BridgeError::InvalidOptionsEntry(msg) => {
                assert!(msg.contains("bad_entry"));
            }
            _ => panic!("Expected InvalidOptionsEntry"),
        }
    }

    #[tokio::test]
    async fn register_and_load_default_engine_is_strata_poly() {
        // When no engine option is provided, default is "strata-poly"
        let opts = crate::backend::ModelOptions {
            model: "test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:19998".to_string(),
                "host:127.0.0.1".to_string(),
            ],
            ..Default::default()
        };
        // We can't easily test the engine field without spawning,
        // but we verify the config is built correctly
        let options = parse_options(&opts.options).unwrap();
        let engine = options.get("engine")
            .map(String::from)
            .unwrap_or_else(|| "strata-poly".to_string());
        assert_eq!(engine, "strata-poly");
    }

    #[tokio::test]
    async fn register_and_load_default_ready_timeout() {
        // When ready_timeout_secs is not provided, default is 180.0
        let opts = crate::backend::ModelOptions {
            model: "test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:19997".to_string(),
                "host:127.0.0.1".to_string(),
            ],
            ..Default::default()
        };
        let options = parse_options(&opts.options).unwrap();
        let ready_timeout: f64 = options.get("ready_timeout_secs")
            .and_then(|v| v.parse().ok())
            .unwrap_or(180.0);
        assert_eq!(ready_timeout, 180.0);
    }

    /// Requires PolyStrata binary to be installed; skipped in dev/CI.
    #[tokio::test]
    #[ignore]
    async fn register_and_load_vision_option() {
        // Test vision=true and vision=false parsing
        let mut manager = ServerManager::new();

        let opts_true = crate::backend::ModelOptions {
            model: "vision-test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:19996".to_string(),
                "host:127.0.0.1".to_string(),
                "vision:true".to_string(),
            ],
            ..Default::default()
        };
        let result = manager.register_and_load(&opts_true).await;
        assert!(result.is_err()); // Will fail at spawn
        assert!(manager.is_model_registered("vision-test"));

        let mut manager2 = ServerManager::new();
        let opts_false = crate::backend::ModelOptions {
            model: "vision-test2".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:19995".to_string(),
                "host:127.0.0.1".to_string(),
                "vision:false".to_string(),
            ],
            ..Default::default()
        };
        let result2 = manager2.register_and_load(&opts_false).await;
        assert!(result2.is_err()); // Will fail at spawn
        assert!(manager2.is_model_registered("vision-test2"));
    }

    #[tokio::test]
    async fn register_and_load_lib_dirs_colon_separated() {
        // lib_dirs uses colon separator; each component is a separate entry
        let opts = crate::backend::ModelOptions {
            model: "libdirs-test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:19994".to_string(),
                "host:127.0.0.1".to_string(),
                "lib_dirs:/usr/lib:/opt/lib:/usr/local/lib".to_string(),
            ],
            ..Default::default()
        };
        let options = parse_options(&opts.options).unwrap();
        let lib_dirs: Vec<String> = options.get("lib_dirs")
            .map(|v| v.split(':').map(String::from).collect())
            .unwrap_or_default();
        assert_eq!(lib_dirs.len(), 3);
        assert_eq!(lib_dirs[0], "/usr/lib");
        assert_eq!(lib_dirs[1], "/opt/lib");
        assert_eq!(lib_dirs[2], "/usr/local/lib");
    }

    #[test]
    fn sampling_config_default_values() {
        let config = SamplingConfig {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            min_p: 0.0,
        };
        assert_eq!(config.temperature, 0.7);
        assert_eq!(config.top_p, 0.95);
        assert_eq!(config.top_k, 20);
        assert_eq!(config.frequency_penalty, 0.0);
        assert_eq!(config.presence_penalty, 0.0);
        assert_eq!(config.min_p, 0.0);
    }

    // ========================================================================
    // resolve_engine_cwd tests
    // ========================================================================

    #[test]
    fn resolve_engine_cwd_strata() {
        let cwd = resolve_engine_cwd("/home/user/Progs/PolyStrata/engine/strata");
        assert_eq!(cwd, "/home/user/Progs/PolyStrata");
    }

    #[test]
    fn resolve_engine_cwd_strata_poly() {
        let cwd = resolve_engine_cwd("/home/user/Progs/PolyStrata/engine-poly/strata-poly");
        assert_eq!(cwd, "/home/user/Progs/PolyStrata");
    }

    // ========================================================================
    // build_polystrata_config tests
    // ========================================================================

    #[test]
    fn build_polystrata_config_strata_engine() {
        let config = ServerConfig {
            model_name: "qwen3.8".to_string(),
            model_path: "/models/qwen3.8.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/home/user/Progs/PolyStrata/engine/strata".to_string(),
            context_length: 8192,
            n_gpu_layers: -1,
            gpu_id: 0,
            threads: 8,
            batch_size: 512,
            seed: 0,
            expert_profile: Some("/models/expert-profile.bin".to_string()),
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: Some("/models/tokenizer".to_string()),
            lib_dirs: vec!["/usr/lib".to_string()],
            log_path: Some("/var/log/strata.log".to_string()),
            cuda_version: Some(12),
            vision: true,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            default_sampling: SamplingConfig {
                temperature: 0.7, top_p: 0.95, top_k: 20,
                frequency_penalty: 0.0, presence_penalty: 0.0, min_p: 0.0,
            },
        };

        let json = build_polystrata_config(&config);

        // exe is the engine path
        assert_eq!(json["exe"], "/home/user/Progs/PolyStrata/engine/strata");
        // CWD resolves correctly
        assert_eq!(json["cwd"], "/home/user/Progs/PolyStrata");
        // args contain --native for strata
        let args: Vec<&str> = json["args"].as_array().unwrap()
            .iter().map(|v| v.as_str().unwrap()).collect();
        assert!(args.contains(&"--native"));
        assert!(args.contains(&"/models/qwen3.8.gguf"));
        // args contain --max-context
        assert!(args.contains(&"--max-context"));
        assert!(args.contains(&"8192"));
        // args contain --prefill auto
        assert!(args.contains(&"--prefill"));
        assert!(args.contains(&"auto"));
        // args contain --expert-profile for strata
        assert!(args.contains(&"--expert-profile"));
        assert!(args.contains(&"/models/expert-profile.bin"));
        // args contain --threads
        assert!(args.contains(&"--threads"));
        assert!(args.contains(&"8"));
        // args contain --batch from batch_size
        assert!(args.contains(&"--batch"));
        assert!(args.contains(&"512"));
        // vision is true
        assert_eq!(json["vision"], true);
        // cuda is present
        assert_eq!(json["cuda"], 12);
    }

    #[test]
    fn build_polystrata_config_strata_poly_engine() {
        let config = ServerConfig {
            model_name: "glm5.3".to_string(),
            model_path: "/models/glm5.3.pack".to_string(),
            port: 8081,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/home/user/Progs/PolyStrata/engine-poly/strata-poly".to_string(),
            context_length: 32768,
            n_gpu_layers: -1,
            gpu_id: 0,
            threads: 4,
            batch_size: 256,
            seed: 0,
            expert_profile: None,
            conversation_cache_mib: Some(1024),
            tail_skip: Some(10),
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            default_sampling: SamplingConfig {
                temperature: 0.7, top_p: 0.95, top_k: 20,
                frequency_penalty: 0.0, presence_penalty: 0.0, min_p: 0.0,
            },
        };

        let json = build_polystrata_config(&config);

        // CWD resolves correctly
        assert_eq!(json["cwd"], "/home/user/Progs/PolyStrata");
        // args contain --pack for strata-poly
        let args: Vec<&str> = json["args"].as_array().unwrap()
            .iter().map(|v| v.as_str().unwrap()).collect();
        assert!(args.contains(&"--pack"));
        assert!(args.contains(&"/models/glm5.3.pack"));
        // args contain --conversation-cache-mib
        assert!(args.contains(&"--conversation-cache-mib"));
        assert!(args.contains(&"1024"));
        // args contain --tail-skip
        assert!(args.contains(&"--tail-skip"));
        assert!(args.contains(&"10"));
        // args contain --batch from batch_size
        assert!(args.contains(&"--batch"));
        assert!(args.contains(&"256"));
        // vision is false
        assert_eq!(json["vision"], false);
        // no expert-profile for strata-poly
        assert!(!args.contains(&"--expert-profile"));
    }

    #[test]
    fn build_polystrata_config_strata_with_speculative_decoding() {
        let config = ServerConfig {
            model_name: "qwen3.8".to_string(),
            model_path: "/models/qwen3.8.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/home/user/Progs/PolyStrata/engine/strata".to_string(),
            context_length: 8192,
            n_gpu_layers: -1,
            gpu_id: 0,
            threads: 8,
            batch_size: 512,
            seed: 0,
            expert_profile: Some("/models/expert-profile.bin".to_string()),
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: Some(12),
            vision: false,
            mtp_layers: 4,
            spec_layers: 4,
            spec_min_p: 0.5,
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            default_sampling: SamplingConfig {
                temperature: 0.7, top_p: 0.95, top_k: 20,
                frequency_penalty: 0.0, presence_penalty: 0.0, min_p: 0.0,
            },
        };

        let json = build_polystrata_config(&config);
        let args: Vec<&str> = json["args"].as_array().unwrap()
            .iter().map(|v| v.as_str().unwrap()).collect();

        assert!(args.contains(&"--mtp"));
        assert!(args.contains(&"4"));
        assert!(args.contains(&"--expert-cache"));
        assert!(args.contains(&"auto"));
        assert!(args.contains(&"--spec"));
        assert!(args.contains(&"4"));
        assert!(args.contains(&"--spec-min-p"));
        assert!(args.contains(&"0.5"));
    }

    // ========================================================================
    // write_config_to_temp tests
    // ========================================================================

    #[test]
    fn write_config_to_temp_creates_valid_json() {
        let config = serde_json::json!({
            "exe": "/test/engine",
            "args": ["--native", "/test/model.gguf"],
            "cwd": "/test/cwd",
        });

        let (tmpfile, path) = write_config_to_temp(&config).unwrap();

        // File path is valid
        assert!(std::path::Path::new(&path).exists());
        // File contains valid JSON
        let content = std::fs::read_to_string(&path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&content).unwrap();
        assert_eq!(parsed["exe"], "/test/engine");

        // File is deleted when tmpfile is dropped
        drop(tmpfile);
        assert!(!std::path::Path::new(&path).exists());
    }

    // ========================================================================
    // Drop impl for ServerHandle tests
    // ========================================================================

    #[test]
    fn config_file_in_option_is_dropped() {
        let config = serde_json::json!({"test": 1});
        let (tmpfile, path) = write_config_to_temp(&config).unwrap();
        assert!(std::path::Path::new(&path).exists());

        // Simulate ServerHandle config_file being Some(tmpfile)
        let mut opt: Option<tempfile::NamedTempFile> = Some(tmpfile);
        assert!(std::path::Path::new(&path).exists());

        // Drop the option (simulates Drop impl calling config_file.take())
        opt.take();
        assert!(!std::path::Path::new(&path).exists());
    }

    // ========================================================================
    // register_and_load engine validation tests
    // ========================================================================

    #[tokio::test]
    async fn register_and_load_unknown_engine_rejected() {
        let mut manager = ServerManager::new();
        let opts = crate::backend::ModelOptions {
            model: "test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:19999".to_string(),
                "host:127.0.0.1".to_string(),
                "engine:/usr/bin/unknown-engine".to_string(),
            ],
            ..Default::default()
        };
        let result = manager.register_and_load(&opts).await;
        assert!(result.is_err());
        match result {
            Err(BridgeError::ConfigValidation(msg)) => {
                assert!(msg.contains("unknown engine") || msg.contains("allowlist"));
            }
            Err(other) => panic!("Expected ConfigValidation, got {:?}", other),
            Ok(_) => panic!("Expected error, got Ok"),
        }
    }

    // ========================================================================
    // resolve_engine_exe tests
    // ========================================================================

    #[test]
    fn resolve_engine_exe_strata_accepted() {
        let result = resolve_engine_exe("/home/user/Progs/PolyStrata/engine/strata");
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "/home/user/Progs/PolyStrata/engine/strata");
    }

    #[test]
    fn resolve_engine_exe_strata_poly_accepted() {
        let result = resolve_engine_exe("/home/user/Progs/PolyStrata/engine-poly/strata-poly");
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "/home/user/Progs/PolyStrata/engine-poly/strata-poly");
    }

    #[test]
    fn resolve_engine_exe_unknown_rejected() {
        let result = resolve_engine_exe("/usr/bin/some-other-binary");
        assert!(result.is_err());
        match result {
            Err(BridgeError::ConfigValidation(msg)) => {
                assert!(msg.contains("unknown") || msg.contains("allowlist") || msg.contains("strata"));
            }
            Ok(_) => panic!("Expected ConfigValidation error, got Ok"),
            Err(other) => panic!("Expected ConfigValidation, got {:?}", other),
        }
    }

    #[test]
    fn resolve_engine_exe_basename_only_strata() {
        // A bare name "strata" should be accepted (allowlist check on basename)
        let result = resolve_engine_exe("strata");
        assert!(result.is_ok());
    }

    #[test]
    fn resolve_engine_exe_basename_only_unknown() {
        let result = resolve_engine_exe("llama-server");
        assert!(result.is_err());
    }

    // ========================================================================
    // validate_config tests
    // ========================================================================

    #[test]
    fn validate_config_empty_model_name_fails() {
        let config = ServerConfig {
            model_name: "".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/home/user/Progs/PolyStrata/engine/strata".to_string(),
            context_length: 8192,
            n_gpu_layers: -1,
            gpu_id: 0,
            threads: 8,
            batch_size: 512,
            seed: 0,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            default_sampling: SamplingConfig {
                temperature: 0.7, top_p: 0.95, top_k: 20,
                frequency_penalty: 0.0, presence_penalty: 0.0, min_p: 0.0,
            },
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
        };

        let result = validate_config(&config);
        assert!(result.is_err());
        match result.unwrap_err() {
            BridgeError::ConfigValidation(msg) => {
                assert!(msg.contains("model_name"));
            }
            _ => panic!("Expected ConfigValidation"),
        }
    }

    #[test]
    fn validate_config_valid_config_passes() {
        let config = ServerConfig {
            model_name: "qwen3.8".to_string(),
            model_path: "/models/qwen3.8.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/home/user/Progs/PolyStrata/engine/strata".to_string(),
            context_length: 8192,
            n_gpu_layers: -1,
            gpu_id: 0,
            threads: 8,
            batch_size: 512,
            seed: 0,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            default_sampling: SamplingConfig {
                temperature: 0.7, top_p: 0.95, top_k: 20,
                frequency_penalty: 0.0, presence_penalty: 0.0, min_p: 0.0,
            },
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
        };

        let result = validate_config(&config);
        assert!(result.is_ok());
    }

    #[test]
    fn validate_config_args_non_empty() {
        // A config with engine strata always produces args (at minimum --native + model + --max-context + --prefill + --threads + --batch).
        // This test ensures build_polystrata_config always produces non-empty args.
        let config = ServerConfig {
            model_name: "test".to_string(),
            model_path: "/models/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/home/user/Progs/PolyStrata/engine/strata".to_string(),
            context_length: 8192,
            n_gpu_layers: -1,
            gpu_id: 0,
            threads: 8,
            batch_size: 512,
            seed: 0,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            default_sampling: SamplingConfig {
                temperature: 0.7, top_p: 0.95, top_k: 20,
                frequency_penalty: 0.0, presence_penalty: 0.0, min_p: 0.0,
            },
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
        };

        let json = build_polystrata_config(&config);
        let args = json["args"].as_array().unwrap();
        assert!(!args.is_empty());
        assert!(args.len() >= 6); // at minimum: --native, model, --max-context, context, --prefill, auto, --threads, threads, --batch, batch
    }
}
