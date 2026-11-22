//! Manager for PolyStrata server processes.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use tracing::{debug, error, info, warn};

use super::config_builder::TokenDirStatus;
use crate::{error::BridgeError, genai_client};

pub struct ServerManager {
    models: HashMap<String, super::config::ServerConfig>,
    active_server: Option<(String, Arc<super::handle::ServerHandle>)>,
}

impl ServerManager {
    pub fn new() -> Self {
        Self {
            models: HashMap::new(),
            active_server: None,
        }
    }

    /// Register a pre-spawned handle into the manager.
    ///
    /// This is used by [`MockServerGuard`](super::mock::MockServerGuard)
    /// to set up a `ServerManager` with a mock server that was spawned
    /// outside the normal `register_and_load` flow.
    pub fn register_handle(
        &mut self,
        model_name: String,
        config: super::config::ServerConfig,
        handle: super::handle::ServerHandle,
    ) {
        self.models.insert(model_name.clone(), config);
        self.active_server = Some((model_name, Arc::new(handle)));
    }

    #[must_use = "must await to handle potential errors"]
    pub async fn register_and_load(
        &mut self,
        opts: &crate::backend::ModelOptions,
    ) -> Result<(), BridgeError> {
        let model_name = &opts.model;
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
        if opts.model_file.is_empty() {
            return Err(BridgeError::InvalidOptionsEntry(
                "ModelFile is required".to_string(),
            ));
        }

        let parsed = super::config_builder::parse_model_options(&opts.options)?;

        // Validate required fields
        if parsed.port.0 == 0 {
            return Err(BridgeError::InvalidOptionsEntry(
                "port is required in Options".to_string(),
            ));
        }
        if parsed.host.is_empty() {
            return Err(BridgeError::InvalidOptionsEntry(
                "host is required in Options".to_string(),
            ));
        }
        let port: u16 = parsed.port.0;
        let raw_host = &parsed.host;

        // SSRF protection: only allow localhost
        if raw_host != "localhost" && raw_host != "127.0.0.1" {
            return Err(BridgeError::InvalidOptionsEntry(format!(
                "host must be 'localhost' or '127.0.0.1', got '{}'",
                raw_host
            )));
        }
        let host = raw_host;
        let engine_type = if opts.r#type.is_empty() {
            "polystrata".to_string()
        } else {
            opts.r#type.clone()
        };

        let engine = if engine_type == "strata" {
            "strata".to_string()
        } else {
            // Default to "polystrata" which resolves to the strata-poly binary
            "polystrata".to_string()
        };
        // enforce_engine: if set, override the resolved engine name.
        // For example, LocalAI may send "polystrata-dev" but we need "polystrata" internally.
        let engine = match &parsed.enforce_engine {
            Some(overridden) => {
                debug!(
                    original_engine = %engine,
                    enforce_engine = %overridden,
                    "Overriding engine via enforce_engine"
                );
                overridden.clone()
            }
            None => engine,
        };
        let ready_timeout_secs = parsed.ready_timeout_secs.0;
        let _ignore_batch = parsed.ignore_batch.0;
        let _share_webui = parsed.share_webui.0;
        let vision = parsed.vision.0;
        let ignore_batch = parsed.ignore_batch.0;
        let share_webui = parsed.share_webui.0;

        // Determine the target directory from ModelPath for auto-detection.
        // If ModelPath points to a file → parent directory.
        // If ModelPath points to a directory → the directory itself.
        // Trailing slash or explicit directory → use as-is (identical behavior
        // for "/data/models" and "/data/models/").
        let model_file = &opts.model_file;
        let model_file_buf = Path::new(model_file);
        let target_dir = if model_file_buf.is_file() {
            // Existing file → use its parent directory
            model_file_buf
                .parent()
                .map(|p| p.to_path_buf())
                .unwrap_or_else(|| model_file_buf.to_path_buf())
        } else {
            // Existing directory, non-existent path, or trailing slash → use as-is
            model_file_buf.to_path_buf()
        };

        let expert_profile = match parsed.expert_profile {
            Some(v) => Some(v),
            None => Some(
                target_dir
                    .join("expert_profile.txt")
                    .to_string_lossy()
                    .to_string(),
            ),
        };
        let conversation_cache_mib = if parsed.conversation_cache_mib.0 != 0 {
            Some(parsed.conversation_cache_mib.0)
        } else {
            None
        };
        let tail_skip = if parsed.tail_skip.0 != 0 {
            Some(parsed.tail_skip.0)
        } else {
            None
        };
        let tokenizer = match parsed.tokenizer {
            Some(v) => Some(v),
            None => {
                let tokenizer_path = target_dir.join("tokenizer").to_string_lossy().to_string();
                let status =
                    super::config_builder::ensure_tokenizer_dir(Path::new(&tokenizer_path))?;
                debug!(
                    tokenizer_dir = %tokenizer_path,
                    status = ?status,
                    "Tokenizer directory ready"
                );
                // Extract tokenizer from GGUF if directory was just created
                if matches!(status, TokenDirStatus::Created) {
                    super::config_builder::extract_tokenizer_from_gguf(
                        &opts.model_file,
                        target_dir.to_string_lossy().as_ref(),
                    )
                    .await?;
                }
                Some(tokenizer_path)
            }
        };
        let lib_dirs = parsed.lib_dirs.clone();
        let log_path = parsed.log_path.clone();
        let cuda_version = if parsed.cuda.0 != 0 {
            Some(parsed.cuda.0)
        } else {
            None
        };
        let python_exe = parsed.python_exe.clone();
        let server_script = parsed.server_script.clone();
        let existing_polystrata = parsed.existing_polystrata.clone();
        let mtp_layers = parsed.mtp_layers.0;
        let spec_layers = parsed.spec_layers.0;
        let spec_min_p = parsed.spec_min_p.0;
        let gpu_id = parsed.gpu_id.0;
        let reasoning_budget_tokens = if parsed.reasoning_budget_tokens.0 > 0 {
            Some(parsed.reasoning_budget_tokens.0)
        } else {
            None
        };

        // Build the engine-level sampling defaults from the typed ParsedOptions
        // fields. ModelOptions has no dedicated proto fields for these (they
        // live on PredictOptions, the per-request message), so LocalAI supplies
        // them through the Options list; serde parses them into the fields below.
        // Inline defaults in ParsedOptions are the engine defaults used when
        // LocalAI omits a key. Values are formatted as strings here and parsed
        // back into JSON numbers by config_builder.rs at serialization time.
        let mut default_sampling: HashMap<String, String> = HashMap::new();
        default_sampling.insert(
            "temperature".to_string(),
            format!("{}", parsed.temperature.0),
        );
        default_sampling.insert("top_p".to_string(), format!("{}", parsed.top_p.0));
        default_sampling.insert("top_k".to_string(), format!("{}", parsed.top_k.0));
        if parsed.min_p.0 > 0.0 {
            default_sampling.insert("min_p".to_string(), format!("{}", parsed.min_p.0));
        }
        if parsed.frequency_penalty.0 != 0.0 {
            default_sampling.insert(
                "frequency_penalty".to_string(),
                format!("{}", parsed.frequency_penalty.0),
            );
        }
        if parsed.presence_penalty.0 != 0.0 {
            default_sampling.insert(
                "presence_penalty".to_string(),
                format!("{}", parsed.presence_penalty.0),
            );
        }
        if parsed.penalty_repeat.0 != 0.0 {
            default_sampling.insert(
                "penalty_repeat".to_string(),
                format!("{}", parsed.penalty_repeat.0),
            );
        }

        debug!(model = %model_name, port = port, host = %host, engine = %engine,
            engine_type = engine_type,
            context_length = opts.context_size.max(1) as u32, n_gpu_layers = opts.ngpu_layers,
            threads = opts.threads.max(1) as u32, batch_size = opts.n_batch.max(1) as u32,
            seed = opts.seed as u32, main_gpu = opts.main_gpu.parse::<u32>().unwrap_or(0),
            ready_timeout_secs = ready_timeout_secs, expert_profile = ?expert_profile,
            conversation_cache_mib = ?conversation_cache_mib, tail_skip = ?tail_skip,
            tokenizer = ?tokenizer, lib_dirs = ?lib_dirs, log_path = ?log_path,
            cuda_version = ?cuda_version, vision = vision, mtp_layers = mtp_layers,
            spec_layers = spec_layers, spec_min_p = spec_min_p,
            gpu_id = gpu_id, reasoning_budget_tokens = ?reasoning_budget_tokens,
            existing_polystrata = ?existing_polystrata,
            "Parsed ServerConfig from ModelOptions");

        let mock_scripts = parsed.mock_scripts.clone();
        let mock_lazy = parsed.mock_lazy.0;
        let enforce_engine = parsed.enforce_engine.clone();

        let config = super::config::ServerConfig::from_model_options(
            opts,
            port,
            host,
            &engine,
            ready_timeout_secs,
            expert_profile,
            conversation_cache_mib,
            tail_skip,
            tokenizer,
            lib_dirs,
            log_path,
            cuda_version,
            vision,
            ignore_batch,
            share_webui,
            mtp_layers,
            spec_layers,
            spec_min_p,
            engine_type.clone(),
            default_sampling.clone(),
            parsed.raw_args.clone(),
            gpu_id,
            reasoning_budget_tokens,
            python_exe,
            server_script,
            existing_polystrata,
            mock_scripts,
            mock_lazy,
            enforce_engine.clone(),
        );

        self.models
            .insert(config.model_name.clone(), config.clone());
        if let Some((current_name, _)) = &self.active_server
            && current_name != model_name
        {
            self.unload_model().await?;
        }
        let handle = super::handle::ServerHandle::create(&config).await?;
        self.active_server = Some((config.model_name.clone(), Arc::new(handle)));
        info!(
            model = %config.model_name,
            engine = %engine,
            address = %config.base_url(),
            "Model loaded successfully"
        );
        Ok(())
    }

    #[must_use = "must await to handle potential errors"]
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

    #[must_use = "must await to handle potential errors"]
    pub async fn load_model(&mut self, model_name: &str) -> Result<(), BridgeError> {
        if let Some((current_name, _)) = &self.active_server {
            if current_name != model_name {
                self.unload_model().await?;
            } else {
                return Ok(());
            }
        }
        let config = self
            .models
            .get(model_name)
            .ok_or_else(|| BridgeError::ModelNotFound(model_name.to_string()))?;
        let handle = super::handle::ServerHandle::create(config).await?;
        self.active_server = Some((model_name.to_string(), Arc::new(handle)));
        info!("Model '{}' loaded on {}", model_name, config.base_url());
        Ok(())
    }

    #[must_use = "must await to handle potential errors"]
    pub async fn unload_model(&mut self) -> Result<(), BridgeError> {
        if let Some((model_name, handle)) = self.active_server.take() {
            // HealthMonitor::active_server() returns a clone of Arc<ServerHandle>.
            // Arc::try_unwrap fails when such clones exist. In that case, we drop
            // the Arc and rely on the health monitor to clean up the process on
            // its next health check cycle.
            match Arc::try_unwrap(handle) {
                Ok(mut handle) => {
                    if let Err(e) = handle.terminate().await {
                        tracing::error!("Failed to terminate server for '{}': {}", model_name, e);
                    }
                }
                Err(_handle) => {
                    tracing::debug!(
                        model = %model_name,
                        "unload_model: deferred to health monitor (Arc has extra references)"
                    );
                }
            }
            info!("Model '{}' unloaded", model_name);
        }
        Ok(())
    }

    #[must_use = "must await to handle potential errors"]
    pub async fn switch_model(
        &mut self,
        model_name: &str,
        timeout: f64,
    ) -> Result<(), BridgeError> {
        info!(
            from_model = ?self.active_server.as_ref().map(|(n, _)| n.as_str()),
            to_model = model_name,
            "Switching model"
        );

        self.drain_active(timeout).await?;
        let old_model = self.active_server.as_ref().map(|(name, _)| name.clone());
        self.unload_model().await?;

        match self.load_model(model_name).await {
            Ok(()) => {
                info!(from_model = ?old_model, to_model = model_name, "Model switch completed");
                Ok(())
            }
            Err(e) => {
                warn!(from_model = ?old_model, to_model = model_name, error = %e,
                      "Model switch failed");
                if let Some(old) = old_model {
                    match self.load_model(&old).await {
                        Ok(()) => warn!(
                            "Switch to '{}' failed, rolled back to '{}' (error: {})",
                            model_name, old, e
                        ),
                        Err(rollback_err) => {
                            error!(
                                "Switch failed and rollback also failed: switch={}, rollback={}",
                                e, rollback_err
                            );
                            return Err(BridgeError::ServerCrash(format!(
                                "Switch to '{}' failed: {}. Rollback to '{}' also failed: {}",
                                model_name, e, old, rollback_err
                            )));
                        }
                    }
                }
                Err(e)
            }
        }
    }

    #[must_use = "must await to handle potential errors"]
    pub async fn get_server(
        &self,
        model_name: &str,
    ) -> Result<Arc<super::handle::ServerHandle>, BridgeError> {
        if let Some((name, handle)) = &self.active_server
            && name == model_name
        {
            return Ok(handle.clone());
        }
        Err(BridgeError::ModelNotLoaded(model_name.to_string()))
    }

    #[must_use = "must await to handle potential errors"]
    pub async fn get_server_url(&self) -> Result<String, BridgeError> {
        match &self.active_server {
            Some((_, handle)) => Ok(handle.api_url.clone()),
            None => Err(BridgeError::ModelNotLoaded(
                "No model is currently loaded".to_string(),
            )),
        }
    }

    #[must_use = "must await to handle potential errors"]
    pub async fn get_http_client(
        &self,
    ) -> Result<genai_client::PolyStrataGenAIClient, BridgeError> {
        match &self.active_server {
            Some((_, handle)) => Ok(genai_client::PolyStrataGenAIClient::new(
                handle.api_url.clone(),
            )),
            None => Err(BridgeError::ModelNotLoaded(
                "No model is currently loaded".to_string(),
            )),
        }
    }

    pub fn list_models(&self) -> Vec<String> {
        self.models.keys().cloned().collect()
    }

    pub fn is_model_registered(&self, model_name: &str) -> bool {
        self.models.contains_key(model_name)
    }

    pub fn is_model_loaded(&self, model_name: &str) -> bool {
        self.active_server
            .as_ref()
            .map(|(name, _)| name == model_name)
            .unwrap_or(false)
    }

    pub fn active_server(&self) -> Option<&(String, Arc<super::handle::ServerHandle>)> {
        self.active_server.as_ref()
    }

    /// Check if the active server process has exited and capture its exit code.
    /// Returns Some(ExitInfo) if the process has exited, None otherwise.
    pub async fn get_server_crash_info(&self) -> Option<super::handle::ExitInfo> {
        let (_name, handle) = self.active_server.as_ref()?;
        let state = handle.state.borrow();
        match *state {
            super::handle::ServerState::Crashed { exit_info: Some(ref info), .. } => Some(info.clone()),
            _ => None,
        }
    }

    /// Returns true if the active engine is in Crashed state.
    pub async fn is_engine_crashed(&self) -> bool {
        self.active_server
            .as_ref()
            .map(|(_, handle)| handle.is_crashed())
            .unwrap_or(false)
    }

    pub fn get_active_config(&self) -> Option<&super::config::ServerConfig> {
        self.active_server
            .as_ref()
            .map(|(_, handle)| &handle.config)
    }
}

impl Default for ServerManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
