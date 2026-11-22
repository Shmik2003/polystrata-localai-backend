//! Shared, public constructors for building `ServerConfig` / `ModelOptions` in tests.
//!
//! Every test layer previously duplicated the full `ServerConfig { … }` literal
//! (and the `ModelOptions` defaults). These helpers provide a single source of
//! truth: `server_config_defaults()` restores the exact prior defaults, and
//! `ServerConfigBuilder` offers a fluent override layer on top of it.

use crate::backend::ModelOptions;
use crate::server_manager::config::ServerConfig;
use std::collections::HashMap;

/// Full `ServerConfig` populated with the exact prior default values.
///
/// Fields that a test needs to change are overridden through
/// `ServerConfigBuilder`; everything else keeps the value here so builders
/// match every old literal byte-for-byte.
pub fn server_config_defaults() -> ServerConfig {
    ServerConfig {
        model_name: "test-model".to_string(),
        model_file: "/models/test.gguf".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
        engine: "strata".to_string(),
        context_length: 8192,
        gpu_id: 0,
        reasoning_budget_tokens: None,
        threads: 8,
        batch_size: 512,
        expert_profile: None,
        conversation_cache_mib: None,
        tail_skip: None,
        tokenizer: None,
        lib_dirs: Vec::new(),
        log_path: None,
        cuda_version: None,
        vision: false,
        ignore_batch: false,
        share_webui: false,
        mtp_layers: 0,
        spec_layers: 0,
        spec_min_p: 0.0,
        engine_type: "strata".to_string(),
        default_sampling: HashMap::new(),
        raw_args: HashMap::new(),
        python_exe: "python3".to_string(),
        server_script: "serve/server.py".to_string(),
        existing_polystrata: None,
        mock_scripts: None,
        mock_lazy: false,
        enforce_engine: None,
    }
}

/// Fluent builder for tests. Wraps an inner `ServerConfig` and overrides only
/// the fields that tests change; untouched fields keep their defaults.
pub struct ServerConfigBuilder {
    config: ServerConfig,
}

impl Default for ServerConfigBuilder {
    fn default() -> Self {
        Self {
            config: server_config_defaults(),
        }
    }
}

impl ServerConfigBuilder {
    /// Override the engine name (e.g. `"polystrata"`).
    pub fn engine(mut self, engine: impl Into<String>) -> Self {
        self.config.engine = engine.into();
        self
    }

    /// Override the derived engine type (e.g. `"polystrata"`).
    pub fn engine_type(mut self, engine_type: impl Into<String>) -> Self {
        self.config.engine_type = engine_type.into();
        self
    }

    /// Override the model file path.
    pub fn model_file(mut self, model_file: impl Into<String>) -> Self {
        self.config.model_file = model_file.into();
        self
    }

    /// Override the listen port.
    pub fn port(mut self, port: u16) -> Self {
        self.config.port = port;
        self
    }

    /// Override the context length in tokens.
    pub fn context_length(mut self, context_length: u32) -> Self {
        self.config.context_length = context_length;
        self
    }

    /// Enable or disable multimodal (vision) processing.
    pub fn vision(mut self, vision: bool) -> Self {
        self.config.vision = vision;
        self
    }

    /// Override the expert profile path.
    pub fn expert_profile(mut self, expert_profile: impl Into<String>) -> Self {
        self.config.expert_profile = Some(expert_profile.into());
        self
    }

    /// Override the conversation cache size in MiB.
    pub fn conversation_cache_mib(mut self, mib: u32) -> Self {
        self.config.conversation_cache_mib = Some(mib);
        self
    }

    /// Enable tail-free sampling with the given `r` value.
    pub fn tail_skip(mut self, tail_skip: u32) -> Self {
        self.config.tail_skip = Some(tail_skip);
        self
    }

    /// Override the tokenizer path.
    pub fn tokenizer(mut self, tokenizer: impl Into<String>) -> Self {
        self.config.tokenizer = Some(tokenizer.into());
        self
    }

    /// Override the library search directories.
    pub fn lib_dirs(mut self, lib_dirs: Vec<String>) -> Self {
        self.config.lib_dirs = lib_dirs;
        self
    }

    /// Override the server log path.
    pub fn log_path(mut self, log_path: impl Into<String>) -> Self {
        self.config.log_path = Some(log_path.into());
        self
    }

    /// Override the CUDA major version to launch with.
    pub fn cuda_version(mut self, cuda_version: u32) -> Self {
        self.config.cuda_version = Some(cuda_version);
        self
    }

    /// Override the mock response scripts (first request gets script[0], etc.).
    pub fn mock_scripts(mut self, mock_scripts: Vec<String>) -> Self {
        self.config.mock_scripts = Some(mock_scripts);
        self
    }

    /// Use `--lazy` mode for the mock server (unloaded until first request).
    pub fn mock_lazy(mut self, mock_lazy: bool) -> Self {
        self.config.mock_lazy = mock_lazy;
        self
    }

    /// Point at an already-running server by base URL instead of spawning one.
    pub fn existing_polystrata(mut self, url: impl Into<String>) -> Self {
        self.config.existing_polystrata = Some(url.into());
        self
    }

    /// Enforce a specific engine name regardless of the resolved value.
    pub fn enforce_engine(mut self, engine: impl Into<String>) -> Self {
        self.config.enforce_engine = Some(engine.into());
        self
    }

    /// Finalize the builder into a `ServerConfig`.
    pub fn build(self) -> ServerConfig {
        self.config
    }
}

/// Public entry point: `ServerConfig::builder()…build()`.
impl ServerConfig {
    pub fn builder() -> ServerConfigBuilder {
        ServerConfigBuilder::default()
    }
}

/// Default `ModelOptions` for tests (a tonic-generated type).
pub fn model_options_defaults() -> ModelOptions {
    ModelOptions {
        model: "test-model".to_string(),
        model_path: "/models".to_string(),
        model_file: "/models/test.gguf".to_string(),
        context_size: 8192,
        ngpu_layers: -1,
        threads: 4,
        n_batch: 256,
        seed: 42,
        main_gpu: "0".to_string(),
        env_vars: HashMap::new(),
        ..Default::default()
    }
}

/// Helper mirroring the old inline `make_opts`: build `ModelOptions` for a model,
/// overriding `model` / `model_path` / `options` on top of the defaults.
pub fn model_options(model: &str, model_path: &str, options: &[&str]) -> ModelOptions {
    ModelOptions {
        model: model.to_string(),
        model_path: model_path.to_string(),
        model_file: format!("{}/{}", model_path, model).to_string(),
        options: options.iter().map(|s| s.to_string()).collect(),
        ..model_options_defaults()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_set_all_fields() {
        let c = server_config_defaults();
        assert_eq!(c.port, 8080);
        assert_eq!(c.engine, "strata");
        assert_eq!(c.engine_type, "strata");
        assert_eq!(c.host, "127.0.0.1");
        assert!(!c.vision);
        assert_eq!(c.context_length, 8192);
    }

    #[test]
    fn builder_overrides_only_called_fields() {
        let c = ServerConfig::builder()
            .engine("polystrata")
            .engine_type("polystrata")
            .port(9000)
            .build();
        assert_eq!(c.engine, "polystrata");
        assert_eq!(c.port, 9000);
        // Untouched fields keep defaults.
        assert_eq!(c.context_length, 8192);
    }

    #[test]
    fn model_options_helper_builds_proto() {
        let opts = model_options("m", "/p", &["port:9000", "host:127.0.0.1"]);
        assert_eq!(opts.model, "m");
        assert_eq!(opts.model_file, "/p/m");
        assert_eq!(
            opts.options,
            vec!["port:9000".to_string(), "host:127.0.0.1".to_string()]
        );
    }
}
