//! Fluent builder for `ServerConfig` used in tests.

use crate::server_manager::config::ServerConfig;

/// Fluent builder for tests. Wraps an inner `ServerConfig` and overrides only
/// the fields that tests change; untouched fields keep their defaults.
pub struct ServerConfigBuilder {
    config: ServerConfig,
}

impl Default for ServerConfigBuilder {
    fn default() -> Self {
        Self {
            config: super::defaults::server_config_defaults(),
        }
    }
}

impl ServerConfigBuilder {
    /// Override the engine name (e.g. `"strata-poly"`).
    #[must_use]
    pub fn engine(mut self, engine: impl Into<String>) -> Self {
        self.config.engine = engine.into();
        self
    }

    /// Override the derived engine type (e.g. `"polystrata"`).
    #[must_use]
    pub fn engine_type(mut self, engine_type: impl Into<String>) -> Self {
        self.config.engine_type = engine_type.into();
        self
    }

    /// Override the model file path.
    #[must_use]
    pub fn model_file(mut self, model_file: impl Into<String>) -> Self {
        self.config.model_file = model_file.into();
        self
    }

    /// Override the listen port.
    #[must_use]
    pub fn port(mut self, port: u16) -> Self {
        self.config.port = port;
        self
    }

    /// Override the context length in tokens.
    #[must_use]
    pub fn context_length(mut self, context_length: u32) -> Self {
        self.config.context_length = context_length;
        self
    }

    /// Enable or disable multimodal (vision) processing.
    #[must_use]
    pub fn vision(mut self, vision: bool) -> Self {
        self.config.vision = vision;
        self
    }

    /// Set an explicit path to the strata-vision binary.
    #[must_use]
    pub fn vision_exe(mut self, exe: impl Into<String>) -> Self {
        self.config.vision_exe = Some(exe.into());
        self
    }

    /// Override the mmproj path (normally set from LocalAI's ModelOptions.MMProto).
    #[must_use]
    pub fn mm_proj(mut self, mmproj: impl Into<String>) -> Self {
        self.config.mm_proj = Some(mmproj.into());
        self
    }

    /// Override the expert profile path.
    #[must_use]
    pub fn expert_profile(mut self, expert_profile: impl Into<String>) -> Self {
        self.config.expert_profile = Some(expert_profile.into());
        self
    }

    /// Override the conversation cache size in MiB.
    #[must_use]
    pub fn conversation_cache_mib(mut self, mib: u32) -> Self {
        self.config.conversation_cache_mib = Some(mib);
        self
    }

    /// Enable tail-free sampling with the given `r` value.
    #[must_use]
    pub fn tail_skip(mut self, tail_skip: u32) -> Self {
        self.config.tail_skip = Some(tail_skip);
        self
    }

    /// Override the tokenizer path.
    #[must_use]
    pub fn tokenizer(mut self, tokenizer: impl Into<String>) -> Self {
        self.config.tokenizer = Some(tokenizer.into());
        self
    }

    /// Override the library search directories.
    #[must_use]
    pub fn lib_dirs(mut self, lib_dirs: Vec<String>) -> Self {
        self.config.lib_dirs = lib_dirs;
        self
    }

    /// Override the server log path.
    #[must_use]
    pub fn log_path(mut self, log_path: impl Into<String>) -> Self {
        self.config.log_path = Some(log_path.into());
        self
    }

    /// Override the CUDA major version to launch with.
    #[must_use]
    pub fn cuda_version(mut self, cuda_version: u32) -> Self {
        self.config.cuda_version = Some(cuda_version);
        self
    }

    /// Override the mock response scripts (first request gets script[0], etc.).
    #[must_use]
    pub fn mock_scripts(mut self, mock_scripts: Vec<String>) -> Self {
        self.config.mock_scripts = Some(mock_scripts);
        self
    }

    /// Use `--lazy` mode for the mock server (unloaded until first request).
    #[must_use]
    pub fn mock_lazy(mut self, mock_lazy: bool) -> Self {
        self.config.mock_lazy = mock_lazy;
        self
    }

    /// Point at an already-running server by base URL instead of spawning one.
    #[must_use]
    pub fn existing_polystrata(mut self, url: impl Into<String>) -> Self {
        self.config.existing_polystrata = Some(url.into());
        self
    }

    /// Enforce a specific engine name regardless of the resolved value.
    #[must_use]
    pub fn enforce_engine(mut self, engine: impl Into<String>) -> Self {
        self.config.enforce_engine = Some(engine.into());
        self
    }

    /// Finalize the builder into a `ServerConfig`.
    #[must_use]
    pub fn build(self) -> ServerConfig {
        self.config
    }
}
