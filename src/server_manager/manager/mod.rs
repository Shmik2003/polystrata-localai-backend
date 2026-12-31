//! Server manager: registers, loads, unloads, and switches `PolyStrata` models.
//!
//! Split by responsibility:
//! - **build** — `ServerConfig` construction from parsed options
//! - **parse** — parse `ModelOptions` into typed fields with validation
//! - **register** — parse `ModelOptions` → `ServerConfig` and register
//! - **lifecycle** — load, unload, switch, drain operations
//! - **query** — `get_server`, `list_models`, `is_loaded`, etc.

mod build;
mod extract;
mod parse;
mod register;
mod lifecycle;
mod query;
mod sampling;

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::BridgeError;

pub struct ServerManager {
    models: HashMap<String, super::config::ServerConfig>,
    active_server: Option<(String, Arc<super::handle::ServerHandle>)>,
}

impl ServerManager {
    #[must_use]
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

    /// Register and load a model from parsed options (delegate to register module).
    #[must_use = "must await to handle potential errors"]
    pub async fn register_and_load(
        &mut self,
        opts: &crate::backend::ModelOptions,
    ) -> Result<(), BridgeError> {
        register::register_and_load(self, opts).await
    }

    /// Drain the active server (delegate to lifecycle module).
    #[must_use = "must await to handle potential errors"]
    pub async fn drain_active(&mut self, timeout: f64) -> Result<(), BridgeError> {
        lifecycle::drain_active(self, timeout).await
    }

    /// Load a registered model (delegate to lifecycle module).
    #[must_use = "must await to handle potential errors"]
    pub async fn load_model(&mut self, model_name: &str) -> Result<(), BridgeError> {
        lifecycle::load_model(self, model_name).await
    }

    /// Unload the active model (delegate to lifecycle module).
    #[must_use = "must await to handle potential errors"]
    pub async fn unload_model(&mut self) -> Result<(), BridgeError> {
        lifecycle::unload_model(self).await
    }

    /// Switch to a different model (delegate to lifecycle module).
    #[must_use = "must await to handle potential errors"]
    pub async fn switch_model(
        &mut self,
        model_name: &str,
        timeout: f64,
    ) -> Result<(), BridgeError> {
        lifecycle::switch_model(self, model_name, timeout).await
    }
}

impl Default for ServerManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
