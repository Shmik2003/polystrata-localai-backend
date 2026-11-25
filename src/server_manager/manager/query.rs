//! Query methods for the server manager.

use std::sync::Arc;

use crate::error::BridgeError;

use super::ServerManager;

impl ServerManager {
    /// Get the active server handle for a specific model name.
    pub async fn get_server(
        &self,
        model_name: &str,
    ) -> Result<Arc<super::super::handle::ServerHandle>, BridgeError> {
        if let Some((name, handle)) = &self.active_server
            && name == model_name
        {
            return Ok(handle.clone());
        }
        Err(BridgeError::ModelNotLoaded(model_name.to_string()))
    }

    /// Get the API URL of the currently loaded model.
    ///
    /// # Errors
    ///
    /// Returns [`BridgeError::ModelNotLoaded`] if no model is currently loaded.
    pub async fn get_server_url(&self) -> Result<String, BridgeError> {
        match &self.active_server {
            Some((_, handle)) => Ok(handle.api_url.clone()),
            None => Err(BridgeError::ModelNotLoaded(
                "No model is currently loaded".to_string(),
            )),
        }
    }

    /// Get an HTTP client for the currently loaded model.
    pub async fn get_http_client(
        &self,
    ) -> Result<crate::genai_client::PolyStrataGenAIClient, BridgeError> {
        match &self.active_server {
            Some((_, handle)) => Ok(crate::genai_client::PolyStrataGenAIClient::new(
                handle.api_url.clone(),
            )),
            None => Err(BridgeError::ModelNotLoaded(
                "No model is currently loaded".to_string(),
            )),
        }
    }

    /// List all registered (but not necessarily loaded) model names.
    #[must_use]
    pub fn list_models(&self) -> Vec<String> {
        self.models.keys().cloned().collect()
    }

    /// Check if a model is registered.
    #[must_use]
    pub fn is_model_registered(&self, model_name: &str) -> bool {
        self.models.contains_key(model_name)
    }

    /// Check if a model is currently loaded.
    #[must_use]
    pub fn is_model_loaded(&self, model_name: &str) -> bool {
        self.active_server
            .as_ref()
            .is_some_and(|(name, _)| name == model_name)
    }

    /// Get a reference to the active server tuple.
    #[must_use]
    pub fn active_server(&self) -> Option<&(String, Arc<super::super::handle::ServerHandle>)> {
        self.active_server.as_ref()
    }

    /// Check if the active server process has exited and capture its exit code.
    /// Returns Some(ExitInfo) if the process has exited, None otherwise.
    pub async fn get_server_crash_info(&self) -> Option<super::super::handle::ExitInfo> {
        let (_name, handle) = self.active_server.as_ref()?;
        let state = handle.state.borrow();
        match *state {
            super::super::handle::ServerState::Crashed { exit_info: Some(ref info), .. } => Some(info.clone()),
            _ => None,
        }
    }

    /// Returns true if the active engine is in Crashed state.
    pub async fn is_engine_crashed(&self) -> bool {
        self.active_server
            .as_ref()
            .is_some_and(|(_, handle)| handle.is_crashed())
    }

    /// Get the config of the currently loaded model.
    #[must_use]
    pub fn get_active_config(&self) -> Option<&super::super::config::ServerConfig> {
        self.active_server
            .as_ref()
            .map(|(_, handle)| &handle.config)
    }
}
