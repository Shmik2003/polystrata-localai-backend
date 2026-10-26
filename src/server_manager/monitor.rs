//! Health monitor handle that shares the same underlying ServerManager.

use super::handle::ServerHandle;
use std::sync::Arc;
use tokio::sync::Mutex;

/// Health monitor handle that shares the same underlying [`super::manager::ServerManager`].
pub struct HealthMonitor {
    pub manager: Arc<Mutex<super::manager::ServerManager>>,
}

impl HealthMonitor {
    pub fn new(manager: Arc<Mutex<super::manager::ServerManager>>) -> Self {
        Self { manager }
    }

    /// Get a reference to the active server (for health monitoring).
    pub async fn active_server(&self) -> Option<(String, Arc<ServerHandle>)> {
        let guard = self.manager.lock().await;
        guard
            .active_server()
            .map(|(name, handle)| (name.clone(), handle.clone()))
    }
}
