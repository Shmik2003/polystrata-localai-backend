//! Health monitor handle that shares the same underlying `ServerManager`.

use super::handle::{ExitInfo, ServerHandle};
use std::sync::Arc;
use tokio::sync::broadcast;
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

    /// Get a broadcast receiver for exit notifications.
    /// Returns None if no active server.
    pub async fn exit_receiver(&self) -> Option<broadcast::Receiver<ExitInfo>> {
        let handle = {
            let guard = self.manager.lock().await;
            guard.active_server().map(|(_, h)| h.clone())
        };
        Some(handle?.exit_broadcast_tx.as_ref()?.subscribe())
    }
}
