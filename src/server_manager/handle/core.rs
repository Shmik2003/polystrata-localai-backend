//! Server handle to a running `PolyStrata` server process.
//!
//! Contains `ServerHandle`, `ServerState`, `HealthResponse`, and the `create()` dispatcher.

use std::sync::Arc;

use crate::error::BridgeError;

/// Lifecycle state of the `PolyStrata` engine backing a `ServerHandle`.
#[derive(Debug, Clone, PartialEq)]
pub enum ServerState {
    /// Engine is running and healthy. Ready to accept requests.
    Ready {
        since: std::time::Instant,
    },
    /// Engine has died or unreachable. No new requests allowed.
    /// Contains exit information for spawned servers; None for externally-detected crashes.
    Crashed {
        exit_info: Option<super::exit::ExitInfo>,
        detected_at: std::time::Instant,
    },
}

pub struct ServerHandle {
    pub health_url: String,
    pub api_url: String,
    pub config: super::super::config::ServerConfig,
    pub mode: super::super::handle_mode::ServerHandleMode,
    pub(super) config_file: Option<tempfile::NamedTempFile>,
    /// PID of the spawned subprocess. None for connected (external) servers.
    pub(super) pid: Option<u32>,

    /// Shared state sender for the engine lifecycle. Watched by health monitors and exposed via helper methods.
    pub state: Arc<tokio::sync::watch::Sender<ServerState>>,

    /// Exit notification channel receiver.
    pub(super) exit_rx: Option<tokio::sync::mpsc::UnboundedReceiver<super::exit::ExitInfo>>,

    /// Exit notification channel sender.
    #[expect(dead_code)]
    pub(super) exit_tx: Option<tokio::sync::mpsc::UnboundedSender<super::exit::ExitInfo>>,

    /// Broadcast channel for exit notifications (multi-consumer).
    pub(crate) exit_broadcast_tx: Option<tokio::sync::broadcast::Sender<super::exit::ExitInfo>>,
}

#[derive(serde::Deserialize)]
pub(crate) struct HealthResponse {
    pub(crate) loaded: bool,
}

impl ServerHandle {
    pub async fn create(config: &super::super::config::ServerConfig) -> Result<Self, BridgeError> {
        if let Some(ref existing_url) = config.existing_polystrata {
            super::connect::create_connected(config, existing_url).await
        } else {
            super::spawn::create_spawned(config).await
        }
    }
}

