//! Server handle mode: spawned (subprocess) or connected (external HTTP).

/// Mode of a `PolyStrata` server handle.
#[derive(Debug, Clone)]
pub enum ServerHandleMode {
    /// A locally-spawned subprocess.
    Spawned(ServerHandleSpawned),
    /// An externally-managed HTTP server we connect to.
    Connected {
        /// Base URL of the external server (e.g. "http://host:port").
        base_url: String,
    },
    /// A locally-spawned mock server (--engine mock).
    Mock {
        /// Base URL of the mock server (e.g. "<http://127.0.0.1:8095>").
        base_url: String,
    },
}

impl ServerHandleMode {
    /// Returns true if this handle is connected to an external server.
    #[must_use]
    pub fn is_connected(&self) -> bool {
        matches!(self, Self::Connected { .. })
    }

    /// Returns the base URL if connected to an external server.
    #[must_use]
    pub fn connected_url(&self) -> Option<&str> {
        match self {
            Self::Connected { base_url } => Some(base_url),
            _ => None,
        }
    }
}

/// Opaque wrapper for spawned subprocess state.
///
/// This type exists solely to distinguish `Spawned` from `Connected` at the type level.
/// Actual subprocess state lives in `ServerHandle` fields that are shared across modes.
#[derive(Debug, Clone)]
pub struct ServerHandleSpawned;

#[cfg(test)]
mod tests;
