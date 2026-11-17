//! Mock server RAII guard for integration tests.
//!
//! Spawns a PolyStrata server with `--engine mock` and provides
//! a [`ServerManager`](super::ServerManager) configured to connect to it.
//!
//! This module is public so integration tests in `tests/` can use
//! [`MockServerGuard`] to exercise the full gRPC → server spawn → HTTP → response
//! parsing pipeline without requiring a GPU or real model.

use std::net::TcpListener;

use crate::error::BridgeError;
use crate::server_manager::ServerManager;
use crate::server_manager::ServerConfig;
use crate::server_manager::ServerHandle;

/// Error returned by [`MockServerGuard::try_new_single`] and [`try_new_multi`]
/// when mock engine prerequisites (Python, PolyStrata) are unavailable.
#[derive(Debug, Clone)]
pub struct MockServerError;

impl std::fmt::Display for MockServerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Mock engine prerequisites not met")
    }
}

impl std::error::Error for MockServerError {}

/// A RAII guard that manages a mock PolyStrata server lifecycle.
///
/// When dropped, it unloads the model which terminates the mock server process.
pub struct MockServerGuard {
    /// The server manager with the mock model registered and loaded.
    pub manager: ServerManager,
    /// The port the mock server is listening on.
    pub port: u16,
}

impl MockServerGuard {
    /// Create a mock server with a single response script.
    ///
    /// Returns [`BridgeError::MockUnavailable`] if Python or PolyStrata is not available.
    pub async fn new_single(script: &str) -> Result<Self, BridgeError> {
        Self::new_multi(vec![script.to_string()]).await
    }

    /// Create a mock server with multiple response scripts (round-robin).
    ///
    /// Returns [`BridgeError::MockUnavailable`] if Python or PolyStrata is not available.
    pub async fn new_multi(scripts: Vec<String>) -> Result<Self, BridgeError> {
        // 1. Check Python availability
        let python = std::env::var("STRATA_MOCK_PYTHON")
            .unwrap_or_else(|_| "python3".to_string());
        let status = std::process::Command::new(&python)
            .arg("--version")
            .output();
        if status.is_err() || !status.as_ref().unwrap().status.success() {
            return Err(BridgeError::MockUnavailable(format!(
                "Python not found or failed: {}. Set STRATA_MOCK_PYTHON to override.",
                python
            )));
        }

        // 2. Find PolyStrata root
        let root = std::env::var("STRATA_MOCK_ROOT").unwrap_or_else(|_| {
            crate::server_manager::resolve_engine_cwd("polystrata")
        });
        let server_py = std::path::Path::new(&root).join("serve").join("server.py");
        if !server_py.exists() {
            return Err(BridgeError::MockUnavailable(format!(
                "PolyStrata server.py not found at {}. Set STRATA_MOCK_ROOT to override.",
                root
            )));
        }

        // 3. Pick a free port (keep listener alive to hold the port)
        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|e| BridgeError::MockUnavailable(format!("Failed to bind free port: {e}")))?;
        let port = listener.local_addr().unwrap().port();
        // NOTE: do NOT drop(listener) here — keep it alive through ServerHandle::create()

        // 4. Construct ServerConfig with mock settings
        let config = ServerConfig {
            model_name: "mock-test".to_string(),
            model_file: "/tmp/mock/model.gguf".to_string(),
            port,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 10.0, // Short timeout for mock
            env: std::collections::HashMap::new(),
            engine: "polystrata".to_string(),
            context_length: 8192,
            gpu_id: 0,
            reasoning_budget_tokens: None,
            threads: 1,
            batch_size: 1,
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
            engine_type: "polystrata".to_string(),
            default_sampling: std::collections::HashMap::new(),
            raw_args: std::collections::HashMap::new(),
            python_exe: python,
            server_script: format!("{}/serve/server.py", root),
            existing_polystrata: None,
            mock_scripts: Some(scripts),
            mock_lazy: false,
            enforce_engine: None,
        };

        // 5. Spawn the mock server via ServerHandle
        let handle =
            ServerHandle::create(&config).await.map_err(|e| {
                BridgeError::MockUnavailable(format!("Failed to spawn mock server: {e}"))
            })?;

        // Server is now bound and healthy. Safe to release our reserve.
        drop(listener);

        // 6. Register with ServerManager
        let mut manager = ServerManager::new();
        manager.register_handle(config.model_name.clone(), config, handle);

        Ok(Self { manager, port })
    }

    /// Create a mock server with a single response script, returning `Err(MockServerError)`
    /// when Python or PolyStrata is unavailable (for test-skip ergonomics).
    ///
    /// Use this in tests to avoid repeating the skip pattern:
    /// ```ignore
    /// let guard = MockServerGuard::try_new_single("response").await
    ///     .map_err(|_| { eprintln!("SKIP"); return; })?;
    /// ```
    pub async fn try_new_single(script: &str) -> Result<Self, MockServerError> {
        match Self::new_single(script).await {
            Ok(g) => Ok(g),
            Err(BridgeError::MockUnavailable(_)) => {
                eprintln!("SKIP: mock engine prerequisites not met");
                Err(MockServerError)
            }
            Err(e) => panic!("unexpected error creating mock server: {e}"),
        }
    }

    /// Create a mock server with multiple response scripts, returning `Err(MockServerError)`
    /// when prerequisites are unavailable.
    pub async fn try_new_multi(scripts: Vec<String>) -> Result<Self, MockServerError> {
        match Self::new_multi(scripts).await {
            Ok(g) => Ok(g),
            Err(BridgeError::MockUnavailable(_)) => {
                eprintln!("SKIP: mock engine prerequisites not met");
                Err(MockServerError)
            }
            Err(e) => panic!("unexpected error creating mock server: {e}"),
        }
    }
}

impl Drop for MockServerGuard {
    fn drop(&mut self) {
        // Unload model (which terminates the mock server)
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build tokio runtime for drop");
        let _ = rt.block_on(self.manager.unload_model());
    }
}
