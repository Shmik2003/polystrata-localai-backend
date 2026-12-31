//! Shared fixture for `grpc_load_model` integration tests.

mod validate;
mod engine;
mod options;
mod engine_type;


use strata_localai_backend::grpc::server::BackendServiceImpl;
use strata_localai_backend::server_manager::ServerManager;

/// Create a `BackendServiceImpl` with a fresh `ServerManager`.
#[must_use]
pub fn make_service() -> BackendServiceImpl {
    BackendServiceImpl::new(ServerManager::new())
}
