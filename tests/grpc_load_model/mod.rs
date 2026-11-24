//! Shared fixture for grpc_load_model integration tests.

mod validate;
mod engine;
mod options;
mod engine_type;

use std::collections::HashMap;

use strata_localai_backend::backend;
use strata_localai_backend::backend::backend_server::Backend;
use strata_localai_backend::grpc::server::BackendServiceImpl;
use strata_localai_backend::server_manager::ServerManager;
use tonic::Request;

/// Create a BackendServiceImpl with a fresh ServerManager.
pub fn make_service() -> BackendServiceImpl {
    BackendServiceImpl::new(ServerManager::new())
}
