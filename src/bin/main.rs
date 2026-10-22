#![allow(clippy::result_large_err)]

use std::net::SocketAddr;

use strata_localai_backend::config;
use strata_localai_backend::engine_manager::EngineManager;
use strata_localai_backend::model_registry;
use tokio::signal;
use tracing::{info, warn};

#[tokio::main]
async fn main() {
    // Initialize tracing subscriber from RUST_LOG env var
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    // Parse configuration
    let config_path = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("CONFIG_PATH").ok())
        .unwrap_or_else(|| "models.json".to_string());

    info!("Loading configuration from: {config_path}");

    let multi_config = match config::MultiModelConfig::from_file(&config_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Failed to load config: {e}");
            std::process::exit(1);
        }
    };

    // Initialize model registry
    let _registry = model_registry::ModelRegistry::new(multi_config.clone());

    // Create gRPC service
    let engine_manager = EngineManager::new(multi_config);
    let service =
        strata_localai_backend::grpc::server::BackendServiceImpl::new(engine_manager);

    // Bind to address
    let listen_addr = std::env::var("LISTEN_ADDR")
        .unwrap_or_else(|_| "0.0.0.0:50051".to_string());
    let addr: SocketAddr = match listen_addr.parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Invalid listen address: {e}");
            std::process::exit(1);
        }
    };

    info!("Starting gRPC server on {addr}");

    let server = tonic::transport::Server::builder()
        .add_service(strata_localai_backend::backend::backend_server::BackendServer::new(service))
        .serve_with_shutdown(addr, shutdown_signal());

    if let Err(e) = server.await {
        warn!("gRPC server error: {e}");
        std::process::exit(1);
    }

    info!("Server shut down cleanly");
}

/// Wait for a shutdown signal (Ctrl-C or SIGTERM)
async fn shutdown_signal() {
    let ctrl_c = async {
        signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        signal::unix::signal(signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }

    info!("Shutdown signal received, draining...");
}
