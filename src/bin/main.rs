#![allow(clippy::result_large_err)]

use std::net::SocketAddr;
use std::sync::Arc;

use strata_localai_backend::config;
use strata_localai_backend::server_manager::{HealthMonitor, ServerManager};
use strata_localai_backend::model_registry;
use tokio::signal;
use tracing::{info, warn};

#[tokio::main]
async fn main() {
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

    // Set up file logging
    let log_file = std::env::var("LOG_FILE")
        .unwrap_or_else(|_| "server.log".to_string());

    let file_appender = tracing_appender::rolling::never(
        std::path::Path::new("."),
        &log_file,
    );
    let (non_blocking, _file_guard) = tracing_appender::non_blocking(file_appender);

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(non_blocking)
        .init();

    // Keep the guard alive for the lifetime of the process
    let _file_guard = _file_guard;

    // Initialize model registry with glob-based auto-discovery
    let polystrata_dir = std::env::var("POLYSTRATA_DIR")
        .unwrap_or_else(|_| ".".to_string());
    let registry = Arc::new(model_registry::ModelRegistry::new(&polystrata_dir));

    // Build ServerManager from model configs
    let server_configs: Vec<config::ServerConfig> = multi_config
        .models
        .iter()
        .map(config::ServerConfig::from_model_config)
        .collect();
    let server_manager = ServerManager::new(server_configs);

    // Wrap in Arc<Mutex<>> for shared access between gRPC service and health monitor
    let shared_manager: Arc<tokio::sync::Mutex<ServerManager>> =
        Arc::new(tokio::sync::Mutex::new(server_manager));

    // Create gRPC service with shared manager
    let service =
        strata_localai_backend::grpc::server::BackendServiceImpl::new_with_shared_manager(
            shared_manager.clone(),
            registry.clone(),
        );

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

    // Start health monitoring task
    let health_check_interval = std::env::var("HEALTH_CHECK_INTERVAL")
        .unwrap_or_else(|_| "30".to_string())
        .parse::<u64>()
        .unwrap_or(30);

    let health_check_timeout = std::env::var("HEALTH_CHECK_TIMEOUT")
        .unwrap_or_else(|_| "10".to_string())
        .parse::<u64>()
        .unwrap_or(10);

    let health_monitor = HealthMonitor::new(shared_manager);

    tokio::spawn(async move {
        let mut interval =
            tokio::time::interval(std::time::Duration::from_secs(health_check_interval));
        loop {
            interval.tick().await;

            if let Some((_name, handle)) = health_monitor.active_server() {
                let health_url = handle.health_url.clone();
                match reqwest::get(&health_url).await {
                    Ok(resp) if resp.status().is_success() => {
                        let body = resp.text().await.unwrap_or_default();
                        if body.contains("\"loaded\"") && body.contains("true") {
                            tracing::debug!("Health check passed for {health_url}");
                        }
                        // If not loaded yet, keep polling (don't trigger restart)
                    }
                    Ok(_) => {
                        tracing::warn!("Health check failed, attempting restart...");
                        let mut mgr = health_monitor.manager.lock().await;
                        if let Err(e) = mgr.auto_restart(health_check_timeout as f64).await {
                            tracing::error!("Auto-restart failed: {e}");
                        }
                    }
                    Err(e) => {
                        tracing::error!("Health check connection error: {e}");
                        let mut mgr = health_monitor.manager.lock().await;
                        if let Err(e) = mgr.auto_restart(health_check_timeout as f64).await {
                            tracing::error!("Auto-restart failed: {e}");
                        }
                    }
                }
            }
        }
    });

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
