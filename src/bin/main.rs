#![allow(clippy::result_large_err)]

use std::net::SocketAddr;
use std::sync::Arc;

use clap::Parser;
use strata_localai_backend::server_manager::{handle::ExitInfo, HealthMonitor, ServerManager};
use tokio::signal;
use tokio::sync::broadcast;
use tracing::{debug, error, info, warn};

/// Response from the PolyStrata server health endpoint.
#[derive(Debug, serde::Deserialize)]
struct HealthResponse {
    loaded: bool,
}

#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Args {
    #[arg(short, long, default_value = "0.0.0.0:50051")]
    addr: String,
}

#[tokio::main]
async fn main() {
    // Set up file logging
    let log_file = std::env::var("LOG_FILE").unwrap_or_else(|_| "server.log".to_string());

    let file_appender = tracing_appender::rolling::never(std::path::Path::new("."), &log_file);
    let (non_blocking, file_guard) = tracing_appender::non_blocking(file_appender);

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(non_blocking)
        .init();

    // Keep the guard alive for the lifetime of the process
    let _file_guard = file_guard;

    // Create an empty ServerManager — models registered on demand via register_and_load()
    let server_manager = ServerManager::new();

    // Wrap in Arc<Mutex<>> for shared access between gRPC service and health monitor
    let shared_manager: Arc<tokio::sync::Mutex<ServerManager>> =
        Arc::new(tokio::sync::Mutex::new(server_manager));

    // Create gRPC service with shared manager
    let service = strata_localai_backend::grpc::server::BackendServiceImpl::new_with_shared_manager(
        shared_manager.clone(),
    );

    // TODO: передаётся адрес через --addr, надо реализовать через Clap
    // Bind to address
    // let listen_addr = std::env::var("LISTEN_ADDR").unwrap_or_else(|_| "0.0.0.0:50051".to_string());
    let args = Args::parse();
    let listen_addr = args.addr;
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

    let health_client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(health_check_timeout))
        .connect_timeout(std::time::Duration::from_secs(health_check_timeout))
        .build()
        .expect("failed to build health check client");

    tokio::spawn(async move {
        let mut check_count = 0u64;
        #[allow(unused_assignments)]
        let mut exit_rx: Option<broadcast::Receiver<ExitInfo>> = None;

        loop {
            // Get a fresh exit receiver before each select
            exit_rx = health_monitor.exit_receiver().await;

            tokio::select! {
                // Priority 1: Exit notification — react immediately
                result = async {
                    if let Some(ref mut rx) = exit_rx {
                        rx.recv().await
                    } else {
                        // No active server; return a dummy error so select picks the other branch
                        Err(broadcast::error::RecvError::Lagged(0))
                    }
                } => {
                    match result {
                        Ok(exit_info) => {
                            if !exit_info.was_clean {
                                warn!(
                                    exit_code = exit_info.exit_code,
                                    signal = ?exit_info.signal,
                                    "PolyStrata server exited. Triggering immediate restart."
                                );
                                let mut mgr = health_monitor.manager.lock().await;
                                if let Err(e) = mgr.auto_restart(health_check_timeout as f64).await {
                                    error!(error = %e, "Auto-restart after exit failed");
                                }
                            }
                            // Loop continues, re-subscribes at top
                            continue;
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => {
                            // No receiver — fall through to interval
                        }
                        Err(broadcast::error::RecvError::Closed) => {
                            debug!("Exit broadcast channel closed");
                        }
                    }
                }
                // Priority 2: Periodic health check (fallback)
                _ = tokio::time::sleep(std::time::Duration::from_secs(health_check_interval)) => {
                    check_count += 1;

                    if let Some((_name, handle)) = health_monitor.active_server().await {
                        let health_url = handle.health_url.clone();
                        match health_client.get(&health_url).send().await {
                            Ok(resp) if resp.status().is_success() => {
                                let body: HealthResponse = resp.json().await.unwrap_or_else(|e| {
                                    warn!(error = %e, health_url = %health_url, "Failed to parse health response");
                                    HealthResponse { loaded: false }
                                });
                                if body.loaded {
                                    if check_count % 60 == 0 {
                                        debug!(health_url = %health_url, "Health check passed (periodic)");
                                    }
                                }
                            }
                            Ok(_) => {
                                error!(health_url = %health_url, "Health check failed, attempting restart");
                                let mut mgr = health_monitor.manager.lock().await;
                                if let Err(e) = mgr.auto_restart(health_check_timeout as f64).await {
                                    error!(health_url = %health_url, error = %e, "Auto-restart failed");
                                }
                            }
                            Err(e) => {
                                error!(health_url = %health_url, error = %e, "Health check connection error");
                                let mut mgr = health_monitor.manager.lock().await;
                                if let Err(e) = mgr.auto_restart(health_check_timeout as f64).await {
                                    error!(health_url = %health_url, error = %e, "Auto-restart failed");
                                }
                            }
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
