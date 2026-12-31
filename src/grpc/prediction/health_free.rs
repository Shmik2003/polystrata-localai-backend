//! Health check and free (unload) implementations.

use tonic::{Request, Response, Status};

use super::BackendServiceImpl;
use crate::backend;

pub(crate) async fn health_impl(
    _service: &BackendServiceImpl,
    _request: Request<backend::HealthMessage>,
) -> Result<Response<backend::Reply>, Status> {
    tracing::debug!("Health check requested");
    Ok(Response::new(backend::Reply {
        message: b"OK".to_vec(),
        ..Default::default()
    }))
}

pub(crate) async fn free_impl(
    service: &BackendServiceImpl,
    _request: Request<backend::HealthMessage>,
) -> Result<Response<backend::Result>, Status> {
    let mut manager = service.server_manager.lock().await;

    match manager.unload_model().await {
        Ok(()) => Ok(Response::new(backend::Result {
            success: true,
            message: "Model unloaded successfully".to_string(),
        })),
        Err(e) => Err(Status::internal(format!("Failed to free model: {e}"))),
    }
}
