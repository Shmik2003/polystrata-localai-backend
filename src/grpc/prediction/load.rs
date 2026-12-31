//! Load model implementation.

use tonic::{Request, Response, Status};

use super::BackendServiceImpl;
use crate::backend;

pub(crate) async fn load_model_impl(
    service: &BackendServiceImpl,
    request: Request<backend::ModelOptions>,
) -> Result<Response<backend::Result>, Status> {
    let opts = request.into_inner();

    tracing::info!(
        model = %opts.model,
        model_path = %opts.model_path,
        model_file = %opts.model_file,
        context_size = opts.context_size,
        ngpu_layers = opts.ngpu_layers,
        threads = opts.threads,
        options_count = opts.options.len(),
        "LoadModel called by LocalAI"
    );

    // Validate required fields
    if opts.model.is_empty() {
        return Err(Status::invalid_argument(
            "Model name is required".to_string(),
        ));
    }
    if opts.model_path.is_empty() {
        return Err(Status::invalid_argument(
            "ModelPath is required".to_string(),
        ));
    }
    if opts.model_file.is_empty() {
        return Err(Status::invalid_argument(
            "ModelFile is required".to_string(),
        ));
    }

    let mut manager = service.server_manager.lock().await;

    match manager.register_and_load(&opts).await {
        Ok(()) => Ok(Response::new(backend::Result {
            success: true,
            message: format!("Model '{}' loaded successfully", opts.model),
        })),
        Err(e) => Err(e.into()),
    }
}
