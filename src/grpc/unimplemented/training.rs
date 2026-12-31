//! Training UNIMPLEMENTED RPCs.

use super::super::streaming::FineTuneProgressStream;
use crate::backend;
use tonic::{Request, Response, Status};

pub(crate) async fn start_fine_tune_impl(
    _request: Request<backend::FineTuneRequest>,
) -> Result<Response<backend::FineTuneJobResult>, Status> {
    Err(Status::unimplemented(
        "StartFineTune: pure LLM backend, no training engine",
    ))
}

pub(crate) async fn fine_tune_progress_impl(
    _request: Request<backend::FineTuneProgressRequest>,
) -> Result<Response<FineTuneProgressStream>, Status> {
    Err(Status::unimplemented(
        "FineTuneProgress: pure LLM backend, no training engine",
    ))
}

pub(crate) async fn stop_fine_tune_impl(
    _request: Request<backend::FineTuneStopRequest>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented(
        "StopFineTune: pure LLM backend, no training engine",
    ))
}

pub(crate) async fn list_checkpoints_impl(
    _request: Request<backend::ListCheckpointsRequest>,
) -> Result<Response<backend::ListCheckpointsResponse>, Status> {
    Err(Status::unimplemented(
        "ListCheckpoints: pure LLM backend, no training engine",
    ))
}
