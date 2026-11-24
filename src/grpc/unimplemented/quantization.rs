//! Quantization UNIMPLEMENTED RPCs.

use super::super::streaming::QuantizationProgressStream;
use crate::backend;
use tonic::{Request, Response, Status};

pub(crate) async fn start_quantization_impl(
    _request: Request<backend::QuantizationRequest>,
) -> Result<Response<backend::QuantizationJobResult>, Status> {
    Err(Status::unimplemented(
        "StartQuantization: pure LLM backend, no quantization engine",
    ))
}

pub(crate) async fn quantization_progress_impl(
    _request: Request<backend::QuantizationProgressRequest>,
) -> Result<Response<QuantizationProgressStream>, Status> {
    Err(Status::unimplemented(
        "QuantizationProgress: pure LLM backend, no quantization engine",
    ))
}

pub(crate) async fn stop_quantization_impl(
    _request: Request<backend::QuantizationStopRequest>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented(
        "StopQuantization: pure LLM backend, no quantization engine",
    ))
}
