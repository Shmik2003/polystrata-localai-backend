//! Text and status UNIMPLEMENTED RPCs.

use crate::backend;
use tonic::{Request, Response, Status};

pub(crate) async fn tokenize_string_impl(
    _request: Request<backend::PredictOptions>,
) -> Result<Response<backend::TokenizationResponse>, Status> {
    Err(Status::unimplemented(
        "TokenizeString: pure LLM backend, no tokenizer",
    ))
}

pub(crate) async fn detokenize_impl(
    _request: Request<backend::DetokenizeRequest>,
) -> Result<Response<backend::DetokenizeResponse>, Status> {
    Err(Status::unimplemented(
        "Detokenize: pure LLM backend, no tokenizer",
    ))
}

pub(crate) async fn status_impl(
    _request: Request<backend::HealthMessage>,
) -> Result<Response<backend::StatusResponse>, Status> {
    Err(Status::unimplemented("Status: use Health RPC instead"))
}
