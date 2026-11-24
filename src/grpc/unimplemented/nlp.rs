//! NLP UNIMPLEMENTED RPCs.

use crate::backend;
use tonic::{Request, Response, Status};

pub(crate) async fn token_classify_impl(
    _request: Request<backend::TokenClassifyRequest>,
) -> Result<Response<backend::TokenClassifyResponse>, Status> {
    Err(Status::unimplemented(
        "TokenClassify: pure LLM backend, no NER engine",
    ))
}

pub(crate) async fn vad_impl(
    _request: Request<backend::VadRequest>,
) -> Result<Response<backend::VadResponse>, Status> {
    Err(Status::unimplemented(
        "VAD: pure LLM backend, no voice activity detection engine",
    ))
}

pub(crate) async fn diarize_impl(
    _request: Request<backend::DiarizeRequest>,
) -> Result<Response<backend::DiarizeResponse>, Status> {
    Err(Status::unimplemented(
        "Diarize: pure LLM backend, no speaker diarization engine",
    ))
}
