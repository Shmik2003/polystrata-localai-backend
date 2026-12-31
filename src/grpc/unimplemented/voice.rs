//! Voice-related UNIMPLEMENTED RPCs.

use crate::backend;
use tonic::{Request, Response, Status};

pub(crate) async fn voice_verify_impl(
    _request: Request<backend::VoiceVerifyRequest>,
) -> Result<Response<backend::VoiceVerifyResponse>, Status> {
    Err(Status::unimplemented(
        "VoiceVerify: pure LLM backend, no speaker recognition engine",
    ))
}

pub(crate) async fn voice_analyze_impl(
    _request: Request<backend::VoiceAnalyzeRequest>,
) -> Result<Response<backend::VoiceAnalyzeResponse>, Status> {
    Err(Status::unimplemented(
        "VoiceAnalyze: pure LLM backend, no speaker recognition engine",
    ))
}

pub(crate) async fn voice_embed_impl(
    _request: Request<backend::VoiceEmbedRequest>,
) -> Result<Response<backend::VoiceEmbedResponse>, Status> {
    Err(Status::unimplemented(
        "VoiceEmbed: pure LLM backend, no speaker recognition engine",
    ))
}
