//! Misc UNIMPLEMENTED RPCs: vision, detection, face, export, forward.

use super::super::streaming::ForwardStream;
use crate::backend;
use tonic::{Request, Response, Status, Streaming};

pub(crate) async fn detect_impl(
    _request: Request<backend::DetectOptions>,
) -> Result<Response<backend::DetectResponse>, Status> {
    Err(Status::unimplemented(
        "Detect: pure LLM backend, no detection engine",
    ))
}

pub(crate) async fn sound_detection_impl(
    _request: Request<backend::SoundDetectionRequest>,
) -> Result<Response<backend::SoundDetectionResponse>, Status> {
    Err(Status::unimplemented(
        "SoundDetection: pure LLM backend, no audio engine",
    ))
}

pub(crate) async fn depth_impl(
    _request: Request<backend::DepthRequest>,
) -> Result<Response<backend::DepthResponse>, Status> {
    Err(Status::unimplemented(
        "Depth: pure LLM backend, no depth estimation engine",
    ))
}

pub(crate) async fn face_verify_impl(
    _request: Request<backend::FaceVerifyRequest>,
) -> Result<Response<backend::FaceVerifyResponse>, Status> {
    Err(Status::unimplemented(
        "FaceVerify: pure LLM backend, no face recognition engine",
    ))
}

pub(crate) async fn face_analyze_impl(
    _request: Request<backend::FaceAnalyzeRequest>,
) -> Result<Response<backend::FaceAnalyzeResponse>, Status> {
    Err(Status::unimplemented(
        "FaceAnalyze: pure LLM backend, no face recognition engine",
    ))
}

pub(crate) async fn export_model_impl(
    _request: Request<backend::ExportModelRequest>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented(
        "ExportModel: pure LLM backend, no model export",
    ))
}

pub(crate) async fn forward_impl(
    _request: Request<Streaming<backend::ForwardRequest>>,
) -> Result<Response<ForwardStream>, Status> {
    Err(Status::unimplemented(
        "Forward: pure LLM backend, not a cloud proxy",
    ))
}
