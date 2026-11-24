//! Media generation UNIMPLEMENTED RPCs.

use crate::backend;
use tonic::{Request, Response, Status};

pub(crate) async fn generate_image_impl(
    _request: Request<backend::GenerateImageRequest>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented(
        "GenerateImage: pure LLM backend, no image generation engine",
    ))
}

pub(crate) async fn upscale_image_impl(
    _request: Request<backend::UpscaleImageRequest>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented(
        "UpscaleImage: pure LLM backend, no image upscaling engine",
    ))
}

pub(crate) async fn generate_video_impl(
    _request: Request<backend::GenerateVideoRequest>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented(
        "GenerateVideo: pure LLM backend, no video generation engine",
    ))
}

pub(crate) async fn generate3_d_impl(
    _request: Request<backend::Generate3DRequest>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented(
        "Generate3D: pure LLM backend, no 3D generation engine",
    ))
}

pub(crate) async fn animate3_d_impl(
    _request: Request<backend::Animate3DRequest>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented(
        "Animate3D: pure LLM backend, no 3D animation engine",
    ))
}

pub(crate) async fn sound_generation_impl(
    _request: Request<backend::SoundGenerationRequest>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented(
        "SoundGeneration: pure LLM backend, no audio engine",
    ))
}
