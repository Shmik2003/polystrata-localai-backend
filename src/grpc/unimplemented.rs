//! All UNIMPLEMENTED RPC helpers — return Status::unimplemented.
//!
//! This is a pure LLM backend. The PolyStrata stack has no media, audio,
//! vision, fine-tuning, or quantization engines. Returning UNIMPLEMENTED
//! tells LocalAI to route these requests to backends that actually support them.

use super::streaming::{
    AudioTranscriptionLiveStream, AudioTranscriptionStreamStream, TTSStreamStream,
};
use crate::backend;
use tonic::{Request, Response, Status, Streaming};

// ==========================================================================
// Media RPCs — intentionally UNIMPLEMENTED
// ==========================================================================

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

// ==========================================================================
// Audio / Speech RPCs — intentionally UNIMPLEMENTED
// ==========================================================================

pub(crate) async fn audio_transcription_impl(
    _request: Request<backend::TranscriptRequest>,
) -> Result<Response<backend::TranscriptResult>, Status> {
    Err(Status::unimplemented(
        "AudioTranscription: pure LLM backend, no ASR engine",
    ))
}

pub(crate) async fn audio_transcription_stream_impl(
    _request: Request<backend::TranscriptRequest>,
) -> Result<Response<AudioTranscriptionStreamStream>, Status> {
    Err(Status::unimplemented(
        "AudioTranscriptionStream: pure LLM backend, no ASR engine",
    ))
}

pub(crate) async fn audio_transcription_live_impl(
    _request: Request<Streaming<backend::TranscriptLiveRequest>>,
) -> Result<Response<AudioTranscriptionLiveStream>, Status> {
    Err(Status::unimplemented(
        "AudioTranscriptionLive: pure LLM backend, no ASR engine",
    ))
}

pub(crate) async fn tts_impl(
    _request: Request<backend::TtsRequest>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented(
        "TTS: pure LLM backend, no speech synthesis engine",
    ))
}

pub(crate) async fn tts_stream_impl(
    _request: Request<backend::TtsRequest>,
) -> Result<Response<TTSStreamStream>, Status> {
    Err(Status::unimplemented(
        "TTSStream: pure LLM backend, no speech synthesis engine",
    ))
}

pub(crate) async fn sound_generation_impl(
    _request: Request<backend::SoundGenerationRequest>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented(
        "SoundGeneration: pure LLM backend, no audio engine",
    ))
}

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
