//! Remaining UNIMPLEMENTED RPCs: vision, fine-tuning, quantization, stores, etc.

use super::streaming::{
    AudioToAudioStreamStream, AudioTransformStreamStream, FineTuneProgressStream, ForwardStream,
    QuantizationProgressStream,
};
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

pub(crate) async fn stores_set_impl(
    _request: Request<backend::StoresSetOptions>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented("StoresSet is not yet implemented"))
}

pub(crate) async fn stores_delete_impl(
    _request: Request<backend::StoresDeleteOptions>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented("StoresDelete is not yet implemented"))
}

pub(crate) async fn stores_get_impl(
    _request: Request<backend::StoresGetOptions>,
) -> Result<Response<backend::StoresGetResult>, Status> {
    Err(Status::unimplemented("StoresGet is not yet implemented"))
}

pub(crate) async fn stores_find_impl(
    _request: Request<backend::StoresFindOptions>,
) -> Result<Response<backend::StoresFindResult>, Status> {
    Err(Status::unimplemented("StoresFind is not yet implemented"))
}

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

pub(crate) async fn audio_encode_impl(
    _request: Request<backend::AudioEncodeRequest>,
) -> Result<Response<backend::AudioEncodeResult>, Status> {
    Err(Status::unimplemented(
        "AudioEncode: pure LLM backend, no audio codec",
    ))
}

pub(crate) async fn audio_decode_impl(
    _request: Request<backend::AudioDecodeRequest>,
) -> Result<Response<backend::AudioDecodeResult>, Status> {
    Err(Status::unimplemented(
        "AudioDecode: pure LLM backend, no audio codec",
    ))
}

pub(crate) async fn audio_transform_impl(
    _request: Request<backend::AudioTransformRequest>,
) -> Result<Response<backend::AudioTransformResult>, Status> {
    Err(Status::unimplemented(
        "AudioTransform: pure LLM backend, no audio processing engine",
    ))
}

pub(crate) async fn audio_transform_stream_impl(
    _request: Request<Streaming<backend::AudioTransformFrameRequest>>,
) -> Result<Response<AudioTransformStreamStream>, Status> {
    Err(Status::unimplemented(
        "AudioTransformStream: pure LLM backend, no audio processing engine",
    ))
}

pub(crate) async fn audio_to_audio_stream_impl(
    _request: Request<Streaming<backend::AudioToAudioRequest>>,
) -> Result<Response<AudioToAudioStreamStream>, Status> {
    Err(Status::unimplemented(
        "AudioToAudioStream: pure LLM backend, no speech-to-speech engine",
    ))
}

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

pub(crate) async fn export_model_impl(
    _request: Request<backend::ExportModelRequest>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented(
        "ExportModel: pure LLM backend, no model export",
    ))
}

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

pub(crate) async fn forward_impl(
    _request: Request<Streaming<backend::ForwardRequest>>,
) -> Result<Response<ForwardStream>, Status> {
    Err(Status::unimplemented(
        "Forward: pure LLM backend, not a cloud proxy",
    ))
}
