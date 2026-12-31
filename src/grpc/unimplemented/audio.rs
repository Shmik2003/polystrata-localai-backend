//! Audio UNIMPLEMENTED RPCs.

use super::super::streaming::{AudioToAudioStreamStream, AudioTransformStreamStream};
use crate::backend;
use tonic::{Request, Response, Status, Streaming};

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
