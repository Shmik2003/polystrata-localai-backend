//! Audio transcription and TTS UNIMPLEMENTED RPCs.

use super::super::streaming::{
    AudioTranscriptionLiveStream, AudioTranscriptionStreamStream, TTSStreamStream,
};
use crate::backend;
use tonic::{Request, Response, Status, Streaming};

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
