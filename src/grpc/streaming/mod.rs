//! Streaming RPC helpers: stub types, event processing, and `predict_stream`.

mod constants;
mod end;
mod event;
mod handler;

pub use constants::{
    AudioToAudioStreamStream, AudioTranscriptionLiveStream, AudioTranscriptionStreamStream,
    AudioTransformStreamStream, FineTuneProgressStream, ForwardStream, PredictStreamStream,
    PredictStreamStreamReal, QuantizationProgressStream, TTSStreamStream,
};
pub(crate) use handler::predict_stream_impl;
