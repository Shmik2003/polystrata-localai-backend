//! Streaming constants: stub stream types and type aliases.

use std::pin::Pin;
use std::task::{Context, Poll};

use futures::stream::Stream;

use crate::backend;

/// Generate a placeholder stream type that always yields Pending.
macro_rules! stub_stream {
    ($name:ident, $item:ty) => {
        pub struct $name {
            _marker: std::marker::PhantomData<$item>,
        }
        impl Stream for $name {
            type Item = Result<$item, tonic::Status>;
            fn poll_next(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
                Poll::Pending
            }
        }
        impl Default for $name {
            fn default() -> Self {
                Self {
                    _marker: std::marker::PhantomData,
                }
            }
        }
    };
}

stub_stream!(
    AudioTranscriptionStreamStream,
    backend::TranscriptStreamResponse
);
stub_stream!(
    AudioTranscriptionLiveStream,
    backend::TranscriptLiveResponse
);
stub_stream!(TTSStreamStream, backend::Reply);
stub_stream!(
    AudioTransformStreamStream,
    backend::AudioTransformFrameResponse
);
stub_stream!(AudioToAudioStreamStream, backend::AudioToAudioResponse);
stub_stream!(FineTuneProgressStream, backend::FineTuneProgressUpdate);
stub_stream!(
    QuantizationProgressStream,
    backend::QuantizationProgressUpdate
);
stub_stream!(ForwardStream, backend::ForwardReply);

/// The real streaming type used as the associated type on the Backend trait.
pub type PredictStreamStreamReal =
    Pin<Box<dyn Stream<Item = Result<backend::Reply, tonic::Status>> + Send>>;

/// Type alias used as the associated type on the Backend trait.
/// This is the only real streaming type; all other stream types are stubs.
pub type PredictStreamStream = Pin<Box<dyn Stream<Item = Result<backend::Reply, tonic::Status>> + Send>>;
