//! Streaming RPC helpers: stub_stream! macro, stub stream types.

use std::pin::Pin;
use std::task::{Context, Poll};

use futures::stream::Stream;
use tonic::Status;
use crate::backend;

/// The real streaming type used as the associated type on the Backend trait.
///
/// This is a boxed pin stream that yields `Result<backend::Reply, Status>`.
pub type PredictStreamStreamReal =
    Pin<Box<dyn Stream<Item = Result<backend::Reply, Status>> + Send>>;

/// Generate a placeholder stream type that always yields Pending.
///
/// Used for all streaming RPCs that are not yet implemented.
macro_rules! stub_stream {
    ($name:ident, $item:ty) => {
        pub struct $name {
            _marker: std::marker::PhantomData,
        }

        impl Stream for $name {
            type Item = std::result::Result;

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

stub_stream!(PredictStreamStream, backend::Reply);
stub_stream!(AudioTranscriptionStreamStream, backend::TranscriptStreamResponse);
stub_stream!(AudioTranscriptionLiveStream, backend::TranscriptLiveResponse);
stub_stream!(TTSStreamStream, backend::Reply);
stub_stream!(AudioTransformStreamStream, backend::AudioTransformFrameResponse);
stub_stream!(AudioToAudioStreamStream, backend::AudioToAudioResponse);
stub_stream!(FineTuneProgressStream, backend::FineTuneProgressUpdate);
stub_stream!(QuantizationProgressStream, backend::QuantizationProgressUpdate);
stub_stream!(ForwardStream, backend::ForwardReply);
