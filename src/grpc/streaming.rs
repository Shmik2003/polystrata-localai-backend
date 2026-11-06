//! Streaming RPC helpers: stub_stream! macro, stub stream types, and predict_stream.

use std::pin::Pin;
use std::task::{Context, Poll};

use futures::stream::Stream;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

use super::helpers::{build_chat_request, SSE_CHANNEL_SIZE};
use super::BackendServiceImpl;
use crate::backend;
use tracing::{debug, error, info, warn};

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
    Pin<Box<dyn Stream<Item = Result<backend::Reply, Status>> + Send>>;

/// Type alias used as the associated type on the Backend trait.
/// This is the only real streaming type; all other stream types are stubs.
pub type PredictStreamStream = Pin<Box<dyn Stream<Item = Result<backend::Reply, Status>> + Send>>;

/// SSE streaming chat completion with OpenAI path.
pub(crate) async fn predict_stream_impl(
    service: &BackendServiceImpl,
    request: Request<backend::PredictOptions>,
) -> Result<Response<PredictStreamStreamReal>, Status> {
    let opts = request.into_inner();
    use super::helpers::MAX_TOOL_CALLS;
    if !opts.tools.is_empty() {
        if let Ok(tools_val) = serde_json::from_str::<serde_json::Value>(&opts.tools) {
            if let Some(tools_arr) = tools_val.as_array() {
                if tools_arr.len() as u32 > MAX_TOOL_CALLS {
                    return Err(Status::invalid_argument(format!(
                        "Tool call limit exceeded (max 8): {}",
                        tools_arr.len()
                    )));
                }
            }
        }
    }

    // Check if the server has crashed (exit code captured by watcher task)
    let manager = service.server_manager.lock().await;
    if let Some(exit_info) = manager.get_server_crash_info().await {
        if !exit_info.was_clean {
            let status_msg = if let Some(signal) = exit_info.signal {
                format!(
                    "PolyStrata server killed by signal {} (exit code {})",
                    signal,
                    exit_info.exit_code
                )
            } else {
                format!(
                    "PolyStrata server exited with code {}",
                    exit_info.exit_code
                )
            };
            drop(manager);
            warn!(
                exit_code = exit_info.exit_code,
                signal = ?exit_info.signal,
                "Server crashed. Returning UNAVAILABLE to LocalAI (streaming)."
            );
            return Err(Status::unavailable(status_msg));
        }
    }

    let http_client = manager.get_http_client().await?;
    let start = std::time::Instant::now();
    drop(manager);
    let (tx, rx) = mpsc::channel(SSE_CHANNEL_SIZE);
    let tx_guard = tx.clone();
    tokio::spawn(async move {
        let prompt_processing_ms = start.elapsed().as_secs_f64() * 1000.0;
        let mut chunk_count = 0u32;
        let chat_req = build_chat_request(&opts, true);
        let mut stream_rx = match http_client.chat_completion_stream(&chat_req).await {
            Ok(rx) => rx,
            Err(e) => {
                error!(error = %e, "OpenAI HTTP request failed");
                let _ = tx_guard
                    .send(Err(Status::internal(format!("HTTP request failed: {}", e))))
                    .await;
                return;
            }
        };
        let mut total_completion_tokens = 0i32;
        let mut total_prompt_tokens = 0i32;
        loop {
            let chunk_result = tokio::select! {
                chunk = stream_rx.recv() => chunk,
                _ = tx_guard.closed() => {
                    info!(total_chunks = chunk_count, "OpenAI stream cancelled by client");
                    break;
                }
            };
            match chunk_result {
                Some(Ok(chunk)) => {
                    if let Some(usage) = &chunk.usage {
                        total_prompt_tokens = usage.prompt_tokens.unwrap_or(0) as i32;
                        total_completion_tokens = usage.completion_tokens.unwrap_or(0) as i32;
                    }
                    for choice in &chunk.choices {
                        let delta = &choice.delta;

                        // Build a single ChatDelta per chunk that contains all
                        // tool-call deltas.  LocalAI's C++ parser expects one
                        // ChatDelta per Reply; sending multiple ChatDelta entries
                        // caused the parser to only surface the first one, making
                        // subsequent tool calls appear empty.
                        let mut tool_call_deltas: Vec<backend::ToolCallDelta> =
                            Vec::new();
                        if let Some(tool_calls) = &delta.tool_calls {
                            for (i, tc) in tool_calls.iter().enumerate() {
                                let tc_id = tc.id.as_deref().unwrap_or("");
                                let tc_name = tc
                                    .function
                                    .as_ref()
                                    .and_then(|f| f.name.as_deref())
                                    .unwrap_or("");
                                let tc_args = tc
                                    .function
                                    .as_ref()
                                    .and_then(|f| f.arguments.as_deref())
                                    .unwrap_or("");
                                debug!(
                                    tc_index = i,
                                    tc_id = %tc_id,
                                    tc_name = %tc_name,
                                    tc_args_len = tc_args.len(),
                                    "Tool call from OpenAI stream"
                                );
                                tool_call_deltas.push(backend::ToolCallDelta {
                                    index: i as i32,
                                    id: tc_id.to_string(),
                                    name: tc_name.to_string(),
                                    arguments: tc_args.to_string(),
                                });
                            }
                        }

                        let content = delta.content.clone().unwrap_or_default();
                        let token_generation_ms = if total_completion_tokens > 0 {
                            (start.elapsed().as_secs_f64() - prompt_processing_ms) * 1000.0
                        } else {
                            0.0
                        };
                        let reply = backend::Reply {
                            message: content.clone().into_bytes(),
                            tokens: 1,
                            timing_prompt_processing: prompt_processing_ms,
                            timing_token_generation: token_generation_ms,
                            chat_deltas: vec![backend::ChatDelta {
                                content,
                                reasoning_content: String::new(),
                                tool_calls: tool_call_deltas,
                            }],
                            ..Default::default()
                        };
                        if tx_guard.send(Ok(reply)).await.is_err() {
                            break;
                        }
                        chunk_count += 1;
                        if chunk_count % 100 == 0 {
                            debug!(chunk_count, "OpenAI stream progress (100 chunks)");
                        }
                    }
                }
                Some(Err(e)) => {
                    error!(error = %e, chunk_count, "OpenAI stream chunk error");
                    let _ = tx_guard
                        .send(Err(Status::internal(format!("Stream error: {}", e))))
                        .await;
                    break;
                }
                None => {
                    info!(total_chunks = chunk_count, "OpenAI stream completed");
                    break;
                }
            }
        }
        let _ = (
            total_prompt_tokens,
            total_completion_tokens,
            start.elapsed(),
        );
    });
    let stream = ReceiverStream::new(rx);
    drop(tx);
    Ok(Response::new(Box::pin(stream)))
}
