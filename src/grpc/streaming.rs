//! Streaming RPC helpers: stub_stream! macro, stub stream types, and predict_stream.

use std::pin::Pin;
use std::task::{Context, Poll};

use futures::stream::Stream;
use genai::chat::ChatStreamEvent::{self, End};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

use super::BackendServiceImpl;
use super::helpers::{SSE_CHANNEL_SIZE, build_chat_options, build_chat_request};
use super::streaming_index_tracker::ToolCallIndexTracker;
use crate::backend;
use crate::server_manager::handle::ServerState;
use serde_json;
use tracing::{debug, error, info, warn};

/// Generate a placeholder stream type that always yields Pending.
macro_rules! stub_stream {
    ($name:ident, $item:ty) => {
        pub struct $name {
            _marker: std::marker::PhantomData<$item>,
        }
        impl Stream for $name {
            type Item = Result<$item, Status>;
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

/// SSE streaming chat completion with genai path.
pub(crate) async fn predict_stream_impl(
    service: &BackendServiceImpl,
    request: Request<backend::PredictOptions>,
) -> Result<Response<PredictStreamStreamReal>, Status> {
    let opts = request.into_inner();
    use super::helpers::MAX_TOOL_CALLS;
    if !opts.tools.is_empty()
        && let Ok(tools_val) = serde_json::from_str::<serde_json::Value>(&opts.tools)
        && let Some(tools_arr) = tools_val.as_array()
        && tools_arr.len() as u32 > MAX_TOOL_CALLS
    {
        return Err(Status::invalid_argument(format!(
            "Tool call limit exceeded (max {MAX_TOOL_CALLS}): {}",
            tools_arr.len()
        )));
    }

    // FAST PATH: reject immediately if engine is in Crashed state.
    let manager = service.server_manager.lock().await;
    if let Some((_, handle)) = manager.active_server()
        && handle.is_crashed()
    {
        let status_msg = match handle.crash_info() {
            Some(ref info) => format!(
                "PolyStrata server exited (code: {}, signal: {:?})",
                info.exit_code, info.signal
            ),
            None => "PolyStrata server is not available".to_string(),
        };
        drop(manager);
        warn!("Engine crashed. Returning UNAVAILABLE to LocalAI (streaming).");
        return Err(Status::unavailable(status_msg));
    }

    let http_client = manager.get_http_client().await?;
    let start = std::time::Instant::now();
    let mut state_rx = manager.active_server()
        .map(|(_, h)| h.state.subscribe());
    drop(manager);
    let (tx, rx) = mpsc::channel(SSE_CHANNEL_SIZE);
    let tx_guard = tx.clone();
    let metrics_clone = service.metrics.clone();
    tokio::spawn(async move {
        let prompt_processing_ms = start.elapsed().as_secs_f64() * 1000.0;
        let mut chunk_count = 0u32;
        let mut tracker = ToolCallIndexTracker::new();
        let chat_req = build_chat_request(&opts, true, &opts.model_identity);
        let options = build_chat_options(&opts);
        let mut stream_rx = match http_client
            .exec_chat_stream(&opts.model_identity, chat_req, Some(&options))
            .await
        {
            Ok(rx) => rx,
            Err(e) => {
                error!(error = %e, "genai HTTP request failed");
                let _ = tx_guard
                    .send(Err(Status::internal(format!("HTTP request failed: {}", e))))
                    .await;
                return;
            }
        };
        loop {
            // Check for crash before waiting for stream data.
            if let Some(ref state_rx) = state_rx
                && matches!(*state_rx.borrow(), ServerState::Crashed { .. })
            {
                warn!("Engine crashed during streaming. Cancelling stream.");
                break;
            }

            let delta_result = match &mut state_rx {
                Some(rx) => tokio::select! {
                    _ = rx.changed() => {
                        if matches!(*rx.borrow(), ServerState::Crashed { .. }) {
                            warn!("Engine crashed during streaming. Cancelling stream.");
                            break;
                        }
                        continue;
                    }
                    delta = stream_rx.recv() => delta,
                    _ = tx_guard.closed() => {
                        info!(total_chunks = chunk_count, "genai stream cancelled by client");
                        break;
                    }
                },
                None => tokio::select! {
                    delta = stream_rx.recv() => delta,
                    _ = tx_guard.closed() => {
                        info!(total_chunks = chunk_count, "genai stream cancelled by client");
                        break;
                    }
                },
            };
            let token_generation_ms = start.elapsed().as_secs_f64() * 1000.0 - prompt_processing_ms;
            match delta_result {
                Some(Ok(ChatStreamEvent::Chunk(chunk))) => {
                    let content = chunk.content;
                    let reply = backend::Reply {
                        message: content.clone().into_bytes(),
                        tokens: 1,
                        timing_prompt_processing: prompt_processing_ms,
                        timing_token_generation: token_generation_ms,
                        chat_deltas: vec![backend::ChatDelta {
                            content: content.clone(),
                            reasoning_content: String::new(),
                            tool_calls: Vec::new(),
                        }],
                        ..Default::default()
                    };
                    if tx_guard.send(Ok(reply)).await.is_err() {
                        break;
                    } else {
                        debug!(content = content, "successfully sent reply with chunk")
                    }
                    chunk_count += 1;
                    if chunk_count.is_multiple_of(100) {
                        debug!(chunk_count, "genai stream progress (100 chunks)");
                    }
                }
                Some(Ok(ChatStreamEvent::ToolCallChunk(tool_chunk))) => {
                    let tc = &tool_chunk.tool_call;
                    let tc_id = tc.call_id.as_str();
                    let args = tc.fn_arguments.as_str().unwrap_or("");
                    let name = if !tc.fn_name.is_empty() {
                        Some(tc.fn_name.clone())
                    } else {
                        None
                    };
                    let index = tracker.get_or_create_index(tc_id);
                    debug!(
                        index = %index,
                        tc_id = %tc_id,
                        tc_name = name.clone().unwrap_or_default(),
                        args = %args,
                        "Tool call from genai stream"
                    );
                    let reply = backend::Reply {
                        tokens: 1,
                        timing_prompt_processing: prompt_processing_ms,
                        timing_token_generation: token_generation_ms,
                        chat_deltas: vec![backend::ChatDelta {
                            content: String::new(),
                            reasoning_content: String::new(),
                            tool_calls: vec![backend::ToolCallDelta {
                                index,
                                id: tc_id.to_string(),
                                name: name.unwrap_or_default(),
                                arguments: args.to_string(),
                            }],
                        }],
                        ..Default::default()
                    };
                    if tx_guard.send(Ok(reply)).await.is_err() {
                        break;
                    } else {
                        debug!(args, "successfully sent reply with tool call")
                    }
                    chunk_count += 1;
                }
                Some(Ok(ChatStreamEvent::ReasoningChunk(reasoning))) => {
                    debug!(reason = &reasoning.content, "Reasoning from genai stream");
                    let reply = backend::Reply {
                        message: Vec::new(),
                        tokens: 1,
                        timing_prompt_processing: prompt_processing_ms,
                        timing_token_generation: token_generation_ms,
                        chat_deltas: vec![backend::ChatDelta {
                            content: String::new(),
                            reasoning_content: reasoning.content.clone(),
                            tool_calls: Vec::new(),
                        }],
                        ..Default::default()
                    };
                    if tx_guard.send(Ok(reply)).await.is_err() {
                        break;
                    } else {
                        debug!(
                            args = reasoning.content,
                            "successfully sent reply with reasoning"
                        )
                    }
                    chunk_count += 1;
                }
                Some(Ok(End(end_event))) => {
                    debug!("end event arrived!");

                    // Extract usage statistics from the genai StreamEnd event.
                    let usage = end_event.captured_usage.as_ref();
                    let prompt_tokens = usage.and_then(|u| u.prompt_tokens).unwrap_or(0) as u32;
                    let completion_tokens =
                        usage.and_then(|u| u.completion_tokens).unwrap_or(0) as u32;
                    let total_tokens = usage.and_then(|u| u.total_tokens).unwrap_or(0);

                    // Extract cache statistics for logprobs.
                    let cache_read_tokens = usage
                        .and_then(|u| u.prompt_tokens_details.as_ref())
                        .and_then(|d| d.cached_tokens)
                        .unwrap_or(0);
                    let cache_creation_tokens = usage
                        .and_then(|u| u.prompt_tokens_details.as_ref())
                        .and_then(|d| d.cache_creation_tokens)
                        .unwrap_or(0);
                    let reasoning_tokens = usage
                        .and_then(|u| u.completion_tokens_details.as_ref())
                        .and_then(|d| d.reasoning_tokens)
                        .unwrap_or(0);

                    // Calculate timing.
                    let total_elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
                    let token_generation_ms = total_elapsed_ms - prompt_processing_ms;

                    // Encode cache/cache stats into logprobs as a JSON object.
                    let logprobs_json = serde_json::json!({
                        "cache_read_tokens": cache_read_tokens,
                        "cache_creation_tokens": cache_creation_tokens,
                        "reasoning_tokens": reasoning_tokens,
                    });
                    let logprobs_encoded =
                        serde_json::to_string(&logprobs_json).unwrap_or_default();

                    // Record metrics for GetMetrics RPC.
                    let elapsed_secs = total_elapsed_ms / 1000.0;
                    let tps = if elapsed_secs > 0.0 {
                        (completion_tokens as f64) / elapsed_secs
                    } else {
                        0.0
                    };

                    {
                        let mut metrics = metrics_clone.lock().await;
                        metrics.record_generation(prompt_tokens, completion_tokens, elapsed_secs);
                    }

                    debug!(
                        prompt_tokens,
                        completion_tokens,
                        total_tokens,
                        tps,
                        cache_read_tokens,
                        cache_creation_tokens,
                        reasoning_tokens,
                        token_generation_ms,
                        "streaming end: usage statistics"
                    );

                    // Send final Reply with usage statistics.
                    let reply = backend::Reply {
                        tokens: completion_tokens as i32,
                        prompt_tokens: prompt_tokens as i32,
                        timing_prompt_processing: prompt_processing_ms,
                        timing_token_generation: token_generation_ms,
                        logprobs: logprobs_encoded.into_bytes(),
                        ..Default::default()
                    };

                    if tx_guard.send(Ok(reply)).await.is_err() {
                        info!("streaming end: client disconnected, dropped final stats reply");
                    } else {
                        info!(
                            total_chunks = chunk_count + 1,
                            "streaming completed with usage stats"
                        );
                    }
                    break;
                }
                Some(Ok(_)) => {
                    // Ignore non-delta events (Start, ReasoningChunk, ThoughtSignatureChunk,
                    // End, Heartbeat, etc.)
                }
                Some(Err(e)) => {
                    error!(error = %e, chunk_count, "genai stream chunk error");
                    let _ = tx_guard
                        .send(Err(Status::internal(format!("Stream error: {}", e))))
                        .await;
                    break;
                }
                None => {
                    info!(total_chunks = chunk_count, "genai stream completed");
                    break;
                }
            }
        }
    });
    let stream = ReceiverStream::new(rx);
    drop(tx);
    Ok(Response::new(Box::pin(stream)))
}
