//! Streaming RPC handler: `predict_stream_impl`.

use std::time::Instant;

use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

use super::constants::PredictStreamStreamReal;
use super::event::{process_event, EventResult};
use crate::grpc::streaming_index_tracker::ToolCallIndexTracker;
use crate::grpc::BackendServiceImpl;
use super::super::helpers::{SSE_CHANNEL_SIZE, MAX_TOOL_CALLS, build_chat_options, build_chat_request};
use crate::backend;
use crate::server_manager::handle::ServerState;

/// SSE streaming chat completion with genai path.
pub(crate) async fn predict_stream_impl(
    service: &BackendServiceImpl,
    request: Request<backend::PredictOptions>,
) -> Result<Response<PredictStreamStreamReal>, Status> {
    let opts = request.into_inner();

    // Validate tool call limit.
    if !opts.tools.is_empty()
        && let Ok(tools_val) = serde_json::from_str::<serde_json::Value>(&opts.tools)
        && let Some(tools_arr) = tools_val.as_array()
        && tools_arr.len() > MAX_TOOL_CALLS as usize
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
        tracing::warn!("Engine crashed. Returning UNAVAILABLE to LocalAI (streaming).");
        return Err(Status::unavailable(status_msg));
    }

    let http_client = manager.get_http_client().await?;
    let start = Instant::now();
    let mut state_rx = manager.active_server()
        .map(|(_, h)| h.state.subscribe());
    drop(manager);
    let (tx, rx) = mpsc::channel(SSE_CHANNEL_SIZE);
    let tx_guard = tx.clone();
    let metrics_clone = service.metrics.clone();
    // Parse tools once to get count for logging (tools field is a JSON string in proto).
    let tool_count = if opts.tools.is_empty() {
        0usize
    } else {
        match serde_json::from_str::<serde_json::Value>(&opts.tools) {
            Ok(serde_json::Value::Array(arr)) => arr.len(),
            _ => 0,
        }
    };
    tokio::spawn(async move {
        let prompt_processing_ms = start.elapsed().as_secs_f64() * 1000.0;
        let mut chunk_count = 0u32;
        let mut tracker = ToolCallIndexTracker::new();
        let chat_req = build_chat_request(&opts, true, &opts.model_identity);
        let options = build_chat_options(&opts);
        tracing::info!(
            stream_event = "prediction_start",
            model = %opts.model_identity,
            tool_count,
            prompt_processing_ms,
            "Streaming prediction started"
        );
        let mut stream_rx = match http_client
            .exec_chat_stream(&opts.model_identity, chat_req, Some(&options))
            .await
        {
            Ok(rx) => {
                tracing::info!(stream_event = "genai_stream_opened", "GenAI HTTP stream opened");
                rx
            }
            Err(e) => {
                tracing::error!(error = %e, "genai HTTP request failed");
                let _ = tx_guard
                    .send(Err(Status::internal(format!("HTTP request failed: {e}"))))
                    .await;
                return;
            }
        };
        loop {
            // Check for crash before waiting for stream data.
            let delta_result = if let Some(rx) = &mut state_rx { tokio::select! {
                _ = rx.changed() => {
                    if matches!(*rx.borrow(), ServerState::Crashed { .. }) {
                        tracing::warn!(
                            stream_event = "engine_crashed",
                            total_chunks = chunk_count,
                            tool_calls_tracked = tracker.debug_snapshot(),
                            "Engine crashed during streaming. Cancelling stream."
                        );
                        break;
                    }
                    continue;
                }
                delta = stream_rx.recv() => delta,
                () = tx_guard.closed() => {
                    tracing::info!(
                        stream_event = "client_disconnected",
                        total_chunks = chunk_count,
                        tool_calls_tracked = tracker.debug_snapshot(),
                        "Client disconnected, cancelling genai stream"
                    );
                    break;
                }
            } } else { tokio::select! {
                delta = stream_rx.recv() => delta,
                () = tx_guard.closed() => {
                    tracing::info!(
                        stream_event = "client_disconnected",
                        total_chunks = chunk_count,
                        tool_calls_tracked = tracker.debug_snapshot(),
                        "Client disconnected, cancelling genai stream"
                    );
                    break;
                }
            } };

            let Some(delta) = delta_result else {
                tracing::info!(
                    stream_event = "stream_completed",
                    total_chunks = chunk_count,
                    tool_calls_tracked = tracker.debug_snapshot(),
                    "GenAI stream completed (no more events)"
                );
                break;
            };

            match delta {
                Ok(event) => {
                    match process_event(
                        &tx_guard, &mut tracker, event, start,
                        prompt_processing_ms, &mut chunk_count, metrics_clone.clone(),
                    ).await {
                        EventResult::Done => break,
                        EventResult::Error(e) => {
                            let _ = tx_guard.send(Err(e)).await;
                            break;
                        }
                        EventResult::Reply(_) => { /* reply already sent by process_event */ }
                    }
                }
                Err(e) => {
                    tracing::error!(
                        stream_event = "stream_chunk_error",
                        error = %e,
                        chunk_count,
                        tool_calls_tracked = tracker.debug_snapshot(),
                        "Genai stream chunk error"
                    );
                    let _ = tx_guard
                        .send(Err(Status::internal(format!("Stream error: {e}"))))
                        .await;
                    break;
                }
            }
        }
    });
    let stream = ReceiverStream::new(rx);
    drop(tx);
    Ok(Response::new(Box::pin(stream)))
}
