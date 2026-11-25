//! Streaming RPC handler: predict_stream_impl.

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
                tracing::error!(error = %e, "genai HTTP request failed");
                let _ = tx_guard
                    .send(Err(Status::internal(format!("HTTP request failed: {}", e))))
                    .await;
                return;
            }
        };
        loop {
            // Check for crash before waiting for stream data.
            let delta_result = match &mut state_rx {
                Some(rx) => tokio::select! {
                    _ = rx.changed() => {
                        if matches!(*rx.borrow(), ServerState::Crashed { .. }) {
                            tracing::warn!("Engine crashed during streaming. Cancelling stream.");
                            break;
                        }
                        continue;
                    }
                    delta = stream_rx.recv() => delta,
                    _ = tx_guard.closed() => {
                        tracing::info!(total_chunks = chunk_count, "genai stream cancelled by client");
                        break;
                    }
                },
                None => tokio::select! {
                    delta = stream_rx.recv() => delta,
                    _ = tx_guard.closed() => {
                        tracing::info!(total_chunks = chunk_count, "genai stream cancelled by client");
                        break;
                    }
                },
            };

            let Some(delta) = delta_result else {
                tracing::info!(total_chunks = chunk_count, "genai stream completed");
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
                    tracing::error!(error = %e, chunk_count, "genai stream chunk error");
                    let _ = tx_guard
                        .send(Err(Status::internal(format!("Stream error: {}", e))))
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
