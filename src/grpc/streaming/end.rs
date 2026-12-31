//! Handle the End event from genai stream: extract usage, record metrics, send final reply.

use std::sync::Arc;
use std::time::Instant;

use tokio::sync::{mpsc, Mutex};
use tonic::Status;

use super::event::EventResult;
use crate::backend;
use crate::metrics::MetricsCollector;

/// Handle the End event: extract usage, record metrics, send final reply.
pub(super) async fn handle_end(
    tx: &mpsc::Sender<Result<backend::Reply, Status>>,
    end_event: genai::chat::StreamEnd,
    start: Instant,
    prompt_processing_ms: f64,
    chunk_count: u32,
    metrics: Arc<Mutex<MetricsCollector>>,
) -> EventResult {
    // Extract usage statistics.
    let usage = end_event.captured_usage.as_ref();
    let prompt_tokens = usage.and_then(|u| u.prompt_tokens).map_or(0u32, |v| (v.max(0) as u64).min(u64::from(u32::MAX)) as u32);
    let completion_tokens = usage.and_then(|u| u.completion_tokens).map_or(0u32, |v| (v.max(0) as u64).min(u64::from(u32::MAX)) as u32);
    let _total_tokens = usage.and_then(|u| u.total_tokens).unwrap_or(0);

    // Extract cache statistics.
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

    // Encode cache stats into logprobs JSON.
    let logprobs_json = serde_json::json!({
        "cache_read_tokens": cache_read_tokens,
        "cache_creation_tokens": cache_creation_tokens,
        "reasoning_tokens": reasoning_tokens,
    });
    let logprobs_encoded = serde_json::to_string(&logprobs_json).unwrap_or_default();

    // Record metrics.
    let elapsed_secs = total_elapsed_ms / 1000.0;
    let tps = if elapsed_secs > 0.0 {
        f64::from(completion_tokens) / elapsed_secs
    } else {
        0.0
    };

    {
        let mut metrics = metrics.lock().await;
        metrics.record_generation(prompt_tokens, completion_tokens, elapsed_secs);
    }

    tracing::debug!(
        prompt_tokens,
        completion_tokens,
        cache_read_tokens,
        cache_creation_tokens,
        reasoning_tokens,
        tps,
        token_generation_ms,
        "streaming end: usage statistics"
    );

    // Send final Reply with usage statistics.
    let reply = backend::Reply {
        tokens: completion_tokens.min(u32::MAX) as i32,
        prompt_tokens: prompt_tokens.min(i32::MAX as u32) as i32,
        timing_prompt_processing: prompt_processing_ms,
        timing_token_generation: token_generation_ms,
        logprobs: logprobs_encoded.into_bytes(),
        ..Default::default()
    };

    if tx.send(Ok(reply)).await.is_err() {
        tracing::warn!(
            stream_event = "final_reply_failed",
            total_chunks = chunk_count + 1,
            completion_tokens,
            "Client disconnected before final stats reply could be sent"
        );
    } else {
        tracing::info!(
            stream_event = "streaming_completed",
            total_chunks = chunk_count + 1,
            prompt_tokens,
            completion_tokens,
            tps,
            "Streaming completed with usage stats"
        );
    }
    EventResult::Done
}
