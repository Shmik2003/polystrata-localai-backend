//! Stream event processing: convert genai `ChatStreamEvent` → `backend::Reply`.

use genai::chat::ChatStreamEvent;
use tokio::sync::mpsc;
use tonic::Status;

use crate::grpc::streaming_index_tracker::ToolCallIndexTracker;
use crate::backend;

use super::end;

/// Process a single genai stream event, returning a reply to send or None.
#[allow(dead_code)]
pub(super) enum EventResult {
    Reply(backend::Reply),
    Error(Status),
    Done,
}

/// Process a chunk event (content delta).
#[allow(clippy::too_many_arguments)]
async fn handle_chunk(
    tx: &mpsc::Sender<Result<backend::Reply, Status>>,
    content: String,
    prompt_processing_ms: f64,
    token_generation_ms: f64,
    chunk_count: &mut u32,
) -> EventResult {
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
    if tx.send(Ok(reply)).await.is_err() {
        tracing::warn!("Failed to send content reply — client disconnected");
        return EventResult::Done;
    }
    *chunk_count += 1;
    if (*chunk_count).is_multiple_of(100) {
        tracing::info!(chunk_count, "genai stream progress (100 chunks)");
    }
    EventResult::Reply(backend::Reply::default())
}

/// Process a tool call chunk event.
#[allow(clippy::too_many_arguments)]
async fn handle_tool_call_chunk(
    tx: &mpsc::Sender<Result<backend::Reply, Status>>,
    tracker: &mut ToolCallIndexTracker,
    tc_id: &str,
    args: &str,
    fn_name: &str,
    prompt_processing_ms: f64,
    token_generation_ms: f64,
    chunk_count: &mut u32,
) -> EventResult {
    let name = if fn_name.is_empty() { None } else { Some(fn_name.to_string()) };
    let index = tracker.get_or_create_index(tc_id);
    let name_display = name.clone().unwrap_or_default();
    // Log with full detail for debugging tool call flow
    tracing::info!(
        stream_event = "tool_call_chunk",
        index = %index,
        tc_id = %tc_id,
        tc_name = %name_display,
        fn_name_is_empty = fn_name.is_empty(),
        args_len = args.len(),
        args_trunc = %trunc_str(args, 200),
        chunk_count = *chunk_count,
        "Tool call chunk from genai stream"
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
    if tx.send(Ok(reply)).await.is_err() {
        tracing::warn!(tc_id = %tc_id, "Failed to send tool call reply — client disconnected");
        return EventResult::Done;
    }
    *chunk_count += 1;
    EventResult::Reply(backend::Reply::default())
}

/// Truncate a string for logging, appending "..." if truncated.
fn trunc_str(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        format!("{}...", &s[..max_len])
    }
}

/// Process a reasoning chunk event.
async fn handle_reasoning_chunk(
    tx: &mpsc::Sender<Result<backend::Reply, Status>>,
    content: String,
    prompt_processing_ms: f64,
    token_generation_ms: f64,
    chunk_count: &mut u32,
) -> EventResult {
    let reply = backend::Reply {
        message: Vec::new(),
        tokens: 1,
        timing_prompt_processing: prompt_processing_ms,
        timing_token_generation: token_generation_ms,
        chat_deltas: vec![backend::ChatDelta {
            content: String::new(),
            reasoning_content: content.clone(),
            tool_calls: Vec::new(),
        }],
        ..Default::default()
    };
    if tx.send(Ok(reply)).await.is_err() {
        tracing::warn!("Failed to send reasoning reply — client disconnected");
        return EventResult::Done;
    }
    *chunk_count += 1;
    EventResult::Reply(backend::Reply::default())
}

/// Process a genai stream event and return appropriate action.
pub(super) async fn process_event(
    tx: &mpsc::Sender<Result<backend::Reply, Status>>,
    tracker: &mut ToolCallIndexTracker,
    event: ChatStreamEvent,
    start: std::time::Instant,
    prompt_processing_ms: f64,
    chunk_count: &mut u32,
    metrics: std::sync::Arc<tokio::sync::Mutex<crate::metrics::MetricsCollector>>,
) -> EventResult {
    let token_generation_ms = start.elapsed().as_secs_f64() * 1000.0 - prompt_processing_ms;

    match &event {
        ChatStreamEvent::Start => {
            tracing::info!(stream_event = "start", "Genai stream started");
        }
        ChatStreamEvent::End(_) => {
            tracing::info!(
                stream_event = "end",
                chunk_count = *chunk_count,
                elapsed_ms = start.elapsed().as_secs_f64() * 1000.0,
                tool_calls_tracked = tracker.debug_snapshot(),
                "Genai stream end event"
            );
        }
        ChatStreamEvent::ToolCallChunk(tc) => {
            // Log at debug level here; handle_tool_call_chunk logs the same at info level
            // with full details (index, args, fn_name_is_empty).
            tracing::debug!(
                stream_event = "tool_call_chunk_received",
                tc_id = %tc.tool_call.call_id,
                tc_name = %tc.tool_call.fn_name,
                tc_args_len = tc.tool_call.fn_arguments.to_string().len(),
                chunk_count = *chunk_count,
                "ToolCallChunk event received from genai"
            );
        }
        ChatStreamEvent::Chunk(_)
        | ChatStreamEvent::ReasoningChunk(_)
        | ChatStreamEvent::ThoughtSignatureChunk(_)
        | ChatStreamEvent::Heartbeat => {
            // No per-chunk logging; handler functions and progress log handle this.
        }
    }

    match event {
        ChatStreamEvent::Chunk(chunk) => {
            match handle_chunk(
                tx, chunk.content, prompt_processing_ms, token_generation_ms, chunk_count,
            ).await {
                EventResult::Done => EventResult::Done,
                _ => EventResult::Reply(backend::Reply::default()),
            }
        }
        ChatStreamEvent::ToolCallChunk(tool_chunk) => {
            let tc = &tool_chunk.tool_call;
            let tc_id = tc.call_id.as_str();
            let args = tc.fn_arguments.as_str().unwrap_or("");
            let fn_name = if tc.fn_name.is_empty() { "" } else { &tc.fn_name };
            match handle_tool_call_chunk(
                tx, tracker, tc_id, args, fn_name,
                prompt_processing_ms, token_generation_ms, chunk_count,
            ).await {
                EventResult::Done => EventResult::Done,
                _ => EventResult::Reply(backend::Reply::default()),
            }
        }
        ChatStreamEvent::ReasoningChunk(reasoning) => {
            match handle_reasoning_chunk(
                tx, reasoning.content, prompt_processing_ms, token_generation_ms, chunk_count,
            ).await {
                EventResult::Done => EventResult::Done,
                _ => EventResult::Reply(backend::Reply::default()),
            }
        }
        ChatStreamEvent::End(end_event) => {
            tracing::debug!("end event arrived!");
            end::handle_end(tx, end_event, start, prompt_processing_ms, *chunk_count, metrics).await
        }
        ChatStreamEvent::Start
        | ChatStreamEvent::ThoughtSignatureChunk(_)
        | ChatStreamEvent::Heartbeat => {
            // Ignore non-delta events.
            EventResult::Reply(backend::Reply::default())
        }
    }
}
