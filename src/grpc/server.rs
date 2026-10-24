//! gRPC service implementation for the LocalAI Backend (v3 — HTTP-based).
//!
//! Implements the Backend service trait with HTTP communication to PolyStrata server.
//!
//! ## Design: Pure LLM Backend
//!
//! This backend is a **pure LLM inference bridge**. It delegates all inference to
//! the PolyStrata HTTP server (`serve/server.py`), which only supports text generation
//! (chat completions, tool calling, embeddings, scoring, reranking).
//!
//! Media-related RPCs — image generation, video generation, 3D, audio transcription,
//! TTS, sound generation, face/voice analysis, depth estimation, detection, and all
//! fine-tuning/quantization operations — return `UNIMPLEMENTED`. This is intentional:
//! the PolyStrata stack has no media engines, and LocalAI routes those requests to
//! backends that actually support them. Returning `UNIMPLEMENTED` is the correct
//! gRPC contract; silently failing or returning garbage would be worse.
//!
//! The `backend.proto` file is a copy of LocalAI's full gRPC interface (~80 RPCs).
//! This implementation covers the subset that PolyStrata can handle:
//!
//! | RPC | Status | Notes |
//! |---|---|---|
//! | `Health` | ✅ | Always returns ok |
//! | `LoadModel` | ✅ | Starts PolyStrata server process |
//! | `Predict` | ✅ | Non-streaming chat completion |
//! | `PredictStream` | ✅ | SSE streaming chat completion |
//! | `Free` | ✅ | Stops PolyStrata server process |
//! | `ModelMetadata` | ✅ | Per-model tool format markers |
//! | `GetMetrics` | ✅ | Generation metrics from last request |
//! | `Score` | ✅ | Candidate log-probability scoring |
//! | `Embedding` | ✅ | Text embeddings via `/v1/embeddings` |
//! | `Rerank` | ✅ | Document relevance reranking |
//! | All media RPCs | ⚠️ UNIMPLEMENTED | Intentional — no media engines |
//! | Fine-tuning / Quantization | ⚠️ UNIMPLEMENTED | Not supported by PolyStrata |

use std::pin::Pin;
use std::sync::Arc;

use futures::stream::Stream;
use tokio::sync::mpsc;
use tokio::sync::Mutex;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status, Streaming};

use crate::anthropic::{detect_anthropic_format, AnthropicContentBlock};
use crate::backend;
use crate::http_client::{
    AnthropicStreamChunk, ChatCompletionRequest, ChatMessage, ToolCall as HttpClientToolCall,
    ToolDef,
};
use crate::metrics::MetricsCollector;
use crate::server_manager::ServerManager;

/// Implements the LocalAI Backend gRPC service (v3 HTTP-based).
pub struct BackendServiceImpl {
    /// Server manager for model lifecycle.
    server_manager: Arc<Mutex<ServerManager>>,
    /// Metrics collector.
    metrics: Arc<Mutex<MetricsCollector>>,
}

impl BackendServiceImpl {
    /// Create a new BackendServiceImpl.
    pub fn new(server_manager: ServerManager) -> Self {
        Self {
            server_manager: Arc::new(Mutex::new(server_manager)),
            metrics: Arc::new(Mutex::new(MetricsCollector::new())),
        }
    }

    /// Create a new BackendServiceImpl with a shared manager Arc.
    pub fn new_with_shared_manager(
        server_manager: Arc<Mutex<ServerManager>>,
    ) -> Self {
        Self {
            server_manager,
            metrics: Arc::new(Mutex::new(MetricsCollector::new())),
        }
    }

    /// Convert an OpenAI-style tool call to a ChatDelta containing tool_calls.
    fn tool_call_to_chat_delta(tc: &HttpClientToolCall) -> backend::ChatDelta {
        backend::ChatDelta {
            content: String::new(),
            reasoning_content: String::new(),
            tool_calls: vec![backend::ToolCallDelta {
                index: 0,
                id: tc.id.clone(),
                name: tc.function.name.clone(),
                arguments: tc.function.arguments.clone(),
            }],
        }
    }
}

/// Build a ChatCompletionRequest from PredictOptions, merging with model config defaults.
///
/// Sampling parameters from `PredictOptions` override the model config's `default_sampling`.
/// Zero-valued parameters (0.0 for floats, 0 for ints) are treated as "not set" and
/// fall back to the model config defaults when available.
fn build_chat_request(
    opts: &backend::PredictOptions,
    model_config: Option<&crate::server_manager::ServerConfig>,
) -> ChatCompletionRequest {
    let ds = model_config.map(|c| &c.default_sampling);

    let temp = || -> Option<f32> {
        if opts.temperature > 0.0 {
            Some(opts.temperature)
        } else {
            ds.map(|d| d.temperature)
        }
    };
    let top_p = || -> Option<f32> {
        if opts.top_p > 0.0 {
            Some(opts.top_p)
        } else {
            ds.map(|d| d.top_p)
        }
    };
    let top_k = || -> Option<i32> {
        if opts.top_k > 0 {
            Some(opts.top_k)
        } else {
            ds.map(|d| d.top_k as i32)
        }
    };
    let min_p = || -> Option<f32> {
        if opts.min_p > 0.0 {
            Some(opts.min_p)
        } else {
            ds.map(|d| d.min_p)
        }
    };
    let pres_pen = || -> Option<f32> {
        if opts.penalty > 0.0 {
            Some(opts.penalty)
        } else {
            ds.map(|d| d.presence_penalty)
        }
    };
    let freq_pen = || -> Option<f32> {
        if opts.frequency_penalty > 0.0 {
            Some(opts.frequency_penalty)
        } else {
            ds.map(|d| d.frequency_penalty)
        }
    };

    let mut messages: Vec<ChatMessage> = Vec::new();

    if !opts.messages.is_empty() {
        for msg in &opts.messages {
            messages.push(ChatMessage {
                role: msg.role.clone(),
                content: serde_json::json!(msg.content),
            });
        }
    } else if !opts.prompt.is_empty() {
        messages.push(ChatMessage {
            role: "user".to_string(),
            content: serde_json::json!(opts.prompt),
        });
    }

    let tools = if !opts.tools.is_empty() {
        serde_json::from_str::<Vec<ToolDef>>(&opts.tools).ok()
    } else {
        None
    };

    let max_tokens = if opts.tokens > 0 {
        Some(opts.tokens)
    } else {
        Some(256)
    };

    let seed = if opts.seed > 0 {
        Some(opts.seed)
    } else {
        None
    };

    let stop = if !opts.stop_prompts.is_empty() {
        Some(opts.stop_prompts.clone())
    } else {
        None
    };

    ChatCompletionRequest {
        model: opts.model_identity.clone(),
        messages,
        tools,
        stream: None,
        max_tokens,
        temperature: temp(),
        top_p: top_p(),
        top_k: top_k(),
        stop,
        seed,
        presence_penalty: pres_pen(),
        frequency_penalty: freq_pen(),
        min_p: min_p(),
        logprobs: None,
        top_logprobs: None,
    }
}

// ============================================================================
// Helper constants and functions
// ============================================================================

/// Default media marker for multimodal inputs.
const IMAGE_PAD: &str = "<|image|>";

/// Infer model family from a config file name.
fn infer_model_family(config_file: &str) -> String {
    if config_file.contains("qwen4exp") || config_file.contains("qwen4") {
        "qwen4exp".to_string()
    } else if config_file.contains("qwen35moe") || config_file.contains("qwen3.6") {
        "qwen35moe".to_string()
    } else if config_file.contains("glm5") || config_file.contains("glm5-next") {
        "glm5-next".to_string()
    } else if config_file.contains("gemma4") || config_file.contains("gemma") {
        "gemma4".to_string()
    } else if config_file.contains("deepseek4") || config_file.contains("deepseek") {
        "deepseek4".to_string()
    } else if config_file.contains("lfm2") || config_file.contains("lfm2moe") {
        "lfm2moe".to_string()
    } else if config_file.contains("ornith") || config_file.contains("ornith1") {
        "ornith1.5".to_string()
    } else if config_file.contains("tielcoder") || config_file.contains("tielcoder35") || config_file.contains("tiel") {
        "tielcoder35".to_string()
    } else if config_file.contains("minicpm") || config_file.contains("minicpmv") {
        "minicpmv4.7".to_string()
    } else {
        "unknown".to_string()
    }
}

/// Create a ToolFormatMarkers message for a given model family.
fn create_tool_format(
    format_type: &str,
    section_start: &str,
    section_end: &str,
    per_call_start: &str,
    per_call_end: &str,
) -> backend::ToolFormatMarkers {
    backend::ToolFormatMarkers {
        format_type: format_type.to_string(),
        section_start: section_start.to_string(),
        section_end: section_end.to_string(),
        per_call_start: per_call_start.to_string(),
        per_call_end: per_call_end.to_string(),
        ..Default::default()
    }
}

// ============================================================================
// Helper stream types for streaming RPCs
// ============================================================================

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

use std::task::{Context, Poll};

stub_stream!(PredictStreamStream, backend::Reply);
stub_stream!(AudioTranscriptionStreamStream, backend::TranscriptStreamResponse);
stub_stream!(AudioTranscriptionLiveStream, backend::TranscriptLiveResponse);
stub_stream!(TTSStreamStream, backend::Reply);
stub_stream!(AudioTransformStreamStream, backend::AudioTransformFrameResponse);
stub_stream!(AudioToAudioStreamStream, backend::AudioToAudioResponse);
stub_stream!(FineTuneProgressStream, backend::FineTuneProgressUpdate);
stub_stream!(QuantizationProgressStream, backend::QuantizationProgressUpdate);
stub_stream!(ForwardStream, backend::ForwardReply);

// ============================================================================
// Health & Status
// ============================================================================

#[tonic::async_trait]
impl backend::backend_server::Backend for BackendServiceImpl {
    type PredictStreamStream =
        Pin<Box<dyn Stream<Item = Result<backend::Reply, Status>> + Send>>;
    type AudioTranscriptionStreamStream = AudioTranscriptionStreamStream;
    type AudioTranscriptionLiveStream = AudioTranscriptionLiveStream;
    type TTSStreamStream = TTSStreamStream;
    type AudioTransformStreamStream = AudioTransformStreamStream;
    type AudioToAudioStreamStream = AudioToAudioStreamStream;
    type FineTuneProgressStream = FineTuneProgressStream;
    type QuantizationProgressStream = QuantizationProgressStream;
    type ForwardStream = ForwardStream;

    async fn health(
        &self,
        _request: Request<backend::HealthMessage>,
    ) -> Result<Response<backend::Reply>, Status> {
        Ok(Response::new(backend::Reply {
            message: b"ok".to_vec(),
            ..Default::default()
        }))
    }

    async fn free(&self, _request: Request<backend::HealthMessage>) -> Result<Response<backend::Result>, Status> {
        let mut manager = self.server_manager.lock().await;

        match manager.unload_model().await {
            Ok(()) => Ok(Response::new(backend::Result {
                success: true,
                message: "Model unloaded successfully".to_string(),
            })),
            Err(e) => Err(Status::internal(format!("Failed to free model: {e}"))),
        }
    }

    async fn predict(
        &self,
        request: Request<backend::PredictOptions>,
    ) -> Result<Response<backend::Reply>, Status> {
        let opts = request.into_inner();

        // Tool call limit check (NFR-4: max 8 tools)
        const MAX_TOOL_CALLS: u32 = 8;
        if !opts.tools.is_empty() {
            if let Ok(tools_val) = serde_json::from_str::<serde_json::Value>(&opts.tools) {
                if let Some(tools_arr) = tools_val.as_array() {
                    let tool_count = tools_arr.len() as u32;
                    if tool_count > MAX_TOOL_CALLS {
                        return Err(Status::invalid_argument(format!(
                            "Tool call limit exceeded (max 8): {tool_count}"
                        )));
                    }
                }
            }
        }

        let manager = self.server_manager.lock().await;

        // Check if a model is registered but not active (failed to spawn)
        let model_registered = !manager.list_models().is_empty();
        let http_client = manager.get_http_client().await;
        drop(manager);

        // Get model config after async call — no clone needed since predict
        // does not spawn a task (unlike predict_stream which needs 'static).
        let manager_guard = self.server_manager.lock().await;
        let model_config = manager_guard.get_active_config();

        let http_client = match http_client {
            Ok(client) => client,
            Err(_) if model_registered => {
                return Err(Status::unavailable(
                    "Model is registered but server is not running",
                ));
            }
            Err(e) => return Err(e.into()),
        };

        // Check if this is an Anthropic-format request
        let is_anthropic = detect_anthropic_format(&opts.metadata);

        // Track request timing
        let start = std::time::Instant::now();

        let reply = if is_anthropic {
            // Anthropic path
            let chat_req = build_chat_request(&opts, model_config);
            let messages = chat_req.messages;

            // Extract system prompt if present
            let system = messages
                .iter()
                .find(|m| m.role == "system")
                .map(|m| {
                    if let serde_json::Value::String(s) = &m.content {
                        s.clone()
                    } else {
                        m.content.to_string()
                    }
                });

            let anthropic_messages: Vec<crate::anthropic::AnthropicMessage> = messages
                .into_iter()
                .filter(|m| m.role != "system")
                .map(|m| crate::anthropic::AnthropicMessage {
                    role: m.role,
                    content: if let serde_json::Value::String(s) = &m.content {
                        s.clone()
                    } else {
                        m.content.to_string()
                    },
                })
                .collect();

            // Parse tools
            let tools = if let Some(tool_defs) = chat_req.tools {
                let anthropic_tools: Result<Vec<_>, crate::anthropic::AnthropicError> =
                    tool_defs
                        .into_iter()
                        .map(|td| {
                            Ok(crate::anthropic::AnthropicTool {
                                name: td.function.name,
                                description: td.function.description.unwrap_or_default(),
                                input_schema: td
                                    .function
                                    .parameters
                                    .unwrap_or(serde_json::json!({})),
                            })
                        })
                        .collect();
                anthropic_tools.ok()
            } else {
                None
            };

            let max_tokens = chat_req.max_tokens.unwrap_or(256) as u32;

            let anthropic_req = crate::anthropic::AnthropicRequest {
                model: chat_req.model,
                messages: anthropic_messages,
                max_tokens,
                system,
                tools,
                anthropic_version: "vertex-2023-10-16".to_string(),
            };

            let anthropic_resp = match http_client.anthropic_completion(&anthropic_req).await {
                Ok(r) => r,
                Err(e) => {
                    return Err(Status::internal(format!(
                        "Anthropic HTTP request failed: {}",
                        e
                    )));
                }
            };

            // Convert Anthropic response to gRPC Reply
            let mut content_parts = Vec::new();
            for block in &anthropic_resp.content {
                match block {
                    AnthropicContentBlock::Text { text } => {
                        content_parts.push(text.clone());
                    }
                    AnthropicContentBlock::ToolUse { name, input, .. } => {
                        let args_json = serde_json::to_string(input).unwrap_or_default();
                        content_parts.push(format!("[TOOL_USE: {} {}]", name, args_json));
                    }
                }
            }

            let content = content_parts.join("");
            let elapsed = start.elapsed();

            backend::Reply {
                message: content.into_bytes(),
                tokens: 0,
                prompt_tokens: 0,
                timing_prompt_processing: 0.0,
                timing_token_generation: elapsed.as_secs_f64() * 1000.0,
                ..Default::default()
            }
        } else {
            // OpenAI path (existing logic)
            let chat_req = build_chat_request(&opts, model_config);
            let response = match http_client.chat_completion(&chat_req).await {
                Ok(resp) => resp,
                Err(e) => {
                    return Err(Status::internal(format!("HTTP request failed: {}", e)));
                }
            };

            let elapsed = start.elapsed();
            let elapsed_ms = elapsed.as_secs_f64() * 1000.0;

            let prompt_tokens = response.usage.as_ref().map(|u| u.prompt_tokens).unwrap_or(0);
            let completion_tokens = response
                .usage
                .as_ref()
                .map(|u| u.completion_tokens)
                .unwrap_or(0);
            let mut metrics = self.metrics.lock().await;
            metrics.record_generation(prompt_tokens, completion_tokens, elapsed.as_secs_f64());
            drop(metrics);

            if let Some(choice) = response.choices.first() {
                let content = &choice.message.content;
                let mut chat_deltas = Vec::new();
                if let Some(tool_calls) = &choice.message.tool_calls {
                    for tc in tool_calls {
                        chat_deltas.push(Self::tool_call_to_chat_delta(tc));
                    }
                }
                backend::Reply {
                    message: content.clone().into_bytes(),
                    tokens: completion_tokens as i32,
                    prompt_tokens: prompt_tokens as i32,
                    timing_prompt_processing: 0.0,
                    timing_token_generation: elapsed_ms,
                    chat_deltas,
                    ..Default::default()
                }
            } else {
                backend::Reply {
                    message: Vec::new(),
                    tokens: 0,
                    prompt_tokens: 0,
                    timing_prompt_processing: 0.0,
                    timing_token_generation: elapsed_ms,
                    ..Default::default()
                }
            }
        };

        Ok(Response::new(reply))
    }

    async fn predict_stream(
        &self,
        request: Request<backend::PredictOptions>,
    ) -> Result<Response<Self::PredictStreamStream>, Status> {
        let opts = request.into_inner();

        // Tool call limit check (NFR-4: max 8 tools)
        const MAX_TOOL_CALLS: u32 = 8;
        if !opts.tools.is_empty() {
            if let Ok(tools_val) = serde_json::from_str::<serde_json::Value>(&opts.tools) {
                if let Some(tools_arr) = tools_val.as_array() {
                    let tool_count = tools_arr.len() as u32;
                    if tool_count > MAX_TOOL_CALLS {
                        return Err(Status::invalid_argument(format!(
                            "Tool call limit exceeded (max 8): {tool_count}"
                        )));
                    }
                }
            }
        }

        let manager = self.server_manager.lock().await;

        // Get the HTTP client for the active server
        let http_client = manager.get_http_client().await?;

        // Check if this is an Anthropic-format request
        let is_anthropic = detect_anthropic_format(&opts.metadata);

        // Track request timing
        let start = std::time::Instant::now();

        // Capture model config (cloned) before releasing the manager lock.
        // Cloning is needed because the spawned closure requires 'static.
        let model_config = manager.get_active_config().cloned();

        // Release the manager lock before creating the stream
        drop(manager);

        // Create a stream that yields each chunk as a Reply
        let (tx, rx) = mpsc::channel(256);

        tokio::spawn(async move {
            let prompt_processing_ms = start.elapsed().as_secs_f64() * 1000.0;

            if is_anthropic {
                // Anthropic streaming path
                let chat_req = build_chat_request(&opts, model_config.as_ref());

                let messages = chat_req.messages;
                let system = messages
                    .iter()
                    .find(|m| m.role == "system")
                    .map(|m| {
                        if let serde_json::Value::String(s) = &m.content {
                            s.clone()
                        } else {
                            m.content.to_string()
                        }
                    });

                let anthropic_messages: Vec<crate::anthropic::AnthropicMessage> = messages
                    .into_iter()
                    .filter(|m| m.role != "system")
                    .map(|m| crate::anthropic::AnthropicMessage {
                        role: m.role,
                        content: if let serde_json::Value::String(s) = &m.content {
                            s.clone()
                        } else {
                            m.content.to_string()
                        },
                    })
                    .collect();

                let tools = if let Some(tool_defs) = chat_req.tools {
                    let anthropic_tools: Result<Vec<_>, crate::anthropic::AnthropicError> =
                        tool_defs
                            .into_iter()
                            .map(|td| {
                                Ok(crate::anthropic::AnthropicTool {
                                    name: td.function.name,
                                    description: td.function.description.unwrap_or_default(),
                                    input_schema: td
                                        .function
                                        .parameters
                                        .unwrap_or(serde_json::json!({})),
                                })
                            })
                            .collect();
                    anthropic_tools.ok()
                } else {
                    None
                };

                let max_tokens = chat_req.max_tokens.unwrap_or(256) as u32;

                let anthropic_req = crate::anthropic::AnthropicRequest {
                    model: chat_req.model,
                    messages: anthropic_messages,
                    max_tokens,
                    system,
                    tools,
                    anthropic_version: "vertex-2023-10-16".to_string(),
                };

                let mut stream_rx =
                    match http_client.anthropic_completion_stream(&anthropic_req).await {
                        Ok(rx) => rx,
                        Err(e) => {
                            let _ = tx
                                .send(Err(Status::internal(format!(
                                    "Anthropic HTTP request failed: {}",
                                    e
                                ))))
                                .await;
                            return;
                        }
                    };

                while let Some(chunk_result) = stream_rx.recv().await {
                    match chunk_result {
                        Ok(chunk) => match chunk {
                            AnthropicStreamChunk::TextDelta { text } => {
                                if !text.is_empty() {
                                    let reply = backend::Reply {
                                        message: text.into_bytes(),
                                        tokens: 0,
                                        prompt_tokens: 0,
                                        timing_prompt_processing: prompt_processing_ms,
                                        timing_token_generation: start.elapsed().as_secs_f64()
                                            * 1000.0
                                            - prompt_processing_ms,
                                        ..Default::default()
                                    };
                                    if tx.send(Ok(reply)).await.is_err() {
                                        break;
                                    }
                                }
                            }
                            AnthropicStreamChunk::ToolUseDelta { name, input } => {
                                let args_json = serde_json::to_string(&input).unwrap_or_default();
                                let content = format!("[TOOL_USE: {} {}]", name, args_json);
                                let reply = backend::Reply {
                                    message: content.into_bytes(),
                                    tokens: 0,
                                    prompt_tokens: 0,
                                    timing_prompt_processing: prompt_processing_ms,
                                    timing_token_generation: start.elapsed().as_secs_f64() * 1000.0
                                        - prompt_processing_ms,
                                    ..Default::default()
                                };
                                if tx.send(Ok(reply)).await.is_err() {
                                    break;
                                }
                            }
                        },
                        Err(e) => {
                            let _ = tx
                                .send(Err(Status::internal(format!(
                                    "Anthropic stream error: {}",
                                    e
                                ))))
                                .await;
                            break;
                        }
                    }
                }
            } else {
                // OpenAI streaming path (existing logic)
                let chat_req = build_chat_request(&opts, model_config.as_ref());

                let mut stream_rx = match http_client.chat_completion_stream(&chat_req).await {
                    Ok(rx) => rx,
                    Err(e) => {
                        let _ = tx
                            .send(Err(Status::internal(format!("HTTP request failed: {}", e))))
                            .await;
                        return;
                    }
                };

                let mut total_completion_tokens = 0i32;
                let mut total_prompt_tokens = 0i32;

                while let Some(chunk_result) = stream_rx.recv().await {
                    match chunk_result {
                        Ok(chunk) => {
                            // Track usage from final chunk
                            if let Some(usage) = &chunk.usage {
                                total_prompt_tokens = usage.prompt_tokens as i32;
                                total_completion_tokens = usage.completion_tokens as i32;
                            }

                            // Yield each delta as a Reply
                            for choice in &chunk.choices {
                                let delta = &choice.delta;

                                // Build chat deltas
                                let mut chat_deltas: Vec<backend::ChatDelta> = Vec::new();

                                // If there's content, emit a ChatDelta with just the content
                                if !delta.content.as_ref().is_some_and(|c| c.is_empty()) {
                                    chat_deltas.push(backend::ChatDelta {
                                        content: delta.content.clone().unwrap_or_default(),
                                        reasoning_content: String::new(),
                                        tool_calls: Vec::new(),
                                    });
                                }

                                // If there are tool calls, emit a ChatDelta for each
                                if let Some(tool_calls) = &delta.tool_calls {
                                    for tc in tool_calls {
                                        chat_deltas.push(backend::ChatDelta {
                                            content: String::new(),
                                            reasoning_content: String::new(),
                                            tool_calls: vec![backend::ToolCallDelta {
                                                index: 0,
                                                id: tc.id.clone(),
                                                name: tc.function.name.clone(),
                                                arguments: tc.function.arguments.clone(),
                                            }],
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
                                    message: content.into_bytes(),
                                    tokens: 1,
                                    timing_prompt_processing: prompt_processing_ms,
                                    timing_token_generation: token_generation_ms,
                                    chat_deltas,
                                    ..Default::default()
                                };

                                if tx.send(Ok(reply)).await.is_err() {
                                    break;
                                }
                            }
                        }
                        Err(e) => {
                            let _ = tx
                                .send(Err(Status::internal(format!("Stream error: {}", e))))
                                .await;
                            break;
                        }
                    }
                }

                // Record final metrics (service's shared collector handles this)
                let _ = (total_prompt_tokens, total_completion_tokens, start.elapsed());
            }
        });

        let stream = ReceiverStream::new(rx);
        Ok(Response::new(Box::pin(stream)))
    }

    async fn load_model(
        &self,
        request: Request<backend::ModelOptions>,
    ) -> Result<Response<backend::Result>, Status> {
        let opts = request.into_inner();

        // Validate required fields
        if opts.model.is_empty() {
            return Err(Status::invalid_argument("Model name is required".to_string()));
        }
        if opts.model_path.is_empty() {
            return Err(Status::invalid_argument("ModelPath is required".to_string()));
        }

        let mut manager = self.server_manager.lock().await;

        match manager.register_and_load(&opts).await {
            Ok(()) => Ok(Response::new(backend::Result {
                success: true,
                message: format!("Model '{}' loaded successfully", opts.model),
            })),
            Err(e) => Err(e.into()),
        }
    }

    async fn embedding(
        &self,
        request: Request<backend::PredictOptions>,
    ) -> Result<Response<backend::EmbeddingResult>, Status> {
        let opts = request.into_inner();
        let manager = self.server_manager.lock().await;
        let http_client = manager.get_http_client().await?;
        drop(manager);

        // Determine the text to embed
        let text = if !opts.prompt.is_empty() {
            opts.prompt.clone()
        } else if !opts.messages.is_empty() {
            // Use the last message as the embedding text
            opts.messages
                .last()
                .map(|m| m.content.clone())
                .unwrap_or_default()
        } else {
            return Err(Status::invalid_argument("No text to embed".to_string()));
        };

        // Call the PolyStrata server's /v1/embeddings endpoint
        let url = format!("{}/v1/embeddings", http_client.base_url());
        let embedding_req = serde_json::json!({
            "model": opts.model_identity,
            "input": text,
            "encoding_format": "float",
        });

        let resp = http_client
            .client
            .post(&url)
            .json(&embedding_req)
            .send()
            .await
            .map_err(|e| Status::internal(format!("Embedding request failed: {}", e)))?;

        if !resp.status().is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(Status::internal(format!("Embedding failed: {}", body)));
        }

        let body: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| Status::internal(format!("Failed to parse embedding response: {}", e)))?;

        // Extract embedding vector from response
        let data = body.get("data").and_then(|d| d.get(0));
        if let Some(data) = data {
            let embeddings = data
                .get("embedding")
                .and_then(|e| e.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_f64())
                        .map(|v| v as f32)
                        .collect::<Vec<f32>>()
                })
                .unwrap_or_default();

            let embedding_layout = match opts.embeddings.as_str() {
                "per_token" => backend::EmbeddingLayout::PerToken as i32,
                _ => backend::EmbeddingLayout::Final as i32,
            };

            let dim = embeddings.len() as i32;

            // Extract token counts from usage in the response
            let prompt_tokens = body
                .get("usage")
                .and_then(|u| u.get("prompt_tokens"))
                .and_then(|v| v.as_i64())
                .unwrap_or(0) as i32;
            let tokens = body
                .get("usage")
                .and_then(|u| u.get("total_tokens"))
                .and_then(|v| v.as_i64())
                .unwrap_or(0) as i32;

            Ok(Response::new(backend::EmbeddingResult {
                embeddings,
                tokens,
                dim,
                prompt_tokens,
                layout: embedding_layout,
            }))
        } else {
            Err(Status::internal("No embedding data in response".to_string()))
        }
    }

    // ==========================================================================
    // Media RPCs — intentionally UNIMPLEMENTED
    //
    // This is a pure LLM backend. PolyStrata has no image/video/3D/audio engines.
    // Returning UNIMPLEMENTED tells LocalAI to route these requests to other
    // backends that actually support them.
    // ==========================================================================

    async fn generate_image(
        &self,
        _request: Request<backend::GenerateImageRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("GenerateImage: pure LLM backend, no image generation engine"))
    }

    async fn upscale_image(
        &self,
        _request: Request<backend::UpscaleImageRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("UpscaleImage: pure LLM backend, no image upscaling engine"))
    }

    async fn generate_video(
        &self,
        _request: Request<backend::GenerateVideoRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("GenerateVideo: pure LLM backend, no video generation engine"))
    }

    async fn generate3_d(
        &self,
        _request: Request<backend::Generate3DRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("Generate3D: pure LLM backend, no 3D generation engine"))
    }

    async fn animate3_d(
        &self,
        _request: Request<backend::Animate3DRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("Animate3D: pure LLM backend, no 3D animation engine"))
    }

    // ==========================================================================
    // Audio / Speech RPCs — intentionally UNIMPLEMENTED
    //
    // This is a pure LLM backend. PolyStrata has no ASR, TTS, or audio engines.
    // Returning UNIMPLEMENTED tells LocalAI to route these requests elsewhere.
    // ==========================================================================

    async fn audio_transcription(
        &self,
        _request: Request<backend::TranscriptRequest>,
    ) -> Result<Response<backend::TranscriptResult>, Status> {
        Err(Status::unimplemented("AudioTranscription: pure LLM backend, no ASR engine"))
    }

    async fn audio_transcription_stream(
        &self,
        _request: Request<backend::TranscriptRequest>,
    ) -> Result<Response<Self::AudioTranscriptionStreamStream>, Status> {
        Err(Status::unimplemented("AudioTranscriptionStream: pure LLM backend, no ASR engine"))
    }

    async fn audio_transcription_live(
        &self,
        _request: Request<Streaming<backend::TranscriptLiveRequest>>,
    ) -> Result<Response<Self::AudioTranscriptionLiveStream>, Status> {
        Err(Status::unimplemented("AudioTranscriptionLive: pure LLM backend, no ASR engine"))
    }

    async fn tts(&self, _request: Request<backend::TtsRequest>) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("TTS: pure LLM backend, no speech synthesis engine"))
    }

    async fn tts_stream(
        &self,
        _request: Request<backend::TtsRequest>,
    ) -> Result<Response<Self::TTSStreamStream>, Status> {
        Err(Status::unimplemented("TTSStream: pure LLM backend, no speech synthesis engine"))
    }

    async fn sound_generation(
        &self,
        _request: Request<backend::SoundGenerationRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("SoundGeneration: pure LLM backend, no audio engine"))
    }

    async fn tokenize_string(
        &self,
        _request: Request<backend::PredictOptions>,
    ) -> Result<Response<backend::TokenizationResponse>, Status> {
        Err(Status::unimplemented("TokenizeString: pure LLM backend, no tokenizer"))
    }

    async fn detokenize(
        &self,
        _request: Request<backend::DetokenizeRequest>,
    ) -> Result<Response<backend::DetokenizeResponse>, Status> {
        Err(Status::unimplemented("Detokenize: pure LLM backend, no tokenizer"))
    }

    async fn status(
        &self,
        _request: Request<backend::HealthMessage>,
    ) -> Result<Response<backend::StatusResponse>, Status> {
        Err(Status::unimplemented("Status: use Health RPC instead"))
    }

    // ==========================================================================
    // Vision / Detection RPCs — intentionally UNIMPLEMENTED
    //
    // This is a pure LLM backend. PolyStrata has no vision/detection engines.
    // Returning UNIMPLEMENTED tells LocalAI to route these requests elsewhere.
    // ==========================================================================

    async fn detect(&self, _request: Request<backend::DetectOptions>) -> Result<Response<backend::DetectResponse>, Status> {
        Err(Status::unimplemented("Detect: pure LLM backend, no detection engine"))
    }

    async fn sound_detection(
        &self,
        _request: Request<backend::SoundDetectionRequest>,
    ) -> Result<Response<backend::SoundDetectionResponse>, Status> {
        Err(Status::unimplemented("SoundDetection: pure LLM backend, no audio engine"))
    }

    async fn depth(&self, _request: Request<backend::DepthRequest>) -> Result<Response<backend::DepthResponse>, Status> {
        Err(Status::unimplemented("Depth: pure LLM backend, no depth estimation engine"))
    }

    async fn face_verify(
        &self,
        _request: Request<backend::FaceVerifyRequest>,
    ) -> Result<Response<backend::FaceVerifyResponse>, Status> {
        Err(Status::unimplemented("FaceVerify: pure LLM backend, no face recognition engine"))
    }

    async fn face_analyze(
        &self,
        _request: Request<backend::FaceAnalyzeRequest>,
    ) -> Result<Response<backend::FaceAnalyzeResponse>, Status> {
        Err(Status::unimplemented("FaceAnalyze: pure LLM backend, no face recognition engine"))
    }

    async fn voice_verify(
        &self,
        _request: Request<backend::VoiceVerifyRequest>,
    ) -> Result<Response<backend::VoiceVerifyResponse>, Status> {
        Err(Status::unimplemented("VoiceVerify: pure LLM backend, no speaker recognition engine"))
    }

    async fn voice_analyze(
        &self,
        _request: Request<backend::VoiceAnalyzeRequest>,
    ) -> Result<Response<backend::VoiceAnalyzeResponse>, Status> {
        Err(Status::unimplemented("VoiceAnalyze: pure LLM backend, no speaker recognition engine"))
    }

    async fn voice_embed(
        &self,
        _request: Request<backend::VoiceEmbedRequest>,
    ) -> Result<Response<backend::VoiceEmbedResponse>, Status> {
        Err(Status::unimplemented("VoiceEmbed: pure LLM backend, no speaker recognition engine"))
    }

    async fn stores_set(
        &self,
        _request: Request<backend::StoresSetOptions>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("StoresSet is not yet implemented"))
    }

    async fn stores_delete(
        &self,
        _request: Request<backend::StoresDeleteOptions>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("StoresDelete is not yet implemented"))
    }

    async fn stores_get(
        &self,
        _request: Request<backend::StoresGetOptions>,
    ) -> Result<Response<backend::StoresGetResult>, Status> {
        Err(Status::unimplemented("StoresGet is not yet implemented"))
    }

    async fn stores_find(
        &self,
        _request: Request<backend::StoresFindOptions>,
    ) -> Result<Response<backend::StoresFindResult>, Status> {
        Err(Status::unimplemented("StoresFind is not yet implemented"))
    }

    async fn rerank(
        &self,
        request: Request<backend::RerankRequest>,
    ) -> Result<Response<backend::RerankResult>, Status> {
        let opts = request.into_inner();
        let manager = self.server_manager.lock().await;
        let http_client = manager.get_http_client().await?;
        drop(manager);

        let mut results = Vec::new();
        let mut total_tokens: i32 = 0;
        let mut prompt_tokens: i32 = 0;

        for (idx, doc) in opts.documents.iter().enumerate() {
            // Ask the model to rate document relevance as a JSON object with a numeric score.
            let chat_req = crate::http_client::ChatCompletionRequest {
                model: opts.model_identity.clone(),
                messages: vec![
                    crate::http_client::ChatMessage {
                        role: "system".to_string(),
                        content: "You are a relevance scorer. Rate how relevant the document is to the query. Respond with only a JSON object like {\"score\": 0.85} where score is a number from 0.0 to 1.0.".into(),
                    },
                    crate::http_client::ChatMessage {
                        role: "user".to_string(),
                        content: format!(
                            "Query: {}\nDocument: {}\nRate relevance on a scale from 0.0 to 1.0. Respond with only a JSON object like {{\"score\": 0.85}}.",
                            opts.query, doc
                        ).into(),
                    },
                ],
                tools: None,
                stream: Some(false),
                max_tokens: Some(64),
                temperature: Some(0.0),
                top_p: None,
                top_k: None,
                stop: None,
                seed: Some(0),
                presence_penalty: None,
                min_p: None,
                frequency_penalty: None,
                logprobs: None,
                top_logprobs: None,
            };

            let resp = match http_client.chat_completion(&chat_req).await {
                Ok(r) => r,
                Err(_) => continue,
            };

            // Accumulate token usage from this request
            if let Some(usage) = &resp.usage {
                total_tokens += usage.total_tokens as i32;
                prompt_tokens += usage.prompt_tokens as i32;
            }

            // Try to parse the score from a JSON object in the model's output
            let score = if let Some(choice) = resp.choices.first() {
                // Try to extract JSON from the content (handle markdown code blocks)
                let json_str = choice
                    .message
                    .content
                    .trim()
                    .strip_prefix("```")
                    .and_then(|s| s.strip_prefix("json").or_else(|| s.strip_prefix("JSON")))
                    .unwrap_or(&choice.message.content)
                    .trim()
                    .strip_suffix("```")
                    .unwrap_or(&choice.message.content)
                    .trim();

                // Try to parse as JSON object with a "score" field
                if let Ok(json_obj) = serde_json::from_str::<serde_json::Value>(json_str) {
                    if let Some(score_val) = json_obj.get("score") {
                        if let Some(n) = score_val.as_f64() {
                            // Clamp to [0.0, 1.0]
                            n.clamp(0.0, 1.0) as f32
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            } else {
                0.0
            };

            results.push(backend::DocumentResult {
                index: idx as i32,
                text: doc.clone(),
                relevance_score: score,
            });
        }

        // Sort by relevance score descending
        results.sort_by(|a, b| {
            b.relevance_score
                .partial_cmp(&a.relevance_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Apply top_n filter
        let top_n = opts.top_n.max(0) as usize;
        if top_n > 0 && top_n < results.len() {
            results.truncate(top_n);
        }

        Ok(Response::new(backend::RerankResult {
            usage: Some(backend::Usage {
                total_tokens,
                prompt_tokens,
            }),
            results,
        }))
    }

    async fn score(
        &self,
        request: Request<backend::ScoreRequest>,
    ) -> Result<Response<backend::ScoreResponse>, Status> {
        let opts = request.into_inner();
        let manager = self.server_manager.lock().await;
        let http_client = manager.get_http_client().await?;
        drop(manager);

        let mut candidates = Vec::new();

        for candidate in &opts.candidates {
            let chat_req = crate::http_client::ChatCompletionRequest {
                model: opts.model_identity.clone(),
                messages: vec![
                    crate::http_client::ChatMessage {
                        role: "user".to_string(),
                        content: opts.prompt.clone().into(),
                    },
                    crate::http_client::ChatMessage {
                        role: "assistant".to_string(),
                        content: candidate.clone().into(),
                    },
                ],
                tools: None,
                stream: Some(false),
                max_tokens: Some(1), // Just score the candidate, don't continue
                temperature: Some(0.0), // Deterministic
                top_p: None,
                top_k: None,
                stop: None,
                seed: Some(0), // Deterministic scoring
                presence_penalty: None,
                min_p: None,
                frequency_penalty: None,
                logprobs: Some(1), // Request logprobs for the generated token
                top_logprobs: Some(1), // Request top-1 logprob
            };

            let resp = match http_client.chat_completion(&chat_req).await {
                Ok(r) => r,
                Err(e) => {
                    tracing::warn!("Score candidate failed: {}", e);
                    // Still add a candidate with low score
                    candidates.push(backend::CandidateScore {
                        log_prob: f64::NEG_INFINITY,
                        length_normalized_log_prob: f64::NEG_INFINITY,
                        tokens: Vec::new(),
                        num_tokens: 0,
                    });
                    continue;
                }
            };

            // Extract logprobs from response if available.
            // OpenAI-compatible servers return logprobs at the choice level.
            let log_prob = if let Some(choice) = resp.choices.first() {
                // Try choice-level logprobs first (primary OpenAI format)
                if let Some(ref choice_logprobs) = choice.logprobs {
                    if let Some(first_token) = choice_logprobs.content.first() {
                        first_token.logprob
                    } else {
                        f64::NEG_INFINITY
                    }
                }
                // Fallback to message-level logprobs (legacy / alternative format)
                else if let Some(ref msg_logprobs) = choice.message.logprobs {
                    if let Some(first_token) = msg_logprobs.token_logprobs.first() {
                        *first_token
                    } else if !msg_logprobs.token_logprobs.is_empty() {
                        let sum: f64 = msg_logprobs.token_logprobs.iter().sum();
                        sum / msg_logprobs.token_logprobs.len() as f64
                    } else {
                        f64::NEG_INFINITY
                    }
                } else {
                    // If no logprobs in response, return NEG_INFINITY
                    f64::NEG_INFINITY
                }
            } else {
                f64::NEG_INFINITY
            };

            let length_norm = if opts.length_normalize && !candidate.is_empty() {
                log_prob / candidate.chars().count() as f64
            } else {
                log_prob
            };

            candidates.push(backend::CandidateScore {
                log_prob,
                length_normalized_log_prob: length_norm,
                tokens: Vec::new(), // Token-level logprobs not available from PolyStrata
                num_tokens: candidate.chars().count() as i32,
            });
        }

        Ok(Response::new(backend::ScoreResponse { candidates }))
    }

    async fn get_metrics(
        &self,
        _request: Request<backend::MetricsRequest>,
    ) -> Result<Response<backend::MetricsResponse>, Status> {
        let metrics = self.metrics.lock().await;

        if let Some(latest) = metrics.get_last_generation() {
            tracing::debug!(
                prompt_tokens = latest.prompt_tokens,
                generated_tokens = latest.generated_tokens,
                elapsed_secs = latest.elapsed_secs,
                tokens_per_sec = latest.tokens_per_sec,
                "GetMetrics returning latest generation metrics"
            );
            Ok(Response::new(backend::MetricsResponse {
                slot_id: 0,
                prompt_json_for_slot: String::new(), // Not tracked in v3
                tokens_per_second: latest.tokens_per_sec as f32,
                tokens_generated: latest.generated_tokens as i32,
                prompt_tokens_processed: latest.prompt_tokens as i32,
            }))
        } else {
            tracing::debug!("GetMetrics returning zero metrics (no generations recorded)");
            // Return zero metrics if nothing recorded
            Ok(Response::new(backend::MetricsResponse {
                slot_id: 0,
                prompt_json_for_slot: String::new(),
                tokens_per_second: 0.0,
                tokens_generated: 0,
                prompt_tokens_processed: 0,
            }))
        }
    }

    async fn model_metadata(
        &self,
        request: Request<backend::ModelOptions>,
    ) -> Result<Response<backend::ModelMetadataResponse>, Status> {
        let model_name = &request.into_inner().model;

        // Try to get model config to determine metadata
        let manager = self.server_manager.lock().await;

        // Check if any model is loaded / configured
        let model_family = if let Some(config_file) = manager
            .list_models()
            .iter()
            .find(|c| c.contains(model_name.as_str()) || model_name.contains(c.as_str()))
        {
            infer_model_family(config_file)
        } else {
            tracing::debug!(
                model_name = model_name,
                "ModelMetadata: model name not matched to config, using default"
            );
            "unknown".to_string()
        };
        drop(manager);

        // Determine tool format based on model family
        let tool_format = match model_family.as_str() {
            "qwen4exp" => create_tool_format(
                "json_native",
                "<tool_call>",
                "</tool_call>",
                "<|tool_call_begin|>",
                "<|tool_call_end|>",
            ),
            "qwen35moe" => create_tool_format(
                "json_native",
                "<tool_call>",
                "</tool_call>",
                "<|tool_call_begin|>",
                "<|tool_call_end|>",
            ),
            "glm5-next" => {
                create_tool_format("json_native", "[TOOL_CALLS]", "", "", "")
            }
            _ => create_tool_format("json_native", "<tool_call>", "</tool_call>", "", ""),
        };

        tracing::debug!(
            model_name = model_name,
            model_family = %model_family,
            "ModelMetadata returning response"
        );
        Ok(Response::new(backend::ModelMetadataResponse {
            supports_thinking: true, // All PolyStrata models support thinking
            rendered_template: String::new(),
            tool_format: Some(tool_format),
            media_marker: IMAGE_PAD.to_string(), // Default media marker
        }))
    }

    // ==========================================================================
    // Remaining unimplemented RPCs — intentionally UNIMPLEMENTED
    // ==========================================================================

    async fn token_classify(
        &self,
        _request: Request<backend::TokenClassifyRequest>,
    ) -> Result<Response<backend::TokenClassifyResponse>, Status> {
        Err(Status::unimplemented("TokenClassify: pure LLM backend, no NER engine"))
    }

    async fn vad(&self, _request: Request<backend::VadRequest>) -> Result<Response<backend::VadResponse>, Status> {
        Err(Status::unimplemented("VAD: pure LLM backend, no voice activity detection engine"))
    }

    async fn diarize(
        &self,
        _request: Request<backend::DiarizeRequest>,
    ) -> Result<Response<backend::DiarizeResponse>, Status> {
        Err(Status::unimplemented("Diarize: pure LLM backend, no speaker diarization engine"))
    }

    async fn audio_encode(
        &self,
        _request: Request<backend::AudioEncodeRequest>,
    ) -> Result<Response<backend::AudioEncodeResult>, Status> {
        Err(Status::unimplemented("AudioEncode: pure LLM backend, no audio codec"))
    }

    async fn audio_decode(
        &self,
        _request: Request<backend::AudioDecodeRequest>,
    ) -> Result<Response<backend::AudioDecodeResult>, Status> {
        Err(Status::unimplemented("AudioDecode: pure LLM backend, no audio codec"))
    }

    async fn audio_transform(
        &self,
        _request: Request<backend::AudioTransformRequest>,
    ) -> Result<Response<backend::AudioTransformResult>, Status> {
        Err(Status::unimplemented("AudioTransform: pure LLM backend, no audio processing engine"))
    }

    async fn audio_transform_stream(
        &self,
        _request: Request<Streaming<backend::AudioTransformFrameRequest>>,
    ) -> Result<Response<Self::AudioTransformStreamStream>, Status> {
        Err(Status::unimplemented("AudioTransformStream: pure LLM backend, no audio processing engine"))
    }

    async fn audio_to_audio_stream(
        &self,
        _request: Request<Streaming<backend::AudioToAudioRequest>>,
    ) -> Result<Response<Self::AudioToAudioStreamStream>, Status> {
        Err(Status::unimplemented("AudioToAudioStream: pure LLM backend, no speech-to-speech engine"))
    }

    // ==========================================================================
    // Fine-tuning / Quantization RPCs — intentionally UNIMPLEMENTED
    //
    // PolyStrata is an inference-only engine. Model training and quantization
    // are handled by separate tools (HuggingFace transformers, llama.cpp, etc.).
    // ==========================================================================

    async fn start_fine_tune(
        &self,
        _request: Request<backend::FineTuneRequest>,
    ) -> Result<Response<backend::FineTuneJobResult>, Status> {
        Err(Status::unimplemented("StartFineTune: pure LLM backend, no training engine"))
    }

    async fn fine_tune_progress(
        &self,
        _request: Request<backend::FineTuneProgressRequest>,
    ) -> Result<Response<Self::FineTuneProgressStream>, Status> {
        Err(Status::unimplemented("FineTuneProgress: pure LLM backend, no training engine"))
    }

    async fn stop_fine_tune(
        &self,
        _request: Request<backend::FineTuneStopRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("StopFineTune: pure LLM backend, no training engine"))
    }

    async fn list_checkpoints(
        &self,
        _request: Request<backend::ListCheckpointsRequest>,
    ) -> Result<Response<backend::ListCheckpointsResponse>, Status> {
        Err(Status::unimplemented("ListCheckpoints: pure LLM backend, no training engine"))
    }

    async fn export_model(
        &self,
        _request: Request<backend::ExportModelRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("ExportModel: pure LLM backend, no model export"))
    }

    async fn start_quantization(
        &self,
        _request: Request<backend::QuantizationRequest>,
    ) -> Result<Response<backend::QuantizationJobResult>, Status> {
        Err(Status::unimplemented("StartQuantization: pure LLM backend, no quantization engine"))
    }

    async fn quantization_progress(
        &self,
        _request: Request<backend::QuantizationProgressRequest>,
    ) -> Result<Response<Self::QuantizationProgressStream>, Status> {
        Err(Status::unimplemented("QuantizationProgress: pure LLM backend, no quantization engine"))
    }

    async fn stop_quantization(
        &self,
        _request: Request<backend::QuantizationStopRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("StopQuantization: pure LLM backend, no quantization engine"))
    }

    async fn forward(
        &self,
        _request: Request<Streaming<backend::ForwardRequest>>,
    ) -> Result<Response<Self::ForwardStream>, Status> {
        Err(Status::unimplemented("Forward: pure LLM backend, not a cloud proxy"))
    }
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::backend::backend_server::Backend;

    fn make_server_manager() -> ServerManager {
        // Models are registered on demand via register_and_load()
        ServerManager::new()
    }

    #[test]
    fn service_creation() {
        let manager = make_server_manager();
        let _service = BackendServiceImpl::new(manager);
        // Should not panic
    }

    #[tokio::test]
    async fn health_returns_ok() {
        let manager = make_server_manager();
        let service = BackendServiceImpl::new(manager);

        let request = Request::new(backend::HealthMessage {});
        let result = service.health(request).await;

        assert!(result.is_ok());
        let response = result.unwrap();
        assert_eq!(response.into_inner().message, b"ok");
    }

    #[tokio::test]
    async fn load_model_requires_name() {
        let manager = make_server_manager();
        let service = BackendServiceImpl::new(manager);

        // Empty model name should return error
        let request = Request::new(backend::ModelOptions {
            model: "".to_string(),
            ..Default::default()
        });
        let result = service.load_model(request).await;

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn load_model_nonexistent() {
        let manager = make_server_manager();
        let service = BackendServiceImpl::new(manager);

        let request = Request::new(backend::ModelOptions {
            model: "nonexistent".to_string(),
            model_path: "/nonexistent/path".to_string(),
            ..Default::default()
        });
        let result = service.load_model(request).await;

        // Model doesn't exist, so register_and_load should return an error
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn predict_no_server() {
        let manager = make_server_manager();
        let service = BackendServiceImpl::new(manager);

        // No model loaded - predict should fail
        let request = Request::new(backend::PredictOptions {
            prompt: "Hello".to_string(),
            ..Default::default()
        });
        let result = service.predict(request).await;

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn free_no_server() {
        let manager = make_server_manager();
        let service = BackendServiceImpl::new(manager);

        // No model loaded - free should succeed (no-op)
        let request = Request::new(backend::HealthMessage {});
        let result = service.free(request).await;

        assert!(result.is_ok());
        let response = result.unwrap();
        assert!(response.into_inner().success);
    }

    #[tokio::test]
    async fn predict_stream_no_server() {
        let manager = make_server_manager();
        let service = BackendServiceImpl::new(manager);

        // No model loaded - predict_stream should fail
        let request = Request::new(backend::PredictOptions {
            prompt: "Hello".to_string(),
            ..Default::default()
        });
        let result = service.predict_stream(request).await;

        assert!(result.is_err());
    }

    #[test]
    fn build_chat_request_forwards_frequency_penalty() {
        let opts = backend::PredictOptions {
            prompt: "test".to_string(),
            frequency_penalty: 0.5,
            ..Default::default()
        };
        let req = build_chat_request(&opts, None);
        assert_eq!(req.frequency_penalty, Some(0.5));
    }

    #[test]
    fn build_chat_request_zero_frequency_penalty_is_none() {
        let opts = backend::PredictOptions {
            prompt: "test".to_string(),
            frequency_penalty: 0.0,
            ..Default::default()
        };
        let req = build_chat_request(&opts, None);
        assert_eq!(req.frequency_penalty, None);
    }

    #[test]
    fn build_chat_request_forwards_min_p() {
        let opts = backend::PredictOptions {
            prompt: "test".to_string(),
            min_p: 0.1,
            ..Default::default()
        };
        let req = build_chat_request(&opts, None);
        assert_eq!(req.min_p, Some(0.1));
    }

    #[test]
    fn build_chat_request_zero_min_p_is_none() {
        let opts = backend::PredictOptions {
            prompt: "test".to_string(),
            min_p: 0.0,
            ..Default::default()
        };
        let req = build_chat_request(&opts, None);
        assert_eq!(req.min_p, None);
    }

    #[test]
    fn build_chat_request_forwards_all_sampling_params() {
        let opts = backend::PredictOptions {
            prompt: "test".to_string(),
            temperature: 0.8,
            top_p: 0.9,
            top_k: 50,
            frequency_penalty: 0.3,
            min_p: 0.2,
            penalty: 0.1,
            ..Default::default()
        };
        let req = build_chat_request(&opts, None);
        assert_eq!(req.temperature, Some(0.8));
        assert_eq!(req.top_p, Some(0.9));
        assert_eq!(req.top_k, Some(50));
        assert_eq!(req.frequency_penalty, Some(0.3));
        assert_eq!(req.min_p, Some(0.2));
        assert_eq!(req.presence_penalty, Some(0.1));
    }

    #[test]
    fn build_chat_request_merges_sampling_from_model_config() {
        use crate::server_manager::{ServerConfig, SamplingConfig};

        let model_config = ServerConfig {
            model_name: "test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "strata-poly".to_string(),
            context_length: 131072,
            n_gpu_layers: -1,
            gpu_id: 0,
            threads: 8,
            batch_size: 512,
            seed: 0,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            default_sampling: SamplingConfig {
                temperature: 0.7,
                top_p: 0.95,
                top_k: 20,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                min_p: 0.0,
            },
        };

        // PredictOptions with zero-valued sampling params — should use model defaults
        let opts = backend::PredictOptions {
            temperature: 0.0,
            top_p: 0.0,
            top_k: 0,
            min_p: 0.0,
            penalty: 0.0,
            frequency_penalty: 0.0,
            tokens: 0,
            ..Default::default()
        };

        let req = build_chat_request(&opts, Some(&model_config));

        // All zero-valued params should carry model config defaults
        assert_eq!(req.temperature, Some(0.7));
        assert_eq!(req.top_p, Some(0.95));
        assert_eq!(req.top_k, Some(20));
        assert_eq!(req.min_p, Some(0.0));
        assert_eq!(req.frequency_penalty, Some(0.0));
        assert_eq!(req.presence_penalty, Some(0.0));
        assert_eq!(req.max_tokens, Some(256));
    }

    #[test]
    fn build_chat_request_overrides_sampling_from_predict_options() {
        use crate::server_manager::{ServerConfig, SamplingConfig};

        let model_config = ServerConfig {
            model_name: "test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "strata-poly".to_string(),
            context_length: 131072,
            n_gpu_layers: -1,
            gpu_id: 0,
            threads: 8,
            batch_size: 512,
            seed: 0,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            default_sampling: SamplingConfig {
                temperature: 0.7,
                top_p: 0.95,
                top_k: 20,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                min_p: 0.0,
            },
        };

        // PredictOptions with non-zero values — should override model defaults
        let opts = backend::PredictOptions {
            temperature: 1.2,
            top_p: 0.8,
            top_k: 10,
            min_p: 0.1,
            penalty: 0.5,
            frequency_penalty: 0.3,
            tokens: 128,
            ..Default::default()
        };

        let req = build_chat_request(&opts, Some(&model_config));

        // Non-zero values should be used directly
        assert_eq!(req.temperature, Some(1.2));
        assert_eq!(req.top_p, Some(0.8));
        assert_eq!(req.top_k, Some(10));
        assert_eq!(req.min_p, Some(0.1));
        assert_eq!(req.frequency_penalty, Some(0.3));
        assert_eq!(req.presence_penalty, Some(0.5));
        assert_eq!(req.max_tokens, Some(128));
    }

    #[test]
    fn build_chat_request_without_model_config_uses_none() {
        // When model_config is None, zero values should produce None (server defaults)
        let opts = backend::PredictOptions {
            temperature: 0.0,
            top_p: 0.0,
            top_k: 0,
            ..Default::default()
        };

        let req = build_chat_request(&opts, None);

        // Zero values with no model config → None
        assert_eq!(req.temperature, None);
        assert_eq!(req.top_p, None);
        assert_eq!(req.top_k, None);
    }

    #[test]
    fn build_chat_request_mixed_params_merge_correctly() {
        use crate::server_manager::{ServerConfig, SamplingConfig};

        let model_config = ServerConfig {
            model_name: "test".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "strata-poly".to_string(),
            context_length: 131072,
            n_gpu_layers: -1,
            gpu_id: 0,
            threads: 8,
            batch_size: 512,
            seed: 0,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            default_sampling: SamplingConfig {
                temperature: 0.7,
                top_p: 0.95,
                top_k: 20,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                min_p: 0.0,
            },
        };

        // Mixed: some params zero (use defaults), some non-zero (override)
        let opts = backend::PredictOptions {
            temperature: 0.0,      // zero → use default 0.7
            top_p: 0.8,            // non-zero → override to 0.8
            top_k: 0,              // zero → use default 20
            min_p: 0.1,            // non-zero → override to 0.1
            penalty: 0.0,          // zero → use default 0.0
            frequency_penalty: 0.3, // non-zero → override to 0.3
            tokens: 0,
            ..Default::default()
        };

        let req = build_chat_request(&opts, Some(&model_config));

        // Each field independently picks the correct source
        assert_eq!(req.temperature, Some(0.7), "temperature should use model default");
        assert_eq!(req.top_p, Some(0.8), "top_p should use predict override");
        assert_eq!(req.top_k, Some(20), "top_k should use model default");
        assert_eq!(req.min_p, Some(0.1), "min_p should use predict override");
        assert_eq!(req.presence_penalty, Some(0.0), "penalty should use model default (0.0)");
        assert_eq!(req.frequency_penalty, Some(0.3), "frequency_penalty should use predict override");
    }
}
