//! Prediction RPC helpers: health, free, predict, load_model.

use tonic::{Request, Response, Status};

use super::helpers::build_chat_request;
use super::BackendServiceImpl;
use crate::anthropic::{detect_anthropic_format, AnthropicContentBlock};
use crate::backend;
use tracing::{debug, error, info, warn};

pub(crate) async fn health_impl(
    _service: &BackendServiceImpl,
    _request: Request<backend::HealthMessage>,
) -> Result<Response<backend::Reply>, Status> {
    tracing::debug!("Health check requested");
    Ok(Response::new(backend::Reply {
        message: b"OK".to_vec(),
        ..Default::default()
    }))
}

pub(crate) async fn free_impl(
    service: &BackendServiceImpl,
    _request: Request<backend::HealthMessage>,
) -> Result<Response<backend::Result>, Status> {
    let mut manager = service.server_manager.lock().await;

    match manager.unload_model().await {
        Ok(()) => Ok(Response::new(backend::Result {
            success: true,
            message: "Model unloaded successfully".to_string(),
        })),
        Err(e) => Err(Status::internal(format!("Failed to free model: {e}"))),
    }
}
pub(crate) async fn predict_impl(
    service: &BackendServiceImpl,
    request: Request<backend::PredictOptions>,
) -> Result<Response<backend::Reply>, Status> {
    let opts = request.into_inner();

    info!(
        model = %opts.model_identity,
        prompt_len = opts.prompt.len(),
        messages_count = opts.messages.len(),
        "Prediction request started"
    );

    // Tool call limit check (NFR-4: max 8 tools)
    use super::helpers::MAX_TOOL_CALLS;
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
    let manager = service.server_manager.lock().await;

    // Check if the server has crashed (exit code captured instantly by watcher task)
    if let Some(exit_info) = manager.get_server_crash_info().await {
        if !exit_info.was_clean {
            let status_msg = if let Some(signal) = exit_info.signal {
                format!("PolyStrata server killed by signal {} (exit code {})", signal, exit_info.exit_code)
            } else {
                format!("PolyStrata server exited with code {}", exit_info.exit_code)
            };
            drop(manager);
            warn!(exit_code = exit_info.exit_code, signal = ?exit_info.signal, "Server crashed. Returning UNAVAILABLE to LocalAI.");
            return Err(Status::unavailable(status_msg));
        }
    }

    let model_registered = !manager.list_models().is_empty();
    let http_client = manager.get_http_client().await;
    drop(manager);
    let http_client = match http_client {
        Ok(client) => client,
        Err(_) if model_registered => {
            warn!(
                "Model is registered but server is not running");
            return Err(Status::unavailable(
                "Model is registered but server is not running",
            ));
        }
        Err(e) => return Err(e.into()),
    };
    let is_anthropic = detect_anthropic_format(&opts.metadata);
    info!(is_anthropic = is_anthropic, "Request path selected");
    let start = std::time::Instant::now();
    let reply = if is_anthropic {
        // Anthropic path
        let chat_req = build_chat_request(&opts, false);
        let anthropic_req = crate::anthropic::build_anthropic_request(&chat_req);
        debug!(anthropic_request_model = %anthropic_req.model, "Building Anthropic request");

        let anthropic_resp = match http_client.anthropic_completion(&anthropic_req).await {
            Ok(r) => {
                debug!(
                    response_len = r.content.len(),
                    stop_reason = %r.stop_reason,
                    "Anthropic HTTP response received"
                );
                r
            }
            Err(e) => {
                error!(error = %e, "Anthropic HTTP request failed");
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
                    let args_json = serde_json::to_string(&input).unwrap_or_default();
                    content_parts.push(format!("[TOOL_USE: {} {}]", name, args_json));
                }
            }
        }
        let content = content_parts.join("");
        let elapsed = start.elapsed();
        let elapsed_secs = elapsed.as_secs_f64();
        // Record metrics for Anthropic path (same as OpenAI path)
        // Anthropic response doesn't provide token counts, estimate from content length
        let prompt_tokens = 0u32; // Not available from Anthropic non-streaming response
        let completion_tokens = content.chars().count() as u32;
        let mut metrics = service.metrics.lock().await;
        metrics.record_generation(prompt_tokens, completion_tokens, elapsed_secs);
        drop(metrics);
        backend::Reply {
            message: content.into_bytes(),
            tokens: 0,
            prompt_tokens: 0,
            timing_prompt_processing: 0.0,
            timing_token_generation: elapsed_secs * 1000.0,
            ..Default::default()
        }
    } else {
        let chat_req = build_chat_request(&opts, false);
        let response = match http_client.chat_completion(&chat_req).await {
            Ok(resp) => {
                debug!(
                    choices_count = resp.choices.len(),
                    prompt_tokens = ?resp.usage.as_ref().map(|u| u.prompt_tokens),
                    completion_tokens = ?resp.usage.as_ref().map(|u| u.completion_tokens),
                    "OpenAI HTTP response received"
                );
                resp
            }
            Err(e) => {
                error!(error = %e, "OpenAI HTTP request failed");
                return Err(Status::internal(format!("HTTP request failed: {}", e)));
            }
        };
        let elapsed = start.elapsed();
        let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
        let prompt_tokens = response
            .usage
            .as_ref()
            .map(|u| u.prompt_tokens)
            .unwrap_or(0);
        let completion_tokens = response
            .usage
            .as_ref()
            .map(|u| u.completion_tokens)
            .unwrap_or(0);
        let mut metrics = service.metrics.lock().await;
        metrics.record_generation(prompt_tokens, completion_tokens, elapsed.as_secs_f64());
        drop(metrics);

        if let Some(choice) = response.choices.first() {
            let content = &choice.message.content;
            let mut chat_deltas = Vec::new();
            if let Some(tool_calls) = &choice.message.tool_calls {
                let tool_call_deltas: Vec<backend::ToolCallDelta> = tool_calls
                    .iter()
                    .enumerate()
                    .map(|(i, tc)| backend::ToolCallDelta {
                        index: i as i32,
                        id: tc.id.clone(),
                        name: tc.function.name.clone(),
                        arguments: tc.function.arguments.clone(),
                    })
                    .collect();
                chat_deltas.push(backend::ChatDelta {
                    content: String::new(),
                    reasoning_content: String::new(),
                    tool_calls: tool_call_deltas,
                });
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

    let elapsed = start.elapsed();
    info!(
        model = %opts.model_identity,
        elapsed_ms = elapsed.as_secs_f64() * 1000.0,
        "Prediction request completed"
    );

    Ok(Response::new(reply))
}

pub(crate) async fn load_model_impl(
    service: &BackendServiceImpl,
    request: Request<backend::ModelOptions>,
) -> Result<Response<backend::Result>, Status> {
    let opts = request.into_inner();

    tracing::info!(
        model = %opts.model,
        model_path = %opts.model_path,
        model_file = %opts.model_file,
        context_size = opts.context_size,
        ngpu_layers = opts.ngpu_layers,
        threads = opts.threads,
        options_count = opts.options.len(),
        "LoadModel called by LocalAI"
    );

    // Validate required fields
    if opts.model.is_empty() {
        return Err(Status::invalid_argument(
            "Model name is required".to_string(),
        ));
    }
    if opts.model_path.is_empty() {
        return Err(Status::invalid_argument(
            "ModelPath is required".to_string(),
        ));
    }
    if opts.model_file.is_empty() {
        return Err(Status::invalid_argument(
            "ModelFile is required".to_string(),
        ));
    }

    let mut manager = service.server_manager.lock().await;

    match manager.register_and_load(&opts).await {
        Ok(()) => Ok(Response::new(backend::Result {
            success: true,
            message: format!("Model '{}' loaded successfully", opts.model),
        })),
        Err(e) => Err(e.into()),
    }
}
