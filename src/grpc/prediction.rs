//! Prediction RPC helpers: health, free, predict, load_model.

use tonic::{Request, Response, Status};

use super::helpers::{build_chat_options, build_chat_request, MAX_TOOL_CALLS};
use super::BackendServiceImpl;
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
        tools_json_len = opts.tools.len(),
        tool_choice_json_len = opts.tool_choice.len(),
        "Prediction request started"
    );

    // Tool call limit check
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
    let manager = service.server_manager.lock().await;

    // Check if the server has crashed (exit code captured instantly by watcher task)
    if let Some(exit_info) = manager.get_server_crash_info().await
        && !exit_info.was_clean
    {
        let status_msg = if let Some(signal) = exit_info.signal {
            format!("PolyStrata server killed by signal {} (exit code {})", signal, exit_info.exit_code)
        } else {
            format!("PolyStrata server exited with code {}", exit_info.exit_code)
        };
        drop(manager);
        warn!(exit_code = exit_info.exit_code, signal = ?exit_info.signal, "Server crashed. Returning UNAVAILABLE to LocalAI.");
        return Err(Status::unavailable(status_msg));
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
    let start = std::time::Instant::now();
    let chat_req = build_chat_request(&opts, false, &opts.model_identity);
    let options = build_chat_options(&opts);
    let response = match http_client.exec_chat(&opts.model_identity, chat_req, Some(&options)).await {
        Ok(resp) => {
            debug!(
                content = ?resp.first_text(),
                prompt_tokens = ?resp.usage.prompt_tokens,
                completion_tokens = ?resp.usage.completion_tokens,
                "genai HTTP response received"
            );
            resp
        }
        Err(e) => {
            error!(error = %e, "genai HTTP request failed");
            return Err(Status::internal(format!("HTTP request failed: {}", e)));
        }
    };
    let elapsed = start.elapsed();
    let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
    let prompt_tokens = response.usage.prompt_tokens.unwrap_or(0) as u32;
    let completion_tokens = response.usage.completion_tokens.unwrap_or(0) as u32;
    let mut metrics = service.metrics.lock().await;
    metrics.record_generation(prompt_tokens, completion_tokens, elapsed.as_secs_f64());
    drop(metrics);

    let reply = if let Some(choice) = response.first_text() {
        let content = choice;
        let reasoning = response.reasoning_content.as_deref().unwrap_or("");
        let mut chat_deltas = Vec::new();
        let tool_calls = response.tool_calls();
        if !tool_calls.is_empty() {
            let tool_call_deltas: Vec<backend::ToolCallDelta> = tool_calls
                .iter()
                .enumerate()
                .map(|(i, tc)| backend::ToolCallDelta {
                    index: i as i32,
                    id: tc.call_id.clone(),
                    name: tc.fn_name.clone(),
                    arguments: serde_json::to_string(&tc.fn_arguments).unwrap_or_default(),
                })
                .collect();
            chat_deltas.push(backend::ChatDelta {
                content: String::new(),
                reasoning_content: reasoning.to_string(),
                tool_calls: tool_call_deltas,
            });
        }
        backend::Reply {
            message: content.to_string().into_bytes(),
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
