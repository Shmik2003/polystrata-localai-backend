//! Scoring RPCs: score, get_metrics, model_metadata.

use tonic::{Request, Response, Status};

use super::helpers::{create_tool_format, infer_model_family, IMAGE_PAD};
use super::BackendServiceImpl;
use crate::backend;

pub(crate) async fn score_impl(
    service: &BackendServiceImpl,
    request: Request<backend::ScoreRequest>,
) -> Result<Response<backend::ScoreResponse>, Status> {
    let opts = request.into_inner();
    let manager = service.server_manager.lock().await;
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
            max_tokens: Some(1),
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            stop: None,
            seed: Some(0),
            presence_penalty: None,
            min_p: None,
            frequency_penalty: None,
            logprobs: Some(1),
            top_logprobs: Some(1),
        };
        let resp = match http_client.chat_completion(&chat_req).await {
            Ok(r) => r,
            Err(e) => {
                tracing::warn!("Score candidate failed: {}", e);
                candidates.push(backend::CandidateScore {
                    log_prob: f64::NEG_INFINITY,
                    length_normalized_log_prob: f64::NEG_INFINITY,
                    tokens: Vec::new(),
                    num_tokens: 0,
                });
                continue;
            }
        };

        let log_prob = if let Some(choice) = resp.choices.first() {
            if let Some(ref lp) = choice.logprobs {
                if let Some(first) = lp.content.first() {
                    first.logprob
                } else {
                    f64::NEG_INFINITY
                }
            } else if let Some(ref msg_lp) = choice.message.logprobs {
                if let Some(first) = msg_lp.token_logprobs.first() {
                    *first
                } else if !msg_lp.token_logprobs.is_empty() {
                    let sum: f64 = msg_lp.token_logprobs.iter().sum();
                    sum / msg_lp.token_logprobs.len() as f64
                } else {
                    f64::NEG_INFINITY
                }
            } else {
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
            tokens: Vec::new(),
            num_tokens: candidate.chars().count() as i32,
        });
    }
    Ok(Response::new(backend::ScoreResponse { candidates }))
}

pub(crate) async fn get_metrics_impl(
    service: &BackendServiceImpl,
    _request: Request<backend::MetricsRequest>,
) -> Result<Response<backend::MetricsResponse>, Status> {
    let metrics = service.metrics.lock().await;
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
            prompt_json_for_slot: String::new(),
            tokens_per_second: latest.tokens_per_sec as f32,
            tokens_generated: latest.generated_tokens as i32,
            prompt_tokens_processed: latest.prompt_tokens as i32,
        }))
    } else {
        tracing::debug!("GetMetrics returning zero metrics (no generations recorded)");
        Ok(Response::new(backend::MetricsResponse {
            slot_id: 0,
            prompt_json_for_slot: String::new(),
            tokens_per_second: 0.0,
            tokens_generated: 0,
            prompt_tokens_processed: 0,
        }))
    }
}

pub(crate) async fn model_metadata_impl(
    service: &BackendServiceImpl,
    request: Request<backend::ModelOptions>,
) -> Result<Response<backend::ModelMetadataResponse>, Status> {
    let model_name = &request.into_inner().model;
    let manager = service.server_manager.lock().await;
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
        "glm5-next" => create_tool_format("json_native", "[TOOL_CALLS]", "", "", ""),
        _ => create_tool_format("json_native", "<tool_call>", "</tool_call>", "", ""),
    };
    tracing::debug!(model_name = model_name, model_family = %model_family, "ModelMetadata returning response");
    Ok(Response::new(backend::ModelMetadataResponse {
        supports_thinking: true,
        rendered_template: String::new(),
        tool_format: Some(tool_format),
        media_marker: IMAGE_PAD.to_string(),
    }))
}
