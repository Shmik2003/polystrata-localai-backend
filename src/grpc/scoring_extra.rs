//! Scoring RPCs: score, get_metrics, model_metadata.

use tonic::{Request, Response, Status};

use async_openai::types::chat::{
    ChatCompletionRequestAssistantMessage,
    ChatCompletionRequestAssistantMessageContent,
    ChatCompletionRequestMessage,
    ChatCompletionRequestUserMessage,
    ChatCompletionRequestUserMessageContent,
    CreateChatCompletionRequestArgs,
    StopConfiguration,
};
use crate::openai_extensions::ChatCompletionRequestExt;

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
        let messages: Vec<ChatCompletionRequestMessage> = vec![
            ChatCompletionRequestUserMessage {
                content: ChatCompletionRequestUserMessageContent::Text(opts.prompt.clone()),
                ..Default::default()
            }
            .into(),
            ChatCompletionRequestAssistantMessage {
                content: Some(ChatCompletionRequestAssistantMessageContent::Text(candidate.clone())),
                ..Default::default()
            }
            .into(),
        ];

        let chat_req = ChatCompletionRequestExt {
            base: CreateChatCompletionRequestArgs::default()
                .model(opts.model_identity.clone())
                .messages(messages)
                .max_completion_tokens(1_u32)
                .stop(StopConfiguration::String("</tool_call>".to_string()))
                .seed(0_i64)
                .build()
                .unwrap(),
            thinking: None,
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
                if let Some(ref content) = lp.content {
                    if let Some(first) = content.first() {
                        first.logprob as f64
                    } else {
                        f64::NEG_INFINITY
                    }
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
