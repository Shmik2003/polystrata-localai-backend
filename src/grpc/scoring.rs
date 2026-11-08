//! Scoring RPC helpers: embedding, rerank.

use tonic::{Request, Response, Status};

use super::BackendServiceImpl;
use crate::backend;
use async_openai::types::chat::{
    ChatCompletionRequestMessage,
    ChatCompletionRequestSystemMessage,
    ChatCompletionRequestSystemMessageContent,
    ChatCompletionRequestUserMessage,
    ChatCompletionRequestUserMessageContent,
    CreateChatCompletionRequestArgs,
    StopConfiguration,
};
use crate::openai_extensions::ChatCompletionRequestExt;
use tracing::{debug, error, info, warn};

pub(crate) async fn embedding_impl(
    service: &BackendServiceImpl,
    request: Request<backend::PredictOptions>,
) -> Result<Response<backend::EmbeddingResult>, Status> {
    let opts = request.into_inner();
    info!(
        model = %opts.model_identity,
        text_len = if !opts.prompt.is_empty() {
            opts.prompt.len()
        } else if !opts.messages.is_empty() {
            opts.messages.last().map(|m| m.content.len()).unwrap_or(0)
        } else {
            0
        },
        "Embedding request started"
    );

    let manager = service.server_manager.lock().await;
    let http_client = manager.get_http_client().await?;
    drop(manager);

    let text = if !opts.prompt.is_empty() {
        opts.prompt.clone()
    } else if !opts.messages.is_empty() {
        opts.messages
            .last()
            .map(|m| m.content.clone())
            .unwrap_or_default()
    } else {
        return Err(Status::invalid_argument("No text to embed".to_string()));
    };

    let url = format!("{}/v1/embeddings", http_client.base_url());
    let embedding_req = serde_json::json!({
        "model": opts.model_identity,
        "input": text,
        "encoding_format": "float",
    });

    let resp = http_client
        .reqwest_client()
        .post(&url)
        .json(&embedding_req)
        .send()
        .await
        .map_err(|e| Status::internal(format!("Embedding request failed: {}", e)))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        error!(url = %url, status = %status, "Embedding request HTTP error");
        return Err(Status::internal(format!("Embedding failed: {}", body)));
    }

    let body: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| Status::internal(format!("Failed to parse embedding response: {}", e)))?;

    if let Some(data) = body.get("data").and_then(|d| d.get(0)) {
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

        info!(model = %opts.model_identity, embedding_dim = dim, "Embedding request completed");

        Ok(Response::new(backend::EmbeddingResult {
            embeddings,
            tokens,
            dim,
            prompt_tokens,
            layout: embedding_layout,
        }))
    } else {
        Err(Status::internal(
            "No embedding data in response".to_string(),
        ))
    }
}

pub(crate) async fn rerank_impl(
    service: &BackendServiceImpl,
    request: Request<backend::RerankRequest>,
) -> Result<Response<backend::RerankResult>, Status> {
    let opts = request.into_inner();
    info!(
        query = %opts.query,
        documents_count = opts.documents.len(),
        top_n = opts.top_n,
        "Rerank request started"
    );

    let manager = service.server_manager.lock().await;
    let http_client = manager.get_http_client().await?;
    drop(manager);

    let mut results = Vec::new();
    let mut total_tokens: i32 = 0;
    let mut prompt_tokens: i32 = 0;

    for (idx, doc) in opts.documents.iter().enumerate() {
        debug!(doc_index = idx, doc_len = doc.len(), "Processing rerank document");

        let messages: Vec<ChatCompletionRequestMessage> = vec![
            ChatCompletionRequestSystemMessage {
                content: ChatCompletionRequestSystemMessageContent::Text(
                    "You are a relevance scorer. Rate how relevant the document is to the query. Respond with only a JSON object like {\"score\": 0.85} where score is a number from 0.0 to 1.0.".to_string(),
                ),
                ..Default::default()
            }
            .into(),
            ChatCompletionRequestUserMessage {
                content: ChatCompletionRequestUserMessageContent::Text(format!(
                    "Query: {}\nDocument: {}\nRate relevance on a scale from 0.0 to 1.0. Respond with only a JSON object like {{\"score\": 0.85}}.",
                    opts.query, doc
                )),
                ..Default::default()
            }
            .into(),
        ];

        let chat_req = ChatCompletionRequestExt {
            base: CreateChatCompletionRequestArgs::default()
                .model(opts.model_identity.clone())
                .messages(messages)
                .max_completion_tokens(64_u32)
                .stop(StopConfiguration::String("```".to_string()))
                .seed(0_i64)
                .build()
                .unwrap(),
            thinking: None,
        };

        let resp = match http_client.chat_completion(&chat_req).await {
            Ok(r) => r,
            Err(e) => {
                warn!(doc_index = idx, error = %e, "Rerank document HTTP error, skipping");
                continue;
            }
        };

        if let Some(usage) = &resp.usage {
            total_tokens += usage.total_tokens as i32;
            prompt_tokens += usage.prompt_tokens as i32;
        }

        let score = if let Some(choice) = resp.choices.first() {
            let json_str = choice
                .message
                .content()
                .unwrap_or("")
                .trim()
                .strip_prefix("```")
                .and_then(|s| s.strip_prefix("json").or_else(|| s.strip_prefix("JSON")))
                .unwrap_or_else(|| {
                    choice
                        .message
                        .content()
                        .unwrap_or("")
                })
                .trim()
                .strip_suffix("```")
                .unwrap_or_else(|| {
                    choice
                        .message
                        .content()
                        .unwrap_or("")
                })
                .trim();

            if let Ok(json_obj) = serde_json::from_str::<serde_json::Value>(json_str) {
                if let Some(score_val) = json_obj.get("score") {
                    if let Some(n) = score_val.as_f64() {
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

    results.sort_by(|a, b| {
        b.relevance_score
            .partial_cmp(&a.relevance_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let top_n = opts.top_n.max(0) as usize;
    if top_n > 0 && top_n < results.len() {
        results.truncate(top_n);
    }

    info!(
        query = %opts.query,
        total_docs = opts.documents.len(),
        ranked_docs = results.len(),
        "Rerank request completed"
    );

    Ok(Response::new(backend::RerankResult {
        usage: Some(backend::Usage {
            total_tokens,
            prompt_tokens,
        }),
        results,
    }))
}
