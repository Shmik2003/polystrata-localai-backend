//! Embedding scoring implementation.

use tonic::{Request, Response, Status};

use crate::grpc::BackendServiceImpl;
use crate::backend;
use tracing::{error, info};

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
            opts.messages.last().map_or(0, |m| m.content.len())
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
        .map_err(|e| Status::internal(format!("Embedding request failed: {e}")))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        error!(url = %url, status = %status, "Embedding request HTTP error");
        return Err(Status::internal(format!("Embedding failed: {body}")));
    }

    let body: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| Status::internal(format!("Failed to parse embedding response: {e}")))?;

    if let Some(data) = body.get("data").and_then(|d| d.get(0)) {
        let embeddings = data
            .get("embedding")
            .and_then(|e| e.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(serde_json::Value::as_f64)
                    // Allow: embedding values from OpenAI API are always within f32 range.
                    .map(|v| v as f32)
                    .collect::<Vec<f32>>()
            })
            .unwrap_or_default();

        let embedding_layout = match opts.embeddings.as_str() {
            "per_token" => 0,
            _ => 1,
        };

        let dim = embeddings.len().min(i32::MAX as usize) as i32;
        let prompt_tokens = body
            .get("usage")
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(serde_json::Value::as_i64)
            .map_or(0i32, |v| v.max(0).min(i64::from(i32::MAX)) as i32);
        let tokens = body
            .get("usage")
            .and_then(|u| u.get("total_tokens"))
            .and_then(serde_json::Value::as_i64)
            .map_or(0i32, |v| v.max(0).min(i64::from(i32::MAX)) as i32);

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
