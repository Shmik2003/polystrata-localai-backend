//! Rerank scoring implementation.

use genai::chat::{ChatMessage, ChatOptions, ChatRequest};
use tonic::{Request, Response, Status};

use crate::grpc::BackendServiceImpl;
use crate::backend;
use tracing::{debug, info, warn};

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

        let messages: Vec<ChatMessage> = vec![
            ChatMessage::system(
                "You are a relevance scorer. Rate how relevant the document is to the query. Respond with only a JSON object like {\"score\": 0.85} where score is a number from 0.0 to 1.0.",
            ),
            ChatMessage::user(format!(
                "Query: {}\nDocument: {}\nRate relevance on a scale from 0.0 to 1.0. Respond with only a JSON object like {{\"score\": 0.85}}.",
                opts.query, doc
            )),
        ];

        let chat_req = ChatRequest::new(messages);
        let options = ChatOptions::default()
            .with_max_tokens(64_u32)
            .with_seed(0_u64);

        let resp = match http_client.exec_chat(&opts.model_identity, chat_req, Some(&options)).await {
            Ok(r) => r,
            Err(e) => {
                warn!(doc_index = idx, error = %e, "Rerank document HTTP error, skipping");
                continue;
            }
        };

        let usage = &resp.usage;
        total_tokens += usage.total_tokens.map_or(0i32, |v| i64::from(v.max(0)).min(i64::from(i32::MAX)) as i32);
        prompt_tokens += usage.prompt_tokens.map_or(0i32, |v| i64::from(v.max(0)).min(i64::from(i32::MAX)) as i32);

        let score = if let Some(content) = resp.first_text() {
            let json_str = content
                .trim()
                .strip_prefix("```")
                .and_then(|s| s.strip_prefix("json").or_else(|| s.strip_prefix("JSON")))
                .unwrap_or(content)
                .trim()
                .strip_suffix("```")
                .unwrap_or(content)
                .trim();

            if let Ok(json_obj) = serde_json::from_str::<serde_json::Value>(json_str) {
                if let Some(score_val) = json_obj.get("score") {
                    if let Some(n) = score_val.as_f64() {
                    // Allow: values from API are clamped to [0,1], always within f32 range.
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
            index: idx.min(i32::MAX as usize) as i32,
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
