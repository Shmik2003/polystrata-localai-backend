//! HTTP client for communicating with PolyStrata's OpenAI-compatible API.
//!
//! Provides `PolyStrataHttpClient` with methods for:
//! - Non-streaming chat completion (POST `/v1/chat/completions`)
//! - Streaming chat completion via SSE (via `openai_oxide::SseStream`)
//! - Health checks (GET `/health`)
//! - Model listing (GET `/v1/models`)

use crate::error::BridgeError;
use crate::grpc::helpers::SSE_CHANNEL_SIZE;
use tokio::sync::mpsc;
use tracing::{debug, info};

/// HTTP client for PolyStrata server communication.
///
/// Wraps `openai_oxide::OpenAI` for OpenAI-compatible endpoints
/// and `reqwest::Client` for the health check endpoint.
pub struct PolyStrataHttpClient {
    openai_client: openai_oxide::OpenAI,
    client: reqwest::Client,
    base_url: String,
}

impl PolyStrataHttpClient {
    /// Create a new HTTP client.
    pub fn new(base_url: String) -> Self {
        Self {
            // Use a dummy API key — PolyStrata server is a proxy that handles auth itself.
            // openai_client: openai_oxide::OpenAI::new(""),
            openai_client: openai_oxide::OpenAI::with_config(
                openai_oxide::config::ClientConfig::new("").base_url(format!("{}/v1", &base_url)),
            ),
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(300))
                .build()
                .expect("failed to build HTTP client"),
            base_url,
        }
    }

    /// Create a new HTTP client with a custom base URL.
    pub fn with_base_url(&self, base_url: String) -> Self {
        Self {
            openai_client: self.openai_client.clone(),
            client: self.client.clone(),
            base_url,
        }
    }

    /// Check the health of the PolyStrata server.
    pub async fn health(&self) -> Result<bool, BridgeError> {
        let url = format!("{}/health", self.base_url);
        info!(url = %url, "Health check request");
        let resp = self.client.get(&url).send().await?;
        let status = resp.status();
        debug!(url = %url, status = %status, "Health check response");
        Ok(status.is_success())
    }

    /// List available models.
    pub async fn list_models(&self) -> Result<openai_oxide::types::model::ModelList, BridgeError> {
        let resp = self.openai_client.models().list().await?;
        Ok(resp)
    }

    /// Non-streaming chat completion.
    pub async fn chat_completion(
        &self,
        req: &openai_oxide::types::chat::ChatCompletionRequest,
    ) -> Result<openai_oxide::types::chat::ChatCompletionResponse, BridgeError> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        info!(
            url = %url,
            model = %req.model,
            messages_count = req.messages.len(),
            has_tools = req.tools.is_some(),
            stream = ?req.stream,
            max_tokens = ?req.max_completion_tokens,
            "Chat completion request"
        );
        let resp = self
            .openai_client
            .chat()
            .completions()
            .create(req.clone())
            .await?;
        debug!(
            url = %url, model = %resp.model, choices = resp.choices.len(),
            prompt_tokens = ?resp.usage.as_ref().map(|u| u.prompt_tokens),
            completion_tokens = ?resp.usage.as_ref().map(|u| u.completion_tokens),
            "Chat completion response"
        );
        Ok(resp)
    }

    /// Streaming chat completion — returns a channel receiver for SSE chunks.
    pub async fn chat_completion_stream(
        &self,
        req: &openai_oxide::types::chat::ChatCompletionRequest,
    ) -> Result<
        mpsc::Receiver<Result<openai_oxide::types::chat::ChatCompletionChunk, BridgeError>>,
        BridgeError,
    > {
        let url = format!("{}/v1/chat/completions", self.base_url);
        info!(
            url = %url,
            model = %req.model,
            messages_count = req.messages.len(),
            "Chat completion stream request"
        );
        let stream = self
            .openai_client
            .chat()
            .completions()
            .create_stream(req.clone())
            .await?;

        let (tx, rx) = mpsc::channel(SSE_CHANNEL_SIZE);
        tokio::spawn(async move {
            use futures::StreamExt;
            let mut stream = stream;
            while let Some(event) = stream.next().await {
                match event {
                    Ok(chunk) => {
                        let _ = tx.send(Ok(chunk)).await;
                    }
                    Err(e) => {
                        let _ = tx.send(Err(BridgeError::from(e))).await;
                        break;
                    }
                }
            }
        });
        Ok(rx)
    }

    /// Get the health URL for this client.
    pub fn health_url(&self) -> String {
        format!("{}/health", self.base_url)
    }

    /// Get the API URL for this client.
    pub fn api_url(&self) -> String {
        format!("{}/v1/chat/completions", self.base_url)
    }

    /// Get the base URL for this client (without path).
    pub fn base_url(&self) -> String {
        self.base_url.clone()
    }

    /// Get the raw reqwest client (for LocalAI-specific endpoints like embeddings).
    pub(crate) fn reqwest_client(&self) -> &reqwest::Client {
        &self.client
    }
}
