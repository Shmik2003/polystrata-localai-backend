//! HTTP client for communicating with PolyStrata's OpenAI-compatible API.
//!
//! Provides `PolyStrataHttpClient` with methods for:
//! - Non-streaming chat completion (POST `/v1/chat/completions`)
//! - Streaming chat completion via SSE (via BYOT stream)
//! - Health checks (GET `/health`)
//! - Model listing (GET `/v1/models`)

use crate::error::BridgeError;
use crate::grpc::helpers::SSE_CHANNEL_SIZE;
use crate::openai_extensions::{
    ChatCompletionChunkExt, ChatCompletionRequestExt, ChatCompletionResponseExt,
    ChatCompletionStreamResponseDeltaExt,
};
use async_openai::Client;
use async_openai::config::OpenAIConfig;
use tokio::sync::mpsc;
use tracing::{debug, info};

/// HTTP client for PolyStrata server communication.
///
/// Wraps `async_openai::Client<OpenAIConfig>` for OpenAI-compatible endpoints
/// and `reqwest::Client` for the health check endpoint.
pub struct PolyStrataHttpClient {
    openai_client: Client<OpenAIConfig>,
    client: reqwest::Client,
    base_url: String,
}

impl PolyStrataHttpClient {
    /// Create a new HTTP client.
    pub fn new(base_url: String) -> Self {
        let config = OpenAIConfig::new()
            .with_api_base(format!("{}/v1", base_url))
            .with_api_key("");

        Self {
            openai_client: Client::with_config(config),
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
    ///
    /// # Errors
    ///
    /// Returns [`BridgeError::RequestFailed`] if the HTTP request fails.
    pub async fn health(&self) -> Result<bool, BridgeError> {
        let url = format!("{}/health", self.base_url);
        info!(url = %url, "Health check request");
        let resp = self.client.get(&url).send().await?;
        let status = resp.status();
        debug!(url = %url, status = %status, "Health check response");
        Ok(status.is_success())
    }

    /// List available models.
    pub async fn list_models(
        &self,
    ) -> Result<async_openai::types::models::ListModelResponse, BridgeError> {
        let resp = self.openai_client.models().list().await?;
        Ok(resp)
    }

    /// Non-streaming chat completion with reasoning_content support.
    ///
    /// Returns a `ChatCompletionResponseExt` which wraps the full response
    /// and provides `reasoning_content()` from the first choice's message.
    pub async fn chat_completion(
        &self,
        req: &ChatCompletionRequestExt,
    ) -> Result<ChatCompletionResponseExt, BridgeError> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        info!(
            url = %url,
            model = %req.base.model,
            messages_count = req.base.messages.len(),
            has_tools = req.base.tools.is_some(),
            stream = ?req.base.stream,
            max_tokens = ?req.base.max_completion_tokens,
            "Chat completion request"
        );

        // Use BYOT method for extended response type
        let resp = self
            .openai_client
            .chat()
            .create_byot::<ChatCompletionRequestExt, ChatCompletionResponseExt>(req.clone())
            .await?;

        debug!(
            url = %url,
            model = %resp.model,
            choices = resp.choices.len(),
            reasoning = ?resp.reasoning_content(),
            "Chat completion response"
        );
        Ok(resp)
    }

    /// Streaming chat completion with reasoning_content support.
    ///
    /// Returns a channel receiver for SSE chunks as
    /// `ChatCompletionStreamResponseDeltaExt` (includes reasoning_content).
    /// Each chunk from the BYOT stream is parsed and its deltas are forwarded.
    pub async fn chat_completion_stream(
        &self,
        req: &ChatCompletionRequestExt,
    ) -> Result<
        mpsc::Receiver<Result<ChatCompletionStreamResponseDeltaExt, BridgeError>>,
        BridgeError,
    > {
        let url = format!("{}/v1/chat/completions", self.base_url);
        info!(
            url = %url,
            model = %req.base.model,
            messages_count = req.base.messages.len(),
            "Chat completion stream request"
        );

        // Use BYOT stream method for extended chunk type
        let stream = self
            .openai_client
            .chat()
            .create_stream_byot::<ChatCompletionRequestExt, ChatCompletionChunkExt>(req.clone())
            .await?;

        let (tx, rx) = mpsc::channel(SSE_CHANNEL_SIZE);
        tokio::spawn(async move {
            use futures::StreamExt;
            let mut stream = stream;
            while let Some(event) = stream.next().await {
                match event {
                    Ok(chunk) => {
                        // Forward each delta from each choice
                        for choice in &chunk.choices {
                            let _ = tx.send(Ok(choice.delta.clone())).await;
                        }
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
