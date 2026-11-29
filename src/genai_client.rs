//! genai-based HTTP client for `PolyStrata`'s OpenAI-compatible API.
//!
//! Wraps `genai::Client` (with `OpenAI` adapter) for chat completions
//! and maintains a standalone `reqwest::Client` for health checks and
//! other non-chat endpoints.

use genai::Client as GenAIClient;
use genai::adapter::AdapterKind;
use genai::chat::{ChatRequest, ChatResponse};
use tokio::sync::mpsc;
use tracing::debug;

use crate::error::BridgeError;

/// HTTP client for `PolyStrata` server communication.
///
/// Wraps `genai::Client` (`OpenAI` adapter) for chat completions
/// and `reqwest::Client` for health checks and other endpoints.
pub struct PolyStrataGenAIClient {
    genai_client: GenAIClient,
    reqwest_client: reqwest::Client,
    base_url: String,
}

impl PolyStrataGenAIClient {
    /// Create a new HTTP client for the given base URL.
    ///
    /// The `base_url` is the server address (e.g. `http://127.0.0.1:8080`).
    /// The genai client uses `/v1` as the API prefix for OpenAI-compatible endpoints.
    ///
    /// # Panics
    ///
    /// Panics if the genai client or reqwest HTTP client cannot be built (misconfigured adapter or endpoint).
    pub fn new(base_url: String) -> Self {
        let api_base = format!("{base_url}/v1/");
        debug!(api_base = &api_base, "creating GenAI client");

        let reqwest_client = reqwest::Client::builder()
            .http1_only()
            .timeout(std::time::Duration::from_secs(300))
            .build()
            .expect("failed to build reqwest client");

        let genai_client = GenAIClient::builder()
            .with_adapter_kind(AdapterKind::OpenAI)
            .append_provider_config(
                AdapterKind::OpenAI,
                (
                    genai::resolver::Endpoint::from_owned(api_base.clone()),
                    genai::resolver::AuthData::from_single(""),
                ),
            )
            .with_reqwest(reqwest_client.clone())
            .build()
            .expect("failed to build genai client");

        Self {
            genai_client,
            reqwest_client,
            base_url,
        }
    }

    /// Create a new HTTP client with a custom base URL.
    #[must_use]
    pub fn with_base_url(&self, base_url: String) -> Self {
        let api_base = format!("{base_url}/v1");

        let reqwest_client = reqwest::Client::builder()
            .http1_only()
            .timeout(std::time::Duration::from_secs(300))
            .build()
            .expect("failed to build reqwest client");

        let genai_client = GenAIClient::builder()
            .with_adapter_kind(AdapterKind::OpenAI)
            .append_provider_config(
                AdapterKind::OpenAI,
                (
                    genai::resolver::Endpoint::from_owned(api_base.clone()),
                    genai::resolver::AuthData::from_single(""),
                ),
            )
            .with_reqwest(reqwest_client.clone())
            .build()
            .expect("failed to build genai client");

        Self {
            genai_client,
            reqwest_client,
            base_url,
        }
    }

    /// Non-streaming chat completion.
    pub async fn exec_chat(
        &self,
        model: &str,
        chat_req: ChatRequest,
        options: Option<&genai::chat::ChatOptions>,
    ) -> Result<ChatResponse, BridgeError> {
        self.genai_client
            .exec_chat(model, chat_req, options)
            .await
            .map_err(BridgeError::from_genai)
    }

    /// Streaming chat completion.
    ///
    /// Returns a channel receiver for `genai::chat::ChatStreamEvent` items.
    pub async fn exec_chat_stream(
        &self,
        model: &str,
        chat_req: ChatRequest,
        options: Option<&genai::chat::ChatOptions>,
    ) -> Result<mpsc::Receiver<Result<genai::chat::ChatStreamEvent, BridgeError>>, BridgeError>
    {
        let chat_stream = self
            .genai_client
            .exec_chat_stream(model, chat_req, options)
            .await
            .map_err(BridgeError::from_genai)?;

        let (tx, rx) = mpsc::channel(1024);

        tokio::spawn(async move {
            use futures::StreamExt;
            let mut stream = chat_stream.stream;
            while let Some(event) = stream.next().await {
                match event {
                    Ok(evt) => {
                        if tx.send(Ok(evt)).await.is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(BridgeError::from_genai(e))).await;
                        break;
                    }
                }
            }
        });

        Ok(rx)
    }

    /// Get the health URL for this client.
    #[must_use]
    pub fn health_url(&self) -> String {
        format!("{}/health", self.base_url)
    }

    /// Get the API URL for this client.
    #[must_use]
    pub fn api_url(&self) -> String {
        format!("{}/v1/chat/completions", self.base_url)
    }

    /// Get the base URL for this client (without path).
    #[must_use]
    pub fn base_url(&self) -> String {
        self.base_url.clone()
    }

    /// Get the raw reqwest client (for LocalAI-specific endpoints like embeddings).
    pub(crate) fn reqwest_client(&self) -> &reqwest::Client {
        &self.reqwest_client
    }
}
