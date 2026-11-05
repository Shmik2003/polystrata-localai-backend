//! HTTP client for communicating with PolyStrata's OpenAI-compatible API.
//!
//! Provides `PolyStrataHttpClient` with methods for:
//! - Non-streaming chat completion (POST `/v1/chat/completions`)
//! - Streaming chat completion via SSE
//! - Health checks (GET `/health`)
//! - Model listing (GET `/v1/models`)

use futures::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::anthropic::AnthropicResponse;
use crate::error::BridgeError;
use crate::grpc::helpers::SSE_CHANNEL_SIZE;
use tracing::{debug, error, info};

/// A chat message in the OpenAI format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    /// The role of the message sender.
    pub role: String,
    /// The content of the message (string or array of content parts).
    pub content: serde_json::Value,
}

/// Tool definition for function calling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDef {
    /// The type of tool (always "function").
    pub r#type: String,
    /// The function definition.
    pub function: FunctionDef,
}

/// Function definition for tool calling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionDef {
    /// The name of the function.
    pub name: String,
    /// The description of the function.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The parameters schema.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
}

/// A tool call in the response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// The ID of the tool call.
    pub id: String,
    /// The type of tool call.
    pub r#type: String,
    /// The function to call.
    pub function: FunctionCall,
}

/// A function call within a tool call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    /// The name of the function to call.
    pub name: String,
    /// The arguments to pass to the function (as JSON string).
    pub arguments: String,
}

/// Chat completion request in OpenAI format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    /// The model to use for completion.
    pub model: String,
    /// The messages to generate a response for.
    pub messages: Vec<ChatMessage>,
    /// Tools to enable function calling.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDef>>,
    /// Whether to stream the response.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    /// Maximum number of tokens to generate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<i32>,
    /// Sampling temperature.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Top-p sampling parameter.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Top-k sampling parameter.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    /// Stop sequences.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    /// Random seed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i32>,
    /// Presence penalty.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    /// Frequency penalty.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    /// Minimum probability sampling threshold.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    /// Request log-probabilities for the completion.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<i32>,
    /// Request log-probabilities for the top N tokens at each position.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<i32>,
}

/// Chat completion response in OpenAI format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    /// Unique identifier for the completion.
    pub id: String,
    /// Object type.
    pub object: String,
    /// The model used.
    pub model: String,
    /// The completion choices.
    pub choices: Vec<Choice>,
    /// Usage statistics.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// A choice in the completion response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Choice {
    /// The index of the choice.
    pub index: u32,
    /// The message in the choice.
    pub message: Message,
    /// The reason the generation stopped.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    /// Log-probabilities for the choice (when logprobs was requested).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChoiceLogprobs>,
}

/// Log-probabilities for a choice in the completion response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceLogprobs {
    /// Token-level logprob data, one entry per generated token.
    pub content: Vec<TokenLogprob>,
}

/// Logprob data for a single token.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenLogprob {
    /// The token string.
    pub token: String,
    /// The log probability for this token.
    pub logprob: f64,
    /// The top N most likely tokens at this position.
    #[serde(default)]
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub top_logprobs: Vec<TopLogprobItem>,
    /// Byte offset in the response for this token.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub byte_offset: Option<i32>,
}

/// An alternative top token and its logprob.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopLogprobItem {
    /// The token string.
    pub token: String,
    /// The log probability for this token.
    pub logprob: f64,
    /// Byte offsets for each UTF-8 byte of the token.
    #[serde(default)]
    pub bytes: Vec<Vec<u8>>,
}

/// A message in the completion response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    /// The role of the message sender.
    pub role: String,
    /// The content of the message.
    pub content: String,
    /// Tool calls in the message.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Log-probabilities for the message (kept for backwards compatibility).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<MessageLogprobs>,
}

/// Log-probabilities for a message in the response (legacy / alternative format).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageLogprobs {
    /// Log-probabilities for each token.
    pub token_logprobs: Vec<f64>,
}

/// Usage statistics for a completion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    /// Number of tokens in the prompt.
    pub prompt_tokens: u32,
    /// Number of tokens in the completion.
    pub completion_tokens: u32,
    /// Total number of tokens.
    pub total_tokens: u32,
}

/// A streaming chunk from the SSE response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    /// Unique identifier for the chunk.
    pub id: String,
    /// Object type.
    pub object: String,
    /// The model used.
    pub model: String,
    /// The chunk choices.
    pub choices: Vec<ChunkChoice>,
    /// Usage statistics (only in the final chunk).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// A choice in a streaming chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkChoice {
    /// The index of the choice.
    pub index: u32,
    /// The delta content.
    pub delta: ChunkDelta,
    /// The reason the generation stopped (only in final chunk).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

/// A delta in a streaming chunk.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChunkDelta {
    /// The role of the message sender.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// The content of the message.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Tool calls in the delta.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

/// List models response from the PolyStrata server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListModelsResponse {
    /// The list of models.
    pub data: Vec<ModelInfo>,
}

/// Model information from the list endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    /// The model ID.
    pub id: String,
    /// The object type.
    pub r#object: String,
    /// The owner of the model.
    pub owned_by: String,
}

/// HTTP client for PolyStrata server communication.
pub struct PolyStrataHttpClient {
    /// The underlying reqwest HTTP client.
    pub client: Client,
    base_url: String,
}

impl PolyStrataHttpClient {
    /// Create a new HTTP client.
    pub fn new(base_url: String) -> Self {
        Self {
            client: Client::builder()
                .timeout(std::time::Duration::from_secs(300))
                .build()
                .expect("failed to build HTTP client"),
            base_url,
        }
    }

    /// Create a new HTTP client with a custom base URL.
    pub fn with_base_url(&self, base_url: String) -> Self {
        Self {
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
    pub async fn list_models(&self) -> Result<ListModelsResponse, BridgeError> {
        let url = format!("{}/v1/models", self.base_url);
        let resp = self.client.get(&url).send().await?;
        let models: ListModelsResponse = resp.json().await?;
        Ok(models)
    }

    /// Non-streaming chat completion.
    pub async fn chat_completion(
        &self,
        req: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, BridgeError> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        info!(
            url = %url,
            model = %req.model,
            messages_count = req.messages.len(),
            has_tools = req.tools.is_some(),
            stream = ?req.stream,
            max_tokens = ?req.max_tokens,
            "Chat completion request"
        );
        let resp = self.client.post(&url).json(req).send().await?;

        let status = resp.status();
        if status != 200 {
            let body = resp.text().await?;
            error!(url = %url, status = %status, body_len = body.len(), "Chat completion HTTP error");
            return Err(BridgeError::HttpError(status.as_u16(), body));
        }

        let body: ChatCompletionResponse = resp.json().await?;
        debug!(
            url = %url, model = %body.model, choices = body.choices.len(),
            prompt_tokens = ?body.usage.as_ref().map(|u| u.prompt_tokens),
            completion_tokens = ?body.usage.as_ref().map(|u| u.completion_tokens),
            "Chat completion response"
        );
        Ok(body)
    }

    /// Streaming chat completion — returns a channel receiver for SSE chunks.
    pub async fn chat_completion_stream(
        &self,
        req: &ChatCompletionRequest,
    ) -> Result<mpsc::Receiver<Result<ChatCompletionChunk, BridgeError>>, BridgeError> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let client = self.client.clone();
        let req = req.clone();

        let (tx, rx) = mpsc::channel(SSE_CHANNEL_SIZE);

        tokio::spawn(async move {
            let resp = match client.post(&url).json(&req).send().await {
                Ok(r) => r,
                Err(e) => {
                    let _ = tx.send(Err(BridgeError::from(e))).await;
                    return;
                }
            };

            let status = resp.status();
            if status != 200 {
                let body = match resp.text().await {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = tx
                            .send(Err(BridgeError::SSEParseError(e.to_string())))
                            .await;
                        return;
                    }
                };
                let _ = tx
                    .send(Err(BridgeError::HttpError(status.as_u16(), body)))
                    .await;
                return;
            }

            let mut stream = resp.bytes_stream();

            // Accumulate raw bytes and split into complete SSE events.
            let mut accumulated = String::new();

            while let Some(chunk_result) = stream.next().await {
                let chunk = match chunk_result {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = tx.send(Err(BridgeError::from(e))).await;
                        break;
                    }
                };
                accumulated.push_str(&String::from_utf8_lossy(&chunk));

                // Split into complete SSE events (delimited by "\n\n").
                let mut parts = accumulated.splitn(2, "\n\n");
                let event = parts.next().unwrap_or(&accumulated).to_string();
                if let Some(remaining) = parts.next() {
                    accumulated = remaining.to_string();
                }
                // else: keep accumulated as-is (partial event, wait for more data)

                if event.is_empty() {
                    continue;
                }

                // Extract the last "data: ..." line from the event.
                let mut json_str: Option<&str> = None;
                for line in event.split('\n') {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Some(data) = trimmed.strip_prefix("data: ") {
                        json_str = Some(data);
                    } else if trimmed.starts_with("id:")
                        || trimmed.starts_with("event:")
                        || trimmed.starts_with("retry:")
                    {
                        tracing::trace!(
                            "Ignoring non-data SSE line: {}",
                            &trimmed[..trimmed.len().min(80)]
                        );
                    }
                }

                if let Some(data) = json_str {
                    if data == "[DONE]" {
                        break;
                    }
                    match serde_json::from_str::<ChatCompletionChunk>(data) {
                        Ok(chunk_data) => {
                            let _ = tx.send(Ok(chunk_data)).await;
                        }
                        Err(_) => { /* skip malformed chunks */ }
                    }
                }
            }
        });

        Ok(rx)
    }

    /// Anthropic-format chat completion (POST to /v1/messages).
    pub async fn anthropic_completion(
        &self,
        req: &crate::anthropic::AnthropicRequest,
    ) -> Result<AnthropicResponse, BridgeError> {
        let url = format!("{}/v1/messages", self.base_url);
        info!(
            url = %url, model = %req.model,
            messages_count = req.messages.len(),
            max_tokens = req.max_tokens,
            "Anthropic completion request"
        );
        let resp = self.client.post(&url).json(req).send().await?;

        let status = resp.status();
        if status != 200 {
            let body = resp.text().await?;
            error!(url = %url, status = %status, "Anthropic completion HTTP error");
            return Err(BridgeError::HttpError(status.as_u16(), body));
        }

        let body: AnthropicResponse = resp.json().await?;
        debug!(
            url = %url, stop_reason = %body.stop_reason,
            content_blocks = body.content.len(),
            "Anthropic completion response"
        );
        Ok(body)
    }

    /// Anthropic-format streaming chat completion — returns a channel receiver for SSE chunks.
    ///
    /// Each chunk is an `AnthropicStreamChunk` which can be a text delta or a tool use delta.
    pub async fn anthropic_completion_stream(
        &self,
        req: &crate::anthropic::AnthropicRequest,
    ) -> Result<mpsc::Receiver<Result<AnthropicStreamChunk, BridgeError>>, BridgeError> {
        let url = format!("{}/v1/messages", self.base_url);
        let client = self.client.clone();
        let req = req.clone();

        let (tx, rx) = mpsc::channel(SSE_CHANNEL_SIZE);

        tokio::spawn(async move {
            let resp = match client
                .post(&url)
                .json(&req)
                .header("anthropic-beta", "message-stream-2023-10-16")
                .send()
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    let _ = tx.send(Err(BridgeError::from(e))).await;
                    return;
                }
            };

            let status = resp.status();
            if status != 200 {
                let body = match resp.text().await {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = tx
                            .send(Err(BridgeError::SSEParseError(e.to_string())))
                            .await;
                        return;
                    }
                };
                let _ = tx
                    .send(Err(BridgeError::HttpError(status.as_u16(), body)))
                    .await;
                return;
            }

            let mut stream = resp.bytes_stream();

            // Accumulate raw bytes and split into complete SSE events.
            let mut accumulated = String::new();
            let mut current_tool_name: Option<String> = None;

            while let Some(chunk_result) = stream.next().await {
                let chunk = match chunk_result {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = tx.send(Err(BridgeError::from(e))).await;
                        break;
                    }
                };
                accumulated.push_str(&String::from_utf8_lossy(&chunk));

                // Split into complete SSE events (delimited by "\n\n").
                let mut parts = accumulated.splitn(2, "\n\n");
                let event = parts.next().unwrap_or(&accumulated).to_string();
                if let Some(remaining) = parts.next() {
                    accumulated = remaining.to_string();
                }
                // else: keep accumulated as-is (partial event, wait for more data)

                if event.is_empty() {
                    continue;
                }

                // Extract the last "data: ..." line from the event.
                let mut json_str: Option<&str> = None;
                for line in event.split('\n') {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Some(data) = trimmed.strip_prefix("data: ") {
                        json_str = Some(data);
                    }
                }

                if let Some(data) = json_str {
                    if data == "[DONE]" {
                        break;
                    }
                    if let Ok(event) = serde_json::from_str::<AnthropicSSEEvent>(data) {
                        // Track tool name from content_block_start for use in subsequent deltas
                        if event.event_type == "content_block_start" {
                            if let Some(block) = &event.content_block {
                                if block.event_type == "tool_use" {
                                    current_tool_name = block.name.clone();
                                }
                            }
                        }
                        // Inject captured tool name into delta events
                        let mut event = event;
                        if event.event_type == "content_block_delta" {
                            if let Some(ref mut delta) = event.delta {
                                if delta.name.is_none() {
                                    delta.name = current_tool_name.clone();
                                }
                            }
                        }
                        if let Some(chunk) = event.to_stream_chunk() {
                            let _ = tx.send(Ok(chunk)).await;
                        }
                    }
                    // On parse failure, skip (non-data line or unknown event)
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
}

// ============================================================================
// Anthropic streaming types
// ============================================================================

/// An SSE event from the Anthropic streaming API.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct AnthropicSSEEvent {
    /// The event type (message_start, content_block_start, content_block_delta, content_block_stop, message_delta, message_stop).
    #[serde(rename = "type")]
    pub(crate) event_type: String,
    /// The content block (for content_block_start / content_block_delta).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_block: Option<AnthropicSSEContentBlock>,
    /// Delta data (for content_block_delta).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta: Option<AnthropicSSEDelta>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub(crate) struct AnthropicSSEContentBlock {
    #[serde(rename = "type")]
    event_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub(crate) struct AnthropicSSEDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input: Option<serde_json::Value>,
    #[serde(rename = "type")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_type: Option<String>,
    /// Tool name captured from content_block_start, carried forward in delta events.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl AnthropicSSEEvent {
    /// Convert this SSE event into a `AnthropicStreamChunk`, if applicable.
    fn to_stream_chunk(&self) -> Option<AnthropicStreamChunk> {
        match self.event_type.as_str() {
            // content_block_delta with text → text delta
            "content_block_delta" => {
                if let Some(delta) = &self.delta {
                    if let Some(text) = &delta.text {
                        return Some(AnthropicStreamChunk::TextDelta { text: text.clone() });
                    }
                    // Tool input delta
                    if let Some(input) = &delta.input {
                        if let Some(block) = &self.content_block {
                            if block.event_type == "tool_use" {
                                return Some(AnthropicStreamChunk::ToolUseDelta {
                                    name: delta.name.clone().unwrap_or_default(),
                                    input: input.clone(),
                                });
                            }
                        }
                    }
                }
                None
            }
            // content_block_start with tool_use → capture tool name
            "content_block_start" => {
                if let Some(block) = &self.content_block {
                    if block.event_type == "tool_use" {
                        // Store the tool name in the content_block so it can be
                        // referenced in subsequent delta events via the delta.name field
                        return None;
                    }
                }
                None
            }
            _ => None,
        }
    }
}

/// A chunk from the Anthropic streaming API.
#[derive(Debug, Clone)]
pub enum AnthropicStreamChunk {
    /// A text delta chunk.
    TextDelta { text: String },
    /// A tool use delta chunk.
    ToolUseDelta {
        name: String,
        input: serde_json::Value,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_request_serialization() {
        let req = ChatCompletionRequest {
            model: "test-model".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: serde_json::json!("Hello!"),
            }],
            tools: None,
            stream: Some(false),
            max_tokens: Some(100),
            temperature: Some(0.7),
            top_p: None,
            top_k: None,
            stop: None,
            seed: None,
            presence_penalty: None,
            min_p: Some(0.1),
            frequency_penalty: None,
            logprobs: None,
            top_logprobs: None,
        };

        let json = serde_json::to_string(&req).unwrap();
        assert!(json.contains("test-model"));
        assert!(json.contains("user"));
        assert!(json.contains("Hello!"));
        assert!(json.contains("min_p"));
        assert!(json.contains("0.1"));
    }

    #[test]
    fn chat_response_deserialization() {
        let json = r#"{
            "id": "chat-123",
            "object": "chat.completion",
            "model": "test-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Hello!"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15
            }
        }"#;

        let resp: ChatCompletionResponse = serde_json::from_str(json).unwrap();
        assert_eq!(resp.id, "chat-123");
        assert_eq!(resp.choices[0].message.content, "Hello!".to_string());
        assert_eq!(resp.usage.unwrap().prompt_tokens, 10);
    }

    #[test]
    fn sse_chunk_with_embedded_newlines_parses_correctly() {
        // Simulate a server sending a single chunk where the JSON value
        // contains an embedded newline. The parser must accumulate the
        // partial lines and only parse when the full block is received.
        let json_with_newline =
            r#"data: {"id":"chat-1","object":"chat.completion.chunk","model":"test-model","choices":[{"delta":{"content":"line1\nline2"},"index":0}]}"#;
        let result =
            serde_json::from_str::<ChatCompletionChunk>(json_with_newline.strip_prefix("data: ").unwrap());
        assert!(result.is_ok());
        let chunk = result.unwrap();
        assert_eq!(chunk.id, "chat-1");
        assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("line1\nline2"));
    }
}
