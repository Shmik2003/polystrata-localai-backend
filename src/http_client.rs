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

use crate::error::BridgeError;

/// A chat message in the OpenAI format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    /// The role of the message sender.
    pub role: String,
    /// The content of the message (string or array of content parts).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<serde_json::Value>,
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
}

/// A message in the completion response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    /// The role of the message sender.
    pub role: String,
    /// The content of the message.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Tool calls in the message.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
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

/// Health check response from the PolyStrata server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    /// Whether the server is ready.
    pub loaded: bool,
    /// The model name (if loaded).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The engine name (if loaded).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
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
    client: Client,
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
    pub async fn health(&self) -> Result<HealthResponse, BridgeError> {
        let url = format!("{}/health", self.base_url);
        let resp = self.client.get(&url).send().await?;
        let health: HealthResponse = resp.json().await?;
        Ok(health)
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
        let resp = self.client.post(&url).json(req).send().await?;

        let status = resp.status();
        if status != 200 {
            let body = resp.text().await?;
            return Err(BridgeError::HttpError(status.as_u16(), body));
        }

        let body: ChatCompletionResponse = resp.json().await?;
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

        let (tx, rx) = mpsc::channel(256);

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
                        let _ = tx.send(Err(BridgeError::SSEParseError(e.to_string()))).await;
                        return;
                    }
                };
                let _ = tx.send(Err(BridgeError::HttpError(status.as_u16(), body))).await;
                return;
            }

            let mut stream = resp.bytes_stream();

            while let Some(chunk_result) = stream.next().await {
                let chunk = match chunk_result {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = tx.send(Err(BridgeError::from(e))).await;
                        break;
                    }
                };

                let buffer_str = String::from_utf8_lossy(&chunk);
                for line in buffer_str.split('\n') {
                    let line = line.trim();
                    if line.is_empty() {
                        continue;
                    }

                    if let Some(json_str) = line.strip_prefix("data: ") {
                        if json_str == "[DONE]" {
                            break;
                        }

                        match serde_json::from_str::<ChatCompletionChunk>(json_str) {
                            Ok(chunk_data) => {
                                let _ = tx.send(Ok(chunk_data)).await;
                            }
                            Err(e) => {
                                let _ = tx.send(Err(BridgeError::SSEParseError(e.to_string()))).await;
                            }
                        }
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
                content: Some(serde_json::json!("Hello!")),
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
            frequency_penalty: None,
        };

        let json = serde_json::to_string(&req).unwrap();
        assert!(json.contains("test-model"));
        assert!(json.contains("user"));
        assert!(json.contains("Hello!"));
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
        assert_eq!(resp.choices[0].message.content, Some("Hello!".to_string()));
        assert_eq!(resp.usage.unwrap().prompt_tokens, 10);
    }

    #[test]
    fn health_response_deserialization() {
        let json = r#"{"loaded": true, "model": "test-model", "engine": "strata"}"#;
        let health: HealthResponse = serde_json::from_str(json).unwrap();
        assert!(health.loaded);
        assert_eq!(health.model, Some("test-model".to_string()));
    }
}
