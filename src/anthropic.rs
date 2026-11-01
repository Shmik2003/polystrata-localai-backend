//! Anthropic API format translation module.
//!
//! Provides types and functions for translating between Anthropic's API format
//! and OpenAI's format used internally by the bridge.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use tracing::debug;

use crate::http_client::{
    ChatCompletionRequest, ChatCompletionResponse, ChatMessage, FunctionDef, ToolDef,
};

/// An Anthropic API request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicRequest {
    /// The model to use for completion.
    pub model: String,
    /// The messages to generate a response for.
    pub messages: Vec<AnthropicMessage>,
    /// Maximum number of tokens to generate.
    pub max_tokens: u32,
    /// Optional system prompt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    /// Optional tool definitions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<AnthropicTool>>,
    /// Anthropic API version header value.
    pub anthropic_version: String,
}

/// A message in Anthropic format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicMessage {
    /// The role of the message sender ("user" or "assistant").
    pub role: String,
    /// The content of the message (string or array of content blocks).
    pub content: String,
}

/// A tool definition in Anthropic format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicTool {
    /// The name of the tool.
    pub name: String,
    /// A description of the tool.
    pub description: String,
    /// The JSON schema for the tool's input.
    pub input_schema: serde_json::Value,
}

/// An Anthropic API response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicResponse {
    /// Unique identifier for the completion.
    pub id: String,
    /// The object type (always "message").
    #[serde(rename = "type")]
    pub r#type: String,
    /// The role of the message sender.
    pub role: String,
    /// The content blocks in the response.
    pub content: Vec<AnthropicContentBlock>,
    /// The reason the generation stopped.
    pub stop_reason: String,
}

/// A content block in an Anthropic response.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum AnthropicContentBlock {
    /// A text content block.
    #[serde(rename = "text")]
    Text { text: String },
    /// A tool use content block.
    #[serde(rename = "tool_use")]
    ToolUse {
        /// The ID of the tool call.
        id: String,
        /// The name of the tool.
        name: String,
        /// The input arguments for the tool.
        input: serde_json::Value,
    },
}

/// Error type for Anthropic format translation errors.
#[derive(Debug, thiserror::Error)]
pub enum AnthropicError {
    /// Invalid tool definition.
    #[error("Invalid tool definition: {0}")]
    InvalidTool(String),
}

/// Converts Anthropic messages to OpenAI ChatMessage format.
///
/// - The optional system prompt is prepended as a "system" role message.
/// - Anthropic "user"/"assistant" roles map directly to OpenAI roles.
/// - Each Anthropic message's string content becomes the OpenAI content.
pub fn anthropic_to_openai_messages(
    messages: &[AnthropicMessage],
    system: Option<&str>,
) -> Vec<ChatMessage> {
    let mut result = Vec::new();

    if let Some(sys) = system {
        debug!(system_prompt_len = sys.len(), "Adding system prompt to messages");
        result.push(ChatMessage {
            role: "system".to_string(),
            content: serde_json::Value::String(sys.to_string()),
        });
    }

    for msg in messages {
        result.push(ChatMessage {
            role: msg.role.clone(),
            content: serde_json::Value::String(msg.content.clone()),
        });
    }

    debug!(
        system_included = system.is_some(),
        messages_in = messages.len(),
        messages_out = result.len(),
        "Anthropic to OpenAI messages conversion"
    );
    result
}

/// Converts OpenAI messages to Anthropic format.
///
/// - The system message (if any) is extracted and returned separately.
/// - OpenAI "user"/"assistant" roles map directly to Anthropic roles.
pub fn openai_to_anthropic_messages(
    messages: &[ChatMessage],
) -> (Vec<AnthropicMessage>, Option<String>) {
    let mut anthropic_msgs = Vec::new();
    let mut system: Option<String> = None;

    for msg in messages {
        if msg.role == "system" {
            if let Some(text) = msg.content.as_str() {
                system = Some(text.to_string());
            }
        } else {
            let content = if let Some(text) = msg.content.as_str() {
                text.to_string()
            } else {
                msg.content.to_string()
            };

            anthropic_msgs.push(AnthropicMessage {
                role: msg.role.clone(),
                content,
            });
        }
    }

    (anthropic_msgs, system)
}

/// Converts Anthropic tool definitions to OpenAI tool format.
pub fn anthropic_tools_to_openai(tools: &[AnthropicTool]) -> Result<Vec<ToolDef>, AnthropicError> {
    let mut result = Vec::new();

    for tool in tools {
        debug!(
            tool_name = tool.name,
            tool_desc = tool.description,
            "Converting Anthropic tool to OpenAI format"
        );

        result.push(ToolDef {
            r#type: "function".to_string(),
            function: FunctionDef {
                name: tool.name.clone(),
                description: Some(tool.description.clone()),
                parameters: Some(tool.input_schema.clone()),
            },
        });
    }

    Ok(result)
}

/// Converts an OpenAI chat completion response to Anthropic format.
///
/// - Text content is mapped to `text` content blocks.
/// - Tool calls are mapped to `tool_use` content blocks.
pub fn openai_response_to_anthropic(response: &ChatCompletionResponse) -> AnthropicResponse {
    let choice = &response.choices[0];
    let mut content_blocks = Vec::new();

    let text = &choice.message.content;
    if !text.is_empty() {
        content_blocks.push(AnthropicContentBlock::Text { text: text.clone() });
    }

    if let Some(tool_calls) = &choice.message.tool_calls {
        for tc in tool_calls {
            content_blocks.push(AnthropicContentBlock::ToolUse {
                id: tc.id.clone(),
                name: tc.function.name.clone(),
                input: serde_json::from_str(&tc.function.arguments)
                    .unwrap_or_else(|_| serde_json::json!({"error": "invalid arguments"})),
            });
        }
    }

    let stop_reason = choice
        .finish_reason
        .clone()
        .unwrap_or_else(|| "stop".to_string());

    AnthropicResponse {
        id: response.id.clone(),
        r#type: "message".to_string(),
        role: choice.message.role.clone(),
        content: content_blocks,
        stop_reason,
    }
}

/// Detects whether a request uses Anthropic format based on metadata.
///
/// Returns `true` if `metadata["format"]` equals `"anthropic"`.
pub fn detect_anthropic_format(metadata: &HashMap<String, String>) -> bool {
    let result = metadata.get("format").map(|s| s.as_str()) == Some("anthropic");
    debug!(
        metadata_keys = ?metadata.keys().collect::<Vec<_>>(),
        is_anthropic = result,
        "Detecting Anthropic format"
    );
    result
}

/// Build an AnthropicRequest from a ChatCompletionRequest.
///
/// Extracts the system prompt, filters non-system messages, converts tools,
/// and sets the default max_tokens to 256 if not specified.
pub fn build_anthropic_request(chat_req: &ChatCompletionRequest) -> AnthropicRequest {
    let messages = chat_req.messages.clone();

    // Extract system prompt
    let system = messages.iter().find(|m| m.role == "system").map(|m| {
        if let serde_json::Value::String(s) = &m.content {
            s.clone()
        } else {
            m.content.to_string()
        }
    });

    // Filter out system messages and convert to Anthropic format
    let anthropic_messages: Vec<AnthropicMessage> = messages
        .into_iter()
        .filter(|m| m.role != "system")
        .map(|m| AnthropicMessage {
            role: m.role,
            content: if let serde_json::Value::String(s) = &m.content {
                s.clone()
            } else {
                m.content.to_string()
            },
        })
        .collect();

    // Convert tools
    let tools = chat_req.tools.as_ref().map(|tool_defs| {
        tool_defs
            .iter()
            .map(|td| AnthropicTool {
                name: td.function.name.clone(),
                description: td.function.description.clone().unwrap_or_default(),
                input_schema: td
                    .function
                    .parameters
                    .clone()
                    .unwrap_or(serde_json::json!({})),
            })
            .collect()
    });

    let max_tokens = chat_req.max_tokens.unwrap_or(super::grpc::helpers::DEFAULT_MAX_TOKENS) as u32;

    AnthropicRequest {
        model: chat_req.model.clone(),
        messages: anthropic_messages,
        max_tokens,
        system,
        tools,
        anthropic_version: "vertex-2023-10-16".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_client::FunctionCall;
    use crate::http_client::ToolCall;

    #[test]
    fn test_anthropic_to_openai_messages_basic() {
        let messages = vec![
            AnthropicMessage {
                role: "user".to_string(),
                content: "Hello!".to_string(),
            },
            AnthropicMessage {
                role: "assistant".to_string(),
                content: "Hi there!".to_string(),
            },
        ];

        let result = anthropic_to_openai_messages(&messages, None);

        assert_eq!(result.len(), 2);
        assert_eq!(result[0].role, "user");
        assert_eq!(
            result[0].content,
            serde_json::Value::String("Hello!".to_string())
        );
        assert_eq!(result[1].role, "assistant");
        assert_eq!(
            result[1].content,
            serde_json::Value::String("Hi there!".to_string())
        );
    }

    #[test]
    fn test_anthropic_to_openai_with_system() {
        let messages = vec![AnthropicMessage {
            role: "user".to_string(),
            content: "What is the weather?".to_string(),
        }];

        let result = anthropic_to_openai_messages(&messages, Some("You are a helpful assistant."));

        assert_eq!(result.len(), 2);
        assert_eq!(result[0].role, "system");
        assert_eq!(
            result[0].content,
            serde_json::Value::String("You are a helpful assistant.".to_string())
        );
        assert_eq!(result[1].role, "user");
        assert_eq!(
            result[1].content,
            serde_json::Value::String("What is the weather?".to_string())
        );
    }

    #[test]
    fn test_openai_to_anthropic_messages() {
        let messages = vec![
            ChatMessage {
                role: "system".to_string(),
                content: serde_json::json!("You are helpful."),
            },
            ChatMessage {
                role: "user".to_string(),
                content: serde_json::json!("Hello!"),
            },
        ];

        let (anthropic_msgs, system) = openai_to_anthropic_messages(&messages);

        assert_eq!(anthropic_msgs.len(), 1);
        assert_eq!(anthropic_msgs[0].role, "user");
        assert_eq!(anthropic_msgs[0].content, "Hello!");
        assert_eq!(system, Some("You are helpful.".to_string()));
    }

    #[test]
    fn test_anthropic_tools_to_openai() {
        let tools = vec![AnthropicTool {
            name: "get_weather".to_string(),
            description: "Get the current weather".to_string(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city name"
                    }
                },
                "required": ["location"]
            }),
        }];

        let result = anthropic_tools_to_openai(&tools).unwrap();

        assert_eq!(result.len(), 1);
        assert_eq!(result[0].r#type, "function");
        assert_eq!(result[0].function.name, "get_weather");
        assert_eq!(
            result[0].function.description,
            Some("Get the current weather".to_string())
        );
    }

    #[test]
    fn test_openai_response_to_anthropic() {
        let response = ChatCompletionResponse {
            id: "chat-123".to_string(),
            object: "chat.completion".to_string(),
            model: "test-model".to_string(),
            choices: vec![crate::http_client::Choice {
                index: 0,
                message: crate::http_client::Message {
                    role: "assistant".to_string(),
                    content: "Hello!".to_string(),
                    tool_calls: None,
                    logprobs: None,
                },
                finish_reason: Some("stop".to_string()),
                logprobs: None,
            }],
            usage: None,
        };

        let anthropic = openai_response_to_anthropic(&response);

        assert_eq!(anthropic.id, "chat-123");
        assert_eq!(anthropic.r#type, "message");
        assert_eq!(anthropic.role, "assistant");
        assert_eq!(anthropic.stop_reason, "stop");
        assert_eq!(anthropic.content.len(), 1);
        if let AnthropicContentBlock::Text { text } = &anthropic.content[0] {
            assert_eq!(text, "Hello!");
        } else {
            panic!("Expected text content block");
        }
    }

    #[test]
    fn test_openai_response_to_anthropic_with_tools() {
        let response = ChatCompletionResponse {
            id: "chat-456".to_string(),
            object: "chat.completion".to_string(),
            model: "test-model".to_string(),
            choices: vec![crate::http_client::Choice {
                index: 0,
                message: crate::http_client::Message {
                    role: "assistant".to_string(),
                    content: String::new(),
                    tool_calls: Some(vec![ToolCall {
                        id: "call-001".to_string(),
                        r#type: "function".to_string(),
                        function: FunctionCall {
                            name: "get_weather".to_string(),
                            arguments: r#"{"location":"London"}"#.to_string(),
                        },
                    }]),
                    logprobs: None,
                },
                finish_reason: Some("tool_calls".to_string()),
                logprobs: None,
            }],
            usage: None,
        };

        let anthropic = openai_response_to_anthropic(&response);

        assert_eq!(anthropic.id, "chat-456");
        assert_eq!(anthropic.r#type, "message");
        assert_eq!(anthropic.role, "assistant");
        assert_eq!(anthropic.stop_reason, "tool_calls");
        assert_eq!(anthropic.content.len(), 1);
        if let AnthropicContentBlock::ToolUse { id, name, input } = &anthropic.content[0] {
            assert_eq!(id, "call-001");
            assert_eq!(name, "get_weather");
            assert_eq!(input["location"], "London");
        } else {
            panic!("Expected tool_use content block");
        }
    }

    #[test]
    fn test_detect_anthropic_format() {
        let mut metadata = HashMap::new();

        // No format key
        assert!(!detect_anthropic_format(&metadata));

        // Non-anthropic format
        metadata.insert("format".to_string(), "openai".to_string());
        assert!(!detect_anthropic_format(&metadata));

        // Anthropic format
        metadata.insert("format".to_string(), "anthropic".to_string());
        assert!(detect_anthropic_format(&metadata));
    }
}
