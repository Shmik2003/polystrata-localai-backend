//! Extended async-openai types for reasoning_content support via serde flatten.
//!
//! Uses serde(flatten) to wrap async-openai types and add provider-specific
//! fields (reasoning_content, thinking). BYOT methods deserialize HTTP responses
//! into these extended types.

use async_openai::types::chat::{
    ChatCompletionMessageToolCallChunk,
    ChatCompletionMessageToolCalls,
    ChatCompletionRequestAssistantMessage,
    ChatCompletionRequestAssistantMessageContent,
    ChatCompletionRequestSystemMessage,
    ChatCompletionRequestSystemMessageContent,
    ChatCompletionRequestUserMessage,
    ChatCompletionRequestUserMessageContent,
    ChatCompletionRequestMessage,
    ChatCompletionResponseMessage as OpenAIChatCompletionResponseMessage,
    ChatCompletionStreamResponseDelta as OpenAIChatCompletionStreamResponseDelta,
    ChatCompletionTools as OpenAITool,
    CompletionUsage,
    CreateChatCompletionRequestArgs,
    FinishReason,
    Role as OpenAIRole,
    StopConfiguration as OpenAISTop,
};
use serde::{Deserialize, Serialize};

use crate::backend;

// ============================================================================
// RESPONSE EXTENSIONS (with reasoning_content)
// ============================================================================

/// Extended ChatCompletionResponseMessage with reasoning_content.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionResponseMessageExt {
    #[serde(flatten)]
    pub base: OpenAIChatCompletionResponseMessage,
    /// Provider-specific reasoning content (BigModel, DeepSeek, OpenRouter).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl ChatCompletionResponseMessageExt {
    /// Get the content string, if present.
    pub fn content(&self) -> Option<&str> {
        self.base.content.as_deref()
    }

    /// Get the tool calls, if present.
    pub fn tool_calls(&self) -> Option<&[ChatCompletionMessageToolCalls]> {
        self.base.tool_calls.as_deref()
    }

    /// Get the refusal string, if present.
    pub fn refusal(&self) -> Option<&str> {
        self.base.refusal.as_deref()
    }

    /// Get the role.
    pub fn role(&self) -> &OpenAIRole {
        &self.base.role
    }

    /// Get reasoning content, if present.
    pub fn reasoning_content(&self) -> Option<&str> {
        self.reasoning_content.as_deref()
    }
}

/// Extended ChatCompletionStreamResponseDelta with reasoning_content.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionStreamResponseDeltaExt {
    #[serde(flatten)]
    pub base: OpenAIChatCompletionStreamResponseDelta,
    /// Provider-specific reasoning delta (BigModel, DeepSeek, OpenRouter).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl ChatCompletionStreamResponseDeltaExt {
    /// Get the content string, if present.
    pub fn content(&self) -> Option<&str> {
        self.base.content.as_deref()
    }

    /// Get the tool call chunks, if present.
    pub fn tool_calls(&self) -> Option<&[ChatCompletionMessageToolCallChunk]> {
        self.base.tool_calls.as_deref()
    }

    /// Get reasoning content, if present.
    pub fn reasoning_content(&self) -> Option<&str> {
        self.reasoning_content.as_deref()
    }
}

// ============================================================================
// FULL RESPONSE EXTENSIONS (for BYOT deserialization)
// ============================================================================

/// Extended ChatChoice with reasoning_content support.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatChoiceExt {
    pub index: u32,
    pub message: ChatCompletionResponseMessageExt,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<FinishReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<async_openai::types::chat::ChatChoiceLogprobs>,
}

/// Extended ChatCompletionResponse with reasoning_content support.
///
/// Used as the BYOT deserialization target for non-streaming chat completions.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionResponseExt {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoiceExt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<CompletionUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
}

impl ChatCompletionResponseExt {
    /// Get reasoning content from the first choice's message, if present.
    pub fn reasoning_content(&self) -> Option<&str> {
        self.choices.first().and_then(|c| c.message.reasoning_content.as_deref())
    }

    /// Get the first choice's message with reasoning_content support.
    pub fn first_message(&self) -> Option<&ChatCompletionResponseMessageExt> {
        self.choices.first().map(|c| &c.message)
    }
}

/// Extended ChatChoiceStream with reasoning_content support.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatChoiceStreamExt {
    pub index: u32,
    pub delta: ChatCompletionStreamResponseDeltaExt,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<FinishReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<async_openai::types::chat::ChatChoiceLogprobs>,
}

/// Extended ChatCompletionChunk with reasoning_content support.
///
/// Used as the BYOT deserialization target for streaming chat completions.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionChunkExt {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoiceStreamExt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<CompletionUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
}

impl ChatCompletionChunkExt {
    /// Get reasoning content from the first choice's delta, if present.
    pub fn reasoning_content(&self) -> Option<&str> {
        self.choices.first().and_then(|c| c.delta.reasoning_content.as_deref())
    }
}

// ============================================================================
// THINKING TYPES (provider-specific request controls)
// ============================================================================

/// Thinking mode for BigModel, DeepSeek, and similar providers.
#[derive(Clone, Serialize, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum ChatThinkingType {
    Enabled,
    Disabled,
}

/// Thinking controls for provider-specific models.
#[derive(Clone, Serialize, Default, Debug, Deserialize, PartialEq)]
pub struct ChatThinking {
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub r#type: Option<ChatThinkingType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clear_thinking: Option<bool>,
}

// ============================================================================
// REQUEST EXTENSION (with thinking)
// ============================================================================

/// Extended ChatCompletionRequest with thinking and reasoning_effort support.
#[derive(Clone, Serialize, Debug, Deserialize, PartialEq)]
pub struct ChatCompletionRequestExt {
    #[serde(flatten)]
    pub base: async_openai::types::chat::CreateChatCompletionRequest,
    /// Provider-specific thinking controls.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ChatThinking>,
}

// ============================================================================
// CONVERSION HELPERS (PredictOptions → OpenAI request)
// ============================================================================

use crate::grpc::helpers::DEFAULT_MAX_TOKENS;

/// Build a ChatCompletionRequestExt from PredictOptions.
///
/// Replaces the old build_chat_request() from helpers.rs.
/// Returns ChatCompletionRequestExt with thinking support.
/// Zero-valued parameters (0.0 for floats, 0 for ints) are treated as "not set"
/// and produce None in the request (relying on server-side defaults).
pub fn build_chat_request_ext(
    opts: &backend::PredictOptions,
    stream: bool,
) -> ChatCompletionRequestExt {
    let temp = || -> Option<f32> {
        if opts.temperature > 0.0 {
            Some(opts.temperature as f32)
        } else {
            None
        }
    };
    let top_p = || -> Option<f32> {
        if opts.top_p > 0.0 {
            Some(opts.top_p as f32)
        } else {
            None
        }
    };
    let pres_pen = || -> Option<f32> {
        if opts.presence_penalty != 0.0 {
            Some(opts.presence_penalty as f32)
        } else {
            None
        }
    };
    let freq_pen = || -> Option<f32> {
        if opts.frequency_penalty != 0.0 {
            Some(opts.frequency_penalty as f32)
        } else {
            None
        }
    };

    // Build messages from PredictOptions.messages
    let mut messages: Vec<ChatCompletionRequestMessage> = Vec::new();
    if !opts.messages.is_empty() {
        for msg in &opts.messages {
            messages.push(match msg.role.as_str() {
                "system" => ChatCompletionRequestSystemMessage {
                    content: ChatCompletionRequestSystemMessageContent::Text(msg.content.clone()),
                    ..Default::default()
                }
                .into(),
                "assistant" => ChatCompletionRequestAssistantMessage {
                    content: Some(ChatCompletionRequestAssistantMessageContent::Text(
                        msg.content.clone(),
                    )),
                    ..Default::default()
                }
                .into(),
                _ => ChatCompletionRequestUserMessage {
                    content: ChatCompletionRequestUserMessageContent::Text(msg.content.clone()),
                    ..Default::default()
                }
                .into(),
            });
        }
    } else if !opts.prompt.is_empty() {
        messages.push(
            ChatCompletionRequestUserMessage {
                content: ChatCompletionRequestUserMessageContent::Text(opts.prompt.clone()),
                ..Default::default()
            }
            .into(),
        );
    }

    // Parse tools from JSON string
    let tools = if !opts.tools.is_empty() {
        serde_json::from_str::<Vec<OpenAITool>>(&opts.tools).ok()
    } else {
        None
    };

    // Build base request
    let max_tokens = if opts.tokens > 0 {
        Some(opts.tokens as u32)
    } else {
        Some(DEFAULT_MAX_TOKENS as u32)
    };
    let seed = if opts.seed > 0 {
        Some(opts.seed as i64)
    } else {
        None
    };
    let stop = if !opts.stop_prompts.is_empty() {
        Some(OpenAISTop::StringArray(opts.stop_prompts.clone()))
    } else {
        None
    };

    let mut builder = CreateChatCompletionRequestArgs::default();
    let builder = builder.model(opts.model_identity.clone());
    let mut builder = builder.messages(messages);

    // Builder methods (set fields non-None)
    if let Some(t) = temp() {
        builder = builder.temperature(t);
    }
    if let Some(tp) = top_p() {
        builder = builder.top_p(tp);
    }
    if let Some(s) = stop {
        builder = builder.stop(s);
    }
    if let Some(s) = seed {
        builder = builder.seed(s);
    }
    if let Some(m) = max_tokens {
        builder = builder.max_completion_tokens(m);
    }

    // Direct field assignments (async-openai struct fields)
    builder = builder.stream(stream);
    if let Some(p) = pres_pen() {
        builder = builder.presence_penalty(p);
    }
    if let Some(f) = freq_pen() {
        builder = builder.frequency_penalty(f);
    }
    if opts.logprobs > 0 {
        builder = builder.logprobs(true);
    }
    if opts.top_logprobs > 0 {
        builder = builder.top_logprobs(opts.top_logprobs as u8);
    }
    if let Some(t) = tools {
        builder = builder.tools(t);
    }

    // Extract thinking/reasoning controls from PredictOptions.Metadata
    let thinking = extract_thinking(&opts.metadata);

    let req = builder.build().unwrap();

    ChatCompletionRequestExt {
        base: req,
        thinking,
    }
}

/// Extract thinking controls from PredictOptions.Metadata.
///
/// Reads:
/// - "enable_thinking" → bool → enables thinking mode
/// - "reasoning_effort" → string → sets reasoning effort level
fn extract_thinking(metadata: &std::collections::HashMap<String, String>) -> Option<ChatThinking> {
    let enable_thinking = metadata.get("enable_thinking").map(|v| v == "true");
    let reasoning_effort = metadata.get("reasoning_effort").filter(|v| !v.is_empty());

    match (enable_thinking, reasoning_effort) {
        (Some(true), effort) => {
            let thinking_type = if effort.map(|s| s.as_str()) == Some("low") {
                ChatThinkingType::Disabled
            } else {
                ChatThinkingType::Enabled
            };
            Some(ChatThinking {
                r#type: Some(thinking_type),
                clear_thinking: None,
            })
        }
        _ => None,
    }
}
