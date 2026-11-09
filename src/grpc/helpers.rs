//! Helper functions: build_chat_request, build_chat_options, model family inference, tool format.

use genai::chat::{ChatMessage, ChatOptions, ChatRequest};

use crate::backend;

/// Build a ChatRequest from PredictOptions.
///
/// Zero-valued parameters (0.0 for floats, 0 for ints) are treated as "not set"
/// and produce None in the request (relying on server-side defaults).
pub fn build_chat_request(
    opts: &backend::PredictOptions,
    _stream: bool,
    _model: &str,
) -> ChatRequest {
    let messages = build_chat_messages(opts, _model);
    ChatRequest::new(messages)
}

/// Build ChatOptions from PredictOptions.
///
/// Zero-valued parameters (0.0 for floats, 0 for ints) are treated as "not set"
/// and are omitted (relying on server-side defaults).
pub fn build_chat_options(opts: &backend::PredictOptions) -> ChatOptions {
    let mut options = ChatOptions::default();

    if opts.temperature > 0.0 {
        options = options.with_temperature(opts.temperature as f64);
    }
    if opts.top_p > 0.0 {
        options = options.with_top_p(opts.top_p as f64);
    }
    if opts.tokens > 0 {
        options = options.with_max_tokens(opts.tokens as u32);
    }
    if opts.seed != 0 {
        options = options.with_seed(opts.seed as u64);
    }

    options
}

/// Build chat messages from PredictOptions.
pub fn build_chat_messages(opts: &backend::PredictOptions, _model: &str) -> Vec<ChatMessage> {
    if !opts.messages.is_empty() {
        opts.messages
            .iter()
            .map(|m| {
                ChatMessage::user(&m.content)
            })
            .collect()
    } else if !opts.prompt.is_empty() {
        vec![ChatMessage::user(&opts.prompt)]
    } else {
        vec![]
    }
}

/// Default media marker for multimodal inputs.
pub const IMAGE_PAD: &str = "<|image|>";

/// Default maximum number of tokens to generate when not specified.
pub const DEFAULT_MAX_TOKENS: i32 = 1024000;

/// Maximum number of tool calls allowed per prediction request.
pub const MAX_TOOL_CALLS: u32 = 64;

/// Size of the SSE channel for streaming responses.
pub const SSE_CHANNEL_SIZE: usize = 1024000;

/// Infer model family from a config file name.
pub fn infer_model_family(config_file: &str) -> String {
    if config_file.contains("qwen4exp") || config_file.contains("qwen4") {
        "qwen4exp".to_string()
    } else if config_file.contains("qwen35moe") || config_file.contains("qwen3.6") {
        "qwen35moe".to_string()
    } else if config_file.contains("glm5") || config_file.contains("glm5-next") {
        "glm5-next".to_string()
    } else if config_file.contains("gemma4") || config_file.contains("gemma") {
        "gemma4".to_string()
    } else if config_file.contains("deepseek4") || config_file.contains("deepseek") {
        "deepseek4".to_string()
    } else if config_file.contains("lfm2") || config_file.contains("lfm2moe") {
        "lfm2moe".to_string()
    } else if config_file.contains("ornith") || config_file.contains("ornith1") {
        "ornith1.5".to_string()
    } else if config_file.contains("tielcoder")
        || config_file.contains("tielcoder35")
        || config_file.contains("tiel")
    {
        "tielcoder35".to_string()
    } else if config_file.contains("minicpm") || config_file.contains("minicpmv") {
        "minicpmv4.7".to_string()
    } else {
        "unknown".to_string()
    }
}

/// Create a ToolFormatMarkers message for a given model family.
pub fn create_tool_format(
    format_type: &str,
    section_start: &str,
    section_end: &str,
    per_call_start: &str,
    per_call_end: &str,
) -> backend::ToolFormatMarkers {
    backend::ToolFormatMarkers {
        format_type: format_type.to_string(),
        section_start: section_start.to_string(),
        section_end: section_end.to_string(),
        per_call_start: per_call_start.to_string(),
        per_call_end: per_call_end.to_string(),
        ..Default::default()
    }
}
