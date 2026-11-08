//! Helper functions: build_chat_request_ext, model family inference, tool format.

use crate::backend;
use crate::openai_extensions::ChatCompletionRequestExt;

/// Build a ChatCompletionRequestExt from PredictOptions.
///
/// Zero-valued parameters (0.0 for floats, 0 for ints) are treated as "not set"
/// and produce None in the request (relying on server-side defaults).
/// This function delegates to build_chat_request_ext() from openai_extensions.rs
/// for the actual construction logic.
pub fn build_chat_request_ext(
    opts: &backend::PredictOptions,
    stream: bool,
) -> ChatCompletionRequestExt {
    crate::openai_extensions::build_chat_request_ext(opts, stream)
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
