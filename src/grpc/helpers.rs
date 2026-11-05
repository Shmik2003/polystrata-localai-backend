//! Helper functions: build_chat_request, model family inference, tool format.

use crate::backend;
use crate::http_client::{ChatCompletionRequest, ChatMessage, ToolDef};

/// Build a ChatCompletionRequest from PredictOptions.
///
/// Zero-valued parameters (0.0 for floats, 0 for ints) are treated as "not set"
/// and produce `None` in the request (relying on server-side defaults).
pub fn build_chat_request(opts: &backend::PredictOptions, stream: bool) -> ChatCompletionRequest {
    let temp = || -> Option<f32> {
        if opts.temperature > 0.0 {
            Some(opts.temperature)
        } else {
            None
        }
    };
    let top_p = || -> Option<f32> {
        if opts.top_p > 0.0 {
            Some(opts.top_p)
        } else {
            None
        }
    };
    let top_k = || -> Option<i32> {
        if opts.top_k > 0 {
            Some(opts.top_k)
        } else {
            None
        }
    };
    let min_p = || -> Option<f32> {
        if opts.min_p > 0.0 {
            Some(opts.min_p)
        } else {
            None
        }
    };
    let pres_pen = || -> Option<f32> {
        if opts.presence_penalty != 0.0 {
            Some(opts.presence_penalty)
        } else {
            None
        }
    };
    let freq_pen = || -> Option<f32> {
        if opts.frequency_penalty != 0.0 {
            Some(opts.frequency_penalty)
        } else {
            None
        }
    };

    let mut messages: Vec<ChatMessage> = Vec::new();
    if !opts.messages.is_empty() {
        for msg in &opts.messages {
            messages.push(ChatMessage {
                role: msg.role.clone(),
                content: serde_json::json!(msg.content),
            });
        }
    } else if !opts.prompt.is_empty() {
        messages.push(ChatMessage {
            role: "user".to_string(),
            content: serde_json::json!(opts.prompt),
        });
    }

    let tools = if !opts.tools.is_empty() {
        serde_json::from_str::<Vec<ToolDef>>(&opts.tools).ok()
    } else {
        None
    };

    let max_tokens = if opts.tokens > 0 {
        Some(opts.tokens)
    } else {
        Some(DEFAULT_MAX_TOKENS)
    };
    let seed = if opts.seed > 0 { Some(opts.seed) } else { None };
    let stop = if !opts.stop_prompts.is_empty() {
        Some(opts.stop_prompts.clone())
    } else {
        None
    };

    let logprobs = if opts.logprobs > 0 {
        Some(opts.logprobs)
    } else {
        None
    };
    let top_logprobs = if opts.top_logprobs > 0 {
        Some(opts.top_logprobs)
    } else {
        None
    };

    ChatCompletionRequest {
        model: opts.model_identity.clone(),
        messages,
        tools,
        stream: Some(stream),
        max_tokens,
        temperature: temp(),
        top_p: top_p(),
        top_k: top_k(),
        stop,
        seed,
        presence_penalty: pres_pen(),
        frequency_penalty: freq_pen(),
        min_p: min_p(),
        logprobs,
        top_logprobs,
    }
}

/// Default media marker for multimodal inputs.
pub const IMAGE_PAD: &str = "<|image|>";

/// Default maximum number of tokens to generate when not specified.
pub const DEFAULT_MAX_TOKENS: i32 = 10240;

/// Maximum number of tool calls allowed per prediction request.
pub const MAX_TOOL_CALLS: u32 = 64;

/// Size of the SSE channel for streaming responses.
pub const SSE_CHANNEL_SIZE: usize = 10240;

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
