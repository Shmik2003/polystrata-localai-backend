//! Helper functions: build_chat_request, model family inference, tool format.

use crate::backend;
use openai_oxide::types::chat::Tool as OpenAITool;
use openai_oxide::types::chat::{
    ChatCompletionMessageParam, ChatCompletionRequest, Stop, UserContent,
};

/// Build a ChatCompletionRequest from PredictOptions.
///
/// Zero-valued parameters (0.0 for floats, 0 for ints) are treated as "not set"
/// and produce `None` in the request (relying on server-side defaults).
pub fn build_chat_request(opts: &backend::PredictOptions, stream: bool) -> ChatCompletionRequest {
    let temp = || -> Option<f64> {
        if opts.temperature > 0.0 {
            Some(opts.temperature as f64)
        } else {
            None
        }
    };
    let top_p = || -> Option<f64> {
        if opts.top_p > 0.0 {
            Some(opts.top_p as f64)
        } else {
            None
        }
    };
    let pres_pen = || -> Option<f64> {
        if opts.presence_penalty != 0.0 {
            Some(opts.presence_penalty as f64)
        } else {
            None
        }
    };
    let freq_pen = || -> Option<f64> {
        if opts.frequency_penalty != 0.0 {
            Some(opts.frequency_penalty as f64)
        } else {
            None
        }
    };

    let mut messages: Vec<ChatCompletionMessageParam> = Vec::new();
    if !opts.messages.is_empty() {
        for msg in &opts.messages {
            messages.push(match msg.role.as_str() {
                "system" => ChatCompletionMessageParam::System {
                    content: msg.content.to_string(),
                    name: None,
                },
                "assistant" => ChatCompletionMessageParam::Assistant {
                    content: Some(msg.content.to_string()),
                    name: None,
                    tool_calls: None,
                    refusal: None,
                },
                _ => ChatCompletionMessageParam::User {
                    content: UserContent::Text(msg.content.to_string()),
                    name: None,
                },
            });
        }
    } else if !opts.prompt.is_empty() {
        messages.push(ChatCompletionMessageParam::User {
            content: UserContent::Text(opts.prompt.to_string()),
            name: None,
        });
    }

    let tools = if !opts.tools.is_empty() {
        serde_json::from_str::<Vec<OpenAITool>>(&opts.tools)
            .ok()
            .map(|ts| ts.into_iter().collect())
    } else {
        None
    };

    let max_tokens = if opts.tokens > 0 {
        Some(opts.tokens as i64)
    } else {
        Some(DEFAULT_MAX_TOKENS as i64)
    };
    let seed = if opts.seed > 0 {
        Some(opts.seed as i64)
    } else {
        None
    };
    let stop = if !opts.stop_prompts.is_empty() {
        Some(Stop::Multiple(opts.stop_prompts.clone()))
    } else {
        None
    };

    let mut req = ChatCompletionRequest::new(opts.model_identity.clone(), messages);

    // Builder methods (set fields non-None)
    if let Some(t) = temp() {
        req = req.temperature(t);
    }
    if let Some(tp) = top_p() {
        req = req.top_p(tp);
    }
    if let Some(s) = stop {
        req = req.stop(s);
    }
    if let Some(s) = seed {
        req = req.seed(s);
    }
    if let Some(m) = max_tokens {
        req = req.max_completion_tokens(m);
    }

    // Fields without builder methods — set directly
    req.stream = Some(stream);
    if let Some(p) = pres_pen() {
        req.presence_penalty = Some(p);
    }
    if let Some(f) = freq_pen() {
        req.frequency_penalty = Some(f);
    }
    req.logprobs = (opts.logprobs > 0).then(|| true);
    req.top_logprobs = (opts.top_logprobs > 0).then(|| opts.top_logprobs as u8);
    req.tools = tools;

    req
}

/// Default media marker for multimodal inputs.
pub const IMAGE_PAD: &str = "<|image|>";

/// Default maximum number of tokens to generate when not specified.
pub const DEFAULT_MAX_TOKENS: i32 = 102400;

/// Maximum number of tool calls allowed per prediction request.
pub const MAX_TOOL_CALLS: u32 = 64;

/// Size of the SSE channel for streaming responses.
pub const SSE_CHANNEL_SIZE: usize = 102400;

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
