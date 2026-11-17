//! Helper functions: build_chat_request, build_chat_options, model family inference, tool format.

use genai::chat::{ChatMessage, ChatOptions, ChatRequest};
use serde_json::{Map, Value};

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
    let mut request = ChatRequest::new(messages);

    if let Some(ref tools) = parse_tools_to_genai(&opts.tools) {
        let tool_names: Vec<&str> = tools.iter().map(|t| match &t.name {
            genai::chat::ToolName::Custom(n) => n.as_str(),
            _ => "builtin",
        }).collect();
        tracing::info!(
            tool_count = tools.len(),
            tool_names = ?tool_names,
            "Tools parsed and attached to ChatRequest"
        );
        request = request.with_tools(tools.clone());
    } else {
        if !opts.tools.is_empty() {
            tracing::warn!(
                tools_json_len = opts.tools.len(),
                tools_json_preview = ?opts.tools.chars().take(200).collect::<String>(),
                "tools JSON was non-empty but failed to parse into genai Tool objects"
            );
        } else {
            tracing::debug!("No tools provided in PredictOptions");
        }
    }

    request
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

    if let Some(tool_choice) = parse_tool_choice_to_genai(&opts.tool_choice) {
        options = options.with_tool_choice(tool_choice);
    }

    // Cache key: group requests by model identity so PolyStrata's
    // conversation cache can reuse checkpoints for the same model.
    if !opts.model_identity.is_empty() {
        options = options.with_prompt_cache_key(&opts.model_identity);
    }

    options = options.with_capture_usage(true);

    // ── extra_body for genai-unsupported fields ──

    let mut extra_body = Map::new();

    // top_k (1–64, clamped; int32 may be negative)
    if opts.top_k > 0 {
        let clamped = (opts.top_k as u32).min(64).max(1);
        extra_body.insert("top_k".into(), serde_json::json!(clamped));
    }

    // min_p (0 < F ≤ 1)
    if opts.min_p > 0.0 && opts.min_p <= 1.0 {
        extra_body.insert("min_p".into(), serde_json::json!(opts.min_p as f64));
    }

    // repetition_penalty (Penalty field, F ≠ 1.0)
    if opts.penalty > 0.0 && (opts.penalty - 1.0).abs() > f32::EPSILON {
        extra_body.insert(
            "repetition_penalty".into(),
            serde_json::json!(opts.penalty as f64),
        );
    }

    // frequency_penalty (F ≠ 0)
    if opts.frequency_penalty != 0.0 {
        extra_body.insert(
            "frequency_penalty".into(),
            serde_json::json!(opts.frequency_penalty as f64),
        );
    }

    // presence_penalty (F ≠ 0)
    if opts.presence_penalty != 0.0 {
        extra_body.insert(
            "presence_penalty".into(),
            serde_json::json!(opts.presence_penalty as f64),
        );
    }

    // logit_bias (JSON string → parsed object)
    if !opts.logit_bias.is_empty() {
        if let Ok(parsed) = serde_json::from_str::<Value>(&opts.logit_bias) {
            extra_body.insert("logit_bias".into(), parsed);
        } else {
            tracing::warn!(
                "LogitBias is not valid JSON, skipping: {}",
                opts.logit_bias
            );
        }
    }

    // stop strings (StopPrompts → "stop" key)
    let stop_strings: Vec<&str> = opts
        .stop_prompts
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| s.as_str())
        .collect();
    if !stop_strings.is_empty() {
        extra_body.insert(
            "stop".into(),
            serde_json::Value::Array(
                stop_strings
                    .into_iter()
                    .map(|s| serde_json::Value::String(s.to_string()))
                    .collect(),
            ),
        );
    }

    // Attach extra_body only if it has content
    if !extra_body.is_empty() {
        options = options.with_extra_body(Value::Object(extra_body));
    }

    options
}

/// Build chat messages from PredictOptions.
pub fn build_chat_messages(opts: &backend::PredictOptions, _model: &str) -> Vec<ChatMessage> {
    if !opts.messages.is_empty() {
        opts.messages
            .iter()
            .map(|m| ChatMessage::user(&m.content))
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

/// Parse the `PredictOptions.Tools` JSON string into a list of genai `Tool` objects.
///
/// Returns `None` if the input is empty, not a JSON array, or fails to parse.
/// Accepts both genai format and OpenAI format:
/// - genai: `{"name": "...", "description": "...", "parameters": {...}}`
/// - OpenAI: `{"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}`
///   The `parameters` key is renamed to `schema` for genai compatibility.
pub(crate) fn parse_tools_to_genai(tools_json: &str) -> Option<Vec<genai::chat::Tool>> {
    if tools_json.is_empty() {
        tracing::debug!("parse_tools_to_genai: tools_json is empty");
        return None;
    }

    let value: Value = serde_json::from_str(tools_json).ok()?;
    let arr = value.as_array()?;
    if arr.is_empty() {
        tracing::debug!("parse_tools_to_genai: tools_json is an empty array");
        return None;
    }

    let mut tools = Vec::new();
    for (i, tool_obj) in arr.iter().enumerate() {
        // Support both genai format (flat) and OpenAI format (nested under "function").
        let function_obj = tool_obj.get("function").and_then(|v| v.as_object());

        // Extract name: check nested "function.name" first, then flat "name".
        let raw_name = if let Some(func) = function_obj {
            func.get("name").and_then(|v| v.as_str())
        } else {
            tool_obj.get("name").and_then(|v| v.as_str())
        };
        let name = raw_name
            .ok_or_else(|| {
                tracing::debug!(tool_index = i, "parse_tools_to_genai: tool missing name field");
            })
            .ok()?
            .to_string();

        let description = if let Some(func) = function_obj {
            func.get("description").and_then(|v| v.as_str())
        } else {
            tool_obj.get("description").and_then(|v| v.as_str())
        }
        .map(|s| s.to_string());

        let schema = if let Some(func) = function_obj {
            func.get("parameters")
        } else {
            None
        }
        .or_else(|| tool_obj.get("parameters"))
        .or_else(|| tool_obj.get("schema"))
        .cloned();

        tracing::debug!(
            tool_index = i,
            tool_name = %name,
            format = if function_obj.is_some() { "openai" } else { "genai" },
            tool_has_description = description.is_some(),
            tool_has_schema = schema.is_some(),
            "parse_tools_to_genai: parsed tool"
        );

        // Build the tool, adding optional fields
        let mut tool = genai::chat::Tool::new(name);
        if let Some(desc) = description {
            tool = tool.with_description(desc);
        }
        if let Some(sch) = schema {
            tool = tool.with_schema(sch);
        }
        tools.push(tool);
    }

    if tools.is_empty() { None } else { Some(tools) }
}

/// Parse the `PredictOptions.ToolChoice` JSON string into a genai `ToolChoice`.
///
/// Supports OpenAI-format strings: "auto", "none", "required",
/// and the object form: {"type": "tool", "function": {"name": "..."}}.
/// Returns `None` if the input is empty, unrecognized, or fails to parse.
pub(crate) fn parse_tool_choice_to_genai(
    tool_choice_json: &str,
) -> Option<genai::chat::ToolChoice> {
    if tool_choice_json.is_empty() {
        return None;
    }

    // Helper: map simple type strings to ToolChoice variants.
    let type_str_to_choice = |s: &str| -> Option<genai::chat::ToolChoice> {
        match s {
            "auto" => Some(genai::chat::ToolChoice::Auto),
            "none" => Some(genai::chat::ToolChoice::None),
            "required" => Some(genai::chat::ToolChoice::Required),
            _ => None,
        }
    };

    // Try simple string form first: "auto", "none", "required"
    if let Ok(inner) = serde_json::from_str::<String>(tool_choice_json.trim()) {
        return type_str_to_choice(&inner);
    }

    // Try OpenAI object form: {"type": "tool", "function": {"name": "..."}}
    let value: serde_json::Value = serde_json::from_str(tool_choice_json).ok()?;
    let obj = value.as_object()?;

    // Check for "auto" / "none" / "required" / "tool" as type values
    if let Some(type_val) = obj.get("type").and_then(|v| v.as_str()) {
        return type_str_to_choice(type_val).or_else(|| {
            if type_val == "tool" {
                let name = obj
                    .get("function")
                    .and_then(|f| f.as_object())
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    .map(genai::chat::ToolChoice::tool)?;
                Some(name)
            } else {
                None
            }
        });
    }

    None
}
