//! Chat request and options builders for gRPC predictions.

use genai::chat::{ChatMessage, ChatOptions, ChatRequest, ToolCall};
use serde_json::{Map, Value};
use tracing::{debug, warn};

use crate::backend;

/// Round an f32 value to 2 decimal places and widen to f64.
///
/// Eliminates IEEE 754 single-precision artifacts that leak through
/// `f64::from(f32)` conversion (e.g., 0.95_f32 → 0.9499998... → f64).
/// Works correctly for negative values (preserves sign) and zero.
#[inline]
pub(crate) fn round_f32_to_2dp(v: f32) -> f64 {
    ((v as f64) * 100.0).round() / 100.0
}

/// Build a `ChatRequest` from `PredictOptions`.
///
/// Zero-valued parameters (0.0 for floats, 0 for ints) are treated as "not set"
/// and produce None in the request (relying on server-side defaults).
pub fn build_chat_request(
    opts: &backend::PredictOptions,
    _stream: bool,
    model: &str,
) -> ChatRequest {
    let messages = build_chat_messages(opts, model);
    let mut request = ChatRequest::new(messages);

    if let Some(ref tools) = super::tools::parse_tools_to_genai(&opts.tools) {
        let tool_names: Vec<&str> = tools
            .iter()
            .map(|t| match &t.name {
                genai::chat::ToolName::Custom(n) => n.as_str(),
                _ => "builtin",
            })
            .collect();
        tracing::info!(
            tool_count = tools.len(),
            tool_names = ?tool_names,
            "Tools parsed and attached to ChatRequest"
        );
        request = request.with_tools(tools.clone());
    } else if opts.tools.is_empty() {
        tracing::debug!("No tools provided in PredictOptions");
    } else {
        tracing::warn!(
            tools_json_len = opts.tools.len(),
            tools_json_preview = ?opts.tools.chars().take(200).collect::<String>(),
            "tools JSON was non-empty but failed to parse into genai Tool objects"
        );
    }

    request
}

/// Build `ChatOptions` from `PredictOptions`.
///
/// Zero-valued parameters (0.0 for floats, 0 for ints) are treated as "not set"
/// and are omitted (relying on server-side defaults).
pub fn build_chat_options(opts: &backend::PredictOptions) -> ChatOptions {
    let mut options = ChatOptions::default();

    if opts.temperature > 0.0 {
        options = options.with_temperature(round_f32_to_2dp(opts.temperature));
    }
    if opts.top_p > 0.0 {
        options = options.with_top_p(round_f32_to_2dp(opts.top_p));
    }
    if opts.tokens > 0 {
        options = options.with_max_tokens(opts.tokens.max(0) as u32);
    }
    if opts.seed != 0 {
        options = options.with_seed(opts.seed.max(0) as u64);
    }

    if let Some(tool_choice) = super::tools::parse_tool_choice_to_genai(&opts.tool_choice) {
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
        // Allow: clamped to [1, 64] before cast to u32.
        let clamped = (opts.top_k).clamp(1, 64) as u32;
        extra_body.insert("top_k".into(), serde_json::json!(clamped));
    }

    // min_p (0 < F ≤ 1)
    if opts.min_p > 0.0 && opts.min_p <= 1.0 {
        extra_body.insert(
            "min_p".into(),
            serde_json::json!(round_f32_to_2dp(opts.min_p)),
        );
    }

    // repetition_penalty (Penalty field, F ≠ 1.0)
    if opts.penalty > 0.0 && (opts.penalty - 1.0).abs() > f32::EPSILON {
        extra_body.insert(
            "repetition_penalty".into(),
            serde_json::json!(round_f32_to_2dp(opts.penalty)),
        );
    }

    // frequency_penalty (F ≠ 0)
    if opts.frequency_penalty != 0.0 {
        extra_body.insert(
            "frequency_penalty".into(),
            serde_json::json!(round_f32_to_2dp(opts.frequency_penalty)),
        );
    }

    // presence_penalty (F ≠ 0)
    if opts.presence_penalty != 0.0 {
        extra_body.insert(
            "presence_penalty".into(),
            serde_json::json!(round_f32_to_2dp(opts.presence_penalty)),
        );
    }

    // logit_bias (JSON string → parsed object)
    if !opts.logit_bias.is_empty() {
        if let Ok(parsed) = serde_json::from_str::<Value>(&opts.logit_bias) {
            extra_body.insert("logit_bias".into(), parsed);
        } else {
            tracing::warn!("LogitBias is not valid JSON, skipping: {}", opts.logit_bias);
        }
    }

    // stop strings (StopPrompts → "stop" key)
    let stop_strings: Vec<&str> = opts
        .stop_prompts
        .iter()
        .filter(|s| !s.is_empty())
        .map(std::string::String::as_str)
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

/// Map a proto Message to a genai ChatMessage based on its role field.
fn message_to_genai(msg: &backend::Message) -> ChatMessage {
    debug!(
        "Currently converting message withg role: {}",
        msg.role.as_str()
    );
    match msg.role.as_str() {
        "system" => ChatMessage::system(&msg.content),
        "user" => ChatMessage::user(&msg.content),
        "assistant" => {
            // Parse tool_calls first (if present)
            let genai_tool_calls: Option<Vec<ToolCall>> = if !msg.tool_calls.is_empty() {
                serde_json::from_str::<Vec<serde_json::Value>>(&msg.tool_calls)
                    .ok()
                    .map(|arr| {
                        arr.into_iter()
                            .filter_map(|tc| {
                                // OpenAI format: { "id": "...", "type": "function", "function": { "name": "...", "arguments": "..." } }
                                let call_id = tc.get("id")?.as_str()?.to_string();
                                let fn_name =
                                    tc.get("function")?.get("name")?.as_str()?.to_string();
                                let fn_arguments =
                                    tc.get("function")?.get("arguments")?.as_str()?.to_string();
                                Some(ToolCall {
                                    call_id,
                                    fn_name,
                                    fn_arguments: serde_json::from_str::<serde_json::Value>(
                                        &fn_arguments,
                                    )
                                    .unwrap_or(serde_json::Value::String(fn_arguments)),
                                    thought_signatures: vec![].into(),
                                })
                            })
                            .collect()
                    })
            } else {
                None
            };

            // Build the assistant message: tool_calls take precedence over content
            let mut message = if let Some(tcs) = genai_tool_calls {
                ChatMessage::from(tcs)
            } else {
                ChatMessage::assistant(&msg.content)
            };

            // Attach reasoning content if present (works with both plain assistant and tool-call messages)
            if !msg.reasoning_content.is_empty() {
                message = message.with_reasoning_content(Some(msg.reasoning_content.clone()));
            }

            message
        }
        "tool" => {
            let tool_response = genai::chat::ToolResponse {
                call_id: msg.tool_call_id.clone(),
                fn_name: if msg.name.is_empty() {
                    None
                } else {
                    Some(msg.name.clone())
                },
                content: msg.content.clone(),
            };
            ChatMessage::from(tool_response)
        }
        // Empty string or unknown role: default to user
        _ => {
            warn!("Unknown message role: {}", msg.role.as_str());
            ChatMessage::user(&msg.content)
        }
    }
}

/// Build chat messages from `PredictOptions`.
#[must_use]
pub fn build_chat_messages(opts: &backend::PredictOptions, _model: &str) -> Vec<ChatMessage> {
    let mut messages: Vec<ChatMessage> = if !opts.messages.is_empty() {
        let msgs: Vec<ChatMessage> = opts.messages.iter().map(message_to_genai).collect();

        let role_counts: std::collections::HashMap<String, usize> =
            msgs.iter()
                .fold(std::collections::HashMap::new(), |mut counts, m| {
                    let role = format!("{:?}", m.role);
                    *counts.entry(role).or_insert(0) += 1;
                    counts
                });

        tracing::debug!(
            message_count = msgs.len(),
            role_distribution = ?role_counts,
            "Chat messages built from PredictOptions"
        );

        msgs
    } else if !opts.prompt.is_empty() {
        vec![ChatMessage::user(&opts.prompt)]
    } else {
        vec![]
    };

    // LocalAI delivers images separately from message text: PredictOptions.Images
    // is a flat, ordered list of base64 strings (raw base64 on the OpenAI path,
    // data: URIs on the Ollama path) with no per-message ownership. Attach them
    // to the last user message so the engine's /v1/chat/completions receives
    // OpenAI image_url parts (serve/server.py reads them from any non-system
    // message; the vision encoder then injects them at the image positions).
    let attached = super::images::attach_images_to_last_user(&mut messages, &opts.images);
    if attached > 0 {
        debug!(
            attached,
            requested = opts.images.len(),
            "Attached images from PredictOptions to chat messages"
        );
    }

    messages
}
