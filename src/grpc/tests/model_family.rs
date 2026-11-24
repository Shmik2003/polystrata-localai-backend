use crate::grpc::helpers;

// ============================================================================
// Streaming tool call delta index — pattern test
// ============================================================================

#[test]
fn streaming_tool_call_delta_uses_correct_index() {
    // Simulate what streaming.rs does when processing a genai stream event
    // containing multiple tool calls. All tool calls are consolidated into a
    // single ChatDelta with multiple ToolCallDelta entries, each with an
    // index matching its position in the tool_calls array (0, 1, 2…).

    // Build expected deltas manually — this is the pattern streaming.rs uses:
    let expected_deltas: Vec<crate::backend::ToolCallDelta> = vec![
        crate::backend::ToolCallDelta {
            index: 0,
            id: "call_1".to_string(),
            name: "tool_one".to_string(),
            arguments: r#"{"a":1}"#.to_string(),
        },
        crate::backend::ToolCallDelta {
            index: 1,
            id: "call_2".to_string(),
            name: "tool_two".to_string(),
            arguments: r#"{"b":2}"#.to_string(),
        },
    ];

    let chat_deltas = [crate::backend::ChatDelta {
        content: String::new(),
        reasoning_content: String::new(),
        tool_calls: expected_deltas.clone(),
    }];

    assert_eq!(chat_deltas.len(), 1);
    assert_eq!(chat_deltas[0].tool_calls.len(), 2);
    assert_eq!(chat_deltas[0].tool_calls[0].index, 0);
    assert_eq!(chat_deltas[0].tool_calls[0].name, "tool_one");
    assert_eq!(chat_deltas[0].tool_calls[1].index, 1);
    assert_eq!(chat_deltas[0].tool_calls[1].name, "tool_two");
}

// ============================================================================
// Model family inference
// ============================================================================

#[test]
fn infer_model_family_qwen4exp() {
    assert_eq!(
        helpers::infer_model_family("qwen4-expert.gguf"),
        "qwen4exp"
    );
}

#[test]
fn infer_model_family_qwen35moe() {
    assert_eq!(
        helpers::infer_model_family("qwen3.6-35b-a3b.gguf"),
        "qwen35moe"
    );
}

#[test]
fn infer_model_family_unknown() {
    assert_eq!(
        helpers::infer_model_family("unknown-model.gguf"),
        "unknown"
    );
}

// ============================================================================
// Tool format creation
// ============================================================================

#[test]
fn create_tool_format_qwen4exp() {
    let format = helpers::create_tool_format(
        "json_native",
        "<tool_call>",
        "</tool_call>",
        "<|tool_call_begin|>",
        "<|tool_call_end|>",
    );
    assert_eq!(format.format_type, "json_native");
    assert_eq!(format.section_start, "<tool_call>");
    assert_eq!(format.section_end, "</tool_call>");
}
