use super::*;

// ============================================================================
// genai chat messages building
// ============================================================================

#[test]
fn build_chat_messages_from_prompt() {
    let opts = backend::PredictOptions {
        prompt: "hello world".to_string(),
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 1);
    // genai ChatMessage doesn't expose content directly in the same way;
    // verify it was created
}

#[test]
fn build_chat_messages_from_messages_field() {
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                content: "first".to_string(),
                ..Default::default()
            },
            backend::Message {
                content: "second".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 2);
}

#[test]
fn build_chat_messages_empty_when_no_input() {
    let opts = backend::PredictOptions {
        prompt: String::new(),
        messages: vec![],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert!(messages.is_empty());
}

// ============================================================================
// Role-aware message conversion
// ============================================================================

#[test]
fn build_chat_messages_role_system() {
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                role: "system".to_string(),
                content: "You are helpful".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, genai::chat::ChatRole::System);
}

#[test]
fn build_chat_messages_role_user() {
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                role: "user".to_string(),
                content: "Hello".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, genai::chat::ChatRole::User);
}

#[test]
fn build_chat_messages_role_assistant() {
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                role: "assistant".to_string(),
                content: "Hi there".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, genai::chat::ChatRole::Assistant);
}

// ============================================================================
// Tool calls and reasoning content handling
// ============================================================================

#[test]
fn build_chat_messages_assistant_with_tool_calls() {
    let tool_calls_json = r#"[{"id": "call_abc", "type": "function", "function": {"name": "browser_exec", "arguments": "{\"url\": \"http://example.com\"}"}}]"#;
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                role: "assistant".to_string(),
                content: "".to_string(),
                tool_calls: tool_calls_json.to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, genai::chat::ChatRole::Assistant);
    // Verify tool calls were actually parsed (not just ignored)
    let parts = messages[0].content.parts();
    assert_eq!(parts.len(), 1);
    match &parts[0] {
        genai::chat::ContentPart::ToolCall(tc) => {
            assert_eq!(tc.call_id, "call_abc");
            assert_eq!(tc.fn_name, "browser_exec");
        }
        other => panic!("Expected ToolCall part, got {:?}", other),
    }
}

#[test]
fn build_chat_messages_assistant_with_reasoning_content() {
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                role: "assistant".to_string(),
                content: "Final answer".to_string(),
                reasoning_content: "Let me think about this...".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, genai::chat::ChatRole::Assistant);
}

#[test]
fn build_chat_messages_tool_with_name_and_id() {
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                role: "tool".to_string(),
                content: "{\"status\": \"ok\"}".to_string(),
                name: "browser_exec".to_string(),
                tool_call_id: "call_abc".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, genai::chat::ChatRole::Tool);
}

#[test]
fn build_chat_messages_assistant_with_tool_calls_and_reasoning() {
    let tool_calls_json = r#"[{"id": "call_xyz", "type": "function", "function": {"name": "browser_exec", "arguments": "{}"}}]"#;
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                role: "assistant".to_string(),
                content: "".to_string(),
                tool_calls: tool_calls_json.to_string(),
                reasoning_content: "I need to open a browser".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, genai::chat::ChatRole::Assistant);
}

#[test]
fn build_chat_messages_assistant_tool_calls_parse_invalid_json() {
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                role: "assistant".to_string(),
                content: "Some text".to_string(),
                tool_calls: "not valid json".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, genai::chat::ChatRole::Assistant);
}

#[test]
fn build_chat_messages_role_tool() {
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                role: "tool".to_string(),
                content: "{\"result\": \"ok\"}".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, genai::chat::ChatRole::Tool);
}

#[test]
fn build_chat_messages_role_empty_defaults_to_user() {
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                role: "".to_string(),
                content: "Hello".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, genai::chat::ChatRole::User);
}

#[test]
fn build_chat_messages_role_unknown_defaults_to_user() {
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                role: "tool_result".to_string(),
                content: "done".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, genai::chat::ChatRole::User);
}

#[test]
fn build_chat_messages_mixed_roles() {
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                role: "system".to_string(),
                content: "Be helpful".to_string(),
                ..Default::default()
            },
            backend::Message {
                role: "user".to_string(),
                content: "What is 2+2?".to_string(),
                ..Default::default()
            },
            backend::Message {
                role: "assistant".to_string(),
                content: "It's 4".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0].role, genai::chat::ChatRole::System);
    assert_eq!(messages[1].role, genai::chat::ChatRole::User);
    assert_eq!(messages[2].role, genai::chat::ChatRole::Assistant);
}
