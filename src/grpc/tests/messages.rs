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

// ============================================================================
// Tool call arguments double-escaping bug fix
// ============================================================================

#[test]
fn build_chat_messages_tool_calls_arguments_not_double_escaped() {
    // Simulates what LocalAI sends: arguments is a JSON-encoded string
    let tool_calls_json = r#"[{
        "id": "call_0_d24",
        "type": "function",
        "function": {
            "name": "tool_describe",
            "arguments": "{\"names\":[\"mcp__ekko_studio_interaction__ekko_studio_list_session_tasks\",\"mcp__ekko_studio_interaction__ekko_studio_update_session_tasks\"]}"
        }
    }]"#;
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

    // Verify the tool call arguments are NOT double-escaped:
    // After fix, fn_arguments should be parsed as a JSON Object (not wrapped in Value::String).
    let parts = messages[0].content.parts();
    assert_eq!(parts.len(), 1);
    match &parts[0] {
        genai::chat::ContentPart::ToolCall(tc) => {
            assert_eq!(tc.call_id, "call_0_d24");
            assert_eq!(tc.fn_name, "tool_describe");
            if let serde_json::Value::Object(obj) = &tc.fn_arguments {
                assert!(obj.contains_key("names"), "Arguments should contain 'names' key");
                if let Some(names) = obj.get("names") {
                    if let serde_json::Value::Array(arr) = names {
                        assert_eq!(arr.len(), 2);
                        assert_eq!(arr[0].as_str().unwrap(), "mcp__ekko_studio_interaction__ekko_studio_list_session_tasks");
                    } else {
                        panic!("Expected 'names' to be an array, got {:?}", names);
                    }
                } else {
                    panic!("Expected 'names' key in arguments object");
                }
            } else {
                panic!(
                    "Expected fn_arguments to be Value::Object (parsed JSON), got {:?}. Double-escaping bug!",
                    tc.fn_arguments
                );
            }
        }
        other => panic!("Expected ToolCall part, got {:?}", other),
    }
}

// ============================================================================
// Edge case tests for tool call arguments handling
// ============================================================================

#[test]
fn build_chat_messages_tool_calls_empty_arguments() {
    let tool_calls_json = r#"[{
        "id": "call_1",
        "type": "function",
        "function": {
            "name": "echo",
            "arguments": ""
        }
    }]"#;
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
}

#[test]
fn build_chat_messages_tool_calls_non_json_arguments() {
    let tool_calls_json = r#"[{
        "id": "call_2",
        "type": "function",
        "function": {
            "name": "echo",
            "arguments": "just a plain string"
        }
    }]"#;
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
}

#[test]
fn build_chat_messages_tool_calls_nested_json_arguments() {
    let tool_calls_json = r#"[{
        "id": "call_3",
        "type": "function",
        "function": {
            "name": "complex_tool",
            "arguments": "{\"revision\":1,\"changes\":[{\"title\":\"test\",\"summary\":\"summary text\",\"status\":\"open\"}]}"
        }
    }]"#;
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
}
