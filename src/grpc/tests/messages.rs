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
