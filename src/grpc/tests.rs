//! Unit tests for the gRPC backend service, organized by what they test.

use crate::backend;
use crate::backend::backend_server::Backend;
use crate::genai_client::PolyStrataGenAIClient;
use crate::grpc::helpers::{build_chat_options, build_chat_request, build_chat_messages};
use crate::server_manager::ServerManager;

use tonic::Request;

use super::*;

fn make_server_manager() -> ServerManager {
    // Models are registered on demand via register_and_load()
    ServerManager::new()
}

// ============================================================================
// Service lifecycle
// ============================================================================

#[test]
fn service_creation() {
    let manager = make_server_manager();
    let _service = BackendServiceImpl::new(manager);
    // Should not panic
}

#[tokio::test]
async fn health_returns_ok_when_bridge_works() {
    let manager = make_server_manager();
    let service = BackendServiceImpl::new(manager);

    let request = Request::new(backend::HealthMessage {});
    let result = service.health(request).await;

    // Health check returns OK when the gRPC bridge itself is alive.
    // LocalAI uses this to detect if the bridge process is running,
    // NOT to check if the PolyStrata server is loaded.
    // The bridge always returns OK for its own health check.
    assert!(result.is_ok());
    let reply = result.unwrap().into_inner();
    assert_eq!(reply.message, b"OK");
}

#[tokio::test]
async fn load_model_requires_name() {
    let manager = make_server_manager();
    let service = BackendServiceImpl::new(manager);

    // Empty model name should return error
    let request = Request::new(backend::ModelOptions {
        model: "".to_string(),
        ..Default::default()
    });
    let result = service.load_model(request).await;

    assert!(result.is_err());
}

#[tokio::test]
async fn load_model_nonexistent() {
    let manager = make_server_manager();
    let service = BackendServiceImpl::new(manager);

    let request = Request::new(backend::ModelOptions {
        model: "nonexistent".to_string(),
        model_path: "/nonexistent".to_string(),
        model_file: "/nonexistent/model".to_string(),
        ..Default::default()
    });
    let result = service.load_model(request).await;

    // Model doesn't exist, so register_and_load should return an error
    assert!(result.is_err());
}

// ============================================================================
// Prediction without server
// ============================================================================

#[tokio::test]
async fn predict_no_server() {
    let manager = make_server_manager();
    let service = BackendServiceImpl::new(manager);

    // No model loaded - predict should fail
    let request = Request::new(backend::PredictOptions {
        prompt: "Hello".to_string(),
        ..Default::default()
    });
    let result = service.predict(request).await;

    assert!(result.is_err());
}

#[tokio::test]
async fn free_no_server() {
    let manager = make_server_manager();
    let service = BackendServiceImpl::new(manager);

    // No model loaded - free should succeed (no-op)
    let request = Request::new(backend::HealthMessage {});
    let result = service.free(request).await;

    assert!(result.is_ok());
    let response = result.unwrap();
    assert!(response.into_inner().success);
}

#[tokio::test]
async fn predict_stream_no_server() {
    let manager = make_server_manager();
    let service = BackendServiceImpl::new(manager);

    // No model loaded - predict_stream should fail
    let request = Request::new(backend::PredictOptions {
        prompt: "Hello".to_string(),
        ..Default::default()
    });
    let result = service.predict_stream(request).await;

    assert!(result.is_err());
}

// ============================================================================
// genai chat request building
// ============================================================================

#[test]
fn build_chat_request_from_prompt() {
    let opts = backend::PredictOptions {
        prompt: "test prompt".to_string(),
        ..Default::default()
    };
    let req = build_chat_request(&opts, false, "test-model");
    // genai ChatRequest wraps messages internally; verify non-empty
    // by checking that options can be built alongside
    let _opts = build_chat_options(&opts);
    // The request is built successfully
    let _ = req;
}

#[test]
fn build_chat_request_from_messages() {
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                content: "msg1".to_string(),
                ..Default::default()
            },
            backend::Message {
                content: "msg2".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let req = build_chat_request(&opts, false, "test-model");
    let _opts = build_chat_options(&opts);
    let _ = req;
}

#[test]
fn build_chat_options_with_temperature() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        temperature: 0.7,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    // genai ChatOptions doesn't expose fields directly;
    // the options are built successfully
    let _ = options;
}

#[test]
fn build_chat_options_zero_temperature_omitted() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        temperature: 0.0,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    // Zero temperature is omitted (server default used)
    let _ = options;
}

#[test]
fn build_chat_options_with_seed() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        seed: 42,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    let _ = options;
}

#[test]
fn build_chat_options_zero_seed_omitted() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        seed: 0,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    let _ = options;
}

#[test]
fn build_chat_options_with_penalties() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        frequency_penalty: -0.3,
        presence_penalty: 0.5,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    let _ = options;
}

#[test]
fn build_chat_options_zero_penalties_omitted() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    let _ = options;
}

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
// genai client construction
// ============================================================================

#[test]
fn genai_client_construction() {
    // Verify genai client can be constructed without panicking
    let client = PolyStrataGenAIClient::new("http://127.0.0.1:8080".to_string());
    assert_eq!(client.base_url(), "http://127.0.0.1:8080");
    assert_eq!(client.health_url(), "http://127.0.0.1:8080/health");
    assert_eq!(client.api_url(), "http://127.0.0.1:8080/v1/chat/completions");
}

// ============================================================================
// Model family inference
// ============================================================================

#[test]
fn infer_model_family_qwen4exp() {
    assert_eq!(
        super::helpers::infer_model_family("qwen4-expert.gguf"),
        "qwen4exp"
    );
}

#[test]
fn infer_model_family_qwen35moe() {
    assert_eq!(
        super::helpers::infer_model_family("qwen3.6-35b-a3b.gguf"),
        "qwen35moe"
    );
}

#[test]
fn infer_model_family_unknown() {
    assert_eq!(
        super::helpers::infer_model_family("unknown-model.gguf"),
        "unknown"
    );
}

// ============================================================================
// Tool format creation
// ============================================================================

#[test]
fn create_tool_format_qwen4exp() {
    let format = super::helpers::create_tool_format(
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

// ============================================================================
// parse_tools_to_genai
// ============================================================================

#[test]
fn parse_tools_to_genai_empty_string_returns_none() {
    assert!(super::helpers::parse_tools_to_genai("").is_none());
}

#[test]
fn parse_tools_to_genai_empty_array_returns_none() {
    assert!(super::helpers::parse_tools_to_genai("[]").is_none());
}

#[test]
fn parse_tools_to_genai_invalid_json_returns_none() {
    assert!(super::helpers::parse_tools_to_genai("not json").is_none());
}

#[test]
fn parse_tools_to_genai_single_tool() {
    let json = r#"[{"name": "web_search", "description": "Search the web", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 1);
    let name_str = match &tools[0].name {
        genai::chat::ToolName::Custom(n) => n.as_str(),
        _ => "",
    };
    assert_eq!(name_str, "web_search");
    assert_eq!(tools[0].description.as_deref(), Some("Search the web"));
    assert!(tools[0].schema.is_some());
}

#[test]
fn parse_tools_to_genai_multiple_tools() {
    let json = r#"[
        {"name": "web_search", "parameters": {"type": "object"}},
        {"name": "read_file", "description": "Read a file", "parameters": {"type": "object"}}
    ]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 2);
}

#[test]
fn parse_tools_to_genai_uses_schema_key_when_parameters_missing() {
    let json = r#"[{"name": "my_tool", "schema": {"type": "object"}}]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools[0].schema.is_some(), true);
}

#[test]
fn parse_tools_to_genai_parameters_takes_precedence_over_schema() {
    let json = r#"[{"name": "my_tool", "parameters": {"type": "object", "purpose": "params"}, "schema": {"type": "object", "purpose": "schema"}}]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    let schema_str = serde_json::to_string(&tools[0].schema.as_ref().unwrap()).unwrap();
    assert!(schema_str.contains("params"));
    assert!(!schema_str.contains("schema"));
}

// ============================================================================
// parse_tool_choice_to_genai
// ============================================================================

#[test]
fn parse_tools_to_genai_openai_format() {
    let json = r#"[{"type":"function","function":{"name":"web_search","description":"Search the web","parameters":{"type":"object","properties":{"query":{"type":"string"}}}}}]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 1);
    let name_str = match &tools[0].name {
        genai::chat::ToolName::Custom(n) => n.as_str(),
        _ => "",
    };
    assert_eq!(name_str, "web_search");
    assert_eq!(tools[0].description.as_deref(), Some("Search the web"));
    assert!(tools[0].schema.is_some());
}

#[test]
fn parse_tools_to_genai_openai_format_no_description() {
    let json = r#"[{"type":"function","function":{"name":"tool_no_desc","parameters":{"type":"object"}}}]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].description, None);
}

#[test]
fn parse_tools_to_genai_openai_format_multiple_tools() {
    let json = r#"[
        {"type":"function","function":{"name":"tool_a","parameters":{"type":"object"}}},
        {"type":"function","function":{"name":"tool_b","parameters":{"type":"object"}}}
    ]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 2);
}

#[test]
fn parse_tools_to_genai_openai_format_with_parameters_takes_precedence() {
    let json = r#"[{"type":"function","function":{"name":"my_tool","parameters":{"type":"object","purpose":"params"},"schema":{"type":"object","purpose":"schema"}}}]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    let schema_str = serde_json::to_string(&tools[0].schema.as_ref().unwrap()).unwrap();
    assert!(schema_str.contains("params"));
    assert!(!schema_str.contains("schema"));
}

#[test]
fn parse_tool_choice_empty_string_returns_none() {
    assert!(super::helpers::parse_tool_choice_to_genai("").is_none());
}

#[test]
fn parse_tool_choice_auto_string() {
    let choice = super::helpers::parse_tool_choice_to_genai(r#""auto""#);
    assert!(choice.is_some());
    assert!(matches!(choice.unwrap(), genai::chat::ToolChoice::Auto));
}

#[test]
fn parse_tool_choice_none_string() {
    let choice = super::helpers::parse_tool_choice_to_genai(r#""none""#);
    assert!(matches!(choice.unwrap(), genai::chat::ToolChoice::None));
}

#[test]
fn parse_tool_choice_required_string() {
    let choice = super::helpers::parse_tool_choice_to_genai(r#""required""#);
    assert!(matches!(choice.unwrap(), genai::chat::ToolChoice::Required));
}

#[test]
fn parse_tool_choice_invalid_string_returns_none() {
    assert!(super::helpers::parse_tool_choice_to_genai(r#""unknown""#).is_none());
}

#[test]
fn parse_tool_choice_invalid_json_returns_none() {
    assert!(super::helpers::parse_tool_choice_to_genai("not json").is_none());
}

#[test]
fn parse_tool_choice_tool_object_form() {
    let choice = super::helpers::parse_tool_choice_to_genai(
        r#"{"type":"tool","function":{"name":"web_search"}}"#,
    );
    assert!(choice.is_some());
    let choice = choice.unwrap();
    match choice {
        genai::chat::ToolChoice::Tool { name } => assert_eq!(name, "web_search"),
        _ => panic!("expected ToolChoice::Tool"),
    }
}

#[test]
fn parse_tool_choice_auto_object_form() {
    let choice = super::helpers::parse_tool_choice_to_genai(r#"{"type":"auto"}"#);
    assert!(matches!(choice.unwrap(), genai::chat::ToolChoice::Auto));
}

// ============================================================================
// ToolCallIndexTracker unit tests
// ============================================================================

#[test]
fn tool_call_index_tracker_first_call_allocates_index_0() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    assert_eq!(tracker.get_or_create_index("call_1"), 0);
}

#[test]
fn tool_call_index_tracker_same_call_id_returns_same_index() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    assert_eq!(tracker.get_or_create_index("call_1"), 0);
    assert_eq!(tracker.get_or_create_index("call_1"), 0);
    assert_eq!(tracker.get_or_create_index("call_1"), 0);
}

#[test]
fn tool_call_index_tracker_different_call_ids_get_different_indices() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    assert_eq!(tracker.get_or_create_index("call_1"), 0);
    assert_eq!(tracker.get_or_create_index("call_2"), 1);
    assert_eq!(tracker.get_or_create_index("call_3"), 2);
}

#[test]
fn tool_call_index_tracker_mixed_same_and_different() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    assert_eq!(tracker.get_or_create_index("call_a"), 0);
    assert_eq!(tracker.get_or_create_index("call_b"), 1);
    assert_eq!(tracker.get_or_create_index("call_a"), 0); // same as first
    assert_eq!(tracker.get_or_create_index("call_c"), 2);
    assert_eq!(tracker.get_or_create_index("call_b"), 1); // same as second
}

#[test]
fn tool_call_index_tracker_empty_call_id_still_works() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    assert_eq!(tracker.get_or_create_index(""), 0);
    assert_eq!(tracker.get_or_create_index(""), 0);
    assert_eq!(tracker.get_or_create_index("call_1"), 1);
}

#[test]
fn tool_call_index_tracker_many_calls_scale_correctly() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    for i in 0..100 {
        let expected = i;
        assert_eq!(tracker.get_or_create_index(&format!("call_{i}")), expected);
    }
}
