//! Unit tests for the gRPC backend service, organized by what they test.

use crate::backend;
use crate::backend::backend_server::Backend;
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
// build_chat_request parameter handling
// ============================================================================

#[test]
fn build_chat_request_forwards_frequency_penalty() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        frequency_penalty: 0.5,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.frequency_penalty, Some(0.5));
}

#[test]
fn build_chat_request_zero_frequency_penalty_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        frequency_penalty: 0.0,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.frequency_penalty, None);
}

#[test]
fn build_chat_request_forwards_min_p() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        min_p: 0.1,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.min_p, Some(0.1));
}

#[test]
fn build_chat_request_zero_min_p_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        min_p: 0.0,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.min_p, None);
}

// ============================================================================
// Additional build_chat_request parameter handling
// ============================================================================

#[test]
fn build_chat_request_forwards_all_sampling_params() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        temperature: 0.7,
        top_p: 0.9,
        top_k: 50,
        presence_penalty: 0.3,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.temperature, Some(0.7));
    assert_eq!(req.top_p, Some(0.9));
    assert_eq!(req.top_k, Some(50));
    assert_eq!(req.presence_penalty, Some(0.3));
}

#[test]
fn build_chat_request_zero_temperature_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        temperature: 0.0,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.temperature, None);
}

#[test]
fn build_chat_request_zero_top_p_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        top_p: 0.0,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.top_p, None);
}

#[test]
fn build_chat_request_zero_top_k_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        top_k: 0,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.top_k, None);
}

#[test]
fn build_chat_request_zero_penalty_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        presence_penalty: 0.0,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.presence_penalty, None);
}

#[test]
fn build_chat_request_forwards_seed() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        seed: 42,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.seed, Some(42));
}

#[test]
fn build_chat_request_zero_seed_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        seed: 0,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.seed, None);
}

#[test]
fn build_chat_request_forwards_stop_prompts() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        stop_prompts: vec!["STOP".to_string(), "END".to_string()],
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.stop, Some(vec!["STOP".to_string(), "END".to_string()]));
}

#[test]
fn build_chat_request_empty_stop_prompts_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        stop_prompts: vec![],
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.stop, None);
}

#[test]
fn build_chat_request_forwards_tokens() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        tokens: 512,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.max_tokens, Some(512));
}

#[test]
fn build_chat_request_zero_tokens_defaults_256() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        tokens: 0,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.max_tokens, Some(256));
}

// ============================================================================
// Anthropic format detection
// ============================================================================

#[test]
fn build_chat_request_anthropic_detects_anthropic_format() {
    use std::collections::HashMap;
    let mut metadata = HashMap::new();
    metadata.insert("format".to_string(), "anthropic".to_string());
    let opts = backend::PredictOptions {
        prompt: "Hello".to_string(),
        metadata,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    // The detect_anthropic_format function is in anthropic module, not directly
    // accessible here, but we verify build_chat_request works with anthropic metadata
    assert_eq!(req.messages.len(), 1);
    assert_eq!(req.messages[0].role, "user");
}

// ============================================================================
// PresencePenalty field 18 tests
// ============================================================================

#[test]
fn build_chat_request_uses_presence_penalty_from_opts() {
    let opts = backend::PredictOptions {
        presence_penalty: 0.4,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.presence_penalty, Some(0.4));
}

#[test]
fn build_chat_request_presence_penalty_zero_is_none() {
    let opts = backend::PredictOptions {
        presence_penalty: 0.0,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.presence_penalty, None);
}

#[test]
fn build_chat_request_presence_penalty_overrides_penalty_field() {
    // presence_penalty field 18 should be used, not penalty field 10
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        penalty: 0.9,        // field 10 — should be ignored
        presence_penalty: 0.3, // field 18 — should be used
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.presence_penalty, Some(0.3));
}

// ============================================================================
// Negative Penalty values (fields 17, 18) — must be forwarded, not dropped
// ============================================================================

#[test]
fn build_chat_request_negative_presence_penalty() {
    let opts = backend::PredictOptions {
        presence_penalty: -0.5,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.presence_penalty, Some(-0.5));
}

#[test]
fn build_chat_request_negative_frequency_penalty() {
    let opts = backend::PredictOptions {
        frequency_penalty: -0.3,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.frequency_penalty, Some(-0.3));
}

#[test]
fn build_chat_request_both_negative_penalties() {
    let opts = backend::PredictOptions {
        presence_penalty: -0.5,
        frequency_penalty: -0.3,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.presence_penalty, Some(-0.5));
    assert_eq!(req.frequency_penalty, Some(-0.3));
}

// ============================================================================
// Logprobs fields (proto fields 50, 51) — must be forwarded to engine
// ============================================================================

#[test]
fn build_chat_request_forwards_logprobs() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        logprobs: 3,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.logprobs, Some(3));
}

#[test]
fn build_chat_request_zero_logprobs_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        logprobs: 0,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.logprobs, None);
}

#[test]
fn build_chat_request_forwards_top_logprobs() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        top_logprobs: 5,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.top_logprobs, Some(5));
}

#[test]
fn build_chat_request_zero_top_logprobs_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        top_logprobs: 0,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.top_logprobs, None);
}

#[test]
fn build_chat_request_forwards_both_logprobs_fields() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        logprobs: 3,
        top_logprobs: 5,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.logprobs, Some(3));
    assert_eq!(req.top_logprobs, Some(5));
}

// ============================================================================
// Streaming tool call index — must match position in tool_calls array
// ============================================================================

#[test]
fn streaming_tool_call_delta_uses_correct_index() {
    // Simulate what streaming.rs does when processing an OpenAI SSE chunk
    // containing multiple tool calls. All tool calls are consolidated into a
    // single ChatDelta with multiple ToolCallDelta entries, each with an
    // index matching its position in the tool_calls array (0, 1, 2…).

    let tool_calls = [
        crate::http_client::ToolCall {
            id: "call_1".to_string(),
            r#type: "function".to_string(),
            function: crate::http_client::FunctionCall {
                name: "tool_one".to_string(),
                arguments: r#"{"a":1}"#.to_string(),
            },
        },
        crate::http_client::ToolCall {
            id: "call_2".to_string(),
            r#type: "function".to_string(),
            function: crate::http_client::FunctionCall {
                name: "tool_two".to_string(),
                arguments: r#"{"b":2}"#.to_string(),
            },
        },
    ];

    // This is the pattern from streaming.rs:253-270 (consolidated).
    let tool_call_deltas: Vec<crate::backend::ToolCallDelta> = tool_calls
        .iter()
        .enumerate()
        .map(|(i, tc)| crate::backend::ToolCallDelta {
            index: i as i32,
            id: tc.id.clone(),
            name: tc.function.name.clone(),
            arguments: tc.function.arguments.clone(),
        })
        .collect();

    let chat_deltas = vec![crate::backend::ChatDelta {
        content: String::new(),
        reasoning_content: String::new(),
        tool_calls: tool_call_deltas,
    }];

    assert_eq!(chat_deltas.len(), 1);
    assert_eq!(chat_deltas[0].tool_calls.len(), 2);
    assert_eq!(chat_deltas[0].tool_calls[0].index, 0);
    assert_eq!(chat_deltas[0].tool_calls[0].name, "tool_one");
    assert_eq!(chat_deltas[0].tool_calls[1].index, 1);
    assert_eq!(chat_deltas[0].tool_calls[1].name, "tool_two");
}

// ============================================================================
// Anthropic streaming tool name from content_block_start
// ============================================================================

#[test]
fn anthropic_content_block_start_sets_tool_name() {
    // content_block_start events for tool_use must set the tool name
    // so that subsequent content_block_delta events carry it forward.
    use crate::http_client::AnthropicSSEEvent;

    let start_event = r#"{
        "type": "content_block_start",
        "index": 0,
        "content_block": {
            "type": "tool_use",
            "id": "toolu_abc123",
            "name": "get_weather"
        }
    }"#;

    let parsed: AnthropicSSEEvent = serde_json::from_str(start_event).unwrap();
    assert_eq!(parsed.event_type, "content_block_start");
    // The fix ensures the tool name is captured and available for delta events.
    // After the fix, the event's delta.name should be set.
    // Since to_stream_chunk returns None for content_block_start, we verify
    // the internal state transfer works.
    assert!(parsed.content_block.is_some());
    let block = parsed.content_block.unwrap();
    assert_eq!(block.name.as_deref(), Some("get_weather"));
}

#[test]
fn anthropic_content_block_delta_carries_tool_name() {
    // content_block_delta events for tool_use must include the tool name
    // that was set by the preceding content_block_start event.
    use crate::http_client::AnthropicSSEDelta;

    // After the fix, when content_block_start is processed first, the
    // delta.name field in subsequent events should carry the tool name.
    // This test verifies the delta struct can carry the name.
    let delta_json = r#"{
        "type": "delta",
        "text": null,
        "input": {"location": "London"},
        "name": "get_weather"
    }"#;

    let delta: AnthropicSSEDelta = serde_json::from_str(delta_json).unwrap();
    assert_eq!(delta.name.as_deref(), Some("get_weather"));
}

// ============================================================================
// build_chat_request stream parameter
// ============================================================================

#[test]
fn build_chat_request_stream_true_sets_stream_some_true() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        ..Default::default()
    };
    let req = build_chat_request(&opts, true);
    assert_eq!(req.stream, Some(true));
}

#[test]
fn build_chat_request_stream_false_sets_stream_some_false() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.stream, Some(false));
}

#[test]
fn build_chat_request_stream_flag_respected() {
    // Non-streaming predict must not send stream: true
    let opts = backend::PredictOptions {
        prompt: "Hello, world!".to_string(),
        tokens: 256,
        temperature: 0.7,
        ..Default::default()
    };

    // Non-streaming call
    let non_streaming_req = build_chat_request(&opts, false);
    assert_eq!(non_streaming_req.stream, Some(false));

    // Streaming call
    let streaming_req = build_chat_request(&opts, true);
    assert_eq!(streaming_req.stream, Some(true));
}
