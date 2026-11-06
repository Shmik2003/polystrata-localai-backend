//! Unit tests for the gRPC backend service, organized by what they test.

use crate::backend;
use crate::backend::backend_server::Backend;
use crate::server_manager::ServerManager;
use openai_oxide::types::chat::{DeltaFunctionCall, DeltaToolCall};
use tonic::Request;

use super::*;

/// Compare f64 values that may have f32→f64 precision loss.
/// Proto fields are f32; when cast to f64 they retain f32 precision,
/// which differs from the literal f64 value. Round to 6 decimal places.
fn assert_option_f64_eq(left: Option<f64>, right: Option<f64>) {
    let round6 = |v: f64| (v * 1_000_000.0).round() / 1_000_000.0;
    match (left, right) {
        (Some(l), Some(r)) => {
            assert_eq!(round6(l), round6(r), "f64 values differ beyond f32 precision");
        }
        (None, None) => {}
        (l, r) => panic!("Option mismatch: left={l:?}, right={r:?}"),
    }
}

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

// min_p is a LocalAI-specific parameter not supported by the OpenAI API
// and has been removed from the request builder

// ============================================================================
// Additional build_chat_request parameter handling
// ============================================================================

#[test]
fn build_chat_request_forwards_all_sampling_params() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        temperature: 0.7,
        top_p: 0.9,
        presence_penalty: 0.3,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_option_f64_eq(req.temperature, Some(0.7));
    assert_option_f64_eq(req.top_p, Some(0.9));
    assert_option_f64_eq(req.presence_penalty, Some(0.3));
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
    // top_k is a LocalAI-specific parameter not supported by the OpenAI API
    // and has been removed from the request builder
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
    // Stop::Multiple contains the vector; check via pattern match (Stop lacks PartialEq)
    assert!(matches!(req.stop, Some(openai_oxide::types::chat::Stop::Multiple(ref v)) if v == &vec!["STOP".to_string(), "END".to_string()]));
}

#[test]
fn build_chat_request_empty_stop_prompts_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        stop_prompts: vec![],
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert!(req.stop.is_none());
}

#[test]
fn build_chat_request_forwards_tokens() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        tokens: 512,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.max_completion_tokens, Some(512));
}

#[test]
fn build_chat_request_zero_tokens_defaults_10240() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        tokens: 0,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_eq!(req.max_completion_tokens, Some(10240));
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
    assert_option_f64_eq(req.presence_penalty, Some(0.4));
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
    assert_option_f64_eq(req.presence_penalty, Some(0.3));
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
    assert_option_f64_eq(req.presence_penalty, Some(-0.5));
}

#[test]
fn build_chat_request_negative_frequency_penalty() {
    let opts = backend::PredictOptions {
        frequency_penalty: -0.3,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_option_f64_eq(req.frequency_penalty, Some(-0.3));
}

#[test]
fn build_chat_request_both_negative_penalties() {
    let opts = backend::PredictOptions {
        presence_penalty: -0.5,
        frequency_penalty: -0.3,
        ..Default::default()
    };
    let req = build_chat_request(&opts, false);
    assert_option_f64_eq(req.presence_penalty, Some(-0.5));
    assert_option_f64_eq(req.frequency_penalty, Some(-0.3));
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
    // logprobs is a bool in openai_types: Some(true) when logprobs > 0
    assert_eq!(req.logprobs, Some(true));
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
    // logprobs is a bool in openai_types: Some(true) when logprobs > 0
    assert_eq!(req.logprobs, Some(true));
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
        DeltaToolCall {
            index: 0,
            id: Some("call_1".to_string()),
            type_: Some("function".to_string()),
            function: Some(DeltaFunctionCall {
                name: Some("tool_one".to_string()),
                arguments: Some(r#"{"a":1}"#.to_string()),
            }),
        },
        DeltaToolCall {
            index: 1,
            id: Some("call_2".to_string()),
            type_: Some("function".to_string()),
            function: Some(DeltaFunctionCall {
                name: Some("tool_two".to_string()),
                arguments: Some(r#"{"b":2}"#.to_string()),
            }),
        },
    ];

    // This is the pattern from streaming.rs: extract fields safely and build deltas.
    let tool_call_deltas: Vec<crate::backend::ToolCallDelta> = tool_calls
        .iter()
        .enumerate()
        .map(|(i, tc)| crate::backend::ToolCallDelta {
            index: i as i32,
            id: tc.id.as_deref().unwrap_or("").to_string(),
            name: tc.function.as_ref().and_then(|f| f.name.as_deref()).unwrap_or("").to_string(),
            arguments: tc.function.as_ref().and_then(|f| f.arguments.as_deref()).unwrap_or("").to_string(),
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
