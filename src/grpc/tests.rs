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
async fn health_returns_unavailable_without_server() {
    let manager = make_server_manager();
    let service = BackendServiceImpl::new(manager);

    let request = Request::new(backend::HealthMessage {});
    let result = service.health(request).await;

    // Without a loaded model, health check must return Status::unavailable
    // so LocalAI knows the backend is alive but the model is not ready yet.
    // Returning Ok(Reply) would make LocalAI think the backend is fully
    // ready and it would kill the process after 20s.
    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert!(status.message().contains("Model not loaded"));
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
    let req = build_chat_request(&opts);
    assert_eq!(req.frequency_penalty, Some(0.5));
}

#[test]
fn build_chat_request_zero_frequency_penalty_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        frequency_penalty: 0.0,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
    assert_eq!(req.frequency_penalty, None);
}

#[test]
fn build_chat_request_forwards_min_p() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        min_p: 0.1,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
    assert_eq!(req.min_p, Some(0.1));
}

#[test]
fn build_chat_request_zero_min_p_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        min_p: 0.0,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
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
    let req = build_chat_request(&opts);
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
    let req = build_chat_request(&opts);
    assert_eq!(req.temperature, None);
}

#[test]
fn build_chat_request_zero_top_p_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        top_p: 0.0,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
    assert_eq!(req.top_p, None);
}

#[test]
fn build_chat_request_zero_top_k_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        top_k: 0,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
    assert_eq!(req.top_k, None);
}

#[test]
fn build_chat_request_zero_penalty_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        presence_penalty: 0.0,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
    assert_eq!(req.presence_penalty, None);
}

#[test]
fn build_chat_request_forwards_seed() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        seed: 42,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
    assert_eq!(req.seed, Some(42));
}

#[test]
fn build_chat_request_zero_seed_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        seed: 0,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
    assert_eq!(req.seed, None);
}

#[test]
fn build_chat_request_forwards_stop_prompts() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        stop_prompts: vec!["STOP".to_string(), "END".to_string()],
        ..Default::default()
    };
    let req = build_chat_request(&opts);
    assert_eq!(req.stop, Some(vec!["STOP".to_string(), "END".to_string()]));
}

#[test]
fn build_chat_request_empty_stop_prompts_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        stop_prompts: vec![],
        ..Default::default()
    };
    let req = build_chat_request(&opts);
    assert_eq!(req.stop, None);
}

#[test]
fn build_chat_request_forwards_tokens() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        tokens: 512,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
    assert_eq!(req.max_tokens, Some(512));
}

#[test]
fn build_chat_request_zero_tokens_defaults_256() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        tokens: 0,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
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
    let req = build_chat_request(&opts);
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
    let req = build_chat_request(&opts);
    assert_eq!(req.presence_penalty, Some(0.4));
}

#[test]
fn build_chat_request_presence_penalty_zero_is_none() {
    let opts = backend::PredictOptions {
        presence_penalty: 0.0,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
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
    let req = build_chat_request(&opts);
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
    let req = build_chat_request(&opts);
    assert_eq!(req.presence_penalty, Some(-0.5));
}

#[test]
fn build_chat_request_negative_frequency_penalty() {
    let opts = backend::PredictOptions {
        frequency_penalty: -0.3,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
    assert_eq!(req.frequency_penalty, Some(-0.3));
}

#[test]
fn build_chat_request_both_negative_penalties() {
    let opts = backend::PredictOptions {
        presence_penalty: -0.5,
        frequency_penalty: -0.3,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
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
    let req = build_chat_request(&opts);
    assert_eq!(req.logprobs, Some(3));
}

#[test]
fn build_chat_request_zero_logprobs_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        logprobs: 0,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
    assert_eq!(req.logprobs, None);
}

#[test]
fn build_chat_request_forwards_top_logprobs() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        top_logprobs: 5,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
    assert_eq!(req.top_logprobs, Some(5));
}

#[test]
fn build_chat_request_zero_top_logprobs_is_none() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        top_logprobs: 0,
        ..Default::default()
    };
    let req = build_chat_request(&opts);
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
    let req = build_chat_request(&opts);
    assert_eq!(req.logprobs, Some(3));
    assert_eq!(req.top_logprobs, Some(5));
}
