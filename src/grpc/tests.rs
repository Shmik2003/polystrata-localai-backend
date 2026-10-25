//! Unit tests for the gRPC backend service, organized by what they test.

use crate::backend::backend_server::Backend;
use crate::backend;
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
async fn health_returns_ok() {
    let manager = make_server_manager();
    let service = BackendServiceImpl::new(manager);

    let request = Request::new(backend::HealthMessage {});
    let result = service.health(request).await;

    assert!(result.is_ok());
    let response = result.unwrap();
    assert_eq!(response.into_inner().message, b"ok");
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
        model_path: "/nonexistent/path".to_string(),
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
