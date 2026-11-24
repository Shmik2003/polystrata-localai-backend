use super::*;

use crate::grpc::BackendServiceImpl;

use tonic::Request;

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
