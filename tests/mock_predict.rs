//! Non-streaming predict against a mock PolyStrata server.

use strata_localai_backend::backend;
use strata_localai_backend::backend::backend_server::Backend;
use strata_localai_backend::grpc::server::BackendServiceImpl;
use strata_localai_backend::server_manager::mock::MockServerGuard;
use strata_localai_backend::error::BridgeError;
use tonic::Request;

fn make_service(manager: strata_localai_backend::server_manager::ServerManager) -> BackendServiceImpl {
    BackendServiceImpl::new(manager)
}

/// Predict with mock engine returns the scripted response.
/// Skipped if Python or PolyStrata is unavailable.
#[tokio::test]
async fn predict_mock_returns_scripted_response() {
    let guard = match MockServerGuard::new_single("Hello from mock!").await {
        Ok(g) => g,
        Err(BridgeError::MockUnavailable(_)) => {
            eprintln!("SKIP: mock engine prerequisites not met");
            return;
        }
        Err(e) => panic!("unexpected error: {}", e),
    };
    let service = make_service(guard.manager);

    // Act: predict
    let result = service
        .predict(Request::new(backend::PredictOptions {
            prompt: "Test prompt".to_string(),
            ..Default::default()
        }))
        .await;

    // Assert: the response contains our scripted text
    assert!(result.is_ok(), "predict should succeed with mock server");
    let reply = result.unwrap().into_inner();
    let content = String::from_utf8(reply.message).unwrap();
    assert!(content.contains("Hello from mock!"),
        "response should contain scripted text, got: {}", content);
}

/// Predict with empty prompt uses server defaults.
#[tokio::test]
async fn predict_mock_empty_prompt_uses_default() {
    let guard = match MockServerGuard::new_single("default response").await {
        Ok(g) => g,
        Err(BridgeError::MockUnavailable(_)) => {
            eprintln!("SKIP: mock engine prerequisites not met");
            return;
        }
        Err(e) => panic!("unexpected error: {}", e),
    };
    let service = make_service(guard.manager);

    let result = service
        .predict(Request::new(backend::PredictOptions {
            prompt: "".to_string(),
            ..Default::default()
        }))
        .await;

    assert!(result.is_ok());
    let reply = result.unwrap().into_inner();
    assert!(!reply.message.is_empty());
}
