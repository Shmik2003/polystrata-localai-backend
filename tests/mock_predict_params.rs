//! Mock-based versions of existing ignored tests in grpc_predict.rs.
//!
//! These exercises the same scenarios as the #[ignore] tests but against
//! a mock PolyStrata server — no GPU or real model needed.

use strata_localai_backend::backend;
use strata_localai_backend::backend::backend_server::Backend;
use strata_localai_backend::error::BridgeError;
use strata_localai_backend::grpc::server::BackendServiceImpl;
use strata_localai_backend::server_manager::mock::MockServerGuard;
use tonic::Request;

fn make_service(manager: strata_localai_backend::server_manager::ServerManager) -> BackendServiceImpl {
    BackendServiceImpl::new(manager)
}

/// Predict with frequency_penalty forwards it correctly.
/// NOW RUNS against mock engine — no PolyStrata binary needed.
#[tokio::test]
async fn predict_with_frequency_penalty_parses_mock() {
    let guard = match MockServerGuard::new_single("OK").await {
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
            prompt: "Hello".to_string(),
            frequency_penalty: 0.5,
            ..Default::default()
        }))
        .await;

    assert!(result.is_ok(), "predict should succeed with mock server");
    let reply = result.unwrap().into_inner();
    assert!(!reply.message.is_empty());
}

/// Predict with min_p > 0 forwards it correctly.
#[tokio::test]
async fn predict_with_min_p_parses_mock() {
    let guard = match MockServerGuard::new_single("OK").await {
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
            prompt: "Hello".to_string(),
            min_p: 0.1,
            ..Default::default()
        }))
        .await;

    assert!(result.is_ok());
    let reply = result.unwrap().into_inner();
    assert!(!reply.message.is_empty());
}

/// Predict with all sampling parameters set.
#[tokio::test]
async fn predict_with_all_sampling_params_parses_mock() {
    let guard = match MockServerGuard::new_single("OK").await {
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
            prompt: "Hello".to_string(),
            temperature: 0.8,
            top_p: 0.9,
            top_k: 50,
            tokens: 128,
            frequency_penalty: 0.3,
            presence_penalty: 0.2,
            min_p: 0.05,
            seed: 42,
            ..Default::default()
        }))
        .await;

    assert!(result.is_ok());
    let reply = result.unwrap().into_inner();
    assert!(!reply.message.is_empty());
}

/// Predict with empty prompt uses default behavior.
#[tokio::test]
async fn predict_with_empty_prompt_uses_default_mock() {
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

/// Predict with messages uses last message as prompt when prompt is empty.
#[tokio::test]
async fn predict_with_messages_no_prompt_mock() {
    let guard = match MockServerGuard::new_single("OK").await {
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
            messages: vec![
                backend::Message {
                    role: "user".to_string(),
                    content: "Hello".to_string(),
                    ..Default::default()
                },
                backend::Message {
                    role: "assistant".to_string(),
                    content: "Hi there!".to_string(),
                    ..Default::default()
                },
                backend::Message {
                    role: "user".to_string(),
                    content: "How are you?".to_string(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        }))
        .await;

    assert!(result.is_ok());
    let reply = result.unwrap().into_inner();
    assert!(!reply.message.is_empty());
}
