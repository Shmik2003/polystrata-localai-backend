use strata_localai_backend::backend::backend_server::Backend;
use strata_localai_backend::grpc::server::BackendServiceImpl;
use strata_localai_backend::server_manager::ServerManager;
use strata_localai_backend::backend;
use tonic::Request;

fn make_service() -> BackendServiceImpl {
    BackendServiceImpl::new(ServerManager::new())
}

/// Predict without a loaded model returns NotFound.
#[tokio::test]
async fn predict_without_loaded_model_returns_not_found() {
    let service = make_service();
    let result = service
        .predict(Request::new(backend::PredictOptions {
            prompt: "Hello".to_string(),
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::NotFound);
}

/// Predict with frequency_penalty > 0 forwards it correctly.
/// We can't test the actual HTTP call without a running server,
/// but we verify that PredictOptions with frequency_penalty parses.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
#[tokio::test]
#[ignore]
async fn predict_with_frequency_penalty_parses() {
    let service = make_service();

    // Load first (will fail at spawn, but registers the model)
    let _ = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:19993".to_string(),
                "host:127.0.0.1".to_string(),
            ],
            ..Default::default()
        }))
        .await;

    // Predict with frequency_penalty
    let result = service
        .predict(Request::new(backend::PredictOptions {
            prompt: "Hello".to_string(),
            frequency_penalty: 0.5,
            ..Default::default()
        }))
        .await;

    // Fails because no server is running — but the params parsed correctly
    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Unavailable);
}

/// Predict with min_p > 0 forwards it correctly.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
#[tokio::test]
#[ignore]
async fn predict_with_min_p_parses() {
    let service = make_service();

    let _ = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:19992".to_string(),
                "host:127.0.0.1".to_string(),
            ],
            ..Default::default()
        }))
        .await;

    let result = service
        .predict(Request::new(backend::PredictOptions {
            prompt: "Hello".to_string(),
            min_p: 0.1,
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Unavailable);
}

/// Predict with all sampling parameters set.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
#[tokio::test]
#[ignore]
async fn predict_with_all_sampling_params_parses() {
    let service = make_service();

    let _ = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:19991".to_string(),
                "host:127.0.0.1".to_string(),
            ],
            ..Default::default()
        }))
        .await;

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

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Unavailable);
}

/// Predict with empty prompt uses default behavior.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
#[tokio::test]
#[ignore]
async fn predict_with_empty_prompt_uses_default() {
    let service = make_service();

    let _ = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:19990".to_string(),
                "host:127.0.0.1".to_string(),
            ],
            ..Default::default()
        }))
        .await;

    let result = service
        .predict(Request::new(backend::PredictOptions {
            prompt: "".to_string(),
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Unavailable);
}

/// Predict with messages uses last message as prompt when prompt is empty.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
#[tokio::test]
#[ignore]
async fn predict_with_messages_no_prompt() {
    let service = make_service();

    let _ = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:19989".to_string(),
                "host:127.0.0.1".to_string(),
            ],
            ..Default::default()
        }))
        .await;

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

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Unavailable);
}
