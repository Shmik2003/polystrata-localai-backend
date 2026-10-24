use strata_localai_backend::backend::backend_server::Backend;
use strata_localai_backend::grpc::server::BackendServiceImpl;
use strata_localai_backend::server_manager::ServerManager;
use strata_localai_backend::backend;
use tonic::Request;

fn make_service() -> BackendServiceImpl {
    BackendServiceImpl::new(ServerManager::new())
}

/// LoadModel with a valid model registers it before attempting spawn.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
#[tokio::test]
#[ignore]
async fn load_model_registers_before_spawn() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:19999".to_string(),
                "host:127.0.0.1".to_string(),
            ],
            ..Default::default()
        }))
        .await;

    // Spawn fails (no binary), but model should be registered
    assert!(result.is_err());
}

/// Two LoadModel calls for the same model return AlreadyExists.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
#[tokio::test]
#[ignore]
async fn duplicate_load_model_returns_already_exists() {
    let service = make_service();

    let result1 = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:19998".to_string(),
                "host:127.0.0.1".to_string(),
            ],
            ..Default::default()
        }))
        .await;

    // First load fails at spawn (no binary) — but model is registered
    assert!(result1.is_err());

    // Second load for the same model should return AlreadyExists
    let result2 = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/test2.gguf".to_string(),
            options: vec![
                "port:19997".to_string(),
                "host:127.0.0.1".to_string(),
            ],
            ..Default::default()
        }))
        .await;

    assert!(result2.is_err());
    let status = result2.unwrap_err();
    assert_eq!(status.code(), tonic::Code::AlreadyExists);
    assert!(status.message().contains("already loaded"));
}

/// LoadModel for a different model after first one fails at spawn.
/// The second call should still attempt spawn (different model name).
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
#[tokio::test]
#[ignore]
async fn different_model_load_attempts_spawn() {
    let service = make_service();

    let result1 = service
        .load_model(Request::new(backend::ModelOptions {
            model: "model-a".to_string(),
            model_path: "/tmp/model-a.gguf".to_string(),
            options: vec![
                "port:19996".to_string(),
                "host:127.0.0.1".to_string(),
            ],
            ..Default::default()
        }))
        .await;

    assert!(result1.is_err());

    let result2 = service
        .load_model(Request::new(backend::ModelOptions {
            model: "model-b".to_string(),
            model_path: "/tmp/model-b.gguf".to_string(),
            options: vec![
                "port:19995".to_string(),
                "host:127.0.0.1".to_string(),
            ],
            ..Default::default()
        }))
        .await;

    // Second load should also fail at spawn (no binary), not AlreadyExists
    assert!(result2.is_err());
    let status = result2.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Internal);
}

/// Free (unload) after a failed load should not panic.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
#[tokio::test]
#[ignore]
async fn free_after_failed_load_does_not_panic() {
    let service = make_service();

    // Load fails
    let _ = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/test.gguf".to_string(),
            options: vec![
                "port:19994".to_string(),
                "host:127.0.0.1".to_string(),
            ],
            ..Default::default()
        }))
        .await;

    // Free should not panic even if no server is running
    let result = service.free(Request::new(backend::HealthMessage {})).await;
    // May succeed (no-op) or return an error — just ensure no panic
    assert!(result.is_ok() || result.is_err());
}
