use strata_localai_backend::backend::backend_server::Backend;
use strata_localai_backend::grpc::server::BackendServiceImpl;
use strata_localai_backend::server_manager::ServerManager;
use strata_localai_backend::backend;
use tonic::Request;

fn make_service() -> BackendServiceImpl {
    BackendServiceImpl::new(ServerManager::new())
}

#[tokio::test]
async fn get_metrics_returns_zero_when_none() {
    let service = make_service();
    let result = service
        .get_metrics(Request::new(backend::MetricsRequest {}))
        .await;
    assert!(result.is_ok());
    let response = result.unwrap().into_inner();
    assert_eq!(response.slot_id, 0);
    assert_eq!(response.tokens_generated, 0);
    assert_eq!(response.prompt_tokens_processed, 0);
    assert_eq!(response.tokens_per_second, 0.0);
}

#[tokio::test]
async fn model_metadata_returns_response() {
    let service = make_service();
    let result = service
        .model_metadata(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            ..Default::default()
        }))
        .await;
    assert!(result.is_ok());
    let response = result.unwrap().into_inner();
    assert!(response.supports_thinking);
    assert!(response.tool_format.is_some());
    assert_eq!(response.media_marker, "<|image|>");
}

#[tokio::test]
async fn model_metadata_unknown_model_returns_defaults() {
    let service = make_service();
    let result = service
        .model_metadata(Request::new(backend::ModelOptions {
            model: "nonexistent-model".to_string(),
            ..Default::default()
        }))
        .await;
    assert!(result.is_ok());
    let response = result.unwrap().into_inner();
    assert!(response.supports_thinking);
    assert!(response.tool_format.is_some());
}
