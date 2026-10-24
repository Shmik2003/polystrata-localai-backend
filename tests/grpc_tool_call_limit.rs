use strata_localai_backend::backend::backend_server::Backend;
use strata_localai_backend::grpc::server::BackendServiceImpl;
use strata_localai_backend::model_registry;
use strata_localai_backend::server_manager::ServerManager;
use strata_localai_backend::backend;
use tonic::Request;
use std::sync::Arc;

fn make_service() -> BackendServiceImpl {
    // Models are registered on demand via register_and_load()
    let registry =
        Arc::new(model_registry::ModelRegistry::new(std::env::temp_dir().to_str().unwrap()));
    BackendServiceImpl::new(ServerManager::new(), registry)
}

fn make_tools_json(count: u32) -> String {
    let tools: Vec<String> = (0..count)
        .map(|i| format!(r#"{{"type":"function","function":{{"name":"tool_{i}","parameters":{{}}}}}}"#))
        .collect();
    format!("[{}]", tools.join(","))
}

#[tokio::test]
async fn tool_call_limit_rejected_when_exceeds_8() {
    let service = make_service();
    let result = service
        .predict(Request::new(backend::PredictOptions {
            model_identity: "test-model".to_string(),
            tools: make_tools_json(9),
            ..Default::default()
        }))
        .await;
    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(status.message().contains("Tool call limit"));
}

#[tokio::test]
async fn tool_call_limit_accepted_when_8_or_less() {
    let service = make_service();
    let result = service
        .predict(Request::new(backend::PredictOptions {
            model_identity: "test-model".to_string(),
            tools: make_tools_json(8),
            ..Default::default()
        }))
        .await;
    if let Err(status) = &result {
        assert_ne!(status.code(), tonic::Code::InvalidArgument);
    }
}

#[tokio::test]
async fn tool_call_limit_accepted_when_empty() {
    let service = make_service();
    let result = service
        .predict(Request::new(backend::PredictOptions {
            model_identity: "test-model".to_string(),
            tools: "".to_string(),
            ..Default::default()
        }))
        .await;
    if let Err(status) = &result {
        assert_ne!(status.code(), tonic::Code::InvalidArgument);
    }
}
