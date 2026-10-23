use std::collections::HashMap;
use std::sync::Arc;

use strata_localai_backend::backend::backend_server::Backend;
use strata_localai_backend::config::{ModelConfig, MultiModelConfig, ServerConfig};
use strata_localai_backend::grpc::server::BackendServiceImpl;
use strata_localai_backend::model_registry;
use strata_localai_backend::server_manager::ServerManager;
use strata_localai_backend::backend;
use tonic::Request;

fn make_test_config() -> MultiModelConfig {
    MultiModelConfig {
        models: vec![ModelConfig {
            model_name: "test-model".to_string(),
            engine: "strata".to_string(),
            model_family: "qwen4exp".to_string(),
            config_file: "strata-test.json".to_string(),
            port: 8080,
            python_exe: "/usr/bin/python3".to_string(),
            server_script: "serve/server.py".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
        }],
        default_model: Some("test-model".to_string()),
        max_switch_timeout: 300.0,
    }
}

fn make_service() -> BackendServiceImpl {
    let configs: Vec<ServerConfig> = make_test_config()
        .models
        .into_iter()
        .map(|m| ServerConfig::from_model_config(&m))
        .collect();
    let registry =
        Arc::new(model_registry::ModelRegistry::new(std::env::temp_dir().to_str().unwrap()));
    BackendServiceImpl::new(ServerManager::new(configs), registry)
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
