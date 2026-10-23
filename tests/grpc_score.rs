use std::collections::HashMap;

use strata_localai_backend::backend::backend_server::Backend;
use strata_localai_backend::config::ServerConfig;
use strata_localai_backend::grpc::server::BackendServiceImpl;
use strata_localai_backend::server_manager::ServerManager;
use strata_localai_backend::backend;
use tonic::Request;

fn make_service() -> BackendServiceImpl {
    let configs: Vec<ServerConfig> = vec![ServerConfig {
        model_name: "test-model".to_string(),
        python_exe: "/usr/bin/python3".to_string(),
        server_script: "serve/server.py".to_string(),
        model_config: "strata-test.json".to_string(),
        port: 8080,
        host: "127.0.0.1".to_string(),
        ready_timeout_secs: 180.0,
        env: HashMap::new(),
    }];
    BackendServiceImpl::new(ServerManager::new(configs))
}

#[tokio::test]
async fn score_returns_unimplemented() {
    let service = make_service();
    let result = service
        .score(Request::new(backend::ScoreRequest {
            prompt: "test".to_string(),
            candidates: vec!["a".to_string(), "b".to_string()],
            ..Default::default()
        }))
        .await;
    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Unimplemented);
}
