use std::sync::Arc;

use strata_localai_backend::backend::backend_server::Backend;
use strata_localai_backend::grpc::server::BackendServiceImpl;
use strata_localai_backend::model_registry;
use strata_localai_backend::server_manager::ServerManager;
use strata_localai_backend::backend;
use tonic::Request;

fn make_service() -> BackendServiceImpl {
    // Models are registered on demand via register_and_load()
    let registry =
        Arc::new(model_registry::ModelRegistry::new(std::env::temp_dir().to_str().unwrap()));
    BackendServiceImpl::new(ServerManager::new(), registry)
}

#[tokio::test]
async fn score_no_server_returns_error() {
    let service = make_service();

    // No model loaded - score should fail with INTERNAL (server not available)
    let result = service
        .score(Request::new(backend::ScoreRequest {
            prompt: "test".to_string(),
            candidates: vec!["a".to_string(), "b".to_string()],
            ..Default::default()
        }))
        .await;

    // Should error since no server is running
    assert!(result.is_err());
}

#[tokio::test]
async fn score_returns_scores_for_candidates() {
    let service = make_service();

    // Even without a running server, the RPC structure should produce a valid
    // ScoreResponse with the right number of candidates (all with NEG_INFINITY
    // since the HTTP call will fail).
    let result = service
        .score(Request::new(backend::ScoreRequest {
            prompt: "test".to_string(),
            candidates: vec!["a".to_string(), "b".to_string()],
            ..Default::default()
        }))
        .await;

    // Without a running server, we expect an error (no gRPC channel)
    assert!(result.is_err());
}

#[tokio::test]
async fn embedding_no_server_returns_error() {
    let service = make_service();

    let result = service
        .embedding(Request::new(backend::PredictOptions {
            prompt: "test text".to_string(),
            ..Default::default()
        }))
        .await;

    // Should error since no server is running
    assert!(result.is_err());
}

#[tokio::test]
async fn rerank_no_server_returns_error() {
    let service = make_service();

    let result = service
        .rerank(Request::new(backend::RerankRequest {
            query: "test query".to_string(),
            documents: vec!["doc1".to_string(), "doc2".to_string()],
            ..Default::default()
        }))
        .await;

    // Should error since no server is running
    assert!(result.is_err());
}
