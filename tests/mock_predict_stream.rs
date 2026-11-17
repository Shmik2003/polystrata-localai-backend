//! Streaming predict against a mock PolyStrata server.

use futures::StreamExt;
use strata_localai_backend::backend;
use strata_localai_backend::backend::backend_server::Backend;
use strata_localai_backend::grpc::server::BackendServiceImpl;
use strata_localai_backend::server_manager::mock::MockServerGuard;
use strata_localai_backend::error::BridgeError;
use tonic::Request;

fn make_service(manager: strata_localai_backend::server_manager::ServerManager) -> BackendServiceImpl {
    BackendServiceImpl::new(manager)
}

/// Streaming predict with mock engine yields scripted tokens.
#[tokio::test]
async fn predict_stream_mock_yields_chunks() {
    let guard = match MockServerGuard::new_single("chunk1 chunk2").await {
        Ok(g) => g,
        Err(BridgeError::MockUnavailable(_)) => {
            eprintln!("SKIP: mock engine prerequisites not met");
            return;
        }
        Err(e) => panic!("unexpected error: {}", e),
    };
    let service = make_service(guard.manager);

    // Act: streaming predict
    let result = service
        .predict_stream(Request::new(backend::PredictOptions {
            prompt: "Stream test".to_string(),
            ..Default::default()
        }))
        .await;

    assert!(result.is_ok(), "predict_stream should succeed with mock server");
    let mut stream = result.unwrap().into_inner();

    let mut chunks = Vec::new();
    while let Some(chunk) = stream.message().await.expect("stream should not error") {
        chunks.push(chunk);
    }

    // Assert: received at least one chunk
    assert!(!chunks.is_empty(), "stream should yield at least one chunk");

    // The last chunk should contain usage stats
    let last = chunks.last().unwrap();
    assert!(last.tokens > 0 || last.prompt_tokens > 0,
        "last chunk should have usage stats, got: {:?}", last);
}
