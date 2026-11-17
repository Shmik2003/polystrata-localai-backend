//! Round-robin script cycling with mock engine.

use strata_localai_backend::backend;
use strata_localai_backend::backend::backend_server::Backend;
use strata_localai_backend::grpc::server::BackendServiceImpl;
use strata_localai_backend::server_manager::mock::MockServerGuard;
use tonic::Request;

fn make_service(manager: strata_localai_backend::server_manager::ServerManager) -> BackendServiceImpl {
    BackendServiceImpl::new(manager)
}

/// Mock engine cycles through scripts: first request gets script 0,
/// second gets script 1, then script 1 repeats.
#[tokio::test]
async fn predict_mock_cycles_through_scripts() {
    let mut guard = match MockServerGuard::try_new_multi(vec![
        "first response".to_string(),
        "second response".to_string(),
    ]).await {
        Ok(g) => g,
        Err(()) => {
            eprintln!("SKIP: mock engine prerequisites not met");
            return;
        }
    };
    let service = make_service(std::mem::take(&mut guard.manager));

    // First request → "first response"
    let r1 = service
        .predict(Request::new(backend::PredictOptions {
            prompt: "req1".to_string(),
            ..Default::default()
        }))
        .await
        .expect("predict 1 should succeed");
    let reply1 = r1.into_inner();
    let content1 = String::from_utf8_lossy(&reply1.message);
    assert!(content1.contains("first response"),
        "first request should return first script, got: {}", content1);

    // Second request → "second response"
    let r2 = service
        .predict(Request::new(backend::PredictOptions {
            prompt: "req2".to_string(),
            ..Default::default()
        }))
        .await
        .expect("predict 2 should succeed");
    let reply2 = r2.into_inner();
    let content2 = String::from_utf8_lossy(&reply2.message);
    assert!(content2.contains("second response"),
        "second request should return second script, got: {}", content2);

    // Third request → "second response" (last script repeats)
    let r3 = service
        .predict(Request::new(backend::PredictOptions {
            prompt: "req3".to_string(),
            ..Default::default()
        }))
        .await
        .expect("predict 3 should succeed");
    let reply3 = r3.into_inner();
    let content3 = String::from_utf8_lossy(&reply3.message);
    assert!(content3.contains("second response"),
        "third request should repeat last script, got: {}", content3);
}

/// Three scripts cycle: 0, 1, 2, 2, 2...
#[tokio::test]
async fn predict_mock_three_scripts_cycle() {
    let mut guard = match MockServerGuard::try_new_multi(vec![
        "alpha".to_string(),
        "beta".to_string(),
        "gamma".to_string(),
    ]).await {
        Ok(g) => g,
        Err(()) => {
            eprintln!("SKIP: mock engine prerequisites not met");
            return;
        }
    };
    let service = make_service(std::mem::take(&mut guard.manager));

    let reply1 = service
        .predict(Request::new(backend::PredictOptions {
            prompt: "1".to_string(),
            ..Default::default()
        }))
        .await
        .expect("predict 1 should succeed")
        .into_inner();
    assert!(String::from_utf8_lossy(&reply1.message).contains("alpha"));

    let reply2 = service
        .predict(Request::new(backend::PredictOptions {
            prompt: "2".to_string(),
            ..Default::default()
        }))
        .await
        .expect("predict 2 should succeed")
        .into_inner();
    assert!(String::from_utf8_lossy(&reply2.message).contains("beta"));

    let reply3 = service
        .predict(Request::new(backend::PredictOptions {
            prompt: "3".to_string(),
            ..Default::default()
        }))
        .await
        .expect("predict 3 should succeed")
        .into_inner();
    assert!(String::from_utf8_lossy(&reply3.message).contains("gamma"));

    // Fourth request repeats last script
    let reply4 = service
        .predict(Request::new(backend::PredictOptions {
            prompt: "4".to_string(),
            ..Default::default()
        }))
        .await
        .expect("predict 4 should succeed")
        .into_inner();
    assert!(String::from_utf8_lossy(&reply4.message).contains("gamma"));
}
