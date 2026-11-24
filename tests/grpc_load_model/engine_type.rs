//! Engine type tests: strata-poly and unknown engine handling.

use super::make_service;
use strata_localai_backend::backend;
use strata_localai_backend::backend::backend_server::Backend;
use tonic::Request;

#[tokio::test]
#[ignore]
async fn load_model_strata_poly_engine_returns_internal() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "poly-model".to_string(),
            model_path: "/tmp/models".to_string(),
            options: vec![
                "port:19986".to_string(),
                "host:127.0.0.1".to_string(),
                "engine:strata-poly".to_string(),
            ],
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Internal);
}

#[tokio::test]
#[ignore]
async fn load_model_unknown_engine_returns_internal() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "unknown-engine-model".to_string(),
            model_path: "/tmp/models".to_string(),
            options: vec![
                "port:19985".to_string(),
                "host:127.0.0.1".to_string(),
                "engine:unknown-engine".to_string(),
            ],
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Internal);
}
