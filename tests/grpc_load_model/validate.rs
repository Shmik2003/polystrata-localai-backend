//! Validation tests: empty name, empty path, missing/invalid port/host, bad options format.

use super::make_service;
use strata_localai_backend::backend;
use strata_localai_backend::backend::backend_server::Backend;
use tonic::Request;

#[tokio::test]
async fn load_model_empty_name_returns_invalid_argument() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "".to_string(),
            model_path: "/tmp/models".to_string(),
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(status.message().contains("Model name"));
}

#[tokio::test]
async fn load_model_empty_path_returns_invalid_argument() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "".to_string(),
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(status.message().contains("ModelPath"));
}

#[tokio::test]
async fn load_model_missing_port_returns_invalid_argument() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/models".to_string(),
            model_file: "/tmp/models/test.gguf".to_string(),
            options: vec!["port:".to_string(), "host:127.0.0.1".to_string()],
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(status.message().contains("port"));
}

#[tokio::test]
async fn load_model_missing_host_returns_invalid_argument() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/models".to_string(),
            model_file: "/tmp/models/test.gguf".to_string(),
            options: vec!["port:8080".to_string(), "host:".to_string()],
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(status.message().contains("host"));
}

#[tokio::test]
async fn load_model_invalid_port_returns_invalid_argument() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/models".to_string(),
            model_file: "/tmp/models/test.gguf".to_string(),
            options: vec!["port:notanumber".to_string(), "host:127.0.0.1".to_string()],
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(status.message().contains("port"));
}

#[tokio::test]
async fn load_model_invalid_options_format_returns_invalid_argument() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/models".to_string(),
            model_file: "/tmp/models/test.gguf".to_string(),
            options: vec![
                "port:8080".to_string(),
                "host:127.0.0.1".to_string(),
                "bad_entry".to_string(),
            ],
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(status.message().contains("bad_entry"));
}
