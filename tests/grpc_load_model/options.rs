//! Option forwarding tests: `context_size`, `gpu_layers`, threads, batch, seed, `env_vars`.

use std::collections::HashMap;

use super::make_service;
use strata_localai_backend::backend;
use strata_localai_backend::backend::backend_server::Backend;
use tonic::Request;

#[tokio::test]
#[ignore]
async fn load_model_with_context_size() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "context-model".to_string(),
            model_path: "/tmp/models".to_string(),
            context_size: 32768,
            options: vec!["port:19991".to_string(), "host:127.0.0.1".to_string()],
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Internal);
}

#[tokio::test]
#[ignore]
async fn load_model_with_gpu_layers() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "gpu-model".to_string(),
            model_path: "/tmp/models".to_string(),
            ngpu_layers: -1,
            main_gpu: "0".to_string(),
            options: vec!["port:19990".to_string(), "host:127.0.0.1".to_string()],
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Internal);
}

#[tokio::test]
#[ignore]
async fn load_model_with_threads_and_batch() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "threads-model".to_string(),
            model_path: "/tmp/models".to_string(),
            threads: 16,
            n_batch: 1024,
            options: vec!["port:19989".to_string(), "host:127.0.0.1".to_string()],
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Internal);
}

#[tokio::test]
#[ignore]
async fn load_model_with_seed() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "seed-model".to_string(),
            model_path: "/tmp/models".to_string(),
            seed: 12345,
            options: vec!["port:19988".to_string(), "host:127.0.0.1".to_string()],
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Internal);
}

#[tokio::test]
#[ignore]
async fn load_model_with_env_vars() {
    let service = make_service();
    let mut env_vars = HashMap::new();
    env_vars.insert("MY_VAR".to_string(), "my_value".to_string());
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "env-model".to_string(),
            model_path: "/tmp/models".to_string(),
            env_vars,
            options: vec!["port:19987".to_string(), "host:127.0.0.1".to_string()],
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Internal);
}
