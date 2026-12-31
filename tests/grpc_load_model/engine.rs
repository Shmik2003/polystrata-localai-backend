//! Engine binary tests: spawn failures with various option combinations.

use super::make_service;
use strata_localai_backend::backend;
use strata_localai_backend::backend::backend_server::Backend;
use tonic::Request;

/// `LoadModel` with valid options but no actual engine binary returns Internal.
#[tokio::test]
#[ignore]
async fn load_model_no_engine_binary_returns_internal() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/models".to_string(),
            model_file: "/tmp/models/test.gguf".to_string(),
            options: vec!["port:19999".to_string(), "host:127.0.0.1".to_string()],
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Internal);
}

#[tokio::test]
#[ignore]
async fn load_model_explicit_engine_returns_internal() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/models".to_string(),
            model_file: "/tmp/models/test.gguf".to_string(),
            options: vec![
                "port:19998".to_string(),
                "host:127.0.0.1".to_string(),
                "engine:strata".to_string(),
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
async fn load_model_with_timeout_returns_internal() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "test-model".to_string(),
            model_path: "/tmp/models".to_string(),
            model_file: "/tmp/models/test.gguf".to_string(),
            options: vec![
                "port:19997".to_string(),
                "host:127.0.0.1".to_string(),
                "ready_timeout_secs:30".to_string(),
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
async fn load_model_with_vision_option_returns_internal() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "vision-model".to_string(),
            model_path: "/tmp/models".to_string(),
            options: vec![
                "port:19996".to_string(),
                "host:127.0.0.1".to_string(),
                "vision:true".to_string(),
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
async fn load_model_with_lib_dirs_returns_internal() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "libdirs-model".to_string(),
            model_path: "/tmp/models".to_string(),
            options: vec![
                "port:19995".to_string(),
                "host:127.0.0.1".to_string(),
                "lib_dirs:/usr/lib:/opt/lib".to_string(),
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
async fn load_model_with_cuda_option_returns_internal() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "cuda-model".to_string(),
            model_path: "/tmp/models".to_string(),
            options: vec![
                "port:19994".to_string(),
                "host:127.0.0.1".to_string(),
                "cuda:11".to_string(),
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
async fn load_model_with_tokenizer_option_returns_internal() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "tokenizer-model".to_string(),
            model_path: "/tmp/models".to_string(),
            options: vec![
                "port:19993".to_string(),
                "host:127.0.0.1".to_string(),
                "tokenizer:/path/to/tokenizer.json".to_string(),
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
async fn load_model_all_options_returns_internal() {
    let service = make_service();
    let result = service
        .load_model(Request::new(backend::ModelOptions {
            model: "full-model".to_string(),
            model_path: "/tmp/models".to_string(),
            options: vec![
                "port:19992".to_string(),
                "host:127.0.0.1".to_string(),
                "engine:strata-poly".to_string(),
                "ready_timeout_secs:60".to_string(),
                "expert_profile:profile1".to_string(),
                "conversation_cache_mib:512".to_string(),
                "tail_skip:10".to_string(),
                "tokenizer:/tmp/tokenizer.json".to_string(),
                "lib_dirs:/usr/lib".to_string(),
                "log:/tmp/server.log".to_string(),
                "cuda:12".to_string(),
                "vision:true".to_string(),
            ],
            ..Default::default()
        }))
        .await;

    assert!(result.is_err());
    let status = result.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Internal);
}
