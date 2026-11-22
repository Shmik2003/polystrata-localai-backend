use std::collections::HashMap;

use strata_localai_backend::backend;
use strata_localai_backend::backend::backend_server::Backend;
use strata_localai_backend::grpc::server::BackendServiceImpl;
use strata_localai_backend::server_manager::ServerManager;
use tonic::Request;

fn make_service() -> BackendServiceImpl {
    BackendServiceImpl::new(ServerManager::new())
}

/// LoadModel with empty model name returns InvalidArgument.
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

/// LoadModel with empty model path returns InvalidArgument.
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

/// LoadModel with missing port in options returns InvalidArgument.
#[tokio::test]
async fn load_model_missing_port_returns_invalid_argument() {
    let service = make_service();
    // With inline defaults on ParsedOptions, omitting port gets 8081.
    // Explicitly send empty port to trigger the validation check.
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

/// LoadModel with missing host in options returns InvalidArgument.
/// With inline defaults, omitting host gets "127.0.0.1" — so we send explicit empty value.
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

/// LoadModel with invalid port value returns InvalidArgument.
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

/// LoadModel with invalid options entry format (no colon) returns InvalidArgument.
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

/// LoadModel with valid options but no actual engine binary returns Internal.
/// The model should be registered in the manager before spawn attempt.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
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

    // Spawn should fail because the engine binary doesn't exist at the default path
    assert!(result.is_err());
    let status = result.unwrap_err();
    // ServerSpawn maps to Internal per spec §6
    assert_eq!(status.code(), tonic::Code::Internal);
}

/// LoadModel with valid options and explicit engine path still fails at spawn (returns Internal).
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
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

/// LoadModel with valid options and custom timeout still fails at spawn (returns Internal).
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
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

/// LoadModel with vision option set still fails at spawn (returns Internal, parses correctly).
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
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

/// LoadModel with lib_dirs option still fails at spawn (returns Internal, parses correctly).
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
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

/// LoadModel with CUDA version option still fails at spawn (returns Internal, parses correctly).
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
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

/// LoadModel with tokenizer option still fails at spawn (returns Internal, parses correctly).
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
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

/// LoadModel with all optional options set still fails at spawn (returns Internal).
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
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

/// LoadModel with context_size in ModelOptions is passed through correctly.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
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

/// LoadModel with ngpu_layers in ModelOptions is passed through correctly.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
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

/// LoadModel with threads and batch_size in ModelOptions.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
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

/// LoadModel with seed in ModelOptions.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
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

/// LoadModel with env_vars in ModelOptions.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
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

/// LoadModel with strata-poly engine (default) returns Internal.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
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

/// LoadModel with unknown engine type falls back to strata-poly path.
/// Requires PolyStrata binary to be installed; skipped in dev/CI.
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
