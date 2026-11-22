use super::*;

#[test]
fn engine_stats_display() {
    let stats = EngineStats {
        generated: 42,
        engine_ms: 150.5,
        total_ms: 200.0,
    };
    let display = format!("{}", stats);
    assert!(display.contains("generated=42"));
    assert!(display.contains("engine_ms=150.50"));
    assert!(display.contains("total_ms=200.00"));
}

#[test]
fn error_to_tonic_status() {
    let err = BridgeError::ModelNotFound("test".to_string());
    let status: tonic::Status = err.into();
    assert_eq!(status.code(), tonic::Code::NotFound);

    let err = BridgeError::ServerSpawn("test".to_string());
    let status: tonic::Status = err.into();
    assert_eq!(status.code(), tonic::Code::Internal);
}

#[test]
fn server_crash_maps_to_unavailable() {
    let err = BridgeError::ServerCrash("crashed".to_string());
    let status: tonic::Status = err.into();
    assert_eq!(status.code(), tonic::Code::Unavailable);
}

#[test]
fn config_validation_maps_to_invalid_argument() {
    let err = BridgeError::ConfigValidation("bad engine".to_string());
    let status: tonic::Status = err.into();
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
}

#[test]
fn tokenizer_extract_maps_to_unavailable() {
    let err = BridgeError::TokenizerExtract("test extraction failure".to_string());
    let status: tonic::Status = err.into();
    assert_eq!(status.code(), tonic::Code::Unavailable);
}

#[test]
fn server_exit_maps_to_unavailable() {
    let err = BridgeError::ServerExit {
        exit_code: 1,
        details: "abnormal exit".to_string(),
    };
    let status: tonic::Status = err.into();
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert!(status.message().contains("1"));
}

#[test]
fn server_signal_maps_to_unavailable() {
    let err = BridgeError::ServerSignal {
        signal: 9,
        details: "killed by SIGKILL".to_string(),
    };
    let status: tonic::Status = err.into();
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert!(status.message().contains("9"));
}

#[test]
fn server_exit_display() {
    let err = BridgeError::ServerExit {
        exit_code: 137,
        details: "OOM killed".to_string(),
    };
    let display = format!("{}", err);
    assert!(display.contains("137"));
    assert!(display.contains("OOM killed"));
}

#[test]
fn server_signal_display() {
    let err = BridgeError::ServerSignal {
        signal: 11,
        details: "segmentation fault".to_string(),
    };
    let display = format!("{}", err);
    assert!(display.contains("11"));
    assert!(display.contains("segmentation fault"));
}
