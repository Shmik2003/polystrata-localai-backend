use super::super::*;
use crate::server_manager::builders::server_config_defaults;
use super::super::common::{poly_config, strata_config};

#[test]
fn build_polystrata_config_tokenizer_fallback_from_model_path() {
    // tokenizer is None — should derive from model_path
    let mut config = server_config_defaults();
    config.model_name = "test-model".to_string();
    config.model_file = "/models/qwen36/Qwen3.6-35B-A3B.gguf".to_string();
    config.port = 8081;
    config.engine = "/home/user/Progs/PolyStrata/engine-poly/strata-poly".to_string();
    config.context_length = 131_072;
    config.tokenizer = None;  // explicitly None — derive from model dir
    config.engine_type = "polystrata".to_string();

    let json = build_polystrata_config(&config);

    // Should derive tokenizer from model_path parent dir
    assert_eq!(json["tokenizer"], "/models/qwen36/tokenizer");
}

#[test]
fn build_polystrata_config_tokenizer_explicit_value_used() {
    // tokenizer is Some — should use explicit value
    let mut config = server_config_defaults();
    config.model_name = "test-model".to_string();
    config.model_file = "/models/qwen36/Qwen3.6-35B-A3B.gguf".to_string();
    config.port = 8081;
    config.engine = "/home/user/Progs/PolyStrata/engine-poly/strata-poly".to_string();
    config.context_length = 131_072;
    config.tokenizer = Some("/custom/path/tokenizer".to_string());

    let json = build_polystrata_config(&config);

    // Should use explicit tokenizer path
    assert_eq!(json["tokenizer"], "/custom/path/tokenizer");
}

#[test]
fn build_polystrata_config_ignore_batch_strata_omits_batch() {
    let mut config = strata_config();
    config.ignore_batch = true;

    let json = build_polystrata_config(&config);
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();

    // --batch must NOT be present in args
    assert!(!args.contains(&"--batch"),
        "ignore_batch=true should omit --batch from args, but found: {:?}", args);
}

#[test]
fn build_polystrata_config_ignore_batch_polystrata_omits_batch() {
    let mut config = poly_config();
    config.ignore_batch = true;

    let json = build_polystrata_config(&config);
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();

    // --batch must NOT be present in args
    assert!(!args.contains(&"--batch"),
        "ignore_batch=true should omit --batch from args, but found: {:?}", args);
}

#[test]
fn build_polystrata_config_share_webui_strata_sets_host_to_0000() {
    let mut config = strata_config();
    config.share_webui = true;

    let json = build_polystrata_config(&config);
    assert_eq!(json["host"].as_str(), Some("0.0.0.0"),
        "share_webui=true should set host to 0.0.0.0 in JSON config");
}

#[test]
fn build_polystrata_config_share_webui_polystrata_sets_host_to_0000() {
    let mut config = poly_config();
    config.share_webui = true;

    let json = build_polystrata_config(&config);
    assert_eq!(json["host"].as_str(), Some("0.0.0.0"),
        "share_webui=true should set host to 0.0.0.0 in JSON config");
}

#[test]
fn build_polystrata_config_share_webui_false_preserves_host() {
    let config = strata_config();

    let json = build_polystrata_config(&config);
    assert_eq!(json["host"].as_str(), Some("127.0.0.1"),
        "share_webui not set should preserve config.host (127.0.0.1)");
}

#[test]
fn build_polystrata_config_share_webui_non_true_treated_as_false() {
    let config = strata_config();

    let json = build_polystrata_config(&config);
    assert_eq!(json["host"].as_str(), Some("127.0.0.1"),
        "share_webui defaults to false, preserving host");
}

#[test]
fn build_polystrata_config_ignore_batch_and_share_webui_combined() {
    let mut config = poly_config();
    config.ignore_batch = true;
    config.share_webui = true;

    let json = build_polystrata_config(&config);
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();

    // --batch must NOT be present
    assert!(!args.contains(&"--batch"),
        "ignore_batch=true should omit --batch even with share_webui=true");

    // host must be 0.0.0.0
    assert_eq!(json["host"].as_str(), Some("0.0.0.0"),
        "share_webui=true should set host to 0.0.0.0 even with ignore_batch=true");

    // Other args must still be present (args array integrity)
    assert!(args.contains(&"--model"));
    assert!(args.contains(&"--max-context"));
    assert!(args.contains(&"--threads"));
}
