use std::collections::HashMap;

use super::*;
use crate::server_manager::builders::server_config_defaults;
use common::{poly_config, strata_config};

#[test]
fn resolve_engine_cwd_strata() {
    assert_eq!(
        resolve_engine_cwd("/home/user/Progs/PolyStrata/engine/strata"),
        "/home/user/Progs/PolyStrata"
    );
}

#[test]
fn resolve_engine_cwd_strata_poly() {
    assert_eq!(
        resolve_engine_cwd("/home/user/Progs/PolyStrata/engine-poly/strata-poly"),
        "/home/user/Progs/PolyStrata"
    );
}

#[test]
fn build_polystrata_config_strata_engine() {
    let config = strata_config();
    let json = build_polystrata_config(&config);
    assert_eq!(json["exe"], "/home/user/Progs/PolyStrata/engine/strata");
    assert_eq!(json["cwd"], "/home/user/Progs/PolyStrata");
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(args.contains(&"--native"));
    assert!(args.contains(&"/models/qwen3.8.gguf"));
    assert!(args.contains(&"--max-context"));
    assert!(args.contains(&"8192"));
    assert!(args.contains(&"--prefill"));
    assert!(args.contains(&"auto"));
    assert!(args.contains(&"--expert-profile"));
    assert!(args.contains(&"--threads"));
    assert!(args.contains(&"8"));
    assert!(args.contains(&"--batch"));
    assert!(args.contains(&"512"));
    assert_eq!(json["vision"], true);
    assert_eq!(json["cuda"], 12);
}

#[test]
fn build_polystrata_config_strata_poly_engine() {
    let config = poly_config();
    let json = build_polystrata_config(&config);
    assert_eq!(json["cwd"], "/home/user/Progs/PolyStrata");
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    // FIX: --model instead of --pack
    assert!(args.contains(&"--model"));
    assert!(args.contains(&"/models/qwen36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"));
    assert!(args.contains(&"--max-context"));
    assert!(args.contains(&"131072"));
    assert!(args.contains(&"--conversation-cache-mib"));
    assert!(args.contains(&"8192"));
    assert!(args.contains(&"--tail-skip"));
    assert!(args.contains(&"6"));
    assert!(args.contains(&"--threads"));
    assert!(args.contains(&"8"));
    assert!(args.contains(&"--batch"));
    assert!(args.contains(&"512"));
    // FIX: expert-profile should now be present for polystrata
    assert!(args.contains(&"--expert-profile"));
    assert!(args.contains(&"/models/qwen36/expert-profile.txt"));
    assert_eq!(json["vision"], false);
    assert_eq!(json["cuda"], 12);
}

#[test]
fn build_polystrata_config_strata_with_speculative_decoding() {
    let mut config = server_config_defaults();
    config.model_name = "qwen3.8".to_string();
    config.model_file = "/models/qwen3.8.gguf".to_string();
    config.engine = "/home/user/Progs/PolyStrata/engine/strata".to_string();
    config.expert_profile = Some("/models/expert-profile.bin".to_string());
    config.cuda_version = Some(12);
    config.mtp_layers = 4;
    config.spec_layers = 4;
    config.spec_min_p = 0.5;
    config.engine_type = "strata".to_string();
    let json = build_polystrata_config(&config);
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(args.contains(&"--mtp"));
    assert!(args.contains(&"4"));
    assert!(args.contains(&"--expert-cache"));
    assert!(args.contains(&"auto"));
    assert!(args.contains(&"--spec"));
    assert!(args.contains(&"4"));
    assert!(args.contains(&"--spec-min-p"));
    assert!(args.contains(&"0.5"));
}

#[test]
fn write_config_to_temp_creates_valid_json() {
    let config = serde_json::json!({"exe": "/test/engine", "args": ["--native", "/test/model.gguf"], "cwd": "/test/cwd"});
    let (tmpfile, path) = write_config_to_temp(&config).unwrap();
    assert!(std::path::Path::new(&path).exists());
    let content = std::fs::read_to_string(&path).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&content).unwrap();
    assert_eq!(parsed["exe"], "/test/engine");
    drop(tmpfile);
    assert!(!std::path::Path::new(&path).exists());
}

#[test]
fn build_polystrata_config_optional_args_forwarded() {
    let mut config = strata_config();
    config.engine_type = "strata".to_string();
    config.raw_args.insert("kv".to_string(), "vram".to_string());
    config.raw_args.insert("vram_reserve_mib".to_string(), "1024".to_string());

    let json = build_polystrata_config(&config);
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();

    assert!(args.contains(&"--kv"));
    assert!(args.contains(&"vram"));
    assert!(args.contains(&"--vram-reserve-mib"));
    assert!(args.contains(&"1024"));
}

#[test]
fn build_polystrata_config_optional_args_skipped_when_missing() {
    let mut config = strata_config();
    config.engine_type = "strata".to_string();

    let json = build_polystrata_config(&config);
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();

    assert!(!args.contains(&"--kv"));
    assert!(!args.contains(&"--vram-reserve-mib"));
}

#[test]
fn build_polystrata_config_default_sampling_in_json() {
    let mut config = strata_config();
    config.engine_type = "strata".to_string();
    config.default_sampling = [
        ("temperature".to_string(), "0.7".to_string()),
        ("top_p".to_string(), "0.9".to_string()),
    ].into_iter().collect();

    let json = build_polystrata_config(&config);
    assert!(json.get("sampling").is_some());
    // FIX: sampling values are now JSON numbers, not strings
    assert_eq!(json["sampling"]["temperature"], 0.7);
    assert_eq!(json["sampling"]["top_p"], 0.9);
}

#[test]
fn build_polystrata_config_default_sampling_always_has_defaults() {
    let config = strata_config();
    // Defaults are set by from_model_options in manager.rs;
    // here we set them on the config directly to test the JSON output path.
    let mut config = config;
    config.default_sampling = [
        ("temperature".to_string(), "1".to_string()),
        ("top_p".to_string(), "0.95".to_string()),
        ("top_k".to_string(), "20".to_string()),
    ].into_iter().collect();

    let json = build_polystrata_config(&config);
    assert!(json.get("sampling").is_some());
    // FIX: sampling values are now JSON numbers, not strings
    assert_eq!(json["sampling"]["temperature"], 1.0);
    assert_eq!(json["sampling"]["top_p"], 0.95);
    assert_eq!(json["sampling"]["top_k"], 20);
}

#[test]
fn build_polystrata_config_engine_type_strata_produces_native() {
    // Even with a non-strata engine path, engine_type="strata" should produce --native
    let mut config = poly_config();
    config.engine_type = "strata".to_string();

    let json = build_polystrata_config(&config);
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();

    assert!(args.contains(&"--native"));
    assert!(!args.contains(&"--pack"));
    assert!(!args.contains(&"--conversation-cache-mib"));
}

#[test]
fn build_polystrata_config_sampling_values_are_numbers_not_strings() {
    let mut config = strata_config();
    config.engine_type = "polystrata".to_string();
    config.default_sampling = [
        ("temperature".to_string(), "0.7".to_string()),
        ("top_p".to_string(), "0.95".to_string()),
        ("top_k".to_string(), "20".to_string()),
        ("presence_penalty".to_string(), "-0.5".to_string()),
        ("bad_value".to_string(), "not_a_number".to_string()),
    ].into_iter().collect();

    let json = build_polystrata_config(&config);

    // All parseable values must be JSON numbers
    assert!(json["sampling"]["temperature"].is_number());
    assert_eq!(json["sampling"]["temperature"], 0.7);

    assert!(json["sampling"]["top_p"].is_number());
    assert_eq!(json["sampling"]["top_p"], 0.95);

    assert!(json["sampling"]["top_k"].is_number());
    assert_eq!(json["sampling"]["top_k"], 20);

    assert!(json["sampling"]["presence_penalty"].is_number());
    assert_eq!(json["sampling"]["presence_penalty"], -0.5);

    // Unparseable values fall back to 0
    assert!(json["sampling"]["bad_value"].is_number());
    assert_eq!(json["sampling"]["bad_value"], 0);
}

#[test]
fn build_polystrata_config_model_name_extracted_from_path() {
    // model_name in ServerConfig may be a full path (from opts.model)
    let mut config = server_config_defaults();
    config.model_name = "/models/qwen36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf".to_string();
    config.model_file = "/models/qwen36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf".to_string();
    config.port = 8081;
    config.engine = "/home/user/Progs/PolyStrata/engine-poly/strata-poly".to_string();
    config.context_length = 131072;
    config.engine_type = "polystrata".to_string();

    let json = build_polystrata_config(&config);

    // model_name should be the file stem (no extension)
    assert_eq!(json["model_name"], "Qwen3.6-35B-A3B-UD-Q4_K_M");
    assert_eq!(json["display_name"], "Qwen3.6-35B-A3B-UD-Q4_K_M");
}

#[test]
fn build_polystrata_config_model_name_short_when_no_path() {
    let mut config = server_config_defaults();
    config.model_name = "qwen3.8-flash-next".to_string();
    config.model_file = "/models/qwen3.8-flash-next.gguf".to_string();
    config.port = 8081;
    config.engine = "/home/user/Progs/PolyStrata/engine/strata".to_string();
    config.context_length = 8192;

    let json = build_polystrata_config(&config);

    // Already a short name — should pass through unchanged
    assert_eq!(json["model_name"], "qwen3.8-flash-next");
}

#[test]
fn build_polystrata_config_tokenizer_fallback_from_model_path() {
    // tokenizer is None — should derive from model_path
    let mut config = server_config_defaults();
    config.model_name = "test-model".to_string();
    config.model_file = "/models/qwen36/Qwen3.6-35B-A3B.gguf".to_string();
    config.port = 8081;
    config.engine = "/home/user/Progs/PolyStrata/engine-poly/strata-poly".to_string();
    config.context_length = 131072;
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
    config.context_length = 131072;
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
