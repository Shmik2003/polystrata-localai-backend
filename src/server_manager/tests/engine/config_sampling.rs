use super::super::*;
use crate::server_manager::builders::server_config_defaults;
use super::super::common::{poly_config, strata_config};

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
    // vision off: a vision-enabled config intentionally carries --vram-reserve-mib
    // (see config_vision.rs); this test is about the optional args themselves.
    config.vision = false;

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
    config.context_length = 131_072;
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
