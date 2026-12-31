use crate::backend::ModelOptions;
use std::path::Path;

fn make_opts(model_path: &str, options: &[&str]) -> ModelOptions {
    ModelOptions {
        model: "test-model".to_string(),
        model_path: model_path.to_string(),
        model_file: format!("{}/{}", model_path, "test-model").to_string(),
        options: options.iter().map(std::string::ToString::to_string).collect(),
        ..Default::default()
    }
}

/// Replicate the auto-detection `target_dir` logic for testing.
fn compute_target_dir(model_path: &str) -> std::path::PathBuf {
    let model_path_buf = Path::new(model_path);
    if model_path_buf.is_file() {
        model_path_buf
            .parent().map_or_else(|| model_path_buf.to_path_buf(), std::path::Path::to_path_buf)
    } else {
        // Existing directory, non-existent path, or trailing slash → use as-is
        model_path_buf.to_path_buf()
    }
}

#[test]
fn auto_detect_expert_profile_from_file_model_path() {
    // Create a real temp file so is_file() returns true
    let tmp_file = std::env::temp_dir().join("strata-test-model-file.gguf");
    std::fs::File::create(&tmp_file).unwrap();
    let file_path = tmp_file.to_string_lossy().to_string();

    let opts = make_opts(&file_path, &["port:8080", "host:127.0.0.1"]);
    let target_dir = compute_target_dir(&opts.model_path);
    let expected_ep = target_dir.join("expert_profile");
    // Parent of a file path should be the directory containing the file
    assert!(
        expected_ep
            .to_string_lossy()
            .to_string()
            .ends_with("/expert_profile")
    );
    assert!(
        !expected_ep
            .to_string_lossy()
            .to_string()
            .ends_with("/strata-test-model-file.gguf/expert_profile")
    );

    // Cleanup
    let _ = std::fs::remove_file(&tmp_file);
}

#[test]
fn auto_detect_expert_profile_from_dir_model_path_with_trailing_slash() {
    // When ModelPath points to a directory (trailing slash),
    // target_dir should be the directory itself, not its parent.
    let opts = make_opts("/data/models/qwen/", &["port:8080", "host:127.0.0.1"]);
    let target_dir = compute_target_dir(&opts.model_path);
    let expected_ep = target_dir.join("expert_profile");
    assert_eq!(
        expected_ep.to_string_lossy().to_string(),
        "/data/models/qwen/expert_profile"
    );
}

#[test]
fn auto_detect_expert_profile_from_dir_model_path_without_trailing_slash() {
    // Non-existent directory without trailing slash — treated as directory
    // (same behavior as with trailing slash).
    let opts = make_opts("/data/models/qwen", &["port:8080", "host:127.0.0.1"]);
    let target_dir = compute_target_dir(&opts.model_path);
    let expected_ep = target_dir.join("expert_profile");
    assert_eq!(
        expected_ep.to_string_lossy().to_string(),
        "/data/models/qwen/expert_profile"
    );
}

#[test]
fn explicit_expert_profile_not_overridden() {
    let opts = make_opts(
        "/data/models/qwen/model.gguf",
        &[
            "port:8080",
            "host:127.0.0.1",
            "expert_profile:/custom/expert",
        ],
    );
    let options = crate::server_manager::config_builder::parse_options(&opts.options).unwrap();
    let ep = options.get("expert_profile");
    assert_eq!(ep, Some(&"/custom/expert".to_string()));
}

#[test]
fn auto_detect_tokenizer_from_dir_model_path_with_trailing_slash() {
    // When ModelPath is a directory, tokenizer should be <dir>/tokenizer/
    let opts = make_opts("/data/models/qwen/", &["port:8080", "host:127.0.0.1"]);
    let target_dir = compute_target_dir(&opts.model_path);
    let expected_tok = target_dir.join("tokenizer");
    assert_eq!(
        expected_tok.to_string_lossy().to_string(),
        "/data/models/qwen/tokenizer"
    );
}

#[test]
fn parse_existing_polystrata_from_options() {
    let entries = vec!["existing_polystrata:http://external-host:9000".to_string()];
    let options = crate::server_manager::config_builder::parse_options(&entries).unwrap();
    assert_eq!(
        options.get("existing_polystrata"),
        Some(&"http://external-host:9000".to_string())
    );
}

#[test]
fn parse_existing_polystrata_url_preserves_colons() {
    let entries = vec!["existing_polystrata:http://127.0.0.1:8080".to_string()];
    let options = crate::server_manager::config_builder::parse_options(&entries).unwrap();
    assert_eq!(
        options.get("existing_polystrata"),
        Some(&"http://127.0.0.1:8080".to_string())
    );
}

#[test]
fn model_options_with_existing_polystrata_parses_correctly() {
    let opts = ModelOptions {
        model: "external-model".to_string(),
        model_path: "/tmp".to_string(),
        model_file: "/tmp/model.gguf".to_string(),
        options: vec![
            "port:8080".to_string(),
            "host:127.0.0.1".to_string(),
            "existing_polystrata:http://external:9000".to_string(),
        ],
        ..Default::default()
    };
    let options = crate::server_manager::config_builder::parse_options(&opts.options).unwrap();
    assert_eq!(
        options.get("existing_polystrata"),
        Some(&"http://external:9000".to_string())
    );
    assert_eq!(options.get("port"), Some(&"8080".to_string()));
    assert_eq!(options.get("host"), Some(&"127.0.0.1".to_string()));
}

#[test]
fn sampling_params_from_options_parse_into_typed_fields() {
    // ModelOptions has no dedicated temperature/top_p/top_k proto fields
    // (those live on PredictOptions), so LocalAI sends them via the
    // Options list. ParsedOptions now parses them into typed StrAs<f64>
    // fields; this test guards that path.
    let opts = ModelOptions {
        model: "test-model".to_string(),
        model_path: "/tmp".to_string(),
        model_file: "/tmp/model.gguf".to_string(),
        options: vec![
            "port:8080".to_string(),
            "host:127.0.0.1".to_string(),
            "temperature:0.7".to_string(),
            "top_p:0.9".to_string(),
            "top_k:32".to_string(),
            "min_p:0.1".to_string(),
        ],
        ..Default::default()
    };
    let parsed =
        crate::server_manager::config_builder::parse_model_options(&opts.options).unwrap();

    assert_eq!(parsed.temperature.0, 0.7);
    assert_eq!(parsed.top_p.0, 0.9);
    assert_eq!(parsed.top_k.0, 32.0);
    assert_eq!(parsed.min_p.0, 0.1);
    // Sampling keys are known fields now, so they must NOT leak into raw_args.
    assert!(!parsed.raw_args.contains_key("temperature"));
    assert!(!parsed.raw_args.contains_key("top_p"));
    assert!(!parsed.raw_args.contains_key("top_k"));
}

// === Engine name resolution (LocalAI backend name → engine binary name) ===

use super::parse::resolve_engine_name;

#[test]
fn resolve_engine_name_strata_type() {
    assert_eq!(resolve_engine_name("strata", None), "strata");
}

#[test]
fn resolve_engine_name_polystrata_maps_to_strata_poly() {
    // LocalAI sends "polystrata" (or an empty type); the internal engine name is strata-poly
    assert_eq!(resolve_engine_name("polystrata", None), "strata-poly");
}

#[test]
fn resolve_engine_name_unknown_type_defaults_to_strata_poly() {
    assert_eq!(resolve_engine_name("polystrata-dev", None), "strata-poly");
}

#[test]
fn resolve_engine_name_enforce_engine_polystrata_maps_to_strata_poly() {
    // README's dev-to-prod mapping: enforce_engine:polystrata lands on the strata-poly binary
    assert_eq!(resolve_engine_name("strata", Some("polystrata")), "strata-poly");
}

#[test]
fn resolve_engine_name_enforce_engine_passthrough() {
    assert_eq!(resolve_engine_name("strata", Some("strata-poly")), "strata-poly");
    assert_eq!(resolve_engine_name("strata", Some("strata")), "strata");
}
