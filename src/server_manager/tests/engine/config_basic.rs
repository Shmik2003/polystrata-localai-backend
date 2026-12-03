use super::super::*;
use crate::server_manager::builders::server_config_defaults;
use super::super::common::{poly_config, strata_config};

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
    assert!(json["vision"].is_object(), "vision must be a JSON object when enabled");    assert_eq!(json["cuda"], 12);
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
