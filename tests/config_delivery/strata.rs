//! Strata-specific config delivery tests.

use super::make_strata_config;
use strata_localai_backend::server_manager::build_polystrata_config;
use strata_localai_backend::server_manager::builders::server_config_defaults;

#[test]
fn config_delivery_strata_produces_valid_json() {
    let config = make_strata_config();
    let json = build_polystrata_config(&config);

    // Validate top-level keys
    assert!(json.get("exe").is_some());
    assert!(json.get("args").is_some());
    assert!(json.get("cwd").is_some());
    assert!(json.get("tokenizer").is_some());
    assert!(json.get("model_name").is_some());
    assert!(json.get("gpu").is_some());
    assert!(json.get("env").is_some());
    assert!(json.get("cuda").is_some());
    assert!(json.get("vision").is_some());

    // Validate args contain required entries
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(args.contains(&"--native"));
    assert!(args.contains(&"/models/qwen3.8-flash-next-Q2_0-00001-of-00004.gguf"));
    assert!(args.contains(&"--max-context"));
    assert!(args.contains(&"8192"));
    assert!(args.contains(&"--prefill"));
    assert!(args.contains(&"auto"));
    assert!(args.contains(&"--threads"));
    assert!(args.contains(&"8"));
}

#[test]
fn config_delivery_strata_full_spec_compliance() {
    let mut config = server_config_defaults();
    config.model_name = "qwen3.8-flash-next".to_string();
    config.model_file = "/models/qwen3.8-flash-next-Q2_0-00001-of-00004.gguf".to_string();
    config.engine = "/home/user/Progs/PolyStrata/engine/strata".to_string();
    config.expert_profile = Some("/models/expert-profile.bin".to_string());
    config.tokenizer = Some("/home/user/Progs/PolyStrata/pack/full/tokenizer".to_string());
    config.lib_dirs = vec!["/usr/lib".to_string(), "/opt/lib".to_string()];
    config.log_path = Some("/var/log/strata-qwen3.8.log".to_string());
    config.cuda_version = Some(12);
    config.vision = true;
    config.mtp_layers = 4;
    config.spec_layers = 4;
    config.spec_min_p = 0.5;

    let json = build_polystrata_config(&config);

    // Verify all SETUP_KEYS present
    assert!(json.get("exe").is_some());
    assert!(json.get("args").is_some());
    assert!(json.get("cwd").is_some());
    assert!(json.get("tokenizer").is_some());
    assert!(json.get("model_name").is_some());
    assert!(json.get("display_name").is_some());
    assert!(json.get("log").is_some());
    assert!(json.get("lib_dirs").is_some());
    assert!(json.get("port").is_some());
    assert!(json.get("host").is_some());
    assert!(json.get("gpu").is_some());
    assert!(json.get("env").is_some());
    assert!(json.get("vision").is_some());
    assert!(json.get("cuda").is_some());

    // Verify exe path
    assert_eq!(json["exe"], "/home/user/Progs/PolyStrata/engine/strata");

    // Verify CWD
    assert_eq!(json["cwd"], "/home/user/Progs/PolyStrata");

    // Verify all args
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();

    // Required strata args
    assert!(args.contains(&"--native"));
    assert!(args.contains(&"/models/qwen3.8-flash-next-Q2_0-00001-of-00004.gguf"));
    assert!(args.contains(&"--max-context"));
    assert!(args.contains(&"8192"));
    assert!(args.contains(&"--prefill"));
    assert!(args.contains(&"auto"));
    assert!(args.contains(&"--threads"));
    assert!(args.contains(&"8"));
    assert!(args.contains(&"--batch"));
    assert!(args.contains(&"512"));

    // Optional strata args
    assert!(args.contains(&"--expert-profile"));
    assert!(args.contains(&"/models/expert-profile.bin"));
    assert!(args.contains(&"--expert-cache"));
    assert!(args.contains(&"auto"));
    assert!(args.contains(&"--mtp"));
    assert!(args.contains(&"4"));
    assert!(args.contains(&"--spec"));
    assert!(args.contains(&"4"));
    assert!(args.contains(&"--spec-min-p"));
    assert!(args.contains(&"0.5"));

    // Verify vision is an object when enabled (backward compat: was boolean true)
    assert!(json["vision"].is_object(), "vision must be a JSON object when enabled");

    // Verify display_name matches model_name
    assert_eq!(json["display_name"], "qwen3.8-flash-next");
}
