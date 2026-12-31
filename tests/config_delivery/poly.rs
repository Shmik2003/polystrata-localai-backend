//! Polystrata-specific config delivery tests.

use super::make_strata_config;
use strata_localai_backend::server_manager::build_polystrata_config;
use strata_localai_backend::server_manager::builders::server_config_defaults;

#[test]
fn config_delivery_strata_poly_produces_valid_json() {
    let mut config = make_strata_config();
    config.engine = "/home/user/Progs/PolyStrata/engine-poly/strata-poly".to_string();
    config.model_file = "/models/glm5.3.pack".to_string();
    config.conversation_cache_mib = Some(1024);
    config.tail_skip = Some(10);
    config.engine_type = "polystrata".to_string();

    let json = build_polystrata_config(&config);

    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(args.contains(&"--model"));
    assert!(args.contains(&"/models/glm5.3.pack"));
    assert!(args.contains(&"--conversation-cache-mib"));
    assert!(args.contains(&"1024"));
    assert!(args.contains(&"--tail-skip"));
    assert!(args.contains(&"10"));
    assert!(!args.contains(&"--native"));
}

#[test]
fn config_delivery_strata_poly_full_spec_compliance() {
    let mut config = server_config_defaults();
    config.model_name = "glm5.3-flash".to_string();
    config.model_file = "/models/glm5.3.pack".to_string();
    config.port = 8081;
    config.engine = "/home/user/Progs/PolyStrata/engine-poly/strata-poly".to_string();
    config.context_length = 32768;
    config.threads = 4;
    config.batch_size = 256;
    config.conversation_cache_mib = Some(1024);
    config.tail_skip = Some(10);
    config.engine_type = "polystrata".to_string();

    let json = build_polystrata_config(&config);

    // Verify CWD
    assert_eq!(json["cwd"], "/home/user/Progs/PolyStrata");

    // Verify args
    let args: Vec<&str> = json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();

    // Required strata-poly args (non-native mode uses --model, not --native/--pack)
    assert!(args.contains(&"--model"));
    assert!(args.contains(&"/models/glm5.3.pack"));
    assert!(args.contains(&"--max-context"));
    assert!(args.contains(&"32768"));
    assert!(args.contains(&"--threads"));
    assert!(args.contains(&"4"));
    assert!(args.contains(&"--batch"));
    assert!(args.contains(&"256"));

    // Optional strata-poly args
    assert!(args.contains(&"--conversation-cache-mib"));
    assert!(args.contains(&"1024"));
    assert!(args.contains(&"--tail-skip"));
    assert!(args.contains(&"10"));

    // Verify NO strata-specific args (this config has no expert_profile set)
    assert!(!args.contains(&"--native"));
    assert!(!args.contains(&"--expert-profile"));
    assert!(!args.contains(&"--mtp"));
    assert!(!args.contains(&"--spec"));
    assert!(!args.contains(&"--expert-cache"));

    // Verify vision is boolean false (disabled)
    assert_eq!(json["vision"], false);
}

#[test]
fn config_delivery_vision_enabled_produces_object() {
    let mut config = server_config_defaults();
    config.vision = true;
    config.vision_exe = Some("/custom/bin/strata-vision".to_string());
    config.mm_proj = Some("/models/mmproj.gguf".to_string());

    let json = build_polystrata_config(&config);

    // Vision should be an object, not a boolean
    assert!(json["vision"].is_object(), "vision must be a JSON object when enabled");

    let v = &json["vision"];
    assert_eq!(v["exe"], "/custom/bin/strata-vision");
    assert_eq!(v["mmproj"], "/models/mmproj.gguf");
    // model should default to model_file
    assert!(!v["model"].as_str().unwrap().is_empty());
    assert_eq!(v["gpu"], true); // gpu defaults to true, so no threads field
    assert_eq!(v["max_tokens"], 256); // default max_tokens
}

#[test]
fn config_delivery_vision_cpu_mode_includes_threads() {
    let mut config = server_config_defaults();
    config.vision = true;
    config.vision_gpu = Some(false);

    let json = build_polystrata_config(&config);

    assert!(json["vision"].is_object());
    let v = &json["vision"];
    assert_eq!(v["gpu"], false);
    // threads MUST be present when gpu=false
    assert!(v.get("threads").is_some(), "threads field must be present in CPU mode");
}

#[test]
fn config_delivery_vision_gpu_mode_omits_threads() {
    let mut config = server_config_defaults();
    config.vision = true;
    config.vision_gpu = Some(true);

    let json = build_polystrata_config(&config);

    assert!(json["vision"].is_object());
    let v = &json["vision"];
    assert_eq!(v["gpu"], true);
    // threads must NOT be present when gpu=true
    assert!(v.get("threads").is_none(), "threads field must be absent in GPU mode");
}

#[test]
fn vision_config_full_gpu_pipeline() {
    let mut config = server_config_defaults();
    config.vision = true;
    config.engine_type = "polystrata".to_string();
    config.model_name = "qwen3.8-flash-next".to_string();
    config.model_file = "/models/qwen3.8.gguf".to_string();

    let json = build_polystrata_config(&config);

    assert!(json["vision"].is_object());
    let v = &json["vision"];

    // All required fields present
    assert!(v.get("exe").is_some());
    assert!(v.get("mmproj").is_some());
    assert!(v.get("model").is_some());
    assert_eq!(v["gpu"], true);
    assert_eq!(v["max_tokens"], 256);

    // threads absent in GPU mode
    assert!(v.get("threads").is_none());
}

#[test]
fn vision_config_full_cpu_pipeline() {
    let mut config = server_config_defaults();
    config.vision = true;
    config.engine_type = "polystrata".to_string();
    config.model_file = "/models/qwen3.6.gguf".to_string();
    config.vision_gpu = Some(false);

    let json = build_polystrata_config(&config);

    assert!(json["vision"].is_object());
    let v = &json["vision"];

    assert_eq!(v["gpu"], false);
    assert!(v.get("threads").is_some(), "CPU mode must include threads");
}

#[test]
fn vision_config_explicit_all_fields() {
    let mut config = server_config_defaults();
    config.vision = true;
    config.engine_type = "polystrata".to_string();
    config.model_file = "/models/model.gguf".to_string();
    config.engine = "/opt/polystrata/engine/strata-poly".to_string();
    config.vision_exe = Some("/usr/local/bin/strata-vision".to_string());
    config.mm_proj = Some("/models/mmproj-BF16.gguf".to_string());
    // vision_model removed — model always equals model_file now
    config.vision_gpu = Some(false);
    config.vision_max_tokens = Some(1024);
    config.vision_threads = Some(4);

    let json = build_polystrata_config(&config);

    assert_eq!(json["vision"]["exe"], "/usr/local/bin/strata-vision");
    assert_eq!(json["vision"]["mmproj"], "/models/mmproj-BF16.gguf");
    // model always equals model_file (no separate vision_model)
    assert_eq!(json["vision"]["model"], "/models/model.gguf");
    assert_eq!(json["vision"]["gpu"], false);
    assert_eq!(json["vision"]["max_tokens"], 1024);
    assert_eq!(json["vision"]["threads"], 4);
}

#[test]
fn vision_config_engine_type_independent() {
    // Verify that vision config assembly works the same regardless of engine type.
    // strata and polystrata should produce identical vision objects for the same config.

    let mut strata_cfg = server_config_defaults();
    strata_cfg.vision = true;
    strata_cfg.engine_type = "strata".to_string();
    strata_cfg.model_file = "/models/model.gguf".to_string();

    let mut poly_cfg = server_config_defaults();
    poly_cfg.vision = true;
    poly_cfg.engine_type = "polystrata".to_string();
    poly_cfg.model_file = "/models/model.gguf".to_string();

    let strata_json = build_polystrata_config(&strata_cfg);
    let poly_json = build_polystrata_config(&poly_cfg);

    // Vision objects should be identical (same model_file, same defaults)
    assert_eq!(strata_json["vision"], poly_json["vision"]);
}
