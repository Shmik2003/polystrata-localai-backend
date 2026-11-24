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

    // Verify vision is boolean false
    assert_eq!(json["vision"], false);
}
