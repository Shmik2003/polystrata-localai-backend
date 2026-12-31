use super::*;

#[test]
fn defaults_set_all_fields() {
    let c = server_config_defaults();
    assert_eq!(c.port, 8080);
    assert_eq!(c.engine, "strata");
    assert_eq!(c.engine_type, "strata");
    assert_eq!(c.host, "127.0.0.1");
    assert!(!c.vision);
    assert_eq!(c.context_length, 8192);
}

#[test]
fn builder_overrides_only_called_fields() {
    let c = ServerConfig::builder()
        .engine("polystrata")
        .engine_type("polystrata")
        .port(9000)
        .build();
    assert_eq!(c.engine, "polystrata");
    assert_eq!(c.port, 9000);
    // Untouched fields keep defaults.
    assert_eq!(c.context_length, 8192);
}

#[test]
fn model_options_helper_builds_proto() {
    let opts = model_options("m", "/p", &["port:9000", "host:127.0.0.1"]);
    assert_eq!(opts.model, "m");
    assert_eq!(opts.model_file, "/p/m");
    assert_eq!(
        opts.options,
        vec!["port:9000".to_string(), "host:127.0.0.1".to_string()]
    );
}
