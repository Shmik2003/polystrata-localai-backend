//! Tests for the vision-related engine args: the native `strata` engine reads
//! pictures only when started with `--vision` (engine/src/program/generate.cpp),
//! while `strata-poly` rejects unknown options and must never see the flag.

use super::super::common::{poly_config, strata_config};
use super::super::*;

fn args_of(json: &serde_json::Value) -> Vec<String> {
    json["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

#[test]
fn vision_strata_adds_flag_and_gpu_reserve() {
    // strata_config(): vision = true, engine_type = "strata" (default), gpu default true
    let config = strata_config();
    let json = build_polystrata_config(&config);
    let args = args_of(&json);
    assert!(args.contains(&"--vision".to_string()));
    let i = args
        .iter()
        .position(|a| a == "--vram-reserve-mib")
        .expect("GPU reserve");
    assert_eq!(args[i + 1], "700");
    // the vision object stays — the server needs it for the encoder
    assert!(json["vision"].is_object());
}

#[test]
fn vision_strata_cpu_mode_omits_reserve() {
    let mut config = strata_config();
    config.vision_gpu = Some(false);
    let json = build_polystrata_config(&config);
    let args = args_of(&json);
    assert!(args.contains(&"--vision".to_string()));
    assert!(!args.contains(&"--vram-reserve-mib".to_string()));
}

#[test]
fn vision_polystrata_omits_flag() {
    let mut config = poly_config();
    config.vision = true;
    let json = build_polystrata_config(&config);
    let args = args_of(&json);
    // strata-poly exits 2 on unknown options — it must never see --vision
    assert!(!args.contains(&"--vision".to_string()));
    assert!(!args.contains(&"--vram-reserve-mib".to_string()));
    assert!(json["vision"].is_object());
}

#[test]
fn vision_disabled_adds_nothing() {
    let mut config = strata_config();
    config.vision = false;
    let json = build_polystrata_config(&config);
    let args = args_of(&json);
    assert!(!args.contains(&"--vision".to_string()));
    assert!(!args.contains(&"--vram-reserve-mib".to_string()));
    assert_eq!(json["vision"], false);
}

#[test]
fn explicit_vram_reserve_is_not_duplicated() {
    let mut config = strata_config();
    config
        .raw_args
        .insert("vram_reserve_mib".to_string(), "500".to_string());
    let json = build_polystrata_config(&config);
    let args = args_of(&json);
    assert_eq!(
        args.iter().filter(|a| *a == "--vram-reserve-mib").count(),
        1
    );
    let i = args.iter().position(|a| a == "--vram-reserve-mib").unwrap();
    assert_eq!(args[i + 1], "500");
}
