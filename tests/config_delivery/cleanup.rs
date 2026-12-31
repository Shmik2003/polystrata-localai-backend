//! Config delivery temp file cleanup test.

use super::make_strata_config;
use strata_localai_backend::server_manager::write_config_to_temp;

#[tokio::test]
async fn config_delivery_temp_file_exists_and_cleaned_up() {
    let config = make_strata_config();
    let json = strata_localai_backend::server_manager::build_polystrata_config(&config);
    let (tmpfile, path) = write_config_to_temp(&json).unwrap();

    // File exists
    assert!(std::path::Path::new(&path).exists());

    // File contains valid JSON
    let content = std::fs::read_to_string(&path).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&content).unwrap();
    assert_eq!(parsed["model_name"], "qwen3.8");

    // File is cleaned up after drop
    drop(tmpfile);
    assert!(!std::path::Path::new(&path).exists());
}
