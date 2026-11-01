//! Integration test for tokenizer extraction from GGUF.
//!
//! Requires a real GGUF file and strata_tokenizer.py to be accessible.
//! Skips automatically when GGUF is not available (CI-friendly).

/// Helper to find a test GGUF file.
/// Checks STRATA_TEST_GGUF env var, then common model locations.
fn find_test_gguf() -> Option<std::path::PathBuf> {
    if let Ok(path) = std::env::var("STRATA_TEST_GGUF") {
        let p = std::path::PathBuf::from(path);
        if p.exists() {
            return Some(p);
        }
    }
    // Common model locations
    for candidate in [
        "/data/models/qwen3.6-35b-a3b.gguf",
        "/models/qwen3.6-35b-a3b.gguf",
    ] {
        let p = std::path::PathBuf::from(candidate);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

#[tokio::test]
async fn extract_tokenizer_creates_vocab_json() {
    let gguf = find_test_gguf();
    let skip_msg = "Skipping: no test GGUF found (set STRATA_TEST_GGUF or place a GGUF at /data/models/)";

    let gguf_path = match gguf {
        Some(p) => p,
        None => {
            eprintln!("{skip_msg}");
            return;
        }
    };

    let out_dir = std::env::temp_dir().join("strata-test-tokenizer-integration");
    // Clean up from previous runs
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    // Call the function directly
    let result = strata_localai_backend::server_manager::config_builder::extract_tokenizer_from_gguf(
        gguf_path.to_str().unwrap(),
        out_dir.to_str().unwrap(),
    )
    .await;

    // Cleanup
    let _ = std::fs::remove_dir_all(&out_dir);

    // The test passes if vocab.json was created
    // In environments without the full Python setup, this may fail —
    // that's expected and the error message will indicate why.
    let vocab_path = out_dir.join("vocab.json");
    assert!(
        result.is_ok(),
        "Tokenizer extraction should succeed when Python deps are available: {result:?}"
    );
    assert!(
        vocab_path.exists(),
        "vocab.json should exist after successful extraction"
    );

    let vocab_path = out_dir.join("vocab.json");
    assert!(
        vocab_path.exists(),
        "vocab.json should exist after successful extraction"
    );
}
