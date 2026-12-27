//! Tokenizer extraction helpers.

use tracing::info;

use crate::error::BridgeError;

/// Status returned by [`ensure_tokenizer_dir`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenDirStatus {
    /// The directory already existed before the call.
    AlreadyExists,
    /// The directory was created during the call.
    Created,
}

/// Ensure the tokenizer directory exists, creating it (and parents) if necessary.
///
/// If the directory already exists, returns `Ok(TokenDirStatus::AlreadyExists)`
/// without side effects. Otherwise, creates the full directory tree using
/// `create_dir_all`, logs the creation, and returns `Ok(TokenDirStatus::Created)`.
#[must_use = "result must be handled — failed directory creation breaks server startup"]
pub fn ensure_tokenizer_dir(dir: &std::path::Path) -> Result<TokenDirStatus, BridgeError> {
    if dir.exists() {
        Ok(TokenDirStatus::AlreadyExists)
    } else {
        std::fs::create_dir_all(dir).map_err(|e| {
            BridgeError::TokenizerDirCreate(format!(
                "Failed to create tokenizer directory '{}': {e}",
                dir.display()
            ))
        })?;
        info!(
            tokenizer_dir = %dir.display(),
            "Created tokenizer directory"
        );
        Ok(TokenDirStatus::Created)
    }
}

/// Locate the `strata_tokenizer.py` script.
///
/// Search order:
/// 1. `CARGO_MANIFEST_DIR/polystrata/tools/strata_tokenizer.py`
/// 2. `CARGO_MANIFEST_DIR/tools/strata_tokenizer.py`
/// 3. `polystrata/tools/strata_tokenizer.py` (relative to CWD)
/// 4. `tools/strata_tokenizer.py` (relative to CWD)
pub(super) fn locate_tokenizer_script() -> std::path::PathBuf {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();

    // Try relative to CARGO_MANIFEST_DIR first (most reliable in build contexts)
    if let Ok(cargo_manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let base = std::path::PathBuf::from(cargo_manifest);
        candidates.push(base.join("polystrata/terminal/tools/strata_tokenizer.py"));
        candidates.push(base.join("polystrata/tools/strata_tokenizer.py"));
        candidates.push(base.join("tools/strata_tokenizer.py"));
    }

    // Then try relative to current working directory
    candidates.push(std::path::PathBuf::from(
        "polystrata/terminal/tools/strata_tokenizer.py",
    ));
    candidates.push(std::path::PathBuf::from(
        "polystrata/tools/strata_tokenizer.py",
    ));
    candidates.push(std::path::PathBuf::from("tools/strata_tokenizer.py"));

    for candidate in &candidates {
        if candidate.exists() {
            return candidate.clone();
        }
    }

    // Fallback: expect in tools/ relative to CWD
    std::path::PathBuf::from("tools/strata_tokenizer.py")
}

/// Extract tokenizer metadata from a GGUF file into a tokenizer directory.
///
/// Spawns `strata_tokenizer.py extract <gguf_path> <tokenizer_dir>` and waits
/// for completion. Verifies that `vocab.json` exists in the target directory
/// as a completion marker.
///
/// Returns:
///   - Ok(()) on success
///   - `Err(BridgeError::TokenizerExtract`(...)) on failure
#[must_use = "result must be handled — failed extraction breaks server startup"]
pub async fn extract_tokenizer_from_gguf(
    gguf_path: &str,
    tokenizer_dir: &str,
) -> Result<(), BridgeError> {
    let gguf_path = std::path::Path::new(gguf_path);
    let tokenizer_dir = std::path::Path::new(tokenizer_dir);

    if !gguf_path.exists() {
        return Err(BridgeError::TokenizerExtract(format!(
            "GGUF file not found: {}",
            gguf_path.display()
        )));
    }

    let script_path = locate_tokenizer_script();

    let output = tokio::process::Command::new("python3")
        .args([
            script_path.to_string_lossy().as_ref(),
            "--gguf",
            gguf_path.to_string_lossy().as_ref(),
            "--out",
            tokenizer_dir.to_string_lossy().as_ref(),
            "--check",
        ])
        .output()
        .await
        .map_err(|e| {
            BridgeError::TokenizerExtract(format!("Failed to spawn strata_tokenizer.py: {e}"))
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(BridgeError::TokenizerExtract(format!(
            "strata_tokenizer.py --gguf/--out failed (exit code {:?}): {}\nstdout: {}",
            output.status.code(),
            stderr,
            stdout
        )));
    }

    // Verify completion marker
    let vocab_path = tokenizer_dir.join("tokenizer").join("vocab.json");
    if !vocab_path.exists() {
        return Err(BridgeError::TokenizerExtract(
            "vocab.json not created after extraction".to_string(),
        ));
    }

    info!(
        gguf = %gguf_path.display(),
        tokenizer_dir = %tokenizer_dir.display(),
        "Tokenizer extraction completed"
    );

    Ok(())
}
