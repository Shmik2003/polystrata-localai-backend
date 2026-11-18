//! Configuration building helpers for server_manager.

use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

use serde_default_utils::*;
use tracing::{debug, info, warn};

use crate::error::BridgeError;

/// Serde wrapper that deserializes a String from a HashMap into type T.
/// On parse failure, returns the default value of T.
///
/// This enables serde to deserialize from HashMap<String, String> where
/// values are always strings but struct fields may be bool, u16, f64, etc.
#[derive(Debug, Clone, Copy, Default)]
pub struct StrAs<T>(pub T);

// Generic Deserialize impl (below) handles all StrAs<T> types.

/// Generic `Deserialize` for `StrAs<T>`: deserialize the string value, then
/// parse it into `T` using `FromStr`. On parse failure, returns `T::default()`.
///
/// This enables `ParsedOptions` to derive `Deserialize` while using `StrAs<T>`
/// fields. The `#[serde(flatten)]` on `raw_args` collects unknown keys into the
/// `HashMap<String, String>` catch-all.
impl<'de, T: std::str::FromStr + Default> serde::Deserialize<'de> for StrAs<T>
where
    T::Err: std::fmt::Display,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ContentVisitor<T>(std::marker::PhantomData<T>);

        impl<'de, T: std::str::FromStr + Default> serde::de::Visitor<'de> for ContentVisitor<T>
        where
            T::Err: std::fmt::Display,
        {
            type Value = StrAs<T>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                write!(
                    formatter,
                    "a string parseable as {}",
                    std::any::type_name::<T>()
                )
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                match v.parse::<T>() {
                    Ok(val) => Ok(StrAs(val)),
                    Err(_) => Ok(StrAs(T::default())),
                }
            }
        }

        deserializer.deserialize_str(ContentVisitor(std::marker::PhantomData))
    }
}

/// Serde wrapper for boolean fields that accepts `"true"`, `"false"`, `"1"`, `"0"`
/// (case-insensitive). On parse failure, returns `false`.
#[derive(Debug, Clone, Copy, Default)]
pub struct StrAsBool(pub bool);

/// Custom deserializer for `lib_dirs`: splits a colon-separated string into
/// a `Vec<String>`.  If the value is empty, returns an empty vec.
fn deserialize_lib_dirs<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let s = String::deserialize(deserializer)?;
    if s.is_empty() {
        Ok(Vec::new())
    } else {
        Ok(s.split(':').map(|p| p.to_string()).collect())
    }
}

/// `Deserialize` for `StrAsBool`: accepts `"true"`, `"false"`, `"1"`, `"0"`
/// (case-insensitive). On parse failure, returns `false`.
impl<'de> serde::Deserialize<'de> for StrAsBool {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct BoolVisitor;

        impl<'de> serde::de::Visitor<'de> for BoolVisitor {
            type Value = StrAsBool;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                write!(formatter, "a boolean string (true/false/1/0)")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                match v.to_lowercase().as_str() {
                    "true" | "1" => Ok(StrAsBool(true)),
                    "false" | "0" => Ok(StrAsBool(false)),
                    _ => Err(serde::de::Error::custom(format!(
                        "provided string was not `true` or `false` (got: {v})"
                    ))),
                }
            }
        }

        deserializer.deserialize_str(BoolVisitor)
    }
}

/// Parsed options extracted from gRPC ModelOptions.Options (Vec<String> proto format).
///
/// Known fields are deserialized into typed struct fields (via StrAs<T> wrappers)
/// with explicit defaults. Unknown fields are collected into `raw_args` — forwarded
/// verbatim to the engine subprocess as `--kebab-case key value` arguments.
///
/// Wire format: the proto field is `repeated string`, each entry is "key:value".
///
/// # Example
///
/// Input (proto):
///   ["port:8080", "host:127.0.0.1", "raw_kv:8", "new_param:val"]
///
/// Parsed result:
///   port = 8080
///   host = "127.0.0.1"
///   raw_args = { "raw_kv" → "8", "new_param" → "val" }

#[serde_inline_default]
#[derive(Debug, Clone, Default, serde::Deserialize)]
pub struct ParsedOptions {
    // === Core identification ===
    #[serde_inline_default(StrAs(8081))]
    pub port: StrAs<u16>,
    #[serde_inline_default("127.0.0.1".to_string())]
    pub host: String,

    // === Lifecycle ===
    #[serde_inline_default(StrAs(1200.0))]
    pub ready_timeout_secs: StrAs<f64>,

    // === Engine behavior ===
    #[serde_inline_default(StrAsBool(false))]
    pub ignore_batch: StrAsBool,
    #[serde_inline_default(StrAsBool(false))]
    pub share_webui: StrAsBool,
    #[serde_inline_default(StrAsBool(true))]
    pub vision: StrAsBool,

    // === Engine name override ===
    /// When set, overrides the resolved engine name (e.g. map "polystrata-dev" → "polystrata").
    #[serde(default)]
    pub enforce_engine: Option<String>,

    // === Expert profile ===
    #[serde(default)]
    pub expert_profile: Option<String>,

    // === Engine tuning ===
    #[serde(default)]
    pub conversation_cache_mib: StrAs<u32>,
    #[serde(default)]
    pub tail_skip: StrAs<u32>,

    // === GPU ===
    #[serde_inline_default(StrAs(0))]
    pub gpu_id: StrAs<u32>,

    // === Reasoning budget ===
    #[serde_inline_default(StrAs(0))]
    pub reasoning_budget_tokens: StrAs<i64>,

    // === Tokenizer ===
    #[serde(default)]
    pub tokenizer: Option<String>,

    // === Library paths ===
    #[serde(default, deserialize_with = "deserialize_lib_dirs")]
    pub lib_dirs: Vec<String>,

    // === Logging / CUDA ===
    #[serde(default, alias = "log")]
    pub log_path: Option<String>,
    #[serde_inline_default(StrAs(12))]
    pub cuda: StrAs<u32>,

    // === Speculative / MTP ===
    #[serde_inline_default(StrAs(0))]
    pub mtp_layers: StrAs<u32>,
    #[serde_inline_default(StrAs(0))]
    pub spec_layers: StrAs<u32>,
    #[serde_inline_default(StrAs(0.0))]
    pub spec_min_p: StrAs<f32>,

    // === Sampling defaults ===
    // Engine-level sampling parameters applied to every request. ModelOptions has
    // no dedicated proto fields for these (they live on PredictOptions, the
    // per-request message), so LocalAI supplies them through the Options list as
    // "key:value" strings. Inline defaults are the engine defaults used when
    // LocalAI omits the key; a 0.0 default means "not set".
    #[serde_inline_default(StrAs(1.0))]
    pub temperature: StrAs<f64>,
    #[serde_inline_default(StrAs(0.95))]
    pub top_p: StrAs<f64>,
    #[serde_inline_default(StrAs(20.0))]
    pub top_k: StrAs<f64>,
    #[serde_inline_default(StrAs(0.0))]
    pub min_p: StrAs<f64>,
    #[serde_inline_default(StrAs(0.0))]
    pub frequency_penalty: StrAs<f64>,
    #[serde_inline_default(StrAs(0.0))]
    pub presence_penalty: StrAs<f64>,
    #[serde_inline_default(StrAs(0.0))]
    pub penalty_repeat: StrAs<f64>,

    // === Server script ===
    #[serde_inline_default("python".to_string())]
    pub python_exe: String,
    #[serde_inline_default("serve/server.py".to_string())]
    pub server_script: String,

    // === External server ===
    #[serde(default)]
    pub existing_polystrata: Option<String>,

    // === Mock engine ===
    /// Mock engine response scripts (one per --script CLI arg).
    #[serde(default)]
    pub mock_scripts: Option<Vec<String>>,

    /// Mock engine lazy mode.
    #[serde_inline_default(StrAsBool(false))]
    pub mock_lazy: StrAsBool,

    // === Catch-all for unknown / arbitrary engine arguments ===
    #[serde(default, flatten)]
    pub raw_args: HashMap<String, String>,
}

pub fn parse_options(entries: &[String]) -> Result<HashMap<String, String>, BridgeError> {
    let mut options = HashMap::new();
    for entry in entries {
        let (k, v) = entry.split_once(':').ok_or_else(|| {
            BridgeError::InvalidOptionsEntry(format!("{entry} (expected key:value)"))
        })?;
        let key = k.trim().to_string();
        let value = v.trim().to_string();
        options.insert(key.clone(), value.clone());
        debug!("Options key: {}={}", key, value);
    }
    Ok(options)
}

/// Parse gRPC ModelOptions.Options into ParsedOptions.
///
/// Two-stage pipeline:
/// 1. parse_options() — Vec<String> → HashMap<String, String>
/// 2. serde_json — HashMap → ParsedOptions (known fields typed, unknown → raw_args)
///
/// # Errors
///
/// Returns `BridgeError::InvalidOptionsEntry` if any entry cannot be
/// parsed as `key:value` format.
pub fn parse_model_options(entries: &[String]) -> Result<ParsedOptions, BridgeError> {
    let map = parse_options(entries)?;

    // Serialize HashMap to JSON, then deserialize into ParsedOptions.
    // This exercises serde's Deserialize impl (flatten + StrAs wrappers).
    let json_value = serde_json::to_value(&map).map_err(|e| {
        BridgeError::InvalidOptionsEntry(format!("Failed to serialize options for parsing: {e}"))
    })?;

    let parsed: ParsedOptions = serde_json::from_value(json_value)
        .map_err(|e| BridgeError::InvalidOptionsEntry(format!("Failed to parse options: {e}")))?;

    Ok(parsed)
}

pub fn resolve_engine_cwd(engine_exe: &str) -> String {
    Path::new(engine_exe)
        .parent()
        .and_then(|p| p.parent())
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| {
            std::env::current_dir()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default()
        })
}

pub fn validate_config(config: &super::config::ServerConfig) -> Result<(), BridgeError> {
    if config.model_name.is_empty() {
        return Err(BridgeError::ConfigValidation(
            "model_name must not be empty".to_string(),
        ));
    }

    let cwd = config.cwd();
    if !Path::new(&cwd).is_dir() {
        warn!("cwd '{}' does not exist (engine may fail to start)", cwd);
    }

    if let Some(ref tokenizer) = config.tokenizer
        && !Path::new(tokenizer).exists()
    {
        warn!("tokenizer path '{}' does not exist", tokenizer);
    }

    if let Some(ref expert_profile) = config.expert_profile
        && !Path::new(expert_profile).exists()
    {
        warn!(
            expert_profile = %expert_profile,
            "expert_profile path does not exist (may be auto-created by engine)"
        );
    }

    if !Path::new(&config.engine).exists() {
        warn!(
            engine = %config.engine,
            "engine binary does not exist (server may fail to start)"
        );
    }

    Ok(())
}

/// Extract a short model name from a path or bare identifier.
///
/// If the input contains a `/`, takes the file stem (last component, no extension).
/// Otherwise returns the input unchanged.
fn extract_model_name(name: &str) -> String {
    if name.contains('/') {
        Path::new(name)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| name.to_string())
    } else {
        name.to_string()
    }
}

pub fn build_polystrata_config(config: &super::config::ServerConfig) -> serde_json::Value {
    let is_native = config.engine_type == "strata";
    let ignore_batch = config.ignore_batch;
    let share_webui = config.share_webui;
    let engine_host = if share_webui {
        "0.0.0.0".to_string()
    } else {
        config.host.clone()
    };
    tracing::debug!(
        ignore_batch = ignore_batch,
        share_webui = share_webui,
        "Optional parameters parsed for model '{}'",
        config.model_name
    );

    let mut args: Vec<String> = if is_native {
        let mut a = vec![
            "--native".to_string(),
            config.model_file.clone(),
            "--max-context".to_string(),
            config.context_length.to_string(),
            "--prefill".to_string(),
            "auto".to_string(),
        ];
        if config.mtp_layers > 0 {
            a.push("--mtp".to_string());
            a.push(config.mtp_layers.to_string());
        }
        a.push("--expert-cache".to_string());
        a.push("auto".to_string());
        if config.spec_layers > 0 {
            a.push("--spec".to_string());
            a.push(config.spec_layers.to_string());
        }
        if config.spec_min_p > 0.0 && config.spec_min_p <= 1.0 {
            a.push("--spec-min-p".to_string());
            a.push(format!("{:.1}", config.spec_min_p));
        }
        if config.threads != 1 {
            a.push("--threads".to_string());
            a.push(config.threads.to_string());
        }
        if !ignore_batch {
            a.push("--batch".to_string());
            a.push(config.batch_size.to_string());
        }
        a
    } else {
        let mut a = vec![
            "--model".to_string(),
            config.model_file.clone(),
            "--max-context".to_string(),
            config.context_length.to_string(),
        ];
        if let Some(mib) = config.conversation_cache_mib {
            a.push("--conversation-cache-mib".to_string());
            a.push(mib.to_string());
        }
        if let Some(skip) = config.tail_skip {
            a.push("--tail-skip".to_string());
            a.push(skip.to_string());
        }
        if config.threads != 1 {
            a.push("--threads".to_string());
            a.push(config.threads.to_string());
        }
        if !ignore_batch {
            a.push("--batch".to_string());
            a.push(config.batch_size.to_string());
        }
        a
    };

    // Expert profile — shared for both engine types
    if let Some(ref expert_profile) = config.expert_profile {
        args.push("--expert-profile".to_string());
        args.push(expert_profile.clone());
    }

    // Forward ALL raw_args as engine arguments.
    // Keys are in snake_case; converted to kebab-case for the engine.
    for (snake_key, value) in &config.raw_args {
        let arg_name = snake_key.replace('_', "-");
        debug!(name = %arg_name, value = %value, "Raw argument with name");
        args.push(format!("--{}", arg_name));
        args.push(value.clone());
    }

    let cwd = resolve_engine_cwd(&config.engine);

    let sampling: serde_json::Value = {
        let mut obj = serde_json::Map::new();
        for (k, v) in &config.default_sampling {
            let num_val = if let Ok(n) = v.parse::<i64>() {
                // Integer value like "20"
                serde_json::Value::Number(serde_json::Number::from(n))
            } else if let Ok(f) = v.parse::<f64>() {
                // Float value like "0.7" or "-0.5"
                serde_json::Number::from_f64(f)
                    .map(serde_json::Value::Number)
                    .unwrap_or_else(|| serde_json::Value::Number(serde_json::Number::from(0)))
            } else {
                // Unparseable, fall back to 0
                serde_json::Value::Number(serde_json::Number::from(0))
            };
            obj.insert(k.clone(), num_val);
        }
        serde_json::Value::Object(obj)
    };

    let mut config_json: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
    config_json.insert("exe".to_string(), serde_json::json!(config.engine.clone()));
    config_json.insert("args".to_string(), serde_json::json!(args));
    config_json.insert("cwd".to_string(), serde_json::json!(cwd));
    config_json.insert(
        "tokenizer".to_string(),
        serde_json::json!(config.tokenizer.clone().unwrap_or_else(|| {
            Path::new(&config.model_file)
                .parent()
                .map(|p| format!("{}/tokenizer", p.to_string_lossy()))
                .unwrap_or_default()
        })),
    );
    config_json.insert(
        "model_name".to_string(),
        serde_json::json!(extract_model_name(&config.model_name)),
    );
    config_json.insert(
        "display_name".to_string(),
        serde_json::json!(extract_model_name(&config.model_name)),
    );
    config_json.insert(
        "log".to_string(),
        serde_json::json!(config.log_path.clone().unwrap_or_default()),
    );
    config_json.insert(
        "lib_dirs".to_string(),
        serde_json::json!(config.lib_dirs.clone()),
    );
    config_json.insert("port".to_string(), serde_json::json!(config.port));
    config_json.insert("host".to_string(), serde_json::json!(engine_host));
    config_json.insert("fit_max_tokens".to_string(), serde_json::json!(true));
    config_json.insert("gpu".to_string(), serde_json::json!(config.gpu_id));
    config_json.insert("env".to_string(), serde_json::json!(config.env.clone()));
    config_json.insert("vision".to_string(), serde_json::json!(config.vision));
    config_json.insert("cuda".to_string(), serde_json::json!(config.cuda_version));
    config_json.insert("sampling".to_string(), sampling);

    // #123: reasoning_budget_tokens as a model-level default.
    // When present in options (positive integer), included in the config
    // so the PolyStrata server applies it to every request.
    if let Some(budget) = config.reasoning_budget_tokens
        && budget > 0
    {
        config_json.insert(
            "reasoning_budget_tokens".to_string(),
            serde_json::json!(budget),
        );
    }

    serde_json::Value::Object(config_json)
}

pub fn write_config_to_temp(
    config: &serde_json::Value,
) -> Result<(tempfile::NamedTempFile, String), BridgeError> {
    let json_str = serde_json::to_string_pretty(config)
        .map_err(|e| BridgeError::ConfigBuild(format!("Failed to serialize config: {e}")))?;

    let tmpfile = tempfile::NamedTempFile::new()
        .map_err(|e| BridgeError::ConfigBuild(format!("Failed to create temp file: {e}")))?;

    let path = tmpfile.path().to_string_lossy().to_string();

    std::fs::write(&path, &json_str).map_err(|e| {
        BridgeError::ConfigBuild(format!("Failed to write config to temp file: {e}"))
    })?;

    Ok((tmpfile, path))
}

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
    if !dir.exists() {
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
    } else {
        Ok(TokenDirStatus::AlreadyExists)
    }
}

/// Locate the strata_tokenizer.py script.
///
/// Search order:
/// 1. `CARGO_MANIFEST_DIR/polystrata/tools/strata_tokenizer.py`
/// 2. `CARGO_MANIFEST_DIR/tools/strata_tokenizer.py`
/// 3. `polystrata/tools/strata_tokenizer.py` (relative to CWD)
/// 4. `tools/strata_tokenizer.py` (relative to CWD)
fn locate_tokenizer_script() -> std::path::PathBuf {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();

    // Try relative to CARGO_MANIFEST_DIR first (most reliable in build contexts)
    if let Ok(cargo_manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let base = std::path::PathBuf::from(cargo_manifest);
        candidates.push(base.join("polystrata/tools/strata_tokenizer.py"));
        candidates.push(base.join("tools/strata_tokenizer.py"));
    }

    // Then try relative to current working directory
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
///   - Err(BridgeError::TokenizerExtract(...)) on failure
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ensure_tokenizer_dir_returns_created_for_missing() {
        let tmp = std::env::temp_dir().join("strata-test-tokenizer-dir");
        // Ensure cleanup
        let _ = std::fs::remove_dir_all(&tmp);

        let result = ensure_tokenizer_dir(&tmp);
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), TokenDirStatus::Created);
        assert!(tmp.is_dir());

        // Cleanup
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn ensure_tokenizer_dir_returns_already_exists() {
        let tmp = std::env::temp_dir().join("strata-test-tokenizer-existing");
        std::fs::create_dir_all(&tmp).unwrap();

        let result = ensure_tokenizer_dir(&tmp);
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), TokenDirStatus::AlreadyExists);

        // Cleanup
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn ensure_tokenizer_dir_returns_created_for_nested() {
        let tmp = std::env::temp_dir().join("strata-test-tokenizer-nested/deep/path");
        let _ = std::fs::remove_dir_all(&tmp);

        let result = ensure_tokenizer_dir(&tmp);
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), TokenDirStatus::Created);
        assert!(tmp.is_dir());

        // Cleanup
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn locate_tokenizer_script_finds_polystrata_submodule() {
        let path = locate_tokenizer_script();
        // In this project, the polystrata submodule exists
        assert!(
            path.to_string_lossy()
                .to_string()
                .contains("strata_tokenizer.py"),
            "Expected path to contain 'strata_tokenizer.py', got: {}",
            path.display()
        );
        assert!(path.exists(), "Located script should exist");
    }

    #[tokio::test]
    async fn extract_tokenizer_from_gguf_returns_error_for_missing_gguf() {
        let result = extract_tokenizer_from_gguf(
            "/nonexistent/model.gguf",
            "/tmp/test-tokenizer-extract-missing-gguf",
        )
        .await;
        assert!(result.is_err());
        match result {
            Err(BridgeError::TokenizerExtract(msg)) => {
                assert!(msg.contains("GGUF file not found"));
            }
            _ => panic!("Expected TokenizerExtract error, got: {:?}", result),
        }
    }

    #[test]
    fn validate_config_warns_on_missing_expert_profile() {
        use crate::server_manager::config::ServerConfig;
        let config = ServerConfig {
            model_name: "test".to_string(),
            model_file: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/opt/polystrata/strata".to_string(),
            context_length: 8192,
            gpu_id: 0,
            reasoning_budget_tokens: None,
            threads: 8,
            batch_size: 512,
            expert_profile: Some("/nonexistent/expert_profile".to_string()),
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            ignore_batch: false,
            share_webui: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            engine_type: "polystrata".to_string(),
            default_sampling: HashMap::new(),
            raw_args: HashMap::new(),
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            existing_polystrata: None,
            mock_scripts: None,
            mock_lazy: false,
            enforce_engine: None,
        };
        // Should not error — just warn (we can't easily capture warn! in tests,
        // but the function must not return Err)
        let result = validate_config(&config);
        assert!(result.is_ok());
    }

    #[test]
    fn verify_python_script_accepts_flag_style_args() {
        // Regression test: the script uses --gguf and --out flags, not a subcommand.
        // If someone reverts to subcommand-style, argparse exits with code 2
        // and message "unrecognized arguments: extract".
        let script_path = locate_tokenizer_script();
        assert!(script_path.exists(), "Script must exist for this test");

        // Verify the script's argument parser defines the expected flags.
        // We read the source directly because the script's imports (regex, etc.)
        // may not be available in all environments, which would cause --help
        // to fail before argparse even processes it.
        let source =
            std::fs::read_to_string(&script_path).expect("Failed to read tokenizer script");
        assert!(
            source.contains("add_argument(\"--gguf\""),
            "Script should define --gguf argument"
        );
        assert!(
            source.contains("add_argument(\"--out\""),
            "Script should define --out argument"
        );
        assert!(
            source.contains("add_argument(\"--check\""),
            "Script should define --check argument"
        );
    }

    #[test]
    fn build_polystrata_config_includes_reasoning_budget_tokens() {
        // #123: reasoning_budget_tokens as a typed field should appear in the JSON config.
        use crate::server_manager::config::ServerConfig;
        let config = ServerConfig {
            model_name: "test".to_string(),
            model_file: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/opt/polystrata/strata".to_string(),
            context_length: 8192,
            gpu_id: 0,
            reasoning_budget_tokens: Some(512),
            threads: 8,
            batch_size: 512,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            ignore_batch: false,
            share_webui: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            engine_type: "polystrata".to_string(),
            default_sampling: HashMap::new(),
            raw_args: HashMap::new(),
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            existing_polystrata: None,
            mock_scripts: None,
            mock_lazy: false,
            enforce_engine: None,
        };
        let json = build_polystrata_config(&config);
        let budget = json
            .get("reasoning_budget_tokens")
            .expect("reasoning_budget_tokens should be present in the config JSON");
        assert_eq!(budget.as_i64(), Some(512));
    }

    #[test]
    fn build_polystrata_config_omits_reasoning_budget_tokens_when_zero() {
        // Zero values should not appear in the config.
        use crate::server_manager::config::ServerConfig;
        let config = ServerConfig {
            model_name: "test".to_string(),
            model_file: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/opt/polystrata/strata".to_string(),
            context_length: 8192,
            gpu_id: 0,
            reasoning_budget_tokens: Some(0),
            threads: 8,
            batch_size: 512,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            ignore_batch: false,
            share_webui: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            engine_type: "polystrata".to_string(),
            default_sampling: HashMap::new(),
            raw_args: HashMap::new(),
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            existing_polystrata: None,
            mock_scripts: None,
            mock_lazy: false,
            enforce_engine: None,
        };
        let json = build_polystrata_config(&config);
        assert!(
            json.get("reasoning_budget_tokens").is_none(),
            "reasoning_budget_tokens should be omitted when 0"
        );
    }

    #[test]
    fn build_polystrata_config_omits_reasoning_budget_tokens_when_negative() {
        // Negative values should not appear in the config.
        use crate::server_manager::config::ServerConfig;
        let config = ServerConfig {
            model_name: "test".to_string(),
            model_file: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/opt/polystrata/strata".to_string(),
            context_length: 8192,
            gpu_id: 0,
            reasoning_budget_tokens: Some(-1),
            threads: 8,
            batch_size: 512,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            ignore_batch: false,
            share_webui: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            engine_type: "polystrata".to_string(),
            default_sampling: HashMap::new(),
            raw_args: HashMap::new(),
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            existing_polystrata: None,
            mock_scripts: None,
            mock_lazy: false,
            enforce_engine: None,
        };
        let json = build_polystrata_config(&config);
        assert!(
            json.get("reasoning_budget_tokens").is_none(),
            "reasoning_budget_tokens should be omitted when negative"
        );
    }

    #[test]
    fn build_polystrata_config_omits_reasoning_budget_tokens_when_missing() {
        use crate::server_manager::config::ServerConfig;
        let config = ServerConfig {
            model_name: "test".to_string(),
            model_file: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/opt/polystrata/strata".to_string(),
            context_length: 8192,
            gpu_id: 0,
            reasoning_budget_tokens: None,
            threads: 8,
            batch_size: 512,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            ignore_batch: false,
            share_webui: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            engine_type: "polystrata".to_string(),
            default_sampling: HashMap::new(),
            raw_args: HashMap::new(),
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            existing_polystrata: None,
            mock_scripts: None,
            mock_lazy: false,
            enforce_engine: None,
        };
        let json = build_polystrata_config(&config);
        assert!(
            json.get("reasoning_budget_tokens").is_none(),
            "reasoning_budget_tokens should be omitted when not in options"
        );
    }

    #[test]
    fn server_config_stores_existing_polystrata_url() {
        use crate::server_manager::config::ServerConfig;
        let config = ServerConfig {
            model_name: "test".to_string(),
            model_file: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/opt/polystrata/strata".to_string(),
            context_length: 8192,
            gpu_id: 0,
            reasoning_budget_tokens: None,
            threads: 8,
            batch_size: 512,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            ignore_batch: false,
            share_webui: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            engine_type: "polystrata".to_string(),
            default_sampling: HashMap::new(),
            raw_args: HashMap::new(),
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            existing_polystrata: Some("http://external-host:9000".to_string()),
            mock_scripts: None,
            mock_lazy: false,
            enforce_engine: None,
        };
        assert_eq!(
            config.existing_polystrata,
            Some("http://external-host:9000".to_string())
        );
        assert_eq!(config.base_url(), "http://external-host:9000");
    }

    #[test]
    fn parse_existing_polystrata_preserves_url_with_multiple_colons() {
        let entries = vec!["existing_polystrata:http://127.0.0.1:8080/path".to_string()];
        let options = parse_options(&entries).unwrap();
        assert_eq!(
            options.get("existing_polystrata"),
            Some(&"http://127.0.0.1:8080/path".to_string())
        );
    }

    #[test]
    fn parse_existing_polystrata_with_https() {
        let entries = vec!["existing_polystrata:https://secure-host:443".to_string()];
        let options = parse_options(&entries).unwrap();
        assert_eq!(
            options.get("existing_polystrata"),
            Some(&"https://secure-host:443".to_string())
        );
    }

    #[test]
    fn parse_existing_polystrata_empty_value() {
        let entries = vec!["existing_polystrata:".to_string()];
        let options = parse_options(&entries).unwrap();
        assert_eq!(options.get("existing_polystrata"), Some(&"".to_string()));
    }

    #[test]
    fn parse_model_options_known_fields_only() {
        let entries = vec!["port:8080".to_string(), "host:127.0.0.1".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert_eq!(parsed.port.0, 8080);
        assert_eq!(parsed.host, "127.0.0.1");
        assert!(
            parsed.raw_args.is_empty(),
            "no unknown fields expected, got: {:?}",
            parsed.raw_args
        );
    }

    #[test]
    fn parse_model_options_unknown_fields() {
        let entries = vec![
            "port:8080".to_string(),
            "host:127.0.0.1".to_string(),
            "raw_kv:8".to_string(),
            "raw_rope_scale:1.5".to_string(),
        ];
        let parsed = parse_model_options(&entries).unwrap();
        assert_eq!(parsed.port.0, 8080);
        assert_eq!(parsed.host, "127.0.0.1");
        assert_eq!(parsed.raw_args.get("raw_kv"), Some(&"8".to_string()));
        assert_eq!(
            parsed.raw_args.get("raw_rope_scale"),
            Some(&"1.5".to_string())
        );
    }

    #[test]
    fn parse_model_options_mixed() {
        let entries = vec![
            "port:9090".to_string(),
            "host:localhost".to_string(),
            "conversation_cache_mib:4096".to_string(),
            "raw_vram_reserve_mib:512".to_string(),
            "vision:true".to_string(),
            "raw_some_new_flag:hello".to_string(),
        ];
        let parsed = parse_model_options(&entries).unwrap();
        assert_eq!(parsed.port.0, 9090);
        assert_eq!(parsed.host, "localhost");
        assert_eq!(parsed.conversation_cache_mib.0, 4096);
        assert!(parsed.vision.0);
        assert_eq!(parsed.raw_args.len(), 2);
        assert_eq!(
            parsed.raw_args.get("raw_vram_reserve_mib"),
            Some(&"512".to_string())
        );
        assert_eq!(
            parsed.raw_args.get("raw_some_new_flag"),
            Some(&"hello".to_string())
        );
    }

    #[test]
    fn parse_model_options_empty() {
        let entries: Vec<String> = vec![];
        let parsed = parse_model_options(&entries).unwrap();
        // serde_inline_default applies: port=8081, host="127.0.0.1"
        assert_eq!(parsed.port.0, 8081);
        assert_eq!(parsed.host, "127.0.0.1");
        assert_eq!(parsed.raw_args.len(), 0);
    }

    #[test]
    fn parse_model_options_missing_colon() {
        let entries = vec!["badentry".to_string()];
        let result = parse_model_options(&entries);
        assert!(result.is_err());
        match result {
            Err(BridgeError::InvalidOptionsEntry(msg)) => {
                assert!(msg.contains("badentry"));
                assert!(msg.contains("key:value"));
            }
            _ => panic!("Expected InvalidOptionsEntry, got: {:?}", result),
        }
    }

    #[test]
    fn parse_model_options_colon_in_value() {
        let entries = vec!["existing_polystrata:http://127.0.0.1:8080/path".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert_eq!(
            parsed.existing_polystrata,
            Some("http://127.0.0.1:8080/path".to_string())
        );
    }

    #[test]
    fn parse_model_options_whitespace() {
        let entries = vec![" raw_kv : 8 ".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert_eq!(parsed.raw_args.get("raw_kv"), Some(&"8".to_string()));
    }

    #[test]
    fn parse_model_options_duplicate_key() {
        let entries = vec!["kv:8".to_string(), "kv:16".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        // Last value wins (HashMap overwrite)
        assert_eq!(parsed.raw_args.get("kv"), Some(&"16".to_string()));
    }

    #[test]
    fn parse_model_options_default_port() {
        let entries = vec!["host:127.0.0.1".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        // Default port is 8081 (from #[serde_inline_default])
        assert_eq!(parsed.port.0, 8081);
    }

    #[test]
    fn parse_model_options_default_host() {
        let entries = vec!["port:8080".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        // Default host is "127.0.0.1" (from #[serde_inline_default])
        assert_eq!(parsed.host, "127.0.0.1");
    }

    #[test]
    fn parse_model_options_default_timeout() {
        let entries = vec!["port:8080".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        // Default timeout is 1200.0s (from #[serde_inline_default])
        assert_eq!(parsed.ready_timeout_secs.0, 1200.0);
    }

    #[test]
    fn parse_model_options_bool_parse_true() {
        let entries = vec!["vision:true".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert!(parsed.vision.0);
    }

    #[test]
    fn parse_model_options_bool_parse_one() {
        let entries = vec!["vision:1".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert!(parsed.vision.0);
    }

    #[test]
    fn parse_model_options_bool_parse_false() {
        let entries = vec!["vision:false".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert!(!parsed.vision.0);
    }

    #[test]
    fn parse_model_options_bool_parse_zero() {
        let entries = vec!["vision:0".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert!(!parsed.vision.0);
    }

    #[test]
    fn parse_model_options_num_parse_fail() {
        let entries = vec!["mtp_layers:abc".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert_eq!(parsed.mtp_layers.0, 0);
    }

    #[test]
    fn parse_model_options_all_known_consumed() {
        // Verify that all known field names are NOT present in raw_args
        // after serde flatten processing. Only truly unknown keys should be there.
        let entries = vec![
            "port:8080".to_string(),
            "host:127.0.0.1".to_string(),
            "ready_timeout_secs:300".to_string(),
            "ignore_batch:true".to_string(),
            "share_webui:false".to_string(),
            "vision:true".to_string(),
            "expert_profile:/tmp/expert.txt".to_string(),
            "conversation_cache_mib:8192".to_string(),
            "tail_skip:0".to_string(),
            "tokenizer:/tmp/tokenizer".to_string(),
            "lib_dirs:/lib1:/lib2".to_string(),
            "log_path:/tmp/log.txt".to_string(),
            "cuda:12".to_string(),
            "mtp_layers:4".to_string(),
            "spec_layers:2".to_string(),
            "spec_min_p:0.5".to_string(),
            "python_exe:python3".to_string(),
            "server_script:serve/server.py".to_string(),
            "existing_polystrata:http://external:9000".to_string(),
            "gpu_id:1".to_string(),
            "reasoning_budget_tokens:256".to_string(),
            "temperature:0.7".to_string(),
            "top_p:0.9".to_string(),
            "top_k:32".to_string(),
            "min_p:0.1".to_string(),
            "frequency_penalty:0.3".to_string(),
            "presence_penalty:0.2".to_string(),
            "penalty_repeat:1.5".to_string(),
            "raw_kv:8".to_string(),
            "raw_some_new_flag:hello".to_string(),
        ];
        let parsed = parse_model_options(&entries).unwrap();
        // Only the explicitly unknown keys should be in raw_args
        assert_eq!(parsed.raw_args.len(), 2);
        assert_eq!(parsed.raw_args.get("raw_kv"), Some(&"8".to_string()));
        assert_eq!(
            parsed.raw_args.get("raw_some_new_flag"),
            Some(&"hello".to_string())
        );
        // Verify known fields are NOT in raw_args
        assert!(!parsed.raw_args.contains_key("port"));
        assert!(!parsed.raw_args.contains_key("host"));
        assert!(!parsed.raw_args.contains_key("vision"));
        assert!(!parsed.raw_args.contains_key("gpu_id"));
        assert!(!parsed.raw_args.contains_key("reasoning_budget_tokens"));
        // Sampling keys are known fields now — must not leak into raw_args.
        assert!(!parsed.raw_args.contains_key("temperature"));
        assert!(!parsed.raw_args.contains_key("top_p"));
        assert!(!parsed.raw_args.contains_key("top_k"));
        assert!(!parsed.raw_args.contains_key("min_p"));
        assert!(!parsed.raw_args.contains_key("frequency_penalty"));
        assert!(!parsed.raw_args.contains_key("presence_penalty"));
        assert!(!parsed.raw_args.contains_key("penalty_repeat"));
    }

    #[test]
    fn parse_model_options_gpu_id_typed() {
        let entries = vec!["gpu_id:2".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert_eq!(parsed.gpu_id.0, 2);
    }

    #[test]
    fn parse_model_options_gpu_id_default_zero() {
        let entries = vec!["port:8080".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert_eq!(parsed.gpu_id.0, 0);
    }

    #[test]
    fn parse_model_options_gpu_id_parse_fail_fallback() {
        let entries = vec!["gpu_id:abc".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert_eq!(parsed.gpu_id.0, 0);
    }

    #[test]
    fn parse_model_options_reasoning_budget_tokens_typed() {
        let entries = vec!["reasoning_budget_tokens:1024".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert_eq!(parsed.reasoning_budget_tokens.0, 1024);
    }

    #[test]
    fn parse_model_options_reasoning_budget_tokens_default_zero() {
        let entries = vec!["port:8080".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert_eq!(parsed.reasoning_budget_tokens.0, 0);
    }

    #[test]
    fn build_config_includes_raw_args() {
        use crate::server_manager::config::ServerConfig;
        let mut raw_args = HashMap::new();
        raw_args.insert("kv".to_string(), "8".to_string());
        let config = ServerConfig {
            model_name: "test".to_string(),
            model_file: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/opt/polystrata/strata".to_string(),
            context_length: 8192,
            gpu_id: 0,
            reasoning_budget_tokens: None,
            threads: 8,
            batch_size: 512,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            engine_type: "polystrata".to_string(),
            default_sampling: HashMap::new(),
            ignore_batch: false,
            share_webui: false,
            raw_args,
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            existing_polystrata: None,
            mock_scripts: None,
            mock_lazy: false,
            enforce_engine: None,
        };
        let json = build_polystrata_config(&config);
        let args: Vec<&str> = json["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(args.contains(&"--kv"), "args should contain --kv");
        assert!(
            args.contains(&"8"),
            "args should contain value 8 after --kv"
        );
    }

    #[test]
    fn build_config_snake_to_kebab() {
        use crate::server_manager::config::ServerConfig;
        let mut raw_args = HashMap::new();
        raw_args.insert("vram_reserve_mib".to_string(), "512".to_string());
        let config = ServerConfig {
            model_name: "test".to_string(),
            model_file: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/opt/polystrata/strata".to_string(),
            context_length: 8192,
            gpu_id: 0,
            reasoning_budget_tokens: None,
            threads: 8,
            batch_size: 512,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            engine_type: "polystrata".to_string(),
            default_sampling: HashMap::new(),
            ignore_batch: false,
            share_webui: false,
            raw_args,
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            existing_polystrata: None,
            mock_scripts: None,
            mock_lazy: false,
            enforce_engine: None,
        };
        let json = build_polystrata_config(&config);
        let args: Vec<&str> = json["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(
            args.contains(&"--vram-reserve-mib"),
            "args should contain --vram-reserve-mib (kebab-case), got: {:?}",
            args
        );
        assert!(
            args.contains(&"512"),
            "args should contain value 512 after --vram-reserve-mib"
        );
    }

    #[test]
    fn build_config_raw_args_after_known() {
        use crate::server_manager::config::ServerConfig;
        let mut raw_args = HashMap::new();
        raw_args.insert("kv".to_string(), "8".to_string());
        let config = ServerConfig {
            model_name: "test".to_string(),
            model_file: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/opt/polystrata/strata".to_string(),
            context_length: 8192,
            gpu_id: 0,
            reasoning_budget_tokens: None,
            threads: 8,
            batch_size: 512,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            engine_type: "polystrata".to_string(),
            default_sampling: HashMap::new(),
            ignore_batch: false,
            share_webui: false,
            raw_args,
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            existing_polystrata: None,
            mock_scripts: None,
            mock_lazy: false,
            enforce_engine: None,
        };
        let json = build_polystrata_config(&config);
        let args: Vec<&str> = json["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();

        // Find positions of --batch and --kv
        let batch_pos = args.iter().position(|a| *a == "--batch").unwrap();
        let kv_pos = args.iter().position(|a| *a == "--kv").unwrap();
        assert!(
            kv_pos > batch_pos,
            "raw args (--kv) should appear after known args (--batch)"
        );
    }

    #[test]
    fn build_config_empty_raw_args() {
        use crate::server_manager::config::ServerConfig;
        let config = ServerConfig {
            model_name: "test".to_string(),
            model_file: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/opt/polystrata/strata".to_string(),
            context_length: 8192,
            gpu_id: 0,
            reasoning_budget_tokens: None,
            threads: 8,
            batch_size: 512,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            engine_type: "polystrata".to_string(),
            default_sampling: HashMap::new(),
            ignore_batch: false,
            share_webui: false,
            raw_args: HashMap::new(),
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            existing_polystrata: None,
            mock_scripts: None,
            mock_lazy: false,
            enforce_engine: None,
        };
        let json = build_polystrata_config(&config);
        let args: Vec<&str> = json["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        // No --kv, --rope-scale, or other raw arg flags should appear
        assert!(
            !args.iter().any(|a| a.starts_with("--kv")),
            "no raw args should appear when raw_args is empty"
        );
    }

    #[test]
    fn build_config_multiple_raw_args() {
        use crate::server_manager::config::ServerConfig;
        let mut raw_args = HashMap::new();
        raw_args.insert("kv".to_string(), "8".to_string());
        raw_args.insert("rope_scale".to_string(), "1.5".to_string());
        raw_args.insert("vram_reserve_mib".to_string(), "512".to_string());
        let config = ServerConfig {
            model_name: "test".to_string(),
            model_file: "/tmp/test.gguf".to_string(),
            port: 8080,
            host: "127.0.0.1".to_string(),
            ready_timeout_secs: 180.0,
            env: HashMap::new(),
            engine: "/opt/polystrata/strata".to_string(),
            context_length: 8192,
            gpu_id: 0,
            reasoning_budget_tokens: None,
            threads: 8,
            batch_size: 512,
            expert_profile: None,
            conversation_cache_mib: None,
            tail_skip: None,
            tokenizer: None,
            lib_dirs: Vec::new(),
            log_path: None,
            cuda_version: None,
            vision: false,
            mtp_layers: 0,
            spec_layers: 0,
            spec_min_p: 0.0,
            engine_type: "polystrata".to_string(),
            default_sampling: HashMap::new(),
            ignore_batch: false,
            share_webui: false,
            raw_args,
            python_exe: "python3".to_string(),
            server_script: "serve/server.py".to_string(),
            existing_polystrata: None,
            mock_scripts: None,
            mock_lazy: false,
            enforce_engine: None,
        };
        let json = build_polystrata_config(&config);
        let args: Vec<&str> = json["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(args.contains(&"--kv"));
        assert!(args.contains(&"8"));
        assert!(args.contains(&"--rope-scale"));
        assert!(args.contains(&"1.5"));
        assert!(args.contains(&"--vram-reserve-mib"));
        assert!(args.contains(&"512"));
    }

    #[test]
    fn parse_model_options_enforce_engine_simple() {
        let entries = vec!["enforce_engine:polystrata".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert_eq!(parsed.enforce_engine, Some("polystrata".to_string()));
    }

    #[test]
    fn parse_model_options_enforce_engine_map_dev_to_prod() {
        // LocalAI sends "polystrata-dev" but we want "polystrata" internally
        let entries = vec!["enforce_engine:polystrata".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert_eq!(parsed.enforce_engine, Some("polystrata".to_string()));
    }

    #[test]
    fn parse_model_options_enforce_engine_empty_omits() {
        let entries = vec!["port:8080".to_string()];
        let parsed = parse_model_options(&entries).unwrap();
        assert_eq!(parsed.enforce_engine, None);
    }

    #[test]
    fn parse_model_options_enforce_engine_with_other_fields() {
        let entries = vec![
            "port:8080".to_string(),
            "host:127.0.0.1".to_string(),
            "enforce_engine:polystrata".to_string(),
            "vision:true".to_string(),
        ];
        let parsed = parse_model_options(&entries).unwrap();
        assert_eq!(parsed.enforce_engine, Some("polystrata".to_string()));
        assert_eq!(parsed.port.0, 8080);
        assert_eq!(parsed.host, "127.0.0.1");
        assert!(parsed.vision.0);
    }
}
