//! Parsing helpers for server configuration and model options.
//!
//! Contains type wrappers (`StrAs`, `StrAsBool`) for serde deserialization,
//! the `ParsedOptions` struct, and the two-stage parse pipeline
//! (`parse_options` → `parse_model_options`).

use std::collections::HashMap;

use serde::Deserialize;
use tracing::debug;

use serde_default_utils::*;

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
