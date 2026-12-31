//! Parsing helpers for server configuration and model options.
//!
//! Contains type wrappers (`StrAs`, `StrAsBool`) for serde deserialization,
//! the `ParsedOptions` struct, and the two-stage parse pipeline
//! (`parse_options` → `parse_model_options`).

use std::collections::HashMap;

use tracing::debug;

use crate::error::BridgeError;

mod options;
mod serde;

pub use options::ParsedOptions;
pub use serde::{StrAs, StrAsBool};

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

/// Parse gRPC ModelOptions.Options into `ParsedOptions`.
///
/// Two-stage pipeline:
/// 1. `parse_options()` — Vec<String> → `HashMap`<String, String>
/// 2. `serde_json` — `HashMap` → `ParsedOptions` (known fields typed, unknown → `raw_args`)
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
