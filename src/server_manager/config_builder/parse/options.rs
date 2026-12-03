//! Parsed options struct for server configuration.
//!
//! Contains `ParsedOptions`, which maps gRPC ModelOptions.Options entries into typed fields
//! with serde deserialization support.

use std::collections::HashMap;

use serde_default_utils::serde_inline_default;

use super::serde::{StrAs, StrAsBool, deserialize_lib_dirs};
// Re-export optional deserializers for use in ParsedOptions serde attributes.
use super::serde::{deserialize_opt_bool, deserialize_opt_u32};

/// Parsed options extracted from gRPC ModelOptions.Options (Vec<String> proto format).
///
/// Known fields are deserialized into typed struct fields (via `StrAs`<T> wrappers)
/// with explicit defaults. Unknown fields are collected into `raw_args` — forwarded
/// verbatim to the engine subprocess as `--kebab-case key value` arguments.
///
/// Wire format: the proto field is `repeated string`, each entry is "key:value".
///
/// # Example
///
/// Input (proto):
///   ["port:8080", "host:127.0.0.1", "`raw_kv:8`", "`new_param:val`"]
///
/// Parsed result:
///   port = 8080
///   host = "127.0.0.1"
///   `raw_args` = { "`raw_kv`" → "8", "`new_param`" → "val" }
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

    // === Vision encoder configuration ===
    /// Path to strata-vision binary. Overrides auto-detection from engine directory.
    #[serde(default)]
    pub vision_exe: Option<String>,

    /// Path to mmproj file (image embedding projector). Overrides auto-detection.
    #[serde(default)]
    pub vision_mmproj: Option<String>,

    /// Path to GGUF model for vision encoder. Defaults to main model file.
    #[serde(default)]
    pub vision_model: Option<String>,

    /// Run vision encoder on GPU (true) or CPU (false). Defaults true.
    #[serde(default, deserialize_with = "deserialize_opt_bool")]
    pub vision_gpu: Option<bool>,

    /// Maximum tokens per image. Defaults 256.
    #[serde(default, deserialize_with = "deserialize_opt_u32")]
    pub vision_max_tokens: Option<u32>,

    /// CPU threads for vision encoder (only used when gpu=false). Defaults cpu_count/2.
    #[serde(default, deserialize_with = "deserialize_opt_u32")]
    pub vision_threads: Option<u32>,

    // === API monitor ===
    /// Keep the last 100 requests' prompts and answers in memory for /api-monitor.
    #[serde_inline_default(StrAsBool(false))]
    pub api_monitor: StrAsBool,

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
