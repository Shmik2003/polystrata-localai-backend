//! Build engine-level sampling defaults from ParsedOptions fields.

use std::collections::HashMap;

use super::super::config_builder::ParsedOptions;

/// Build sampling defaults map from parsed options.
///
/// ModelOptions has no dedicated proto fields for these (they live on
/// PredictOptions, the per-request message), so LocalAI supplies them
/// through the Options list. Values are formatted as strings here and
/// parsed back into JSON numbers at serialization time.
pub(super) fn build_sampling_defaults(parsed: &ParsedOptions) -> HashMap<String, String> {
    let mut default_sampling: HashMap<String, String> = HashMap::new();
    default_sampling.insert("temperature".to_string(), format!("{}", parsed.temperature.0));
    default_sampling.insert("top_p".to_string(), format!("{}", parsed.top_p.0));
    default_sampling.insert("top_k".to_string(), format!("{}", parsed.top_k.0));
    if parsed.min_p.0 > 0.0 {
        default_sampling.insert("min_p".to_string(), format!("{}", parsed.min_p.0));
    }
    if parsed.frequency_penalty.0 > 0.0 || parsed.frequency_penalty.0 < 0.0 {
        default_sampling.insert("frequency_penalty".to_string(), format!("{}", parsed.frequency_penalty.0));
    }
    if parsed.presence_penalty.0 > 0.0 || parsed.presence_penalty.0 < 0.0 {
        default_sampling.insert("presence_penalty".to_string(), format!("{}", parsed.presence_penalty.0));
    }
    if parsed.penalty_repeat.0 > 0.0 || parsed.penalty_repeat.0 < 0.0 {
        default_sampling.insert("penalty_repeat".to_string(), format!("{}", parsed.penalty_repeat.0));
    }
    default_sampling
}
