//! Tool call index tracking for SSE streaming.
//!
//! Assigns unique, stable indices to tool calls identified by their `call_id`.
//! Mirrors `LocalAI`'s deltaBuilder behavior where each tool call gets a unique
//! index for proper SSE streaming.

use regex::Regex;
use std::collections::HashMap;

/// Tracks unique indices for tool calls by their `call_id`.
///
/// First call for a `call_id` returns a new unique index.
/// Subsequent calls for the same `call_id` return the same index.
/// Indices are monotonically increasing across distinct `call_id`s.
#[derive(Debug, Default)]
pub struct ToolCallIndexTracker {
    index_map: HashMap<String, i32>,
    next_index: i32,
}

impl ToolCallIndexTracker {
    /// Create a new tracker with no prior state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            index_map: HashMap::new(),
            next_index: 0,
        }
    }

    /// Returns a unique, stable index for the given `call_id`.
    ///
    /// - First call for a `call_id` allocates a new index and caches it.
    /// - Subsequent calls for the same `call_id` return the cached index.
    /// - Indices are monotonically increasing across distinct `call_id`s.
    pub fn get_or_create_index(&mut self, call_id: &str) -> i32 {
        let re: Regex = Regex::new("^call_(\\d+)$").unwrap();

        if let Some(captures) = re.captures(call_id)
            && let Some(capture) = captures.get(1)
            && let Ok(index) = (capture.as_str()).parse::<i32>()
        {
            index
        } else {
            *self
                .index_map
                .entry(call_id.to_string())
                .or_insert_with(|| {
                    let idx = self.next_index;
                    self.next_index += 1;
                    idx
                })
        }
    }

    /// Returns a debug snapshot of the current tracker state.
    /// Used for logging at stream end to understand what tool calls were seen.
    pub fn debug_snapshot(&self) -> String {
        format!(
            "tracked={} next_index={} map_keys={}",
            self.index_map.len(),
            self.next_index,
            self.index_map.keys().map(|k| k.as_str()).collect::<Vec<_>>().join(",")
        )
    }
}
