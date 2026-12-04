//! Helper functions for gRPC prediction handling.
//!
//! Split by responsibility:
//! - **chat** — `ChatRequest`, `ChatOptions`, message builders
//! - **tools** — tool and tool-choice parsing from JSON
//! - **format** — model family inference and tool format markers
//! - **constants** — shared constants

mod chat;
mod tools;
mod format;
mod constants;

pub use chat::{build_chat_request, build_chat_options, build_chat_messages};
pub(crate) use chat::round_f32_to_2dp;
pub use format::{infer_model_family, create_tool_format};
pub use tools::{parse_tools_to_genai, parse_tool_choice_to_genai};
pub use constants::{IMAGE_PAD, DEFAULT_MAX_TOKENS, MAX_TOOL_CALLS, SSE_CHANNEL_SIZE};
