//! Constants for gRPC helpers.

/// Default media marker for multimodal inputs.
pub const IMAGE_PAD: &str = "<|image|>";

/// Default maximum number of tokens to generate when not specified.
pub const DEFAULT_MAX_TOKENS: i32 = 1_024_000;

/// Maximum number of tool calls allowed per prediction request.
pub const MAX_TOOL_CALLS: u32 = 640;

/// Size of the SSE channel for streaming responses.
pub const SSE_CHANNEL_SIZE: usize = 1_024_000;
