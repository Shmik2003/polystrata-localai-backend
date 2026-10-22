//! Tool call parsing module.
//!
//! This module provides parsers for different tool call formats.
//! Individual parsers are implemented in their own modules.
//!
//! Common `ToolCall` struct and `ToolCallParser` trait will be defined
//! here after all parsers are implemented.

pub mod gemma4;
pub mod glm5;
pub mod lfm2;
