//! Configuration building helpers for `server_manager`.
//!
//! Split by responsibility:
//! - **parse** — deserialization helpers (`StrAs`, `ParsedOptions`) and option parsing
//! - **build** — PolyStrata/strata config JSON generation and temp-file writing
//! - **validate** — config validation checks
//! - **tokenizer** — GGUF tokenizer extraction utilities

pub mod build;
pub mod parse;
pub mod tokenizer;
pub mod validate;

pub use build::{build_polystrata_config, write_config_to_temp};
pub use parse::{parse_model_options, parse_options, ParsedOptions};
pub use tokenizer::{ensure_tokenizer_dir, extract_tokenizer_from_gguf, TokenDirStatus};
pub use validate::{resolve_engine_cwd, validate_config};

#[cfg(test)]
mod tests;
