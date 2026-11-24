//! Config building helpers: model name extraction, polystrata config assembly, temp file writing.

mod args;
mod config;

pub use config::{build_polystrata_config, write_config_to_temp};
