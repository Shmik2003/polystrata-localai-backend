//! Server manager for `PolyStrata` HTTP server process lifecycle.
//!
//! Manages spawning, health checking, and terminating the Python-based
//! `PolyStrata` server process, and provides the base URL for HTTP communication.

pub mod builders;
pub mod config;
pub mod config_builder;
pub mod handle;
pub mod handle_mode;
pub mod manager;
pub mod mock;
pub mod monitor;

#[cfg(test)]
mod tests;

pub use config::ServerConfig;
pub use config_builder::parse_options;
pub use config_builder::{build_polystrata_config, write_config_to_temp};
pub use config_builder::{parse_model_options, ParsedOptions};
pub use config_builder::{resolve_engine_cwd, validate_config};

pub use handle::ServerHandle;
pub use handle_mode::ServerHandleMode;
pub use manager::ServerManager;
pub use monitor::HealthMonitor;
