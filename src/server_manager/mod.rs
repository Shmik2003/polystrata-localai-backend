//! Server manager for PolyStrata HTTP server process lifecycle.
//!
//! Manages spawning, health checking, and terminating the Python-based
//! PolyStrata server process, and provides the base URL for HTTP communication.

pub mod config;
pub mod config_builder;
pub mod handle;
pub mod manager;
pub mod monitor;

#[cfg(test)]
mod tests;

pub use config::ServerConfig;
pub use config_builder::{
    build_polystrata_config, write_config_to_temp,
};
// Intentionally re-exported as part of the pub(crate) API surface.
// Internal callers use `super::config_builder::*` directly, so clippy
// reports these as unused — that is expected and correct.
#[allow(unused_imports)]
pub(crate) use config_builder::{
    resolve_engine_cwd, resolve_engine_exe, validate_config,
};
#[allow(unused_imports)]
pub(crate) use config_builder::parse_options;

pub use handle::ServerHandle;
pub use manager::ServerManager;
pub use monitor::HealthMonitor;
