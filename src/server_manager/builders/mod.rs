//! Shared, public constructors for building `ServerConfig` / `ModelOptions` in tests.
//!
//! Every test layer previously duplicated the full `ServerConfig { … }` literal
//! (and the `ModelOptions` defaults). These helpers provide a single source of
//! truth: `server_config_defaults()` restores the exact prior defaults, and
//! `ServerConfigBuilder` offers a fluent override layer on top of it.

mod builder;
mod defaults;
#[cfg(test)]
mod tests;

pub use builder::ServerConfigBuilder;
pub use defaults::{model_options, model_options_defaults, server_config_defaults};

use crate::server_manager::config::ServerConfig;

/// Public entry point: `ServerConfig::builder()…build()`.
impl ServerConfig {
    #[must_use]
    pub fn builder() -> ServerConfigBuilder {
        ServerConfigBuilder::default()
    }
}
