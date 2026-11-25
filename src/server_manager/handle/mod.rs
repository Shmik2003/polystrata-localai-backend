//! Server handle split by lifecycle responsibility.
//!
//! - **core** — `ServerHandle`, `ServerState`, `HealthResponse` structs
//! - **exit** — `ExitInfo` struct and exit-status parsing (cross-platform)
//! - **spawn** — mock/production subprocess spawning and readiness polling
//! - **process** — tokio Command and config temp-file builder
//! - **health** — health check loop for spawned servers
//! - **connect** — connection to an existing external `PolyStrata` server
//! - **lifecycle** — crash detection, termination, Drop

mod connect;
mod core;
mod exit;
mod health;
mod lifecycle;
mod process;
mod spawn;

pub use exit::ExitInfo;
pub use core::{ServerHandle, ServerState};

#[cfg(test)]
mod tests;
