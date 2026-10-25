//! gRPC service module.
//!
//! Re-exports the core types and functions so consumers can use them
//! without knowing about the internal module split.

pub mod server;
pub mod helpers;
pub mod streaming;
pub mod prediction;
pub mod scoring;
pub mod scoring_extra;
pub mod unimplemented;
pub mod unimplemented_extra;
mod backend_impl;

#[cfg(test)]
mod tests;

// Re-export core types for backward compatibility.
pub use server::BackendServiceImpl;
pub use helpers::build_chat_request;
pub use helpers::IMAGE_PAD;
pub use streaming::PredictStreamStreamReal as PredictStreamStream;
pub use crate::stub_stream as stub_stream;
