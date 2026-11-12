//! gRPC service module.
//!
//! Re-exports the core types and functions so consumers can use them
//! without knowing about the internal module split.

mod backend_impl;
pub mod helpers;
pub mod prediction;
pub mod scoring;
pub mod scoring_extra;
pub mod server;
pub mod streaming;
pub mod streaming_index_tracker;
pub mod unimplemented;
pub mod unimplemented_extra;

#[cfg(test)]
mod tests;

// Re-export core types for backward compatibility.
pub use helpers::build_chat_request;
pub use helpers::IMAGE_PAD;
pub use server::BackendServiceImpl;
pub use streaming::PredictStreamStream;
pub use streaming_index_tracker::ToolCallIndexTracker;
