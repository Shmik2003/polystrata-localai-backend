//! strata-localai-backend — Rust bridge between LocalAI gRPC and PolyStrata HTTP server.
//!
//! This library provides:
//! - Model configuration parsing
//! - Error types
//! - gRPC service skeleton
//! - HTTP client for PolyStrata server communication
//! - Server manager for PolyStrata server lifecycle
//! - Metrics collection
//! - Model registry

#![allow(clippy::result_large_err)]

pub mod anthropic;
pub mod backend;
pub mod config;
pub mod error;
pub mod grpc;
pub mod http_client;
pub mod metrics;
pub mod model_registry;
pub mod server_manager;
