//! strata-localai-backend — Rust bridge between LocalAI gRPC and Strata/PolyStrata engines.
//!
//! This library provides:
//! - Model configuration parsing
//! - Engine protocol parsing (GEN, BGEN, BT, BDONE, etc.)
//! - Error types
//! - gRPC service skeleton
//! - Engine manager stubs
//! - Metrics collection
//! - Model registry

#![allow(clippy::result_large_err)]

pub mod backend;
pub mod config;
pub mod engine_manager;
pub mod engine_protocol;
pub mod error;
pub mod grpc;
pub mod metrics;
pub mod model_registry;
pub mod tool_call;
