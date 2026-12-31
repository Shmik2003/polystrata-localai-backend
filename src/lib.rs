//! strata-localai-backend — Rust bridge between `LocalAI` gRPC and `PolyStrata` HTTP server.
//!
//! This library provides:
//! - Model configuration parsing
//! - Error types
//! - gRPC service skeleton
//! - HTTP client for `PolyStrata` server communication
//! - Server manager for `PolyStrata` server lifecycle
//! - Metrics collection
//! - Model registry

#![allow(clippy::result_large_err)]
#![allow(clippy::missing_errors_doc)]
#![allow(clippy::missing_panics_doc)]
// Generated code casts: sign loss, truncation, wrap are handled by API contracts.
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_precision_loss)]
// Structs intentionally model proto messages with multiple bool flags.
#![allow(clippy::struct_excessive_bools)]
#![allow(clippy::fn_params_excessive_bools)]
// Async functions that don't await are returned directly by traits.
#![allow(clippy::unused_async_trait_impl)]
#![allow(clippy::unused_async)]
// Generated code patterns.
#![allow(clippy::default_trait_access)]
#![allow(clippy::match_wildcard_for_single_variants)]
#![allow(clippy::needless_pass_by_value)]
#![allow(clippy::needless_pass_by_ref_mut)]
#![allow(clippy::doc_link_with_quotes)]
#![allow(clippy::redundant_clone)]
#![allow(clippy::unused_unit)]
// Functions intentionally large (generated service impls, complex handlers).
#![allow(clippy::too_many_lines)]

// Generated code from tonic-build; suppress pedantic lint warnings on it.
#[allow(clippy::doc_markdown)]
#[allow(clippy::must_use_candidate)]
#[allow(clippy::struct_excessive_bools)]
pub mod backend;
pub mod error;
pub mod genai_client;
pub mod grpc;
pub mod metrics;
pub mod server_manager;
