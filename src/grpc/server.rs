//! gRPC service implementation for the LocalAI Backend (v3 — HTTP-based).
//!
//! Implements the Backend service trait with HTTP communication to PolyStrata server.
//!
//! ## Design: Pure LLM Backend
//!
//! This backend is a **pure LLM inference bridge**. It delegates all inference to
//! the PolyStrata HTTP server (`serve/server.py`), which only supports text generation
//! (chat completions, tool calling, embeddings, scoring, reranking).
//!
//! Media-related RPCs — image generation, video generation, 3D, audio transcription,
//! TTS, sound generation, face/voice analysis, depth estimation, detection, and all
//! fine-tuning/quantization operations — return `UNIMPLEMENTED`. This is intentional:
//! the PolyStrata stack has no media engines, and LocalAI routes those requests to
//! backends that actually support them.

use std::sync::Arc;

use tokio::sync::Mutex;

use crate::http_client::ToolCall as HttpClientToolCall;
use crate::metrics::MetricsCollector;
use crate::server_manager::ServerManager;

/// Implements the LocalAI Backend gRPC service (v3 HTTP-based).
pub struct BackendServiceImpl {
    /// Server manager for model lifecycle.
    pub server_manager: Arc<Mutex<ServerManager>>,
    /// Metrics collector.
    pub metrics: Arc<Mutex<MetricsCollector>>,
}

impl BackendServiceImpl {
    /// Create a new BackendServiceImpl.
    pub fn new(server_manager: ServerManager) -> Self {
        Self {
            server_manager: Arc::new(Mutex::new(server_manager)),
            metrics: Arc::new(Mutex::new(MetricsCollector::new())),
        }
    }

    /// Create a new BackendServiceImpl with a shared manager Arc.
    pub fn new_with_shared_manager(server_manager: Arc<Mutex<ServerManager>>) -> Self {
        Self {
            server_manager,
            metrics: Arc::new(Mutex::new(MetricsCollector::new())),
        }
    }

    /// Convert an OpenAI-style tool call to a ChatDelta containing tool_calls.
    #[allow(dead_code)]
    pub fn tool_call_to_chat_delta(tc: &HttpClientToolCall) -> crate::backend::ChatDelta {
        crate::backend::ChatDelta {
            content: String::new(),
            reasoning_content: String::new(),
            tool_calls: vec![crate::backend::ToolCallDelta {
                index: 0,
                id: tc.id.clone(),
                name: tc.function.name.clone(),
                arguments: tc.function.arguments.clone(),
            }],
        }
    }
}
