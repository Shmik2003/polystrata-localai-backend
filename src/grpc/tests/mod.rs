//! Unit tests for the gRPC backend service, organized by what they test.

use crate::backend;
use crate::backend::backend_server::Backend;
use crate::genai_client::PolyStrataGenAIClient;
use crate::grpc::helpers::{build_chat_options, build_chat_request, build_chat_messages};
use crate::grpc::helpers::round_f32_to_2dp;
use crate::server_manager::ServerManager;

mod extra_body_advanced;
mod extra_body_params;
mod images;
mod index_tracker;
mod lifecycle;
mod messages;
mod model_family;
mod options;
mod stream;
mod tool_parse;

fn make_server_manager() -> ServerManager {
    // Models are registered on demand via register_and_load()
    ServerManager::new()
}
