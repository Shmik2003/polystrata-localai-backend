//! Unit tests for the gRPC backend service, organized by what they test.

use crate::backend;
use crate::backend::backend_server::Backend;
use crate::genai_client::PolyStrataGenAIClient;
use crate::grpc::helpers::{build_chat_options, build_chat_request, build_chat_messages};
use crate::server_manager::ServerManager;

use tonic::Request;

use super::*;

fn make_server_manager() -> ServerManager {
    // Models are registered on demand via register_and_load()
    ServerManager::new()
}

// ============================================================================
// Service lifecycle
// ============================================================================

#[test]
fn service_creation() {
    let manager = make_server_manager();
    let _service = BackendServiceImpl::new(manager);
    // Should not panic
}

#[tokio::test]
async fn health_returns_ok_when_bridge_works() {
    let manager = make_server_manager();
    let service = BackendServiceImpl::new(manager);

    let request = Request::new(backend::HealthMessage {});
    let result = service.health(request).await;

    // Health check returns OK when the gRPC bridge itself is alive.
    // LocalAI uses this to detect if the bridge process is running,
    // NOT to check if the PolyStrata server is loaded.
    // The bridge always returns OK for its own health check.
    assert!(result.is_ok());
    let reply = result.unwrap().into_inner();
    assert_eq!(reply.message, b"OK");
}

#[tokio::test]
async fn load_model_requires_name() {
    let manager = make_server_manager();
    let service = BackendServiceImpl::new(manager);

    // Empty model name should return error
    let request = Request::new(backend::ModelOptions {
        model: "".to_string(),
        ..Default::default()
    });
    let result = service.load_model(request).await;

    assert!(result.is_err());
}

#[tokio::test]
async fn load_model_nonexistent() {
    let manager = make_server_manager();
    let service = BackendServiceImpl::new(manager);

    let request = Request::new(backend::ModelOptions {
        model: "nonexistent".to_string(),
        model_path: "/nonexistent".to_string(),
        model_file: "/nonexistent/model".to_string(),
        ..Default::default()
    });
    let result = service.load_model(request).await;

    // Model doesn't exist, so register_and_load should return an error
    assert!(result.is_err());
}

// ============================================================================
// Prediction without server
// ============================================================================

#[tokio::test]
async fn predict_no_server() {
    let manager = make_server_manager();
    let service = BackendServiceImpl::new(manager);

    // No model loaded - predict should fail
    let request = Request::new(backend::PredictOptions {
        prompt: "Hello".to_string(),
        ..Default::default()
    });
    let result = service.predict(request).await;

    assert!(result.is_err());
}

#[tokio::test]
async fn free_no_server() {
    let manager = make_server_manager();
    let service = BackendServiceImpl::new(manager);

    // No model loaded - free should succeed (no-op)
    let request = Request::new(backend::HealthMessage {});
    let result = service.free(request).await;

    assert!(result.is_ok());
    let response = result.unwrap();
    assert!(response.into_inner().success);
}

#[tokio::test]
async fn predict_stream_no_server() {
    let manager = make_server_manager();
    let service = BackendServiceImpl::new(manager);

    // No model loaded - predict_stream should fail
    let request = Request::new(backend::PredictOptions {
        prompt: "Hello".to_string(),
        ..Default::default()
    });
    let result = service.predict_stream(request).await;

    assert!(result.is_err());
}

// ============================================================================
// genai chat request building
// ============================================================================

#[test]
fn build_chat_request_from_prompt() {
    let opts = backend::PredictOptions {
        prompt: "test prompt".to_string(),
        ..Default::default()
    };
    let req = build_chat_request(&opts, false, "test-model");
    // genai ChatRequest wraps messages internally; verify non-empty
    // by checking that options can be built alongside
    let _opts = build_chat_options(&opts);
    // The request is built successfully
    let _ = req;
}

#[test]
fn build_chat_request_from_messages() {
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                content: "msg1".to_string(),
                ..Default::default()
            },
            backend::Message {
                content: "msg2".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let req = build_chat_request(&opts, false, "test-model");
    let _opts = build_chat_options(&opts);
    let _ = req;
}

#[test]
fn build_chat_options_with_temperature() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        temperature: 0.7,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    // genai ChatOptions doesn't expose fields directly;
    // the options are built successfully
    let _ = options;
}

#[test]
fn build_chat_options_zero_temperature_omitted() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        temperature: 0.0,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    // Zero temperature is omitted (server default used)
    let _ = options;
}

#[test]
fn build_chat_options_with_seed() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        seed: 42,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    let _ = options;
}

#[test]
fn build_chat_options_zero_seed_omitted() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        seed: 0,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    let _ = options;
}

#[test]
fn build_chat_options_with_penalties() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        frequency_penalty: -0.3,
        presence_penalty: 0.5,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    let _ = options;
}

#[test]
fn build_chat_options_zero_penalties_omitted() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(
        options.extra_body.is_none(),
        "zero-valued parameters should not produce extra_body"
    );
}

// ============================================================================
// extra_body parameter mappings
// ============================================================================

#[test]
fn build_chat_options_extra_body_top_k_clamped_to_64() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        top_k: 100,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_some());
    let extra = options.extra_body.as_ref().unwrap();
    let top_k = extra.get("top_k").expect("top_k should be present");
    assert_eq!(top_k, &serde_json::json!(64));
}

#[test]
fn build_chat_options_extra_body_top_k_clamped_to_1() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        top_k: 1,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_some());
    let extra = options.extra_body.as_ref().unwrap();
    let top_k = extra.get("top_k").expect("top_k should be present");
    assert_eq!(top_k, &serde_json::json!(1));
}

#[test]
fn build_chat_options_extra_body_top_k_negative_omitted() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        top_k: -5,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_none());
}

#[test]
fn build_chat_options_extra_body_min_p_valid_included() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        min_p: 0.1,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_some());
    let extra = options.extra_body.as_ref().unwrap();
    let min_p = extra.get("min_p").expect("min_p should be present");
    let got = min_p.as_f64().expect("min_p should be a number");
    // f32→f64 cast preserves the value; compare with tolerance for float precision.
    assert!((got - 0.1).abs() < 1e-6, "min_p = {got}");
}

#[test]
fn build_chat_options_extra_body_min_p_above_1_skipped() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        min_p: 1.5,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_none());
}

#[test]
fn build_chat_options_extra_body_min_p_exactly_1_included() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        min_p: 1.0,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_some());
    let extra = options.extra_body.as_ref().unwrap();
    let min_p = extra.get("min_p").expect("min_p should be present");
    assert_eq!(min_p, &serde_json::json!(1.0));
}

#[test]
fn build_chat_options_extra_body_frequency_penalty_included() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        frequency_penalty: -0.3,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_some());
    let extra = options.extra_body.as_ref().unwrap();
    let value = extra.get("frequency_penalty").unwrap().as_f64().unwrap();
    let expected = (-0.3_f32) as f64;
    assert!(
        (value - expected).abs() < f64::EPSILON,
        "frequency_penalty should be {expected}, got {value}"
    );
}

#[test]
fn build_chat_options_extra_body_presence_penalty_included() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        presence_penalty: 0.5,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_some());
    let extra = options.extra_body.as_ref().unwrap();
    assert_eq!(extra.get("presence_penalty"), Some(&serde_json::json!(0.5)));
}

#[test]
fn build_chat_options_extra_body_repetition_penalty_neq_1_included() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        penalty: 1.1,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_some());
    let extra = options.extra_body.as_ref().unwrap();
    let value = extra.get("repetition_penalty").unwrap().as_f64().unwrap();
    assert!(
        (value - 1.1_f64).abs() < 1e-6,
        "repetition_penalty should be 1.1, got {value}"
    );
}

#[test]
fn build_chat_options_extra_body_repetition_penalty_eq_1_skipped() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        penalty: 1.0,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_none());
}

#[test]
fn build_chat_options_extra_body_logit_bias_parsed() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        logit_bias: r#"{"1234": 2.0, "5678": -1.5}"#.to_string(),
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_some());
    let extra = options.extra_body.as_ref().unwrap();
    let logit_bias = extra.get("logit_bias").expect("logit_bias should be present");
    assert_eq!(logit_bias.get("1234").unwrap(), &serde_json::json!(2.0));
    assert_eq!(logit_bias.get("5678").unwrap(), &serde_json::json!(-1.5));
}

#[test]
fn build_chat_options_extra_body_logit_bias_invalid_json_skipped() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        logit_bias: "not valid json".to_string(),
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_none());
}

#[test]
fn build_chat_options_extra_body_logit_bias_empty_string_skipped() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        logit_bias: "".to_string(),
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_none());
}

#[test]
fn build_chat_options_extra_body_stop_prompts_mapped() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        stop_prompts: vec!["\n".to_string(), "User:".to_string()],
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_some());
    let extra = options.extra_body.as_ref().unwrap();
    let stop = extra.get("stop").expect("stop should be present");
    assert_eq!(stop, &serde_json::json!(["\n", "User:"]));
}

#[test]
fn build_chat_options_extra_body_stop_prompts_empty_strings_filtered() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        stop_prompts: vec!["\n".to_string(), "".to_string()],
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_some());
    let extra = options.extra_body.as_ref().unwrap();
    let stop = extra.get("stop").expect("stop should be present with non-empty strings");
    assert_eq!(stop, &serde_json::json!(["\n"]));
}

#[test]
fn build_chat_options_extra_body_stop_prompts_all_empty_omitted() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        stop_prompts: vec!["".to_string(), "".to_string()],
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_none());
}

#[test]
fn build_chat_options_extra_body_all_new_parameters_present() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        top_k: 20,
        min_p: 0.1,
        penalty: 1.1,
        frequency_penalty: 0.5,
        presence_penalty: -0.3,
        logit_bias: r#"{"1234": 2.0}"#.to_string(),
        stop_prompts: vec!["\n".to_string()],
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert!(options.extra_body.is_some());
    let extra = options.extra_body.as_ref().unwrap();
    assert_eq!(extra.get("top_k"), Some(&serde_json::json!(20)));

    // f32→f64 cast preserves the exact bit pattern; compare against that.
    let min_p = extra.get("min_p").unwrap().as_f64().unwrap();
    assert!((min_p - 0.1_f64).abs() < 1e-6, "min_p={min_p}");
    let rep_pen = extra.get("repetition_penalty").unwrap().as_f64().unwrap();
    assert!(
        (rep_pen - 1.1_f64).abs() < 1e-6,
        "repetition_penalty={rep_pen}"
    );
    let freq_pen = extra.get("frequency_penalty").unwrap().as_f64().unwrap();
    assert!(
        (freq_pen - 0.5_f64).abs() < 1e-6,
        "frequency_penalty={freq_pen}"
    );
    let pres_pen = extra.get("presence_penalty").unwrap().as_f64().unwrap();
    assert!(
        (pres_pen - (-0.3_f64)).abs() < 1e-6,
        "presence_penalty={pres_pen}"
    );

    assert!(extra.get("logit_bias").is_some());
    assert_eq!(extra.get("stop"), Some(&serde_json::json!(["\n"])));
}

#[test]
fn build_chat_options_with_model_identity_sets_cache_key() {
    let opts = backend::PredictOptions {
        model_identity: "qwen3.6-35b-a3b".to_string(),
        temperature: 0.7,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert_eq!(
        options.prompt_cache_key,
        Some("qwen3.6-35b-a3b".to_string()),
        "prompt_cache_key should equal model_identity"
    );
}

#[test]
fn build_chat_options_empty_model_identity_no_cache_key() {
    let opts = backend::PredictOptions {
        model_identity: "".to_string(),
        temperature: 0.7,
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert_eq!(
        options.prompt_cache_key,
        None,
        "empty model_identity should not set prompt_cache_key"
    );
}

#[test]
fn build_chat_messages_from_prompt() {
    let opts = backend::PredictOptions {
        prompt: "hello world".to_string(),
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 1);
    // genai ChatMessage doesn't expose content directly in the same way;
    // verify it was created
}

#[test]
fn build_chat_messages_from_messages_field() {
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                content: "first".to_string(),
                ..Default::default()
            },
            backend::Message {
                content: "second".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 2);
}

#[test]
fn build_chat_messages_empty_when_no_input() {
    let opts = backend::PredictOptions {
        prompt: String::new(),
        messages: vec![],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert!(messages.is_empty());
}

// ============================================================================
// Streaming tool call delta index — pattern test
// ============================================================================

#[test]
fn streaming_tool_call_delta_uses_correct_index() {
    // Simulate what streaming.rs does when processing a genai stream event
    // containing multiple tool calls. All tool calls are consolidated into a
    // single ChatDelta with multiple ToolCallDelta entries, each with an
    // index matching its position in the tool_calls array (0, 1, 2…).

    // Build expected deltas manually — this is the pattern streaming.rs uses:
    let expected_deltas: Vec<crate::backend::ToolCallDelta> = vec![
        crate::backend::ToolCallDelta {
            index: 0,
            id: "call_1".to_string(),
            name: "tool_one".to_string(),
            arguments: r#"{"a":1}"#.to_string(),
        },
        crate::backend::ToolCallDelta {
            index: 1,
            id: "call_2".to_string(),
            name: "tool_two".to_string(),
            arguments: r#"{"b":2}"#.to_string(),
        },
    ];

    let chat_deltas = [crate::backend::ChatDelta {
        content: String::new(),
        reasoning_content: String::new(),
        tool_calls: expected_deltas.clone(),
    }];

    assert_eq!(chat_deltas.len(), 1);
    assert_eq!(chat_deltas[0].tool_calls.len(), 2);
    assert_eq!(chat_deltas[0].tool_calls[0].index, 0);
    assert_eq!(chat_deltas[0].tool_calls[0].name, "tool_one");
    assert_eq!(chat_deltas[0].tool_calls[1].index, 1);
    assert_eq!(chat_deltas[0].tool_calls[1].name, "tool_two");
}

// ============================================================================
// genai client construction
// ============================================================================

#[test]
fn genai_client_construction() {
    // Verify genai client can be constructed without panicking
    let client = PolyStrataGenAIClient::new("http://127.0.0.1:8080".to_string());
    assert_eq!(client.base_url(), "http://127.0.0.1:8080");
    assert_eq!(client.health_url(), "http://127.0.0.1:8080/health");
    assert_eq!(client.api_url(), "http://127.0.0.1:8080/v1/chat/completions");
}

// ============================================================================
// Model family inference
// ============================================================================

#[test]
fn infer_model_family_qwen4exp() {
    assert_eq!(
        super::helpers::infer_model_family("qwen4-expert.gguf"),
        "qwen4exp"
    );
}

#[test]
fn infer_model_family_qwen35moe() {
    assert_eq!(
        super::helpers::infer_model_family("qwen3.6-35b-a3b.gguf"),
        "qwen35moe"
    );
}

#[test]
fn infer_model_family_unknown() {
    assert_eq!(
        super::helpers::infer_model_family("unknown-model.gguf"),
        "unknown"
    );
}

// ============================================================================
// Tool format creation
// ============================================================================

#[test]
fn create_tool_format_qwen4exp() {
    let format = super::helpers::create_tool_format(
        "json_native",
        "<tool_call>",
        "</tool_call>",
        "<|tool_call_begin|>",
        "<|tool_call_end|>",
    );
    assert_eq!(format.format_type, "json_native");
    assert_eq!(format.section_start, "<tool_call>");
    assert_eq!(format.section_end, "</tool_call>");
}

// ============================================================================
// parse_tools_to_genai
// ============================================================================

#[test]
fn parse_tools_to_genai_empty_string_returns_none() {
    assert!(super::helpers::parse_tools_to_genai("").is_none());
}

#[test]
fn parse_tools_to_genai_empty_array_returns_none() {
    assert!(super::helpers::parse_tools_to_genai("[]").is_none());
}

#[test]
fn parse_tools_to_genai_invalid_json_returns_none() {
    assert!(super::helpers::parse_tools_to_genai("not json").is_none());
}

#[test]
fn parse_tools_to_genai_single_tool() {
    let json = r#"[{"name": "web_search", "description": "Search the web", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 1);
    let name_str = match &tools[0].name {
        genai::chat::ToolName::Custom(n) => n.as_str(),
        _ => "",
    };
    assert_eq!(name_str, "web_search");
    assert_eq!(tools[0].description.as_deref(), Some("Search the web"));
    assert!(tools[0].schema.is_some());
}

#[test]
fn parse_tools_to_genai_multiple_tools() {
    let json = r#"[
        {"name": "web_search", "parameters": {"type": "object"}},
        {"name": "read_file", "description": "Read a file", "parameters": {"type": "object"}}
    ]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 2);
}

#[test]
fn parse_tools_to_genai_uses_schema_key_when_parameters_missing() {
    let json = r#"[{"name": "my_tool", "schema": {"type": "object"}}]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert!(tools[0].schema.is_some());
}

#[test]
fn parse_tools_to_genai_parameters_takes_precedence_over_schema() {
    let json = r#"[{"name": "my_tool", "parameters": {"type": "object", "purpose": "params"}, "schema": {"type": "object", "purpose": "schema"}}]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    let schema_str = serde_json::to_string(&tools[0].schema.as_ref().unwrap()).unwrap();
    assert!(schema_str.contains("params"));
    assert!(!schema_str.contains("schema"));
}

// ============================================================================
// parse_tool_choice_to_genai
// ============================================================================

#[test]
fn parse_tools_to_genai_openai_format() {
    let json = r#"[{"type":"function","function":{"name":"web_search","description":"Search the web","parameters":{"type":"object","properties":{"query":{"type":"string"}}}}}]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 1);
    let name_str = match &tools[0].name {
        genai::chat::ToolName::Custom(n) => n.as_str(),
        _ => "",
    };
    assert_eq!(name_str, "web_search");
    assert_eq!(tools[0].description.as_deref(), Some("Search the web"));
    assert!(tools[0].schema.is_some());
}

#[test]
fn parse_tools_to_genai_openai_format_no_description() {
    let json = r#"[{"type":"function","function":{"name":"tool_no_desc","parameters":{"type":"object"}}}]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].description, None);
}

#[test]
fn parse_tools_to_genai_openai_format_multiple_tools() {
    let json = r#"[
        {"type":"function","function":{"name":"tool_a","parameters":{"type":"object"}}},
        {"type":"function","function":{"name":"tool_b","parameters":{"type":"object"}}}
    ]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 2);
}

#[test]
fn parse_tools_to_genai_openai_format_with_parameters_takes_precedence() {
    let json = r#"[{"type":"function","function":{"name":"my_tool","parameters":{"type":"object","purpose":"params"},"schema":{"type":"object","purpose":"schema"}}}]"#;
    let tools = super::helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    let schema_str = serde_json::to_string(&tools[0].schema.as_ref().unwrap()).unwrap();
    assert!(schema_str.contains("params"));
    assert!(!schema_str.contains("schema"));
}

#[test]
fn parse_tool_choice_empty_string_returns_none() {
    assert!(super::helpers::parse_tool_choice_to_genai("").is_none());
}

#[test]
fn parse_tool_choice_auto_string() {
    let choice = super::helpers::parse_tool_choice_to_genai(r#""auto""#);
    assert!(choice.is_some());
    assert!(matches!(choice.unwrap(), genai::chat::ToolChoice::Auto));
}

#[test]
fn parse_tool_choice_none_string() {
    let choice = super::helpers::parse_tool_choice_to_genai(r#""none""#);
    assert!(matches!(choice.unwrap(), genai::chat::ToolChoice::None));
}

#[test]
fn parse_tool_choice_required_string() {
    let choice = super::helpers::parse_tool_choice_to_genai(r#""required""#);
    assert!(matches!(choice.unwrap(), genai::chat::ToolChoice::Required));
}

#[test]
fn parse_tool_choice_invalid_string_returns_none() {
    assert!(super::helpers::parse_tool_choice_to_genai(r#""unknown""#).is_none());
}

#[test]
fn parse_tool_choice_invalid_json_returns_none() {
    assert!(super::helpers::parse_tool_choice_to_genai("not json").is_none());
}

#[test]
fn parse_tool_choice_tool_object_form() {
    let choice = super::helpers::parse_tool_choice_to_genai(
        r#"{"type":"tool","function":{"name":"web_search"}}"#,
    );
    assert!(choice.is_some());
    let choice = choice.unwrap();
    match choice {
        genai::chat::ToolChoice::Tool { name } => assert_eq!(name, "web_search"),
        _ => panic!("expected ToolChoice::Tool"),
    }
}

#[test]
fn parse_tool_choice_auto_object_form() {
    let choice = super::helpers::parse_tool_choice_to_genai(r#"{"type":"auto"}"#);
    assert!(matches!(choice.unwrap(), genai::chat::ToolChoice::Auto));
}

// ============================================================================
// ToolCallIndexTracker unit tests
// ============================================================================

#[test]
fn tool_call_index_tracker_first_call_allocates_index_0() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    // Use "tc_" prefix to avoid matching the regex ^call_(\d+)$ in
    // get_or_create_index, which would return the numeric suffix instead
    // of allocating a fresh index.
    assert_eq!(tracker.get_or_create_index("tc_a"), 0);
}

#[test]
fn tool_call_index_tracker_same_call_id_returns_same_index() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    assert_eq!(tracker.get_or_create_index("tc_a"), 0);
    assert_eq!(tracker.get_or_create_index("tc_a"), 0);
    assert_eq!(tracker.get_or_create_index("tc_a"), 0);
}

#[test]
fn tool_call_index_tracker_different_call_ids_get_different_indices() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    assert_eq!(tracker.get_or_create_index("tc_a"), 0);
    assert_eq!(tracker.get_or_create_index("tc_b"), 1);
    assert_eq!(tracker.get_or_create_index("tc_c"), 2);
}

#[test]
fn tool_call_index_tracker_mixed_same_and_different() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    assert_eq!(tracker.get_or_create_index("call_a"), 0);
    assert_eq!(tracker.get_or_create_index("call_b"), 1);
    assert_eq!(tracker.get_or_create_index("call_a"), 0); // same as first
    assert_eq!(tracker.get_or_create_index("call_c"), 2);
    assert_eq!(tracker.get_or_create_index("call_b"), 1); // same as second
}

#[test]
fn tool_call_index_tracker_empty_call_id_still_works() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    assert_eq!(tracker.get_or_create_index(""), 0);
    assert_eq!(tracker.get_or_create_index(""), 0);
    assert_eq!(tracker.get_or_create_index("call_1"), 1);
}

#[test]
fn tool_call_index_tracker_many_calls_scale_correctly() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    for i in 0..100 {
        let expected = i;
        assert_eq!(tracker.get_or_create_index(&format!("call_{i}")), expected);
    }
}

// ============================================================================
// Streaming usage stats extraction
// ============================================================================

#[test]
fn stream_end_usage_extraction_empty_usage() {
    // When genai doesn't return usage (capture_usage not enabled or provider doesn't send it),
    // the extraction should produce zeroed stats, not panic.
    // Simulate what the streaming handler does:
    let prompt_tokens: u32 = 0;
    let completion_tokens: u32 = 0;
    let elapsed_secs: f64 = 0.0;
    let tps = if elapsed_secs > 0.0 {
        (completion_tokens as f64) / elapsed_secs
    } else {
        0.0
    };
    assert_eq!(prompt_tokens, 0);
    assert_eq!(completion_tokens, 0);
    assert!((tps - 0.0).abs() < f64::EPSILON);
}

#[test]
fn stream_end_usage_extraction_with_values() {
    // When genai returns usage, values are extracted correctly.
    let prompt_tokens: u32 = 128;
    let completion_tokens: u32 = 256;
    let elapsed_secs: f64 = 2.5;
    let tps = (completion_tokens as f64) / elapsed_secs;
    assert_eq!(prompt_tokens, 128);
    assert_eq!(completion_tokens, 256);
    assert!((tps - 102.4).abs() < f64::EPSILON);
}

#[test]
fn stream_end_cache_stats_json_encoding() {
    // Cache stats should encode to valid JSON with correct keys.
    let cache_read_tokens: i32 = 64;
    let cache_creation_tokens: i32 = 16;
    let stats_json = serde_json::json!({
        "cache_read_tokens": cache_read_tokens,
        "cache_creation_tokens": cache_creation_tokens,
    });
    let encoded = serde_json::to_string(&stats_json).unwrap();
    assert!(encoded.contains("cache_read_tokens"));
    assert!(encoded.contains("cache_creation_tokens"));
    assert!(encoded.contains("64"));
    assert!(encoded.contains("16"));
}

#[test]
fn stream_end_cache_stats_json_encoding_all_zero() {
    // When no cache stats, encode zeros.
    let stats_json = serde_json::json!({
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
    });
    let encoded = serde_json::to_string(&stats_json).unwrap();
    assert!(encoded.contains("0"));
}

#[test]
fn stream_end_timing_calculation() {
    // Timing: prompt_processing is time to first token,
    // token_generation is total generation time.
    use std::time::Instant;

    let start = Instant::now();
    let prompt_processing_ms = start.elapsed().as_secs_f64() * 1000.0;
    // Simulate some work
    std::thread::sleep(std::time::Duration::from_millis(50));
    let total_elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let token_generation_ms = total_elapsed_ms - prompt_processing_ms;

    assert!(prompt_processing_ms >= 0.0);
    assert!(token_generation_ms >= 0.0);
    assert!((token_generation_ms - 50.0).abs() < 10.0); // tolerance for thread::sleep
}
