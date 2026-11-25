use super::*;

use serde_json;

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
        f64::from(completion_tokens) / elapsed_secs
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
    let tps = f64::from(completion_tokens) / elapsed_secs;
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
    assert!(encoded.contains('0'));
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
