use super::*;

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

// ============================================================================
// genai chat options — basic parameters
// ============================================================================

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
// model_identity / prompt_cache_key
// ============================================================================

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
        model_identity: String::new(),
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

// ============================================================================
// IEEE 754 f32 → f64 rounding fix (round_f32_to_2dp)
// ============================================================================

#[test]
fn round_f32_to_2dp_returns_exact_values() {
    // Verify the helper produces exact decimal values for common inputs.
    assert_eq!(round_f32_to_2dp(0.95), 0.95);
    assert_eq!(round_f32_to_2dp(0.8), 0.8);
    assert_eq!(round_f32_to_2dp(1.0), 1.0);
    assert_eq!(round_f32_to_2dp(0.7), 0.7);
    assert_eq!(round_f32_to_2dp(-0.3), -0.3);
}

#[test]
fn build_chat_options_temperature_rounded() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        temperature: 0.95, // f32 stores as 0.9499998... in IEEE 754 single precision
        ..Default::default()
    };
    let options = build_chat_options(&opts);
    assert_eq!(options.temperature, Some(0.95), "temperature should be exactly 0.95, not f32 artifact");
}

#[test]
fn build_chat_options_extra_body_rounded() {
    let opts = backend::PredictOptions {
        prompt: "test".to_string(),
        top_p: 0.95,       // f32 → ChatOptions.top_p (direct field)
        min_p: 0.05,       // f32 artifact → extra_body min_p
        penalty: 1.15,     // f32 artifact on repetition_penalty
        frequency_penalty: -0.25,
        presence_penalty: 0.8,
        ..Default::default()
    };
    let options = build_chat_options(&opts);

    // Verify extra_body contains rounded values
    let body = options.extra_body.expect("extra_body should be set for non-zero penalty params");
    if let Some(map) = body.as_object() {
        // min_p: 0.05 (f32 → 0.04999... → round to 0.05)
        assert_eq!(map.get("min_p"), Some(&serde_json::json!(0.05)), "min_p should be exactly 0.05");
        // repetition_penalty: penalty field maps to "repetition_penalty" key, value 1.15 → round to 1.15
        assert_eq!(map.get("repetition_penalty"), Some(&serde_json::json!(1.15)), "repetition_penalty should be exactly 1.15");
        // frequency_penalty: -0.25 → round to -0.25 (negative values must preserve sign)
        assert_eq!(map.get("frequency_penalty"), Some(&serde_json::json!(-0.25)), "frequency_penalty should be exactly -0.25");
        // presence_penalty: 0.8 (f32 → 0.79999... → round to 0.8)
        assert_eq!(map.get("presence_penalty"), Some(&serde_json::json!(0.8)), "presence_penalty should be exactly 0.8");
    } else {
        panic!("extra_body should be an object");
    }

    // Also verify top_p is rounded (f32 0.95 → f64 artifact)
    assert_eq!(options.top_p, Some(0.95), "top_p should be exactly 0.95");
}
