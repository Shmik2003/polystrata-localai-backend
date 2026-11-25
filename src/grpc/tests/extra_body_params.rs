use super::*;

use serde_json;

// ============================================================================
// extra_body — top_k, min_p, penalties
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
    let expected = f64::from(-0.3_f32);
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
