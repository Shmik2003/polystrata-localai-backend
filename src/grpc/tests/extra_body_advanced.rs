use super::*;

use serde_json;

// ============================================================================
// extra_body — logit_bias, stop, combined
// ============================================================================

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
