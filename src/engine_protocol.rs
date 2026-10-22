//! Engine protocol parser for the stdin/stdout text protocol.
//!
//! Parses lines from the engine's stdout and builds commands to send to stdin.
//!
//! Protocol reference:
//! - Bridge → Engine: GEN, GENI, BGEN, BSTOP, STOP, QUIT
//! - Engine → Bridge: T, DONE, BT, BDONE, PP, INFO, READY, ERR, BADM

use std::collections::HashMap;

use crate::error::{BridgeError, EngineOutput, EngineStats};

/// Parse a single line from the engine's stdout.
pub fn parse_engine_line(line: &str) -> Result<EngineOutput, BridgeError> {
    let line = line.trim();
    if line.is_empty() {
        return Ok(EngineOutput::Done(
            "empty_line".to_string(),
            EngineStats {
                generated: 0,
                engine_ms: 0.0,
                total_ms: 0.0,
            },
        ));
    }

    let parts: Vec<&str> = line.splitn(3, ' ').collect();
    let command = parts[0];

    match command {
        "T" => {
            if parts.len() < 2 {
                return Err(BridgeError::ProtocolError(format!(
                    "T line missing token_id: {}",
                    line
                )));
            }
            let token_id: u32 = parts[1]
                .parse()
                .map_err(|e| BridgeError::ProtocolError(format!("invalid token_id: {}", e)))?;
            Ok(EngineOutput::Token(token_id))
        }
        "DONE" => {
            // Split by spaces to get all parts: ["DONE", "reason", "generated=N", "engine_ms=N", ...]
            let all_parts: Vec<&str> = line.splitn(2, ' ').collect();
            let reason = if all_parts.len() >= 2 && !all_parts[1].is_empty() {
                // First word after DONE is the reason
                let rest = all_parts[1];
                let first_space = rest.find(' ');
                match first_space {
                    Some(pos) => {
                        let reason = &rest[..pos];
                        let stats_str = &rest[pos + 1..];
                        let stats = parse_engine_stats(&stats_str.split(' ').collect::<Vec<_>>());
                        return Ok(EngineOutput::Done(reason.to_string(), stats));
                    }
                    None => {
                        // No stats, just reason
                        Ok(EngineOutput::Done(rest.to_string(), EngineStats {
                            generated: 0,
                            engine_ms: 0.0,
                            total_ms: 0.0,
                        }))
                    }
                }
            } else {
                Ok(EngineOutput::Done("normal".to_string(), EngineStats {
                    generated: 0,
                    engine_ms: 0.0,
                    total_ms: 0.0,
                }))
            }?;
            Ok(reason)
        }
        "BT" => {
            if parts.len() < 3 {
                return Err(BridgeError::ProtocolError(format!(
                    "BT line missing slot and token_id: {}",
                    line
                )));
            }
            let slot: u32 = parts[1]
                .parse()
                .map_err(|e| BridgeError::ProtocolError(format!("invalid slot: {}", e)))?;
            let token_id: u32 = parts[2]
                .parse()
                .map_err(|e| BridgeError::ProtocolError(format!("invalid token_id: {}", e)))?;
            Ok(EngineOutput::BatchToken(slot, token_id))
        }
        "BDONE" => {
            if parts.len() < 2 {
                return Err(BridgeError::ProtocolError(format!(
                    "BDONE line missing slot: {}",
                    line
                )));
            }
            let slot: u32 = parts[1]
                .parse()
                .map_err(|e| BridgeError::ProtocolError(format!("invalid slot: {}", e)))?;
            let rest = if parts.len() >= 3 { parts[2] } else { "" };
            let stats = if !rest.is_empty() {
                parse_engine_stats(&rest.split(' ').collect::<Vec<_>>())
            } else {
                EngineStats {
                    generated: 0,
                    engine_ms: 0.0,
                    total_ms: 0.0,
                }
            };
            let reason = if parts.len() >= 3 {
                parts[2].split(' ').next().unwrap_or("normal").to_string()
            } else {
                "normal".to_string()
            };
            Ok(EngineOutput::BatchDone(slot, reason, stats))
        }
        "PP" => {
            if parts.len() < 2 {
                return Err(BridgeError::ProtocolError(format!(
                    "PP line missing prefilled count: {}",
                    line
                )));
            }
            let prefilled: u32 = parts[1]
                .parse()
                .map_err(|e| BridgeError::ProtocolError(format!("invalid prefilled: {}", e)))?;
            Ok(EngineOutput::Prefill(prefilled))
        }
        "INFO" => {
            let mut map = HashMap::new();
            if parts.len() >= 2 {
                // Join all parts after "INFO" since splitn(3, ' ') limits to 3 parts
                let info_str = parts[1..].join(" ");
                for pair in info_str.split(' ') {
                    if let Some((k, v)) = pair.split_once('=') {
                        map.insert(k.to_string(), v.to_string());
                    }
                }
            }
            Ok(EngineOutput::Info(map))
        }
        "READY" => {
            if parts.len() < 2 {
                return Err(BridgeError::ProtocolError(format!(
                    "READY line missing max_context: {}",
                    line
                )));
            }
            let max_context: u32 = parts[1]
                .parse()
                .map_err(|e| BridgeError::ProtocolError(format!("invalid max_context: {}", e)))?;
            let has_stop = parts.len() >= 3 && parts[2] == "stop";
            Ok(EngineOutput::Ready(max_context, has_stop))
        }
        "ERR" => {
            // Join all remaining parts after the command for multi-word error messages
            let message = if parts.len() >= 2 {
                parts[1..].join(" ")
            } else {
                "unknown error".to_string()
            };
            Ok(EngineOutput::Error(message))
        }
        "BADM" => {
            if parts.len() < 3 {
                return Err(BridgeError::ProtocolError(format!(
                    "BADM line missing slot and admitted: {}",
                    line
                )));
            }
            let slot: u32 = parts[1]
                .parse()
                .map_err(|e| BridgeError::ProtocolError(format!("invalid slot: {}", e)))?;
            // Engine may send "1"/"0" or "true"/"false" for admitted
            let admitted = match parts[2] {
                "1" | "true" => true,
                "0" | "false" => false,
                other => {
                    return Err(BridgeError::ProtocolError(format!(
                        "invalid admitted: {other}"
                    )));
                }
            };
            Ok(EngineOutput::BatchAdmission(slot, admitted))
        }
        _ => Err(BridgeError::ProtocolError(format!(
            "Unknown engine output command: {}",
            command
        ))),
    }
}

/// Parse engine stats from a DONE/BDONE stats string.
/// Expected format: "generated=N engine_ms=N total_ms=N"
pub fn parse_engine_stats(parts: &[&str]) -> EngineStats {
    let mut stats = EngineStats {
        generated: 0,
        engine_ms: 0.0,
        total_ms: 0.0,
    };

    for part in parts {
        if let Some((key, value)) = part.split_once('=') {
            match key {
                "generated" => {
                    if let Ok(v) = value.parse::<u32>() {
                        stats.generated = v;
                    }
                }
                "engine_ms" => {
                    if let Ok(v) = value.parse::<f64>() {
                        stats.engine_ms = v;
                    }
                }
                "total_ms" => {
                    if let Ok(v) = value.parse::<f64>() {
                        stats.total_ms = v;
                    }
                }
                _ => {}
            }
        }
    }

    stats
}

/// Build sampling parameters string (key=value pairs) from PredictOptions.
///
/// Maps gRPC sampling params to engine-specific key=value format.
pub fn build_sampling_params(
    temperature: f32,
    top_k: i32,
    top_p: f32,
    repetition_penalty: f32,
    seed: i32,
    stop_prompts: &[String],
    grammar: &str,
) -> String {
    let mut params = Vec::new();

    if temperature > 0.0 {
        params.push(format!("temperature={}", temperature));
    }
    if top_k > 0 {
        params.push(format!("top_k={}", top_k));
    }
    if top_p > 0.0 {
        params.push(format!("top_p={}", top_p));
    }
    if repetition_penalty != 1.0 {
        params.push(format!("repetition={}", repetition_penalty));
    }
    if seed > 0 {
        params.push(format!("seed={}", seed));
    }
    for stop in stop_prompts {
        if !stop.is_empty() {
            params.push(format!("stop={}", stop));
        }
    }
    if !grammar.is_empty() {
        params.push(format!("grammar={}", grammar));
    }

    params.join(" ")
}

/// Build a simple ChatML-style prompt from a list of messages.
///
/// Each message has role (system/user/assistant) and content.
pub fn build_chat_prompt(messages: &Vec<crate::backend::Message>) -> String {
    let mut prompt = String::new();

    for msg in messages {
        let role = match msg.role.as_str() {
            "system" => "system",
            "user" => "user",
            "assistant" => "assistant",
            _ => "user",
        };
        let content = &msg.content;
        prompt.push_str(&format!("<|{}|>{}<|end|>\n", role, content));
    }

    prompt.push_str("<|assistant|>");
    prompt
}

/// Build a simple prompt from a single string.
pub fn build_simple_prompt(prompt: &str) -> String {
    format!("{}\n<|assistant|>", prompt)
}

/// Build a GEN command for solo generation.
pub fn build_gen_command(max_new: u32, keys: &str, token_ids: &[u32]) -> String {
    let token_ids_str = token_ids
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!("GEN {} {} {}", max_new, keys, token_ids_str)
}

/// Build a GEN command with image paths for vision generation.
pub fn build_gen_i_command(
    max_new: u32,
    keys: &str,
    image_paths: &[String],
    token_ids: &[u32],
) -> String {
    let image_paths_str = image_paths.join(",");
    let token_ids_str = token_ids
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!("GENI {} {} {} {}", max_new, keys, image_paths_str, token_ids_str)
}

/// Build a BGEN command for batch generation.
pub fn build_bgen_command(slot: u32, max_new: u32, keys: &str, token_ids: &[u32]) -> String {
    let token_ids_str = token_ids
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!("BGEN {} {} {} {}", slot, max_new, keys, token_ids_str)
}

/// Build a BGEN command with image paths for batch vision generation.
pub fn build_bgen_i_command(
    slot: u32,
    max_new: u32,
    keys: &str,
    image_paths: &[String],
    token_ids: &[u32],
) -> String {
    let image_paths_str = image_paths.join(",");
    let token_ids_str = token_ids
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "BGENI {} {} {} {} {}",
        slot, max_new, keys, image_paths_str, token_ids_str
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_token_line() {
        let output = parse_engine_line("T 42").unwrap();
        assert_eq!(output, EngineOutput::Token(42));
    }

    #[test]
    fn parse_done_line_with_stats() {
        let line = "DONE normal generated=10 engine_ms=150.5 total_ms=200.0";
        let output = parse_engine_line(line).unwrap();
        match output {
            EngineOutput::Done(reason, stats) => {
                assert_eq!(reason, "normal");
                assert_eq!(stats.generated, 10);
                assert!((stats.engine_ms - 150.5).abs() < f64::EPSILON);
                assert!((stats.total_ms - 200.0).abs() < f64::EPSILON);
            }
            other => panic!("Expected Done, got {:?}", other),
        }
    }

    #[test]
    fn parse_batch_token_line() {
        let output = parse_engine_line("BT 0 42").unwrap();
        assert_eq!(output, EngineOutput::BatchToken(0, 42));
    }

    #[test]
    fn parse_batch_done_line() {
        let line = "BDONE 0 normal generated=10 engine_ms=150.5 total_ms=200.0";
        let output = parse_engine_line(line).unwrap();
        match output {
            EngineOutput::BatchDone(slot, reason, stats) => {
                assert_eq!(slot, 0);
                assert_eq!(reason, "normal");
                assert_eq!(stats.generated, 10);
            }
            other => panic!("Expected BatchDone, got {:?}", other),
        }
    }

    #[test]
    fn parse_ready_line() {
        let output = parse_engine_line("READY 2048").unwrap();
        assert_eq!(output, EngineOutput::Ready(2048, false));

        let output = parse_engine_line("READY 2048 stop").unwrap();
        assert_eq!(output, EngineOutput::Ready(2048, true));
    }

    #[test]
    fn parse_error_line() {
        let output = parse_engine_line("ERR something went wrong").unwrap();
        assert_eq!(output, EngineOutput::Error("something went wrong".to_string()));
    }

    #[test]
    fn parse_info_line() {
        let output = parse_engine_line("INFO max_context=2048 model=qwen3.8").unwrap();
        match output {
            EngineOutput::Info(map) => {
                assert_eq!(map.get("max_context").unwrap(), "2048");
                assert_eq!(map.get("model").unwrap(), "qwen3.8");
            }
            other => panic!("Expected Info, got {:?}", other),
        }
    }

    #[test]
    fn parse_prefill_line() {
        let output = parse_engine_line("PP 100").unwrap();
        assert_eq!(output, EngineOutput::Prefill(100));
    }

    #[test]
    fn parse_batch_admission_line() {
        let output = parse_engine_line("BADM 0 1").unwrap();
        assert_eq!(output, EngineOutput::BatchAdmission(0, true));

        let output = parse_engine_line("BADM 1 0").unwrap();
        assert_eq!(output, EngineOutput::BatchAdmission(1, false));
    }

    #[test]
    fn parse_done_line_no_stats() {
        let output = parse_engine_line("DONE").unwrap();
        match output {
            EngineOutput::Done(reason, stats) => {
                assert_eq!(reason, "normal");
                assert_eq!(stats.generated, 0);
            }
            other => panic!("Expected Done, got {:?}", other),
        }
    }

    #[test]
    fn build_gen_command_test() {
        let cmd = super::build_gen_command(100, "temperature=0.7", &[1, 2, 3]);
        assert_eq!(cmd, "GEN 100 temperature=0.7 1,2,3");
    }

    #[test]
    fn build_gen_i_command_test() {
        let cmd = super::build_gen_i_command(
            100,
            "temperature=0.7",
            &["/tmp/img1.png".to_string(), "/tmp/img2.png".to_string()],
            &[1, 2, 3],
        );
        assert_eq!(
            cmd,
            "GENI 100 temperature=0.7 /tmp/img1.png,/tmp/img2.png 1,2,3"
        );
    }

    #[test]
    fn build_bgen_command_test() {
        let cmd = super::build_bgen_command(0, 100, "temperature=0.7", &[1, 2, 3]);
        assert_eq!(cmd, "BGEN 0 100 temperature=0.7 1,2,3");
    }

    #[test]
    fn build_bgen_i_command_test() {
        let cmd = super::build_bgen_i_command(
            0,
            100,
            "temperature=0.7",
            &["/tmp/img1.png".to_string()],
            &[1, 2, 3],
        );
        assert_eq!(
            cmd,
            "BGENI 0 100 temperature=0.7 /tmp/img1.png 1,2,3"
        );
    }

    #[test]
    fn parse_engine_stats_empty() {
        let stats = parse_engine_stats(&[]);
        assert_eq!(stats.generated, 0);
        assert_eq!(stats.engine_ms, 0.0);
        assert_eq!(stats.total_ms, 0.0);
    }

    #[test]
    fn parse_engine_partial_stats() {
        let stats = parse_engine_stats(&["generated=5", "total_ms=100.0"]);
        assert_eq!(stats.generated, 5);
        assert_eq!(stats.engine_ms, 0.0);
        assert!((stats.total_ms - 100.0).abs() < f64::EPSILON);
    }

    #[test]
    fn unknown_command_error() {
        let result = parse_engine_line("UNKNOWN something");
        assert!(result.is_err());
    }

    #[test]
    fn build_sampling_params_basic() {
        let params = build_sampling_params(
            0.7,
            40,
            0.9,
            1.1,
            42,
            &["stop1".to_string(), "stop2".to_string()],
            "json",
        );
        assert!(params.contains("temperature=0.7"));
        assert!(params.contains("top_k=40"));
        assert!(params.contains("top_p=0.9"));
        assert!(params.contains("repetition=1.1"));
        assert!(params.contains("seed=42"));
        assert!(params.contains("stop=stop1"));
        assert!(params.contains("stop=stop2"));
        assert!(params.contains("grammar=json"));
    }

    #[test]
    fn build_sampling_params_empty() {
        let params = build_sampling_params(0.0, 0, 0.0, 1.0, 0, &[], "");
        assert!(params.is_empty());
    }

    #[test]
    fn build_chat_prompt_basic() {
        let messages = vec![
            crate::backend::Message {
                role: "system".to_string(),
                content: "You are helpful".to_string(),
                ..Default::default()
            },
            crate::backend::Message {
                role: "user".to_string(),
                content: "Hello".to_string(),
                ..Default::default()
            },
        ];
        let prompt = build_chat_prompt(&messages);
        assert!(prompt.contains("<|system|>You are helpful<|end|>"));
        assert!(prompt.contains("<|user|>Hello<|end|>"));
        assert!(prompt.ends_with("<|assistant|>"));
    }

    #[test]
    fn test_build_simple_prompt() {
        let prompt = build_simple_prompt("What is 2+2?");
        assert_eq!(prompt, "What is 2+2?\n<|assistant|>");
    }
}
