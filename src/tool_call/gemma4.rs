//! Gemma 4 tool call parser.
//!
//! Parses the Gemma 4 format:
//! `<|tool_call|>call:NAME{key:value,...}<|tool_call|>`

use regex::Regex;
use serde_json::Value;

/// A single tool call parsed from a Gemma 4 formatted string.
pub struct ToolCall {
    /// The name of the tool to call.
    pub name: String,
    /// The arguments for the tool call, as a JSON value.
    pub arguments: Value,
    /// An optional unique identifier for this tool call.
    pub id: Option<String>,
}

/// Parser for Gemma 4 tool call format.
///
/// Format: `<|tool_call|>call:NAME{key:value,...}<|tool_call|>`
pub struct Gemma4Parser;

/// Format a JSON value for inclusion in a Gemma 4 tool call string.
///
/// Strings are output without quotes; numbers, booleans, and null
/// are output as-is. Nested objects/arrays are serialized as JSON.
fn format_json_value(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        _ => v.to_string(),
    }
}

impl Gemma4Parser {
    /// Create a new `Gemma4Parser`.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self
    }

    /// Parse tool calls from a Gemma 4 formatted string.
    ///
    /// Matches the pattern: `<|tool_call|>call:NAME{key:value,...}<|tool_call|>`
    ///
    /// Values may be quoted (double-quoted strings) or unquoted.
    /// Unquoted values that are valid JSON numbers/booleans/null are
    /// parsed as their JSON type; otherwise they become strings.
    pub fn parse(&self, text: &str) -> Vec<ToolCall> {
        let re =
            Regex::new(r"<\|tool_call\|>call:(\w+)\{([^}]*)\}<\|tool_call\|>").unwrap();
        let mut calls = Vec::new();
        for cap in re.captures_iter(text) {
            let name = cap[1].to_string();
            let kv_str = &cap[2];
            let mut args = serde_json::Map::new();

            // Parse key:value pairs (values can be quoted or unquoted)
            for pair in kv_str.split(',') {
                let pair = pair.trim();
                if pair.is_empty() {
                    continue;
                }
                if let Some((k, v)) = pair.split_once(':') {
                    let k = k.trim();
                    let v = v.trim();
                    // Remove surrounding double quotes if present
                    let v = v
                        .strip_prefix('"')
                        .and_then(|v| v.strip_suffix('"'))
                        .unwrap_or(v);
                    // Try to parse as JSON (for numbers, booleans, null),
                    // fall back to string
                    let json_value = serde_json::from_str(v).unwrap_or_else(|_| {
                        Value::String(v.to_string())
                    });
                    args.insert(k.to_string(), json_value);
                }
            }

            calls.push(ToolCall {
                name,
                arguments: Value::Object(args),
                id: None,
            });
        }
        calls
    }

    /// Build a Gemma 4 formatted string from a slice of tool calls.
    ///
    /// Each tool call is serialized as:
    /// `<|tool_call|>call:NAME{key:value,...}<|tool_call|>`
    pub fn build_response(&self, calls: &[ToolCall]) -> String {
        calls
            .iter()
            .map(|c| {
                let mut s = format!("<|tool_call|>call:{}{{", c.name);
                let mut pairs = Vec::new();
                if let Value::Object(map) = &c.arguments {
                    for (k, v) in map {
                        pairs.push(format!("{}:{}", k, format_json_value(v)));
                    }
                }
                s.push_str(&pairs.join(","));
                s.push_str("}<|tool_call|>");
                s
            })
            .collect::<Vec<_>>()
            .join("")
    }

    /// Return the format name identifier.
    pub fn format_name(&self) -> &'static str {
        "gemma4"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_single_tool_call() {
        let parser = Gemma4Parser::new();
        let text = r#"<|tool_call|>call:search{query:"Rust programming"}<|tool_call|>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        assert_eq!(
            calls[0].arguments.get("query").unwrap(),
            "Rust programming"
        );
        assert!(calls[0].id.is_none());
    }

    #[test]
    fn parse_multiple_tool_calls() {
        let parser = Gemma4Parser::new();
        let text = r#"<|tool_call|>call:first{key:"a"}<|tool_call|><|tool_call|>call:second{key:"b"}<|tool_call|>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "first");
        assert_eq!(calls[0].arguments.get("key").unwrap(), "a");
        assert_eq!(calls[1].name, "second");
        assert_eq!(calls[1].arguments.get("key").unwrap(), "b");
    }

    #[test]
    fn parse_no_tool_calls() {
        let parser = Gemma4Parser::new();
        let calls = parser.parse("Just some regular text");
        assert!(calls.is_empty());
    }

    #[test]
    fn parse_empty_text() {
        let parser = Gemma4Parser::new();
        let calls = parser.parse("");
        assert!(calls.is_empty());
    }

    #[test]
    fn parse_mixed_content() {
        let parser = Gemma4Parser::new();
        let text = r#"Some text before <|tool_call|>call:echo{message:"hello"}<|tool_call|> and after"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "echo");
        assert_eq!(calls[0].arguments.get("message").unwrap(), "hello");
    }

    #[test]
    fn parse_unquoted_value() {
        let parser = Gemma4Parser::new();
        let text = r#"<|tool_call|>call:count{number:42}<|tool_call|>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "count");
        assert_eq!(calls[0].arguments.get("number").unwrap(), &Value::Number(42.into()));
    }

    #[test]
    fn parse_boolean_value() {
        let parser = Gemma4Parser::new();
        let text = r#"<|tool_call|>call:toggle{enabled:true}<|tool_call|>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments.get("enabled").unwrap(),
            &Value::Bool(true)
        );
    }

    #[test]
    fn parse_null_value() {
        let parser = Gemma4Parser::new();
        let text = r#"<|tool_call|>call:unset{value:null}<|tool_call|>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get("value").unwrap(), &Value::Null);
    }

    #[test]
    fn parse_float_value() {
        let parser = Gemma4Parser::new();
        let text = r#"<|tool_call|>call:temp{temp:0.75}<|tool_call|>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments.get("temp").unwrap(),
            &Value::Number(serde_json::Number::from_f64(0.75).unwrap())
        );
    }

    #[test]
    fn parse_multiple_arguments() {
        let parser = Gemma4Parser::new();
        let text = r#"<|tool_call|>call:search{query:"test",limit:10,verbose:true}<|tool_call|>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        assert_eq!(calls[0].arguments.get("query").unwrap(), "test");
        assert_eq!(
            calls[0].arguments.get("limit").unwrap(),
            &Value::Number(10.into())
        );
        assert_eq!(
            calls[0].arguments.get("verbose").unwrap(),
            &Value::Bool(true)
        );
    }

    #[test]
    fn parse_empty_arguments() {
        let parser = Gemma4Parser::new();
        let text = r#"<|tool_call|>call:noop{}<|tool_call|>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "noop");
        assert!(calls[0].arguments.is_object());
        let args = calls[0].arguments.as_object().unwrap();
        assert!(args.is_empty());
    }

    #[test]
    fn build_response_single() {
        let parser = Gemma4Parser::new();
        let calls = vec![ToolCall {
            name: "echo".to_string(),
            arguments: serde_json::json!({"text": "hello"}),
            id: None,
        }];
        let response = parser.build_response(&calls);
        assert!(response.contains("<|tool_call|>call:echo{"));
        assert!(response.contains("text:hello"));
        assert!(response.ends_with("<|tool_call|>"));
    }

    #[test]
    fn build_response_multiple() {
        let parser = Gemma4Parser::new();
        let calls = vec![
            ToolCall {
                name: "first".to_string(),
                arguments: serde_json::json!({"key": "a"}),
                id: None,
            },
            ToolCall {
                name: "second".to_string(),
                arguments: serde_json::json!({"key": "b"}),
                id: None,
            },
        ];
        let response = parser.build_response(&calls);
        assert!(response.contains("call:first"));
        assert!(response.contains("call:second"));
        // Should contain two closing markers
        assert_eq!(
            response.matches("<|tool_call|>").count(),
            4 // 2 opening + 2 closing
        );
    }

    #[test]
    fn build_empty_response() {
        let parser = Gemma4Parser::new();
        let response = parser.build_response(&[]);
        assert!(response.is_empty());
    }

    #[test]
    fn roundtrip_single() {
        let parser = Gemma4Parser::new();
        let original = r#"<|tool_call|>call:search{query:"Rust programming"}<|tool_call|>"#;
        let calls = parser.parse(original);
        let rebuilt = parser.build_response(&calls);
        // Parse the rebuilt string again
        let calls2 = parser.parse(&rebuilt);
        assert_eq!(calls.len(), calls2.len());
        assert_eq!(calls[0].name, calls2[0].name);
        assert_eq!(calls[0].arguments, calls2[0].arguments);
    }

    #[test]
    fn roundtrip_multiple() {
        let parser = Gemma4Parser::new();
        let original = r#"<|tool_call|>call:first{key:"a"}<|tool_call|><|tool_call|>call:second{key:"b"}<|tool_call|>"#;
        let calls = parser.parse(original);
        let rebuilt = parser.build_response(&calls);
        let calls2 = parser.parse(&rebuilt);
        assert_eq!(calls.len(), calls2.len());
        for (a, b) in calls.iter().zip(calls2.iter()) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.arguments, b.arguments);
        }
    }

    #[test]
    fn format_name() {
        let parser = Gemma4Parser::new();
        assert_eq!(parser.format_name(), "gemma4");
    }

    #[test]
    fn parse_nested_braces_not_matching() {
        // The regex uses [^}]* so nested braces won't match
        let parser = Gemma4Parser::new();
        let text = r#"<|tool_call|>call:echo{data:"{nested}"}<|tool_call|>"#;
        let calls = parser.parse(text);
        // The inner `}` will terminate the first match, so this should not parse
        // as a complete tool call
        assert!(calls.is_empty());
    }

    #[test]
    fn parse_with_whitespace() {
        let parser = Gemma4Parser::new();
        let text = r#"<|tool_call|>call:search{ query : "test" , limit : 5 }<|tool_call|>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        assert_eq!(calls[0].arguments.get("query").unwrap(), "test");
        assert_eq!(
            calls[0].arguments.get("limit").unwrap(),
            &Value::Number(5.into())
        );
    }

    #[test]
    fn build_response_preserves_object_order() {
        // build_response iterates over the map; order is not guaranteed
        // but the output should still be parseable
        let parser = Gemma4Parser::new();
        let calls = vec![ToolCall {
            name: "multi".to_string(),
            arguments: serde_json::json!({"a": 1, "b": 2, "c": 3}),
            id: None,
        }];
        let response = parser.build_response(&calls);
        assert!(response.contains("call:multi"));
        let calls2 = parser.parse(&response);
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].arguments.get("a").unwrap(), &Value::Number(1.into()));
        assert_eq!(calls2[0].arguments.get("b").unwrap(), &Value::Number(2.into()));
        assert_eq!(calls2[0].arguments.get("c").unwrap(), &Value::Number(3.into()));
    }

    #[test]
    fn tool_call_id_is_none() {
        let parser = Gemma4Parser::new();
        let text = r#"<|tool_call|>call:search{query:"test"}<|tool_call|>"#;
        let calls = parser.parse(text);
        for call in &calls {
            assert!(call.id.is_none());
        }
    }
}
