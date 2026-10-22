//! LFM2 tool call parser.
//!
//! Parses the LFM2 format (used by LFM2.5):
//! `<|tool_call_start|>[NAME(K='V', ...)]<|tool_call_end|>`

use regex::Regex;
use serde_json::Value;

/// A single tool call parsed from an LFM2 formatted string.
pub struct ToolCall {
    /// The name of the tool to call.
    pub name: String,
    /// The arguments for the tool call, as a JSON value.
    pub arguments: Value,
    /// An optional unique identifier for this tool call.
    pub id: Option<String>,
}

/// Parser for LFM2 tool call format.
///
/// Format: `<|tool_call_start|>[NAME(K='V', ...)]<|tool_call_end|>`
pub struct Lfm2Parser;

impl Lfm2Parser {
    /// Create a new `Lfm2Parser`.
    pub fn new() -> Self {
        Self
    }

    /// Parse tool calls from an LFM2 formatted string.
    ///
    /// Matches the pattern: `<|tool_call_start|>[NAME(K='V', ...)]<|tool_call_end|>`
    ///
    /// Parameters use single quotes for values: `K='V'`.
    /// Values that are valid JSON numbers/booleans/null are parsed as their
    /// JSON equivalents; otherwise they remain as JSON strings.
    pub fn parse(&self, text: &str) -> Vec<ToolCall> {
        // Outer regex: match the full call block
        let outer_re =
            Regex::new(r"<\|tool_call_start\|>\[(.*?)\]<\|tool_call_end\|>").unwrap();
        // Inner regex: match individual tool calls
        let call_re = Regex::new(r"(\w+)\(([^)]*)\)").unwrap();
        // Parameter regex: match K='V' pairs (single-quoted values)
        let kv_re = Regex::new(r"(\w+)\s*=\s*'([^']*)'").unwrap();
        let mut calls = Vec::new();

        for cap in outer_re.captures_iter(text) {
            let body = &cap[1];

            for call_cap in call_re.captures_iter(body) {
                let name = call_cap[1].to_string();
                let args_str = &call_cap[2];
                let mut args = serde_json::Map::new();

                // Parse K='V' pairs (single-quoted values)
                if !args_str.trim().is_empty() {
                    for kv_cap in kv_re.captures_iter(args_str) {
                        let key = kv_cap[1].to_string();
                        let value = kv_cap[2].trim().to_string();
                        // Try to parse as JSON (for numbers, booleans, null),
                        // fall back to string
                        let json_value = serde_json::from_str(&value)
                            .unwrap_or(Value::String(value));
                        args.insert(key, json_value);
                    }
                }

                calls.push(ToolCall {
                    name,
                    arguments: Value::Object(args),
                    id: None,
                });
            }
        }

        calls
    }

    /// Build an LFM2 formatted string from a slice of tool calls.
    ///
    /// Each tool call is serialized as:
    /// `<|tool_call_start|>[NAME(K='V', ...)]<|tool_call_end|>`
    pub fn build_response(&self, calls: &[ToolCall]) -> String {
        calls
            .iter()
            .map(|c| {
                let mut s = "<|tool_call_start|>".to_string();
                s.push_str(&format!("[{}(", c.name));
                let mut pairs = Vec::new();
                if let Value::Object(map) = &c.arguments {
                    for (k, v) in map {
                        // Escape single quotes in values for LFM2 format
                        let escaped = match v {
                            Value::String(s) => s.replace('\'', "\\'"),
                            _ => v.to_string().replace('\'', "\\'"),
                        };
                        pairs.push(format!("{}='{}'", k, escaped));
                    }
                }
                s.push_str(&pairs.join(", "));
                s.push_str(")]<|tool_call_end|>");
                s
            })
            .collect::<Vec<_>>()
            .join("")
    }

    /// Return the format name identifier.
    pub fn format_name(&self) -> &'static str {
        "lfm2"
    }
}

impl Default for Lfm2Parser {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_single_tool_call() {
        let parser = Lfm2Parser::new();
        let text = "<|tool_call_start|>[search(query='Rust programming')]<|tool_call_end|>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        assert_eq!(
            calls[0].arguments.get("query").unwrap(),
            &Value::String("Rust programming".to_string())
        );
        assert!(calls[0].id.is_none());
    }

    #[test]
    fn parse_multiple_tool_calls() {
        let parser = Lfm2Parser::new();
        let text = "<|tool_call_start|>[first(key='a'), second(key='b')]<|tool_call_end|>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "first");
        assert_eq!(calls[0].arguments.get("key").unwrap(), &Value::String("a".to_string()));
        assert_eq!(calls[1].name, "second");
        assert_eq!(calls[1].arguments.get("key").unwrap(), &Value::String("b".to_string()));
    }

    #[test]
    fn parse_no_tool_calls() {
        let parser = Lfm2Parser::new();
        let calls = parser.parse("Just some regular text");
        assert!(calls.is_empty());
    }

    #[test]
    fn parse_empty_text() {
        let parser = Lfm2Parser::new();
        let calls = parser.parse("");
        assert!(calls.is_empty());
    }

    #[test]
    fn parse_mixed_content() {
        let parser = Lfm2Parser::new();
        let text = "Some text before <|tool_call_start|>[echo(message='hello')]<|tool_call_end|> and after";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "echo");
        assert_eq!(
            calls[0].arguments.get("message").unwrap(),
            &Value::String("hello".to_string())
        );
    }

    #[test]
    fn parse_multiple_calls_in_one_block() {
        let parser = Lfm2Parser::new();
        let text = "<|tool_call_start|>[tool_a(arg1='x'), tool_b(arg2='y'), tool_c(arg3='z')]<|tool_call_end|>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].name, "tool_a");
        assert_eq!(calls[0].arguments.get("arg1").unwrap(), &Value::String("x".to_string()));
        assert_eq!(calls[1].name, "tool_b");
        assert_eq!(calls[1].arguments.get("arg2").unwrap(), &Value::String("y".to_string()));
        assert_eq!(calls[2].name, "tool_c");
        assert_eq!(calls[2].arguments.get("arg3").unwrap(), &Value::String("z".to_string()));
    }

    #[test]
    fn parse_multiple_blocks() {
        let parser = Lfm2Parser::new();
        let text = "<|tool_call_start|>[first(key='a')]<|tool_call_end|>middle<|tool_call_start|>[second(key='b')]<|tool_call_end|>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 2);
    }

    #[test]
    fn parse_empty_arguments() {
        let parser = Lfm2Parser::new();
        let text = "<|tool_call_start|>[noop()]<|tool_call_end|>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "noop");
        assert!(calls[0].arguments.is_object());
        assert!(calls[0].arguments.as_object().unwrap().is_empty());
    }

    #[test]
    fn parse_with_whitespace_in_params() {
        let parser = Lfm2Parser::new();
        let text = "<|tool_call_start|>[search( query = 'Rust' , limit = '10' )]<|tool_call_end|>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        assert_eq!(
            calls[0].arguments.get("query").unwrap(),
            &Value::String("Rust".to_string())
        );
        assert_eq!(
            calls[0].arguments.get("limit").unwrap(),
            &Value::Number(10.into())
        );
    }

    #[test]
    fn parse_integer_value_coercion() {
        let parser = Lfm2Parser::new();
        let text = "<|tool_call_start|>[count(value='42')]<|tool_call_end|>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments.get("value").unwrap(),
            &Value::Number(serde_json::Number::from(42))
        );
    }

    #[test]
    fn parse_float_value_coercion() {
        let parser = Lfm2Parser::new();
        let text = "<|tool_call_start|>[temp(value='0.75')]<|tool_call_end|>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments.get("value").unwrap(),
            &Value::Number(serde_json::Number::from_f64(0.75).unwrap())
        );
    }

    #[test]
    fn parse_boolean_value_coercion() {
        let parser = Lfm2Parser::new();
        let text = "<|tool_call_start|>[toggle(enabled='true')]<|tool_call_end|>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments.get("enabled").unwrap(),
            &Value::Bool(true)
        );
    }

    #[test]
    fn parse_null_value_coercion() {
        let parser = Lfm2Parser::new();
        let text = "<|tool_call_start|>[unset(value='null')]<|tool_call_end|>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get("value").unwrap(), &Value::Null);
    }

    #[test]
    fn parse_multiple_arguments() {
        let parser = Lfm2Parser::new();
        let text = "<|tool_call_start|>[search(query='test',limit='10',verbose='true')]<|tool_call_end|>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        assert_eq!(
            calls[0].arguments.get("query").unwrap(),
            &Value::String("test".to_string())
        );
        assert_eq!(
            calls[0].arguments.get("limit").unwrap(),
            &Value::Number(serde_json::Number::from(10))
        );
        assert_eq!(
            calls[0].arguments.get("verbose").unwrap(),
            &Value::Bool(true)
        );
    }

    #[test]
    fn build_response_single() {
        let parser = Lfm2Parser::new();
        let calls = vec![ToolCall {
            name: "echo".to_string(),
            arguments: serde_json::json!({"text": "hello"}),
            id: None,
        }];
        let response = parser.build_response(&calls);
        assert!(response.contains("<|tool_call_start|>"));
        assert!(response.contains("echo("));
        assert!(response.contains("text='hello'"));
        assert!(response.ends_with("<|tool_call_end|>"));
    }

    #[test]
    fn build_response_multiple() {
        let parser = Lfm2Parser::new();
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
        assert!(response.contains("first("));
        assert!(response.contains("second("));
        assert!(response.contains("<|tool_call_start|>"));
        assert!(response.contains("<|tool_call_end|>"));
    }

    #[test]
    fn build_empty_response() {
        let parser = Lfm2Parser::new();
        let response = parser.build_response(&[]);
        assert!(response.is_empty());
    }

    #[test]
    fn build_response_preserves_values() {
        let parser = Lfm2Parser::new();
        let calls = vec![ToolCall {
            name: "multi".to_string(),
            arguments: serde_json::json!({"a": "1", "b": "2", "c": "3"}),
            id: None,
        }];
        let response = parser.build_response(&calls);
        assert!(response.contains("multi("));
        // Parse it back and verify values
        let reparsed = parser.parse(&response);
        assert_eq!(reparsed.len(), 1);
        assert_eq!(
            reparsed[0].arguments.get("a").unwrap(),
            &Value::Number(serde_json::Number::from(1))
        );
        assert_eq!(
            reparsed[0].arguments.get("b").unwrap(),
            &Value::Number(serde_json::Number::from(2))
        );
        assert_eq!(
            reparsed[0].arguments.get("c").unwrap(),
            &Value::Number(serde_json::Number::from(3))
        );
    }

    #[test]
    fn roundtrip_single() {
        let parser = Lfm2Parser::new();
        let original = "<|tool_call_start|>[search(query='Rust programming')]<|tool_call_end|>";
        let calls = parser.parse(original);
        let rebuilt = parser.build_response(&calls);
        let reparsed = parser.parse(&rebuilt);
        assert_eq!(reparsed.len(), calls.len());
        assert_eq!(reparsed[0].name, calls[0].name);
        assert_eq!(reparsed[0].arguments, calls[0].arguments);
    }

    #[test]
    fn roundtrip_multiple() {
        let parser = Lfm2Parser::new();
        let original = "<|tool_call_start|>[first(key='a'), second(key='b')]<|tool_call_end|>";
        let calls = parser.parse(original);
        let rebuilt = parser.build_response(&calls);
        let reparsed = parser.parse(&rebuilt);
        assert_eq!(reparsed.len(), calls.len());
        for (a, b) in calls.iter().zip(reparsed.iter()) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.arguments, b.arguments);
        }
    }

    #[test]
    fn roundtrip_with_json_coercion() {
        let parser = Lfm2Parser::new();
        let original = "<|tool_call_start|>[compute(count='42',active='true',val='null')]<|tool_call_end|>";
        let calls = parser.parse(original);
        let rebuilt = parser.build_response(&calls);
        let reparsed = parser.parse(&rebuilt);
        assert_eq!(reparsed.len(), calls.len());
        assert_eq!(reparsed[0].arguments, calls[0].arguments);
    }

    #[test]
    fn format_name() {
        let parser = Lfm2Parser::new();
        assert_eq!(parser.format_name(), "lfm2");
    }

    #[test]
    fn tool_call_id_is_none() {
        let parser = Lfm2Parser::new();
        let text = "<|tool_call_start|>[search(query='test')]<|tool_call_end|>";
        let calls = parser.parse(text);
        for call in &calls {
            assert!(call.id.is_none());
        }
    }

    #[test]
    fn parse_value_with_spaces() {
        let parser = Lfm2Parser::new();
        let text = "<|tool_call_start|>[search(query='hello world')]<|tool_call_end|>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments.get("query").unwrap(),
            &Value::String("hello world".to_string())
        );
    }

    #[test]
    fn default_trait() {
        let parser = Lfm2Parser::new();
        assert_eq!(parser.format_name(), "lfm2");
    }

    #[test]
    fn tool_name_with_underscore() {
        let parser = Lfm2Parser::new();
        let text = "<|tool_call_start|>[my_tool(arg='val')]<|tool_call_end|>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "my_tool");
    }

    #[test]
    fn multiple_blocks_in_text() {
        let parser = Lfm2Parser::new();
        let text = "Header <|tool_call_start|>[a(x='1')]<|tool_call_end|> Body <|tool_call_start|>[b(y='2')]<|tool_call_end|> Footer";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[1].name, "b");
    }
}
