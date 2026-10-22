//! Glm5Parser — tool call parser for the GLM 5.3 inline XML format.
//!
//! Format: `NAME<arg_key>K</arg_key><arg_value>V</arg_value>...`

use serde_json::Value;

/// A single parsed tool call.
pub struct ToolCall {
    /// The function/tool name.
    pub name: String,
    /// Parsed arguments as a JSON object.
    pub arguments: Value,
    /// Optional identifier (not used in the raw format).
    pub id: Option<String>,
}

/// Parser for the GLM 5.3 XML-based inline format.
pub struct Glm5Parser;

impl Glm5Parser {
    /// Create a new `Glm5Parser`.
    pub fn new() -> Self {
        Self
    }

    /// Parse zero or more tool calls from the given text.
    ///
    /// Returns a vector of [`ToolCall`] structs, one per block found.
    pub fn parse(&self, text: &str) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        let mut remaining = text;

        let open_delim = "<tool_call>";
        let close_delim = "</tool_call>";

        while let Some(open_pos) = remaining.find(open_delim) {
            // Find the corresponding closing delimiter
            let close_pos = match remaining[open_pos..].find(close_delim) {
                Some(pos) => open_pos + pos,
                None => break,
            };

            let block = &remaining[open_pos + open_delim.len()..close_pos];

            // Extract function name: everything before the first `<`
            let name = if let Some(first_tag) = block.find('<') {
                block[..first_tag].to_string()
            } else {
                block.to_string()
            };

            // Extract args: everything after the name
            let args_str = if let Some(first_tag) = block.find('<') {
                &block[first_tag..]
            } else {
                ""
            };

            let mut args = serde_json::Map::new();

            // Manually extract key-value pairs from the args string.
            // Format: <arg_key>K</arg_key><arg_value>V</arg_value>...
            let mut pos = 0;
            let chars: Vec<char> = args_str.chars().collect();
            while pos < chars.len() {
                // Find the next <arg_key>
                if let Some(key_tag_start) = Self::find_substr(&chars, pos, "<arg_key>") {
                    let after_key_tag = key_tag_start + 9; // skip "<arg_key>"

                    // Find the closing </arg_key>
                    let key_close = match Self::find_substr(&chars, after_key_tag, "</arg_key>") {
                        Some(p) => p,
                        None => break,
                    };
                    let key: String = chars[after_key_tag..key_close].iter().collect();
                    let key = key.trim().to_string();
                    let after_key_close = key_close + 10; // skip "</arg_key>"

                    // Find the <arg_value> tag
                    let val_tag_start = match Self::find_substr(&chars, after_key_close, "<arg_value>") {
                        Some(p) => p,
                        None => break,
                    };
                    let after_val_tag = val_tag_start + 11; // skip "<arg_value>"

                    // Find the closing tag: either </arg_value> or the next <arg_key>
                    let val_close = Self::find_substr(&chars, after_val_tag, "</arg_value>")
                        .or_else(|| Self::find_substr(&chars, after_val_tag, "<arg_key>"));

                    let value: String = match val_close {
                        Some(end_pos) => chars[after_val_tag..end_pos].iter().collect(),
                        None => chars[after_val_tag..].iter().collect(),
                    };
                    let value = value.trim().to_string();
                    let json_value = serde_json::from_str(&value)
                        .unwrap_or(Value::String(value));
                    args.insert(key, json_value);

                    // Advance position
                    pos = match val_close {
                        Some(end_pos) => {
                            let tag_len = if chars[end_pos..].iter().take(11).collect::<String>() == "</arg_value>" {
                                11
                            } else {
                                9
                            };
                            end_pos + tag_len
                        }
                        None => chars.len(),
                    };
                } else {
                    break;
                }
            }

            calls.push(ToolCall {
                name,
                arguments: Value::Object(args),
                id: None,
            });

            // Advance past this tool call block
            remaining = &remaining[close_pos + close_delim.len()..];
        }

        calls
    }

    /// Helper to find a substring in a character slice.
    fn find_substr(chars: &[char], start: usize, target: &str) -> Option<usize> {
        let target_chars: Vec<char> = target.chars().collect();
        let target_len = target_chars.len();
        let end = chars.len() - target_len + 1;
        for i in start..end {
            if chars[i..i + target_len] == target_chars[..] {
                return Some(i);
            }
        }
        None
    }

    /// Re-serialize tool calls back into the GLM 5.3 format string.
    pub fn build_response(&self, calls: &[ToolCall]) -> String {
        calls
            .iter()
            .map(|c| {
                let mut s = String::new();
                s.push_str("<tool_call>");
                s.push_str(&c.name);
                if let Value::Object(map) = &c.arguments {
                    for (k, v) in map {
                        let value_str = match v {
                            Value::String(s) => s.clone(),
                            _ => v.to_string(),
                        };
                        s.push_str(&format!(
                            "<arg_key>{}</arg_key><arg_value>{}</arg_value>",
                            k, value_str
                        ));
                    }
                }
                s.push_str("</tool_call>");
                s
            })
            .collect()
    }

    /// Return the format name identifier.
    pub fn format_name(&self) -> &'static str {
        "glm5"
    }
}

impl Default for Glm5Parser {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_single_tool_call() {
        let parser = Glm5Parser::new();
        let text = r#"<tool_call>search<arg_key>query</arg_key><arg_value>Rust programming</arg_value></tool_call>"#;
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
    fn parse_single_tool_call_no_args() {
        let parser = Glm5Parser::new();
        let text = r#"<tool_call>ping</tool_call>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ping");
        assert_eq!(calls[0].arguments.as_object().unwrap().len(), 0);
    }

    #[test]
    fn parse_multiple_tool_calls() {
        let parser = Glm5Parser::new();
        let text = r#"<tool_call>search<arg_key>query</arg_key><arg_value>first</arg_value></tool_call><tool_call>echo<arg_key>text</arg_key><arg_value>second</arg_value></tool_call>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "search");
        assert_eq!(calls[1].name, "echo");
    }

    #[test]
    fn parse_multiple_args() {
        let parser = Glm5Parser::new();
        let text = r#"<tool_call>search<arg_key>query</arg_key><arg_value>Rust</arg_value><arg_key>limit</arg_key><arg_value>10</arg_value></tool_call>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get("query").unwrap(), "Rust");
        assert_eq!(calls[0].arguments.get("limit").unwrap(), 10);
    }

    #[test]
    fn parse_no_tool_calls() {
        let parser = Glm5Parser::new();
        let text = "Just some regular text without any tool calls";
        let calls = parser.parse(text);
        assert!(calls.is_empty());
    }

    #[test]
    fn parse_empty_string() {
        let parser = Glm5Parser::new();
        let calls = parser.parse("");
        assert!(calls.is_empty());
    }

    #[test]
    fn parse_tool_call_with_text_before_and_after() {
        let parser = Glm5Parser::new();
        let text = r#"Here is a call: <tool_call>search<arg_key>q</arg_key><arg_value>test</arg_value></tool_call> and done."#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
    }

    #[test]
    fn parse_numeric_argument() {
        let parser = Glm5Parser::new();
        let text = r#"<tool_call>count<arg_key>n</arg_key><arg_value>42</arg_value></tool_call>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get("n").unwrap(), 42);
    }

    #[test]
    fn parse_float_argument() {
        let parser = Glm5Parser::new();
        let text = r#"<tool_call>scale<arg_key>factor</arg_key><arg_value>0.75</arg_value></tool_call>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get("factor").unwrap(), 0.75);
    }

    #[test]
    fn parse_bool_argument() {
        let parser = Glm5Parser::new();
        let text = r#"<tool_call>toggle<arg_key>enabled</arg_key><arg_value>true</arg_value></tool_call>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get("enabled").unwrap(), true);
    }

    #[test]
    fn parse_null_argument() {
        let parser = Glm5Parser::new();
        let text = r#"<tool_call>reset<arg_key>value</arg_key><arg_value>null</arg_value></tool_call>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get("value").unwrap(), &Value::Null);
    }

    #[test]
    fn build_response_single_call() {
        let parser = Glm5Parser::new();
        let calls = vec![ToolCall {
            name: "echo".to_string(),
            arguments: serde_json::json!({"text": "hello"}),
            id: None,
        }];
        let response = parser.build_response(&calls);
        assert!(response.contains("<tool_call>echo"));
        assert!(response.contains("<arg_key>text</arg_key>"));
        assert!(response.contains("<arg_value>hello</arg_value>"));
        assert!(response.ends_with("</tool_call>"));
    }

    #[test]
    fn build_response_multiple_calls() {
        let parser = Glm5Parser::new();
        let calls = vec![
            ToolCall {
                name: "search".to_string(),
                arguments: serde_json::json!({"query": "test"}),
                id: None,
            },
            ToolCall {
                name: "count".to_string(),
                arguments: serde_json::json!({"n": 42}),
                id: None,
            },
        ];
        let response = parser.build_response(&calls);
        assert!(response.contains("<tool_call>search"));
        assert!(response.contains("<tool_call>count"));
    }

    #[test]
    fn build_response_empty_calls() {
        let parser = Glm5Parser::new();
        let response = parser.build_response(&[]);
        assert_eq!(response, "");
    }

    #[test]
    fn format_name() {
        let parser = Glm5Parser::new();
        assert_eq!(parser.format_name(), "glm5");
    }

    #[test]
    fn round_trip() {
        let parser = Glm5Parser::new();
        let original = r#"<tool_call>search<arg_key>query</arg_key><arg_value>Rust programming</arg_value></tool_call>"#;
        let calls = parser.parse(original);
        let rebuilt = parser.build_response(&calls);
        // Re-parse the rebuilt string to verify round-trip integrity
        let calls2 = parser.parse(&rebuilt);
        assert_eq!(calls.len(), calls2.len());
        assert_eq!(calls[0].name, calls2[0].name);
        assert_eq!(calls[0].arguments, calls2[0].arguments);
    }

    #[test]
    fn default_constructor() {
        let _parser = Glm5Parser;
    }

    #[test]
    fn parse_three_args() {
        let parser = Glm5Parser::new();
        let text = r#"<tool_call>api<arg_key>url</arg_key><arg_value>https://example.com</arg_value><arg_key>method</arg_key><arg_value>GET</arg_value><arg_key>timeout</arg_key><arg_value>30</arg_value></tool_call>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "api");
        assert_eq!(
            calls[0].arguments.get("url").unwrap(),
            "https://example.com"
        );
        assert_eq!(calls[0].arguments.get("method").unwrap(), "GET");
        assert_eq!(calls[0].arguments.get("timeout").unwrap(), 30);
    }

    #[test]
    fn parse_value_with_special_chars() {
        let parser = Glm5Parser::new();
        let text = r#"<tool_call>search<arg_key>query</arg_key><arg_value>hello world &amp; more</arg_value></tool_call>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments.get("query").unwrap(),
            "hello world &amp; more"
        );
    }

    #[test]
    fn parse_value_with_escaped_quotes() {
        let parser = Glm5Parser::new();
        let text = r#"<tool_call>echo<arg_key>text</arg_key><arg_value>say "hello"</arg_value></tool_call>"#;
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments.get("text").unwrap(),
            r#"say "hello""#
        );
    }
}
