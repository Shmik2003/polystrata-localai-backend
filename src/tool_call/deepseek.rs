//! DeepSeekParser — parses DeepSeek V4 DSML-format tool calls.
//!
//! Format uses fullwidth vertical line (U+FF5C) as delimiter:
//! `<｜DSML｜invoke name="NAME">...<｜/DSML｜>`
//! `<｜DSML｜parameter name="K" string="true">V<｜/DSML｜>parameter`

use regex::Regex;

/// Fullwidth vertical line (U+FF5C) used as delimiter in DSML format.
const FULLWIDTH_VBAR: char = '\u{FF5C}';

/// A parsed tool call with name, arguments, and optional id.
pub struct ToolCall {
    pub name: String,
    pub arguments: serde_json::Value,
    pub id: Option<String>,
}

/// Parser for DeepSeek V4 DSML-format tool calls.
///
/// The format uses fullwidth vertical line (U+FF5C, `｜`) as delimiter:
/// - Opening: `<｜DSML｜>`
/// - Invoke: `invoke name="NAME"`
/// - Parameters: `<｜DSML｜>parameter name="K" string="true">V<｜/DSML｜>parameter`
/// - Closing: `<｜/DSML｜>`
pub struct DeepSeekParser;

impl DeepSeekParser {
    /// Create a new DeepSeekParser.
    pub fn new() -> Self {
        Self
    }

    /// Parse tool calls from the given text.
    ///
    /// Matches `<｜DSML｜invoke name="NAME">...<｜/DSML｜>` patterns
    /// and extracts parameters as `<｜DSML｜>parameter name="K" string="true">V<｜/DSML｜>parameter`.
    ///
    /// String values that are valid JSON numbers/booleans/null are parsed as their
    /// JSON equivalents; otherwise they remain as JSON strings.
    pub fn parse(&self, text: &str) -> Vec<ToolCall> {
        let fv = FULLWIDTH_VBAR;
        // Match: ｜DSML｜invoke name="NAME">...｜/DSML｜
        let invoke_re = Regex::new(&format!("<{}DSML{}>invoke name=\"(\\w+)\"(.*?)<{}\\/>{}", fv, fv, fv, fv)).unwrap();
        let mut calls = Vec::new();

        for cap in invoke_re.captures_iter(text) {
            let name = cap[1].to_string();
            let body = &cap[2];
            let mut args = serde_json::Map::new();

            // Match parameters: ｜DSML｜parameter name="K" string="true">V｜/DSML｜parameter
            let param_re =
                Regex::new(&format!("<{}DSML{}>parameter name=\"(\\w+)\"(?:\\s+string=\"true\")?>(.*?)<{}\\/>{}>parameter", fv, fv, fv, fv)).unwrap();
            for param_cap in param_re.captures_iter(body) {
                let key = param_cap[1].to_string();
                let value = param_cap[2].trim().to_string();
                let json_value = serde_json::from_str(&value)
                    .unwrap_or_else(|_| serde_json::Value::String(value));
                args.insert(key, json_value);
            }

            calls.push(ToolCall {
                name,
                arguments: serde_json::Value::Object(args),
                id: None,
            });
        }

        calls
    }

    /// Build a DSML-format response string from tool calls.
    pub fn build_response(&self, calls: &[ToolCall]) -> String {
        let fv = FULLWIDTH_VBAR;
        calls
            .iter()
            .map(|c| {
                let mut s = format!("<{}DSML{}>invoke name=\"{}\">", fv, fv, c.name);
                if let serde_json::Value::Object(map) = &c.arguments {
                    for (k, v) in map {
                        s.push_str(&format!(
                            "<{}DSML{}>parameter name=\"{}\" string=\"true\">{}</{}DSML{}>parameter",
                            fv, fv, k, v, fv, fv
                        ));
                    }
                }
                s.push_str(&format!("</{}DSML{}>invoke", fv, fv));
                s
            })
            .collect::<Vec<_>>()
            .join("")
    }

    /// Return the format name identifier.
    pub fn format_name(&self) -> &'static str {
        "deepseek"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_single_tool_call() {
        let parser = DeepSeekParser::new();
        let text = "<｜DSML｜invoke name=\"search\"><｜DSML｜parameter name=\"query\" string=\"true\">Rust programming<｜/DSML｜parameter><｜/DSML｜invoke>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        assert_eq!(
            calls[0].arguments.get("query").unwrap(),
            &serde_json::Value::String("Rust programming".to_string())
        );
    }

    #[test]
    fn parse_multiple_tool_calls() {
        let parser = DeepSeekParser::new();
        let text = "<｜DSML｜invoke name=\"first\"><｜/DSML｜invoke><｜DSML｜invoke name=\"second\"><｜/DSML｜invoke>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "first");
        assert_eq!(calls[1].name, "second");
    }

    #[test]
    fn parse_no_tool_calls() {
        let parser = DeepSeekParser::new();
        let text = "Just some regular text";
        let calls = parser.parse(text);
        assert!(calls.is_empty());
    }

    #[test]
    fn parse_tool_call_with_multiple_parameters() {
        let parser = DeepSeekParser::new();
        let text = "<｜DSML｜invoke name=\"search\"><｜DSML｜parameter name=\"query\" string=\"true\">Rust programming<｜/DSML｜parameter><｜DSML｜parameter name=\"limit\" string=\"false\">10<｜/DSML｜parameter><｜/DSML｜invoke>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        assert_eq!(
            calls[0].arguments.get("query").unwrap(),
            &serde_json::Value::String("Rust programming".to_string())
        );
        assert_eq!(
            calls[0].arguments.get("limit").unwrap(),
            &serde_json::Value::String("10".to_string())
        );
    }

    #[test]
    fn parse_json_coercion_numbers() {
        let parser = DeepSeekParser::new();
        let text = "<｜DSML｜invoke name=\"compute\"><｜DSML｜parameter name=\"count\" string=\"true\">42<｜/DSML｜parameter><｜/DSML｜invoke>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get("count").unwrap(), &serde_json::json!(42));
    }

    #[test]
    fn parse_json_coercion_bool() {
        let parser = DeepSeekParser::new();
        let text = "<｜DSML｜invoke name=\"toggle\"><｜DSML｜parameter name=\"enabled\" string=\"true\">true<｜/DSML｜parameter><｜/DSML｜invoke>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get("enabled").unwrap(), &serde_json::json!(true));
    }

    #[test]
    fn parse_mixed_content() {
        let parser = DeepSeekParser::new();
        let text = "Some text before<｜DSML｜invoke name=\"search\"><｜DSML｜parameter name=\"q\" string=\"true\">test<｜/DSML｜parameter><｜/DSML｜invoke>Some text after";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
    }

    #[test]
    fn parse_empty_invoke() {
        let parser = DeepSeekParser::new();
        let text = "<｜DSML｜invoke name=\"empty\"><｜/DSML｜invoke>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "empty");
        assert!(calls[0].arguments.as_object().unwrap().is_empty());
    }

    #[test]
    fn build_response_single_call() {
        let parser = DeepSeekParser::new();
        let calls = vec![ToolCall {
            name: "echo".to_string(),
            arguments: serde_json::json!({"text": "hello"}),
            id: None,
        }];
        let response = parser.build_response(&calls);
        assert!(response.contains("<｜DSML｜>invoke name=\"echo\">"));
        assert!(response.contains("<｜DSML｜>parameter name=\"text\" string=\"true\">"));
        assert!(response.contains("hello"));
        assert!(response.contains("</｜DSML｜>invoke"));
    }

    #[test]
    fn build_response_multiple_calls() {
        let parser = DeepSeekParser::new();
        let calls = vec![
            ToolCall {
                name: "first".to_string(),
                arguments: serde_json::json!({"a": "1"}),
                id: None,
            },
            ToolCall {
                name: "second".to_string(),
                arguments: serde_json::json!({"b": "2"}),
                id: None,
            },
        ];
        let response = parser.build_response(&calls);
        assert!(response.contains("name=\"first\""));
        assert!(response.contains("name=\"second\""));
    }

    #[test]
    fn build_response_empty_calls() {
        let parser = DeepSeekParser::new();
        let calls: Vec<ToolCall> = vec![];
        let response = parser.build_response(&calls);
        assert!(response.is_empty());
    }

    #[test]
    fn roundtrip() {
        let parser = DeepSeekParser::new();
        let original = "<｜DSML｜invoke name=\"search\"><｜DSML｜parameter name=\"query\" string=\"true\">Rust programming<｜/DSML｜parameter><｜/DSML｜invoke>";
        let calls = parser.parse(original);
        let rebuilt = parser.build_response(&calls);
        let reparsed = parser.parse(&rebuilt);
        assert_eq!(reparsed.len(), calls.len());
        assert_eq!(reparsed[0].name, calls[0].name);
        assert_eq!(reparsed[0].arguments, calls[0].arguments);
    }

    #[test]
    fn format_name() {
        let parser = DeepSeekParser::new();
        assert_eq!(parser.format_name(), "deepseek");
    }

    #[test]
    fn parse_parameter_without_string_attr() {
        let parser = DeepSeekParser::new();
        // Parameter without string="true" attribute should still be parsed
        let text = "<｜DSML｜invoke name=\"test\"><｜DSML｜parameter name=\"value\"><｜/DSML｜parameter><｜/DSML｜invoke>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get("value").unwrap(), &serde_json::json!(""));
    }

    #[test]
    fn parse_with_whitespace_in_parameter() {
        let parser = DeepSeekParser::new();
        let text = "<｜DSML｜invoke name=\"test\"><｜DSML｜parameter name=\"msg\" string=\"true\">  hello world  <｜/DSML｜parameter><｜/DSML｜invoke>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        // Value should be trimmed
        assert_eq!(
            calls[0].arguments.get("msg").unwrap(),
            &serde_json::Value::String("hello world".to_string())
        );
    }
}
