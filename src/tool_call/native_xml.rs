//! Native XML tool call parser for Qwen3.8, Qwen3.6, and Ornith models.
//!
//! This parser handles the XML-style tool call format used by models in the
//! Qwen3 family and Ornith:
//!
//! The format uses:
//! - Opening delimiter: newline + <tool_call>
//! - Function tag: <function=NAME>...</function>
//! - Parameter tag: <parameter=KEY>\nvalue\n</parameter>
//! - Closing delimiter: </tool_call> + newline

use regex::Regex;
use serde_json::Value;
use std::collections::HashMap;

/// A parsed tool call with its name, arguments, and optional ID.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    /// The name of the tool/function to call.
    pub name: String,
    /// The arguments as a JSON map.
    pub arguments: Value,
    /// Optional call ID (not used in native XML format).
    pub id: Option<String>,
}

impl ToolCall {
    /// Create a new ToolCall with the given name and arguments.
    pub fn new(name: impl Into<String>, arguments: Value) -> Self {
        Self {
            name: name.into(),
            arguments,
            id: None,
        }
    }
}

/// Parses native XML tool call blocks from text streams.
pub struct NativeXmlParser {
    block_re: Regex,
    function_re: Regex,
    parameter_re: Regex,
}

impl NativeXmlParser {
    pub fn new() -> Self {
        Self {
            block_re: Regex::new(r"\n?<tool_call>\n?(.*?)</tool_call>\n?").unwrap(),
            function_re: Regex::new(r"<function=([A-Za-z_][A-Za-z0-9_.\-]*)>(.*?)</function>").unwrap(),
            parameter_re: Regex::new(
                r#"<parameter(?:=([A-Za-z_][A-Za-z0-9_.\-]*)|\s+name="([A-Za-z_][A-Za-z0-9_.\-]*)")>(.*?)</parameter>"#,
            )
            .unwrap(),
        }
    }

    /// Parse a complete text and extract all tool calls found within it.
    pub fn parse(&self, text: &str) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        for cap in self.block_re.captures_iter(text) {
            let block = &cap[1];
            if let Some(func_cap) = self.function_re.captures(block) {
                let name = func_cap[1].to_string();
                let func_body = &func_cap[2];
                let mut args: HashMap<String, Value> = HashMap::new();
                for param_cap in self.parameter_re.captures_iter(func_body) {
                    let key = param_cap
                        .get(1)
                        .or_else(|| param_cap.get(2))
                        .map(|m| m.as_str())
                        .unwrap_or("");
                    let raw_value = param_cap.get(3).map(|m| m.as_str()).unwrap_or("");
                    let value = Self::extract_parameter_value(raw_value);
                    args.insert(key.to_string(), Value::String(value));
                }
                let arguments = Value::Object(serde_json::Map::from_iter(args.into_iter()));
                calls.push(ToolCall::new(name, arguments));
            }
        }
        calls
    }

    /// Parse a single text and return the first tool call found, if any.
    pub fn parse_first(&self, text: &str) -> Option<ToolCall> {
        self.parse(text).into_iter().next()
    }

    /// Extract the parameter value, handling newline-delimited values.
    fn extract_parameter_value(raw: &str) -> String {
        if raw.starts_with('\n') && raw.ends_with('\n') && raw.len() > 1 {
            raw[1..raw.len() - 1].to_string()
        } else if raw.ends_with('\n') && raw.len() > 1 {
            raw[..raw.len() - 1].to_string()
        } else {
            raw.to_string()
        }
    }
}

impl Default for NativeXmlParser {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_simple_function_call() {
        let parser = NativeXmlParser::new();
        let text = "<tool_call>\n<function=search>\n<parameter=query>\nRust programming\n</parameter>\n</function>\n</tool_call>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        assert_eq!(calls[0].id, None);
        let args = calls[0].arguments.as_object().unwrap();
        assert_eq!(args.get("query").unwrap().as_str().unwrap(), "Rust programming");
    }

    #[test]
    fn test_parse_multiple_parameters() {
        let parser = NativeXmlParser::new();
        let text = "<tool_call>\n<function=execute_command>\n<parameter=command>\nnpm run build\n</parameter>\n<parameter=cwd>\n/home/user/project\n</parameter>\n<parameter=timeout>\n300\n</parameter>\n</function>\n</tool_call>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "execute_command");
        let args = calls[0].arguments.as_object().unwrap();
        assert_eq!(args.get("command").unwrap().as_str().unwrap(), "npm run build");
        assert_eq!(args.get("cwd").unwrap().as_str().unwrap(), "/home/user/project");
        assert_eq!(args.get("timeout").unwrap().as_str().unwrap(), "300");
    }

    #[test]
    fn test_parse_no_tool_call() {
        let parser = NativeXmlParser::new();
        let text = "No tool call here, just plain text.";
        assert!(parser.parse(text).is_empty());
    }

    #[test]
    fn test_parse_with_leading_text() {
        let parser = NativeXmlParser::new();
        let text = "Backend-Build ebenfalls erfolgreich. Jetzt der Frontend-Build:\n\n<tool_call>\n<function=execute_command>\n<parameter=command>\nnpm run build --workspace frontend\n</parameter>\n</function>\n</tool_call>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "execute_command");
        let args = calls[0].arguments.as_object().unwrap();
        assert_eq!(args.get("command").unwrap().as_str().unwrap(), "npm run build --workspace frontend");
    }

    #[test]
    fn test_parse_inline_format() {
        let parser = NativeXmlParser::new();
        let text = "<tool_call><function=status></function></tool_call>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "status");
        assert!(calls[0].arguments.as_object().unwrap().is_empty());
    }

    #[test]
    fn test_parse_multiple_tool_calls() {
        let parser = NativeXmlParser::new();
        let text = "<tool_call>\n<function=tool_one>\n<parameter=arg1>\nvalue1\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=tool_two>\n<parameter=arg2>\nvalue2\n</parameter>\n</function>\n</tool_call>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "tool_one");
        assert_eq!(calls[1].name, "tool_two");
    }

    #[test]
    fn test_parse_first_returns_only_first_call() {
        let parser = NativeXmlParser::new();
        let text = "<tool_call>\n<function=first>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=second>\n<parameter=y>\n2\n</parameter>\n</function>\n</tool_call>";
        let call = parser.parse_first(text);
        assert!(call.is_some());
        assert_eq!(call.unwrap().name, "first");
    }

    #[test]
    fn test_parse_first_no_calls() {
        let parser = NativeXmlParser::new();
        assert!(parser.parse_first("No tool calls here.").is_none());
    }

    #[test]
    fn test_parameter_value_extraction_strips_newlines() {
        assert_eq!(NativeXmlParser::extract_parameter_value("\nhello\n"), "hello");
        assert_eq!(NativeXmlParser::extract_parameter_value("\nvalue with spaces\n"), "value with spaces");
    }

    #[test]
    fn test_parameter_value_no_extraction_for_inline() {
        assert_eq!(NativeXmlParser::extract_parameter_value("inline_value"), "inline_value");
    }

    #[test]
    fn test_parameter_value_empty_content() {
        assert_eq!(NativeXmlParser::extract_parameter_value(""), "");
    }

    #[test]
    fn test_tool_call_construction() {
        let call = ToolCall::new("test_tool", Value::String("args".to_string()));
        assert_eq!(call.name, "test_tool");
        assert_eq!(call.arguments, Value::String("args".to_string()));
        assert_eq!(call.id, None);
    }

    #[test]
    fn test_xml_collision_preserves_literal_closing_tags_in_value() {
        let parser = NativeXmlParser::new();
        let text = "<tool_call>\n<function=write_file>\n<parameter=content>\n{}\n</parameter>\n</function>\n</tool_call>";
        let value = "literal </tool_call> stays inside the argument";
        let text = format!("\n<tool_call>\n<function=write_file>\n<parameter=content>\n{}\n</parameter>\n</function>\n</tool_call>", value);
        let calls = parser.parse(&text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_file");
        let args = calls[0].arguments.as_object().unwrap();
        assert_eq!(args.get("content").unwrap().as_str().unwrap(), value);
    }

    #[test]
    fn test_parameter_with_name_attribute() {
        let parser = NativeXmlParser::new();
        let text = "<tool_call>\n<function=update_todo_list>\n<parameter=todos>\n[ ] Task 1\n</parameter>\n<parameter name=\"todos\">[ ] Task 1\n</parameter>\n</function>\n</tool_call>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "update_todo_list");
        let args = calls[0].arguments.as_object().unwrap();
        assert_eq!(args.get("todos").unwrap().as_str().unwrap(), "[ ] Task 1");
    }

    #[test]
    fn test_parameter_name_pattern_variations() {
        let parser = NativeXmlParser::new();
        let text = "<tool_call><function=my.tool-name><parameter=my_key>value\n</parameter>\n</function>\n</tool_call>";
        let calls = parser.parse(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "my.tool-name");
        let args = calls[0].arguments.as_object().unwrap();
        assert_eq!(args.get("my_key").unwrap().as_str().unwrap(), "value");
    }

}
