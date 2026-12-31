use crate::grpc::helpers;

use serde_json;

// ============================================================================
// parse_tools_to_genai
// ============================================================================

#[test]
fn parse_tools_to_genai_empty_string_returns_none() {
    assert!(helpers::parse_tools_to_genai("").is_none());
}

#[test]
fn parse_tools_to_genai_empty_array_returns_none() {
    assert!(helpers::parse_tools_to_genai("[]").is_none());
}

#[test]
fn parse_tools_to_genai_invalid_json_returns_none() {
    assert!(helpers::parse_tools_to_genai("not json").is_none());
}

#[test]
fn parse_tools_to_genai_single_tool() {
    let json = r#"[{"name": "web_search", "description": "Search the web", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}]"#;
    let tools = helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 1);
    let name_str = match &tools[0].name {
        genai::chat::ToolName::Custom(n) => n.as_str(),
        _ => "",
    };
    assert_eq!(name_str, "web_search");
    assert_eq!(tools[0].description.as_deref(), Some("Search the web"));
    assert!(tools[0].schema.is_some());
}

#[test]
fn parse_tools_to_genai_multiple_tools() {
    let json = r#"[
        {"name": "web_search", "parameters": {"type": "object"}},
        {"name": "read_file", "description": "Read a file", "parameters": {"type": "object"}}
    ]"#;
    let tools = helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 2);
}

#[test]
fn parse_tools_to_genai_uses_schema_key_when_parameters_missing() {
    let json = r#"[{"name": "my_tool", "schema": {"type": "object"}}]"#;
    let tools = helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert!(tools[0].schema.is_some());
}

#[test]
fn parse_tools_to_genai_parameters_takes_precedence_over_schema() {
    let json = r#"[{"name": "my_tool", "parameters": {"type": "object", "purpose": "params"}, "schema": {"type": "object", "purpose": "schema"}}]"#;
    let tools = helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    let schema_str = serde_json::to_string(&tools[0].schema.as_ref().unwrap()).unwrap();
    assert!(schema_str.contains("params"));
    assert!(!schema_str.contains("schema"));
}

#[test]
fn parse_tools_to_genai_openai_format() {
    let json = r#"[{"type":"function","function":{"name":"web_search","description":"Search the web","parameters":{"type":"object","properties":{"query":{"type":"string"}}}}}]"#;
    let tools = helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 1);
    let name_str = match &tools[0].name {
        genai::chat::ToolName::Custom(n) => n.as_str(),
        _ => "",
    };
    assert_eq!(name_str, "web_search");
    assert_eq!(tools[0].description.as_deref(), Some("Search the web"));
    assert!(tools[0].schema.is_some());
}

#[test]
fn parse_tools_to_genai_openai_format_no_description() {
    let json = r#"[{"type":"function","function":{"name":"tool_no_desc","parameters":{"type":"object"}}}]"#;
    let tools = helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].description, None);
}

#[test]
fn parse_tools_to_genai_openai_format_multiple_tools() {
    let json = r#"[
        {"type":"function","function":{"name":"tool_a","parameters":{"type":"object"}}},
        {"type":"function","function":{"name":"tool_b","parameters":{"type":"object"}}}
    ]"#;
    let tools = helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 2);
}

#[test]
fn parse_tools_to_genai_openai_format_with_parameters_takes_precedence() {
    let json = r#"[{"type":"function","function":{"name":"my_tool","parameters":{"type":"object","purpose":"params"},"schema":{"type":"object","purpose":"schema"}}}]"#;
    let tools = helpers::parse_tools_to_genai(json);
    assert!(tools.is_some());
    let tools = tools.unwrap();
    let schema_str = serde_json::to_string(&tools[0].schema.as_ref().unwrap()).unwrap();
    assert!(schema_str.contains("params"));
    assert!(!schema_str.contains("schema"));
}

// ============================================================================
// parse_tool_choice_to_genai
// ============================================================================

#[test]
fn parse_tool_choice_empty_string_returns_none() {
    assert!(helpers::parse_tool_choice_to_genai("").is_none());
}

#[test]
fn parse_tool_choice_auto_string() {
    let choice = helpers::parse_tool_choice_to_genai(r#""auto""#);
    assert!(choice.is_some());
    assert!(matches!(choice.unwrap(), genai::chat::ToolChoice::Auto));
}

#[test]
fn parse_tool_choice_none_string() {
    let choice = helpers::parse_tool_choice_to_genai(r#""none""#);
    assert!(matches!(choice.unwrap(), genai::chat::ToolChoice::None));
}

#[test]
fn parse_tool_choice_required_string() {
    let choice = helpers::parse_tool_choice_to_genai(r#""required""#);
    assert!(matches!(choice.unwrap(), genai::chat::ToolChoice::Required));
}

#[test]
fn parse_tool_choice_invalid_string_returns_none() {
    assert!(helpers::parse_tool_choice_to_genai(r#""unknown""#).is_none());
}

#[test]
fn parse_tool_choice_invalid_json_returns_none() {
    assert!(helpers::parse_tool_choice_to_genai("not json").is_none());
}

#[test]
fn parse_tool_choice_tool_object_form() {
    let choice = helpers::parse_tool_choice_to_genai(
        r#"{"type":"tool","function":{"name":"web_search"}}"#,
    );
    assert!(choice.is_some());
    let choice = choice.unwrap();
    match choice {
        genai::chat::ToolChoice::Tool { name } => assert_eq!(name, "web_search"),
        _ => panic!("expected ToolChoice::Tool"),
    }
}

#[test]
fn parse_tool_choice_auto_object_form() {
    let choice = helpers::parse_tool_choice_to_genai(r#"{"type":"auto"}"#);
    assert!(matches!(choice.unwrap(), genai::chat::ToolChoice::Auto));
}
