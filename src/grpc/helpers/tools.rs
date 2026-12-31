//! Tool and tool choice parsing for gRPC predictions.

use genai::chat::ToolChoice;

/// Parse the `PredictOptions.Tools` JSON string into a list of genai `Tool` objects.
///
/// Returns `None` if the input is empty, not a JSON array, or fails to parse.
/// Accepts both genai format and `OpenAI` format:
/// - genai: `{"name": "...", "description": "...", "parameters": {...}}`
/// - `OpenAI`: `{"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}`
///   The `parameters` key is renamed to `schema` for genai compatibility.
pub fn parse_tools_to_genai(tools_json: &str) -> Option<Vec<genai::chat::Tool>> {
    if tools_json.is_empty() {
        tracing::debug!("parse_tools_to_genai: tools_json is empty");
        return None;
    }

    let value: serde_json::Value = serde_json::from_str(tools_json).ok()?;
    let arr = value.as_array()?;
    if arr.is_empty() {
        tracing::debug!("parse_tools_to_genai: tools_json is an empty array");
        return None;
    }

    let mut tools = Vec::new();
    for (i, tool_obj) in arr.iter().enumerate() {
        // Support both genai format (flat) and OpenAI format (nested under "function").
        let function_obj = tool_obj.get("function").and_then(|v| v.as_object());

        // Extract name: check nested "function.name" first, then flat "name".
        let raw_name = if let Some(func) = function_obj {
            func.get("name").and_then(|v| v.as_str())
        } else {
            tool_obj.get("name").and_then(|v| v.as_str())
        };
        let name = raw_name
            .ok_or_else(|| {
                tracing::debug!(tool_index = i, "parse_tools_to_genai: tool missing name field");
            })
            .ok()?
            .to_string();

        let description = if let Some(func) = function_obj {
            func.get("description").and_then(|v| v.as_str())
        } else {
            tool_obj.get("description").and_then(|v| v.as_str())
        }
        .map(std::string::ToString::to_string);

        let schema = if let Some(func) = function_obj {
            func.get("parameters")
        } else {
            None
        }
        .or_else(|| tool_obj.get("parameters"))
        .or_else(|| tool_obj.get("schema"))
        .cloned();

        tracing::debug!(
            tool_index = i,
            tool_name = %name,
            format = if function_obj.is_some() { "openai" } else { "genai" },
            tool_has_description = description.is_some(),
            tool_has_schema = schema.is_some(),
            "parse_tools_to_genai: parsed tool"
        );

        // Build the tool, adding optional fields
        let mut tool = genai::chat::Tool::new(name);
        if let Some(desc) = description {
            tool = tool.with_description(desc);
        }
        if let Some(sch) = schema {
            tool = tool.with_schema(sch);
        }
        tools.push(tool);
    }

    if tools.is_empty() { None } else { Some(tools) }
}

/// Parse the `PredictOptions.ToolChoice` JSON string into a genai `ToolChoice`.
///
/// Supports OpenAI-format strings: "auto", "none", "required",
/// and the object form: {"type": "tool", "function": {"name": "..."}}.
/// Returns `None` if the input is empty, unrecognized, or fails to parse.
#[must_use]
pub fn parse_tool_choice_to_genai(
    tool_choice_json: &str,
) -> Option<ToolChoice> {
    if tool_choice_json.is_empty() {
        return None;
    }

    // Helper: map simple type strings to ToolChoice variants.
    let type_str_to_choice = |s: &str| -> Option<ToolChoice> {
        match s {
            "auto" => Some(ToolChoice::Auto),
            "none" => Some(ToolChoice::None),
            "required" => Some(ToolChoice::Required),
            _ => None,
        }
    };

    // Try simple string form first: "auto", "none", "required"
    if let Ok(inner) = serde_json::from_str::<String>(tool_choice_json.trim()) {
        return type_str_to_choice(&inner);
    }

    // Try OpenAI object form: {"type": "tool", "function": {"name": "..."}}
    let value: serde_json::Value = serde_json::from_str(tool_choice_json).ok()?;
    let obj = value.as_object()?;

    // Check for "auto" / "none" / "required" / "tool" as type values
    if let Some(type_val) = obj.get("type").and_then(|v| v.as_str()) {
        return type_str_to_choice(type_val).or_else(|| {
            if type_val == "tool" {
                let name = obj
                    .get("function")
                    .and_then(|f| f.as_object())
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    .map(ToolChoice::tool)?;
                Some(name)
            } else {
                None
            }
        });
    }

    None
}
