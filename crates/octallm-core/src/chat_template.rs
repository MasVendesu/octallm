//! Qwen4 chat-template rendering (a faithful port of the checkpoint's
//! `chat_template.jinja`, without a Jinja dependency).

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ToolCall {
    pub name: String,
    /// pre-serialised JSON arguments
    pub arguments: serde_json::Value,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default)]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn user(content: impl Into<String>) -> Self {
        ChatMessage { role: "user".into(), content: Some(content.into()), tool_calls: vec![], name: None }
    }
    pub fn system(content: impl Into<String>) -> Self {
        ChatMessage { role: "system".into(), content: Some(content.into()), tool_calls: vec![], name: None }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        ChatMessage { role: "assistant".into(), content: Some(content.into()), tool_calls: vec![], name: None }
    }
    pub fn tool(content: impl Into<String>) -> Self {
        ChatMessage { role: "tool".into(), content: Some(content.into()), tool_calls: vec![], name: None }
    }
}

#[derive(Debug, Clone)]
pub struct TemplateOptions {
    /// Append `<|im_start|>assistant\n` (and ` thinking\n` when thinking).
    pub add_generation_prompt: bool,
    /// Thinking mode prepends an open ` thinking` block (the checkpoint's default).
    pub thinking: bool,
    /// System prompt used when the first message is not a system message.
    /// The reference template uses `Reasoning effort is set to high.`
    pub default_system: Option<String>,
    /// Optional tool definitions (already JSON values) appended to the system turn.
    pub tools: Vec<serde_json::Value>,
}

impl Default for TemplateOptions {
    fn default() -> Self {
        TemplateOptions {
            add_generation_prompt: true,
            thinking: true,
            default_system: None,
            tools: Vec::new(),
        }
    }
}

const TOOLS_PREAMBLE: &str = r#"
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
"#;

const TOOLS_EPILOGUE: &str = r#"
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call>
"#;

fn tool_call_block(tc: &ToolCall) -> String {
    let mut s = String::from("<tool_call>\n");
    s.push_str(&format!("<function={}>\n", tc.name));
    match &tc.arguments {
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                s.push_str(&format!("<parameter={k}>\n"));
                match v {
                    serde_json::Value::String(st) => s.push_str(st),
                    other => s.push_str(&serde_json::to_string(other).unwrap_or_default()),
                }
                s.push_str("\n</parameter>\n");
            }
        }
        other => {
            s.push_str(&serde_json::to_string(other).unwrap_or_default());
            s.push('\n');
        }
    }
    s.push_str("</function>\n</tool_call>");
    s
}

/// Renders messages with the checkpoint's chat template.
pub fn render(messages: &[ChatMessage], opts: &TemplateOptions) -> String {
    let mut out = String::new();
    let start_idx = if messages.first().map(|m| m.role == "system").unwrap_or(false) {
        let sys = messages[0].content.clone().unwrap_or_default();
        out.push_str("<|im_start|>system\n");
        out.push_str(&sys);
        1
    } else {
        out.push_str("<|im_start|>system\n");
        out.push_str(
            opts.default_system
                .as_deref()
                .unwrap_or("Reasoning effort is set to high."),
        );
        0
    };
    if !opts.tools.is_empty() {
        out.push_str(TOOLS_PREAMBLE);
        for t in &opts.tools {
            out.push_str(&serde_json::to_string(t).unwrap_or_default());
            out.push('\n');
        }
        out.push_str(TOOLS_EPILOGUE.trim_end_matches('\n'));
    }
    out.push_str("<|im_end|>");

    for m in &messages[start_idx.min(messages.len())..] {
        match m.role.as_str() {
            "tool" => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(m.content.as_deref().unwrap_or(""));
                out.push_str("<|im_end|>");
            }
            "assistant" => {
                out.push_str("<|im_start|>assistant\n");
                if let Some(c) = &m.content {
                    if !c.is_empty() {
                        out.push_str(c);
                    }
                }
                for tc in &m.tool_calls {
                    out.push_str(&tool_call_block(tc));
                }
                out.push_str("<|im_end|>");
            }
            role => {
                out.push_str(&format!("<|im_start|>{role}\n"));
                out.push_str(m.content.as_deref().unwrap_or(""));
                out.push_str("<|im_end|>");
            }
        }
    }
    if opts.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        if opts.thinking {
            out.push_str(" thinking\n");
        }
    }
    out
}

/// Non-thinking rendering: no ` thinking` block is opened, and the default system
/// prompt asks for a direct answer (matches the card's `reasoning_effort="off"`).
pub fn render_no_think(messages: &[ChatMessage]) -> String {
    let mut opts = TemplateOptions::default();
    opts.thinking = false;
    opts.default_system = Some("Reasoning effort is set to off.".into());
    render(messages, &opts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_think_prompt() {
        let msgs = vec![ChatMessage::user("hi")];
        let s = render(&msgs, &TemplateOptions::default());
        assert_eq!(
            s,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|><|im_start|>user\nhi<|im_end|><|im_start|>assistant\n thinking\n"
        );
    }

    #[test]
    fn system_message_is_kept() {
        let msgs = vec![ChatMessage::system("you are terse"), ChatMessage::user("hi")];
        let s = render(&msgs, &TemplateOptions::default());
        assert!(s.starts_with("<|im_start|>system\nyou are terse<|im_end|>"));
        assert!(s.ends_with("<|im_start|>assistant\n thinking\n"));
    }
}
