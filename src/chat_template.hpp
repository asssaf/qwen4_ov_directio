#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace qwen4 {

struct ChatFormatOptions {
    /// Empty uses default ("high" unless enable_thinking == 0 -> "off").
    /// Canonical values: "xhigh", "high", "low", "off" (maps "medium"->"high", "minimal"->"low", "none"->"off").
    std::string reasoning_effort;
    /// -1 = unset, 0 = false ("off"), 1 = true.
    int enable_thinking = -1;
    /// Matches chat_template.jinja default (true).
    bool preserve_thinking = true;
};

struct FormattedPrompt {
    std::string prompt;
    /// Byte offset immediately after the initial system (+ tools) block's <|im_end|>\n.
    /// 0 if no system block was present.
    size_t system_prefix_char_end = 0;
    bool starts_in_thinking = false;
    std::string resolved_effort = "high";
};

struct ParsedToolCall {
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ToolParseResult {
    std::string cleaned_text;
    std::vector<ParsedToolCall> tool_calls;
};

struct StreamParseDelta {
    std::string reasoning_delta;
    std::string content_delta;
    std::vector<ParsedToolCall> completed_tool_calls;
};

/// Formats an OpenAI-compatible messages + tools payload into Qwen4 ChatML.
FormattedPrompt format_chat_prompt(const nlohmann::json& messages,
                                   const nlohmann::json& tools,
                                   const ChatFormatOptions& opts = {});

/// Extracts Qwen4 XML tool calls (<function=NAME><parameter=K>V</parameter></function>)
/// or legacy <tool_call>{...}</tool_call> blocks into OpenAI tool_calls structures.
ToolParseResult parse_tool_calls(const std::string& text, int starting_index = 0);

/// Streaming parser that routes <think>...</think> into reasoning_delta,
/// passes prose immediately into content_delta, and buffers only <function=...> / <tool_call> blocks.
class ToolCallStreamParser {
public:
    explicit ToolCallStreamParser(bool has_tools, bool starts_in_thinking = false);

    StreamParseDelta feed(const std::string& delta);
    StreamParseDelta finish();

    bool emitted_tool_calls() const {
        return next_index_ > 0;
    }

private:
    bool has_tools_ = false;
    bool in_think_ = false;
    bool seen_think_close_ = false;
    bool trim_post_think_newlines_ = false;
    bool in_block_ = false;
    int next_index_ = 0;
    std::string buffer_;
};

/// Runs built-in unit checks for ChatML formatting and XML tool-call parsing (no model required).
bool run_chat_template_self_test();

}  // namespace qwen4
