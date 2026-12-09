#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace qwen4 {

struct FormattedPrompt {
    std::string prompt;
    /// Byte offset immediately after the initial system (+ tools) block's <|im_end|>\n.
    /// 0 if no system block was present.
    size_t system_prefix_char_end = 0;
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
    std::string content_delta;
    std::vector<ParsedToolCall> completed_tool_calls;
};

/// Formats an OpenAI-compatible messages + tools payload into Qwen4 ChatML.
FormattedPrompt format_chat_prompt(const nlohmann::json& messages, const nlohmann::json& tools);

/// Extracts Qwen4 XML tool calls (<function=NAME><parameter=K>V</parameter></function>)
/// or legacy <tool_call>{...}</tool_call> blocks into OpenAI tool_calls structures.
ToolParseResult parse_tool_calls(const std::string& text, int starting_index = 0);

/// Streaming parser that passes prose immediately and buffers only <function=...> / <tool_call> blocks.
class ToolCallStreamParser {
public:
    explicit ToolCallStreamParser(bool has_tools);

    StreamParseDelta feed(const std::string& delta);
    StreamParseDelta finish();

    bool emitted_tool_calls() const {
        return next_index_ > 0;
    }

private:
    bool has_tools_ = false;
    bool in_block_ = false;
    int next_index_ = 0;
    std::string buffer_;
};

/// Runs built-in unit checks for ChatML formatting and XML tool-call parsing (no model required).
bool run_chat_template_self_test();

}  // namespace qwen4
