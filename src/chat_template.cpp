#include "chat_template.hpp"

#include <algorithm>
#include <cctype>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>

namespace qwen4 {
namespace {

std::string trim_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
        --e;
    }
    return s.substr(b, e - b);
}

std::string generate_call_id() {
    static std::mutex rng_mu;
    static std::mt19937_64 rng(std::random_device{}());
    uint64_t v = 0;
    {
        std::lock_guard<std::mutex> lock(rng_mu);
        v = rng();
    }
    std::ostringstream oss;
    oss << "call_" << std::hex << std::setw(16) << std::setfill('0') << v;
    return oss.str();
}

std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::string resolve_reasoning_effort(const ChatFormatOptions& opts) {
    std::string norm = to_lower_copy(trim_ws(opts.reasoning_effort));
    if (norm == "none") {
        norm = "off";
    } else if (norm == "minimal") {
        norm = "low";
    } else if (norm == "medium") {
        norm = "high";
    } else if (norm != "xhigh" && norm != "high" && norm != "low" && norm != "off") {
        norm.clear();
    }

    if (opts.enable_thinking == 0) {
        return "off";
    }
    if (opts.enable_thinking == 1) {
        return (!norm.empty() && norm != "off") ? norm : "high";
    }
    return !norm.empty() ? norm : "high";
}

std::string extract_content_text(const nlohmann::json& content) {
    if (content.is_string()) {
        return content.get<std::string>();
    }
    if (content.is_null()) {
        return "";
    }
    if (content.is_array()) {
        std::string out;
        for (const auto& part : content) {
            if (part.is_string()) {
                out += part.get<std::string>();
            } else if (part.is_object()) {
                const std::string type = part.value("type", "");
                if ((type == "text" || type == "input_text" || type.empty()) && part.contains("text") &&
                    part["text"].is_string()) {
                    out += part["text"].get<std::string>();
                }
            }
        }
        return out;
    }
    return content.dump();
}

std::string extract_reasoning_text(const nlohmann::json& reasoning) {
    if (reasoning.is_string()) {
        return reasoning.get<std::string>();
    }
    if (reasoning.is_null()) {
        return "";
    }
    if (reasoning.is_array()) {
        std::string out;
        for (const auto& item : reasoning) {
            if (item.is_string()) {
                out += item.get<std::string>();
            } else if (item.is_object()) {
                const bool type_ok =
                    !item.contains("type") || item["type"].is_null() ||
                    (item["type"].is_string() && item["type"].get<std::string>() == "text");
                if (type_ok) {
                    if (item.contains("text") && item["text"].is_string()) {
                        out += item["text"].get<std::string>();
                    }
                } else {
                    out += item.dump();
                }
            } else {
                out += item.dump();
            }
        }
        return out;
    }
    return reasoning.dump();
}

bool is_text_only_tool_content(const nlohmann::json& content) {
    if (content.is_null() || content.is_string()) {
        return true;
    }
    if (content.is_array()) {
        for (const auto& part : content) {
            if (part.is_string()) {
                continue;
            }
            if (!part.is_object() || part.value("type", "") != "text") {
                return false;
            }
        }
        return true;
    }
    return false;
}

std::string json_scalar_to_string(const nlohmann::json& val) {
    if (val.is_string()) {
        return val.get<std::string>();
    }
    if (val.is_null()) {
        return "";
    }
    return val.dump();
}

std::string build_tools_system_block(const nlohmann::json& tools) {
    if (!tools.is_array() || tools.empty()) {
        return "";
    }
    std::ostringstream oss;
    oss << "# Tools\n\n"
        << "You may call one or more functions to assist with the user query.\n\n"
        << "You are provided with function signatures within <tools></tools> XML tags:\n"
        << "<tools>\n";
    for (const auto& tool : tools) {
        if (!tool.is_object()) {
            continue;
        }
        nlohmann::json normalized;
        if (tool.value("type", "") == "function" && tool.contains("function")) {
            normalized = tool;
        } else if (tool.contains("function")) {
            normalized = {{"type", "function"}, {"function", tool["function"]}};
        } else {
            normalized = {{"type", "function"}, {"function", tool}};
        }
        oss << normalized.dump() << "\n";
    }
    oss << "</tools>\n\n"
        << "If you choose to call a function, use exactly this format:\n"
        << "<tool_call>\n"
        << "<function={function-name}>\n"
        << "<parameter={parameter-name}>\n"
        << "{parameter-value}\n"
        << "</parameter>\n"
        << "</function>\n"
        << "</tool_call>";
    return oss.str();
}

std::string serialize_assistant_tool_calls(const nlohmann::json& tool_calls) {
    if (!tool_calls.is_array() || tool_calls.empty()) {
        return "";
    }
    std::ostringstream oss;
    for (const auto& tc : tool_calls) {
        if (!tc.is_object()) {
            continue;
        }
        const nlohmann::json& fn =
            (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
        const std::string name = fn.value("name", "");
        nlohmann::json args = nlohmann::json::object();
        if (fn.contains("arguments")) {
            if (fn["arguments"].is_string()) {
                const std::string raw = fn["arguments"].get<std::string>();
                if (!raw.empty()) {
                    try {
                        args = nlohmann::json::parse(raw);
                    } catch (...) {
                        args = nlohmann::json::object();
                    }
                }
            } else if (fn["arguments"].is_object()) {
                args = fn["arguments"];
            }
        }
        oss << "<tool_call>\n<function=" << name << ">\n";
        if (args.is_object()) {
            for (auto it = args.begin(); it != args.end(); ++it) {
                oss << "<parameter=" << it.key() << ">\n";
                if (it.value().is_string()) {
                    oss << it.value().get<std::string>();
                } else {
                    oss << it.value().dump();
                }
                oss << "\n</parameter>\n";
            }
        }
        oss << "</function>\n</tool_call>";
    }
    return oss.str();
}

nlohmann::json coerce_param_value(const std::string& raw_val) {
    size_t start = 0;
    if (start < raw_val.size() && raw_val[start] == '\r') {
        ++start;
    }
    if (start < raw_val.size() && raw_val[start] == '\n') {
        ++start;
    }
    size_t end = raw_val.size();
    if (end > start && raw_val[end - 1] == '\n') {
        --end;
        if (end > start && raw_val[end - 1] == '\r') {
            --end;
        }
    }
    const std::string unwrapped = raw_val.substr(start, end - start);
    const std::string trimmed = trim_ws(unwrapped);
    if (trimmed.empty()) {
        return "";
    }
    const unsigned char c0 = static_cast<unsigned char>(trimmed[0]);
    const bool looks_like_json =
        c0 == '{' || c0 == '[' || c0 == '-' || c0 == '"' ||
        std::isdigit(c0) || c0 == 't' || c0 == 'f' || c0 == 'n';
    if (looks_like_json) {
        try {
            return nlohmann::json::parse(trimmed);
        } catch (...) {
        }
    }
    return unwrapped;
}

void strip_all(std::string& s, const std::string& sub) {
    if (sub.empty()) {
        return;
    }
    size_t pos = 0;
    while ((pos = s.find(sub, pos)) != std::string::npos) {
        s.erase(pos, sub.size());
    }
}

bool is_partial_tag_at_tail(const std::string& buf,
                            const std::vector<std::string>& tags,
                            size_t& hold_from) {
    const size_t lt = buf.rfind('<');
    if (lt == std::string::npos) {
        return false;
    }
    const std::string tail = buf.substr(lt);
    for (const auto& tag : tags) {
        if (tail.size() < tag.size() && tag.compare(0, tail.size(), tail) == 0) {
            hold_from = lt;
            return true;
        }
    }
    return false;
}

}  // namespace

FormattedPrompt format_chat_prompt(const nlohmann::json& messages,
                                   const nlohmann::json& tools,
                                   const ChatFormatOptions& opts) {
    if (!messages.is_array()) {
        throw std::invalid_argument("Chat completion 'messages' must be a JSON array");
    }

    FormattedPrompt res;
    const std::string effort = resolve_reasoning_effort(opts);
    res.resolved_effort = effort;

    std::ostringstream oss;
    const std::string tools_block = build_tools_system_block(tools);
    const bool has_tools = !tools_block.empty();

    oss << "<|im_start|>system\nReasoning effort is set to " << effort << ".";
    if (has_tools) {
        oss << "\n\n" << tools_block;
    }
    oss << "<|im_end|>\n";
    res.system_prefix_char_end = oss.str().size();

    // Sort contiguous text-only tool-result runs by preceding assistant tool_calls[].id order.
    struct PendingToolMsg {
        size_t position = 0;
        const nlohmann::json* msg = nullptr;
    };
    std::vector<const nlohmann::json*> reordered;
    reordered.reserve(messages.size());
    std::vector<std::string> call_ids;
    std::vector<PendingToolMsg> pending;
    bool unresolved = false;

    auto flush_pending = [&]() {
        if (pending.empty()) {
            return;
        }
        if (!unresolved) {
            std::stable_sort(pending.begin(), pending.end(),
                             [](const PendingToolMsg& a, const PendingToolMsg& b) {
                                 return a.position < b.position;
                             });
        }
        for (const auto& item : pending) {
            reordered.push_back(item.msg);
        }
        pending.clear();
        unresolved = false;
    };

    for (const auto& msg : messages) {
        if (!msg.is_object()) {
            continue;
        }
        const std::string role = msg.value("role", "user");
        if (role != "tool") {
            flush_pending();
            if (role == "assistant") {
                call_ids.clear();
                if (msg.contains("tool_calls") && msg["tool_calls"].is_array()) {
                    for (const auto& call : msg["tool_calls"]) {
                        if (call.is_object() && call.contains("id") && !call["id"].is_null()) {
                            call_ids.push_back(json_scalar_to_string(call["id"]));
                        }
                    }
                }
            }
            reordered.push_back(&msg);
        } else {
            if (!msg.contains("content") || !is_text_only_tool_content(msg["content"])) {
                unresolved = true;
            }
            size_t match_pos = call_ids.size();
            if (msg.contains("tool_call_id") && !msg["tool_call_id"].is_null()) {
                const std::string cid = json_scalar_to_string(msg["tool_call_id"]);
                for (size_t k = 0; k < call_ids.size(); ++k) {
                    if (call_ids[k] == cid) {
                        match_pos = k;
                        break;
                    }
                }
            }
            if (match_pos >= call_ids.size()) {
                unresolved = true;
            }
            pending.push_back(PendingToolMsg{match_pos, &msg});
        }
    }
    flush_pending();

    int last_user = -1;
    if (!opts.preserve_thinking) {
        for (size_t i = 0; i < reordered.size(); ++i) {
            if (reordered[i]->value("role", "user") == "user") {
                last_user = static_cast<int>(i);
            }
        }
    }

    bool in_leading_system = true;
    for (size_t i = 0; i < reordered.size(); ++i) {
        const auto& msg = *reordered[i];
        const std::string role = msg.value("role", "user");
        const std::string mapped_role = (role == "developer") ? "system" : role;

        if (mapped_role == "system" || mapped_role == "user") {
            const std::string content =
                msg.contains("content") ? extract_content_text(msg["content"]) : "";
            oss << "<|im_start|>" << mapped_role << "\n" << content << "<|im_end|>\n";
            if (mapped_role == "system") {
                if (in_leading_system) {
                    res.system_prefix_char_end = oss.str().size();
                }
            } else {
                in_leading_system = false;
            }
        } else if (mapped_role == "assistant") {
            in_leading_system = false;
            std::string content =
                msg.contains("content") ? extract_content_text(msg["content"]) : "";
            std::string reasoning;
            if (msg.contains("reasoning_content") && !msg["reasoning_content"].is_null()) {
                reasoning = extract_reasoning_text(msg["reasoning_content"]);
            } else if (msg.contains("reasoning") && !msg["reasoning"].is_null()) {
                reasoning = extract_reasoning_text(msg["reasoning"]);
            }

            if (reasoning.empty() && content.compare(0, 7, "<think>") == 0) {
                const size_t close_pos = content.find("</think>", 7);
                if (close_pos != std::string::npos) {
                    reasoning = content.substr(7, close_pos - 7);
                    content = content.substr(close_pos + 8);
                }
            }

            if (!opts.preserve_thinking && static_cast<int>(i) < last_user) {
                reasoning.clear();
            }

            reasoning = trim_ws(reasoning);
            content = trim_ws(content);

            oss << "<|im_start|>assistant\n<think>" << reasoning << "</think>" << content;
            if (msg.contains("tool_calls") && msg["tool_calls"].is_array() && !msg["tool_calls"].empty()) {
                oss << serialize_assistant_tool_calls(msg["tool_calls"]);
            }
            oss << "<|im_end|>\n";
        } else if (mapped_role == "tool") {
            in_leading_system = false;
            const std::string content =
                msg.contains("content") ? extract_content_text(msg["content"]) : "";
            oss << "<|im_start|>tool\n" << content << "\n<|im_end|>\n";
        } else {
            in_leading_system = false;
            const std::string content =
                msg.contains("content") ? extract_content_text(msg["content"]) : "";
            oss << "<|im_start|>" << mapped_role << "\n" << content << "<|im_end|>\n";
        }
    }

    oss << "<|im_start|>assistant\n<think>";
    if (effort == "off") {
        oss << "</think>";
        res.starts_in_thinking = false;
    } else {
        res.starts_in_thinking = true;
    }
    res.prompt = oss.str();
    return res;
}

ToolParseResult parse_tool_calls(const std::string& text, int starting_index) {
    ToolParseResult result;
    std::string cleaned;
    cleaned.reserve(text.size());

    // 1. Primary path: Qwen4 XML <function=NAME>...</function> blocks
    size_t pos = 0;
    int next_idx = starting_index;
    bool found_xml_func = false;

    while (pos < text.size()) {
        size_t fn_start = text.find("<function=", pos);
        if (fn_start == std::string::npos) {
            cleaned.append(text, pos, text.size() - pos);
            break;
        }
        size_t name_begin = fn_start + 10;
        size_t name_end = text.find('>', name_begin);
        if (name_end == std::string::npos) {
            cleaned.append(text, pos, text.size() - pos);
            break;
        }
        size_t fn_close = text.find("</function>", name_end + 1);
        if (fn_close == std::string::npos) {
            cleaned.append(text, pos, text.size() - pos);
            break;
        }

        found_xml_func = true;
        cleaned.append(text, pos, fn_start - pos);

        const std::string fn_name = trim_ws(text.substr(name_begin, name_end - name_begin));
        const std::string body = text.substr(name_end + 1, fn_close - (name_end + 1));

        nlohmann::json args_obj = nlohmann::json::object();
        size_t p_pos = 0;
        while (p_pos < body.size()) {
            size_t p_start = body.find("<parameter=", p_pos);
            if (p_start == std::string::npos) {
                break;
            }
            size_t pk_begin = p_start + 11;
            size_t pk_end = body.find('>', pk_begin);
            if (pk_end == std::string::npos) {
                break;
            }
            size_t p_close = body.find("</parameter>", pk_end + 1);
            if (p_close == std::string::npos) {
                break;
            }
            const std::string p_key = trim_ws(body.substr(pk_begin, pk_end - pk_begin));
            const std::string p_raw = body.substr(pk_end + 1, p_close - (pk_end + 1));
            if (!p_key.empty()) {
                args_obj[p_key] = coerce_param_value(p_raw);
            }
            p_pos = p_close + 12;
        }

        ParsedToolCall tc;
        tc.index = next_idx++;
        tc.id = generate_call_id();
        tc.name = fn_name;
        tc.arguments_json = args_obj.dump();
        result.tool_calls.push_back(std::move(tc));

        pos = fn_close + 11;
    }

    if (found_xml_func) {
        strip_all(cleaned, "<tool_call>");
        strip_all(cleaned, "</tool_call>");
        result.cleaned_text = trim_ws(cleaned);
        return result;
    }

    // 2. Fallback: JSON inside <tool_call>...</tool_call>
    cleaned.clear();
    pos = 0;
    while (pos < text.size()) {
        size_t tc_start = text.find("<tool_call>", pos);
        if (tc_start == std::string::npos) {
            cleaned.append(text, pos, text.size() - pos);
            break;
        }
        size_t body_begin = tc_start + 11;
        size_t tc_close = text.find("</tool_call>", body_begin);
        if (tc_close == std::string::npos) {
            cleaned.append(text, pos, text.size() - pos);
            break;
        }
        const std::string raw_json = trim_ws(text.substr(body_begin, tc_close - body_begin));
        bool parsed_ok = false;
        try {
            nlohmann::json payload = nlohmann::json::parse(raw_json);
            if (payload.is_object() && payload.contains("name") && payload["name"].is_string()) {
                ParsedToolCall tc;
                tc.index = next_idx++;
                tc.id = generate_call_id();
                tc.name = payload["name"].get<std::string>();
                if (payload.contains("arguments")) {
                    if (payload["arguments"].is_string()) {
                        tc.arguments_json = payload["arguments"].get<std::string>();
                    } else {
                        tc.arguments_json = payload["arguments"].dump();
                    }
                } else {
                    tc.arguments_json = "{}";
                }
                result.tool_calls.push_back(std::move(tc));
                parsed_ok = true;
            }
        } catch (...) {
            parsed_ok = false;
        }

        if (parsed_ok) {
            cleaned.append(text, pos, tc_start - pos);
        } else {
            cleaned.append(text, pos, (tc_close + 12) - pos);
        }
        pos = tc_close + 12;
    }

    result.cleaned_text = result.tool_calls.empty() ? text : trim_ws(cleaned);
    return result;
}

ToolCallStreamParser::ToolCallStreamParser(bool has_tools, bool starts_in_thinking)
    : has_tools_(has_tools),
      in_think_(starts_in_thinking),
      seen_think_close_(false),
      trim_post_think_newlines_(false) {}

StreamParseDelta ToolCallStreamParser::feed(const std::string& delta) {
    StreamParseDelta out;
    if (delta.empty()) {
        return out;
    }

    buffer_ += delta;

    while (!buffer_.empty()) {
        if (in_think_) {
            const size_t close_pos = buffer_.find("</think>");
            if (close_pos != std::string::npos) {
                out.reasoning_delta.append(buffer_, 0, close_pos);
                buffer_.erase(0, close_pos + 8);
                in_think_ = false;
                seen_think_close_ = true;
                trim_post_think_newlines_ = true;
                continue;
            }
            size_t hold_from = 0;
            static const std::vector<std::string> kCloseTags = {"</think>"};
            if (is_partial_tag_at_tail(buffer_, kCloseTags, hold_from)) {
                if (hold_from > 0) {
                    out.reasoning_delta.append(buffer_, 0, hold_from);
                    buffer_.erase(0, hold_from);
                }
            } else {
                out.reasoning_delta += buffer_;
                buffer_.clear();
            }
            break;
        }

        if (!in_block_) {
            if (trim_post_think_newlines_) {
                size_t skip = 0;
                while (skip < buffer_.size() && (buffer_[skip] == '\r' || buffer_[skip] == '\n')) {
                    ++skip;
                }
                if (skip > 0) {
                    buffer_.erase(0, skip);
                }
                if (buffer_.empty()) {
                    break;
                }
                trim_post_think_newlines_ = false;
            }

            size_t start_pos = std::string::npos;
            bool matched_think = false;
            if (!seen_think_close_) {
                const size_t tk_pos = buffer_.find("<think>");
                if (tk_pos != std::string::npos) {
                    start_pos = tk_pos;
                    matched_think = true;
                }
            }
            if (has_tools_) {
                const size_t fn_pos = buffer_.find("<function=");
                const size_t tc_pos = buffer_.find("<tool_call>");
                size_t tool_pos = std::string::npos;
                if (fn_pos != std::string::npos && tc_pos != std::string::npos) {
                    tool_pos = std::min(fn_pos, tc_pos);
                } else {
                    tool_pos = (fn_pos != std::string::npos) ? fn_pos : tc_pos;
                }
                if (tool_pos != std::string::npos &&
                    (start_pos == std::string::npos || tool_pos < start_pos)) {
                    start_pos = tool_pos;
                    matched_think = false;
                }
            }

            if (start_pos != std::string::npos) {
                if (start_pos > 0) {
                    out.content_delta.append(buffer_, 0, start_pos);
                    buffer_.erase(0, start_pos);
                }
                if (matched_think) {
                    buffer_.erase(0, 7);
                    in_think_ = true;
                } else {
                    in_block_ = true;
                }
                continue;
            }

            std::vector<std::string> active_tags;
            if (!seen_think_close_) {
                active_tags.emplace_back("<think>");
            }
            if (has_tools_) {
                active_tags.emplace_back("<function=");
                active_tags.emplace_back("<tool_call>");
            }
            size_t hold_from = 0;
            if (!active_tags.empty() && is_partial_tag_at_tail(buffer_, active_tags, hold_from)) {
                if (hold_from > 0) {
                    out.content_delta.append(buffer_, 0, hold_from);
                    buffer_.erase(0, hold_from);
                }
            } else {
                out.content_delta += buffer_;
                buffer_.clear();
            }
            break;
        }

        // Currently buffering inside <function=...> or <tool_call>...</tool_call>
        const bool starts_with_tool_call = (buffer_.compare(0, 11, "<tool_call>") == 0);
        if (starts_with_tool_call) {
            const size_t tc_end = buffer_.find("</tool_call>");
            if (tc_end == std::string::npos) {
                break;
            }
            const std::string block = buffer_.substr(0, tc_end + 12);
            buffer_.erase(0, tc_end + 12);
            in_block_ = false;

            ToolParseResult parsed = parse_tool_calls(block, next_index_);
            if (!parsed.cleaned_text.empty()) {
                out.content_delta += parsed.cleaned_text;
            }
            for (auto& tc : parsed.tool_calls) {
                next_index_ = tc.index + 1;
                out.completed_tool_calls.push_back(std::move(tc));
            }
        } else {
            const size_t fn_end = buffer_.find("</function>");
            if (fn_end == std::string::npos) {
                break;
            }
            const std::string block = buffer_.substr(0, fn_end + 11);
            buffer_.erase(0, fn_end + 11);
            in_block_ = false;

            ToolParseResult parsed = parse_tool_calls(block, next_index_);
            if (!parsed.cleaned_text.empty()) {
                out.content_delta += parsed.cleaned_text;
            }
            for (auto& tc : parsed.tool_calls) {
                next_index_ = tc.index + 1;
                out.completed_tool_calls.push_back(std::move(tc));
            }
        }
    }

    return out;
}

StreamParseDelta ToolCallStreamParser::finish() {
    StreamParseDelta out;
    if (buffer_.empty()) {
        return out;
    }

    if (in_think_) {
        out.reasoning_delta = std::move(buffer_);
        buffer_.clear();
        in_think_ = false;
        return out;
    }

    if (has_tools_ && (in_block_ || buffer_.find("<function=") != std::string::npos ||
                       buffer_.find("<tool_call>") != std::string::npos)) {
        ToolParseResult parsed = parse_tool_calls(buffer_, next_index_);
        if (!parsed.cleaned_text.empty()) {
            out.content_delta = parsed.cleaned_text;
        }
        for (auto& tc : parsed.tool_calls) {
            next_index_ = tc.index + 1;
            out.completed_tool_calls.push_back(std::move(tc));
        }
        buffer_.clear();
        in_block_ = false;
        return out;
    }

    if (trim_post_think_newlines_) {
        size_t skip = 0;
        while (skip < buffer_.size() && (buffer_[skip] == '\r' || buffer_[skip] == '\n')) {
            ++skip;
        }
        if (skip > 0) {
            buffer_.erase(0, skip);
        }
        trim_post_think_newlines_ = false;
    }
    out.content_delta = std::move(buffer_);
    buffer_.clear();
    return out;
}

bool run_chat_template_self_test() {
    auto ends_with = [](const std::string& s, const std::string& suffix) {
        return s.size() >= suffix.size() &&
               s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
    };

    // 1. Qwen4 ChatML + tools formatting, effort header, leading system boundary, <think> start
    nlohmann::json messages = nlohmann::json::array({
        {{"role", "system"}, {"content", "You are a helpful coding assistant."}},
        {{"role", "user"}, {"content", "Check weather in SF."}},
    });
    nlohmann::json tools = nlohmann::json::array({
        {
            {"type", "function"},
            {
                "function",
                {
                    {"name", "get_weather"},
                    {"description", "Get current weather"},
                    {
                        "parameters",
                        {
                            {"type", "object"},
                            {"properties", {{"location", {{"type", "string"}}}}},
                            {"required", nlohmann::json::array({"location"})},
                        },
                    },
                },
            },
        },
    });
    FormattedPrompt fp = format_chat_prompt(messages, tools);
    const std::string expected_prefix =
        "<|im_start|>system\nReasoning effort is set to high.";
    const std::string expected_user =
        "<|im_start|>user\nCheck weather in SF.<|im_end|>\n";
    if (fp.prompt.find(expected_prefix) != 0 ||
        fp.prompt.find("<tools>\n{\"function\":") == std::string::npos ||
        fp.prompt.find("<|im_start|>system\nYou are a helpful coding assistant.<|im_end|>\n") ==
            std::string::npos ||
        fp.system_prefix_char_end == 0 ||
        fp.prompt.substr(fp.system_prefix_char_end, expected_user.size()) != expected_user ||
        !ends_with(fp.prompt, "<|im_start|>assistant\n<think>") ||
        !fp.starts_in_thinking ||
        fp.resolved_effort != "high") {
        std::cerr << "[SelfTest] Qwen4 ChatML prompt formatting failed\n";
        return false;
    }

    // 2. Thinking disabled via enable_thinking=0 and reasoning_effort="off"
    {
        ChatFormatOptions opt_off1;
        opt_off1.enable_thinking = 0;
        FormattedPrompt fp_off1 = format_chat_prompt(messages, nlohmann::json::array(), opt_off1);

        ChatFormatOptions opt_off2;
        opt_off2.reasoning_effort = "off";
        FormattedPrompt fp_off2 = format_chat_prompt(messages, nlohmann::json::array(), opt_off2);

        for (const auto& f : {fp_off1, fp_off2}) {
            if (f.prompt.find("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n") != 0 ||
                !ends_with(f.prompt, "<|im_start|>assistant\n<think></think>") ||
                f.starts_in_thinking ||
                f.resolved_effort != "off") {
                std::cerr << "[SelfTest] Thinking-off prompt formatting failed\n";
                return false;
            }
        }
    }

    // 3. Multi-turn reasoning preservation, <think> dedup, <|im_start|>tool, and tool_call_id sorting
    {
        nlohmann::json hist = nlohmann::json::array({
            {{"role", "user"}, {"content", "First question"}},
            {{"role", "assistant"}, {"reasoning_content", "Old thought"}, {"content", "First answer"}},
            {{"role", "user"}, {"content", "Second question"}},
            {
                {"role", "assistant"},
                {"content", "<think>Check two tools</think>Calling tools."},
                {
                    "tool_calls",
                    nlohmann::json::array({
                        {{"id", "c1"}, {"type", "function"}, {"function", {{"name", "fn1"}, {"arguments", "{}"}}}},
                        {{"id", "c2"}, {"type", "function"}, {"function", {{"name", "fn2"}, {"arguments", "{}"}}}},
                    }),
                },
            },
            {{"role", "tool"}, {"tool_call_id", "c2"}, {"content", "res2"}},
            {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "res1"}},
        });

        ChatFormatOptions opts_keep;
        opts_keep.preserve_thinking = true;
        FormattedPrompt fp_keep = format_chat_prompt(hist, tools, opts_keep);
        if (fp_keep.prompt.find("<|im_start|>assistant\n<think>Old thought</think>First answer<|im_end|>\n") ==
                std::string::npos ||
            fp_keep.prompt.find("<|im_start|>assistant\n<think>Check two tools</think>Calling tools.<tool_call>") ==
                std::string::npos) {
            std::cerr << "[SelfTest] Multi-turn preserve_thinking=true failed\n";
            return false;
        }
        const size_t pos_res1 = fp_keep.prompt.find("<|im_start|>tool\nres1\n<|im_end|>\n");
        const size_t pos_res2 = fp_keep.prompt.find("<|im_start|>tool\nres2\n<|im_end|>\n");
        if (pos_res1 == std::string::npos || pos_res2 == std::string::npos || pos_res1 > pos_res2) {
            std::cerr << "[SelfTest] Tool response ordering/formatting failed\n";
            return false;
        }

        ChatFormatOptions opts_drop;
        opts_drop.preserve_thinking = false;
        FormattedPrompt fp_drop = format_chat_prompt(hist, tools, opts_drop);
        if (fp_drop.prompt.find("<|im_start|>assistant\n<think></think>First answer<|im_end|>\n") ==
                std::string::npos ||
            fp_drop.prompt.find("<|im_start|>assistant\n<think>Check two tools</think>Calling tools.") ==
                std::string::npos) {
            std::cerr << "[SelfTest] Multi-turn preserve_thinking=false failed\n";
            return false;
        }
    }

    // 4. Batch XML tool-call parsing, JSON coercion, and preserved code indentation
    const std::string xml_sample =
        "Let me check.\n<function=get_weather><parameter=location>San Francisco, CA</parameter>"
        "<parameter=days>3</parameter><parameter=metric>true</parameter>"
        "<parameter=code>\n    def f():\n        return 1\n</parameter></function>";
    ToolParseResult batch = parse_tool_calls(xml_sample);
    if (batch.cleaned_text != "Let me check." || batch.tool_calls.size() != 1) {
        std::cerr << "[SelfTest] Batch XML tool-call parse failed\n";
        return false;
    }
    const auto args = nlohmann::json::parse(batch.tool_calls[0].arguments_json);
    if (batch.tool_calls[0].name != "get_weather" ||
        args["location"] != "San Francisco, CA" ||
        args["days"] != 3 ||
        args["metric"] != true ||
        args["code"] != "    def f():\n        return 1") {
        std::cerr << "[SelfTest] Parsed tool-call arguments mismatch: " << args.dump() << "\n";
        return false;
    }

    // 5a. Streaming with starts_in_thinking=true: ignores <tool_call> inside <think>, strips post-</think> \n
    for (size_t chunk_sz : {size_t{1}, size_t{3}}) {
        ToolCallStreamParser stream_parser(true, /*starts_in_thinking=*/true);
        std::string streamed_reasoning;
        std::string streamed_content;
        std::vector<ParsedToolCall> streamed_calls;
        const std::string full_stream =
            "Plan: ignore <tool_call><function=fake></function></tool_call> here.\n"
            "</think>\n\nSure! <tool_call>\n<function=get_weather>\n<parameter=location>\n"
            "San Francisco, CA\n</parameter>\n</function>\n</tool_call>";
        for (size_t i = 0; i < full_stream.size(); i += chunk_sz) {
            StreamParseDelta d = stream_parser.feed(full_stream.substr(i, chunk_sz));
            streamed_reasoning += d.reasoning_delta;
            streamed_content += d.content_delta;
            for (auto& tc : d.completed_tool_calls) {
                streamed_calls.push_back(std::move(tc));
            }
        }
        StreamParseDelta tail = stream_parser.finish();
        streamed_reasoning += tail.reasoning_delta;
        streamed_content += tail.content_delta;
        for (auto& tc : tail.completed_tool_calls) {
            streamed_calls.push_back(std::move(tc));
        }
        if (streamed_reasoning !=
                "Plan: ignore <tool_call><function=fake></function></tool_call> here.\n" ||
            streamed_content != "Sure! " ||
            streamed_calls.size() != 1 ||
            streamed_calls[0].name != "get_weather") {
            std::cerr << "[SelfTest] Streaming think+tool parse failed (chunk=" << chunk_sz
                      << ", reasoning='" << streamed_reasoning
                      << "', content='" << streamed_content
                      << "', calls=" << streamed_calls.size() << ")\n";
            return false;
        }
    }

    // 5b. Streaming with starts_in_thinking=false and explicit <think>...</think>
    {
        ToolCallStreamParser stream_parser(false, /*starts_in_thinking=*/false);
        std::string r;
        std::string c;
        const std::string s = "<think>Inner step</think>\nFinal answer.";
        for (size_t i = 0; i < s.size(); i += 2) {
            StreamParseDelta d = stream_parser.feed(s.substr(i, 2));
            r += d.reasoning_delta;
            c += d.content_delta;
        }
        StreamParseDelta tail = stream_parser.finish();
        r += tail.reasoning_delta;
        c += tail.content_delta;
        if (r != "Inner step" || c != "Final answer.") {
            std::cerr << "[SelfTest] Explicit <think> stream failed (r='" << r << "', c='" << c << "')\n";
            return false;
        }
    }

    // 5c. Unclosed <think> flushes to reasoning_delta on finish()
    {
        ToolCallStreamParser stream_parser(true, /*starts_in_thinking=*/true);
        StreamParseDelta d = stream_parser.feed("Truncated thought</thi");
        StreamParseDelta tail = stream_parser.finish();
        const std::string r = d.reasoning_delta + tail.reasoning_delta;
        const std::string c = d.content_delta + tail.content_delta;
        if (r != "Truncated thought</thi" || !c.empty() || !tail.completed_tool_calls.empty()) {
            std::cerr << "[SelfTest] Unclosed <think> flush failed (r='" << r << "')\n";
            return false;
        }
    }

    std::cout << "[SelfTest] chat_template + reasoning + XML tool-call parser: PASS\n";
    return true;
}

}  // namespace qwen4
