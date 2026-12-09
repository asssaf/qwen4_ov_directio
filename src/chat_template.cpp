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

std::string build_tools_system_block(const nlohmann::json& tools) {
    if (!tools.is_array() || tools.empty()) {
        return "";
    }
    std::ostringstream oss;
    oss << "\n\n# Tools\n\n"
        << "You have access to the following functions:\n\n"
        << "<tools>\n";
    for (const auto& tool : tools) {
        const nlohmann::json& fn =
            (tool.is_object() && tool.contains("function") && tool["function"].is_object())
                ? tool["function"]
                : tool;
        if (!fn.is_object()) {
            continue;
        }
        const std::string name = fn.value("name", "");
        const std::string desc = fn.value("description", "");
        oss << "<function>\n";
        oss << "<name>" << name << "</name>\n";
        if (!desc.empty()) {
            oss << "<description>" << desc << "</description>\n";
        }
        if (fn.contains("parameters")) {
            oss << "<parameters>\n" << fn["parameters"].dump() << "\n</parameters>\n";
        }
        oss << "</function>\n";
    }
    oss << "</tools>\n\n"
        << "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        << "<tool_call>\n"
        << "<function=example_function_name>\n"
        << "<parameter=example_parameter_1>\n"
        << "value_1\n"
        << "</parameter>\n"
        << "</function>\n"
        << "</tool_call>\n\n"
        << "<IMPORTANT>\n"
        << "Reminder:\n"
        << "- Function calls MUST follow the specified format: an inner <function=...> block must be nested within <tool_call>...</tool_call> XML tags\n"
        << "- Required parameters MUST be specified\n"
        << "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
        << "</IMPORTANT>";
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
        oss << "</function>\n</tool_call>\n";
    }
    return oss.str();
}

nlohmann::json coerce_param_value(const std::string& raw_val) {
    const std::string stripped = trim_ws(raw_val);
    if (stripped.empty()) {
        return "";
    }
    try {
        return nlohmann::json::parse(stripped);
    } catch (...) {
        return stripped;
    }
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

bool is_tag_prefix_at_tail(const std::string& buf, size_t& hold_from) {
    static const std::string kTag1 = "<function=";
    static const std::string kTag2 = "<tool_call>";

    const size_t max_check = std::max(kTag1.size(), kTag2.size()) - 1;
    const size_t search_start = (buf.size() > max_check) ? (buf.size() - max_check) : 0;
    const size_t lt = buf.rfind('<');
    if (lt == std::string::npos || lt < search_start) {
        return false;
    }
    const std::string tail = buf.substr(lt);
    if ((tail.size() < kTag1.size() && kTag1.compare(0, tail.size(), tail) == 0) ||
        (tail.size() < kTag2.size() && kTag2.compare(0, tail.size(), tail) == 0)) {
        hold_from = lt;
        return true;
    }
    return false;
}

}  // namespace

FormattedPrompt format_chat_prompt(const nlohmann::json& messages, const nlohmann::json& tools) {
    if (!messages.is_array()) {
        throw std::invalid_argument("Chat completion 'messages' must be a JSON array");
    }

    FormattedPrompt res;
    std::ostringstream oss;
    const std::string tools_block = build_tools_system_block(tools);
    const bool has_tools = !tools_block.empty();

    size_t idx = 0;
    bool system_handled = false;

    if (!messages.empty() && messages[0].is_object() && messages[0].value("role", "") == "system") {
        std::string sys_text = messages[0].contains("content") ? extract_content_text(messages[0]["content"]) : "";
        if (has_tools) {
            sys_text += tools_block;
        }
        oss << "<|im_start|>system\n" << sys_text << "<|im_end|>\n";
        res.system_prefix_char_end = oss.str().size();
        system_handled = true;
        idx = 1;
    } else if (has_tools) {
        // Trim leading "\n\n" when no user-provided system message precedes tools block
        const std::string trimmed_tools =
            (tools_block.size() >= 2 && tools_block[0] == '\n' && tools_block[1] == '\n')
                ? tools_block.substr(2)
                : tools_block;
        oss << "<|im_start|>system\n" << trimmed_tools << "<|im_end|>\n";
        res.system_prefix_char_end = oss.str().size();
        system_handled = true;
    }

    while (idx < messages.size()) {
        const auto& msg = messages[idx];
        if (!msg.is_object()) {
            ++idx;
            continue;
        }
        const std::string role = msg.value("role", "user");

        if (role == "tool") {
            oss << "<|im_start|>user\n";
            while (idx < messages.size() && messages[idx].is_object() &&
                   messages[idx].value("role", "") == "tool") {
                const std::string content =
                    messages[idx].contains("content") ? extract_content_text(messages[idx]["content"]) : "";
                oss << "<tool_response>\n" << content << "\n</tool_response>\n";
                ++idx;
            }
            oss << "<|im_end|>\n";
            continue;
        }

        const std::string content = msg.contains("content") ? extract_content_text(msg["content"]) : "";
        if (role == "assistant") {
            oss << "<|im_start|>assistant\n";
            if (!content.empty()) {
                oss << content;
            }
            if (msg.contains("tool_calls") && msg["tool_calls"].is_array() && !msg["tool_calls"].empty()) {
                if (!content.empty() && content.back() != '\n') {
                    oss << "\n";
                }
                oss << serialize_assistant_tool_calls(msg["tool_calls"]);
            }
            oss << "<|im_end|>\n";
        } else {
            // Handles "user", "developer", or non-initial "system"
            const std::string mapped_role = (role == "developer") ? "system" : role;
            oss << "<|im_start|>" << mapped_role << "\n" << content << "<|im_end|>\n";
            if (!system_handled && mapped_role == "system") {
                res.system_prefix_char_end = oss.str().size();
                system_handled = true;
            }
        }
        ++idx;
    }

    oss << "<|im_start|>assistant\n";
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

ToolCallStreamParser::ToolCallStreamParser(bool has_tools) : has_tools_(has_tools) {}

StreamParseDelta ToolCallStreamParser::feed(const std::string& delta) {
    StreamParseDelta out;
    if (delta.empty()) {
        return out;
    }
    if (!has_tools_) {
        out.content_delta = delta;
        return out;
    }

    buffer_ += delta;

    while (!buffer_.empty()) {
        if (!in_block_) {
            const size_t fn_pos = buffer_.find("<function=");
            const size_t tc_pos = buffer_.find("<tool_call>");
            size_t start_pos = std::string::npos;
            if (fn_pos != std::string::npos && tc_pos != std::string::npos) {
                start_pos = std::min(fn_pos, tc_pos);
            } else {
                start_pos = (fn_pos != std::string::npos) ? fn_pos : tc_pos;
            }

            if (start_pos != std::string::npos) {
                if (start_pos > 0) {
                    out.content_delta += buffer_.substr(0, start_pos);
                    buffer_.erase(0, start_pos);
                }
                in_block_ = true;
                continue;
            }

            size_t hold_from = 0;
            if (is_tag_prefix_at_tail(buffer_, hold_from)) {
                if (hold_from > 0) {
                    out.content_delta += buffer_.substr(0, hold_from);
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
    if (!has_tools_ || buffer_.empty()) {
        return out;
    }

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

bool run_chat_template_self_test() {
    // 1. Verify ChatML + tools formatting & system prefix boundary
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
    if (fp.system_prefix_char_end == 0 ||
        fp.prompt.find("<|im_start|>system\n") != 0 ||
        fp.prompt.find("<tools>") == std::string::npos ||
        fp.prompt.find("<|im_start|>assistant\n") == std::string::npos) {
        std::cerr << "[SelfTest] ChatML prompt formatting failed\n";
        return false;
    }

    // 2. Verify batch XML tool-call parsing and JSON type coercion
    const std::string xml_sample =
        "Let me check.\n<function=get_weather><parameter=location>San Francisco, CA</parameter>"
        "<parameter=days>3</parameter><parameter=metric>true</parameter></function>";
    ToolParseResult batch = parse_tool_calls(xml_sample);
    if (batch.cleaned_text != "Let me check." || batch.tool_calls.size() != 1) {
        std::cerr << "[SelfTest] Batch XML tool-call parse failed\n";
        return false;
    }
    const auto args = nlohmann::json::parse(batch.tool_calls[0].arguments_json);
    if (batch.tool_calls[0].name != "get_weather" ||
        args["location"] != "San Francisco, CA" ||
        args["days"] != 3 ||
        args["metric"] != true) {
        std::cerr << "[SelfTest] Parsed tool-call arguments mismatch: " << args.dump() << "\n";
        return false;
    }

    // 3. Verify token-by-token streaming tool-call parser
    ToolCallStreamParser stream_parser(true);
    std::string streamed_content;
    std::vector<ParsedToolCall> streamed_calls;
    const std::string full_stream =
        "Sure! <tool_call>\n<function=get_weather>\n<parameter=location>\nSan Francisco, CA\n</parameter>\n</function>\n</tool_call>";
    for (size_t i = 0; i < full_stream.size(); i += 3) {
        StreamParseDelta d = stream_parser.feed(full_stream.substr(i, 3));
        streamed_content += d.content_delta;
        for (auto& tc : d.completed_tool_calls) {
            streamed_calls.push_back(std::move(tc));
        }
    }
    StreamParseDelta tail = stream_parser.finish();
    streamed_content += tail.content_delta;
    for (auto& tc : tail.completed_tool_calls) {
        streamed_calls.push_back(std::move(tc));
    }
    if (streamed_content != "Sure! " || streamed_calls.size() != 1 ||
        streamed_calls[0].name != "get_weather") {
        std::cerr << "[SelfTest] Streaming XML tool-call parse failed (content='" << streamed_content
                  << "', calls=" << streamed_calls.size() << ")\n";
        return false;
    }

    std::cout << "[SelfTest] chat_template + XML tool-call parser: PASS\n";
    return true;
}

}  // namespace qwen4
