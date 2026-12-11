#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "chat_template.hpp"
#include "ngram_direct_io.hpp"
#include "paged_attention.hpp"
#include "qwen4_engine.hpp"
#include "stream_detok.hpp"
#include "xml_meta.hpp"

namespace {

httplib::Server* g_server = nullptr;

void signal_handler(int /*sig*/) {
    if (g_server != nullptr) {
        g_server->stop();
    }
}

std::string env_str(const char* name, const std::string& def_val) {
    const char* v = std::getenv(name);
    return (v && *v != '\0') ? std::string(v) : def_val;
}

int env_int(const char* name, int def_val) {
    const char* v = std::getenv(name);
    if (!v || *v == '\0') {
        return def_val;
    }
    try {
        return std::stoi(v);
    } catch (...) {
        return def_val;
    }
}

bool env_bool(const char* name, bool def_val) {
    const char* v = std::getenv(name);
    if (!v || *v == '\0') {
        return def_val;
    }
    const std::string s(v);
    return (s == "1" || s == "true" || s == "TRUE" || s == "yes" || s == "on");
}

std::string make_completion_id() {
    static std::mt19937_64 rng(std::random_device{}());
    const uint64_t a = rng();
    const uint64_t b = rng();
    std::ostringstream oss;
    oss << "chatcmpl-" << std::hex << std::setw(16) << std::setfill('0') << a
        << std::setw(8) << std::setfill('0') << (b & 0xFFFFFFFFULL);
    return oss.str();
}

nlohmann::json tool_calls_to_json(const std::vector<qwen4::ParsedToolCall>& calls, bool include_index) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& tc : calls) {
        nlohmann::json item = {
            {"id", tc.id},
            {"type", "function"},
            {
                "function",
                {
                    {"name", tc.name},
                    {"arguments", tc.arguments_json},
                },
            },
        };
        if (include_index) {
            item["index"] = tc.index;
        }
        arr.push_back(std::move(item));
    }
    return arr;
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [OPTIONS]\n\n"
              << "Options:\n"
              << "  --model-dir PATH         Model directory (env: MODEL_DIR, default: Qwen4-35B-A3B-int4-ov)\n"
              << "  --model-id ID            Model ID for /v1/models (env: MODEL_ID)\n"
              << "  --device DEV             Language model OpenVINO device (env: LLM_DEVICE, default: GPU)\n"
              << "  --mtp-device DEV         MTP draft model OpenVINO device (env: MTP_DEVICE, default: same as --device)\n"
              << "  --mtp                    Enable Multi-Token Prediction speculative decoding (env: ENABLE_MTP=1)\n"
              << "  --no-mtp                 Disable Multi-Token Prediction speculative decoding (env: ENABLE_MTP=0)\n"
              << "  --paged-attention        Enable hybrid SDPAToPagedAttention + u8 KV cache (env: ENABLE_PAGED_ATTENTION=1)\n"
              << "  --no-paged-attention     Disable PagedAttention and use stateful VariableState path (env: ENABLE_PAGED_ATTENTION=0)\n"
              << "  --pa-gqa-blocks N        Initial GQA KV block pool size (16 tok/block, env: PA_NUM_GQA_BLOCKS, default: 512)\n"
              << "  --pa-max-gqa-blocks N    Max GQA KV block pool size for auto-growth (16 tok/block, env: PA_MAX_GQA_BLOCKS, default: 8192)\n"
              << "  --pa-la-slots N          Linear-Attention state slot ring size (env: PA_NUM_LA_SLOTS, default: 8)\n"
              << "  --host ADDR              HTTP bind address (env: HOST, default: 0.0.0.0)\n"
              << "  --port PORT              HTTP bind port (env: PORT, default: 8000)\n"
              << "  --no-prefix-cache        Disable hybrid KV/recurrent prefix cache (uses u8 KV cache)\n"
              << "  --prefix-cache-mb MB     Max prefix cache memory in MiB (env: MAX_PREFIX_CACHE_MB, default: 1024)\n"
              << "  --prefill-chunk-size N   Max tokens per prefill chunk, 0 disables (env: PREFILL_CHUNK_SIZE, default: 2048)\n"
              << "  --gpu-cache-mode MODE    OpenVINO GPU cache mode: size|speed|off (env: GPU_CACHE_MODE, default: size)\n"
              << "  --reasoning-effort LVL   Default reasoning effort: xhigh|high|low|off (env: REASONING_EFFORT, default: high)\n"
              << "  --verify-ngram [ROW]     Verify O_DIRECT + AVX2 n-gram read on row 0 and ROW (default: 12345)\n"
              << "  --test-chat-template     Run built-in ChatML & XML tool-call self-test (no model needed)\n"
              << "  --test-stream-detok      Run built-in incremental detokenizer & stop-matcher self-test (no model needed)\n"
              << "  --test-mtp               Run built-in MTP graph & rollback self-test (no model needed)\n"
              << "  --test-paged-attention   Run built-in PagedAttention block manager & IR self-test (no model needed)\n"
              << "  --prompt TEXT            Run single-prompt CLI generation and exit\n"
              << "  --max-tokens N           Max tokens for --prompt (default: 512)\n"
              << "  --temperature T          Temperature for --prompt (default: 0.0)\n"
              << "  --top-p P                Top-p for --prompt (default: 1.0)\n"
              << "  --help                   Show this help message\n";
}

}  // namespace

int main(int argc, char** argv) {
    qwen4::EngineConfig cfg;
    cfg.model_dir = env_str("MODEL_DIR", "Qwen4-35B-A3B-int4-ov");
    cfg.model_id = env_str("MODEL_ID", "OpenVINO/Qwen4-35B-A3B-int4-ov");
    cfg.llm_device = env_str("LLM_DEVICE", "GPU");
    cfg.mtp_device = env_str("MTP_DEVICE", "");
    cfg.tokenizers_ext_path = env_str("OV_TOKENIZERS_PATH", "");
    cfg.enable_mtp = env_bool("ENABLE_MTP", true);
    cfg.enable_paged_attention = env_bool("ENABLE_PAGED_ATTENTION", true);
    cfg.pa_num_gqa_blocks = static_cast<size_t>(std::max(
        1, env_int("PA_NUM_GQA_BLOCKS", static_cast<int>(PagedBlockManager::DEFAULT_NUM_GQA_BLOCKS))));
    cfg.pa_max_gqa_blocks = static_cast<size_t>(std::max(
        1, env_int("PA_MAX_GQA_BLOCKS", static_cast<int>(PagedBlockManager::DEFAULT_MAX_GQA_BLOCKS))));
    cfg.pa_num_la_slots = static_cast<size_t>(std::max(
        4, env_int("PA_NUM_LA_SLOTS", static_cast<int>(PagedBlockManager::DEFAULT_NUM_LA_SLOTS))));
    cfg.enable_prefix_cache = env_bool("ENABLE_PREFIX_CACHE", true);
    cfg.max_prefix_cache_mb = static_cast<size_t>(std::max(0, env_int("MAX_PREFIX_CACHE_MB", 1024)));
    cfg.prefill_chunk_size = static_cast<size_t>(std::max(0, env_int("PREFILL_CHUNK_SIZE", 2048)));
    cfg.gpu_cache_mode = env_str("GPU_CACHE_MODE", "size");
    cfg.default_reasoning_effort = env_str("REASONING_EFFORT", "high");

    std::string host = env_str("HOST", "0.0.0.0");
    int port = env_int("PORT", 8000);

    bool run_verify_ngram = false;
    int64_t verify_row_id = 12345;
    bool run_chat_test = false;
    bool run_stream_detok_test = false;
    bool run_mtp_test = false;
    bool run_pa_test = false;
    bool run_cli_prompt = false;
    std::string cli_prompt;
    int cli_max_tokens = 512;
    float cli_temp = 0.0f;
    float cli_top_p = 1.0f;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--model-dir" && i + 1 < argc) {
            cfg.model_dir = argv[++i];
        } else if (arg == "--model-id" && i + 1 < argc) {
            cfg.model_id = argv[++i];
        } else if (arg == "--device" && i + 1 < argc) {
            cfg.llm_device = argv[++i];
        } else if (arg == "--mtp-device" && i + 1 < argc) {
            cfg.mtp_device = argv[++i];
        } else if (arg == "--mtp") {
            cfg.enable_mtp = true;
        } else if (arg == "--no-mtp") {
            cfg.enable_mtp = false;
        } else if (arg == "--paged-attention") {
            cfg.enable_paged_attention = true;
        } else if (arg == "--no-paged-attention") {
            cfg.enable_paged_attention = false;
        } else if (arg == "--pa-gqa-blocks" && i + 1 < argc) {
            cfg.pa_num_gqa_blocks = static_cast<size_t>(std::max(1, std::stoi(argv[++i])));
        } else if (arg == "--pa-max-gqa-blocks" && i + 1 < argc) {
            cfg.pa_max_gqa_blocks = static_cast<size_t>(std::max(1, std::stoi(argv[++i])));
        } else if (arg == "--pa-la-slots" && i + 1 < argc) {
            cfg.pa_num_la_slots = static_cast<size_t>(std::max(4, std::stoi(argv[++i])));
        } else if (arg == "--host" && i + 1 < argc) {
            host = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            port = std::stoi(argv[++i]);
        } else if (arg == "--no-prefix-cache") {
            cfg.enable_prefix_cache = false;
        } else if (arg == "--prefix-cache-mb" && i + 1 < argc) {
            cfg.max_prefix_cache_mb = static_cast<size_t>(std::max(0, std::stoi(argv[++i])));
        } else if (arg == "--prefill-chunk-size" && i + 1 < argc) {
            cfg.prefill_chunk_size = static_cast<size_t>(std::max(0, std::stoi(argv[++i])));
        } else if (arg == "--gpu-cache-mode" && i + 1 < argc) {
            cfg.gpu_cache_mode = argv[++i];
        } else if (arg == "--reasoning-effort" && i + 1 < argc) {
            cfg.default_reasoning_effort = argv[++i];
        } else if (arg == "--verify-ngram") {
            run_verify_ngram = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                verify_row_id = std::stoll(argv[++i]);
            }
        } else if (arg == "--test-chat-template") {
            run_chat_test = true;
        } else if (arg == "--test-stream-detok") {
            run_stream_detok_test = true;
        } else if (arg == "--test-mtp") {
            run_mtp_test = true;
        } else if (arg == "--test-paged-attention") {
            run_pa_test = true;
        } else if (arg == "--prompt" && i + 1 < argc) {
            run_cli_prompt = true;
            cli_prompt = argv[++i];
        } else if (arg == "--max-tokens" && i + 1 < argc) {
            cli_max_tokens = std::stoi(argv[++i]);
        } else if (arg == "--temperature" && i + 1 < argc) {
            cli_temp = std::stof(argv[++i]);
        } else if (arg == "--top-p" && i + 1 < argc) {
            cli_top_p = std::stof(argv[++i]);
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    cfg.pa_max_gqa_blocks = std::max(cfg.pa_num_gqa_blocks, cfg.pa_max_gqa_blocks);

    if (run_chat_test) {
        return qwen4::run_chat_template_self_test() ? 0 : 1;
    }

    if (run_stream_detok_test) {
        return qwen4::run_stream_detok_self_test() ? 0 : 1;
    }

    if (run_mtp_test) {
        return qwen4::run_mtp_self_test() ? 0 : 1;
    }

    if (run_pa_test) {
        return run_paged_attention_self_test();
    }

    try {
        cfg.gpu_cache_mode = qwen4::normalize_gpu_cache_mode(cfg.gpu_cache_mode);
    } catch (const std::exception& e) {
        std::cerr << "[Fatal] " << e.what() << "\n";
        return 1;
    }

    if (run_verify_ngram) {
        try {
            const auto xml_path = cfg.model_dir / "openvino_ngram_embeddings_model.xml";
            const auto bin_path = cfg.model_dir / "openvino_ngram_embeddings_model.bin";
            const qwen4::NgramTableMeta meta = qwen4::parse_ngram_xml_meta(xml_path);
            qwen4::NgramDirectReader reader(bin_path, meta);
            const bool ok0 = reader.verify_row(0, bin_path);
            const bool ok_target = reader.verify_row(verify_row_id, bin_path);
            return (ok0 && ok_target) ? 0 : 1;
        } catch (const std::exception& e) {
            std::cerr << "[Verify] Error: " << e.what() << "\n";
            return 1;
        }
    }

    std::unique_ptr<qwen4::Qwen4Engine> engine;
    try {
        engine = std::make_unique<qwen4::Qwen4Engine>(cfg);
    } catch (const std::exception& e) {
        std::cerr << "[Fatal] Engine initialization failed: " << e.what() << "\n";
        return 1;
    }

    if (run_cli_prompt) {
        try {
            bool cli_in_think = false;
            auto res = engine->generate_from_prompt(
                cli_prompt,
                cli_max_tokens,
                cli_temp,
                cli_top_p,
                [&](const qwen4::StreamTokenEvent& ev) {
                    if (!ev.reasoning_delta.empty()) {
                        if (!cli_in_think) {
                            std::cout << "<think>\n";
                            cli_in_think = true;
                        }
                        std::cout << ev.reasoning_delta << std::flush;
                    }
                    if (!ev.content_delta.empty()) {
                        if (cli_in_think) {
                            std::cout << "\n</think>\n";
                            cli_in_think = false;
                        }
                        std::cout << ev.content_delta << std::flush;
                    }
                    return true;
                });
            if (cli_in_think) {
                std::cout << "\n</think>\n";
            }
            std::cout << "\n\n[Done] finish_reason=" << res.finish_reason
                      << " prompt_tokens=" << res.prompt_tokens
                      << " completion_tokens=" << res.completion_tokens;
            if (res.mtp_total > 0) {
                std::cout << " mtp_accepted=" << res.mtp_accepted << "/" << res.mtp_total;
            }
            std::cout << std::endl;
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "[Error] Generation failed: " << e.what() << "\n";
            return 1;
        }
    }

    httplib::Server svr;
    g_server = &svr;
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    svr.Get("/health", [&](const httplib::Request& /*req*/, httplib::Response& res) {
        const double pcache_mb =
            static_cast<double>(engine->prefix_cache_bytes()) / (1024.0 * 1024.0);
        nlohmann::json body = {
            {"status", "ok"},
            {"c_accel", true},
            {"model_id", engine->config().model_id},
            {"mtp_enabled", engine->mtp_enabled()},
            {"paged_attention_enabled", engine->paged_attention_enabled()},
            {"gpu_cache_mode", engine->config().gpu_cache_mode},
            {"pa_gqa_blocks", engine->pa_gqa_blocks()},
            {"pa_max_gqa_blocks", engine->pa_max_gqa_blocks()},
            {"pa_max_context_tokens", engine->pa_max_context_tokens()},
            {"mtp_accepted", engine->mtp_accepted_total()},
            {"mtp_drafted", engine->mtp_drafted_total()},
            {"prefix_cache_enabled", engine->config().enable_prefix_cache},
            {"prefix_cache_mb", pcache_mb},
            {"prefix_cache_entries", engine->prefix_cache_entries()},
            {"prefix_cache_hits", engine->prefix_cache_hits()},
            {"prefix_cache_misses", engine->prefix_cache_misses()},
            {"ngram_cache_hits", engine->ngram_cache_hits()},
            {"ngram_cache_misses", engine->ngram_cache_misses()},
        };
        res.set_content(body.dump(), "application/json");
    });

    svr.Get("/v1/models", [&](const httplib::Request& /*req*/, httplib::Response& res) {
        nlohmann::json body = {
            {"object", "list"},
            {
                "data",
                nlohmann::json::array({
                    {
                        {"id", engine->config().model_id},
                        {"object", "model"},
                        {"created", 1735689600},
                        {"owned_by", "qwen4-ov-cpp"},
                    },
                }),
            },
        };
        res.set_content(body.dump(), "application/json");
    });

    svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json payload;
        try {
            payload = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(
                nlohmann::json({{"error", {{"message", std::string("Invalid JSON: ") + e.what()},
                                           {"type", "invalid_request_error"}}}})
                    .dump(),
                "application/json");
            return;
        }

        if (!payload.contains("messages") || !payload["messages"].is_array()) {
            res.status = 400;
            res.set_content(
                nlohmann::json({{"error", {{"message", "Missing required 'messages' array"},
                                           {"type", "invalid_request_error"}}}})
                    .dump(),
                "application/json");
            return;
        }

        qwen4::GenerationRequest greq;
        greq.messages = std::move(payload["messages"]);
        if (payload.contains("tools") && !payload["tools"].is_null()) {
            greq.tools = std::move(payload["tools"]);
        }

        if (payload.contains("max_completion_tokens") &&
            payload["max_completion_tokens"].is_number_integer()) {
            greq.max_tokens = std::max(1, payload["max_completion_tokens"].get<int>());
        } else if (payload.contains("max_tokens") && payload["max_tokens"].is_number_integer()) {
            greq.max_tokens = std::max(1, payload["max_tokens"].get<int>());
        }

        if (payload.contains("temperature") && payload["temperature"].is_number()) {
            greq.temperature = payload["temperature"].get<float>();
        }
        if (payload.contains("top_p") && payload["top_p"].is_number()) {
            greq.top_p = payload["top_p"].get<float>();
        }
        if (payload.contains("ignore_eos") && payload["ignore_eos"].is_boolean()) {
            greq.ignore_eos = payload["ignore_eos"].get<bool>();
        }
        if (payload.contains("reasoning_effort") && payload["reasoning_effort"].is_string()) {
            greq.reasoning_effort = payload["reasoning_effort"].get<std::string>();
        } else if (payload.contains("reasoning") && payload["reasoning"].is_object() &&
                   payload["reasoning"].contains("effort") &&
                   payload["reasoning"]["effort"].is_string()) {
            greq.reasoning_effort = payload["reasoning"]["effort"].get<std::string>();
        }
        if (payload.contains("enable_thinking") && payload["enable_thinking"].is_boolean()) {
            greq.enable_thinking = payload["enable_thinking"].get<bool>() ? 1 : 0;
        } else if (payload.contains("chat_template_kwargs") &&
                   payload["chat_template_kwargs"].is_object()) {
            const auto& ctk = payload["chat_template_kwargs"];
            if (ctk.contains("enable_thinking") && ctk["enable_thinking"].is_boolean()) {
                greq.enable_thinking = ctk["enable_thinking"].get<bool>() ? 1 : 0;
            }
        }
        if (payload.contains("preserve_thinking") && payload["preserve_thinking"].is_boolean()) {
            greq.preserve_thinking = payload["preserve_thinking"].get<bool>();
        } else if (payload.contains("chat_template_kwargs") &&
                   payload["chat_template_kwargs"].is_object()) {
            const auto& ctk = payload["chat_template_kwargs"];
            if (ctk.contains("preserve_thinking") && ctk["preserve_thinking"].is_boolean()) {
                greq.preserve_thinking = ctk["preserve_thinking"].get<bool>();
            }
        }
        if (payload.contains("stop")) {
            if (payload["stop"].is_string()) {
                greq.stop.push_back(payload["stop"].get<std::string>());
            } else if (payload["stop"].is_array()) {
                for (const auto& s : payload["stop"]) {
                    if (s.is_string()) {
                        greq.stop.push_back(s.get<std::string>());
                    }
                }
            }
        }

        const bool stream = payload.value("stream", false);
        bool include_usage = false;
        if (payload.contains("stream_options") && payload["stream_options"].is_object()) {
            include_usage = payload["stream_options"].value("include_usage", false);
        }

        const std::string comp_id = make_completion_id();
        const int64_t created = static_cast<int64_t>(std::time(nullptr));
        const std::string model_id = engine->config().model_id;

        if (stream) {
            res.set_header("Cache-Control", "no-cache");
            res.set_header("Connection", "keep-alive");

            auto req_state = std::make_shared<qwen4::GenerationRequest>(std::move(greq));
            res.set_chunked_content_provider(
                "text/event-stream",
                [&, req_state, comp_id, created, model_id, include_usage](
                    size_t /*offset*/, httplib::DataSink& sink) -> bool {
                    auto write_sse = [&](const nlohmann::json& j) -> bool {
                        const std::string line =
                            "data: " +
                            j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
                            "\n\n";
                        return sink.write(line.data(), line.size()) && sink.is_writable();
                    };

                    bool role_sent = false;
                    auto ensure_role_sent = [&]() -> bool {
                        if (role_sent) {
                            return true;
                        }
                        role_sent = true;
                        nlohmann::json role_chunk = {
                            {"id", comp_id},
                            {"object", "chat.completion.chunk"},
                            {"created", created},
                            {"model", model_id},
                            {
                                "choices",
                                nlohmann::json::array({
                                    {
                                        {"index", 0},
                                        {"delta", {{"role", "assistant"}, {"content", ""}}},
                                        {"finish_reason", nullptr},
                                    },
                                }),
                            },
                        };
                        return write_sse(role_chunk);
                    };

                    try {
                        qwen4::GenerationResult result = engine->generate(
                            *req_state,
                            [&](const qwen4::StreamTokenEvent& ev) -> bool {
                                if (!ensure_role_sent()) {
                                    return false;
                                }
                                if (!ev.reasoning_delta.empty()) {
                                    nlohmann::json r_chunk = {
                                        {"id", comp_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", created},
                                        {"model", model_id},
                                        {
                                            "choices",
                                            nlohmann::json::array({
                                                {
                                                    {"index", 0},
                                                    {"delta", {{"reasoning_content", ev.reasoning_delta}}},
                                                    {"finish_reason", nullptr},
                                                },
                                            }),
                                        },
                                    };
                                    if (!write_sse(r_chunk)) {
                                        return false;
                                    }
                                }
                                if (!ev.content_delta.empty()) {
                                    nlohmann::json c_chunk = {
                                        {"id", comp_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", created},
                                        {"model", model_id},
                                        {
                                            "choices",
                                            nlohmann::json::array({
                                                {
                                                    {"index", 0},
                                                    {"delta", {{"content", ev.content_delta}}},
                                                    {"finish_reason", nullptr},
                                                },
                                            }),
                                        },
                                    };
                                    if (!write_sse(c_chunk)) {
                                        return false;
                                    }
                                }
                                if (!ev.tool_calls.empty()) {
                                    nlohmann::json tc_chunk = {
                                        {"id", comp_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", created},
                                        {"model", model_id},
                                        {
                                            "choices",
                                            nlohmann::json::array({
                                                {
                                                    {"index", 0},
                                                    {
                                                        "delta",
                                                        {{"tool_calls",
                                                          tool_calls_to_json(ev.tool_calls, true)}},
                                                    },
                                                    {"finish_reason", nullptr},
                                                },
                                            }),
                                        },
                                    };
                                    if (!write_sse(tc_chunk)) {
                                        return false;
                                    }
                                }
                                return true;
                            });

                        if (ensure_role_sent()) {
                            nlohmann::json final_chunk = {
                                {"id", comp_id},
                                {"object", "chat.completion.chunk"},
                                {"created", created},
                                {"model", model_id},
                                {
                                    "choices",
                                    nlohmann::json::array({
                                        {
                                            {"index", 0},
                                            {"delta", nlohmann::json::object()},
                                            {"finish_reason", result.finish_reason},
                                        },
                                    }),
                                },
                            };
                            write_sse(final_chunk);

                            if (include_usage) {
                                nlohmann::json usage_chunk = {
                                    {"id", comp_id},
                                    {"object", "chat.completion.chunk"},
                                    {"created", created},
                                    {"model", model_id},
                                    {"choices", nlohmann::json::array()},
                                    {
                                        "usage",
                                        {
                                            {"prompt_tokens", result.prompt_tokens},
                                            {"completion_tokens", result.completion_tokens},
                                            {"total_tokens",
                                             result.prompt_tokens + result.completion_tokens},
                                        },
                                    },
                                };
                                write_sse(usage_chunk);
                            }
                        }
                    } catch (const std::exception& e) {
                        nlohmann::json err_chunk = {
                            {"error", {{"message", e.what()}, {"type", "server_error"}}},
                        };
                        write_sse(err_chunk);
                    }

                    static const char kDone[] = "data: [DONE]\n\n";
                    sink.write(kDone, sizeof(kDone) - 1);
                    sink.done();
                    return true;
                });
            return;
        }

        try {
            qwen4::GenerationResult result = engine->generate(greq);
            nlohmann::json msg = {{"role", "assistant"}};
            if (!result.reasoning_content.empty()) {
                msg["reasoning_content"] = result.reasoning_content;
            }
            if (!result.content.empty()) {
                msg["content"] = result.content;
            } else if (!result.tool_calls.empty()) {
                msg["content"] = nullptr;
            } else {
                msg["content"] = "";
            }
            if (!result.tool_calls.empty()) {
                msg["tool_calls"] = tool_calls_to_json(result.tool_calls, false);
            }

            nlohmann::json body = {
                {"id", comp_id},
                {"object", "chat.completion"},
                {"created", created},
                {"model", model_id},
                {
                    "choices",
                    nlohmann::json::array({
                        {
                            {"index", 0},
                            {"message", std::move(msg)},
                            {"finish_reason", result.finish_reason},
                        },
                    }),
                },
                {
                    "usage",
                    {
                        {"prompt_tokens", result.prompt_tokens},
                        {"completion_tokens", result.completion_tokens},
                        {"total_tokens", result.prompt_tokens + result.completion_tokens},
                    },
                },
            };
            res.set_content(body.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace),
                            "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(
                nlohmann::json({{"error", {{"message", e.what()}, {"type", "server_error"}}}})
                    .dump(),
                "application/json");
        }
    });

    std::cout << "[Server] Listening on http://" << host << ":" << port
              << " (model_id=" << engine->config().model_id << ")" << std::endl;
    if (!svr.listen(host, port)) {
        std::cerr << "[Server] Failed to bind/listen on " << host << ":" << port << "\n";
        return 1;
    }
    std::cout << "[Server] Shutdown complete." << std::endl;
    return 0;
}
