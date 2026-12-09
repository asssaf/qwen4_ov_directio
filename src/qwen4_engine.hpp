#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

#include "chat_template.hpp"
#include "ngram_direct_io.hpp"
#include "openvino/openvino.hpp"
#include "prefix_cache.hpp"
#include "xml_meta.hpp"

namespace qwen4 {

struct EngineConfig {
    std::filesystem::path model_dir = "Qwen4-35B-A3B-int4-ov";
    std::string model_id = "OpenVINO/Qwen4-35B-A3B-int4-ov";
    std::string llm_device = "GPU";
    std::string tokenizers_ext_path;
    bool enable_prefix_cache = true;
    size_t max_prefix_cache_mb = 1024;
    size_t min_prefix_tokens = 64;
};

struct GenerationRequest {
    nlohmann::json messages;
    nlohmann::json tools;
    int max_tokens = 1024;
    float temperature = 0.0f;
    float top_p = 1.0f;
    std::vector<std::string> stop;
    bool ignore_eos = false;
};

struct StreamTokenEvent {
    std::string content_delta;
    std::vector<ParsedToolCall> tool_calls;
};

struct GenerationResult {
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
    std::string finish_reason = "stop";
    size_t prompt_tokens = 0;
    size_t completion_tokens = 0;
    size_t cached_prefix_tokens = 0;
    double embed_disk_ms = 0.0;
    double gpu_prefill_ms = 0.0;
    double decode_ms = 0.0;
};

class Qwen4Engine {
public:
    explicit Qwen4Engine(EngineConfig config);

    /// Tokenize text via OpenVINO Tokenizers (thread-safe).
    std::vector<int64_t> tokenize(const std::string& text);

    /// Detokenize token IDs via OpenVINO Tokenizers (thread-safe).
    std::string detokenize(const std::vector<int64_t>& ids);

    /// Generates from a formatted ChatML request, invoking on_event for each streamed delta.
    /// If on_event returns false, generation aborts early (e.g. client disconnect).
    GenerationResult generate(const GenerationRequest& req,
                              const std::function<bool(const StreamTokenEvent&)>& on_event = nullptr);

    /// Convenience single-prompt CLI generation helper.
    GenerationResult generate_from_prompt(
        const std::string& user_prompt,
        int max_tokens = 512,
        float temperature = 0.0f,
        float top_p = 1.0f,
        const std::function<bool(const StreamTokenEvent&)>& on_event = nullptr);

    const EngineConfig& config() const {
        return config_;
    }

    size_t prefix_cache_bytes() const {
        std::lock_guard<std::mutex> lock(engine_mutex_);
        return prefix_cache_.current_bytes();
    }

    size_t prefix_cache_entries() const {
        std::lock_guard<std::mutex> lock(engine_mutex_);
        return prefix_cache_.size();
    }

    uint64_t prefix_cache_hits() const {
        std::lock_guard<std::mutex> lock(engine_mutex_);
        return prefix_cache_.hits();
    }

    uint64_t prefix_cache_misses() const {
        std::lock_guard<std::mutex> lock(engine_mutex_);
        return prefix_cache_.misses();
    }

    uint64_t ngram_cache_hits() const {
        return reader_ ? reader_->hits() : 0;
    }

    uint64_t ngram_cache_misses() const {
        return reader_ ? reader_->misses() : 0;
    }

private:
    std::vector<int64_t> tokenize_unlocked(const std::string& text);
    std::string detokenize_unlocked(const std::vector<int64_t>& ids);

    void load_special_tokens();
    std::filesystem::path resolve_tokenizers_extension() const;

    struct EmbedOutputs {
        ov::Tensor inputs_embeds;
        ov::Tensor ngram_embeds;
    };

    EmbedOutputs run_embed_prefill(const int64_t* token_ids,
                                   size_t seq_len,
                                   std::vector<int64_t>& ngram_hist);

    EmbedOutputs run_embed_decode_step(int64_t token_id, std::vector<int64_t>& ngram_hist);

    void run_llm_step(const int64_t* token_ids,
                      size_t seq_len,
                      size_t start_pos,
                      size_t total_seq_len,
                      const EmbedOutputs& embeds);

    int64_t sample_last_logits(float temperature, float top_p);

    EngineConfig config_;
    ov::Core core_;
    NgramTableMeta ngram_meta_;
    std::unique_ptr<NgramDirectReader> reader_;
    HybridPrefixCache prefix_cache_;

    mutable std::mutex engine_mutex_;

    // Tokenizer / detokenizer
    ov::InferRequest tokenizer_req_;
    ov::InferRequest detokenizer_req_;
    bool tok_out_is_i32_ = false;
    bool detok_in_is_i32_ = false;
    std::string tok_out_name_;

    // Submodels (prefill + dedicated seq_len=1 decode requests)
    ov::InferRequest text_embed_req_;
    ov::InferRequest hash_req_;
    ov::InferRequest post_req_;

    ov::InferRequest text_embed_dec_req_;
    ov::InferRequest hash_dec_req_;
    ov::InferRequest post_dec_req_;

    ov::InferRequest llm_req_;

    // Dynamically inspected model signatures
    std::string text_embed_in_name_ = "input";
    std::string hash_in_ids_name_ = "input_ids";
    std::string hash_in_hist_name_ = "ngram_history";
    std::string post_in_ids_name_ = "input_ids";
    std::string post_in_hist_name_ = "ngram_history";
    std::string post_in_gathered_name_ = "gathered_rows";
    std::string post_out_embeds_name_ = "ngram_embeddings";
    std::string post_out_hist_name_ = "new_ngram_history";

    bool hash_out_is_i32_ = false;
    bool gathered_is_f16_ = false;
    size_t ngram_hist_len_ = 2;
    size_t ngram_num_tables_ = 16;

    bool llm_has_input_ids_ = false;
    bool llm_has_ngram_embeds_ = true;
    std::string llm_inputs_embeds_name_ = "inputs_embeds";
    std::string llm_ngram_embeds_name_ = "ngram_embeddings";
    std::string llm_attention_mask_name_ = "attention_mask";
    std::string llm_position_ids_name_ = "position_ids";
    std::string llm_beam_idx_name_ = "beam_idx";
    std::string llm_logits_name_ = "logits";
    size_t pos_ids_rank_ = 3;
    size_t pos_ids_dim0_ = 4;

    // Persistent zero-copy decode buffers
    ov::Tensor dec_token_id_;
    ov::Tensor dec_ngram_hist_;
    ov::Tensor dec_gathered_;
    ov::Tensor dec_pos_ids_;
    ov::Tensor dec_beam_idx_;
    std::vector<int64_t> mask_buf_;

    // Stop tokens & RNG
    std::unordered_set<int64_t> stop_token_ids_;
    int64_t im_end_token_id_ = -1;
};

}  // namespace qwen4
