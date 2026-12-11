#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "openvino/openvino.hpp"

namespace qwen4 {

struct PrefixEntry {
    uint64_t prefix_hash = 0;
    std::vector<int64_t> token_ids;
    std::vector<std::string> state_names;
    std::vector<ov::Tensor> state_tensors;
    std::vector<int64_t> ngram_history;
    bool has_mtp_state = false;
    std::vector<std::string> mtp_state_names;
    std::vector<ov::Tensor> mtp_state_tensors;
    ov::Tensor last_hc_hidden;  // [1, 1, hc_dim] at token index token_ids.size() - 1
    bool is_tier1_static = false;
    uint64_t tier1_group_hash = 0;
    uint64_t last_used_tick = 0;
    size_t byte_size = 0;
};

struct StateSlotMeta {
    std::string name;
    bool is_kv_cache = false;
    size_t kv_seq_axis = 2;
};

/// Classifies an InferRequest's VariableStates in query_state() order into
/// grow-only rank-4 KV cache states vs fixed-size recurrent/conv states.
std::vector<StateSlotMeta> classify_model_variables(const std::shared_ptr<ov::Model>& model,
                                                    ov::InferRequest& req);

/// Slices a host-resident ov::Tensor along `axis` down to `new_len`, reusing `dst_buf`.
void slice_host_tensor_axis(const ov::Tensor& src_host,
                            size_t axis,
                            size_t new_len,
                            ov::Tensor& dst_buf);

/// Slices all KV-cache VariableStates in `req` down to `target_len` along their seq axis.
void slice_request_kv_states(ov::InferRequest& req,
                             const std::vector<StateSlotMeta>& meta,
                             size_t target_len,
                             std::vector<ov::Tensor>& tmp_full_bufs,
                             std::vector<ov::Tensor>& tmp_sliced_bufs);

/// Two-tier LRU cache of hybrid OpenVINO VariableState tensors (GQA KV + GatedDeltaNet)
/// and rolling ngram_history, strictly bounded by MAX_PREFIX_CACHE_MB.
class HybridPrefixCache {
public:
    explicit HybridPrefixCache(size_t max_cache_mb, size_t min_prefix_tokens = 64);

    static uint64_t hash_tokens(const int64_t* tokens, size_t len);

    /// Finds the longest cached prefix strictly shorter than prompt_tokens.size()
    /// (leaving >= 1 suffix token to produce fresh logits). Returns nullptr on miss.
    const PrefixEntry* find_longest_match(const std::vector<int64_t>& prompt_tokens);

    /// Copies all VariableState tensors from req into independent host ov::Tensors.
    static std::vector<ov::Tensor> capture_states(ov::InferRequest& req,
                                                  std::vector<std::string>& out_names,
                                                  size_t& out_bytes);

    /// Resets req and restores a list of VariableState tensors by name.
    static void restore_state_list(ov::InferRequest& req,
                                   const std::vector<std::string>& state_names,
                                   const std::vector<ov::Tensor>& state_tensors);

    /// Resets req and restores all VariableState tensors from entry.
    static void restore_states(ov::InferRequest& req, const PrefixEntry& entry);

    /// Inserts a new snapshot, evicting LRU entries to respect max_bytes_.
    bool insert(PrefixEntry entry);

    size_t size() const {
        return entries_.size();
    }

    size_t current_bytes() const {
        return current_bytes_;
    }

    size_t max_bytes() const {
        return max_bytes_;
    }

    size_t min_prefix_tokens() const {
        return min_prefix_tokens_;
    }

    uint64_t hits() const {
        return hits_;
    }

    uint64_t misses() const {
        return misses_;
    }

private:
    size_t max_bytes_ = 0;
    size_t min_prefix_tokens_ = 64;
    size_t current_bytes_ = 0;
    uint64_t tick_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    std::vector<PrefixEntry> entries_;
};

}  // namespace qwen4
