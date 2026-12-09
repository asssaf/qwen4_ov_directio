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
    bool is_tier1_static = false;
    uint64_t tier1_group_hash = 0;
    uint64_t last_used_tick = 0;
    size_t byte_size = 0;
};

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
