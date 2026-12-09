#include "prefix_cache.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace qwen4 {

HybridPrefixCache::HybridPrefixCache(size_t max_cache_mb, size_t min_prefix_tokens)
    : max_bytes_(max_cache_mb * 1024ULL * 1024ULL), min_prefix_tokens_(min_prefix_tokens) {}

uint64_t HybridPrefixCache::hash_tokens(const int64_t* tokens, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        const uint64_t v = static_cast<uint64_t>(tokens[i]);
        h ^= v;
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

const PrefixEntry* HybridPrefixCache::find_longest_match(const std::vector<int64_t>& prompt_tokens) {
    if (max_bytes_ == 0 || entries_.empty() || prompt_tokens.size() <= min_prefix_tokens_) {
        ++misses_;
        return nullptr;
    }

    std::unordered_map<size_t, uint64_t> prefix_hashes;
    PrefixEntry* best = nullptr;

    for (auto& entry : entries_) {
        const size_t len = entry.token_ids.size();
        if (len < min_prefix_tokens_ || len >= prompt_tokens.size()) {
            continue;
        }
        if (best != nullptr && len <= best->token_ids.size()) {
            continue;
        }

        auto it = prefix_hashes.find(len);
        if (it == prefix_hashes.end()) {
            it = prefix_hashes.emplace(len, hash_tokens(prompt_tokens.data(), len)).first;
        }
        if (it->second != entry.prefix_hash) {
            continue;
        }
        if (std::equal(entry.token_ids.begin(), entry.token_ids.end(), prompt_tokens.begin())) {
            best = &entry;
        }
    }

    if (best != nullptr) {
        best->last_used_tick = ++tick_;
        ++hits_;
        return best;
    }
    ++misses_;
    return nullptr;
}

std::vector<ov::Tensor> HybridPrefixCache::capture_states(ov::InferRequest& req,
                                                          std::vector<std::string>& out_names,
                                                          size_t& out_bytes) {
    auto states = req.query_state();
    std::vector<ov::Tensor> host_tensors;
    host_tensors.reserve(states.size());
    out_names.clear();
    out_names.reserve(states.size());
    out_bytes = 0;

    for (auto& st : states) {
        ov::Tensor src = st.get_state();
        ov::Tensor dst(src.get_element_type(), src.get_shape());
        const size_t bytes = src.get_byte_size();
        if (bytes > 0) {
            src.copy_to(dst);
        }
        out_names.push_back(st.get_name());
        out_bytes += bytes;
        host_tensors.push_back(std::move(dst));
    }
    return host_tensors;
}

void HybridPrefixCache::restore_states(ov::InferRequest& req, const PrefixEntry& entry) {
    req.reset_state();
    auto states = req.query_state();
    if (states.size() != entry.state_tensors.size()) {
        throw std::runtime_error("PrefixCache state count mismatch: model has " +
                                 std::to_string(states.size()) + ", snapshot has " +
                                 std::to_string(entry.state_tensors.size()));
    }

    for (size_t i = 0; i < states.size(); ++i) {
        if (states[i].get_name() == entry.state_names[i]) {
            states[i].set_state(entry.state_tensors[i]);
            continue;
        }
        bool matched = false;
        for (size_t j = 0; j < entry.state_names.size(); ++j) {
            if (states[i].get_name() == entry.state_names[j]) {
                states[i].set_state(entry.state_tensors[j]);
                matched = true;
                break;
            }
        }
        if (!matched) {
            throw std::runtime_error("PrefixCache missing VariableState '" + states[i].get_name() + "'");
        }
    }
}

bool HybridPrefixCache::insert(PrefixEntry entry) {
    if (max_bytes_ == 0 || entry.token_ids.size() < min_prefix_tokens_) {
        return false;
    }
    if (entry.byte_size > max_bytes_) {
        return false;
    }

    entry.prefix_hash = hash_tokens(entry.token_ids.data(), entry.token_ids.size());

    // Skip if identical token prefix already cached
    for (auto& existing : entries_) {
        if (existing.prefix_hash == entry.prefix_hash && existing.token_ids == entry.token_ids) {
            existing.last_used_tick = ++tick_;
            if (entry.is_tier1_static) {
                existing.is_tier1_static = true;
            }
            return true;
        }
    }

    // Replace older rolling Tier 2 snapshot from the same Tier 1 session when extending the turn
    if (!entry.is_tier1_static && entry.tier1_group_hash != 0) {
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (!it->is_tier1_static && it->tier1_group_hash == entry.tier1_group_hash &&
                it->token_ids.size() < entry.token_ids.size() &&
                std::equal(it->token_ids.begin(), it->token_ids.end(), entry.token_ids.begin())) {
                current_bytes_ -= it->byte_size;
                it = entries_.erase(it);
            } else {
                ++it;
            }
        }
    }

    // Identify the most recent Tier 1 static entry to protect it from premature eviction
    auto find_newest_tier1 = [&]() -> const PrefixEntry* {
        const PrefixEntry* newest = nullptr;
        for (const auto& e : entries_) {
            if (e.is_tier1_static && (newest == nullptr || e.last_used_tick > newest->last_used_tick)) {
                newest = &e;
            }
        }
        return newest;
    };

    while (current_bytes_ + entry.byte_size > max_bytes_ && !entries_.empty()) {
        const PrefixEntry* protected_t1 = find_newest_tier1();
        auto victim = entries_.end();
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();

        // First pass: evict LRU entry excluding the newest Tier 1 static prefix
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (&(*it) == protected_t1) {
                continue;
            }
            if (it->last_used_tick < best_tick) {
                best_tick = it->last_used_tick;
                victim = it;
            }
        }

        // Fallback pass if only the protected Tier 1 entry remains
        if (victim == entries_.end()) {
            for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                if (it->last_used_tick < best_tick) {
                    best_tick = it->last_used_tick;
                    victim = it;
                }
            }
        }

        if (victim == entries_.end()) {
            break;
        }
        current_bytes_ -= victim->byte_size;
        entries_.erase(victim);
    }

    if (current_bytes_ + entry.byte_size > max_bytes_) {
        return false;
    }

    entry.last_used_tick = ++tick_;
    current_bytes_ += entry.byte_size;
    entries_.push_back(std::move(entry));
    return true;
}

}  // namespace qwen4
