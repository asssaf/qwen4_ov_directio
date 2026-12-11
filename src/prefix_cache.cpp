#include "prefix_cache.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace qwen4 {

std::vector<StateSlotMeta> classify_model_variables(const std::shared_ptr<ov::Model>& model,
                                                    ov::InferRequest& req) {
    std::unordered_map<std::string, ov::PartialShape> var_shapes;
    if (model) {
        for (const auto& v : model->get_variables()) {
            if (v) {
                const auto info = v->get_info();
                var_shapes.emplace(info.variable_id, info.data_shape);
            }
        }
    }

    auto states = req.query_state();
    std::vector<StateSlotMeta> meta;
    meta.reserve(states.size());
    for (const auto& st : states) {
        StateSlotMeta slot;
        slot.name = st.get_name();
        auto it = var_shapes.find(slot.name);
        if (it != var_shapes.end()) {
            const ov::PartialShape& ps = it->second;
            if (ps.rank().is_static() && ps.rank().get_length() == 4 && ps[1].is_static()) {
                const bool d2_dyn = !ps[2].is_static();
                const bool d3_dyn = !ps[3].is_static();
                if (d2_dyn != d3_dyn) {
                    slot.is_kv_cache = true;
                    slot.kv_seq_axis = d2_dyn ? 2 : 3;
                }
            }
        }
        meta.push_back(std::move(slot));
    }
    return meta;
}

void slice_host_tensor_axis(const ov::Tensor& src_host,
                            size_t axis,
                            size_t new_len,
                            ov::Tensor& dst_buf) {
    const ov::Shape& src_shape = src_host.get_shape();
    if (axis >= src_shape.size()) {
        throw std::runtime_error("slice_host_tensor_axis: axis out of range");
    }
    if (new_len > src_shape[axis]) {
        throw std::runtime_error("slice_host_tensor_axis: new_len exceeds current tensor length");
    }

    ov::Shape dst_shape = src_shape;
    dst_shape[axis] = new_len;
    const ov::element::Type etype = src_host.get_element_type();

    if (!dst_buf || dst_buf.get_element_type() != etype || dst_buf.get_shape() != dst_shape) {
        dst_buf = ov::Tensor(etype, dst_shape);
    }

    if (new_len == 0 || dst_buf.get_byte_size() == 0) {
        return;
    }

    size_t outer = 1;
    for (size_t d = 0; d < axis; ++d) {
        outer *= src_shape[d];
    }
    size_t inner_elems = 1;
    for (size_t d = axis + 1; d < src_shape.size(); ++d) {
        inner_elems *= src_shape[d];
    }

    const size_t elem_bytes = etype.size();
    const size_t inner_bytes = inner_elems * elem_bytes;
    const size_t src_stride = src_shape[axis] * inner_bytes;
    const size_t dst_stride = new_len * inner_bytes;

    const auto* src_ptr = static_cast<const uint8_t*>(src_host.data());
    auto* dst_ptr = static_cast<uint8_t*>(dst_buf.data());
    if (outer == 1) {
        std::memcpy(dst_ptr, src_ptr, dst_stride);
    } else {
        for (size_t o = 0; o < outer; ++o) {
            std::memcpy(dst_ptr + o * dst_stride, src_ptr + o * src_stride, dst_stride);
        }
    }
}

void slice_request_kv_states(ov::InferRequest& req,
                             const std::vector<StateSlotMeta>& meta,
                             size_t target_len,
                             std::vector<ov::Tensor>& tmp_full_bufs,
                             std::vector<ov::Tensor>& tmp_sliced_bufs) {
    auto states = req.query_state();
    if (tmp_full_bufs.size() < states.size()) {
        tmp_full_bufs.resize(states.size());
    }
    if (tmp_sliced_bufs.size() < states.size()) {
        tmp_sliced_bufs.resize(states.size());
    }

    const size_t count = std::min(states.size(), meta.size());
    for (size_t i = 0; i < count; ++i) {
        if (!meta[i].is_kv_cache) {
            continue;
        }
        ov::Tensor cur = states[i].get_state();
        const ov::Shape& sh = cur.get_shape();
        if (meta[i].kv_seq_axis >= sh.size() || sh[meta[i].kv_seq_axis] <= target_len) {
            continue;
        }
        const ov::element::Type etype = cur.get_element_type();
        if (!tmp_full_bufs[i] || tmp_full_bufs[i].get_element_type() != etype ||
            tmp_full_bufs[i].get_shape() != sh) {
            tmp_full_bufs[i] = ov::Tensor(etype, sh);
        }
        if (cur.get_byte_size() > 0) {
            cur.copy_to(tmp_full_bufs[i]);
        }
        slice_host_tensor_axis(tmp_full_bufs[i], meta[i].kv_seq_axis, target_len, tmp_sliced_bufs[i]);
        states[i].set_state(tmp_sliced_bufs[i]);
    }
}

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

void HybridPrefixCache::restore_state_list(ov::InferRequest& req,
                                             const std::vector<std::string>& state_names,
                                             const std::vector<ov::Tensor>& state_tensors) {
    req.reset_state();
    auto states = req.query_state();
    if (states.size() != state_tensors.size()) {
        throw std::runtime_error("PrefixCache state count mismatch: model has " +
                                 std::to_string(states.size()) + ", snapshot has " +
                                 std::to_string(state_tensors.size()));
    }

    for (size_t i = 0; i < states.size(); ++i) {
        if (i < state_names.size() && states[i].get_name() == state_names[i]) {
            states[i].set_state(state_tensors[i]);
            continue;
        }
        bool matched = false;
        for (size_t j = 0; j < state_names.size(); ++j) {
            if (states[i].get_name() == state_names[j]) {
                states[i].set_state(state_tensors[j]);
                matched = true;
                break;
            }
        }
        if (!matched) {
            throw std::runtime_error("PrefixCache missing VariableState '" + states[i].get_name() + "'");
        }
    }
}

void HybridPrefixCache::restore_states(ov::InferRequest& req, const PrefixEntry& entry) {
    restore_state_list(req, entry.state_names, entry.state_tensors);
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
