#include "paged_attention.hpp"
#include "xml_meta.hpp"

#include <openvino/op/assign.hpp>
#include <openvino/op/broadcast.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/matmul.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/read_value.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/result.hpp>
#include <openvino/op/scaled_dot_product_attention.hpp>
#include <openvino/op/shape_of.hpp>
#include <openvino/op/transpose.hpp>
#include <openvino/op/util/variable.hpp>
#include <openvino/pass/manager.hpp>
#include <openvino/pass/sdpa_to_paged_attention.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace {

bool starts_with(const std::string& s, const char* prefix) {
    const size_t len = std::strlen(prefix);
    return s.size() >= len && s.compare(0, len, prefix) == 0;
}

bool is_gpu_device_name(const std::string& device) {
    return starts_with(device, "GPU");
}

bool is_gqa_cache_port(const std::string& name) {
    return starts_with(name, "key_cache.") ||
           starts_with(name, "value_cache.") ||
           starts_with(name, "index_key_cache.") ||
           starts_with(name, "index_block_rope_cache.") ||
           starts_with(name, "block_index_keys_cache.");
}

bool is_la_state_port(const std::string& name) {
    return starts_with(name, "conv_state_table.") ||
           starts_with(name, "gated_delta_state_table.");
}

ov::Shape resolve_pool_shape(const ov::PartialShape& pshape,
                             size_t num_slots,
                             const std::string& name) {
    if (pshape.rank().is_dynamic() || pshape.size() < 2) {
        throw std::runtime_error("Unexpected rank for PagedAttention pool input '" +
                                 name + "': " + pshape.to_string());
    }
    ov::Shape concrete;
    concrete.reserve(pshape.size());
    for (size_t i = 0; i < pshape.size(); ++i) {
        if (i == 0) {
            concrete.push_back(num_slots);
        } else if (pshape[i].is_static()) {
            concrete.push_back(static_cast<size_t>(pshape[i].get_length()));
        } else {
            throw std::runtime_error("Dynamic non-leading dimension at axis " +
                                     std::to_string(i) + " for pool '" + name +
                                     "': " + pshape.to_string());
        }
    }
    return concrete;
}

template <typename T>
void fill_zero_aux_tensor(ov::InferRequest& req,
                          size_t port,
                          const ov::Shape& shape,
                          ov::element::Type elem_type,
                          T value) {
    ov::Tensor t(elem_type, shape);
    if (t.get_size() > 0) {
        T* dst = t.data<T>();
        std::fill(dst, dst + t.get_size(), value);
    }
    req.set_input_tensor(port, t);
}

void bind_optional_aux_input(ov::InferRequest& req,
                             size_t port,
                             const std::string& name,
                             const ov::Output<const ov::Node>& input_desc) {
    const ov::element::Type et =
        input_desc.get_element_type().is_dynamic() ? ov::element::f32
                                                   : input_desc.get_element_type();
    const auto& pshape = input_desc.get_partial_shape();

    // Common auxiliary PA inputs emitted with all-default SDPAToPagedAttention flags,
    // or optional XAttention/RoPE extensions if present in newer OV builds.
    if (name == "rotated_block_indices" || name == "rotation_deltas" ||
        name == "rotation_trig_lut" || name == "xattention_threshold" ||
        name == "adaptive_rkv_evictable_sizes" ||
        name == "adaptive_rkv_diversity_block_set_indices" ||
        name == "adaptive_rkv_diversity_block_set_indices_begins" ||
        name == "qq_bias" || name == "qq_bias_begins") {
        ov::Shape shape;
        if (pshape.rank().is_static()) {
            for (const auto& d : pshape) {
                shape.push_back(d.is_static() ? static_cast<size_t>(d.get_length()) : 0);
            }
        } else {
            shape = {0};
        }
        ov::Tensor empty(et, shape);
        req.set_input_tensor(port, empty);
        return;
    }

    if (name == "score_aggregation_window" || name == "xattention_block_size" ||
        name == "xattention_stride" || name == "sinks") {
        ov::Shape shape;
        if (pshape.rank().is_static()) {
            for (const auto& d : pshape) {
                shape.push_back(d.is_static() ? static_cast<size_t>(d.get_length()) : 0);
            }
        }
        if (et == ov::element::i32) {
            fill_zero_aux_tensor<int32_t>(req, port, shape, et, 0);
        } else if (et == ov::element::f32) {
            fill_zero_aux_tensor<float>(req, port, shape, et, 0.0f);
        } else {
            ov::Tensor t(et, shape);
            if (t.get_byte_size() > 0) {
                std::memset(t.data(), 0, t.get_byte_size());
            }
            req.set_input_tensor(port, t);
        }
    }
}

}  // namespace

// ============================================================================
// PagedBlockManager
// ============================================================================

PagedBlockManager::PagedBlockManager(size_t num_gqa_blocks,
                                     size_t num_la_slots,
                                     size_t block_size)
    : num_gqa_blocks_(std::max<size_t>(1, num_gqa_blocks)),
      num_la_slots_(std::max<size_t>(4, num_la_slots)),
      block_size_(std::max<size_t>(1, block_size)),
      gqa_pin_counts_(num_gqa_blocks_, 0),
      gqa_in_active_(num_gqa_blocks_, 0),
      la_pin_counts_(num_la_slots_, 0) {
    free_gqa_blocks_.resize(num_gqa_blocks_);
    // Pop from the back so allocated physical IDs start cleanly at 0, 1, 2...
    for (size_t i = 0; i < num_gqa_blocks_; ++i) {
        free_gqa_blocks_[i] = static_cast<int32_t>(num_gqa_blocks_ - 1 - i);
    }
    reset();
}

void PagedBlockManager::reset() {
    gqa_past_len_ = 0;
    for (int32_t b : active_gqa_blocks_) {
        gqa_in_active_[static_cast<size_t>(b)] = 0;
        if (gqa_pin_counts_[static_cast<size_t>(b)] == 0) {
            free_gqa_blocks_.push_back(b);
        }
    }
    active_gqa_blocks_.clear();
    current_la_slot_ = ZERO_LA_SLOT;
}

void PagedBlockManager::restore_prefix(const std::vector<int32_t>& blocks,
                                       size_t past_len,
                                       int32_t la_slot) {
    reset();
    for (int32_t b : blocks) {
        if (b < 0 || static_cast<size_t>(b) >= num_gqa_blocks_) {
            throw std::runtime_error("PagedBlockManager::restore_prefix: invalid GQA block id");
        }
        const size_t idx = static_cast<size_t>(b);
        if (gqa_pin_counts_[idx] == 0 && gqa_in_active_[idx] == 0) {
            auto it = std::find(free_gqa_blocks_.begin(), free_gqa_blocks_.end(), b);
            if (it != free_gqa_blocks_.end()) {
                free_gqa_blocks_.erase(it);
            }
        }
        gqa_in_active_[idx] = 1;
    }
    active_gqa_blocks_ = blocks;
    gqa_past_len_ = past_len;
    if (la_slot < 0 || static_cast<size_t>(la_slot) >= num_la_slots_) {
        throw std::runtime_error("PagedBlockManager::restore_prefix: invalid LA slot");
    }
    current_la_slot_ = la_slot;
}

bool PagedBlockManager::ensure_gqa_blocks_for(size_t target_total_tokens) {
    const size_t needed =
        target_total_tokens == 0 ? 0 : (target_total_tokens + block_size_ - 1) / block_size_;
    if (active_gqa_blocks_.size() >= needed) {
        return true;
    }
    const size_t to_alloc = needed - active_gqa_blocks_.size();
    if (free_gqa_blocks_.size() < to_alloc) {
        return false;
    }
    for (size_t i = 0; i < to_alloc; ++i) {
        const int32_t b = free_gqa_blocks_.back();
        free_gqa_blocks_.pop_back();
        gqa_in_active_[static_cast<size_t>(b)] = 1;
        active_gqa_blocks_.push_back(b);
    }
    return true;
}

void PagedBlockManager::grow_gqa_blocks(size_t new_num_gqa_blocks) {
    if (new_num_gqa_blocks <= num_gqa_blocks_) {
        return;
    }
    const size_t old_num = num_gqa_blocks_;
    num_gqa_blocks_ = new_num_gqa_blocks;
    gqa_pin_counts_.resize(new_num_gqa_blocks, 0);
    gqa_in_active_.resize(new_num_gqa_blocks, 0);
    free_gqa_blocks_.reserve(free_gqa_blocks_.size() + (new_num_gqa_blocks - old_num));
    for (size_t i = new_num_gqa_blocks; i > old_num; --i) {
        free_gqa_blocks_.push_back(static_cast<int32_t>(i - 1));
    }
}

void PagedBlockManager::commit_gqa_len(size_t new_past_len) {
    gqa_past_len_ = new_past_len;
}

void PagedBlockManager::rollback_gqa_to(size_t target_past_len) {
    gqa_past_len_ = target_past_len;
    const size_t needed =
        target_past_len == 0 ? 0 : (target_past_len + block_size_ - 1) / block_size_;
    while (active_gqa_blocks_.size() > needed) {
        const int32_t b = active_gqa_blocks_.back();
        active_gqa_blocks_.pop_back();
        gqa_in_active_[static_cast<size_t>(b)] = 0;
        if (gqa_pin_counts_[static_cast<size_t>(b)] == 0) {
            free_gqa_blocks_.push_back(b);
        }
    }
}

void PagedBlockManager::pin_gqa_blocks(const std::vector<int32_t>& blocks) {
    for (int32_t b : blocks) {
        if (b < 0 || static_cast<size_t>(b) >= num_gqa_blocks_) {
            throw std::runtime_error("PagedBlockManager::pin_gqa_blocks: invalid block id");
        }
        const size_t idx = static_cast<size_t>(b);
        if (gqa_pin_counts_[idx] == 0 && gqa_in_active_[idx] == 0) {
            auto it = std::find(free_gqa_blocks_.begin(), free_gqa_blocks_.end(), b);
            if (it != free_gqa_blocks_.end()) {
                free_gqa_blocks_.erase(it);
            }
        }
        ++gqa_pin_counts_[idx];
    }
}

void PagedBlockManager::unpin_gqa_blocks(const std::vector<int32_t>& blocks) {
    for (int32_t b : blocks) {
        if (b < 0 || static_cast<size_t>(b) >= num_gqa_blocks_) {
            continue;
        }
        const size_t idx = static_cast<size_t>(b);
        if (gqa_pin_counts_[idx] > 0) {
            --gqa_pin_counts_[idx];
            if (gqa_pin_counts_[idx] == 0 && gqa_in_active_[idx] == 0) {
                free_gqa_blocks_.push_back(b);
            }
        }
    }
}

void PagedBlockManager::pin_la_slot(int32_t slot) {
    if (slot == ZERO_LA_SLOT) {
        return;
    }
    if (slot < 0 || static_cast<size_t>(slot) >= num_la_slots_) {
        throw std::runtime_error("PagedBlockManager::pin_la_slot: invalid LA slot");
    }
    ++la_pin_counts_[static_cast<size_t>(slot)];
}

void PagedBlockManager::unpin_la_slot(int32_t slot) {
    if (slot <= ZERO_LA_SLOT || static_cast<size_t>(slot) >= num_la_slots_) {
        return;
    }
    if (la_pin_counts_[static_cast<size_t>(slot)] > 0) {
        --la_pin_counts_[static_cast<size_t>(slot)];
    }
}

size_t PagedBlockManager::pinned_gqa_block_count() const {
    size_t count = 0;
    for (uint32_t c : gqa_pin_counts_) {
        if (c > 0) ++count;
    }
    return count;
}

size_t PagedBlockManager::pinned_la_slot_count() const {
    size_t count = 0;
    for (size_t s = 1; s < num_la_slots_; ++s) {
        if (la_pin_counts_[s] > 0) ++count;
    }
    return count;
}

size_t PagedBlockManager::unpinned_non_zero_la_slots() const {
    size_t count = 0;
    for (size_t s = 1; s < num_la_slots_; ++s) {
        if (la_pin_counts_[s] == 0) ++count;
    }
    return count;
}

size_t PagedBlockManager::free_la_write_slots() const {
    size_t count = 0;
    for (size_t s = 1; s < num_la_slots_; ++s) {
        if (la_pin_counts_[s] == 0 && static_cast<int32_t>(s) != current_la_slot_) {
            ++count;
        }
    }
    return count;
}

bool PagedBlockManager::is_gqa_block_only_pinned_once_and_inactive(int32_t block_id) const {
    if (block_id < 0 || static_cast<size_t>(block_id) >= num_gqa_blocks_) {
        return false;
    }
    const size_t idx = static_cast<size_t>(block_id);
    return gqa_pin_counts_[idx] == 1 && gqa_in_active_[idx] == 0;
}

bool PagedBlockManager::can_unpin_la_slot_to_free_write(int32_t slot) const {
    if (slot <= ZERO_LA_SLOT || static_cast<size_t>(slot) >= num_la_slots_) {
        return false;
    }
    return la_pin_counts_[static_cast<size_t>(slot)] == 1 && slot != current_la_slot_;
}

int32_t PagedBlockManager::pick_next_la_write_slot(int32_t forbidden_slot) {
    const size_t usable = num_la_slots_ - 1;  // Slots 1 .. num_la_slots - 1
    for (size_t attempt = 0; attempt < usable; ++attempt) {
        const int32_t candidate =
            static_cast<int32_t>(1 + ((la_write_cursor_++) % usable));
        if (candidate != current_la_slot_ && candidate != forbidden_slot &&
            candidate != ZERO_LA_SLOT &&
            la_pin_counts_[static_cast<size_t>(candidate)] == 0) {
            return candidate;
        }
    }
    throw std::runtime_error("PagedBlockManager: insufficient unpinned LA slots");
}

PagedBlockManager::LaStepPlan PagedBlockManager::prepare_la_step(bool capture_per_token) {
    LaStepPlan plan;
    plan.read_slot = current_la_slot_;
    plan.write_slot_0 = pick_next_la_write_slot(/*forbidden_slot=*/-1);
    if (capture_per_token) {
        plan.write_slot_1 = pick_next_la_write_slot(plan.write_slot_0);
        plan.cache_interval = 1;
        plan.block_indices = {plan.read_slot, plan.write_slot_0, plan.write_slot_1};
    } else {
        plan.write_slot_1 = -1;
        plan.cache_interval = 0;
        plan.block_indices = {plan.read_slot, plan.write_slot_0};
    }
    return plan;
}

void PagedBlockManager::commit_la_slot(int32_t slot) {
    if (slot < 0 || static_cast<size_t>(slot) >= num_la_slots_) {
        throw std::runtime_error("PagedBlockManager: invalid LA slot commit: " +
                                 std::to_string(slot));
    }
    current_la_slot_ = slot;
}

// ============================================================================
// PagedAttentionRuntime
// ============================================================================

void PagedAttentionRuntime::zero_la_pool_tensor(ov::Tensor& tensor,
                                                ov::element::Type elem_type,
                                                const ov::Shape& shape) {
    if (!use_remote_tensors_) {
        if (tensor.get_byte_size() > 0) {
            std::memset(tensor.data(), 0, tensor.get_byte_size());
        }
        return;
    }

    // RemoteTensor::data() is deleted; stage a host zero tensor and copy once at init.
    ov::Tensor host_zero(elem_type, shape);
    if (host_zero.get_byte_size() > 0) {
        std::memset(host_zero.data(), 0, host_zero.get_byte_size());
    }
    ov::RemoteTensor remote = tensor.as<ov::RemoteTensor>();
    remote.copy_from(host_zero);
}

void PagedAttentionRuntime::init(ov::CompiledModel& compiled,
                                 ov::InferRequest& req,
                                 const std::string& device,
                                 size_t num_gqa_blocks,
                                 size_t num_la_slots) {
    initialized_ = false;
    use_remote_tensors_ = is_gpu_device_name(device);
    block_size_ = use_remote_tensors_ ? PagedBlockManager::DEFAULT_BLOCK_SIZE : 32;
    bool block_size_from_rt_info = false;

    inputs_embeds_port_.reset();
    input_ids_port_.reset();
    pos_ids_port_.reset();
    pos_ids_rank_ = 2;
    pos_ids_first_dim_ = 4;
    ngram_port_.reset();
    ngram_input_rank_ = 4;

    max_context_len_port_.reset();
    max_ctx_is_scalar_ = true;
    past_lens_port_.reset();
    subsequence_begins_port_.reset();
    block_indices_begins_port_.reset();
    block_indices_port_.reset();

    has_la_inputs_ = false;
    la_block_indices_port_.reset();
    la_block_indices_begins_port_.reset();
    la_past_lens_port_.reset();
    la_cache_interval_port_.reset();

    pools_.clear();
    num_gqa_blocks_ = std::max<size_t>(1, num_gqa_blocks);
    num_la_slots_ = std::max<size_t>(4, num_la_slots);
    gqa_pool_count_ = 0;
    la_pool_count_ = 0;
    gqa_pool_bytes_ = 0;
    la_pool_bytes_ = 0;

    remote_ctx_ = ov::RemoteContext();
    if (use_remote_tensors_) {
        remote_ctx_ = compiled.get_context();
    }

    const auto& inputs = compiled.inputs();
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& inp = inputs[i];
        const std::string name = inp.get_any_name();
        const auto& pshape = inp.get_partial_shape();

        if (name == "inputs_embeds") {
            inputs_embeds_port_ = i;
        } else if (name == "input_ids") {
            input_ids_port_ = i;
        } else if (name == "position_ids") {
            pos_ids_port_ = i;
            if (pshape.rank().is_static()) {
                pos_ids_rank_ = pshape.size();
                if (pos_ids_rank_ >= 2 && pshape[0].is_static()) {
                    pos_ids_first_dim_ = static_cast<size_t>(pshape[0].get_length());
                } else {
                    pos_ids_first_dim_ = 1;
                }
            }
        } else if (name == "ngram_embeddings") {
            ngram_port_ = i;
            if (pshape.rank().is_static()) {
                ngram_input_rank_ = pshape.size();
            }
        } else if (name == "max_context_len") {
            max_context_len_port_ = i;
            max_ctx_is_scalar_ = (pshape.rank().is_static() && pshape.size() == 0);
        } else if (name == "past_lens") {
            past_lens_port_ = i;
        } else if (name == "subsequence_begins") {
            subsequence_begins_port_ = i;
        } else if (name == "block_indices_begins") {
            block_indices_begins_port_ = i;
        } else if (name == "block_indices") {
            block_indices_port_ = i;
        } else if (name == "la.block_indices") {
            la_block_indices_port_ = i;
        } else if (name == "la.block_indices_begins") {
            la_block_indices_begins_port_ = i;
        } else if (name == "la.past_lens") {
            la_past_lens_port_ = i;
        } else if (name == "la.cache_interval") {
            la_cache_interval_port_ = i;
        } else if (is_gqa_cache_port(name) || is_la_state_port(name)) {
            const bool is_la = is_la_state_port(name);
            const size_t slots = is_la ? num_la_slots : num_gqa_blocks;
            ov::element::Type et = inp.get_element_type();
            if (et.is_dynamic()) {
                et = ov::element::f16;
            }
            const ov::Shape concrete = resolve_pool_shape(pshape, slots, name);
            if (!is_la && !block_size_from_rt_info && starts_with(name, "key_cache.")) {
                const auto& rt_info = inp.get_rt_info();
                auto it = rt_info.find("paged_attention_block_size");
                if (it == rt_info.end() && inp.get_node() != nullptr) {
                    const auto& node_rt = inp.get_node()->get_rt_info();
                    auto nit = node_rt.find("paged_attention_block_size");
                    if (nit != node_rt.end()) {
                        block_size_ = nit->second.as<size_t>();
                        block_size_from_rt_info = true;
                    }
                } else if (it != rt_info.end()) {
                    block_size_ = it->second.as<size_t>();
                    block_size_from_rt_info = true;
                }
            }

            PoolBinding binding;
            binding.port_index = i;
            binding.name = name;
            binding.is_la_pool = is_la;
            binding.element_type = et;
            binding.shape = concrete;
            if (use_remote_tensors_) {
                binding.tensor = remote_ctx_.create_tensor(et, concrete);
            } else {
                binding.tensor = ov::Tensor(et, concrete);
            }

            if (is_la) {
                zero_la_pool_tensor(binding.tensor, et, concrete);
                ++la_pool_count_;
                la_pool_bytes_ += binding.tensor.get_byte_size();
            } else {
                ++gqa_pool_count_;
                gqa_pool_bytes_ += binding.tensor.get_byte_size();
            }

            req.set_input_tensor(i, binding.tensor);
            pools_.push_back(std::move(binding));
        } else {
            bind_optional_aux_input(req, i, name, inp);
        }
    }

    if (!max_context_len_port_.has_value() || !past_lens_port_.has_value() ||
        !subsequence_begins_port_.has_value() || !block_indices_begins_port_.has_value() ||
        !block_indices_port_.has_value()) {
        throw std::runtime_error(
            "PagedAttentionRuntime::init: missing required PagedAttention metadata ports");
    }

    has_la_inputs_ = la_block_indices_port_.has_value() &&
                     la_block_indices_begins_port_.has_value() &&
                     la_past_lens_port_.has_value() &&
                     la_cache_interval_port_.has_value();

    initialized_ = true;
}

void PagedAttentionRuntime::grow_gqa_pools(ov::InferRequest& req,
                                           size_t new_num_gqa_blocks,
                                           bool preserve_existing) {
    if (!initialized_) {
        throw std::runtime_error("PagedAttentionRuntime::grow_gqa_pools: not initialized");
    }
    if (new_num_gqa_blocks <= num_gqa_blocks_) {
        return;
    }

    const size_t old_num = num_gqa_blocks_;

    auto reallocate_gqa_pool = [&](PoolBinding& binding, size_t target_blocks, bool preserve) {
        ov::Shape new_shape = binding.shape;
        new_shape[0] = target_blocks;
        const size_t old_blocks = binding.shape[0];
        const size_t copy_blocks = std::min(old_blocks, target_blocks);

        if (!use_remote_tensors_) {
            ov::Tensor new_tensor(binding.element_type, new_shape);
            if (preserve && copy_blocks > 0 && binding.tensor.get_byte_size() > 0 &&
                old_blocks > 0) {
                const size_t bytes_per_block = binding.tensor.get_byte_size() / old_blocks;
                std::memcpy(new_tensor.data(), binding.tensor.data(),
                            bytes_per_block * copy_blocks);
            }
            req.set_input_tensor(binding.port_index, new_tensor);
            binding.tensor = std::move(new_tensor);
            binding.shape = std::move(new_shape);
            return;
        }

        if (!preserve || copy_blocks == 0 || binding.tensor.get_byte_size() == 0) {
            ov::RemoteTensor new_remote =
                remote_ctx_.create_tensor(binding.element_type, new_shape);
            req.set_input_tensor(binding.port_index, new_remote);
            binding.tensor = std::move(new_remote);
            binding.shape = std::move(new_shape);
        } else if (target_blocks > old_blocks) {
            ov::Tensor host_new(binding.element_type, new_shape);
            ov::Tensor host_old_view(binding.element_type, binding.shape, host_new.data());
            binding.tensor.as<ov::RemoteTensor>().copy_to(host_old_view);
            ov::RemoteTensor new_remote =
                remote_ctx_.create_tensor(binding.element_type, new_shape);
            new_remote.copy_from(host_new);
            req.set_input_tensor(binding.port_index, new_remote);
            binding.tensor = std::move(new_remote);
            binding.shape = std::move(new_shape);
        } else {
            ov::Tensor host_old(binding.element_type, binding.shape);
            binding.tensor.as<ov::RemoteTensor>().copy_to(host_old);
            ov::Tensor host_new_view(binding.element_type, new_shape, host_old.data());
            ov::RemoteTensor new_remote =
                remote_ctx_.create_tensor(binding.element_type, new_shape);
            new_remote.copy_from(host_new_view);
            req.set_input_tensor(binding.port_index, new_remote);
            binding.tensor = std::move(new_remote);
            binding.shape = std::move(new_shape);
        }
    };

    std::vector<size_t> migrated;
    migrated.reserve(gqa_pool_count_);
    try {
        for (size_t idx = 0; idx < pools_.size(); ++idx) {
            if (pools_[idx].is_la_pool) {
                continue;
            }
            reallocate_gqa_pool(pools_[idx], new_num_gqa_blocks, preserve_existing);
            migrated.push_back(idx);
        }
    } catch (...) {
        for (size_t idx : migrated) {
            try {
                reallocate_gqa_pool(pools_[idx], old_num, preserve_existing);
            } catch (...) {
            }
        }
        gqa_pool_bytes_ = 0;
        for (const auto& b : pools_) {
            if (!b.is_la_pool) {
                gqa_pool_bytes_ += b.tensor.get_byte_size();
            }
        }
        throw;
    }

    num_gqa_blocks_ = new_num_gqa_blocks;
    gqa_pool_bytes_ = 0;
    for (const auto& b : pools_) {
        if (!b.is_la_pool) {
            gqa_pool_bytes_ += b.tensor.get_byte_size();
        }
    }
}

void PagedAttentionRuntime::bind_step_metadata(ov::InferRequest& req,
                                               size_t seq_len,
                                               size_t past_len,
                                               const std::vector<int32_t>& gqa_blocks,
                                               const PagedBlockManager::LaStepPlan* la_plan) const {
    if (!initialized_) {
        throw std::runtime_error("PagedAttentionRuntime::bind_step_metadata: not initialized");
    }

    {
        const ov::Shape max_ctx_shape = max_ctx_is_scalar_ ? ov::Shape{} : ov::Shape{1};
        ov::Tensor t(ov::element::i32, max_ctx_shape);
        *t.data<int32_t>() = static_cast<int32_t>(past_len + seq_len);
        req.set_input_tensor(*max_context_len_port_, t);
    }

    {
        ov::Tensor t(ov::element::i32, {1});
        *t.data<int32_t>() = static_cast<int32_t>(past_len);
        req.set_input_tensor(*past_lens_port_, t);
    }

    {
        ov::Tensor t(ov::element::i32, {2});
        int32_t* p = t.data<int32_t>();
        p[0] = 0;
        p[1] = static_cast<int32_t>(seq_len);
        req.set_input_tensor(*subsequence_begins_port_, t);
    }

    {
        ov::Tensor t(ov::element::i32, {2});
        int32_t* p = t.data<int32_t>();
        p[0] = 0;
        p[1] = static_cast<int32_t>(gqa_blocks.size());
        req.set_input_tensor(*block_indices_begins_port_, t);
    }

    {
        ov::Tensor t(ov::element::i32, {gqa_blocks.size()});
        if (!gqa_blocks.empty()) {
            std::memcpy(t.data<int32_t>(), gqa_blocks.data(),
                        gqa_blocks.size() * sizeof(int32_t));
        }
        req.set_input_tensor(*block_indices_port_, t);
    }

    if (has_la_inputs_) {
        if (la_plan == nullptr) {
            throw std::runtime_error(
                "PagedAttentionRuntime::bind_step_metadata: model has la.* ports but la_plan is null");
        }
        {
            ov::Tensor t(ov::element::i32, {la_plan->block_indices.size()});
            std::memcpy(t.data<int32_t>(), la_plan->block_indices.data(),
                        la_plan->block_indices.size() * sizeof(int32_t));
            req.set_input_tensor(*la_block_indices_port_, t);
        }
        {
            ov::Tensor t(ov::element::i32, {2});
            int32_t* p = t.data<int32_t>();
            p[0] = 0;
            p[1] = static_cast<int32_t>(la_plan->block_indices.size());
            req.set_input_tensor(*la_block_indices_begins_port_, t);
        }
        {
            ov::Tensor t(ov::element::i32, {1});
            *t.data<int32_t>() = static_cast<int32_t>(past_len);
            req.set_input_tensor(*la_past_lens_port_, t);
        }
        {
            ov::Tensor t(ov::element::i32, {1});
            *t.data<int32_t>() = la_plan->cache_interval;
            req.set_input_tensor(*la_cache_interval_port_, t);
        }
    }
}

// ============================================================================
// PagedPrefixCache
// ============================================================================

void PagedPrefixCache::configure(size_t max_cache_mb,
                                 size_t min_prefix_tokens,
                                 size_t bytes_per_gqa_block,
                                 size_t bytes_per_la_slot) {
    max_bytes_ = max_cache_mb * 1024ULL * 1024ULL;
    min_prefix_tokens_ = min_prefix_tokens;
    bytes_per_gqa_block_ = bytes_per_gqa_block;
    bytes_per_la_slot_ = bytes_per_la_slot;
}

uint64_t PagedPrefixCache::hash_tokens(const int64_t* tokens, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        const uint64_t v = static_cast<uint64_t>(tokens[i]);
        for (int b = 0; b < 8; ++b) {
            h ^= (v >> (b * 8)) & 0xFFULL;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

size_t PagedPrefixCache::current_bytes(const PagedBlockManager& mgr) const {
    return mgr.pinned_gqa_block_count() * bytes_per_gqa_block_ +
           mgr.pinned_la_slot_count() * bytes_per_la_slot_ +
           total_mtp_bytes_;
}

void PagedPrefixCache::erase_at(size_t idx, PagedBlockManager& mgr) {
    mgr.unpin_gqa_blocks(entries_[idx].gqa_blocks);
    mgr.unpin_la_slot(entries_[idx].la_slot);
    if (total_mtp_bytes_ >= entries_[idx].mtp_bytes) {
        total_mtp_bytes_ -= entries_[idx].mtp_bytes;
    } else {
        total_mtp_bytes_ = 0;
    }
    entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(idx));
}

const PagedPrefixEntry* PagedPrefixCache::find_longest_match(
    const std::vector<int64_t>& prompt_tokens) {
    if (max_bytes_ == 0 || prompt_tokens.size() <= min_prefix_tokens_) {
        ++misses_;
        return nullptr;
    }

    size_t best_idx = entries_.size();
    size_t best_len = 0;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const PagedPrefixEntry& e = entries_[i];
        const size_t n = e.token_ids.size();
        if (n >= prompt_tokens.size() || n <= best_len) {
            continue;
        }
        if (std::equal(e.token_ids.begin(), e.token_ids.end(), prompt_tokens.begin())) {
            best_len = n;
            best_idx = i;
        }
    }

    if (best_idx < entries_.size()) {
        entries_[best_idx].last_used_tick = ++tick_;
        ++hits_;
        return &entries_[best_idx];
    }

    ++misses_;
    return nullptr;
}

bool PagedPrefixCache::insert(PagedPrefixEntry entry, PagedBlockManager& mgr) {
    if (max_bytes_ == 0 || entry.token_ids.size() < min_prefix_tokens_) {
        return false;
    }
    if (entry.la_slot > PagedBlockManager::ZERO_LA_SLOT && mgr.num_la_slots() < 5) {
        return false;
    }

    entry.prefix_hash = hash_tokens(entry.token_ids.data(), entry.token_ids.size());
    entry.last_used_tick = ++tick_;

    for (size_t i = entries_.size(); i > 0; --i) {
        const size_t idx = i - 1;
        const bool same_exact =
            (entries_[idx].prefix_hash == entry.prefix_hash &&
             entries_[idx].token_ids == entry.token_ids);
        const bool same_tier2_session =
            (!entry.is_tier1_static && entry.tier1_group_hash != 0 &&
             !entries_[idx].is_tier1_static &&
             entries_[idx].tier1_group_hash == entry.tier1_group_hash);
        if (same_exact || same_tier2_session) {
            erase_at(idx, mgr);
        }
    }

    mgr.pin_gqa_blocks(entry.gqa_blocks);
    if (entry.la_slot > PagedBlockManager::ZERO_LA_SLOT) {
        mgr.pin_la_slot(entry.la_slot);
    }
    total_mtp_bytes_ += entry.mtp_bytes;
    const uint64_t new_tick = entry.last_used_tick;
    entries_.push_back(std::move(entry));

    auto need_evict = [&]() -> bool {
        if (current_bytes(mgr) > max_bytes_) {
            return true;
        }
        if (mgr.num_la_slots() >= 5 && mgr.unpinned_non_zero_la_slots() < 3) {
            return true;
        }
        return false;
    };

    while (need_evict() && entries_.size() > 1) {
        size_t victim = entries_.size();
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].last_used_tick == new_tick) {
                continue;
            }
            if (victim == entries_.size()) {
                victim = i;
            } else {
                const bool cand_t1 = entries_[i].is_tier1_static;
                const bool vic_t1 = entries_[victim].is_tier1_static;
                if (cand_t1 != vic_t1) {
                    if (!cand_t1) {
                        victim = i;
                    }
                } else if (entries_[i].last_used_tick < entries_[victim].last_used_tick) {
                    victim = i;
                }
            }
        }
        if (victim == entries_.size()) {
            break;
        }
        erase_at(victim, mgr);
    }

    if (need_evict() && !entries_.empty()) {
        erase_at(entries_.size() - 1, mgr);
        return false;
    }

    return true;
}

bool PagedPrefixCache::evict_lru_for_gqa(PagedBlockManager& mgr) {
    if (entries_.empty()) {
        return false;
    }

    size_t best_unique = entries_.size();
    size_t best_any = entries_.size();
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& e = entries_[i];
        bool frees_gqa = false;
        for (int32_t b : e.gqa_blocks) {
            if (mgr.is_gqa_block_only_pinned_once_and_inactive(b)) {
                frees_gqa = true;
                break;
            }
        }
        auto better = [&](size_t cur) -> bool {
            if (cur == entries_.size()) return true;
            if (e.is_tier1_static != entries_[cur].is_tier1_static) {
                return !e.is_tier1_static;
            }
            return e.last_used_tick < entries_[cur].last_used_tick;
        };
        if (frees_gqa && better(best_unique)) {
            best_unique = i;
        }
        if (better(best_any)) {
            best_any = i;
        }
    }

    const size_t victim = (best_unique < entries_.size()) ? best_unique : best_any;
    if (victim == entries_.size()) {
        return false;
    }
    erase_at(victim, mgr);
    return true;
}

bool PagedPrefixCache::evict_lru_for_la(PagedBlockManager& mgr) {
    if (entries_.empty()) {
        return false;
    }

    size_t best_free = entries_.size();
    size_t best_any = entries_.size();
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& e = entries_[i];
        if (e.la_slot <= PagedBlockManager::ZERO_LA_SLOT) {
            continue;
        }
        auto better = [&](size_t cur) -> bool {
            if (cur == entries_.size()) return true;
            if (e.is_tier1_static != entries_[cur].is_tier1_static) {
                return !e.is_tier1_static;
            }
            return e.last_used_tick < entries_[cur].last_used_tick;
        };
        if (mgr.can_unpin_la_slot_to_free_write(e.la_slot) && better(best_free)) {
            best_free = i;
        }
        if (e.la_slot != mgr.current_la_slot() && better(best_any)) {
            best_any = i;
        }
    }

    const size_t victim = (best_free < entries_.size()) ? best_free : best_any;
    if (victim == entries_.size()) {
        return false;
    }
    erase_at(victim, mgr);
    return true;
}

void PagedPrefixCache::clear(PagedBlockManager& mgr) {
    for (size_t i = entries_.size(); i > 0; --i) {
        erase_at(i - 1, mgr);
    }
}

// ============================================================================
// Offline Self-Test
// ============================================================================

namespace {

std::shared_ptr<ov::Model> build_synthetic_sdpa_model(size_t num_heads,
                                                      size_t head_dim) {
    // Build a minimal CausalLM-shaped stateful SDPA model that
    // ov::pass::SDPAToPagedAttention transforms into PagedAttention inputs/caches.
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(
        ov::element::i64, ov::PartialShape{-1, -1});
    input_ids->set_friendly_name("input_ids");
    input_ids->get_output_tensor(0).set_names({"input_ids"});

    auto attention_mask = std::make_shared<ov::op::v0::Parameter>(
        ov::element::i64, ov::PartialShape{-1, -1});
    attention_mask->set_friendly_name("attention_mask");
    attention_mask->get_output_tensor(0).set_names({"attention_mask"});

    auto position_ids = std::make_shared<ov::op::v0::Parameter>(
        ov::element::i64, ov::PartialShape{-1, -1});
    position_ids->set_friendly_name("position_ids");
    position_ids->get_output_tensor(0).set_names({"position_ids"});

    auto beam_idx = std::make_shared<ov::op::v0::Parameter>(
        ov::element::i32, ov::PartialShape{-1});
    beam_idx->set_friendly_name("beam_idx");
    beam_idx->get_output_tensor(0).set_names({"beam_idx"});

    const size_t hidden = num_heads * head_dim;
    std::vector<float> emb_table(64 * hidden, 0.0f);
    for (size_t v = 0; v < 64; ++v) {
        for (size_t d = 0; d < hidden; ++d) {
            emb_table[v * hidden + d] =
                0.05f * static_cast<float>((v * 13 + d * 7) % 19) - 0.45f;
        }
    }
    auto emb_const = ov::op::v0::Constant::create(
        ov::element::f32, ov::Shape{64, hidden}, emb_table);
    auto gather_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto embeds = std::make_shared<ov::op::v8::Gather>(emb_const, input_ids, gather_axis);

    std::vector<float> w_eye(hidden * hidden, 0.0f);
    for (size_t i = 0; i < hidden; ++i) {
        w_eye[i * hidden + i] = 0.25f;
    }
    auto wq = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{hidden, hidden}, w_eye);
    auto wk = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{hidden, hidden}, w_eye);
    auto wv = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{hidden, hidden}, w_eye);

    auto q_proj = std::make_shared<ov::op::v0::MatMul>(embeds, wq);
    auto k_proj = std::make_shared<ov::op::v0::MatMul>(embeds, wk);
    auto v_proj = std::make_shared<ov::op::v0::MatMul>(embeds, wv);

    auto reshape_heads = [&](const ov::Output<ov::Node>& x) {
        auto shape_const = ov::op::v0::Constant::create(
            ov::element::i64, ov::Shape{4},
            std::vector<int64_t>{0, 0, static_cast<int64_t>(num_heads),
                                 static_cast<int64_t>(head_dim)});
        auto reshaped = std::make_shared<ov::op::v1::Reshape>(x, shape_const, true);
        auto perm = ov::op::v0::Constant::create(
            ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 2, 1, 3});
        return std::make_shared<ov::op::v1::Transpose>(reshaped, perm);
    };

    auto q = reshape_heads(q_proj);
    auto k = reshape_heads(k_proj);
    auto v = reshape_heads(v_proj);

    auto batch_dim = std::make_shared<ov::op::v8::Gather>(
        std::make_shared<ov::op::v3::ShapeOf>(input_ids, ov::element::i64),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
    auto rest_dims = ov::op::v0::Constant::create(
        ov::element::i64, ov::Shape{3},
        std::vector<int64_t>{static_cast<int64_t>(num_heads), 0, static_cast<int64_t>(head_dim)});
    auto init_shape = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{batch_dim, rest_dims}, 0);
    auto zero_scalar = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0f});
    auto init_k = std::make_shared<ov::op::v3::Broadcast>(zero_scalar, init_shape);
    auto init_v = std::make_shared<ov::op::v3::Broadcast>(zero_scalar, init_shape);

    ov::op::util::VariableInfo k_var_info{
        ov::PartialShape{-1, static_cast<int64_t>(num_heads), -1, static_cast<int64_t>(head_dim)},
        ov::element::f32,
        "past_key.0"};
    ov::op::util::VariableInfo v_var_info{
        ov::PartialShape{-1, static_cast<int64_t>(num_heads), -1, static_cast<int64_t>(head_dim)},
        ov::element::f32,
        "past_value.0"};
    auto k_var = std::make_shared<ov::op::util::Variable>(k_var_info);
    auto v_var = std::make_shared<ov::op::util::Variable>(v_var_info);

    auto past_k = std::make_shared<ov::op::v6::ReadValue>(init_k, k_var);
    auto past_v = std::make_shared<ov::op::v6::ReadValue>(init_v, v_var);

    auto beam_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto gathered_k = std::make_shared<ov::op::v8::Gather>(past_k, beam_idx, beam_axis);
    auto gathered_v = std::make_shared<ov::op::v8::Gather>(past_v, beam_idx, beam_axis);

    auto full_k = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{gathered_k, k}, 2);
    auto full_v = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{gathered_v, v}, 2);

    auto assign_k = std::make_shared<ov::op::v6::Assign>(full_k, k_var);
    auto assign_v = std::make_shared<ov::op::v6::Assign>(full_v, v_var);

    auto attn_mask = ov::op::v0::Constant::create(
        ov::element::f32, ov::Shape{1, 1, 1, 1}, {0.0f});
    auto scale = ov::op::v0::Constant::create(
        ov::element::f32, ov::Shape{}, {1.0f / std::sqrt(static_cast<float>(head_dim))});
    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(
        q, full_k, full_v, attn_mask, scale, /*causal=*/false);

    auto inv_perm = ov::op::v0::Constant::create(
        ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 2, 1, 3});
    auto sdpa_t = std::make_shared<ov::op::v1::Transpose>(sdpa, inv_perm);
    auto flat_shape = ov::op::v0::Constant::create(
        ov::element::i64, ov::Shape{3},
        std::vector<int64_t>{0, 0, static_cast<int64_t>(hidden)});
    auto hidden_out = std::make_shared<ov::op::v1::Reshape>(sdpa_t, flat_shape, true);

    std::vector<float> lm_w_data(hidden * 64, 0.0f);
    for (size_t i = 0; i < hidden; ++i) {
        lm_w_data[i * 64 + (i % 64)] = 0.5f;
    }
    auto lm_w = ov::op::v0::Constant::create(
        ov::element::f32, ov::Shape{hidden, 64}, lm_w_data);
    auto logits = std::make_shared<ov::op::v0::MatMul>(hidden_out, lm_w);
    auto res = std::make_shared<ov::op::v0::Result>(logits);
    res->set_friendly_name("logits");
    res->get_output_tensor(0).set_names({"logits"});

    return std::make_shared<ov::Model>(
        ov::ResultVector{res},
        ov::SinkVector{assign_k, assign_v},
        ov::ParameterVector{input_ids, attention_mask, position_ids, beam_idx});
}

}  // namespace

int run_paged_attention_self_test() {
    auto check = [](bool cond, const char* msg) {
        if (!cond) {
            std::cerr << "[PagedAttention Self-Test] FAIL: " << msg << "\n";
            return false;
        }
        std::cout << "[PagedAttention Self-Test] PASS: " << msg << "\n";
        return true;
    };

    // 1. PagedBlockManager GQA boundary + O(1) rollback
    {
        PagedBlockManager mgr(/*num_gqa_blocks=*/4, /*num_la_slots=*/8, /*block_size=*/16);
        if (!check(mgr.free_gqa_block_count() == 4 && mgr.max_tokens() == 64,
                   "initial GQA free pool size and max_tokens")) {
            return 1;
        }
        if (!check(mgr.ensure_gqa_blocks_for(16) && mgr.active_gqa_blocks().size() == 1,
                   "16 tokens consume exactly 1 GQA block")) {
            return 1;
        }
        if (!check(mgr.ensure_gqa_blocks_for(17) && mgr.active_gqa_blocks().size() == 2,
                   "crossing block boundary allocates block 2")) {
            return 1;
        }
        mgr.commit_gqa_len(16);
        // Simulate speculative step at P=16 with q_len=2 reaching 18 tokens (2 blocks)
        // followed by reject rolling back to P=16 (1 block)
        mgr.rollback_gqa_to(16);
        if (!check(mgr.active_gqa_blocks().size() == 1 && mgr.free_gqa_block_count() == 3 &&
                       mgr.gqa_past_len() == 16,
                   "rollback across block boundary frees trailing GQA block in O(1)")) {
            return 1;
        }
        if (!check(!mgr.ensure_gqa_blocks_for(65),
                   "OOM returns false when exceeding pool capacity")) {
            return 1;
        }
        mgr.reset();
        if (!check(mgr.active_gqa_blocks().empty() && mgr.free_gqa_block_count() == 4 &&
                       mgr.current_la_slot() == PagedBlockManager::ZERO_LA_SLOT,
                   "reset restores all GQA blocks and ZERO_LA_SLOT")) {
            return 1;
        }
    }

    // 2. PagedBlockManager LA ring invariants over 64 accept/reject steps
    {
        PagedBlockManager mgr(/*num_gqa_blocks=*/8, /*num_la_slots=*/8, /*block_size=*/16);
        auto prefill_plan = mgr.prepare_la_step(/*capture_per_token=*/false);
        if (!check(prefill_plan.read_slot == 0 && prefill_plan.write_slot_0 != 0 &&
                       prefill_plan.cache_interval == 0 &&
                       prefill_plan.block_indices.size() == 2,
                   "prefill LA plan reads ZERO_LA_SLOT with cache_interval=0")) {
            return 1;
        }
        mgr.commit_la_slot(prefill_plan.write_slot_0);

        for (int step = 0; step < 64; ++step) {
            auto spec = mgr.prepare_la_step(/*capture_per_token=*/true);
            std::unordered_set<int32_t> uniq(spec.block_indices.begin(),
                                             spec.block_indices.end());
            if (spec.block_indices.size() != 3 || uniq.size() != 3 ||
                spec.write_slot_0 == 0 || spec.write_slot_1 == 0 ||
                spec.cache_interval != 1) {
                std::cerr << "[PagedAttention Self-Test] FAIL: disjoint LA invariant violated\n";
                return 1;
            }
            const bool accept = (step % 2 == 0);
            mgr.commit_la_slot(accept ? spec.write_slot_1 : spec.write_slot_0);
        }
        if (!check(mgr.current_la_slot() != 0,
                   "64 speculative LA ring steps maintain non-zero disjoint slots")) {
            return 1;
        }
    }

    // 3. Synthetic SDPAToPagedAttention IR transformation + CPU execution test
    try {
        auto model = build_synthetic_sdpa_model(/*num_heads=*/2, /*head_dim=*/16);
        ov::pass::Manager mgr;
        mgr.register_pass<ov::pass::SDPAToPagedAttention>();
        mgr.run_passes(model);

        if (!check(model->get_sinks().empty(),
                   "SDPAToPagedAttention removes all VariableState sinks")) {
            return 1;
        }

        ov::Core core;
        auto compiled = core.compile_model(model, "CPU");
        auto req = compiled.create_infer_request();

        PagedAttentionRuntime rt;
        rt.init(compiled, req, "CPU", /*num_gqa_blocks=*/16, /*num_la_slots=*/8);
        if (!check(rt.initialized() && rt.gqa_pool_count() >= 2 && !rt.use_remote_tensors(),
                   "PagedAttentionRuntime discovers and binds CPU KV cache pools")) {
            return 1;
        }

        auto bind_pos = [&](size_t start_pos, size_t seq_len) {
            if (!rt.has_pos_ids()) {
                return;
            }
            const ov::Shape pos_shape =
                (rt.pos_ids_rank() >= 2) ? ov::Shape{rt.pos_ids_first_dim(), seq_len}
                                         : ov::Shape{seq_len};
            ov::Tensor pos(ov::element::i64, pos_shape);
            int64_t* p = pos.data<int64_t>();
            const size_t planes = (pos_shape.size() >= 2) ? pos_shape[0] : 1;
            for (size_t pl = 0; pl < planes; ++pl) {
                for (size_t i = 0; i < seq_len; ++i) {
                    p[pl * seq_len + i] = static_cast<int64_t>(start_pos + i);
                }
            }
            req.set_input_tensor(rt.pos_ids_port(), pos);
        };

        PagedBlockManager block_mgr(16, 8, rt.block_size());
        std::cout << "[PagedAttention Self-Test] detected block_size=" << rt.block_size()
                  << "\n";
        // Prefill 4 tokens
        const size_t pp = 4;
        if (!check(block_mgr.ensure_gqa_blocks_for(pp), "alloc blocks for synthetic prefill")) {
            return 1;
        }
        {
            ov::Tensor ids(ov::element::i64, {pp});
            int64_t* id_ptr = ids.data<int64_t>();
            for (size_t i = 0; i < pp; ++i) id_ptr[i] = static_cast<int64_t>(i + 1);
            req.set_input_tensor(rt.input_ids_port(), ids);
            bind_pos(0, pp);
            rt.bind_step_metadata(req, pp, 0, block_mgr.active_gqa_blocks(), nullptr);
            req.infer();
            block_mgr.commit_gqa_len(pp);
        }

        // Speculative verify 2 tokens then rollback to P + 1
        const size_t p_before = block_mgr.gqa_past_len();
        if (!check(block_mgr.ensure_gqa_blocks_for(p_before + 2), "alloc blocks for verify")) {
            return 1;
        }
        {
            ov::Tensor ids(ov::element::i64, {2});
            ids.data<int64_t>()[0] = 7;
            ids.data<int64_t>()[1] = 8;
            req.set_input_tensor(rt.input_ids_port(), ids);
            bind_pos(p_before, 2);
            rt.bind_step_metadata(req, 2, p_before, block_mgr.active_gqa_blocks(), nullptr);
            req.infer();
            block_mgr.rollback_gqa_to(p_before + 1);
        }

        auto logits = req.get_output_tensor(0);
        const auto& lsh = logits.get_shape();
        const bool logits_ok =
            ((lsh.size() == 2 && lsh[0] == 2 && lsh[1] == 64) ||
             (lsh.size() == 3 && lsh[0] == 1 && lsh[1] == 2 && lsh[2] == 64) ||
             (lsh.size() == 3 && lsh[0] == 2 && lsh[1] == 1 && lsh[2] == 64));
        if (!logits_ok) {
            std::cerr << "[PagedAttention Self-Test] unexpected logits shape: " << lsh << "\n";
        }
        bool slice_ok = logits_ok;
        if (slice_ok) {
            const float* lp = logits.data<const float>();
            bool diff = false;
            for (size_t k = 0; k < 64; ++k) {
                const float v0 = lp[k];
                const float v1 = lp[64 + k];
                if (!std::isfinite(v0) || !std::isfinite(v1)) {
                    slice_ok = false;
                    break;
                }
                if (std::fabs(v0 - v1) > 1e-6f) {
                    diff = true;
                }
            }
            slice_ok = slice_ok && diff;
        }
        if (!check(logits_ok && slice_ok && block_mgr.gqa_past_len() == 5,
                   "PagedAttention CPU prefill + verify + rollback produces valid logits")) {
            return 1;
        }

        // 4. PagedPrefixCache + PagedBlockManager ref-counting & eviction checks
        {
            PagedBlockManager pm(/*num_gqa_blocks=*/4, /*num_la_slots=*/8, /*block_size=*/16);
            PagedPrefixCache pcache;
            // Suppose 1 MiB per GQA block, 1 MiB per LA slot; 8 MiB budget.
            const size_t mb = 1024ULL * 1024ULL;
            pcache.configure(/*max_cache_mb=*/8, /*min_prefix_tokens=*/16, mb, mb);

            PagedPrefixEntry t1;
            t1.token_ids.resize(16);
            std::iota(t1.token_ids.begin(), t1.token_ids.end(), 100);
            t1.gqa_blocks = {0};
            t1.la_slot = 1;
            t1.is_tier1_static = true;
            t1.tier1_group_hash = 42;
            if (!check(pcache.insert(t1, pm) && pm.pinned_gqa_block_count() == 1 &&
                           pm.pinned_la_slot_count() == 1 && pm.free_gqa_block_count() == 3,
                       "PagedPrefixCache pins Tier 1 GQA block and LA slot")) {
                return 1;
            }

            PagedPrefixEntry t2;
            t2.token_ids.resize(32);
            std::iota(t2.token_ids.begin(), t2.token_ids.begin() + 16, 100);
            std::iota(t2.token_ids.begin() + 16, t2.token_ids.end(), 200);
            t2.gqa_blocks = {0, 1};  // shares block 0 with t1!
            t2.la_slot = 2;
            t2.is_tier1_static = false;
            t2.tier1_group_hash = 42;
            if (!check(pcache.insert(t2, pm) && pm.pinned_gqa_block_count() == 2 &&
                           pm.pinned_la_slot_count() == 2 && pm.free_gqa_block_count() == 2,
                       "PagedPrefixCache shares Tier 1 block 0 without double counting")) {
                return 1;
            }

            pm.reset();
            if (!check(pm.free_gqa_block_count() == 2 && pm.pinned_gqa_block_count() == 2,
                       "PagedBlockManager::reset preserves pinned cache blocks")) {
                return 1;
            }

            auto la_spec = pm.prepare_la_step(/*capture_per_token=*/true);
            if (!check(la_spec.write_slot_0 > 0 && la_spec.write_slot_1 > 0 &&
                           la_spec.write_slot_0 != 1 && la_spec.write_slot_0 != 2 &&
                           la_spec.write_slot_1 != 1 && la_spec.write_slot_1 != 2,
                       "prepare_la_step avoids pinned LA cache slots")) {
                return 1;
            }

            if (!check(pcache.evict_lru_for_gqa(pm) && pm.free_gqa_block_count() == 3 &&
                           pm.pinned_gqa_block_count() == 1,
                       "evict_lru_for_gqa evicts Tier 2 first and preserves Tier 1")) {
                return 1;
            }
            if (!check(pcache.evict_lru_for_la(pm) && pm.free_gqa_block_count() == 4 &&
                           pm.pinned_la_slot_count() == 0,
                       "evict_lru_for_la reclaims remaining pinned Tier 1 LA slot & block")) {
                return 1;
            }
        }

        // 5. End-to-end synthetic CPU SDPAToPagedAttention prefix cache parity test
        {
            PagedBlockManager pm(16, 8, rt.block_size());
            PagedPrefixCache pcache;
            pcache.configure(/*max_cache_mb=*/64, /*min_prefix_tokens=*/16, 1024, 1024);

            const size_t bsz = rt.block_size();  // 16
            std::vector<int64_t> full_prompt(bsz + 3);
            for (size_t i = 0; i < full_prompt.size(); ++i) {
                full_prompt[i] = static_cast<int64_t>(1 + (i % 50));
            }

            auto run_seq = [&](const std::vector<int64_t>& ids_vec, size_t past_len) {
                const size_t n = ids_vec.size();
                if (!pm.ensure_gqa_blocks_for(past_len + n)) {
                    throw std::runtime_error("CPU prefix parity OOM");
                }
                ov::Tensor ids(ov::element::i64, {n});
                std::memcpy(ids.data<int64_t>(), ids_vec.data(), n * sizeof(int64_t));
                req.set_input_tensor(rt.input_ids_port(), ids);
                bind_pos(past_len, n);
                rt.bind_step_metadata(req, n, past_len, pm.active_gqa_blocks(), nullptr);
                req.infer();
                pm.commit_gqa_len(past_len + n);
                auto l = req.get_output_tensor(0);
                std::vector<float> last_logits(64);
                const float* ptr = l.data<const float>() + (n - 1) * 64;
                std::memcpy(last_logits.data(), ptr, 64 * sizeof(float));
                return last_logits;
            };

            // Full baseline pass
            pm.reset();
            std::vector<float> baseline_logits = run_seq(full_prompt, 0);

            // Cache first block_size tokens [0..bsz-1]
            pm.reset();
            std::vector<int64_t> prefix(full_prompt.begin(),
                                        full_prompt.begin() + static_cast<std::ptrdiff_t>(bsz));
            (void)run_seq(prefix, 0);
            const int32_t cached_block0 = pm.active_gqa_blocks()[0];
            PagedPrefixEntry pe;
            pe.token_ids = prefix;
            pe.gqa_blocks = {cached_block0};
            pe.la_slot = PagedBlockManager::ZERO_LA_SLOT;
            pe.is_tier1_static = true;
            if (!check(pcache.insert(std::move(pe), pm),
                       "insert CPU PagedAttention prefix entry")) {
                return 1;
            }

            // Run unrelated prompt of same length to ensure cached block is not overwritten
            pm.reset();
            std::vector<int64_t> other(bsz, 42);
            (void)run_seq(other, 0);
            if (!check(!pm.active_gqa_blocks().empty() &&
                           pm.active_gqa_blocks()[0] != cached_block0,
                       "unrelated request allocates separate physical GQA block")) {
                return 1;
            }

            // Restore cached prefix and run 3-token delta
            const PagedPrefixEntry* hit = pcache.find_longest_match(full_prompt);
            if (!check(hit != nullptr && hit->token_ids.size() == bsz,
                       "find_longest_match returns cached PagedAttention prefix")) {
                return 1;
            }
            pm.restore_prefix(hit->gqa_blocks, hit->token_ids.size(), hit->la_slot);
            std::vector<int64_t> delta(full_prompt.begin() + static_cast<std::ptrdiff_t>(bsz),
                                       full_prompt.end());
            std::vector<float> cached_logits = run_seq(delta, bsz);

            float max_diff = 0.0f;
            for (size_t k = 0; k < 64; ++k) {
                max_diff = std::max(max_diff, std::fabs(baseline_logits[k] - cached_logits[k]));
            }
            if (!check(max_diff < 1e-5f,
                       "PagedAttention prefix cache restore + delta matches baseline logits")) {
                return 1;
            }
        }

        // 6. Atomic OOM, grow_gqa_blocks, and dynamic CPU pool growth parity tests
        {
            PagedBlockManager mgr(/*num_gqa_blocks=*/2, /*num_la_slots=*/8, /*block_size=*/16);
            if (!check(mgr.ensure_gqa_blocks_for(16) && mgr.active_gqa_blocks().size() == 1,
                       "alloc 1 block before atomic OOM check")) {
                return 1;
            }
            mgr.pin_gqa_blocks(mgr.active_gqa_blocks());
            const bool oom_ok = !mgr.ensure_gqa_blocks_for(48) &&
                                mgr.active_gqa_blocks().size() == 1 &&
                                mgr.free_gqa_block_count() == 1;
            if (!check(oom_ok, "ensure_gqa_blocks_for is atomic on OOM")) {
                return 1;
            }
            mgr.grow_gqa_blocks(4);
            if (!check(mgr.num_gqa_blocks() == 4 && mgr.free_gqa_block_count() == 3 &&
                           mgr.pinned_gqa_block_count() == 1 &&
                           mgr.ensure_gqa_blocks_for(48) && mgr.active_gqa_blocks().size() == 3,
                       "grow_gqa_blocks expands capacity and preserves active/pinned blocks")) {
                return 1;
            }
        }

        {
            const size_t bsz = rt.block_size();
            std::vector<int64_t> full_prompt(2 * bsz + 5);
            for (size_t i = 0; i < full_prompt.size(); ++i) {
                full_prompt[i] = static_cast<int64_t>(1 + ((i * 7 + 3) % 50));
            }

            auto bind_pos_for = [](ov::InferRequest& target_req,
                                   const PagedAttentionRuntime& target_rt,
                                   size_t start_pos,
                                   size_t seq_len) {
                if (!target_rt.has_pos_ids()) {
                    return;
                }
                const ov::Shape pos_shape =
                    (target_rt.pos_ids_rank() >= 2)
                        ? ov::Shape{target_rt.pos_ids_first_dim(), seq_len}
                        : ov::Shape{seq_len};
                ov::Tensor pos(ov::element::i64, pos_shape);
                int64_t* p = pos.data<int64_t>();
                const size_t planes = (pos_shape.size() >= 2) ? pos_shape[0] : 1;
                for (size_t pl = 0; pl < planes; ++pl) {
                    for (size_t i = 0; i < seq_len; ++i) {
                        p[pl * seq_len + i] = static_cast<int64_t>(start_pos + i);
                    }
                }
                target_req.set_input_tensor(target_rt.pos_ids_port(), pos);
            };

            auto run_seq_on = [&](ov::InferRequest& target_req,
                                  const PagedAttentionRuntime& target_rt,
                                  PagedBlockManager& target_pm,
                                  const std::vector<int64_t>& ids_vec,
                                  size_t past_len) {
                const size_t n = ids_vec.size();
                if (!target_pm.ensure_gqa_blocks_for(past_len + n)) {
                    throw std::runtime_error("CPU dynamic growth test OOM");
                }
                ov::Tensor ids(ov::element::i64, {n});
                std::memcpy(ids.data<int64_t>(), ids_vec.data(), n * sizeof(int64_t));
                target_req.set_input_tensor(target_rt.input_ids_port(), ids);
                bind_pos_for(target_req, target_rt, past_len, n);
                target_rt.bind_step_metadata(
                    target_req, n, past_len, target_pm.active_gqa_blocks(), nullptr);
                target_req.infer();
                target_pm.commit_gqa_len(past_len + n);
                auto l = target_req.get_output_tensor(0);
                std::vector<float> last_logits(64);
                const float* ptr = l.data<const float>() + (n - 1) * 64;
                std::memcpy(last_logits.data(), ptr, 64 * sizeof(float));
                return last_logits;
            };

            PagedBlockManager pm_base(16, 8, bsz);
            std::vector<float> baseline_logits = run_seq_on(req, rt, pm_base, full_prompt, 0);

            auto req_grow = compiled.create_infer_request();
            PagedAttentionRuntime rt_grow;
            rt_grow.init(compiled, req_grow, "CPU", /*num_gqa_blocks=*/1, /*num_la_slots=*/8);
            const size_t bpb = rt_grow.bytes_per_gqa_block();
            rt_grow.grow_gqa_pools(req_grow, 2, /*preserve_existing=*/false);
            if (!check(rt_grow.num_gqa_blocks() == 2 && rt_grow.bytes_per_gqa_block() == bpb,
                       "cold grow_gqa_pools expands pool without changing bytes_per_gqa_block")) {
                return 1;
            }

            PagedBlockManager pm_grow(2, 8, bsz);
            PagedPrefixCache pcache_grow;
            pcache_grow.configure(/*max_cache_mb=*/64, /*min_prefix_tokens=*/bsz, bpb, 1024);

            std::vector<int64_t> part1(full_prompt.begin(),
                                       full_prompt.begin() + static_cast<std::ptrdiff_t>(bsz));
            (void)run_seq_on(req_grow, rt_grow, pm_grow, part1, 0);
            PagedPrefixEntry pe;
            pe.token_ids = part1;
            pe.gqa_blocks = pm_grow.active_gqa_blocks();
            pe.la_slot = PagedBlockManager::ZERO_LA_SLOT;
            pe.is_tier1_static = true;
            if (!check(pcache_grow.insert(std::move(pe), pm_grow),
                       "insert pinned prefix before dynamic growth")) {
                return 1;
            }

            std::vector<int64_t> part2(full_prompt.begin() + static_cast<std::ptrdiff_t>(bsz),
                                       full_prompt.begin() + static_cast<std::ptrdiff_t>(2 * bsz));
            (void)run_seq_on(req_grow, rt_grow, pm_grow, part2, bsz);
            if (!check(!pm_grow.ensure_gqa_blocks_for(2 * bsz + 5),
                       "2-block pool saturates at 2 * bsz tokens before growth")) {
                return 1;
            }

            rt_grow.grow_gqa_pools(req_grow, 4, /*preserve_existing=*/true);
            pm_grow.grow_gqa_blocks(4);

            std::vector<int64_t> part3(
                full_prompt.begin() + static_cast<std::ptrdiff_t>(2 * bsz), full_prompt.end());
            std::vector<float> grown_logits =
                run_seq_on(req_grow, rt_grow, pm_grow, part3, 2 * bsz);
            float max_diff_live = 0.0f;
            for (size_t k = 0; k < 64; ++k) {
                max_diff_live =
                    std::max(max_diff_live, std::fabs(baseline_logits[k] - grown_logits[k]));
            }
            if (!check(max_diff_live < 1e-5f,
                       "live mid-sequence grow_gqa_pools matches baseline logits")) {
                return 1;
            }

            const PagedPrefixEntry* hit = pcache_grow.find_longest_match(full_prompt);
            if (!check(hit != nullptr && hit->token_ids.size() == bsz,
                       "pinned prefix survives dynamic GQA pool growth")) {
                return 1;
            }
            pm_grow.restore_prefix(hit->gqa_blocks, hit->token_ids.size(), hit->la_slot);
            std::vector<int64_t> tail(full_prompt.begin() + static_cast<std::ptrdiff_t>(bsz),
                                      full_prompt.end());
            std::vector<float> restored_logits =
                run_seq_on(req_grow, rt_grow, pm_grow, tail, bsz);
            float max_diff_restore = 0.0f;
            for (size_t k = 0; k < 64; ++k) {
                max_diff_restore =
                    std::max(max_diff_restore, std::fabs(baseline_logits[k] - restored_logits[k]));
            }
            if (!check(max_diff_restore < 1e-5f,
                       "post-growth pinned prefix restore + delta matches baseline logits")) {
                return 1;
            }
        }

        // 7. Post-SDPAToPagedAttention lm_head tail slicing & chunked prefill parity
        {
            auto model_sliced = build_synthetic_sdpa_model(/*num_heads=*/2, /*head_dim=*/16);
            ov::pass::Manager pa_mgr;
            pa_mgr.register_pass<ov::pass::SDPAToPagedAttention>();
            pa_mgr.run_passes(model_sliced);
            if (!check(model_sliced->get_sinks().empty() &&
                           qwen4::slice_llm_lm_head_in_memory(model_sliced, /*max_tail_tokens=*/2),
                       "slice_llm_lm_head_in_memory succeeds after SDPAToPagedAttention")) {
                return 1;
            }

            auto compiled_sliced = core.compile_model(model_sliced, "CPU");
            auto req_sliced = compiled_sliced.create_infer_request();
            PagedAttentionRuntime rt_sliced;
            rt_sliced.init(compiled_sliced, req_sliced, "CPU", /*num_gqa_blocks=*/16, /*num_la_slots=*/8);

            auto get_rows_and_vocab = [](const ov::Shape& sh, size_t& out_rows, size_t& out_vocab) {
                if (sh.size() == 2) {
                    out_rows = sh[0];
                    out_vocab = sh[1];
                } else if (sh.size() == 3 && sh[0] == 1) {
                    out_rows = sh[1];
                    out_vocab = sh[2];
                } else if (sh.size() == 3 && sh[1] == 1) {
                    out_rows = sh[0];
                    out_vocab = sh[2];
                } else {
                    throw std::runtime_error("Unexpected logits shape in PA test: " + sh.to_string());
                }
            };

            auto run_raw = [&](ov::InferRequest& target_req,
                               const PagedAttentionRuntime& target_rt,
                               PagedBlockManager& target_pm,
                               const std::vector<int64_t>& ids_vec,
                               size_t past_len,
                               size_t& out_rows) {
                const size_t n = ids_vec.size();
                if (!target_pm.ensure_gqa_blocks_for(past_len + n)) {
                    throw std::runtime_error("PA sliced test OOM");
                }
                ov::Tensor ids(ov::element::i64, {n});
                std::memcpy(ids.data<int64_t>(), ids_vec.data(), n * sizeof(int64_t));
                target_req.set_input_tensor(target_rt.input_ids_port(), ids);
                if (target_rt.has_pos_ids()) {
                    const ov::Shape pos_shape =
                        (target_rt.pos_ids_rank() >= 2)
                            ? ov::Shape{target_rt.pos_ids_first_dim(), n}
                            : ov::Shape{n};
                    ov::Tensor pos(ov::element::i64, pos_shape);
                    int64_t* p = pos.data<int64_t>();
                    const size_t planes = (pos_shape.size() >= 2) ? pos_shape[0] : 1;
                    for (size_t pl = 0; pl < planes; ++pl) {
                        for (size_t i = 0; i < n; ++i) {
                            p[pl * n + i] = static_cast<int64_t>(past_len + i);
                        }
                    }
                    target_req.set_input_tensor(target_rt.pos_ids_port(), pos);
                }
                target_rt.bind_step_metadata(
                    target_req, n, past_len, target_pm.active_gqa_blocks(), nullptr);
                target_req.infer();
                target_pm.commit_gqa_len(past_len + n);
                auto l = target_req.get_output_tensor(0);
                size_t vocab = 0;
                get_rows_and_vocab(l.get_shape(), out_rows, vocab);
                std::vector<float> vals(out_rows * vocab);
                std::memcpy(vals.data(), l.data<const float>(), out_rows * vocab * sizeof(float));
                return vals;
            };

            PagedBlockManager pm_unsliced(16, 8, rt.block_size());
            PagedBlockManager pm_sliced(16, 8, rt_sliced.block_size());

            const std::vector<int64_t> pp8 = {3, 7, 11, 15, 19, 23, 27, 31};
            size_t base_rows = 0;
            size_t sliced_rows = 0;
            std::vector<float> base_pp = run_raw(req, rt, pm_unsliced, pp8, 0, base_rows);
            std::vector<float> sliced_pp = run_raw(req_sliced, rt_sliced, pm_sliced, pp8, 0, sliced_rows);

            float pp_diff = 0.0f;
            if (base_rows == 8 && sliced_rows == 2) {
                for (size_t k = 0; k < 64; ++k) {
                    pp_diff = std::max(
                        pp_diff, std::fabs(base_pp[7 * 64 + k] - sliced_pp[1 * 64 + k]));
                }
            }
            if (!check(base_rows == 8 && sliced_rows == 2 && pp_diff < 1e-5f,
                       "PA sliced lm_head emits 2 rows for pp=8 and matches last-token baseline")) {
                return 1;
            }

            const std::vector<int64_t> step2 = {35, 39};
            std::vector<float> base_s2 = run_raw(req, rt, pm_unsliced, step2, 8, base_rows);
            std::vector<float> sliced_s2 = run_raw(req_sliced, rt_sliced, pm_sliced, step2, 8, sliced_rows);
            float s2_diff = 0.0f;
            if (base_rows == 2 && sliced_rows == 2) {
                for (size_t k = 0; k < 2 * 64; ++k) {
                    s2_diff = std::max(s2_diff, std::fabs(base_s2[k] - sliced_s2[k]));
                }
            }
            if (!check(base_rows == 2 && sliced_rows == 2 && s2_diff < 1e-5f,
                       "PA sliced lm_head matches baseline for seq_len=2")) {
                return 1;
            }

            const std::vector<int64_t> step1 = {43};
            std::vector<float> base_s1 = run_raw(req, rt, pm_unsliced, step1, 10, base_rows);
            std::vector<float> sliced_s1 = run_raw(req_sliced, rt_sliced, pm_sliced, step1, 10, sliced_rows);
            float s1_diff = 0.0f;
            if (base_rows == 1 && sliced_rows == 1) {
                for (size_t k = 0; k < 64; ++k) {
                    s1_diff = std::max(s1_diff, std::fabs(base_s1[k] - sliced_s1[k]));
                }
            }
            if (!check(base_rows == 1 && sliced_rows == 1 && s1_diff < 1e-5f,
                       "PA sliced lm_head matches baseline for seq_len=1")) {
                return 1;
            }

            // Chunked prefill parity (two 4-token chunks vs single 8-token baseline)
            pm_sliced.reset();
            const std::vector<int64_t> c1(pp8.begin(), pp8.begin() + 4);
            const std::vector<int64_t> c2(pp8.begin() + 4, pp8.end());
            size_t c1_rows = 0;
            size_t c2_rows = 0;
            (void)run_raw(req_sliced, rt_sliced, pm_sliced, c1, 0, c1_rows);
            std::vector<float> chunked_pp = run_raw(req_sliced, rt_sliced, pm_sliced, c2, 4, c2_rows);
            float chunk_diff = 0.0f;
            if (c2_rows == 2) {
                for (size_t k = 0; k < 64; ++k) {
                    chunk_diff = std::max(
                        chunk_diff, std::fabs(base_pp[7 * 64 + k] - chunked_pp[1 * 64 + k]));
                }
            }
            if (!check(c1_rows == 2 && c2_rows == 2 && chunk_diff < 1e-5f,
                       "PA chunked prefill (4+4) matches 1-shot pp=8 baseline logits")) {
                return 1;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[PagedAttention Self-Test] FAIL: exception in synthetic test: "
                  << e.what() << "\n";
        return 1;
    }

    std::cout << "[PagedAttention Self-Test] All checks PASSED.\n";
    return 0;
}
