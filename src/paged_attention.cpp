#include "paged_attention.hpp"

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
      block_size_(std::max<size_t>(1, block_size)) {
    reset();
}

void PagedBlockManager::reset() {
    gqa_past_len_ = 0;
    active_gqa_blocks_.clear();
    free_gqa_blocks_.resize(num_gqa_blocks_);
    // Pop from the back so allocated physical IDs start cleanly at 0, 1, 2...
    for (size_t i = 0; i < num_gqa_blocks_; ++i) {
        free_gqa_blocks_[i] = static_cast<int32_t>(num_gqa_blocks_ - 1 - i);
    }
    current_la_slot_ = ZERO_LA_SLOT;
    la_write_cursor_ = 0;
}

bool PagedBlockManager::ensure_gqa_blocks_for(size_t target_total_tokens) {
    const size_t needed =
        target_total_tokens == 0 ? 0 : (target_total_tokens + block_size_ - 1) / block_size_;
    while (active_gqa_blocks_.size() < needed) {
        if (free_gqa_blocks_.empty()) {
            return false;
        }
        active_gqa_blocks_.push_back(free_gqa_blocks_.back());
        free_gqa_blocks_.pop_back();
    }
    return true;
}

void PagedBlockManager::commit_gqa_len(size_t new_past_len) {
    gqa_past_len_ = new_past_len;
}

void PagedBlockManager::rollback_gqa_to(size_t target_past_len) {
    gqa_past_len_ = target_past_len;
    const size_t needed =
        target_past_len == 0 ? 0 : (target_past_len + block_size_ - 1) / block_size_;
    while (active_gqa_blocks_.size() > needed) {
        free_gqa_blocks_.push_back(active_gqa_blocks_.back());
        active_gqa_blocks_.pop_back();
    }
}

int32_t PagedBlockManager::pick_next_la_write_slot(int32_t forbidden_slot) {
    const size_t usable = num_la_slots_ - 1;  // Slots 1 .. num_la_slots - 1
    for (size_t attempt = 0; attempt < usable; ++attempt) {
        const int32_t candidate =
            static_cast<int32_t>(1 + ((la_write_cursor_++) % usable));
        if (candidate != current_la_slot_ && candidate != forbidden_slot &&
            candidate != ZERO_LA_SLOT) {
            return candidate;
        }
    }
    // Unreachable when num_la_slots_ >= 4, since usable >= 3 and <= 2 slots are excluded.
    throw std::runtime_error("PagedBlockManager: insufficient LA slots for disjoint selection");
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
    block_size_ = PagedBlockManager::DEFAULT_BLOCK_SIZE;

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
    gqa_pool_count_ = 0;
    la_pool_count_ = 0;
    gqa_pool_bytes_ = 0;
    la_pool_bytes_ = 0;

    ov::RemoteContext remote_ctx;
    if (use_remote_tensors_) {
        remote_ctx = compiled.get_context();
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
            if (!is_la && starts_with(name, "key_cache.") && concrete.size() >= 3 &&
                concrete[2] > 0 && block_size_ == PagedBlockManager::DEFAULT_BLOCK_SIZE) {
                block_size_ = concrete[2];
            }

            PoolBinding binding;
            binding.port_index = i;
            binding.name = name;
            binding.is_la_pool = is_la;
            binding.element_type = et;
            binding.shape = concrete;
            if (use_remote_tensors_) {
                binding.tensor = remote_ctx.create_tensor(et, concrete);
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
    } catch (const std::exception& e) {
        std::cerr << "[PagedAttention Self-Test] FAIL: exception in synthetic test: "
                  << e.what() << "\n";
        return 1;
    }

    std::cout << "[PagedAttention Self-Test] All checks PASSED.\n";
    return 0;
}
