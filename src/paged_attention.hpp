#pragma once

#include <openvino/openvino.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

/**
 * Manages physical GQA KV blocks (block_size tokens each) and a bounded ring
 * of Linear-Attention / GatedDeltaNet physical checkpoint slots.
 *
 * Slot 0 (ZERO_LA_SLOT) is reserved permanently zero-initialized for initial
 * prefill reads, because OpenVINO's PagedCausalConv1D and PagedGatedDeltaNet
 * kernels read la.block_indices[0] unconditionally even when la.past_lens == 0.
 * Write slots rotate strictly within [1, num_la_slots - 1].
 */
class PagedBlockManager {
public:
    static constexpr size_t DEFAULT_BLOCK_SIZE = 16;
    static constexpr size_t DEFAULT_NUM_GQA_BLOCKS = 512;
    static constexpr size_t DEFAULT_NUM_LA_SLOTS = 8;
    static constexpr int32_t ZERO_LA_SLOT = 0;

    struct LaStepPlan {
        int32_t read_slot = ZERO_LA_SLOT;
        int32_t write_slot_0 = 1;
        int32_t write_slot_1 = -1;
        int32_t cache_interval = 0;
        std::vector<int32_t> block_indices;
    };

    explicit PagedBlockManager(size_t num_gqa_blocks = DEFAULT_NUM_GQA_BLOCKS,
                               size_t num_la_slots = DEFAULT_NUM_LA_SLOTS,
                               size_t block_size = DEFAULT_BLOCK_SIZE);

    /** Restores free block pool, sets gqa_past_len=0, and resets LA slot to ZERO_LA_SLOT. */
    void reset();

    /** Ensures enough GQA blocks are allocated for target_total_tokens. Returns false if OOM. */
    bool ensure_gqa_blocks_for(size_t target_total_tokens);

    /** Records committed token count without freeing blocks. */
    void commit_gqa_len(size_t new_past_len);

    /** O(1) GQA rollback: updates past length and returns excess trailing blocks to the free stack. */
    void rollback_gqa_to(size_t target_past_len);

    /**
     * Plans LA read/write physical slots for the next forward pass without mutating
     * committed state. When capture_per_token is true (seq_len == 2 MTP verify),
     * allocates 2 distinct write slots with cache_interval = 1 so both post-tok0
     * and post-tok1 states are preserved for O(1) accept/reject selection.
     * When false (prefill or 1-token step), uses cache_interval = 0 with 1 write slot.
     */
    LaStepPlan prepare_la_step(bool capture_per_token);

    /** Commits the chosen physical LA slot (write_slot_0 on 1-token/reject, write_slot_1 on accept). */
    void commit_la_slot(int32_t slot);

    size_t gqa_past_len() const { return gqa_past_len_; }
    const std::vector<int32_t>& active_gqa_blocks() const { return active_gqa_blocks_; }
    size_t free_gqa_block_count() const { return free_gqa_blocks_.size(); }
    size_t num_gqa_blocks() const { return num_gqa_blocks_; }
    size_t block_size() const { return block_size_; }
    size_t max_tokens() const { return num_gqa_blocks_ * block_size_; }

    int32_t current_la_slot() const { return current_la_slot_; }
    size_t num_la_slots() const { return num_la_slots_; }

private:
    int32_t pick_next_la_write_slot(int32_t forbidden_slot);

    size_t num_gqa_blocks_ = DEFAULT_NUM_GQA_BLOCKS;
    size_t num_la_slots_ = DEFAULT_NUM_LA_SLOTS;
    size_t block_size_ = DEFAULT_BLOCK_SIZE;

    size_t gqa_past_len_ = 0;
    std::vector<int32_t> free_gqa_blocks_;
    std::vector<int32_t> active_gqa_blocks_;

    int32_t current_la_slot_ = ZERO_LA_SLOT;
    size_t la_write_cursor_ = 0;
};

/**
 * Inspects a compiled SDPAToPagedAttention OpenVINO model, allocates persistent
 * GPU USM (ov::RemoteTensor) or host cache pools for all GQA + Linear-Attention
 * tables, binds them once, and updates per-step metadata inputs.
 */
class PagedAttentionRuntime {
public:
    struct PoolBinding {
        size_t port_index = 0;
        std::string name;
        bool is_la_pool = false;
        ov::element::Type element_type;
        ov::Shape shape;
        ov::Tensor tensor;
    };

    /**
     * Discovers all PagedAttention input ports, allocates GQA & LA pools (as GPU
     * USM RemoteTensors on GPU devices), zeroes LA pools once, and binds all
     * pool and optional auxiliary inputs onto req.
     */
    void init(ov::CompiledModel& compiled,
              ov::InferRequest& req,
              const std::string& device,
              size_t num_gqa_blocks,
              size_t num_la_slots);

    /**
     * Writes per-step scalar/1D GQA and Linear-Attention metadata tensors onto req
     * for a single sequence batch.
     */
    void bind_step_metadata(ov::InferRequest& req,
                            size_t seq_len,
                            size_t past_len,
                            const std::vector<int32_t>& gqa_blocks,
                            const PagedBlockManager::LaStepPlan* la_plan) const;

    bool initialized() const { return initialized_; }
    bool use_remote_tensors() const { return use_remote_tensors_; }
    size_t block_size() const { return block_size_; }

    size_t inputs_embeds_port() const { return inputs_embeds_port_.value_or(0); }
    bool has_inputs_embeds() const { return inputs_embeds_port_.has_value(); }
    size_t input_ids_port() const { return input_ids_port_.value_or(0); }
    bool has_input_ids() const { return input_ids_port_.has_value(); }

    bool has_pos_ids() const { return pos_ids_port_.has_value(); }
    size_t pos_ids_port() const { return pos_ids_port_.value_or(1); }
    size_t pos_ids_rank() const { return pos_ids_rank_; }
    size_t pos_ids_first_dim() const { return pos_ids_first_dim_; }

    bool has_ngram_input() const { return ngram_port_.has_value(); }
    size_t ngram_port() const { return ngram_port_.value_or(2); }
    size_t ngram_input_rank() const { return ngram_input_rank_; }

    bool has_la_inputs() const { return has_la_inputs_; }
    size_t gqa_pool_count() const { return gqa_pool_count_; }
    size_t la_pool_count() const { return la_pool_count_; }
    size_t gqa_pool_bytes() const { return gqa_pool_bytes_; }
    size_t la_pool_bytes() const { return la_pool_bytes_; }

private:
    void zero_la_pool_tensor(ov::Tensor& tensor,
                             ov::element::Type elem_type,
                             const ov::Shape& shape);

    bool initialized_ = false;
    bool use_remote_tensors_ = false;
    size_t block_size_ = PagedBlockManager::DEFAULT_BLOCK_SIZE;

    std::optional<size_t> inputs_embeds_port_;
    std::optional<size_t> input_ids_port_;
    std::optional<size_t> pos_ids_port_;
    size_t pos_ids_rank_ = 2;
    size_t pos_ids_first_dim_ = 4;

    std::optional<size_t> ngram_port_;
    size_t ngram_input_rank_ = 4;

    std::optional<size_t> max_context_len_port_;
    bool max_ctx_is_scalar_ = true;
    std::optional<size_t> past_lens_port_;
    std::optional<size_t> subsequence_begins_port_;
    std::optional<size_t> block_indices_begins_port_;
    std::optional<size_t> block_indices_port_;

    bool has_la_inputs_ = false;
    std::optional<size_t> la_block_indices_port_;
    std::optional<size_t> la_block_indices_begins_port_;
    std::optional<size_t> la_past_lens_port_;
    std::optional<size_t> la_cache_interval_port_;

    std::vector<PoolBinding> pools_;
    size_t gqa_pool_count_ = 0;
    size_t la_pool_count_ = 0;
    size_t gqa_pool_bytes_ = 0;
    size_t la_pool_bytes_ = 0;
};

/** Offline CPU self-test for PagedBlockManager, SDPAToPagedAttention, and PagedAttentionRuntime. */
int run_paged_attention_self_test();
