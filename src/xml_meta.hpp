#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace ov {
class Core;
class Model;
}

namespace qwen4 {

struct NgramTableMeta {
    uint64_t table_byte_offset = 0;
    uint64_t table_byte_size = 0;
    int64_t num_rows = 0;
    int64_t cols = 0;
    size_t row_bytes = 0;
    std::string table_ov_type;

    bool has_scales = false;
    uint64_t scale_byte_offset = 0;
    int64_t scale_rows = 0;
    std::string scale_ov_type;
};

struct MtpGraphInfo {
    std::string llm_hc_output_name = "hc_hidden_states";
    std::string mtp_logits_output_name = "logits";
    size_t hc_hidden_dim = 0;
    bool fused_lm_head = false;
};

/// Parses openvino_ngram_embeddings_model.xml without loading the .bin weights file
/// to extract exact byte offsets, shapes, and element types of the n-gram table and scales.
NgramTableMeta parse_ngram_xml_meta(const std::filesystem::path& xml_path);

/// Ensures ngram_hasher_only.xml and ngram_post_only.xml exist in model_dir.
/// If missing, slices openvino_ngram_embeddings_model.xml around the large Gather op.
void ensure_sliced_ngram_models(ov::Core& core, const std::filesystem::path& model_dir);

/// Mutates llm_model and mtp_model in memory for MTP speculative decoding:
/// 1. Taps the [1, seq_len, 8192] hyper-connection hidden state output on llm_model.
/// 2. Fuses last-token slicing + cloned lm_head weights onto mtp_model's output.
MtpGraphInfo prepare_mtp_models_in_memory(const std::shared_ptr<ov::Model>& llm_model,
                                          const std::shared_ptr<ov::Model>& mtp_model);

/// Splices a dynamic tail-slice (last min(seq_len, max_tail_tokens) tokens) before
/// lm_head MatMul on llm_model so long prefills only project the trailing tokens.
/// Returns true if slicing was applied.
bool slice_llm_lm_head_in_memory(const std::shared_ptr<ov::Model>& llm_model,
                                 size_t max_tail_tokens);

/// Runs synthetic OpenVINO CPU tests for MTP graph surgery, selective rollback,
/// and prefix-cache MTP state restoration (no model checkpoint files required).
bool run_mtp_self_test();

}  // namespace qwen4
