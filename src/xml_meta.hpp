#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace ov {
class Core;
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

/// Parses openvino_ngram_embeddings_model.xml without loading the .bin weights file
/// to extract exact byte offsets, shapes, and element types of the n-gram table and scales.
NgramTableMeta parse_ngram_xml_meta(const std::filesystem::path& xml_path);

/// Ensures ngram_hasher_only.xml and ngram_post_only.xml exist in model_dir.
/// If missing, slices openvino_ngram_embeddings_model.xml around the large Gather op.
void ensure_sliced_ngram_models(ov::Core& core, const std::filesystem::path& model_dir);

}  // namespace qwen4
