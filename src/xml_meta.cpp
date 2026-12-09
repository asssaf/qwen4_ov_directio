#include "xml_meta.hpp"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "openvino/core/graph_util.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/openvino.hpp"

namespace qwen4 {
namespace {

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open XML file: " + path.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::string trim_copy(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
        --e;
    }
    return s.substr(b, e - b);
}

bool extract_attr(const std::string& tag, const std::string& attr_name, std::string& out) {
    size_t pos = 0;
    while (pos < tag.size()) {
        size_t found = tag.find(attr_name, pos);
        if (found == std::string::npos) {
            return false;
        }
        // Ensure attribute name boundary on the left
        if (found > 0) {
            char prev = tag[found - 1];
            if (!std::isspace(static_cast<unsigned char>(prev)) && prev != '<') {
                pos = found + attr_name.size();
                continue;
            }
        }
        size_t p = found + attr_name.size();
        while (p < tag.size() && std::isspace(static_cast<unsigned char>(tag[p]))) {
            ++p;
        }
        if (p >= tag.size() || tag[p] != '=') {
            pos = found + attr_name.size();
            continue;
        }
        ++p;
        while (p < tag.size() && std::isspace(static_cast<unsigned char>(tag[p]))) {
            ++p;
        }
        if (p >= tag.size() || (tag[p] != '"' && tag[p] != '\'')) {
            pos = found + attr_name.size();
            continue;
        }
        char quote = tag[p++];
        size_t end_q = tag.find(quote, p);
        if (end_q == std::string::npos) {
            return false;
        }
        out = tag.substr(p, end_q - p);
        return true;
    }
    return false;
}

uint64_t parse_u64(const std::string& s, const char* field) {
    try {
        size_t idx = 0;
        uint64_t val = std::stoull(s, &idx, 10);
        if (idx != s.size()) {
            throw std::runtime_error("trailing characters");
        }
        return val;
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("Invalid integer for ") + field + ": '" + s + "' (" + e.what() + ")");
    }
}

size_t compute_row_bytes(const std::string& ov_type, int64_t cols) {
    if (cols <= 0) {
        throw std::runtime_error("Invalid column count in Const layer: " + std::to_string(cols));
    }
    if (ov_type == "i8" || ov_type == "u8") {
        return static_cast<size_t>(cols);
    }
    if (ov_type == "f16" || ov_type == "bf16" || ov_type == "i16" || ov_type == "u16") {
        return static_cast<size_t>(cols) * 2ULL;
    }
    if (ov_type == "f32" || ov_type == "i32" || ov_type == "u32") {
        return static_cast<size_t>(cols) * 4ULL;
    }
    if (ov_type == "i64" || ov_type == "u64" || ov_type == "f64") {
        return static_cast<size_t>(cols) * 8ULL;
    }
    if (ov_type == "u4" || ov_type == "i4") {
        return static_cast<size_t>(cols / 2);
    }
    throw std::runtime_error("Unsupported n-gram Const element_type: " + ov_type);
}

std::vector<int64_t> parse_output_dims(const std::string& layer_body) {
    std::vector<int64_t> dims;
    size_t out_pos = layer_body.find("<output");
    if (out_pos == std::string::npos) {
        return dims;
    }
    size_t out_end = layer_body.find("</output>", out_pos);
    if (out_end == std::string::npos) {
        return dims;
    }
    std::string out_block = layer_body.substr(out_pos, out_end - out_pos);

    size_t port_pos = out_block.find("<port");
    if (port_pos == std::string::npos) {
        return dims;
    }
    size_t port_end = out_block.find("</port>", port_pos);
    if (port_end == std::string::npos) {
        return dims;
    }
    std::string port_block = out_block.substr(port_pos, port_end - port_pos);

    size_t pos = 0;
    while ((pos = port_block.find("<dim", pos)) != std::string::npos) {
        size_t gt = port_block.find('>', pos);
        if (gt == std::string::npos) {
            break;
        }
        size_t close = port_block.find("</dim>", gt + 1);
        if (close == std::string::npos) {
            break;
        }
        std::string dim_str = trim_copy(port_block.substr(gt + 1, close - (gt + 1)));
        if (!dim_str.empty()) {
            dims.push_back(std::stoll(dim_str));
        }
        pos = close + 6;
    }
    return dims;
}

}  // namespace

NgramTableMeta parse_ngram_xml_meta(const std::filesystem::path& xml_path) {
    const std::string xml = read_text_file(xml_path);
    NgramTableMeta meta;
    bool found_table = false;

    size_t pos = 0;
    while ((pos = xml.find("<layer", pos)) != std::string::npos) {
        // Make sure tag name is exactly <layer followed by whitespace or '>'
        if (pos + 6 < xml.size()) {
            char next_c = xml[pos + 6];
            if (!std::isspace(static_cast<unsigned char>(next_c)) && next_c != '>') {
                pos += 6;
                continue;
            }
        }
        size_t open_end = xml.find('>', pos);
        if (open_end == std::string::npos) {
            break;
        }
        std::string open_tag = xml.substr(pos, open_end - pos + 1);
        bool self_closing = (open_tag.size() >= 2 && open_tag[open_tag.size() - 2] == '/');

        size_t next_pos = open_end + 1;
        std::string layer_type;
        if (extract_attr(open_tag, "type", layer_type) && layer_type == "Const" && !self_closing) {
            size_t close_layer = xml.find("</layer>", open_end + 1);
            if (close_layer == std::string::npos) {
                break;
            }
            next_pos = close_layer + 8;

            std::string body = xml.substr(open_end + 1, close_layer - (open_end + 1));
            size_t data_pos = body.find("<data");
            if (data_pos != std::string::npos) {
                size_t data_end = body.find('>', data_pos);
                if (data_end != std::string::npos) {
                    std::string data_tag = body.substr(data_pos, data_end - data_pos + 1);
                    std::string size_str;
                    std::string offset_str;
                    std::string elem_type;
                    if (extract_attr(data_tag, "size", size_str) &&
                        extract_attr(data_tag, "offset", offset_str) &&
                        extract_attr(data_tag, "element_type", elem_type)) {
                        uint64_t byte_size = parse_u64(size_str, "size");
                        if (byte_size >= 100000000ULL) {
                            uint64_t byte_offset = parse_u64(offset_str, "offset");
                            std::vector<int64_t> shape = parse_output_dims(body);
                            if (shape.size() == 2 && shape[0] > 100000000LL) {
                                if (shape[1] > 1) {
                                    meta.table_byte_offset = byte_offset;
                                    meta.table_byte_size = byte_size;
                                    meta.num_rows = shape[0];
                                    meta.cols = shape[1];
                                    meta.table_ov_type = elem_type;
                                    meta.row_bytes = compute_row_bytes(elem_type, shape[1]);
                                    found_table = true;
                                } else if (shape[1] == 1) {
                                    meta.has_scales = true;
                                    meta.scale_byte_offset = byte_offset;
                                    meta.scale_rows = shape[0];
                                    meta.scale_ov_type = elem_type;
                                }
                            }
                        }
                    }
                }
            }
        }
        pos = next_pos;
    }

    if (!found_table || meta.row_bytes == 0) {
        throw std::runtime_error(
            "Could not locate >100M-row n-gram embedding table Const node in " + xml_path.string());
    }
    return meta;
}

void ensure_sliced_ngram_models(ov::Core& core, const std::filesystem::path& model_dir) {
    const std::filesystem::path xml_path = model_dir / "openvino_ngram_embeddings_model.xml";
    const std::filesystem::path hasher_xml = model_dir / "ngram_hasher_only.xml";
    const std::filesystem::path post_xml = model_dir / "ngram_post_only.xml";

    if (std::filesystem::exists(hasher_xml) && std::filesystem::exists(post_xml)) {
        return;
    }

    if (!std::filesystem::exists(xml_path)) {
        throw std::runtime_error("Missing n-gram IR XML: " + xml_path.string());
    }

    std::cout << "[Init] Slicing openvino_ngram_embeddings_model.xml into "
              << "ngram_hasher_only.xml and ngram_post_only.xml..." << std::endl;

    auto ngram_model = core.read_model(xml_path);

    std::shared_ptr<ov::Node> target_gather;
    for (const auto& op : ngram_model->get_ops()) {
        if (std::string(op->get_type_info().name) == "Gather" && op->get_input_size() >= 2) {
            const auto& in0_ps = op->input_value(0).get_partial_shape();
            if (in0_ps.rank().is_static() && in0_ps.rank().get_length() == 2 &&
                in0_ps[0].is_static() && in0_ps[0].get_length() > 100000000LL) {
                target_gather = op;
                break;
            }
        }
    }

    if (!target_gather) {
        throw std::runtime_error(
            "Large Gather op (>100M rows) not found in " + xml_path.string());
    }

    // 1. Hasher subgraph: {input_ids, ngram_history} -> {gather_op->input_value(1)}
    auto index_submodel = std::make_shared<ov::Model>(
        ov::OutputVector{target_gather->input_value(1)},
        ngram_model->get_parameters(),
        "ngram_hasher");
    ov::serialize(index_submodel, hasher_xml);

    // 2. Post-gather subgraph: replace gather output with a Parameter named "gathered_rows"
    auto gathered_param = std::make_shared<ov::op::v0::Parameter>(
        target_gather->get_output_element_type(0),
        target_gather->get_output_partial_shape(0));
    gathered_param->set_friendly_name("gathered_rows");
    gathered_param->output(0).set_names({"gathered_rows"});

    target_gather->output(0).replace(gathered_param->output(0));
    ngram_model->add_parameters({gathered_param});
    ngram_model->validate_nodes_and_infer_types();
    ov::serialize(ngram_model, post_xml);

    std::cout << "[Init] Sliced n-gram submodels saved to " << model_dir << std::endl;
}

}  // namespace qwen4
