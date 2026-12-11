#include "xml_meta.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/util/read_value_base.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/openvino.hpp"
#include "prefix_cache.hpp"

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

namespace {

ov::Output<ov::Node> clone_constant_subgraph(
    const ov::Output<ov::Node>& src,
    std::unordered_map<const ov::Node*, std::shared_ptr<ov::Node>>& memo) {
    const ov::Node* raw = src.get_node();
    auto it = memo.find(raw);
    if (it != memo.end()) {
        return it->second->output(src.get_index());
    }

    auto src_node = src.get_node_shared_ptr();
    if (std::dynamic_pointer_cast<ov::op::v0::Parameter>(src_node) ||
        std::dynamic_pointer_cast<ov::op::util::ReadValueBase>(src_node)) {
        throw std::runtime_error(
            "lm_head weight subgraph unexpectedly depends on Parameter/ReadValue: " +
            src_node->get_friendly_name());
    }

    ov::OutputVector cloned_inputs;
    cloned_inputs.reserve(src_node->get_input_size());
    for (size_t i = 0; i < src_node->get_input_size(); ++i) {
        cloned_inputs.push_back(clone_constant_subgraph(src_node->input_value(i), memo));
    }

    auto cloned = src_node->clone_with_new_inputs(cloned_inputs);
    cloned->set_friendly_name(src_node->get_friendly_name() + "_mtp");
    ov::copy_runtime_info(src_node, cloned);
    // Do not leak source model WeightlessCacheAttribute offsets into the cloned MTP model
    {
        auto& rt = cloned->get_rt_info();
        for (auto it = rt.begin(); it != rt.end();) {
            std::string key_low = it->first;
            std::transform(key_low.begin(), key_low.end(), key_low.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            if (key_low.find("weightless") != std::string::npos) {
                it = rt.erase(it);
            } else {
                ++it;
            }
        }
    }
    ov::copy_output_runtime_info(src_node->outputs(), cloned->outputs());

    memo.emplace(raw, cloned);
    return cloned->output(src.get_index());
}

std::shared_ptr<ov::Node> find_lm_head_matmul(const std::shared_ptr<ov::Model>& llm_model) {
    std::shared_ptr<ov::Node> exact_match;
    std::shared_ptr<ov::Node> name_fallback;

    for (const auto& op : llm_model->get_ordered_ops()) {
        const std::string& fname = op->get_friendly_name();
        if (fname.find("lm_head/ov_ext::linear/MatMul") != std::string::npos) {
            exact_match = op;
        } else if (std::string(op->get_type_info().name) == "MatMul" &&
                   fname.find("lm_head") != std::string::npos) {
            name_fallback = op;
        }
    }
    if (exact_match) {
        return exact_match;
    }
    if (name_fallback) {
        return name_fallback;
    }

    if (!llm_model->get_results().empty()) {
        std::shared_ptr<ov::op::v0::Result> logits_res;
        for (const auto& r : llm_model->get_results()) {
            if (r && r->output(0).get_names().count("logits") > 0) {
                logits_res = r;
                break;
            }
        }
        if (!logits_res) {
            logits_res = llm_model->get_results()[0];
        }
        std::shared_ptr<ov::Node> cur = logits_res->input_value(0).get_node_shared_ptr();
        for (int depth = 0; depth < 8 && cur; ++depth) {
            const std::string tname = cur->get_type_info().name;
            if (tname == "MatMul") {
                return cur;
            }
            if ((tname == "Convert" || tname == "Reshape" || tname == "Squeeze" || tname == "Unsqueeze") &&
                cur->get_input_size() >= 1) {
                cur = cur->input_value(0).get_node_shared_ptr();
            } else {
                break;
            }
        }
    }
    return nullptr;
}

bool is_constant_subgraph(const ov::Output<ov::Node>& src,
                          std::unordered_map<const ov::Node*, bool>& memo) {
    const ov::Node* raw = src.get_node();
    auto it = memo.find(raw);
    if (it != memo.end()) {
        return it->second;
    }
    auto node = src.get_node_shared_ptr();
    if (std::dynamic_pointer_cast<ov::op::v0::Parameter>(node) ||
        std::dynamic_pointer_cast<ov::op::util::ReadValueBase>(node)) {
        memo.emplace(raw, false);
        return false;
    }
    for (size_t i = 0; i < node->get_input_size(); ++i) {
        if (!is_constant_subgraph(node->input_value(i), memo)) {
            memo.emplace(raw, false);
            return false;
        }
    }
    memo.emplace(raw, true);
    return true;
}

bool verify_lm_head_downstream(const std::shared_ptr<ov::Node>& lm_head_mm) {
    std::shared_ptr<ov::Node> cur = lm_head_mm;
    std::unordered_map<const ov::Node*, bool> const_memo;
    for (int depth = 0; depth < 16 && cur; ++depth) {
        const auto& targets = cur->get_output_target_inputs(0);
        if (targets.size() != 1) {
            std::cerr << "[Init] WARNING: Skipping lm_head pre-slicing: downstream op '"
                      << cur->get_friendly_name() << "' has " << targets.size()
                      << " consumers.\n";
            return false;
        }
        std::shared_ptr<ov::Node> next = targets.begin()->get_node()->shared_from_this();
        const std::string tname = next->get_type_info().name;
        if (tname == "Result") {
            return true;
        }
        if (tname == "Convert" || tname == "Squeeze" || tname == "Unsqueeze") {
            cur = next;
            continue;
        }
        if (tname == "Add") {
            if (next->get_input_size() != 2) {
                std::cerr << "[Init] WARNING: Skipping lm_head pre-slicing: unexpected Add arity.\n";
                return false;
            }
            const size_t my_idx = targets.begin()->get_index();
            const size_t other_idx = (my_idx == 0) ? 1 : 0;
            if (!is_constant_subgraph(next->input_value(other_idx), const_memo)) {
                std::cerr << "[Init] WARNING: Skipping lm_head pre-slicing: Add bias is not constant.\n";
                return false;
            }
            cur = next;
            continue;
        }
        if (tname == "Reshape") {
            if (next->get_input_size() < 2 ||
                !std::dynamic_pointer_cast<ov::op::v0::Constant>(
                    next->input_value(1).get_node_shared_ptr())) {
                std::cerr << "[Init] WARNING: Skipping lm_head pre-slicing: dynamic Reshape shape in '"
                          << next->get_friendly_name() << "'.\n";
                return false;
            }
            cur = next;
            continue;
        }
        std::cerr << "[Init] WARNING: Skipping lm_head pre-slicing: unsupported downstream op '"
                  << tname << "' (" << next->get_friendly_name() << ").\n";
        return false;
    }
    return false;
}

}  // namespace

MtpGraphInfo prepare_mtp_models_in_memory(const std::shared_ptr<ov::Model>& llm_model,
                                          const std::shared_ptr<ov::Model>& mtp_model) {
    if (!llm_model || !mtp_model) {
        throw std::runtime_error("prepare_mtp_models_in_memory received null model");
    }

    MtpGraphInfo info;

    // 1. Tap hyper-connection hidden states on llm_model in memory
    bool has_hc_output = false;
    for (size_t i = 0; i < llm_model->get_output_size(); ++i) {
        auto out = llm_model->output(i);
        if (out.get_names().count(info.llm_hc_output_name) > 0) {
            has_hc_output = true;
            const auto& ps = out.get_partial_shape();
            if (ps.rank().is_static() && ps.rank().get_length() >= 1 &&
                ps[ps.rank().get_length() - 1].is_static()) {
                info.hc_hidden_dim = static_cast<size_t>(ps[ps.rank().get_length() - 1].get_length());
            }
            break;
        }
    }

    if (!has_hc_output) {
        std::shared_ptr<ov::Node> hc_mul;
        for (const auto& op : llm_model->get_ordered_ops()) {
            const std::string& fname = op->get_friendly_name();
            if (fname.find("hyper_connection_mixer/aten::mul/Multiply") != std::string::npos &&
                op->get_input_size() >= 2) {
                hc_mul = op;
            }
        }
        if (!hc_mul) {
            throw std::runtime_error(
                "Could not locate hyper_connection_mixer/aten::mul/Multiply op in openvino_language_model.xml");
        }
        auto unflatten_node = hc_mul->input_value(1).get_node_shared_ptr();
        if (!unflatten_node || unflatten_node->get_input_size() < 1) {
            throw std::runtime_error(
                "Unexpected hyper_connection_mixer unflatten input structure in openvino_language_model.xml");
        }
        ov::Output<ov::Node> hc_out = unflatten_node->input_value(0);
        auto res_out = llm_model->add_output(hc_out);
        res_out.set_names({info.llm_hc_output_name});
        llm_model->validate_nodes_and_infer_types();

        const auto& ps = res_out.get_partial_shape();
        if (ps.rank().is_static() && ps.rank().get_length() >= 1 &&
            ps[ps.rank().get_length() - 1].is_static()) {
            info.hc_hidden_dim = static_cast<size_t>(ps[ps.rank().get_length() - 1].get_length());
        }
    }

    // 2. Fuse last-token slicing + cloned lm_head onto mtp_model in memory
    if (mtp_model->get_results().empty()) {
        throw std::runtime_error("openvino_mtp_model.xml has no Result outputs");
    }

    auto mtp_result = mtp_model->get_results()[0];
    ov::Output<ov::Node> mtp_out = mtp_result->input_value(0);
    const auto& mtp_ps = mtp_out.get_partial_shape();
    const bool already_vocab_logits =
        mtp_ps.rank().is_static() && mtp_ps.rank().get_length() >= 1 &&
        mtp_ps[mtp_ps.rank().get_length() - 1].is_static() &&
        mtp_ps[mtp_ps.rank().get_length() - 1].get_length() > 32000;

    auto neg_one = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
    neg_one->set_friendly_name("mtp_last_token_idx");
    auto axis_1 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
    axis_1->set_friendly_name("mtp_last_token_axis");
    auto last_tok = std::make_shared<ov::op::v8::Gather>(mtp_out, neg_one, axis_1, 0);
    last_tok->set_friendly_name("mtp_last_token_gather");

    if (!already_vocab_logits) {
        auto lm_head_node = find_lm_head_matmul(llm_model);
        auto lm_head_mm = std::dynamic_pointer_cast<ov::op::v0::MatMul>(lm_head_node);
        if (!lm_head_mm) {
            throw std::runtime_error(
                "Could not locate lm_head MatMul in openvino_language_model.xml");
        }

        ov::Output<ov::Node> lhs_in = last_tok->output(0);
        const auto& expected_lhs_type = lm_head_mm->get_input_element_type(0);
        if (expected_lhs_type.is_static() && lhs_in.get_element_type() != expected_lhs_type) {
            auto conv = std::make_shared<ov::op::v0::Convert>(lhs_in, expected_lhs_type);
            conv->set_friendly_name("mtp_lm_head_lhs_convert");
            lhs_in = conv->output(0);
        }

        std::unordered_map<const ov::Node*, std::shared_ptr<ov::Node>> memo;
        ov::Output<ov::Node> cloned_weight = clone_constant_subgraph(lm_head_mm->input_value(1), memo);
        auto mtp_head = std::make_shared<ov::op::v0::MatMul>(
            lhs_in,
            cloned_weight,
            lm_head_mm->get_transpose_a(),
            lm_head_mm->get_transpose_b());
        mtp_head->set_friendly_name("mtp_lm_head_matmul");
        ov::copy_runtime_info(lm_head_mm, mtp_head);

        mtp_result->input(0).replace_source_output(mtp_head->output(0));
        info.fused_lm_head = true;
    } else {
        mtp_result->input(0).replace_source_output(last_tok->output(0));
        info.fused_lm_head = false;
    }

    mtp_model->output(0).set_names({info.mtp_logits_output_name});
    mtp_model->validate_nodes_and_infer_types();
    return info;
}

bool slice_llm_lm_head_in_memory(const std::shared_ptr<ov::Model>& llm_model,
                                 size_t max_tail_tokens) {
    if (!llm_model || max_tail_tokens == 0) {
        return false;
    }

    auto lm_head_mm = std::dynamic_pointer_cast<ov::op::v0::MatMul>(find_lm_head_matmul(llm_model));
    if (!lm_head_mm || lm_head_mm->get_transpose_a()) {
        return false;
    }
    if (!verify_lm_head_downstream(lm_head_mm)) {
        return false;
    }

    const ov::Output<ov::Node> lhs = lm_head_mm->input_value(0);
    const ov::PartialShape& ps = lhs.get_partial_shape();
    if (ps.rank().is_dynamic()) {
        return false;
    }
    const size_t rank = static_cast<size_t>(ps.rank().get_length());
    size_t seq_axis = 0;
    if (rank == 2) {
        seq_axis = 0;
    } else if (rank == 3) {
        const bool d0_is_one = (ps[0].is_static() && ps[0].get_length() == 1);
        const bool d1_is_one = (ps[1].is_static() && ps[1].get_length() == 1);
        if (d0_is_one && !d1_is_one) {
            seq_axis = 1;
        } else if (d1_is_one && !d0_is_one) {
            seq_axis = 0;
        } else {
            seq_axis = 1;
        }
    } else {
        return false;
    }

    if (ps[seq_axis].is_static() &&
        ps[seq_axis].get_length() <= static_cast<int64_t>(max_tail_tokens)) {
        return false;
    }

    auto lhs_shape = std::make_shared<ov::op::v3::ShapeOf>(lhs, ov::element::i64);
    lhs_shape->set_friendly_name("lm_head_tail_shape");
    auto gather_idx = ov::op::v0::Constant::create(
        ov::element::i64, ov::Shape{1}, {static_cast<int64_t>(seq_axis)});
    auto gather_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto seq_len_1d = std::make_shared<ov::op::v8::Gather>(lhs_shape, gather_idx, gather_axis);
    seq_len_1d->set_friendly_name("lm_head_tail_seq_len");

    auto tail_const = ov::op::v0::Constant::create(
        ov::element::i64, ov::Shape{1}, {static_cast<int64_t>(max_tail_tokens)});
    auto zero_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto diff = std::make_shared<ov::op::v1::Subtract>(seq_len_1d, tail_const);
    auto start = std::make_shared<ov::op::v1::Maximum>(diff, zero_const);
    start->set_friendly_name("lm_head_tail_start");

    auto step = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto axes = ov::op::v0::Constant::create(
        ov::element::i64, ov::Shape{1}, {static_cast<int64_t>(seq_axis)});
    auto sliced = std::make_shared<ov::op::v8::Slice>(lhs, start, seq_len_1d, step, axes);
    sliced->set_friendly_name("lm_head_tail_slice");

    lm_head_mm->input(0).replace_source_output(sliced->output(0));
    llm_model->validate_nodes_and_infer_types();
    return true;
}

std::string normalize_gpu_cache_mode(const std::string& raw);

bool run_mtp_self_test() {
    auto check = [](bool cond, const std::string& msg) -> bool {
        if (!cond) {
            std::cerr << "[FAIL] " << msg << std::endl;
            return false;
        }
        std::cout << "[PASS] " << msg << std::endl;
        return true;
    };

    try {
        ov::Core core;

        // -----------------------------------------------------------------
        // Test 1: In-memory HC tap + cloned lm_head fusion + NNCF rt_info
        // -----------------------------------------------------------------
        const size_t hidden_dim = 4;
        const size_t vocab_size = 8;

        auto llm_in = std::make_shared<ov::op::v0::Parameter>(
            ov::element::f32, ov::PartialShape{1, -1, static_cast<int64_t>(hidden_dim)});
        llm_in->set_friendly_name("inputs_embeds");
        llm_in->output(0).set_names({"inputs_embeds"});

        auto unflatten_shape = ov::op::v0::Constant::create(
            ov::element::i64, ov::Shape{4}, std::vector<int64_t>{1, -1, 2, 2});
        auto unflatten = std::make_shared<ov::op::v1::Reshape>(llm_in, unflatten_shape, false);
        unflatten->set_friendly_name("model/layers.0/hyper_connection_mixer/Reshape");

        auto hc_scale = ov::op::v0::Constant::create(
            ov::element::f32, ov::Shape{1, 1, 2, 2}, std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f});
        auto hc_mul = std::make_shared<ov::op::v1::Multiply>(hc_scale, unflatten);
        hc_mul->set_friendly_name("model/layers.0/hyper_connection_mixer/aten::mul/Multiply");

        auto flatten_shape = ov::op::v0::Constant::create(
            ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, -1, static_cast<int64_t>(hidden_dim)});
        auto flatten = std::make_shared<ov::op::v1::Reshape>(hc_mul, flatten_shape, false);

        std::vector<uint8_t> weight_u8(vocab_size * hidden_dim, 0);
        for (size_t v = 0; v < vocab_size; ++v) {
            for (size_t d = 0; d < hidden_dim; ++d) {
                weight_u8[v * hidden_dim + d] = static_cast<uint8_t>((v + 1) + d);
            }
        }
        auto weight_const = ov::op::v0::Constant::create(
            ov::element::u8, ov::Shape{vocab_size, hidden_dim}, weight_u8);
        weight_const->set_friendly_name("lm_head_weight_u8");
        weight_const->get_rt_info()["WeightlessCacheAttribute"] = "synth_offset_1234";
        auto weight_conv = std::make_shared<ov::op::v0::Convert>(weight_const, ov::element::f32);
        weight_conv->set_friendly_name("lm_head_weight_decompress");
        weight_conv->get_rt_info()["decompression"] = true;

        auto lm_head_mm = std::make_shared<ov::op::v0::MatMul>(flatten, weight_conv, false, true);
        lm_head_mm->set_friendly_name("lm_head/ov_ext::linear/MatMul");
        lm_head_mm->output(0).set_names({"logits"});

        auto llm_model = std::make_shared<ov::Model>(
            ov::OutputVector{lm_head_mm->output(0)}, ov::ParameterVector{llm_in}, "synth_llm");

        // Stateful synthetic MTP model (KV cache + hidden_states + inputs_embeds)
        auto mtp_hidden = std::make_shared<ov::op::v0::Parameter>(
            ov::element::f32, ov::PartialShape{1, -1, static_cast<int64_t>(hidden_dim)});
        mtp_hidden->set_friendly_name("hidden_states");
        mtp_hidden->output(0).set_names({"hidden_states"});

        auto mtp_embeds = std::make_shared<ov::op::v0::Parameter>(
            ov::element::f32, ov::PartialShape{1, -1, static_cast<int64_t>(hidden_dim)});
        mtp_embeds->set_friendly_name("inputs_embeds");
        mtp_embeds->output(0).set_names({"inputs_embeds"});

        auto mtp_kv_var = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{
            ov::PartialShape{1, 1, -1, static_cast<int64_t>(hidden_dim)},
            ov::element::f32,
            "mtp_kv_0",
        });
        auto mtp_kv_init = ov::op::v0::Constant::create(
            ov::element::f32, ov::Shape{1, 1, 0, hidden_dim}, std::vector<float>{});
        auto mtp_kv_rv = std::make_shared<ov::op::v6::ReadValue>(mtp_kv_init, mtp_kv_var);

        auto sum_in = std::make_shared<ov::op::v1::Add>(mtp_hidden, mtp_embeds);
        auto sum_4d_shape = ov::op::v0::Constant::create(
            ov::element::i64, ov::Shape{4}, std::vector<int64_t>{1, 1, -1, static_cast<int64_t>(hidden_dim)});
        auto sum_4d = std::make_shared<ov::op::v1::Reshape>(sum_in, sum_4d_shape, false);
        auto kv_cat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{mtp_kv_rv, sum_4d}, 2);
        auto kv_assign = std::make_shared<ov::op::v6::Assign>(kv_cat, mtp_kv_var);

        auto mtp_model = std::make_shared<ov::Model>(
            ov::OutputVector{sum_in->output(0)},
            ov::SinkVector{kv_assign},
            ov::ParameterVector{mtp_hidden, mtp_embeds},
            "synth_mtp");
        mtp_model->add_variables({mtp_kv_var});

        const MtpGraphInfo mtp_info = prepare_mtp_models_in_memory(llm_model, mtp_model);
        if (!check(mtp_info.fused_lm_head && mtp_info.hc_hidden_dim == hidden_dim,
                   "prepare_mtp_models_in_memory tapped hc_hidden_states and fused lm_head")) {
            return false;
        }
        if (!check(llm_model->get_output_size() == 2 && !mtp_model->get_sinks().empty(),
                   "llm_model gained hc_hidden_states output and mtp_model preserved Assign sinks")) {
            return false;
        }

        // Verify rt_info["decompression"] was preserved and weightless attrs were stripped on cloned nodes
        bool found_cloned_decomp = false;
        bool cloned_has_weightless = false;
        for (const auto& op : mtp_model->get_ops()) {
            if (op->get_friendly_name() == "lm_head_weight_decompress_mtp") {
                const auto& rt = op->get_rt_info();
                auto it = rt.find("decompression");
                found_cloned_decomp = (it != rt.end() && it->second.as<bool>());
            }
            if (op->get_friendly_name() == "lm_head_weight_u8_mtp") {
                for (const auto& kv : op->get_rt_info()) {
                    std::string k = kv.first;
                    std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) {
                        return static_cast<char>(std::tolower(c));
                    });
                    if (k.find("weightless") != std::string::npos) {
                        cloned_has_weightless = true;
                    }
                }
            }
        }
        const bool llm_kept_weightless =
            weight_const->get_rt_info().count("WeightlessCacheAttribute") > 0;
        if (!check(found_cloned_decomp && llm_kept_weightless && !cloned_has_weightless,
                   "Cloned lm_head preserved NNCF decompression rt_info and stripped weightless attrs")) {
            return false;
        }

        auto llm_compiled = core.compile_model(llm_model, "CPU");
        auto mtp_compiled = core.compile_model(mtp_model, "CPU");
        auto llm_req = llm_compiled.create_infer_request();
        auto mtp_req = mtp_compiled.create_infer_request();

        // Check seq_len = 1, 2, 4 on fused mtp_model
        for (size_t s : {size_t{1}, size_t{2}, size_t{4}}) {
            mtp_req.reset_state();
            ov::Tensor h_t(ov::element::f32, {1, s, hidden_dim});
            ov::Tensor e_t(ov::element::f32, {1, s, hidden_dim});
            float* hp = h_t.data<float>();
            float* ep = e_t.data<float>();
            for (size_t i = 0; i < s * hidden_dim; ++i) {
                hp[i] = static_cast<float>(i + 1) * 0.25f;
                ep[i] = static_cast<float>(i + 1) * 0.50f;
            }
            mtp_req.set_tensor("hidden_states", h_t);
            mtp_req.set_tensor("inputs_embeds", e_t);
            mtp_req.infer();

            ov::Tensor out_logits = mtp_req.get_tensor("logits");
            const ov::Shape& osh = out_logits.get_shape();
            if (!check(osh == ov::Shape({1, 1, vocab_size}),
                       "Fused mtp_model output shape is [1, 1, vocab_size] for seq_len=" + std::to_string(s))) {
                return false;
            }
            const float* lp = out_logits.data<const float>();
            double max_err = 0.0;
            const size_t last_base = (s - 1) * hidden_dim;
            for (size_t v = 0; v < vocab_size; ++v) {
                double expected = 0.0;
                for (size_t d = 0; d < hidden_dim; ++d) {
                    const double x = static_cast<double>(hp[last_base + d]) +
                                     static_cast<double>(ep[last_base + d]);
                    expected += x * static_cast<double>(weight_u8[v * hidden_dim + d]);
                }
                max_err = std::max(max_err, std::abs(static_cast<double>(lp[v]) - expected));
            }
            if (!check(max_err < 1e-4,
                       "Fused mtp_model last-token logits match exact reference for seq_len=" +
                           std::to_string(s))) {
                return false;
            }
        }

        // Verify llm_req produces hc_hidden_states
        {
            ov::Tensor in_t(ov::element::f32, {1, 2, hidden_dim});
            for (size_t i = 0; i < 2 * hidden_dim; ++i) {
                in_t.data<float>()[i] = static_cast<float>(i + 1);
            }
            llm_req.set_tensor("inputs_embeds", in_t);
            llm_req.infer();
            ov::Tensor hc_out = llm_req.get_tensor("hc_hidden_states");
            if (!check(hc_out.get_shape() == ov::Shape({1, 2, hidden_dim}),
                       "llm_model outputs tapped hc_hidden_states [1, 2, hidden_dim]")) {
                return false;
            }
        }

        // Verify slice_llm_lm_head_in_memory caps logits to min(seq_len, 2) while keeping full hc_hidden_states
        {
            if (!check(slice_llm_lm_head_in_memory(llm_model, /*max_tail_tokens=*/2),
                       "slice_llm_lm_head_in_memory spliced tail slice before lm_head")) {
                return false;
            }
            auto llm_sliced_compiled = core.compile_model(llm_model, "CPU");
            auto llm_sliced_req = llm_sliced_compiled.create_infer_request();

            for (size_t s : {size_t{1}, size_t{2}, size_t{7}}) {
                ov::Tensor in_t(ov::element::f32, {1, s, hidden_dim});
                float* ip = in_t.data<float>();
                for (size_t i = 0; i < s * hidden_dim; ++i) {
                    ip[i] = static_cast<float>((i % 11) + 1) * 0.25f;
                }
                llm_sliced_req.set_tensor("inputs_embeds", in_t);
                llm_sliced_req.infer();

                ov::Tensor hc_out = llm_sliced_req.get_tensor("hc_hidden_states");
                ov::Tensor logits_out = llm_sliced_req.get_tensor("logits");
                const size_t expected_tail = std::min<size_t>(s, 2);
                if (!check(hc_out.get_shape() == ov::Shape({1, s, hidden_dim}) &&
                               logits_out.get_shape() == ov::Shape({1, expected_tail, vocab_size}),
                           "Sliced llm_model shapes valid for seq_len=" + std::to_string(s))) {
                    return false;
                }

                const float* lp = logits_out.data<const float>();
                double max_err = 0.0;
                const size_t tail_start = s - expected_tail;
                for (size_t r = 0; r < expected_tail; ++r) {
                    const size_t src_base = (tail_start + r) * hidden_dim;
                    for (size_t v = 0; v < vocab_size; ++v) {
                        double expected = 0.0;
                        for (size_t d = 0; d < hidden_dim; ++d) {
                            expected += static_cast<double>(ip[src_base + d]) *
                                        static_cast<double>(weight_u8[v * hidden_dim + d]);
                        }
                        max_err = std::max(
                            max_err, std::abs(static_cast<double>(lp[r * vocab_size + v]) - expected));
                    }
                }
                if (!check(max_err < 1e-4,
                           "Sliced llm_model logits match exact reference for seq_len=" +
                               std::to_string(s))) {
                    return false;
                }
            }
        }

        // -----------------------------------------------------------------
        // Test 2: Hybrid Variable classification & selective KV+GDN rollback
        // -----------------------------------------------------------------
        auto rb_in = std::make_shared<ov::op::v0::Parameter>(
            ov::element::f32, ov::PartialShape{1, -1, static_cast<int64_t>(hidden_dim)});
        rb_in->set_friendly_name("rb_in");
        rb_in->output(0).set_names({"rb_in"});

        auto kv_var = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{
            ov::PartialShape{1, 2, -1, static_cast<int64_t>(hidden_dim)},
            ov::element::f32,
            "cache_params.past.key.0",
        });
        auto gdn_var = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{
            ov::PartialShape{1, static_cast<int64_t>(hidden_dim)},
            ov::element::f32,
            "cache_params.gdn.recurrent.0",
        });

        auto kv_init = ov::op::v0::Constant::create(
            ov::element::f32, ov::Shape{1, 2, 0, hidden_dim}, std::vector<float>{});
        auto kv_rv = std::make_shared<ov::op::v6::ReadValue>(kv_init, kv_var);

        // Expand rb_in [1, S, 4] -> [1, 2, S, 4] by concat along axis 1
        auto rb_4d_shape = ov::op::v0::Constant::create(
            ov::element::i64, ov::Shape{4}, std::vector<int64_t>{1, 1, -1, static_cast<int64_t>(hidden_dim)});
        auto rb_4d = std::make_shared<ov::op::v1::Reshape>(rb_in, rb_4d_shape, false);
        auto rb_2h = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{rb_4d, rb_4d}, 1);
        auto kv_next = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{kv_rv, rb_2h}, 2);
        auto kv_assign_rb = std::make_shared<ov::op::v6::Assign>(kv_next, kv_var);

        auto gdn_init = ov::op::v0::Constant::create(
            ov::element::f32, ov::Shape{1, hidden_dim}, std::vector<float>(hidden_dim, 0.0f));
        auto gdn_rv = std::make_shared<ov::op::v6::ReadValue>(gdn_init, gdn_var);

        // Update GDN with last token of rb_in and mix into output
        auto idx_neg1 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto ax_1 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
        auto rb_last = std::make_shared<ov::op::v8::Gather>(rb_in, idx_neg1, ax_1, 0);
        auto rb_last_2d_sh = ov::op::v0::Constant::create(
            ov::element::i64, ov::Shape{2}, std::vector<int64_t>{1, static_cast<int64_t>(hidden_dim)});
        auto rb_last_2d = std::make_shared<ov::op::v1::Reshape>(rb_last, rb_last_2d_sh, false);
        auto gdn_next = std::make_shared<ov::op::v1::Add>(gdn_rv, rb_last_2d);
        auto gdn_assign_rb = std::make_shared<ov::op::v6::Assign>(gdn_next, gdn_var);

        // Output depends on both KV length (last slice of kv_next) and gdn_next
        auto ax_2 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {2});
        auto kv_last = std::make_shared<ov::op::v8::Gather>(kv_next, idx_neg1, ax_2, 0);
        auto idx_0 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        auto kv_head0 = std::make_shared<ov::op::v8::Gather>(kv_last, idx_0, ax_1, 0);
        auto kv_head0_3d_sh = ov::op::v0::Constant::create(
            ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, 1, static_cast<int64_t>(hidden_dim)});
        auto kv_head0_3d = std::make_shared<ov::op::v1::Reshape>(kv_head0, kv_head0_3d_sh, false);
        auto gdn_3d = std::make_shared<ov::op::v1::Reshape>(gdn_next, kv_head0_3d_sh, false);
        auto rb_out = std::make_shared<ov::op::v1::Add>(kv_head0_3d, gdn_3d);
        rb_out->output(0).set_names({"rb_out"});

        auto rb_model = std::make_shared<ov::Model>(
            ov::OutputVector{rb_out->output(0)},
            ov::SinkVector{kv_assign_rb, gdn_assign_rb},
            ov::ParameterVector{rb_in},
            "synth_rollback");
        rb_model->add_variables({kv_var, gdn_var});

        auto rb_compiled = core.compile_model(rb_model, "CPU");
        auto rb_req = rb_compiled.create_infer_request();
        auto ref_req = rb_compiled.create_infer_request();

        const auto rb_meta = classify_model_variables(rb_model, rb_req);
        bool saw_kv = false;
        bool saw_gdn = false;
        for (const auto& m : rb_meta) {
            if (m.name == "cache_params.past.key.0" && m.is_kv_cache && m.kv_seq_axis == 2) {
                saw_kv = true;
            }
            if (m.name == "cache_params.gdn.recurrent.0" && !m.is_kv_cache) {
                saw_gdn = true;
            }
        }
        if (!check(saw_kv && saw_gdn,
                   "classify_model_variables distinguished rank-4 dynamic KV from fixed-size GDN")) {
            return false;
        }

        auto run_rb = [&](ov::InferRequest& req, size_t len, float base_val) {
            ov::Tensor t(ov::element::f32, {1, len, hidden_dim});
            for (size_t i = 0; i < len * hidden_dim; ++i) {
                t.data<float>()[i] = base_val + static_cast<float>(i) * 0.1f;
            }
            req.set_tensor("rb_in", t);
            req.infer();
            ov::Tensor o = req.get_tensor("rb_out");
            std::vector<float> vals(o.get_size());
            std::memcpy(vals.data(), o.data<const float>(), o.get_byte_size());
            return vals;
        };

        // Clean reference: L=3 then step(1)
        ref_req.reset_state();
        run_rb(ref_req, 3, 1.0f);
        const std::vector<float> ref_step = run_rb(ref_req, 1, 5.0f);

        // Speculative path: L=3 -> snapshot GDN -> verify(2) -> rollback(to 3) -> step(1)
        rb_req.reset_state();
        run_rb(rb_req, 3, 1.0f);

        auto rb_states = rb_req.query_state();
        std::vector<ov::Tensor> gdn_snap(rb_states.size());
        for (size_t i = 0; i < rb_states.size(); ++i) {
            if (!rb_meta[i].is_kv_cache) {
                ov::Tensor src = rb_states[i].get_state();
                gdn_snap[i] = ov::Tensor(src.get_element_type(), src.get_shape());
                src.copy_to(gdn_snap[i]);
            }
        }

        // Rejected verify(2)
        run_rb(rb_req, 2, 9.0f);

        // Selective rollback: restore GDN + slice KV back to length 3
        std::vector<ov::Tensor> tmp_full;
        std::vector<ov::Tensor> tmp_sliced;
        slice_request_kv_states(rb_req, rb_meta, 3, tmp_full, tmp_sliced);
        rb_states = rb_req.query_state();
        for (size_t i = 0; i < rb_states.size(); ++i) {
            if (!rb_meta[i].is_kv_cache) {
                rb_states[i].set_state(gdn_snap[i]);
            }
        }

        const std::vector<float> rolled_step = run_rb(rb_req, 1, 5.0f);
        bool exact_rb = (ref_step == rolled_step);
        if (exact_rb) {
            auto s1 = ref_req.query_state();
            auto s2 = rb_req.query_state();
            if (s1.size() != s2.size()) {
                exact_rb = false;
            } else {
                for (size_t i = 0; i < s1.size(); ++i) {
                    ov::Tensor t1 = s1[i].get_state();
                    ov::Tensor t2 = s2[i].get_state();
                    if (t1.get_shape() != t2.get_shape() ||
                        t1.get_byte_size() != t2.get_byte_size() ||
                        std::memcmp(t1.data(), t2.data(), t1.get_byte_size()) != 0) {
                        exact_rb = false;
                        break;
                    }
                }
            }
        }
        if (!check(exact_rb,
                   "Selective rollback (GDN restore + KV slice) is bit-exact against reference")) {
            return false;
        }

        // -----------------------------------------------------------------
        // Test 3: Prefix cache capture & restore_state_list for MTP + LLM
        // -----------------------------------------------------------------
        PrefixEntry entry;
        entry.token_ids = {10, 20, 30, 40};
        size_t mtp_bytes = 0;
        entry.state_tensors =
            HybridPrefixCache::capture_states(rb_req, entry.state_names, entry.byte_size);
        entry.mtp_state_tensors =
            HybridPrefixCache::capture_states(mtp_req, entry.mtp_state_names, mtp_bytes);
        entry.has_mtp_state = true;
        entry.byte_size += mtp_bytes;

        const std::vector<float> expected_after_cache = run_rb(rb_req, 1, 7.0f);

        ov::InferRequest restored_rb = rb_compiled.create_infer_request();
        ov::InferRequest restored_mtp = mtp_compiled.create_infer_request();
        HybridPrefixCache::restore_states(restored_rb, entry);
        HybridPrefixCache::restore_state_list(
            restored_mtp, entry.mtp_state_names, entry.mtp_state_tensors);

        const std::vector<float> actual_after_restore = run_rb(restored_rb, 1, 7.0f);
        auto restored_mtp_states = restored_mtp.query_state();
        if (!check(actual_after_restore == expected_after_cache &&
                       restored_mtp_states.size() == entry.mtp_state_tensors.size() &&
                       restored_mtp_states[0].get_state().get_shape() ==
                           entry.mtp_state_tensors[0].get_shape(),
                   "PrefixCache capture_states + restore_state_list preserved LLM and MTP states")) {
            return false;
        }

        // -----------------------------------------------------------------
        // Test 4: GPU cache mode normalization
        // -----------------------------------------------------------------
        bool cache_mode_ok =
            (normalize_gpu_cache_mode("") == "size" &&
             normalize_gpu_cache_mode("size") == "size" &&
             normalize_gpu_cache_mode("OPTIMIZE_SIZE") == "size" &&
             normalize_gpu_cache_mode("weightless") == "size" &&
             normalize_gpu_cache_mode(" Speed ") == "speed" &&
             normalize_gpu_cache_mode("optimize_speed") == "speed" &&
             normalize_gpu_cache_mode("full") == "speed" &&
             normalize_gpu_cache_mode("OFF") == "off" &&
             normalize_gpu_cache_mode("none") == "off" &&
             normalize_gpu_cache_mode("0") == "off");
        bool invalid_threw = false;
        try {
            normalize_gpu_cache_mode("bogus");
        } catch (const std::invalid_argument&) {
            invalid_threw = true;
        }
        if (!check(cache_mode_ok && invalid_threw,
                   "normalize_gpu_cache_mode parses size/speed/off and rejects invalid values")) {
            return false;
        }

        return true;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] run_mtp_self_test exception: " << e.what() << std::endl;
        return false;
    }
}

}  // namespace qwen4
