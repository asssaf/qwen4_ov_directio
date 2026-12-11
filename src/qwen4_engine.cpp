#include "qwen4_engine.hpp"
#include "stream_detok.hpp"

#include <openvino/pass/manager.hpp>
#include <openvino/pass/sdpa_to_paged_attention.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace qwen4 {
namespace {

template <typename PortVec>
bool has_input_name(const PortVec& ports, const std::string& name) {
    for (const auto& p : ports) {
        if (p.get_names().count(name) > 0) {
            return true;
        }
    }
    return false;
}

template <typename PortVec>
std::string pick_port_name(const PortVec& ports,
                           const std::vector<std::string>& preferred,
                           size_t fallback_idx) {
    for (const auto& cand : preferred) {
        if (has_input_name(ports, cand)) {
            return cand;
        }
    }
    if (fallback_idx < ports.size()) {
        return ports[fallback_idx].get_any_name();
    }
    return preferred.empty() ? std::string() : preferred.front();
}

size_t argmax_f32(const float* data, size_t n) {
    if (n == 0) {
        return 0;
    }
    size_t best_idx = 0;
    float best_val = data[0];
    size_t i = 0;

#if defined(__AVX2__)
    if (n >= 8) {
        __m256 vmax = _mm256_loadu_ps(data);
        __m256i vbest_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i vstep = _mm256_set1_epi32(8);
        __m256i vcur_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

        for (i = 8; i + 8 <= n; i += 8) {
            vcur_idx = _mm256_add_epi32(vcur_idx, vstep);
            const __m256 v = _mm256_loadu_ps(data + i);
            const __m256 cmp = _mm256_cmp_ps(v, vmax, _CMP_GT_OQ);
            vmax = _mm256_blendv_ps(vmax, v, cmp);
            vbest_idx = _mm256_blendv_epi8(vbest_idx, vcur_idx, _mm256_castps_si256(cmp));
        }

        alignas(32) float lane_vals[8];
        alignas(32) int32_t lane_idxs[8];
        _mm256_store_ps(lane_vals, vmax);
        _mm256_store_si256(reinterpret_cast<__m256i*>(lane_idxs), vbest_idx);

        best_val = lane_vals[0];
        best_idx = static_cast<size_t>(lane_idxs[0]);
        for (int k = 1; k < 8; ++k) {
            const size_t cand_idx = static_cast<size_t>(lane_idxs[k]);
            if (lane_vals[k] > best_val || (lane_vals[k] == best_val && cand_idx < best_idx)) {
                best_val = lane_vals[k];
                best_idx = cand_idx;
            }
        }
    }
#endif

    for (; i < n; ++i) {
        if (data[i] > best_val) {
            best_val = data[i];
            best_idx = i;
        }
    }
    return best_idx;
}

size_t argmax_f16_bits(const uint16_t* data, size_t n) {
    if (n == 0) {
        return 0;
    }
    size_t best_idx = 0;
    float best_val = NgramDirectReader::f16_to_f32(data[0]);
    for (size_t i = 1; i < n; ++i) {
        const float v = NgramDirectReader::f16_to_f32(data[i]);
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return best_idx;
}

void fill_pos_ids_tensor(ov::Tensor& pos_tensor,
                         size_t /*pos_ids_rank*/,
                         size_t /*pos_ids_dim0*/,
                         size_t start_pos,
                         size_t seq_len) {
    int64_t* pos_ptr = pos_tensor.data<int64_t>();
    const ov::Shape& sh = pos_tensor.get_shape();
    const size_t planes = (sh.size() >= 2) ? sh[0] : 1;
    for (size_t p = 0; p < planes; ++p) {
        int64_t* row = pos_ptr + p * seq_len;
        for (size_t s = 0; s < seq_len; ++s) {
            row[s] = static_cast<int64_t>(start_pos + s);
        }
    }
}

void get_seq_dim(const ov::Shape& shape,
                 size_t& out_seq,
                 size_t& out_dim,
                 const char* what) {
    if (shape.size() == 2) {
        out_seq = shape[0];
        out_dim = shape[1];
        return;
    }
    if (shape.size() == 3 && shape[0] == 1) {
        out_seq = shape[1];
        out_dim = shape[2];
        return;
    }
    if (shape.size() == 3 && shape[1] == 1) {
        out_seq = shape[0];
        out_dim = shape[2];
        return;
    }
    throw std::runtime_error(std::string("Unexpected ") + what + " tensor shape: " +
                             shape.to_string());
}

ov::Tensor as_3d_hc_view(const ov::Tensor& hc) {
    const ov::Shape& sh = hc.get_shape();
    if (sh.size() == 3 && sh[0] == 1) {
        return hc;
    }
    size_t seq_len = 0;
    size_t dim = 0;
    get_seq_dim(sh, seq_len, dim, "hidden_states");
    return ov::Tensor(
        hc.get_element_type(), {1, seq_len, dim}, const_cast<void*>(hc.data()));
}

ov::Tensor extract_hc_slice(const ov::Tensor& hc, size_t start_pos, size_t count) {
    const ov::Shape& sh = hc.get_shape();
    size_t seq_len = 0;
    size_t dim = 0;
    get_seq_dim(sh, seq_len, dim, "hidden_states");
    if (start_pos + count > seq_len) {
        throw std::runtime_error("extract_hc_slice: range [" + std::to_string(start_pos) +
                                 ", " + std::to_string(start_pos + count) +
                                 ") out of bounds for shape " + sh.to_string());
    }
    const ov::element::Type etype = hc.get_element_type();
    ov::Tensor out(etype, {1, count, dim});
    if (count == 0 || dim == 0) {
        return out;
    }
    ov::Tensor hc_3d = as_3d_hc_view(hc);
    if (start_pos == 0 && count == seq_len) {
        hc_3d.copy_to(out);
        return out;
    }
    const size_t elem_bytes = etype.size();
    const size_t offset_bytes = start_pos * dim * elem_bytes;
    const size_t copy_bytes = count * dim * elem_bytes;
    if (!hc.is<ov::RemoteTensor>()) {
        std::memcpy(out.data(), static_cast<const uint8_t*>(hc.data()) + offset_bytes, copy_bytes);
        return out;
    }
    ov::Tensor full_host(etype, {1, seq_len, dim});
    hc_3d.copy_to(full_host);
    std::memcpy(out.data(), static_cast<const uint8_t*>(full_host.data()) + offset_bytes, copy_bytes);
    return out;
}

void get_logits_seq_vocab(const ov::Shape& shape, size_t& out_seq, size_t& out_vocab) {
    get_seq_dim(shape, out_seq, out_vocab, "logits");
}

ov::Tensor concat_hc_tensors(const ov::Tensor& a, const ov::Tensor& b) {
    ov::Tensor a3 = as_3d_hc_view(a);
    ov::Tensor b3 = as_3d_hc_view(b);
    const ov::Shape& sa = a3.get_shape();
    const ov::Shape& sb = b3.get_shape();
    if (sa[2] != sb[2] || a3.get_element_type() != b3.get_element_type()) {
        throw std::runtime_error("concat_hc_tensors: incompatible hidden_states tensors (" +
                                 sa.to_string() + " vs " + sb.to_string() + ")");
    }
    const ov::element::Type etype = a3.get_element_type();
    const size_t dim = sa[2];
    const size_t len_a = sa[1];
    const size_t len_b = sb[1];
    ov::Tensor out(etype, {1, len_a + len_b, dim});
    const size_t bytes_a = a3.get_byte_size();
    const size_t bytes_b = b3.get_byte_size();
    auto* dst = static_cast<uint8_t*>(out.data());
    if (bytes_a > 0) {
        ov::Tensor view_a(etype, sa, dst);
        a3.copy_to(view_a);
    }
    if (bytes_b > 0) {
        ov::Tensor view_b(etype, sb, dst + bytes_a);
        b3.copy_to(view_b);
    }
    return out;
}

std::mt19937_64& thread_rng() {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    return rng;
}

void compute_probs_from_logits(const ov::Tensor& logits_tensor,
                               size_t seq_idx,
                               float temperature,
                               float top_p,
                               std::vector<float>& probs) {
    size_t seq_len = 0;
    size_t vocab_size = 0;
    get_logits_seq_vocab(logits_tensor.get_shape(), seq_len, vocab_size);
    if (seq_idx >= seq_len || vocab_size == 0) {
        throw std::runtime_error("Unexpected logits tensor shape " +
                                 logits_tensor.get_shape().to_string() + " for seq_idx=" +
                                 std::to_string(seq_idx));
    }
    const size_t offset = seq_idx * vocab_size;
    const bool is_f16 = (logits_tensor.get_element_type() == ov::element::f16);

    probs.resize(vocab_size);
    float max_val = -std::numeric_limits<float>::infinity();
    const float inv_temp = 1.0f / temperature;

    if (is_f16) {
        const uint16_t* ptr = reinterpret_cast<const uint16_t*>(logits_tensor.data()) + offset;
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = NgramDirectReader::f16_to_f32(ptr[i]) * inv_temp;
            probs[i] = v;
            if (v > max_val) {
                max_val = v;
            }
        }
    } else {
        const float* ptr = logits_tensor.data<const float>() + offset;
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = ptr[i] * inv_temp;
            probs[i] = v;
            if (v > max_val) {
                max_val = v;
            }
        }
    }

    double sum_exp = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        const float e = std::exp(probs[i] - max_val);
        probs[i] = e;
        sum_exp += static_cast<double>(e);
    }
    const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
    for (size_t i = 0; i < vocab_size; ++i) {
        probs[i] *= inv_sum;
    }

    if (top_p > 0.0f && top_p < 1.0f) {
        std::vector<uint32_t> idx(vocab_size);
        std::iota(idx.begin(), idx.end(), 0U);
        std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
            return probs[a] > probs[b];
        });

        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < vocab_size; ++i) {
            cum += static_cast<double>(probs[idx[i]]);
            ++keep;
            if (cum >= static_cast<double>(top_p)) {
                break;
            }
        }
        const float inv_cum = (cum > 0.0) ? static_cast<float>(1.0 / cum) : 0.0f;
        for (size_t i = 0; i < keep; ++i) {
            probs[idx[i]] *= inv_cum;
        }
        for (size_t i = keep; i < vocab_size; ++i) {
            probs[idx[i]] = 0.0f;
        }
    }
}

int64_t sample_from_probs(const std::vector<float>& probs) {
    double total = 0.0;
    for (float p : probs) {
        total += static_cast<double>(p);
    }
    if (total <= 0.0) {
        return static_cast<int64_t>(argmax_f32(probs.data(), probs.size()));
    }
    std::uniform_real_distribution<double> dist(0.0, total);
    const double target = dist(thread_rng());
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += static_cast<double>(probs[i]);
        if (acc >= target) {
            return static_cast<int64_t>(i);
        }
    }
    return static_cast<int64_t>(probs.size() - 1);
}

void fetch_ngram_rows(NgramDirectReader& reader,
                      const ov::Tensor& row_indices,
                      bool hash_out_is_i32,
                      bool gathered_is_f16,
                      ov::Tensor& gathered) {
    const size_t total_rows = row_indices.get_size();
    if (gathered_is_f16) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(gathered.data());
        if (hash_out_is_i32) {
            reader.fetch_rows_f16(row_indices.data<const int32_t>(), total_rows, dst);
        } else {
            reader.fetch_rows_f16(row_indices.data<const int64_t>(), total_rows, dst);
        }
    } else {
        float* dst = gathered.data<float>();
        if (hash_out_is_i32) {
            reader.fetch_rows_f32(row_indices.data<const int32_t>(), total_rows, dst);
        } else {
            reader.fetch_rows_f32(row_indices.data<const int64_t>(), total_rows, dst);
        }
    }
}

}  // namespace

std::string normalize_gpu_cache_mode(const std::string& raw) {
    size_t b = 0;
    while (b < raw.size() && std::isspace(static_cast<unsigned char>(raw[b]))) {
        ++b;
    }
    size_t e = raw.size();
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) {
        --e;
    }
    std::string s = raw.substr(b, e - b);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (s.empty() || s == "size" || s == "optimize_size" || s == "weightless") {
        return "size";
    }
    if (s == "speed" || s == "optimize_speed" || s == "full") {
        return "speed";
    }
    if (s == "off" || s == "none" || s == "0" || s == "false" || s == "disabled") {
        return "off";
    }
    throw std::invalid_argument(
        "Invalid gpu_cache_mode '" + raw + "' (expected: size, speed, or off)");
}

Qwen4Engine::Qwen4Engine(EngineConfig config)
    : config_(std::move(config)),
      prefix_cache_(config_.enable_prefix_cache ? config_.max_prefix_cache_mb : 0,
                    config_.min_prefix_tokens) {
    config_.gpu_cache_mode = normalize_gpu_cache_mode(config_.gpu_cache_mode);
    const std::filesystem::path& model_dir = config_.model_dir;
    if (!std::filesystem::exists(model_dir)) {
        throw std::runtime_error("Model directory does not exist: " + model_dir.string());
    }

    // 1. Parse n-gram XML offsets and ensure sliced subgraphs exist
    ngram_meta_ = parse_ngram_xml_meta(model_dir / "openvino_ngram_embeddings_model.xml");
    ensure_sliced_ngram_models(core_, model_dir);
    reader_ = std::make_unique<NgramDirectReader>(
        model_dir / "openvino_ngram_embeddings_model.bin", ngram_meta_);

    // 2. Load OpenVINO Tokenizers extension and compile tokenizer + detokenizer
    const std::filesystem::path tok_ext = resolve_tokenizers_extension();
    if (!tok_ext.empty()) {
        std::cout << "[Init] Loading OpenVINO Tokenizers extension: " << tok_ext << std::endl;
        core_.add_extension(tok_ext);
    } else {
        std::cerr << "[Init] WARNING: libopenvino_tokenizers.so not found automatically; "
                     "relying on OpenVINO default extension search. Set OV_TOKENIZERS_PATH if loading fails.\n";
    }

    auto tok_compiled = core_.compile_model(model_dir / "openvino_tokenizer.xml", "CPU");
    tok_out_name_ = pick_port_name(tok_compiled.outputs(), {"input_ids"}, 0);
    tok_out_is_i32_ = (tok_compiled.output(tok_out_name_).get_element_type() == ov::element::i32);
    tokenizer_req_ = tok_compiled.create_infer_request();

    auto detok_compiled = core_.compile_model(model_dir / "openvino_detokenizer.xml", "CPU");
    detok_in_is_i32_ = (detok_compiled.input(0).get_element_type() == ov::element::i32);
    detokenizer_req_ = detok_compiled.create_infer_request();

    load_special_tokens();

    // 3. Compile CPU embedding & n-gram helper submodels
    auto text_embed_compiled =
        core_.compile_model(model_dir / "openvino_text_embeddings_model.xml", "CPU");
    text_embed_in_name_ = pick_port_name(text_embed_compiled.inputs(), {"input", "input_ids"}, 0);
    text_embed_req_ = text_embed_compiled.create_infer_request();
    text_embed_dec_req_ = text_embed_compiled.create_infer_request();

    auto hasher_compiled = core_.compile_model(model_dir / "ngram_hasher_only.xml", "CPU");
    hash_in_ids_name_ = pick_port_name(hasher_compiled.inputs(), {"input_ids"}, 0);
    hash_in_hist_name_ = pick_port_name(hasher_compiled.inputs(), {"ngram_history"}, 1);
    {
        const auto& hist_ps = hasher_compiled.input(hash_in_hist_name_).get_partial_shape();
        if (hist_ps.rank().is_static() && hist_ps.rank().get_length() == 2 && hist_ps[1].is_static()) {
            ngram_hist_len_ = static_cast<size_t>(hist_ps[1].get_length());
        }
        const auto& hash_out_port = hasher_compiled.output(0);
        hash_out_is_i32_ = (hash_out_port.get_element_type() == ov::element::i32);
        const auto& out_ps = hash_out_port.get_partial_shape();
        if (out_ps.rank().is_static() && out_ps.rank().get_length() >= 3 && out_ps[2].is_static()) {
            ngram_num_tables_ = static_cast<size_t>(out_ps[2].get_length());
        }
    }
    hash_req_ = hasher_compiled.create_infer_request();
    hash_dec_req_ = hasher_compiled.create_infer_request();

    auto post_model = core_.read_model(model_dir / "ngram_post_only.xml");
    post_in_ids_name_ = pick_port_name(post_model->inputs(), {"input_ids"}, 0);
    post_in_hist_name_ = pick_port_name(post_model->inputs(), {"ngram_history"}, 1);
    post_in_gathered_name_ = pick_port_name(post_model->inputs(), {"gathered_rows"}, 2);
    post_out_embeds_name_ = pick_port_name(post_model->outputs(), {"ngram_embeddings"}, 0);
    post_out_hist_name_ = pick_port_name(post_model->outputs(), {"new_ngram_history"}, 1);

    gathered_is_f16_ = (post_model->input(post_in_gathered_name_).get_element_type() == ov::element::f16);
    {
        const auto& gp_ps = post_model->input(post_in_gathered_name_).get_partial_shape();
        if (gp_ps.rank().is_static() && gp_ps.rank().get_length() == 4 && gp_ps[2].is_static()) {
            ngram_num_tables_ = static_cast<size_t>(gp_ps[2].get_length());
        }
    }
    auto post_compiled = core_.compile_model(post_model, "CPU");
    post_req_ = post_compiled.create_infer_request();
    post_dec_req_ = post_compiled.create_infer_request();

    // 4. Read and prepare language model (+ optional MTP draft model in memory)
    auto llm_model = core_.read_model(model_dir / "openvino_language_model.xml");
    llm_has_input_ids_ = has_input_name(llm_model->inputs(), "input_ids");
    llm_has_ngram_embeds_ = has_input_name(llm_model->inputs(), "ngram_embeddings");
    llm_inputs_embeds_name_ = pick_port_name(llm_model->inputs(), {"inputs_embeds"}, 0);
    if (llm_has_ngram_embeds_) {
        llm_ngram_embeds_name_ = pick_port_name(llm_model->inputs(), {"ngram_embeddings"}, 1);
    }
    llm_attention_mask_name_ = pick_port_name(llm_model->inputs(), {"attention_mask"}, 2);
    llm_position_ids_name_ = pick_port_name(llm_model->inputs(), {"position_ids"}, 3);
    llm_beam_idx_name_ = pick_port_name(llm_model->inputs(), {"beam_idx"}, 4);
    llm_logits_name_ = pick_port_name(llm_model->outputs(), {"logits"}, 0);

    {
        const auto& pos_ps = llm_model->input(llm_position_ids_name_).get_partial_shape();
        if (pos_ps.rank().is_static()) {
            pos_ids_rank_ = static_cast<size_t>(pos_ps.rank().get_length());
            if (pos_ids_rank_ == 3 && pos_ps[0].is_static()) {
                pos_ids_dim0_ = static_cast<size_t>(pos_ps[0].get_length());
            }
        }
    }

    std::shared_ptr<ov::Model> mtp_model;
    MtpGraphInfo mtp_info;
    const std::filesystem::path mtp_xml = model_dir / "openvino_mtp_model.xml";
    if (config_.enable_mtp) {
        if (std::filesystem::exists(mtp_xml)) {
            use_mtp_ = true;
            mtp_model = core_.read_model(mtp_xml);
            mtp_info = prepare_mtp_models_in_memory(llm_model, mtp_model);
            llm_hc_hidden_name_ = mtp_info.llm_hc_output_name;

            mtp_has_input_ids_ = has_input_name(mtp_model->inputs(), "input_ids");
            mtp_has_mask_ = has_input_name(mtp_model->inputs(), "attention_mask");
            mtp_has_pos_ids_ = has_input_name(mtp_model->inputs(), "position_ids");
            mtp_has_beam_idx_ = has_input_name(mtp_model->inputs(), "beam_idx");
            mtp_in_hidden_name_ = pick_port_name(mtp_model->inputs(), {"hidden_states"}, 0);
            mtp_in_embeds_name_ = pick_port_name(mtp_model->inputs(), {"inputs_embeds"}, 1);
            if (mtp_has_mask_) {
                mtp_in_mask_name_ = pick_port_name(mtp_model->inputs(), {"attention_mask"}, 2);
            }
            if (mtp_has_pos_ids_) {
                mtp_in_pos_name_ = pick_port_name(mtp_model->inputs(), {"position_ids"}, 3);
                const auto& mpos_ps = mtp_model->input(mtp_in_pos_name_).get_partial_shape();
                if (mpos_ps.rank().is_static()) {
                    mtp_pos_ids_rank_ = static_cast<size_t>(mpos_ps.rank().get_length());
                    if (mtp_pos_ids_rank_ == 3 && mpos_ps[0].is_static()) {
                        mtp_pos_ids_dim0_ = static_cast<size_t>(mpos_ps[0].get_length());
                    }
                }
            }
            if (mtp_has_beam_idx_) {
                mtp_in_beam_name_ = pick_port_name(mtp_model->inputs(), {"beam_idx"}, 4);
            }
            mtp_out_logits_name_ = pick_port_name(mtp_model->outputs(), {"logits"}, 0);
        } else {
            std::cout << "[Init] ENABLE_MTP=1 but " << mtp_xml
                      << " not found; falling back to standard decode." << std::endl;
        }
    }

    if (config_.enable_paged_attention) {
        try {
            ov::pass::Manager pa_mgr;
            pa_mgr.register_pass<ov::pass::SDPAToPagedAttention>();
            pa_mgr.run_passes(llm_model);
            if (llm_model->get_sinks().empty()) {
                use_paged_attention_ = true;
                llm_logits_name_ = pick_port_name(llm_model->outputs(), {"logits"}, 0);
                if (use_mtp_) {
                    llm_hc_hidden_name_ = pick_port_name(
                        llm_model->outputs(), {mtp_info.llm_hc_output_name, "hc_hidden_states"}, 1);
                }
            } else {
                std::cerr << "[Init] WARNING: SDPAToPagedAttention left "
                          << llm_model->get_sinks().size()
                          << " VariableState sink(s); falling back to stateful execution.\n";
                llm_model = core_.read_model(model_dir / "openvino_language_model.xml");
                if (use_mtp_) {
                    mtp_model = core_.read_model(mtp_xml);
                    mtp_info = prepare_mtp_models_in_memory(llm_model, mtp_model);
                    llm_hc_hidden_name_ = mtp_info.llm_hc_output_name;
                }
            }
        } catch (const std::exception& e) {
            std::cerr << "[Init] WARNING: SDPAToPagedAttention failed (" << e.what()
                      << "); falling back to stateful execution.\n";
            use_paged_attention_ = false;
            llm_model = core_.read_model(model_dir / "openvino_language_model.xml");
            if (use_mtp_) {
                mtp_model = core_.read_model(mtp_xml);
                mtp_info = prepare_mtp_models_in_memory(llm_model, mtp_model);
                llm_hc_hidden_name_ = mtp_info.llm_hc_output_name;
            }
        }
    }

    const size_t lm_head_max_tail = use_mtp_ ? 2 : 1;
    const bool sliced_lm_head = slice_llm_lm_head_in_memory(llm_model, lm_head_max_tail);

    auto apply_gpu_cache_props = [&](ov::AnyMap& props,
                                     const std::string& device,
                                     const std::filesystem::path& cache_dir,
                                     const std::filesystem::path& weights_bin) {
        if (device.rfind("GPU", 0) != 0 || config_.gpu_cache_mode == "off") {
            return;
        }
        props.emplace(ov::cache_dir(cache_dir.string()));
        if (config_.gpu_cache_mode == "size") {
            props.emplace(ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE));
            std::error_code ec;
            if (!weights_bin.empty() && std::filesystem::exists(weights_bin, ec)) {
                props.emplace(ov::weights_path(weights_bin.string()));
            }
        } else {
            props.emplace(ov::cache_mode(ov::CacheMode::OPTIMIZE_SPEED));
        }
    };

    const ov::element::Type kv_prec =
        use_paged_attention_
            ? ov::element::u8
            : ((config_.enable_prefix_cache || use_mtp_) ? ov::element::f16 : ov::element::u8);
    const std::filesystem::path gpu_cache_dir =
        model_dir / (use_paged_attention_ ? "ov_pa_gpu_cache" : "ov_gpu_cache");
    std::cout << "[Init] Compiling language model on " << config_.llm_device
              << " (KV_CACHE_PRECISION=" << kv_prec.to_string()
              << ", paged_attention=" << (use_paged_attention_ ? "ON" : "OFF")
              << ", prefix_cache=" << (config_.enable_prefix_cache ? "ON" : "OFF")
              << ", mtp=" << (use_mtp_ ? "ON" : "OFF")
              << ", lm_head_tail=" << (sliced_lm_head ? std::to_string(lm_head_max_tail) : "full")
              << ", prefill_chunk=" << config_.prefill_chunk_size
              << ", gpu_cache=" << config_.gpu_cache_mode << ")..." << std::endl;

    ov::AnyMap compile_props = {
        ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
        ov::hint::kv_cache_precision(kv_prec),
    };
    apply_gpu_cache_props(
        compile_props, config_.llm_device, gpu_cache_dir, model_dir / "openvino_language_model.bin");

    auto llm_compiled = core_.compile_model(llm_model, config_.llm_device, compile_props);
    llm_req_ = llm_compiled.create_infer_request();

    if (use_paged_attention_) {
        config_.pa_max_gqa_blocks =
            std::max(config_.pa_num_gqa_blocks, config_.pa_max_gqa_blocks);
        pa_rt_.init(llm_compiled,
                    llm_req_,
                    config_.llm_device,
                    config_.pa_num_gqa_blocks,
                    config_.pa_num_la_slots);
        pa_block_mgr_ = PagedBlockManager(
            config_.pa_num_gqa_blocks, config_.pa_num_la_slots, pa_rt_.block_size());
        pa_prefix_cache_.configure(
            config_.enable_prefix_cache ? config_.max_prefix_cache_mb : 0,
            config_.min_prefix_tokens,
            pa_rt_.bytes_per_gqa_block(),
            pa_rt_.bytes_per_la_slot());

        const double gqa_mib =
            static_cast<double>(pa_rt_.gqa_pool_bytes()) / (1024.0 * 1024.0);
        const double la_mib =
            static_cast<double>(pa_rt_.la_pool_bytes()) / (1024.0 * 1024.0);
        const std::ios_base::fmtflags old_flags = std::cout.flags();
        const std::streamsize old_prec = std::cout.precision();
        std::cout << std::fixed << std::setprecision(1)
                  << "[Init] PagedAttention ready (gqa_blocks=" << pa_block_mgr_.num_gqa_blocks()
                  << "/" << config_.pa_max_gqa_blocks
                  << ", block_size=" << pa_block_mgr_.block_size()
                  << ", init_ctx=" << pa_block_mgr_.max_tokens()
                  << ", max_ctx=" << (config_.pa_max_gqa_blocks * pa_block_mgr_.block_size())
                  << ", gqa_pools=" << pa_rt_.gqa_pool_count() << " [" << gqa_mib << " MiB]"
                  << ", la_slots=" << pa_block_mgr_.num_la_slots()
                  << ", la_pools=" << pa_rt_.la_pool_count() << " [" << la_mib << " MiB]"
                  << ", usm=" << (pa_rt_.use_remote_tensors() ? "yes" : "no") << ")."
                  << std::endl;
        std::cout.flags(old_flags);
        std::cout.precision(old_prec);
        for (size_t oi = 0; oi < llm_compiled.outputs().size(); ++oi) {
            const auto& out_port = llm_compiled.outputs()[oi];
            std::cout << "[Init] PagedAttention output[" << oi << "]: name=\""
                      << out_port.get_any_name() << "\" type="
                      << out_port.get_element_type().to_string()
                      << " shape=" << out_port.get_partial_shape() << std::endl;
        }
    }

    if (use_mtp_) {
        const std::string mtp_dev =
            config_.mtp_device.empty() ? config_.llm_device : config_.mtp_device;
        const std::filesystem::path mtp_cache_dir = model_dir / "ov_gpu_cache";
        ov::AnyMap mtp_props = {
            ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
            ov::hint::kv_cache_precision(ov::element::f16),
        };
        apply_gpu_cache_props(
            mtp_props, mtp_dev, mtp_cache_dir, model_dir / "openvino_mtp_model.bin");
        std::cout << "[Init] Compiling MTP draft model on " << mtp_dev
                  << " (gpu_cache=" << config_.gpu_cache_mode << ")..." << std::endl;
        auto mtp_compiled = core_.compile_model(mtp_model, mtp_dev, mtp_props);
        mtp_req_ = mtp_compiled.create_infer_request();
        mtp_state_meta_ = classify_model_variables(mtp_model, mtp_req_);

        if (!use_paged_attention_) {
            llm_state_meta_ = classify_model_variables(llm_model, llm_req_);
            gdn_snap_bufs_.resize(llm_state_meta_.size());
            kv_tmp_full_bufs_.resize(llm_state_meta_.size());
            kv_tmp_sliced_bufs_.resize(llm_state_meta_.size());

            size_t kv_cnt = 0;
            size_t gdn_cnt = 0;
            for (const auto& m : llm_state_meta_) {
                if (m.is_kv_cache) {
                    ++kv_cnt;
                } else {
                    ++gdn_cnt;
                }
            }
            std::cout << "[Init] MTP ready (device=" << mtp_dev
                      << ", kv_states=" << kv_cnt
                      << ", gdn_states=" << gdn_cnt
                      << ", hc_dim=" << mtp_info.hc_hidden_dim
                      << ", fused_lm_head=" << (mtp_info.fused_lm_head ? "yes" : "no") << ")."
                      << std::endl;

            std::unordered_map<std::string, ov::op::util::VariableInfo> var_info_map;
            for (const auto& v : llm_model->get_variables()) {
                if (v) {
                    const auto info = v->get_info();
                    var_info_map.emplace(info.variable_id, info);
                }
            }
            struct StateGroupSummary {
                size_t count = 0;
                std::vector<std::string> samples;
            };
            std::map<std::string, StateGroupSummary> groups;
            for (const auto& m : llm_state_meta_) {
                std::ostringstream key;
                key << "kind=" << (m.is_kv_cache ? "KV" : "GDN");
                auto it = var_info_map.find(m.name);
                if (it != var_info_map.end()) {
                    key << " type=" << it->second.data_type.to_string()
                        << " shape=" << it->second.data_shape;
                } else {
                    key << " type=? shape=?";
                }
                auto& g = groups[key.str()];
                ++g.count;
                if (g.samples.size() < 2) {
                    g.samples.push_back(m.name);
                }
            }
            for (const auto& kv : groups) {
                std::cout << "[Init] MTP state group: " << kv.first
                          << " count=" << kv.second.count << " sample=\"";
                for (size_t s = 0; s < kv.second.samples.size(); ++s) {
                    if (s > 0) {
                        std::cout << ", ";
                    }
                    std::cout << kv.second.samples[s];
                }
                std::cout << "\"" << std::endl;
            }
        } else {
            std::cout << "[Init] MTP ready (device=" << mtp_dev
                      << ", mode=paged_attention_zero_copy"
                      << ", hc_dim=" << mtp_info.hc_hidden_dim
                      << ", fused_lm_head=" << (mtp_info.fused_lm_head ? "yes" : "no") << ")."
                      << std::endl;
        }
    }

    // 5. Allocate persistent zero-copy decode & verify tensors & bind CPU inputs once
    dec_token_id_ = ov::Tensor(ov::element::i64, {1, 1});
    dec_ngram_hist_ = ov::Tensor(ov::element::i64, {1, ngram_hist_len_});
    dec_gathered_ = ov::Tensor(
        gathered_is_f16_ ? ov::element::f16 : ov::element::f32,
        {1, 1, ngram_num_tables_, static_cast<size_t>(ngram_meta_.cols)});
    dec_pos_ids_ = ov::Tensor(
        ov::element::i64,
        (pos_ids_rank_ == 3) ? ov::Shape{pos_ids_dim0_, 1, 1} : ov::Shape{1, 1});
    dec_beam_idx_ = ov::Tensor(ov::element::i32, {1});
    dec_beam_idx_.data<int32_t>()[0] = 0;

    mask_buf_.assign(32768, 1);

    text_embed_dec_req_.set_tensor(text_embed_in_name_, dec_token_id_);
    hash_dec_req_.set_tensor(hash_in_ids_name_, dec_token_id_);
    hash_dec_req_.set_tensor(hash_in_hist_name_, dec_ngram_hist_);
    post_dec_req_.set_tensor(post_in_ids_name_, dec_token_id_);
    post_dec_req_.set_tensor(post_in_hist_name_, dec_ngram_hist_);
    post_dec_req_.set_tensor(post_in_gathered_name_, dec_gathered_);

    if (use_mtp_) {
        text_embed_ver_req_ = text_embed_compiled.create_infer_request();
        hash_ver_req_ = hasher_compiled.create_infer_request();
        post_ver_req_ = post_compiled.create_infer_request();

        ver_token_ids_ = ov::Tensor(ov::element::i64, {1, 2});
        ver_ngram_hist_ = ov::Tensor(ov::element::i64, {1, ngram_hist_len_});
        ver_gathered_ = ov::Tensor(
            gathered_is_f16_ ? ov::element::f16 : ov::element::f32,
            {1, 2, ngram_num_tables_, static_cast<size_t>(ngram_meta_.cols)});
        ver_pos_ids_ = ov::Tensor(
            ov::element::i64,
            (pos_ids_rank_ == 3) ? ov::Shape{pos_ids_dim0_, 1, 2} : ov::Shape{1, 2});

        mtp_pos_ids_1_ = ov::Tensor(
            ov::element::i64,
            (mtp_pos_ids_rank_ == 3) ? ov::Shape{mtp_pos_ids_dim0_, 1, 1} : ov::Shape{1, 1});
        mtp_pos_ids_2_ = ov::Tensor(
            ov::element::i64,
            (mtp_pos_ids_rank_ == 3) ? ov::Shape{mtp_pos_ids_dim0_, 1, 2} : ov::Shape{1, 2});

        text_embed_ver_req_.set_tensor(text_embed_in_name_, ver_token_ids_);
        hash_ver_req_.set_tensor(hash_in_ids_name_, ver_token_ids_);
        hash_ver_req_.set_tensor(hash_in_hist_name_, ver_ngram_hist_);
        post_ver_req_.set_tensor(post_in_ids_name_, ver_token_ids_);
        post_ver_req_.set_tensor(post_in_hist_name_, ver_ngram_hist_);
        post_ver_req_.set_tensor(post_in_gathered_name_, ver_gathered_);
    }

    std::cout << "[Init] Engine ready (ngram_hist_len=" << ngram_hist_len_
              << ", gathered=" << (gathered_is_f16_ ? "f16" : "f32")
              << ", pos_ids_rank=" << pos_ids_rank_
              << ", mtp=" << (use_mtp_ ? "ON" : "OFF") << ")." << std::endl;
}

std::filesystem::path Qwen4Engine::resolve_tokenizers_extension() const {
    std::vector<std::filesystem::path> candidates;
    if (!config_.tokenizers_ext_path.empty()) {
        candidates.push_back(config_.tokenizers_ext_path);
    }
    if (const char* env_p = std::getenv("OV_TOKENIZERS_PATH")) {
        if (*env_p != '\0') {
            candidates.emplace_back(env_p);
        }
    }
#ifdef QWEN4_DEFAULT_TOKENIZERS_SO
    candidates.emplace_back(QWEN4_DEFAULT_TOKENIZERS_SO);
#endif
#ifdef QWEN4_DEFAULT_OV_LIB_DIR
    candidates.emplace_back(std::filesystem::path(QWEN4_DEFAULT_OV_LIB_DIR) / "libopenvino_tokenizers.so");
#endif
    candidates.emplace_back("/usr/local/lib/libopenvino_tokenizers.so");
    candidates.emplace_back("/usr/lib64/libopenvino_tokenizers.so");
    candidates.emplace_back("/usr/lib/libopenvino_tokenizers.so");

    for (const auto& c : candidates) {
        std::error_code ec;
        if (!c.empty() && std::filesystem::exists(c, ec)) {
            return c;
        }
    }
    return {};
}

void Qwen4Engine::load_special_tokens() {
    auto add_eos_from_json = [&](const std::filesystem::path& p) {
        std::ifstream ifs(p);
        if (!ifs) {
            return;
        }
        try {
            nlohmann::json j = nlohmann::json::parse(ifs);
            if (j.contains("eos_token_id")) {
                if (j["eos_token_id"].is_number_integer()) {
                    stop_token_ids_.insert(j["eos_token_id"].get<int64_t>());
                } else if (j["eos_token_id"].is_array()) {
                    for (const auto& id : j["eos_token_id"]) {
                        if (id.is_number_integer()) {
                            stop_token_ids_.insert(id.get<int64_t>());
                        }
                    }
                }
            }
        } catch (...) {
        }
    };

    add_eos_from_json(config_.model_dir / "generation_config.json");
    add_eos_from_json(config_.model_dir / "tokenizer_config.json");

    auto tok_im_end = tokenize_unlocked("<|im_end|>");
    if (tok_im_end.size() == 1) {
        im_end_token_id_ = tok_im_end[0];
        stop_token_ids_.insert(im_end_token_id_);
    }
    auto tok_eot = tokenize_unlocked("<|endoftext|>");
    if (tok_eot.size() == 1) {
        stop_token_ids_.insert(tok_eot[0]);
    }
    auto tok_think_open = tokenize_unlocked("<think>");
    if (tok_think_open.size() == 1) {
        think_open_token_id_ = tok_think_open[0];
    }
    auto tok_think_close = tokenize_unlocked("</think>");
    if (tok_think_close.size() == 1) {
        think_close_token_id_ = tok_think_close[0];
        const std::string probe = detokenize_unlocked({think_close_token_id_});
        detok_strips_think_tags_ = (probe.find("</think>") == std::string::npos);
    }
    std::cout << "[Init] Special tokens: im_end=" << im_end_token_id_
              << ", think_open=" << think_open_token_id_
              << ", think_close=" << think_close_token_id_
              << ", detok_strips_think=" << (detok_strips_think_tags_ ? "yes" : "no")
              << std::endl;
}

std::vector<int64_t> Qwen4Engine::tokenize(const std::string& text) {
    std::lock_guard<std::mutex> lock(engine_mutex_);
    return tokenize_unlocked(text);
}

std::string Qwen4Engine::detokenize(const std::vector<int64_t>& ids) {
    std::lock_guard<std::mutex> lock(engine_mutex_);
    return detokenize_unlocked(ids);
}

std::vector<int64_t> Qwen4Engine::tokenize_unlocked(const std::string& text) {
    ov::Tensor str_tensor(ov::element::string, {1});
    str_tensor.data<std::string>()[0] = text;
    tokenizer_req_.set_input_tensor(0, str_tensor);
    tokenizer_req_.infer();

    ov::Tensor ids_tensor = tokenizer_req_.get_tensor(tok_out_name_);
    const size_t n = ids_tensor.get_size();
    std::vector<int64_t> out(n);
    if (tok_out_is_i32_) {
        const int32_t* p = ids_tensor.data<const int32_t>();
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<int64_t>(p[i]);
        }
    } else {
        const int64_t* p = ids_tensor.data<const int64_t>();
        std::memcpy(out.data(), p, n * sizeof(int64_t));
    }
    return out;
}

std::string Qwen4Engine::detokenize_unlocked(const std::vector<int64_t>& ids) {
    if (ids.empty()) {
        return "";
    }
    ov::Tensor in_tensor;
    if (detok_in_is_i32_) {
        detok_i32_buf_.resize(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            detok_i32_buf_[i] = static_cast<int32_t>(ids[i]);
        }
        in_tensor = ov::Tensor(ov::element::i32, {1, ids.size()}, detok_i32_buf_.data());
    } else {
        in_tensor =
            ov::Tensor(ov::element::i64, {1, ids.size()}, const_cast<int64_t*>(ids.data()));
    }
    detokenizer_req_.set_input_tensor(0, in_tensor);
    detokenizer_req_.infer();
    ov::Tensor out_tensor = detokenizer_req_.get_output_tensor(0);
    if (out_tensor.get_size() == 0) {
        return "";
    }
    return out_tensor.data<std::string>()[0];
}

Qwen4Engine::EmbedOutputs Qwen4Engine::run_embed_prefill(const int64_t* token_ids,
                                                           size_t seq_len,
                                                           std::vector<int64_t>& ngram_hist) {
    ov::Tensor ids_tensor(ov::element::i64, {1, seq_len}, const_cast<int64_t*>(token_ids));
    ov::Tensor hist_tensor(ov::element::i64, {1, ngram_hist_len_}, ngram_hist.data());

    text_embed_req_.set_tensor(text_embed_in_name_, ids_tensor);
    text_embed_req_.infer();
    ov::Tensor inputs_embeds = text_embed_req_.get_output_tensor(0);

    hash_req_.set_tensor(hash_in_ids_name_, ids_tensor);
    hash_req_.set_tensor(hash_in_hist_name_, hist_tensor);
    hash_req_.infer();
    ov::Tensor row_indices = hash_req_.get_output_tensor(0);
    ov::Tensor gathered(
        gathered_is_f16_ ? ov::element::f16 : ov::element::f32,
        {1, seq_len, ngram_num_tables_, static_cast<size_t>(ngram_meta_.cols)});
    fetch_ngram_rows(*reader_, row_indices, hash_out_is_i32_, gathered_is_f16_, gathered);

    post_req_.set_tensor(post_in_ids_name_, ids_tensor);
    post_req_.set_tensor(post_in_hist_name_, hist_tensor);
    post_req_.set_tensor(post_in_gathered_name_, gathered);
    post_req_.infer();

    ov::Tensor new_hist = post_req_.get_tensor(post_out_hist_name_);
    const size_t copy_n = std::min(ngram_hist.size(), new_hist.get_size());
    std::memcpy(ngram_hist.data(), new_hist.data<const int64_t>(), copy_n * sizeof(int64_t));

    return EmbedOutputs{inputs_embeds, post_req_.get_tensor(post_out_embeds_name_)};
}

Qwen4Engine::EmbedOutputs Qwen4Engine::run_embed_decode_step(int64_t token_id,
                                                               std::vector<int64_t>& ngram_hist) {
    dec_token_id_.data<int64_t>()[0] = token_id;
    std::memcpy(dec_ngram_hist_.data<int64_t>(),
                ngram_hist.data(),
                ngram_hist_len_ * sizeof(int64_t));

    text_embed_dec_req_.infer();
    hash_dec_req_.infer();
    fetch_ngram_rows(
        *reader_, hash_dec_req_.get_output_tensor(0), hash_out_is_i32_, gathered_is_f16_, dec_gathered_);
    post_dec_req_.infer();

    ov::Tensor new_hist = post_dec_req_.get_tensor(post_out_hist_name_);
    const size_t copy_n = std::min(ngram_hist.size(), new_hist.get_size());
    std::memcpy(ngram_hist.data(), new_hist.data<const int64_t>(), copy_n * sizeof(int64_t));

    return EmbedOutputs{
        text_embed_dec_req_.get_output_tensor(0),
        post_dec_req_.get_tensor(post_out_embeds_name_),
    };
}

Qwen4Engine::EmbedOutputs Qwen4Engine::run_embed_verify_pair(int64_t tok0,
                                                               int64_t tok1,
                                                               std::vector<int64_t>& ngram_hist) {
    int64_t* ids_ptr = ver_token_ids_.data<int64_t>();
    ids_ptr[0] = tok0;
    ids_ptr[1] = tok1;
    std::memcpy(ver_ngram_hist_.data<int64_t>(),
                ngram_hist.data(),
                ngram_hist_len_ * sizeof(int64_t));

    text_embed_ver_req_.infer();
    hash_ver_req_.infer();
    fetch_ngram_rows(
        *reader_, hash_ver_req_.get_output_tensor(0), hash_out_is_i32_, gathered_is_f16_, ver_gathered_);
    post_ver_req_.infer();

    ov::Tensor new_hist = post_ver_req_.get_tensor(post_out_hist_name_);
    const size_t copy_n = std::min(ngram_hist.size(), new_hist.get_size());
    std::memcpy(ngram_hist.data(), new_hist.data<const int64_t>(), copy_n * sizeof(int64_t));

    return EmbedOutputs{
        text_embed_ver_req_.get_output_tensor(0),
        post_ver_req_.get_tensor(post_out_embeds_name_),
    };
}

ov::Tensor Qwen4Engine::run_text_embed_ids(const int64_t* ids, size_t seq_len) {
    if (seq_len == 1) {
        dec_token_id_.data<int64_t>()[0] = ids[0];
        text_embed_dec_req_.infer();
        return text_embed_dec_req_.get_output_tensor(0);
    }
    if (seq_len == 2 && use_mtp_) {
        int64_t* p = ver_token_ids_.data<int64_t>();
        p[0] = ids[0];
        p[1] = ids[1];
        text_embed_ver_req_.infer();
        return text_embed_ver_req_.get_output_tensor(0);
    }
    ov::Tensor ids_t(ov::element::i64, {1, seq_len}, const_cast<int64_t*>(ids));
    text_embed_req_.set_tensor(text_embed_in_name_, ids_t);
    text_embed_req_.infer();
    return text_embed_req_.get_output_tensor(0);
}

void Qwen4Engine::run_llm_step(const int64_t* token_ids,
                               size_t seq_len,
                               size_t start_pos,
                               size_t total_seq_len,
                               const EmbedOutputs& embeds) {
    if (total_seq_len > mask_buf_.size()) {
        mask_buf_.resize(total_seq_len, 1);
    }

    ov::Tensor mask_tensor(ov::element::i64, {1, total_seq_len}, mask_buf_.data());

    llm_req_.set_tensor(llm_inputs_embeds_name_, embeds.inputs_embeds);
    if (llm_has_ngram_embeds_) {
        llm_req_.set_tensor(llm_ngram_embeds_name_, embeds.ngram_embeds);
    }
    llm_req_.set_tensor(llm_attention_mask_name_, mask_tensor);
    llm_req_.set_tensor(llm_beam_idx_name_, dec_beam_idx_);

    if (llm_has_input_ids_) {
        if (seq_len == 1) {
            dec_token_id_.data<int64_t>()[0] = token_ids[0];
            llm_req_.set_tensor("input_ids", dec_token_id_);
        } else if (seq_len == 2 && use_mtp_) {
            int64_t* p = ver_token_ids_.data<int64_t>();
            p[0] = token_ids[0];
            p[1] = token_ids[1];
            llm_req_.set_tensor("input_ids", ver_token_ids_);
        } else {
            ov::Tensor ids_t(ov::element::i64, {1, seq_len}, const_cast<int64_t*>(token_ids));
            llm_req_.set_tensor("input_ids", ids_t);
        }
    }

    if (seq_len == 1) {
        fill_pos_ids_tensor(dec_pos_ids_, pos_ids_rank_, pos_ids_dim0_, start_pos, 1);
        llm_req_.set_tensor(llm_position_ids_name_, dec_pos_ids_);
    } else if (seq_len == 2 && use_mtp_) {
        fill_pos_ids_tensor(ver_pos_ids_, pos_ids_rank_, pos_ids_dim0_, start_pos, 2);
        llm_req_.set_tensor(llm_position_ids_name_, ver_pos_ids_);
    } else {
        ov::Shape pos_shape =
            (pos_ids_rank_ == 3) ? ov::Shape{pos_ids_dim0_, 1, seq_len} : ov::Shape{1, seq_len};
        ov::Tensor pos_tensor(ov::element::i64, pos_shape);
        fill_pos_ids_tensor(pos_tensor, pos_ids_rank_, pos_ids_dim0_, start_pos, seq_len);
        llm_req_.set_tensor(llm_position_ids_name_, pos_tensor);
    }

    llm_req_.infer();
}

void Qwen4Engine::grow_pa_gqa_pool(size_t min_required_blocks) {
    const size_t cur_blocks = pa_block_mgr_.num_gqa_blocks();
    const size_t max_blocks = config_.pa_max_gqa_blocks;
    if (min_required_blocks <= cur_blocks) {
        return;
    }

    size_t next_blocks = cur_blocks;
    while (next_blocks < min_required_blocks && next_blocks < max_blocks) {
        if (next_blocks > max_blocks / 2) {
            next_blocks = max_blocks;
        } else {
            next_blocks *= 2;
        }
    }
    if (next_blocks < min_required_blocks) {
        next_blocks = std::min(min_required_blocks, max_blocks);
    }

    const bool preserve =
        !pa_block_mgr_.active_gqa_blocks().empty() || pa_block_mgr_.pinned_gqa_block_count() > 0;
    pa_rt_.grow_gqa_pools(llm_req_, next_blocks, preserve);
    pa_block_mgr_.grow_gqa_blocks(next_blocks);

    const double gqa_mib =
        static_cast<double>(pa_rt_.gqa_pool_bytes()) / (1024.0 * 1024.0);
    const std::ios_base::fmtflags old_flags = std::cout.flags();
    const std::streamsize old_prec = std::cout.precision();
    std::cout << std::fixed << std::setprecision(1)
              << "[PagedAttention] Grew GQA block pool: " << cur_blocks
              << " -> " << next_blocks << " blocks (max_ctx="
              << (next_blocks * pa_block_mgr_.block_size())
              << ", gqa_pools=" << gqa_mib << " MiB"
              << ", preserved=" << (preserve ? "yes" : "no") << ")" << std::endl;
    std::cout.flags(old_flags);
    std::cout.precision(old_prec);
}

PagedBlockManager::LaStepPlan Qwen4Engine::run_llm_step_paged(size_t seq_len,
                                                              size_t start_pos,
                                                              bool capture_per_token_la,
                                                              const EmbedOutputs& embeds) {
    const size_t target_tokens = start_pos + seq_len;
    const size_t bsz = pa_block_mgr_.block_size();
    const size_t needed_blocks =
        target_tokens == 0 ? 0 : (target_tokens + bsz - 1) / bsz;

    if (needed_blocks > config_.pa_max_gqa_blocks) {
        throw std::runtime_error(
            "PagedAttention GQA block pool limit exceeded at total_tokens=" +
            std::to_string(target_tokens) + " (max=" +
            std::to_string(config_.pa_max_gqa_blocks * bsz) +
            "). Increase --pa-max-gqa-blocks or PA_MAX_GQA_BLOCKS.");
    }

    if (needed_blocks > pa_block_mgr_.num_gqa_blocks()) {
        grow_pa_gqa_pool(needed_blocks);
    }

    while (!pa_block_mgr_.ensure_gqa_blocks_for(target_tokens)) {
        if (pa_prefix_cache_.evict_lru_for_gqa(pa_block_mgr_)) {
            continue;
        }
        const size_t cur_cap = pa_block_mgr_.num_gqa_blocks();
        const size_t active_cnt = pa_block_mgr_.active_gqa_blocks().size();
        const size_t free_cnt = pa_block_mgr_.free_gqa_block_count();
        const size_t deficit = (needed_blocks > active_cnt) ? (needed_blocks - active_cnt) : 0;
        const size_t extra = (deficit > free_cnt) ? (deficit - free_cnt) : 0;
        const size_t req_cap = cur_cap + extra;
        if (extra > 0 && req_cap <= config_.pa_max_gqa_blocks) {
            grow_pa_gqa_pool(req_cap);
            continue;
        }
        throw std::runtime_error(
            "PagedAttention GQA block pool exhausted at total_tokens=" +
            std::to_string(target_tokens) + " (max=" +
            std::to_string(config_.pa_max_gqa_blocks * bsz) +
            "). Increase --pa-max-gqa-blocks or PA_MAX_GQA_BLOCKS.");
    }

    const size_t needed_la_write = capture_per_token_la ? 2 : 1;
    while (pa_block_mgr_.free_la_write_slots() < needed_la_write) {
        if (!pa_prefix_cache_.evict_lru_for_la(pa_block_mgr_)) {
            break;
        }
    }

    PagedBlockManager::LaStepPlan la_plan = pa_block_mgr_.prepare_la_step(capture_per_token_la);

    const ov::Shape& emb_sh = embeds.inputs_embeds.get_shape();
    const size_t emb_dim = emb_sh.back();
    ov::Tensor flat_embeds(embeds.inputs_embeds.get_element_type(),
                           {seq_len, emb_dim},
                           const_cast<void*>(embeds.inputs_embeds.data()));
    llm_req_.set_input_tensor(pa_rt_.inputs_embeds_port(), flat_embeds);

    if (pa_rt_.has_pos_ids()) {
        ov::Shape pos_shape;
        if (pa_rt_.pos_ids_rank() == 1) {
            pos_shape = {seq_len};
        } else if (pa_rt_.pos_ids_rank() == 2) {
            pos_shape = {pa_rt_.pos_ids_first_dim(), seq_len};
        } else {
            pos_shape = {pa_rt_.pos_ids_first_dim(), 1, seq_len};
        }
        ov::Tensor pos_tensor(ov::element::i64, pos_shape);
        fill_pos_ids_tensor(pos_tensor,
                            pa_rt_.pos_ids_rank(),
                            pa_rt_.pos_ids_first_dim(),
                            start_pos,
                            seq_len);
        llm_req_.set_input_tensor(pa_rt_.pos_ids_port(), pos_tensor);
    }

    if (pa_rt_.has_ngram_input()) {
        const size_t ngram_dim =
            (seq_len > 0) ? (embeds.ngram_embeds.get_size() / seq_len) : emb_dim;
        ov::Shape ngram_shape;
        if (pa_rt_.ngram_input_rank() == 4) {
            ngram_shape = {seq_len, 1, 1, ngram_dim};
        } else if (pa_rt_.ngram_input_rank() == 3) {
            ngram_shape = {1, seq_len, ngram_dim};
        } else {
            ngram_shape = {seq_len, ngram_dim};
        }
        ov::Tensor ngram_view(embeds.ngram_embeds.get_element_type(),
                              ngram_shape,
                              const_cast<void*>(embeds.ngram_embeds.data()));
        llm_req_.set_input_tensor(pa_rt_.ngram_port(), ngram_view);
    }

    pa_rt_.bind_step_metadata(llm_req_,
                              seq_len,
                              start_pos,
                              pa_block_mgr_.active_gqa_blocks(),
                              pa_rt_.has_la_inputs() ? &la_plan : nullptr);
    llm_req_.infer();
    return la_plan;
}

void Qwen4Engine::run_mtp_step(const ov::Tensor& hc_hidden,
                               const int64_t* shifted_ids,
                               size_t seq_len,
                               size_t start_pos,
                               size_t total_mask_len) {
    if (total_mask_len > mask_buf_.size()) {
        mask_buf_.resize(total_mask_len, 1);
    }

    ov::Tensor shifted_embeds = run_text_embed_ids(shifted_ids, seq_len);
    mtp_req_.set_tensor(mtp_in_hidden_name_, as_3d_hc_view(hc_hidden));
    mtp_req_.set_tensor(mtp_in_embeds_name_, shifted_embeds);

    if (mtp_has_input_ids_) {
        if (seq_len == 1) {
            dec_token_id_.data<int64_t>()[0] = shifted_ids[0];
            mtp_req_.set_tensor("input_ids", dec_token_id_);
        } else if (seq_len == 2) {
            int64_t* p = ver_token_ids_.data<int64_t>();
            p[0] = shifted_ids[0];
            p[1] = shifted_ids[1];
            mtp_req_.set_tensor("input_ids", ver_token_ids_);
        } else {
            ov::Tensor ids_t(ov::element::i64, {1, seq_len}, const_cast<int64_t*>(shifted_ids));
            mtp_req_.set_tensor("input_ids", ids_t);
        }
    }

    if (mtp_has_mask_) {
        ov::Tensor mask_tensor(ov::element::i64, {1, total_mask_len}, mask_buf_.data());
        mtp_req_.set_tensor(mtp_in_mask_name_, mask_tensor);
    }
    if (mtp_has_beam_idx_) {
        mtp_req_.set_tensor(mtp_in_beam_name_, dec_beam_idx_);
    }
    if (mtp_has_pos_ids_) {
        if (seq_len == 1) {
            fill_pos_ids_tensor(
                mtp_pos_ids_1_, mtp_pos_ids_rank_, mtp_pos_ids_dim0_, start_pos, 1);
            mtp_req_.set_tensor(mtp_in_pos_name_, mtp_pos_ids_1_);
        } else if (seq_len == 2) {
            fill_pos_ids_tensor(
                mtp_pos_ids_2_, mtp_pos_ids_rank_, mtp_pos_ids_dim0_, start_pos, 2);
            mtp_req_.set_tensor(mtp_in_pos_name_, mtp_pos_ids_2_);
        } else {
            ov::Shape pos_shape = (mtp_pos_ids_rank_ == 3)
                                      ? ov::Shape{mtp_pos_ids_dim0_, 1, seq_len}
                                      : ov::Shape{1, seq_len};
            ov::Tensor pos_tensor(ov::element::i64, pos_shape);
            fill_pos_ids_tensor(
                pos_tensor, mtp_pos_ids_rank_, mtp_pos_ids_dim0_, start_pos, seq_len);
            mtp_req_.set_tensor(mtp_in_pos_name_, pos_tensor);
        }
    }

    mtp_req_.infer();
}

size_t Qwen4Engine::snapshot_gdn_states() {
    auto states = llm_req_.query_state();
    const size_t count = std::min(states.size(), llm_state_meta_.size());
    size_t total_bytes = 0;
    for (size_t i = 0; i < count; ++i) {
        if (llm_state_meta_[i].is_kv_cache) {
            continue;
        }
        ov::Tensor src = states[i].get_state();
        const ov::element::Type etype = src.get_element_type();
        const ov::Shape& sh = src.get_shape();
        if (!gdn_snap_bufs_[i] || gdn_snap_bufs_[i].get_element_type() != etype ||
            gdn_snap_bufs_[i].get_shape() != sh) {
            gdn_snap_bufs_[i] = ov::Tensor(etype, sh);
        }
        const size_t bytes = src.get_byte_size();
        if (bytes > 0) {
            src.copy_to(gdn_snap_bufs_[i]);
            total_bytes += bytes;
        }
    }
    return total_bytes;
}

void Qwen4Engine::rollback_llm_states(size_t target_len) {
    slice_request_kv_states(
        llm_req_, llm_state_meta_, target_len, kv_tmp_full_bufs_, kv_tmp_sliced_bufs_);
    auto states = llm_req_.query_state();
    const size_t count = std::min(states.size(), llm_state_meta_.size());
    for (size_t i = 0; i < count; ++i) {
        if (!llm_state_meta_[i].is_kv_cache && gdn_snap_bufs_[i]) {
            states[i].set_state(gdn_snap_bufs_[i]);
        }
    }
}

int64_t Qwen4Engine::sample_logits_tensor(const ov::Tensor& logits_tensor,
                                          size_t seq_idx,
                                          float temperature,
                                          float top_p,
                                          std::vector<float>* out_probs) {
    size_t seq_len = 0;
    size_t vocab_size = 0;
    get_logits_seq_vocab(logits_tensor.get_shape(), seq_len, vocab_size);
    if (seq_idx >= seq_len || vocab_size == 0) {
        throw std::runtime_error("Unexpected logits tensor shape " +
                                 logits_tensor.get_shape().to_string() + " for seq_idx=" +
                                 std::to_string(seq_idx));
    }
    const size_t offset = seq_idx * vocab_size;
    const bool is_f16 = (logits_tensor.get_element_type() == ov::element::f16);

    if (temperature <= 1e-5f) {
        if (out_probs != nullptr) {
            out_probs->clear();
        }
        if (is_f16) {
            const uint16_t* ptr = reinterpret_cast<const uint16_t*>(logits_tensor.data()) + offset;
            return static_cast<int64_t>(argmax_f16_bits(ptr, vocab_size));
        }
        const float* ptr = logits_tensor.data<const float>() + offset;
        return static_cast<int64_t>(argmax_f32(ptr, vocab_size));
    }

    std::vector<float> local_probs;
    std::vector<float>& probs = (out_probs != nullptr) ? *out_probs : local_probs;
    compute_probs_from_logits(logits_tensor, seq_idx, temperature, top_p, probs);
    return sample_from_probs(probs);
}

bool Qwen4Engine::verify_speculative_token(const ov::Tensor& target_logits,
                                          size_t seq_idx,
                                          int64_t draft_tok,
                                          const std::vector<float>& draft_probs,
                                          float temperature,
                                          float top_p,
                                          int64_t& out_verified_tok) {
    if (temperature <= 1e-5f || draft_probs.empty()) {
        out_verified_tok = sample_logits_tensor(target_logits, seq_idx, temperature, top_p);
        return out_verified_tok == draft_tok;
    }

    std::vector<float> target_probs;
    compute_probs_from_logits(target_logits, seq_idx, temperature, top_p, target_probs);
    const size_t vocab_size = target_probs.size();
    if (draft_tok < 0 || static_cast<size_t>(draft_tok) >= vocab_size ||
        draft_probs.size() != vocab_size) {
        out_verified_tok = sample_from_probs(target_probs);
        return out_verified_tok == draft_tok;
    }

    const float p_d = target_probs[static_cast<size_t>(draft_tok)];
    const float q_d = draft_probs[static_cast<size_t>(draft_tok)];
    const float alpha = (q_d > 0.0f) ? std::min(1.0f, p_d / q_d) : (p_d > 0.0f ? 1.0f : 0.0f);

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    if (dist(thread_rng()) < alpha) {
        out_verified_tok = draft_tok;
        return true;
    }

    double res_sum = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        const float r = std::max(0.0f, target_probs[i] - draft_probs[i]);
        target_probs[i] = r;
        res_sum += static_cast<double>(r);
    }
    if (res_sum <= 1e-12) {
        compute_probs_from_logits(target_logits, seq_idx, temperature, top_p, target_probs);
    }
    out_verified_tok = sample_from_probs(target_probs);
    return false;
}

int64_t Qwen4Engine::sample_last_logits(float temperature, float top_p) {
    ov::Tensor logits_tensor = llm_req_.get_tensor(llm_logits_name_);
    size_t seq_len = 0;
    size_t vocab_size = 0;
    get_logits_seq_vocab(logits_tensor.get_shape(), seq_len, vocab_size);
    if (seq_len == 0 || vocab_size == 0) {
        throw std::runtime_error("Unexpected logits tensor shape " +
                                 logits_tensor.get_shape().to_string());
    }
    return sample_logits_tensor(logits_tensor, seq_len - 1, temperature, top_p);
}

GenerationResult Qwen4Engine::generate(const GenerationRequest& req,
                                       const std::function<bool(const StreamTokenEvent&)>& on_event) {
    std::lock_guard<std::mutex> lock(engine_mutex_);

    const auto t_start = std::chrono::steady_clock::now();

    ChatFormatOptions fmt_opts;
    fmt_opts.reasoning_effort =
        req.reasoning_effort.empty() ? config_.default_reasoning_effort : req.reasoning_effort;
    fmt_opts.enable_thinking = req.enable_thinking;
    fmt_opts.preserve_thinking = req.preserve_thinking;
    const FormattedPrompt fp = format_chat_prompt(req.messages, req.tools, fmt_opts);
    std::vector<int64_t> tokens = tokenize_unlocked(fp.prompt);
    const size_t prompt_len = tokens.size();
    if (prompt_len == 0) {
        throw std::runtime_error("Prompt tokenized to 0 tokens");
    }

    const size_t min_prefix_tokens =
        use_paged_attention_ ? pa_prefix_cache_.min_prefix_tokens()
                             : prefix_cache_.min_prefix_tokens();

    // Detect Tier 1 system + tools prefix boundary S
    size_t tier1_end = 0;
    if (config_.enable_prefix_cache && fp.system_prefix_char_end > 0) {
        std::vector<int64_t> sys_toks = tokenize_unlocked(fp.prompt.substr(0, fp.system_prefix_char_end));
        if (sys_toks.size() >= min_prefix_tokens &&
            sys_toks.size() < prompt_len &&
            std::equal(sys_toks.begin(), sys_toks.end(), tokens.begin())) {
            tier1_end = sys_toks.size();
        } else if (im_end_token_id_ >= 0) {
            for (size_t i = 0; i + 1 < prompt_len; ++i) {
                if (tokens[i] == im_end_token_id_) {
                    size_t cand = i + 1;
                    if (cand < prompt_len && detokenize_unlocked({tokens[cand]}) == "\n") {
                        ++cand;
                    }
                    if (cand >= min_prefix_tokens && cand < prompt_len) {
                        tier1_end = cand;
                    }
                    break;
                }
            }
        }
    }
    if (use_paged_attention_ && tier1_end > 0) {
        const size_t bsz = pa_block_mgr_.block_size();
        tier1_end = (tier1_end / bsz) * bsz;
        if (tier1_end < min_prefix_tokens) {
            tier1_end = 0;
        }
    }

    const uint64_t tier1_group_hash =
        (tier1_end > 0) ? HybridPrefixCache::hash_tokens(tokens.data(), tier1_end) : 0ULL;

    // Look up longest matching cached prefix L < prompt_len
    std::vector<int64_t> ngram_hist(ngram_hist_len_, 0);
    size_t cached_len = 0;
    size_t state_token_count = 0;

    bool req_use_mtp = use_mtp_;
    size_t mtp_state_len = 0;
    ov::Tensor last_hc_hidden;

    if (!use_paged_attention_) {
        if (const PrefixEntry* hit = prefix_cache_.find_longest_match(tokens)) {
            cached_len = hit->token_ids.size();
            HybridPrefixCache::restore_states(llm_req_, *hit);
            const size_t copy_n = std::min(ngram_hist.size(), hit->ngram_history.size());
            std::memcpy(ngram_hist.data(), hit->ngram_history.data(), copy_n * sizeof(int64_t));
            state_token_count = cached_len;

            if (req_use_mtp) {
                if (hit->has_mtp_state && hit->last_hc_hidden && cached_len >= 1) {
                    HybridPrefixCache::restore_state_list(
                        mtp_req_, hit->mtp_state_names, hit->mtp_state_tensors);
                    mtp_state_len = cached_len - 1;
                    last_hc_hidden = hit->last_hc_hidden;
                } else {
                    req_use_mtp = false;
                }
            }
        } else {
            llm_req_.reset_state();
            if (req_use_mtp) {
                mtp_req_.reset_state();
            }
        }
    } else {
        if (const PagedPrefixEntry* hit = pa_prefix_cache_.find_longest_match(tokens)) {
            cached_len = hit->token_ids.size();
            pa_block_mgr_.restore_prefix(hit->gqa_blocks, cached_len, hit->la_slot);
            const size_t copy_n = std::min(ngram_hist.size(), hit->ngram_history.size());
            std::memcpy(ngram_hist.data(), hit->ngram_history.data(), copy_n * sizeof(int64_t));
            state_token_count = cached_len;

            if (req_use_mtp) {
                if (hit->has_mtp_state && hit->last_hc_hidden && cached_len >= 1) {
                    HybridPrefixCache::restore_state_list(
                        mtp_req_, hit->mtp_state_names, hit->mtp_state_tensors);
                    mtp_state_len = cached_len - 1;
                    last_hc_hidden = hit->last_hc_hidden;
                } else {
                    req_use_mtp = false;
                }
            }
        } else {
            pa_block_mgr_.reset();
            if (req_use_mtp) {
                mtp_req_.reset_state();
            }
        }
    }

    auto elapsed_ms = [](const std::chrono::steady_clock::time_point& a,
                         const std::chrono::steady_clock::time_point& b) -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    double embed_disk_ms = 0.0;
    double gpu_prefill_ms = 0.0;
    double mtp_prefill_ms = 0.0;

    if (use_paged_attention_) {
        const size_t bsz = pa_block_mgr_.block_size();
        const size_t prompt_blocks = (prompt_len + bsz - 1) / bsz;
        if (prompt_blocks > config_.pa_max_gqa_blocks) {
            throw std::runtime_error(
                "PagedAttention GQA block pool limit exceeded at total_tokens=" +
                std::to_string(prompt_len) + " (max=" +
                std::to_string(config_.pa_max_gqa_blocks * bsz) +
                "). Increase --pa-max-gqa-blocks or PA_MAX_GQA_BLOCKS.");
        }
        if (prompt_blocks > pa_block_mgr_.num_gqa_blocks()) {
            grow_pa_gqa_pool(prompt_blocks);
        }
    }

    auto prefill_range = [&](size_t begin_idx, size_t end_idx) {
        if (end_idx <= begin_idx) {
            return;
        }
        const size_t chunk_cap =
            (config_.prefill_chunk_size > 0) ? config_.prefill_chunk_size : (end_idx - begin_idx);
        for (size_t c_begin = begin_idx; c_begin < end_idx; c_begin += chunk_cap) {
            const size_t c_end = std::min(end_idx, c_begin + chunk_cap);
            const size_t c_len = c_end - c_begin;

            const auto t0 = std::chrono::steady_clock::now();
            EmbedOutputs embeds = run_embed_prefill(tokens.data() + c_begin, c_len, ngram_hist);
            const auto t1 = std::chrono::steady_clock::now();
            if (use_paged_attention_) {
                PagedBlockManager::LaStepPlan la_plan =
                    run_llm_step_paged(c_len, c_begin, /*capture_per_token_la=*/false, embeds);
                pa_block_mgr_.commit_la_slot(la_plan.write_slot_0);
                pa_block_mgr_.commit_gqa_len(c_end);
            } else {
                run_llm_step(tokens.data() + c_begin, c_len, c_begin, c_end, embeds);
            }
            const auto t2 = std::chrono::steady_clock::now();

            embed_disk_ms += elapsed_ms(t0, t1);
            gpu_prefill_ms += elapsed_ms(t1, t2);
            state_token_count = c_end;

            if (req_use_mtp) {
                ov::Tensor hc_chunk = llm_req_.get_tensor(llm_hc_hidden_name_);
                ov::Tensor chunk_last_hc = extract_hc_slice(hc_chunk, c_len - 1, 1);

                const auto tm0 = std::chrono::steady_clock::now();
                if (c_begin == 0) {
                    if (c_len >= 2) {
                        ov::Tensor hc_for_mtp = extract_hc_slice(hc_chunk, 0, c_len - 1);
                        run_mtp_step(
                            hc_for_mtp, tokens.data() + 1, c_len - 1, 0, c_len - 1);
                        mtp_state_len = c_len - 1;
                    }
                } else if (mtp_state_len == c_begin - 1 && last_hc_hidden) {
                    ov::Tensor hc_for_mtp =
                        (c_len == 1)
                            ? last_hc_hidden
                            : concat_hc_tensors(last_hc_hidden,
                                                extract_hc_slice(hc_chunk, 0, c_len - 1));
                    run_mtp_step(
                        hc_for_mtp, tokens.data() + c_begin, c_len, c_begin - 1, c_end - 1);
                    mtp_state_len = c_end - 1;
                }
                const auto tm1 = std::chrono::steady_clock::now();
                mtp_prefill_ms += elapsed_ms(tm0, tm1);
                last_hc_hidden = std::move(chunk_last_hc);
            }
        }
    };

    if (config_.enable_prefix_cache && tier1_end > cached_len && tier1_end < prompt_len) {
        prefill_range(cached_len, tier1_end);

        if (!use_paged_attention_) {
            PrefixEntry t1_entry;
            t1_entry.token_ids.assign(
                tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(tier1_end));
            t1_entry.state_tensors =
                HybridPrefixCache::capture_states(llm_req_, t1_entry.state_names, t1_entry.byte_size);
            t1_entry.ngram_history = ngram_hist;
            if (req_use_mtp && mtp_state_len == tier1_end - 1 && last_hc_hidden) {
                size_t mtp_bytes = 0;
                t1_entry.mtp_state_tensors =
                    HybridPrefixCache::capture_states(mtp_req_, t1_entry.mtp_state_names, mtp_bytes);
                t1_entry.last_hc_hidden = last_hc_hidden;
                t1_entry.has_mtp_state = true;
                t1_entry.byte_size += mtp_bytes + t1_entry.last_hc_hidden.get_byte_size();
            }
            t1_entry.is_tier1_static = true;
            t1_entry.tier1_group_hash = tier1_group_hash;
            prefix_cache_.insert(std::move(t1_entry));
        } else {
            PagedPrefixEntry t1_entry;
            t1_entry.token_ids.assign(
                tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(tier1_end));
            const size_t nblocks = tier1_end / pa_block_mgr_.block_size();
            const auto& active_blocks = pa_block_mgr_.active_gqa_blocks();
            if (active_blocks.size() >= nblocks) {
                t1_entry.gqa_blocks.assign(
                    active_blocks.begin(),
                    active_blocks.begin() + static_cast<std::ptrdiff_t>(nblocks));
                t1_entry.la_slot = pa_block_mgr_.current_la_slot();
                t1_entry.ngram_history = ngram_hist;
                if (req_use_mtp && mtp_state_len == tier1_end - 1 && last_hc_hidden) {
                    t1_entry.mtp_state_tensors = HybridPrefixCache::capture_states(
                        mtp_req_, t1_entry.mtp_state_names, t1_entry.mtp_bytes);
                    t1_entry.last_hc_hidden = last_hc_hidden;
                    t1_entry.has_mtp_state = true;
                    t1_entry.mtp_bytes += t1_entry.last_hc_hidden.get_byte_size();
                }
                t1_entry.is_tier1_static = true;
                t1_entry.tier1_group_hash = tier1_group_hash;
                pa_prefix_cache_.insert(std::move(t1_entry), pa_block_mgr_);
            }
        }

        prefill_range(tier1_end, prompt_len);
    } else {
        prefill_range(cached_len, prompt_len);
    }

    int64_t next_tok = sample_last_logits(req.temperature, req.top_p);

    int64_t draft_tok = 0;
    bool has_draft = false;
    std::vector<float> draft_probs;

    double mtp_snap_ms = 0.0;
    double mtp_llm2_ms = 0.0;
    double mtp_draft_ms = 0.0;
    double mtp_rb_ms = 0.0;
    double mtp_llm_rec_ms = 0.0;
    size_t mtp_snap_bytes_last = 0;
    size_t mtp_draft_calls = 0;
    size_t mtp_llm_rec_calls = 0;

    if (req_use_mtp && (req.ignore_eos || stop_token_ids_.count(next_tok) == 0) &&
        req.max_tokens > 1 && mtp_state_len == prompt_len - 1 && last_hc_hidden) {
        const auto tm0 = std::chrono::steady_clock::now();
        run_mtp_step(last_hc_hidden, &next_tok, 1, prompt_len - 1, prompt_len);
        mtp_state_len = prompt_len;
        draft_tok = sample_logits_tensor(
            mtp_req_.get_tensor(mtp_out_logits_name_),
            0,
            req.temperature,
            req.top_p,
            (req.temperature > 1e-5f) ? &draft_probs : nullptr);
        const auto tm1 = std::chrono::steady_clock::now();
        mtp_prefill_ms += elapsed_ms(tm0, tm1);
        has_draft = true;
    }

    const bool has_tools = req.tools.is_array() && !req.tools.empty();
    ToolCallStreamParser stream_parser(has_tools, fp.starts_in_thinking);

    GenerationResult result;
    result.prompt_tokens = prompt_len;
    result.cached_prefix_tokens = cached_len;
    result.embed_disk_ms = embed_disk_ms;
    result.gpu_prefill_ms = gpu_prefill_ms;
    result.finish_reason = "length";

    std::vector<int64_t> generated_ids;
    generated_ids.reserve(static_cast<size_t>(std::max(1, req.max_tokens)));
    IncrementalDetokenizer inc_detok(
        [this](const std::vector<int64_t>& ids) { return detokenize_unlocked(ids); });
    TailStopMatcher stop_matcher(req.stop);
    bool aborted = false;

    auto emit_token = [&](int64_t tok) -> bool {
        if (!req.ignore_eos && stop_token_ids_.count(tok) > 0) {
            result.finish_reason = "stop";
            return true;
        }

        generated_ids.push_back(tok);
        tokens.push_back(tok);

        std::string delta_text = inc_detok.push(tok);
        const bool hit_stop_str = stop_matcher.check_and_trim(delta_text);

        if (detok_strips_think_tags_) {
            if (tok == think_close_token_id_) {
                delta_text += "</think>";
            } else if (tok == think_open_token_id_) {
                delta_text += "<think>";
            }
        }

        if (!delta_text.empty()) {
            StreamParseDelta parsed = stream_parser.feed(delta_text);
            if (!parsed.reasoning_delta.empty() || !parsed.content_delta.empty() ||
                !parsed.completed_tool_calls.empty()) {
                result.reasoning_content += parsed.reasoning_delta;
                result.content += parsed.content_delta;
                for (const auto& tc : parsed.completed_tool_calls) {
                    result.tool_calls.push_back(tc);
                }
                if (on_event) {
                    StreamTokenEvent ev{
                        parsed.reasoning_delta,
                        parsed.content_delta,
                        std::move(parsed.completed_tool_calls),
                    };
                    if (!on_event(ev)) {
                        aborted = true;
                        return true;
                    }
                }
            }
        }

        if (hit_stop_str) {
            result.finish_reason = "stop";
            return true;
        }
        if (static_cast<int>(generated_ids.size()) >= req.max_tokens) {
            return true;
        }
        return false;
    };

    const auto t_dec_start = std::chrono::steady_clock::now();

    bool done = emit_token(next_tok);
    ov::Tensor pending_accept_hc0;

    struct PendingPaCheckpoint {
        bool valid = false;
        size_t token_len = 0;
        std::vector<int32_t> gqa_blocks;
        int32_t la_slot = PagedBlockManager::ZERO_LA_SLOT;
        std::vector<int64_t> ngram_history;
        ov::Tensor last_hc_hidden;
        ov::Tensor accept_hc0;
    } pending_pa_t2;

    struct PendingPaGuard {
        PagedBlockManager& mgr;
        PendingPaCheckpoint& cp;
        ~PendingPaGuard() { release(); }
        void release() {
            if (cp.valid) {
                mgr.unpin_gqa_blocks(cp.gqa_blocks);
                mgr.unpin_la_slot(cp.la_slot);
                cp.valid = false;
                cp.gqa_blocks.clear();
                cp.la_slot = PagedBlockManager::ZERO_LA_SLOT;
            }
        }
    } pending_pa_guard{pa_block_mgr_, pending_pa_t2};

    auto record_pa_boundary = [&](size_t boundary_len,
                                  int32_t la_slot_at_b,
                                  const std::vector<int64_t>& hist_at_b,
                                  const ov::Tensor& hc_last,
                                  const ov::Tensor& hc0_if_pair) {
        if (!use_paged_attention_ || !config_.enable_prefix_cache ||
            pa_prefix_cache_.max_bytes() == 0) {
            return;
        }
        const size_t bsz = pa_block_mgr_.block_size();
        if (bsz == 0 || (boundary_len % bsz) != 0 ||
            boundary_len < pa_prefix_cache_.min_prefix_tokens() ||
            boundary_len <= cached_len || boundary_len == tier1_end) {
            return;
        }
        const size_t nblocks = boundary_len / bsz;
        const auto& active = pa_block_mgr_.active_gqa_blocks();
        if (active.size() < nblocks) {
            return;
        }

        pending_pa_guard.release();
        if (la_slot_at_b > PagedBlockManager::ZERO_LA_SLOT) {
            while (pa_block_mgr_.unpinned_non_zero_la_slots() < 4) {
                if (!pa_prefix_cache_.evict_lru_for_la(pa_block_mgr_)) {
                    break;
                }
            }
            if (pa_block_mgr_.unpinned_non_zero_la_slots() < 4) {
                return;
            }
        }

        pending_pa_t2.token_len = boundary_len;
        pending_pa_t2.gqa_blocks.assign(
            active.begin(), active.begin() + static_cast<std::ptrdiff_t>(nblocks));
        pending_pa_t2.la_slot = la_slot_at_b;
        pending_pa_t2.ngram_history = hist_at_b;
        pending_pa_t2.last_hc_hidden = hc_last;
        pending_pa_t2.accept_hc0 = hc0_if_pair;
        pa_block_mgr_.pin_gqa_blocks(pending_pa_t2.gqa_blocks);
        pa_block_mgr_.pin_la_slot(pending_pa_t2.la_slot);
        pending_pa_t2.valid = true;
    };

    if (use_paged_attention_ && config_.enable_prefix_cache) {
        ov::Tensor hc_for_b = last_hc_hidden;
        if (!hc_for_b && (prompt_len % pa_block_mgr_.block_size()) == 0) {
            // Even with MTP off, req_use_mtp is false so hc_for_b stays empty safely
        }
        record_pa_boundary(prompt_len, pa_block_mgr_.current_la_slot(), ngram_hist, hc_for_b, {});
    }

    auto finish_pair_draft = [&](const ov::Tensor& hc_pair,
                                 size_t cur_pos,
                                 int64_t tok0,
                                 int64_t tok1) {
        if (!done) {
            const int64_t mtp_ids[2] = {tok0, tok1};
            const auto td0 = std::chrono::steady_clock::now();
            run_mtp_step(hc_pair, mtp_ids, 2, cur_pos, cur_pos + 2);
            mtp_state_len = cur_pos + 2;
            draft_tok = sample_logits_tensor(
                mtp_req_.get_tensor(mtp_out_logits_name_),
                0,
                req.temperature,
                req.top_p,
                (req.temperature > 1e-5f) ? &draft_probs : nullptr);
            const auto td1 = std::chrono::steady_clock::now();
            mtp_draft_ms += elapsed_ms(td0, td1);
            ++mtp_draft_calls;
            has_draft = true;
            next_tok = tok1;
        } else {
            if (config_.enable_prefix_cache) {
                pending_accept_hc0 = extract_hc_slice(hc_pair, 0, 1);
            }
            has_draft = false;
        }
    };

    while (!done && static_cast<int>(generated_ids.size()) < req.max_tokens) {
        const bool can_spec =
            req_use_mtp && has_draft && (req.ignore_eos || stop_token_ids_.count(draft_tok) == 0);

        if (can_spec) {
            const size_t cur_pos = state_token_count;
            if (!use_paged_attention_) {
                const auto ts0 = std::chrono::steady_clock::now();
                mtp_snap_bytes_last = snapshot_gdn_states();
                const auto ts1 = std::chrono::steady_clock::now();
                mtp_snap_ms += elapsed_ms(ts0, ts1);
            }
            std::vector<int64_t> hist_snap = ngram_hist;

            const auto tl2_0 = std::chrono::steady_clock::now();
            EmbedOutputs ver_embeds = run_embed_verify_pair(next_tok, draft_tok, ngram_hist);
            PagedBlockManager::LaStepPlan la_plan;
            if (use_paged_attention_) {
                la_plan = run_llm_step_paged(
                    2, cur_pos, /*capture_per_token_la=*/true, ver_embeds);
            } else {
                const int64_t pair_ids[2] = {next_tok, draft_tok};
                run_llm_step(pair_ids, 2, cur_pos, cur_pos + 2, ver_embeds);
            }
            const auto tl2_1 = std::chrono::steady_clock::now();
            mtp_llm2_ms += elapsed_ms(tl2_0, tl2_1);

            ov::Tensor logits_pair = llm_req_.get_tensor(llm_logits_name_);
            int64_t verified_tok = 0;
            const bool accepted = verify_speculative_token(
                logits_pair, 0, draft_tok, draft_probs, req.temperature, req.top_p, verified_tok);
            ++result.mtp_total;
            ++mtp_drafted_total_;

            if (accepted) {
                if (use_paged_attention_) {
                    pa_block_mgr_.commit_la_slot(la_plan.write_slot_1);
                    pa_block_mgr_.commit_gqa_len(cur_pos + 2);
                }
                state_token_count = cur_pos + 2;

                ++result.mtp_accepted;
                ++mtp_accepted_total_;

                const int64_t bonus_tok =
                    sample_logits_tensor(logits_pair, 1, req.temperature, req.top_p);
                ov::Tensor hc_pair = llm_req_.get_tensor(llm_hc_hidden_name_);
                if (config_.enable_prefix_cache) {
                    last_hc_hidden = extract_hc_slice(hc_pair, 1, 1);
                }

                done = emit_token(verified_tok);
                if (!done) {
                    done = emit_token(bonus_tok);
                }
                finish_pair_draft(hc_pair, cur_pos, verified_tok, bonus_tok);

                if (use_paged_attention_ && config_.enable_prefix_cache) {
                    const size_t bsz = pa_block_mgr_.block_size();
                    if (((cur_pos + 2) % bsz) == 0 && (cur_pos + 2) <= tokens.size()) {
                        record_pa_boundary(cur_pos + 2,
                                           la_plan.write_slot_1,
                                           ngram_hist,
                                           last_hc_hidden,
                                           extract_hc_slice(hc_pair, 0, 1));
                    } else if (((cur_pos + 1) % bsz) == 0 && (cur_pos + 1) <= tokens.size()) {
                        std::vector<int64_t> hist_tok0 = hist_snap;
                        if (!hist_tok0.empty()) {
                            for (size_t i = 0; i + 1 < hist_tok0.size(); ++i) {
                                hist_tok0[i] = hist_snap[i + 1];
                            }
                            hist_tok0.back() = next_tok;
                        }
                        record_pa_boundary(cur_pos + 1,
                                           la_plan.write_slot_0,
                                           hist_tok0,
                                           extract_hc_slice(hc_pair, 0, 1),
                                           {});
                    }
                }
            } else if (use_paged_attention_) {
                // Zero-copy O(1) rollback: select post-token-0 LA slot and shrink GQA blocks
                pa_block_mgr_.commit_la_slot(la_plan.write_slot_0);
                pa_block_mgr_.rollback_gqa_to(cur_pos + 1);
                state_token_count = cur_pos + 1;

                if (!ngram_hist.empty()) {
                    for (size_t i = 0; i + 1 < ngram_hist.size(); ++i) {
                        ngram_hist[i] = hist_snap[i + 1];
                    }
                    ngram_hist.back() = next_tok;
                }

                const int64_t fed_tok = next_tok;
                ov::Tensor hc_0 =
                    extract_hc_slice(llm_req_.get_tensor(llm_hc_hidden_name_), 0, 1);
                if (config_.enable_prefix_cache) {
                    last_hc_hidden = hc_0;
                }

                done = emit_token(verified_tok);
                if (!done) {
                    const auto td0 = std::chrono::steady_clock::now();
                    run_mtp_step(hc_0, &verified_tok, 1, cur_pos, cur_pos + 1);
                    mtp_state_len = cur_pos + 1;
                    draft_tok = sample_logits_tensor(
                        mtp_req_.get_tensor(mtp_out_logits_name_),
                        0,
                        req.temperature,
                        req.top_p,
                        (req.temperature > 1e-5f) ? &draft_probs : nullptr);
                    const auto td1 = std::chrono::steady_clock::now();
                    mtp_draft_ms += elapsed_ms(td0, td1);
                    ++mtp_draft_calls;
                    has_draft = true;
                    next_tok = verified_tok;
                } else {
                    has_draft = false;
                }
                (void)fed_tok;
                if (use_paged_attention_ && config_.enable_prefix_cache &&
                    (cur_pos + 1) <= tokens.size()) {
                    record_pa_boundary(
                        cur_pos + 1, la_plan.write_slot_0, ngram_hist, hc_0, {});
                }
            } else {
                state_token_count = cur_pos + 2;
                done = emit_token(verified_tok);
                if (done) {
                    if (!aborted && config_.enable_prefix_cache &&
                        cur_pos >= prefix_cache_.min_prefix_tokens() &&
                        cur_pos > cached_len &&
                        cur_pos != tier1_end) {
                        const auto tr0 = std::chrono::steady_clock::now();
                        rollback_llm_states(cur_pos);
                        const auto tr1 = std::chrono::steady_clock::now();
                        mtp_rb_ms += elapsed_ms(tr0, tr1);
                        ngram_hist = std::move(hist_snap);
                        state_token_count = cur_pos;
                    } else {
                        // Do not capture unrolled-back speculative state in Tier 2
                        state_token_count = 0;
                    }
                    has_draft = false;
                } else {
                    const auto tr0 = std::chrono::steady_clock::now();
                    rollback_llm_states(cur_pos);
                    const auto tr1 = std::chrono::steady_clock::now();
                    mtp_rb_ms += elapsed_ms(tr0, tr1);
                    ngram_hist = std::move(hist_snap);
                    state_token_count = cur_pos;

                    const auto tlr0 = std::chrono::steady_clock::now();
                    EmbedOutputs rec_embeds =
                        run_embed_verify_pair(next_tok, verified_tok, ngram_hist);
                    const int64_t rec_ids[2] = {next_tok, verified_tok};
                    run_llm_step(rec_ids, 2, cur_pos, cur_pos + 2, rec_embeds);
                    const auto tlr1 = std::chrono::steady_clock::now();
                    mtp_llm_rec_ms += elapsed_ms(tlr0, tlr1);
                    ++mtp_llm_rec_calls;
                    state_token_count = cur_pos + 2;

                    ov::Tensor rec_logits = llm_req_.get_tensor(llm_logits_name_);
                    const int64_t bonus_tok =
                        sample_logits_tensor(rec_logits, 1, req.temperature, req.top_p);
                    ov::Tensor hc_pair = llm_req_.get_tensor(llm_hc_hidden_name_);
                    if (config_.enable_prefix_cache) {
                        last_hc_hidden = extract_hc_slice(hc_pair, 1, 1);
                    }

                    done = emit_token(bonus_tok);
                    finish_pair_draft(hc_pair, cur_pos, verified_tok, bonus_tok);
                }
            }
        } else {
            const size_t cur_pos = state_token_count;
            EmbedOutputs dec_embeds = run_embed_decode_step(next_tok, ngram_hist);
            if (use_paged_attention_) {
                PagedBlockManager::LaStepPlan la_plan = run_llm_step_paged(
                    1, cur_pos, /*capture_per_token_la=*/false, dec_embeds);
                pa_block_mgr_.commit_la_slot(la_plan.write_slot_0);
                pa_block_mgr_.commit_gqa_len(cur_pos + 1);
            } else {
                run_llm_step(&next_tok, 1, cur_pos, cur_pos + 1, dec_embeds);
            }
            state_token_count = cur_pos + 1;

            const int64_t sampled = sample_logits_tensor(
                llm_req_.get_tensor(llm_logits_name_), 0, req.temperature, req.top_p);

            ov::Tensor hc_1;
            if (req_use_mtp) {
                hc_1 = llm_req_.get_tensor(llm_hc_hidden_name_);
                if (config_.enable_prefix_cache) {
                    last_hc_hidden = extract_hc_slice(hc_1, 0, 1);
                }
            }

            done = emit_token(sampled);
            next_tok = sampled;

            if (!done && req_use_mtp) {
                const auto td0 = std::chrono::steady_clock::now();
                run_mtp_step(hc_1, &next_tok, 1, cur_pos, cur_pos + 1);
                mtp_state_len = cur_pos + 1;
                draft_tok = sample_logits_tensor(
                    mtp_req_.get_tensor(mtp_out_logits_name_),
                    0,
                    req.temperature,
                    req.top_p,
                    (req.temperature > 1e-5f) ? &draft_probs : nullptr);
                const auto td1 = std::chrono::steady_clock::now();
                mtp_draft_ms += elapsed_ms(td0, td1);
                ++mtp_draft_calls;
                has_draft = true;
            } else {
                has_draft = false;
            }

            if (use_paged_attention_ && config_.enable_prefix_cache &&
                (cur_pos + 1) <= tokens.size()) {
                record_pa_boundary(cur_pos + 1,
                                   pa_block_mgr_.current_la_slot(),
                                   ngram_hist,
                                   last_hc_hidden,
                                   {});
            }
        }
    }

    if (!aborted) {
        StreamParseDelta tail = stream_parser.finish();
        if (!tail.reasoning_delta.empty() || !tail.content_delta.empty() ||
            !tail.completed_tool_calls.empty()) {
            result.reasoning_content += tail.reasoning_delta;
            result.content += tail.content_delta;
            for (const auto& tc : tail.completed_tool_calls) {
                result.tool_calls.push_back(tc);
            }
            if (on_event) {
                StreamTokenEvent ev{
                    tail.reasoning_delta,
                    tail.content_delta,
                    std::move(tail.completed_tool_calls),
                };
                on_event(ev);
            }
        }
    }

    if (!result.tool_calls.empty()) {
        result.finish_reason = "tool_calls";
    }

    // Capture rolling Tier 2 session checkpoint at exact processed token boundary
    if (!use_paged_attention_ && !aborted && config_.enable_prefix_cache &&
        state_token_count >= prefix_cache_.min_prefix_tokens() &&
        state_token_count > cached_len &&
        state_token_count != tier1_end) {
        bool allow_t2_insert = true;
        PrefixEntry t2_entry;
        t2_entry.token_ids.assign(
            tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(state_token_count));
        t2_entry.state_tensors =
            HybridPrefixCache::capture_states(llm_req_, t2_entry.state_names, t2_entry.byte_size);
        t2_entry.ngram_history = ngram_hist;
        t2_entry.is_tier1_static = false;
        t2_entry.tier1_group_hash = tier1_group_hash;

        if (req_use_mtp) {
            const size_t M = state_token_count;
            if (mtp_state_len + 2 == M && pending_accept_hc0 && M >= 2) {
                run_mtp_step(pending_accept_hc0, &tokens[M - 1], 1, M - 2, M - 1);
                mtp_state_len = M - 1;
            } else if (mtp_state_len == M && M >= 2) {
                const bool mtp_all_kv = std::all_of(
                    mtp_state_meta_.begin(),
                    mtp_state_meta_.end(),
                    [](const StateSlotMeta& m) { return m.is_kv_cache; });
                if (mtp_all_kv) {
                    std::vector<ov::Tensor> tmp_full;
                    std::vector<ov::Tensor> tmp_sliced;
                    slice_request_kv_states(mtp_req_, mtp_state_meta_, M - 1, tmp_full, tmp_sliced);
                    mtp_state_len = M - 1;
                }
            }

            if (mtp_state_len == M - 1 && last_hc_hidden) {
                size_t mtp_bytes = 0;
                t2_entry.mtp_state_tensors =
                    HybridPrefixCache::capture_states(mtp_req_, t2_entry.mtp_state_names, mtp_bytes);
                t2_entry.last_hc_hidden = last_hc_hidden;
                t2_entry.has_mtp_state = true;
                t2_entry.byte_size += mtp_bytes + t2_entry.last_hc_hidden.get_byte_size();
            } else {
                allow_t2_insert = false;
            }
        }

        if (allow_t2_insert) {
            prefix_cache_.insert(std::move(t2_entry));
        }
    } else if (use_paged_attention_ && !aborted && config_.enable_prefix_cache &&
               pending_pa_t2.valid) {
        const size_t M = pending_pa_t2.token_len;
        bool allow_t2_insert = (M <= tokens.size());
        PagedPrefixEntry t2_entry;
        if (allow_t2_insert) {
            t2_entry.token_ids.assign(
                tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(M));
            t2_entry.gqa_blocks = pending_pa_t2.gqa_blocks;
            t2_entry.la_slot = pending_pa_t2.la_slot;
            t2_entry.ngram_history = pending_pa_t2.ngram_history;
            t2_entry.is_tier1_static = false;
            t2_entry.tier1_group_hash = tier1_group_hash;

            if (req_use_mtp && M >= 2) {
                if (mtp_state_len + 2 == M && pending_pa_t2.accept_hc0) {
                    run_mtp_step(pending_pa_t2.accept_hc0, &tokens[M - 1], 1, M - 2, M - 1);
                    mtp_state_len = M - 1;
                } else if (mtp_state_len >= M) {
                    const bool mtp_all_kv = std::all_of(
                        mtp_state_meta_.begin(),
                        mtp_state_meta_.end(),
                        [](const StateSlotMeta& m) { return m.is_kv_cache; });
                    if (mtp_all_kv) {
                        std::vector<ov::Tensor> tmp_full;
                        std::vector<ov::Tensor> tmp_sliced;
                        slice_request_kv_states(mtp_req_, mtp_state_meta_, M - 1, tmp_full, tmp_sliced);
                        mtp_state_len = M - 1;
                    }
                }

                if (mtp_state_len == M - 1 && pending_pa_t2.last_hc_hidden) {
                    t2_entry.mtp_state_tensors = HybridPrefixCache::capture_states(
                        mtp_req_, t2_entry.mtp_state_names, t2_entry.mtp_bytes);
                    t2_entry.last_hc_hidden = pending_pa_t2.last_hc_hidden;
                    t2_entry.has_mtp_state = true;
                    t2_entry.mtp_bytes += t2_entry.last_hc_hidden.get_byte_size();
                } else {
                    allow_t2_insert = false;
                }
            }
        }

        if (allow_t2_insert) {
            pa_prefix_cache_.insert(std::move(t2_entry), pa_block_mgr_);
        }
        pending_pa_guard.release();
    }

    const size_t report_pcache_bytes =
        use_paged_attention_ ? pa_prefix_cache_.current_bytes(pa_block_mgr_)
                             : prefix_cache_.current_bytes();
    const size_t report_pcache_entries =
        use_paged_attention_ ? pa_prefix_cache_.size() : prefix_cache_.size();

    const auto t_end = std::chrono::steady_clock::now();
    result.completion_tokens = generated_ids.size();
    result.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_dec_start).count();
    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    const double dec_sec = std::max(1e-6, result.decode_ms / 1000.0);

    std::cout << "[Bench] pp=" << prompt_len << " (cached=" << cached_len
              << ", delta=" << (prompt_len - cached_len)
              << ", embed+disk=" << static_cast<int>(embed_disk_ms) << "ms"
              << ", gpu=" << static_cast<int>(gpu_prefill_ms) << "ms"
              << ", ttft=" << static_cast<int>(embed_disk_ms + gpu_prefill_ms) << "ms)"
              << " | tg=" << result.completion_tokens << " @ "
              << (static_cast<double>(result.completion_tokens) / dec_sec) << " tok/s";
    if (result.mtp_total > 0) {
        const double pct = 100.0 * static_cast<double>(result.mtp_accepted) /
                           static_cast<double>(result.mtp_total);
        std::cout << " | mtp=" << result.mtp_accepted << "/" << result.mtp_total
                  << " (" << static_cast<int>(pct) << "%)";
    }
    std::cout << " | total=" << static_cast<int>(total_ms) << "ms"
              << " | ngram(hit=" << reader_->hits() << ", miss=" << reader_->misses() << ")"
              << " | pcache=" << (report_pcache_bytes / (1024.0 * 1024.0)) << " MiB"
              << " (" << report_pcache_entries << " entries)" << std::endl;

    if (result.mtp_total > 0) {
        const size_t rej_count = result.mtp_total - result.mtp_accepted;
        const double avg_snap = mtp_snap_ms / static_cast<double>(result.mtp_total);
        const double snap_mib = static_cast<double>(mtp_snap_bytes_last) / (1024.0 * 1024.0);
        const double avg_llm2 = mtp_llm2_ms / static_cast<double>(result.mtp_total);
        const double avg_mtp =
            (mtp_draft_calls > 0) ? (mtp_draft_ms / static_cast<double>(mtp_draft_calls)) : 0.0;
        const double avg_rb =
            (rej_count > 0) ? (mtp_rb_ms / static_cast<double>(rej_count)) : 0.0;
        const double avg_llm_rec =
            (mtp_llm_rec_calls > 0) ? (mtp_llm_rec_ms / static_cast<double>(mtp_llm_rec_calls)) : 0.0;
        const std::ios_base::fmtflags old_flags = std::cout.flags();
        const std::streamsize old_prec = std::cout.precision();
        std::cout << std::fixed << std::setprecision(1)
                  << "[MTP-Prof] prefill=" << mtp_prefill_ms << "ms"
                  << " | snap=" << mtp_snap_ms << "ms (" << avg_snap << "ms/step, " << snap_mib << "MiB)"
                  << " | llm2=" << mtp_llm2_ms << "ms (" << avg_llm2 << "ms/step)"
                  << " | mtp=" << mtp_draft_ms << "ms (" << avg_mtp << "ms/step)"
                  << " | rb=" << mtp_rb_ms << "ms (" << avg_rb << "ms/rej)"
                  << " | llm2_rec=" << mtp_llm_rec_ms << "ms (" << avg_llm_rec << "ms/rej)"
                  << std::endl;
        std::cout.flags(old_flags);
        std::cout.precision(old_prec);
    }

    return result;
}

GenerationResult Qwen4Engine::generate_from_prompt(
    const std::string& user_prompt,
    int max_tokens,
    float temperature,
    float top_p,
    const std::function<bool(const StreamTokenEvent&)>& on_event) {
    GenerationRequest req;
    req.messages = nlohmann::json::array({
        {{"role", "user"}, {"content", user_prompt}},
    });
    req.max_tokens = max_tokens;
    req.temperature = temperature;
    req.top_p = top_p;
    return generate(req, on_event);
}

}  // namespace qwen4
