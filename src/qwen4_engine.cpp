#include "qwen4_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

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

bool ends_with_utf8_replacement(const std::string& s) {
    return s.size() >= 3 &&
           static_cast<unsigned char>(s[s.size() - 3]) == 0xEF &&
           static_cast<unsigned char>(s[s.size() - 2]) == 0xBF &&
           static_cast<unsigned char>(s[s.size() - 1]) == 0xBD;
}

}  // namespace

Qwen4Engine::Qwen4Engine(EngineConfig config)
    : config_(std::move(config)),
      prefix_cache_(config_.enable_prefix_cache ? config_.max_prefix_cache_mb : 0,
                    config_.min_prefix_tokens) {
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

    // 4. Read and compile the 35B MoE language model on GPU (or configured LLM_DEVICE)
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

    const ov::element::Type kv_prec =
        config_.enable_prefix_cache ? ov::element::f16 : ov::element::u8;
    const std::filesystem::path gpu_cache_dir = model_dir / "ov_gpu_cache";
    std::cout << "[Init] Compiling language model on " << config_.llm_device
              << " (KV_CACHE_PRECISION=" << kv_prec.to_string()
              << ", prefix_cache=" << (config_.enable_prefix_cache ? "ON" : "OFF") << ")..."
              << std::endl;

    ov::AnyMap compile_props = {
        ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
        ov::hint::kv_cache_precision(kv_prec),
    };
    if (config_.llm_device.rfind("GPU", 0) == 0) {
        compile_props.emplace(ov::cache_dir(gpu_cache_dir.string()));
    }

    auto llm_compiled = core_.compile_model(llm_model, config_.llm_device, compile_props);
    llm_req_ = llm_compiled.create_infer_request();

    // 5. Allocate persistent zero-copy decode tensors & bind CPU decode inputs once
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

    std::cout << "[Init] Engine ready (ngram_hist_len=" << ngram_hist_len_
              << ", gathered=" << (gathered_is_f16_ ? "f16" : "f32")
              << ", pos_ids_rank=" << pos_ids_rank_ << ")." << std::endl;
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
        in_tensor = ov::Tensor(ov::element::i32, {1, ids.size()});
        int32_t* p = in_tensor.data<int32_t>();
        for (size_t i = 0; i < ids.size(); ++i) {
            p[i] = static_cast<int32_t>(ids[i]);
        }
    } else {
        in_tensor = ov::Tensor(ov::element::i64, {1, ids.size()});
        std::memcpy(in_tensor.data<int64_t>(), ids.data(), ids.size() * sizeof(int64_t));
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

    const size_t total_rows = row_indices.get_size();
    ov::Tensor gathered(
        gathered_is_f16_ ? ov::element::f16 : ov::element::f32,
        {1, seq_len, ngram_num_tables_, static_cast<size_t>(ngram_meta_.cols)});

    if (gathered_is_f16_) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(gathered.data());
        if (hash_out_is_i32_) {
            reader_->fetch_rows_f16(row_indices.data<const int32_t>(), total_rows, dst);
        } else {
            reader_->fetch_rows_f16(row_indices.data<const int64_t>(), total_rows, dst);
        }
    } else {
        float* dst = gathered.data<float>();
        if (hash_out_is_i32_) {
            reader_->fetch_rows_f32(row_indices.data<const int32_t>(), total_rows, dst);
        } else {
            reader_->fetch_rows_f32(row_indices.data<const int64_t>(), total_rows, dst);
        }
    }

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

    ov::Tensor row_indices = hash_dec_req_.get_output_tensor(0);
    const size_t total_rows = row_indices.get_size();

    if (gathered_is_f16_) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(dec_gathered_.data());
        if (hash_out_is_i32_) {
            reader_->fetch_rows_f16(row_indices.data<const int32_t>(), total_rows, dst);
        } else {
            reader_->fetch_rows_f16(row_indices.data<const int64_t>(), total_rows, dst);
        }
    } else {
        float* dst = dec_gathered_.data<float>();
        if (hash_out_is_i32_) {
            reader_->fetch_rows_f32(row_indices.data<const int32_t>(), total_rows, dst);
        } else {
            reader_->fetch_rows_f32(row_indices.data<const int64_t>(), total_rows, dst);
        }
    }

    post_dec_req_.infer();

    ov::Tensor new_hist = post_dec_req_.get_tensor(post_out_hist_name_);
    const size_t copy_n = std::min(ngram_hist.size(), new_hist.get_size());
    std::memcpy(ngram_hist.data(), new_hist.data<const int64_t>(), copy_n * sizeof(int64_t));

    return EmbedOutputs{
        text_embed_dec_req_.get_output_tensor(0),
        post_dec_req_.get_tensor(post_out_embeds_name_),
    };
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
        } else {
            ov::Tensor ids_t(ov::element::i64, {1, seq_len}, const_cast<int64_t*>(token_ids));
            llm_req_.set_tensor("input_ids", ids_t);
        }
    }

    if (seq_len == 1) {
        int64_t* pos_ptr = dec_pos_ids_.data<int64_t>();
        const size_t planes = (pos_ids_rank_ == 3) ? pos_ids_dim0_ : 1;
        for (size_t p = 0; p < planes; ++p) {
            pos_ptr[p] = static_cast<int64_t>(start_pos);
        }
        llm_req_.set_tensor(llm_position_ids_name_, dec_pos_ids_);
    } else {
        ov::Shape pos_shape =
            (pos_ids_rank_ == 3) ? ov::Shape{pos_ids_dim0_, 1, seq_len} : ov::Shape{1, seq_len};
        ov::Tensor pos_tensor(ov::element::i64, pos_shape);
        int64_t* pos_ptr = pos_tensor.data<int64_t>();
        const size_t planes = (pos_ids_rank_ == 3) ? pos_ids_dim0_ : 1;
        for (size_t p = 0; p < planes; ++p) {
            int64_t* row = pos_ptr + p * seq_len;
            for (size_t s = 0; s < seq_len; ++s) {
                row[s] = static_cast<int64_t>(start_pos + s);
            }
        }
        llm_req_.set_tensor(llm_position_ids_name_, pos_tensor);
    }

    llm_req_.infer();
}

int64_t Qwen4Engine::sample_last_logits(float temperature, float top_p) {
    ov::Tensor logits_tensor = llm_req_.get_tensor(llm_logits_name_);
    const ov::Shape& shape = logits_tensor.get_shape();
    if (shape.size() != 3 || shape[1] == 0 || shape[2] == 0) {
        throw std::runtime_error("Unexpected logits tensor rank/shape");
    }
    const size_t seq_len = shape[1];
    const size_t vocab_size = shape[2];
    const size_t offset = (seq_len - 1) * vocab_size;
    const bool is_f16 = (logits_tensor.get_element_type() == ov::element::f16);

    if (temperature <= 1e-5f) {
        if (is_f16) {
            const uint16_t* ptr = reinterpret_cast<const uint16_t*>(logits_tensor.data()) + offset;
            return static_cast<int64_t>(argmax_f16_bits(ptr, vocab_size));
        }
        const float* ptr = logits_tensor.data<const float>() + offset;
        return static_cast<int64_t>(argmax_f32(ptr, vocab_size));
    }

    std::vector<float> probs(vocab_size);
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
    const float inv_sum = static_cast<float>(1.0 / sum_exp);
    for (size_t i = 0; i < vocab_size; ++i) {
        probs[i] *= inv_sum;
    }

    static thread_local std::mt19937_64 rng(std::random_device{}());

    if (top_p > 0.0f && top_p < 1.0f) {
        std::vector<uint32_t> idx(vocab_size);
        std::iota(idx.begin(), idx.end(), 0U);
        std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
            return probs[a] > probs[b];
        });

        float cum = 0.0f;
        size_t keep = 0;
        for (size_t i = 0; i < vocab_size; ++i) {
            cum += probs[idx[i]];
            ++keep;
            if (cum >= top_p) {
                break;
            }
        }

        std::uniform_real_distribution<float> dist(0.0f, cum);
        const float target = dist(rng);
        float acc = 0.0f;
        for (size_t i = 0; i < keep; ++i) {
            acc += probs[idx[i]];
            if (acc >= target) {
                return static_cast<int64_t>(idx[i]);
            }
        }
        return static_cast<int64_t>(idx[keep - 1]);
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    const float target = dist(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < vocab_size; ++i) {
        acc += probs[i];
        if (acc >= target) {
            return static_cast<int64_t>(i);
        }
    }
    return static_cast<int64_t>(vocab_size - 1);
}

GenerationResult Qwen4Engine::generate(const GenerationRequest& req,
                                       const std::function<bool(const StreamTokenEvent&)>& on_event) {
    std::lock_guard<std::mutex> lock(engine_mutex_);

    const auto t_start = std::chrono::steady_clock::now();

    const FormattedPrompt fp = format_chat_prompt(req.messages, req.tools);
    std::vector<int64_t> tokens = tokenize_unlocked(fp.prompt);
    const size_t prompt_len = tokens.size();
    if (prompt_len == 0) {
        throw std::runtime_error("Prompt tokenized to 0 tokens");
    }

    // Detect Tier 1 system + tools prefix boundary S
    size_t tier1_end = 0;
    if (config_.enable_prefix_cache && fp.system_prefix_char_end > 0) {
        std::vector<int64_t> sys_toks = tokenize_unlocked(fp.prompt.substr(0, fp.system_prefix_char_end));
        if (sys_toks.size() >= prefix_cache_.min_prefix_tokens() &&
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
                    if (cand >= prefix_cache_.min_prefix_tokens() && cand < prompt_len) {
                        tier1_end = cand;
                    }
                    break;
                }
            }
        }
    }

    const uint64_t tier1_group_hash =
        (tier1_end > 0) ? HybridPrefixCache::hash_tokens(tokens.data(), tier1_end) : 0ULL;

    // Look up longest matching cached prefix L < prompt_len
    std::vector<int64_t> ngram_hist(ngram_hist_len_, 0);
    size_t cached_len = 0;
    size_t state_token_count = 0;

    if (const PrefixEntry* hit = prefix_cache_.find_longest_match(tokens)) {
        cached_len = hit->token_ids.size();
        HybridPrefixCache::restore_states(llm_req_, *hit);
        const size_t copy_n = std::min(ngram_hist.size(), hit->ngram_history.size());
        std::memcpy(ngram_hist.data(), hit->ngram_history.data(), copy_n * sizeof(int64_t));
        state_token_count = cached_len;
    } else {
        llm_req_.reset_state();
    }

    double embed_disk_ms = 0.0;
    double gpu_prefill_ms = 0.0;

    auto prefill_range = [&](size_t begin_idx, size_t end_idx) {
        if (end_idx <= begin_idx) {
            return;
        }
        const size_t slice_len = end_idx - begin_idx;
        const auto t0 = std::chrono::steady_clock::now();
        EmbedOutputs embeds = run_embed_prefill(tokens.data() + begin_idx, slice_len, ngram_hist);
        const auto t1 = std::chrono::steady_clock::now();
        run_llm_step(tokens.data() + begin_idx, slice_len, begin_idx, end_idx, embeds);
        const auto t2 = std::chrono::steady_clock::now();

        embed_disk_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        gpu_prefill_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        state_token_count = end_idx;
    };

    if (config_.enable_prefix_cache && tier1_end > cached_len && tier1_end < prompt_len) {
        prefill_range(cached_len, tier1_end);

        PrefixEntry t1_entry;
        t1_entry.token_ids.assign(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(tier1_end));
        t1_entry.state_tensors =
            HybridPrefixCache::capture_states(llm_req_, t1_entry.state_names, t1_entry.byte_size);
        t1_entry.ngram_history = ngram_hist;
        t1_entry.is_tier1_static = true;
        t1_entry.tier1_group_hash = tier1_group_hash;
        prefix_cache_.insert(std::move(t1_entry));

        prefill_range(tier1_end, prompt_len);
    } else {
        prefill_range(cached_len, prompt_len);
    }

    int64_t next_tok = sample_last_logits(req.temperature, req.top_p);

    const bool has_tools = req.tools.is_array() && !req.tools.empty();
    ToolCallStreamParser stream_parser(has_tools);

    GenerationResult result;
    result.prompt_tokens = prompt_len;
    result.cached_prefix_tokens = cached_len;
    result.embed_disk_ms = embed_disk_ms;
    result.gpu_prefill_ms = gpu_prefill_ms;
    result.finish_reason = "length";

    std::vector<int64_t> generated_ids;
    generated_ids.reserve(static_cast<size_t>(std::max(1, req.max_tokens)));
    std::string prev_safe_text;
    bool aborted = false;

    const auto t_dec_start = std::chrono::steady_clock::now();

    for (int step = 0; step < req.max_tokens; ++step) {
        if (!req.ignore_eos && stop_token_ids_.count(next_tok) > 0) {
            result.finish_reason = "stop";
            break;
        }

        generated_ids.push_back(next_tok);
        tokens.push_back(next_tok);

        const std::string decoded = detokenize_unlocked(generated_ids);
        std::string safe_text = decoded;
        if (ends_with_utf8_replacement(safe_text)) {
            safe_text.resize(safe_text.size() - 3);
        }

        std::string delta_text;
        if (safe_text.size() > prev_safe_text.size()) {
            delta_text = safe_text.substr(prev_safe_text.size());
            prev_safe_text = safe_text;
        }

        bool hit_stop_str = false;
        if (!req.stop.empty() && !safe_text.empty()) {
            for (const auto& s : req.stop) {
                if (s.empty()) {
                    continue;
                }
                if (safe_text.find(s) != std::string::npos) {
                    const size_t cut = delta_text.find(s);
                    if (cut != std::string::npos) {
                        delta_text.resize(cut);
                    }
                    hit_stop_str = true;
                    break;
                }
            }
        }

        if (!delta_text.empty()) {
            StreamParseDelta parsed = stream_parser.feed(delta_text);
            if (!parsed.content_delta.empty() || !parsed.completed_tool_calls.empty()) {
                result.content += parsed.content_delta;
                for (const auto& tc : parsed.completed_tool_calls) {
                    result.tool_calls.push_back(tc);
                }
                if (on_event) {
                    StreamTokenEvent ev{parsed.content_delta, std::move(parsed.completed_tool_calls)};
                    if (!on_event(ev)) {
                        aborted = true;
                        break;
                    }
                }
            }
        }

        if (hit_stop_str) {
            result.finish_reason = "stop";
            break;
        }
        if (step == req.max_tokens - 1) {
            break;
        }

        const size_t cur_pos = tokens.size() - 1;
        EmbedOutputs dec_embeds = run_embed_decode_step(next_tok, ngram_hist);
        run_llm_step(&next_tok, 1, cur_pos, tokens.size(), dec_embeds);
        state_token_count = tokens.size();

        next_tok = sample_last_logits(req.temperature, req.top_p);
    }

    if (!aborted) {
        StreamParseDelta tail = stream_parser.finish();
        if (!tail.content_delta.empty() || !tail.completed_tool_calls.empty()) {
            result.content += tail.content_delta;
            for (const auto& tc : tail.completed_tool_calls) {
                result.tool_calls.push_back(tc);
            }
            if (on_event) {
                StreamTokenEvent ev{tail.content_delta, std::move(tail.completed_tool_calls)};
                on_event(ev);
            }
        }
    }

    if (!result.tool_calls.empty()) {
        result.finish_reason = "tool_calls";
    }

    // Capture rolling Tier 2 session checkpoint at exact processed token boundary
    if (!aborted && config_.enable_prefix_cache &&
        state_token_count >= prefix_cache_.min_prefix_tokens() &&
        state_token_count > cached_len &&
        state_token_count != tier1_end) {
        PrefixEntry t2_entry;
        t2_entry.token_ids.assign(
            tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(state_token_count));
        t2_entry.state_tensors =
            HybridPrefixCache::capture_states(llm_req_, t2_entry.state_names, t2_entry.byte_size);
        t2_entry.ngram_history = ngram_hist;
        t2_entry.is_tier1_static = false;
        t2_entry.tier1_group_hash = tier1_group_hash;
        prefix_cache_.insert(std::move(t2_entry));
    }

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
              << (static_cast<double>(result.completion_tokens) / dec_sec) << " tok/s"
              << " | total=" << static_cast<int>(total_ms) << "ms"
              << " | ngram(hit=" << reader_->hits() << ", miss=" << reader_->misses() << ")"
              << " | pcache=" << (prefix_cache_.current_bytes() / (1024.0 * 1024.0)) << " MiB"
              << " (" << prefix_cache_.size() << " entries)" << std::endl;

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
