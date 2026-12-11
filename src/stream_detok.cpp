#include "stream_detok.hpp"

#include <algorithm>
#include <iostream>
#include <limits>
#include <utility>

namespace qwen4 {

bool ends_with_utf8_replacement(const std::string& s) {
    return s.size() >= 3 &&
           static_cast<unsigned char>(s[s.size() - 3]) == 0xEF &&
           static_cast<unsigned char>(s[s.size() - 2]) == 0xBF &&
           static_cast<unsigned char>(s[s.size() - 1]) == 0xBD;
}

IncrementalDetokenizer::IncrementalDetokenizer(DetokenizeFn detokenize_fn,
                                               size_t rebase_threshold,
                                               size_t max_window)
    : detokenize_fn_(std::move(detokenize_fn)),
      rebase_threshold_(std::max<size_t>(2, rebase_threshold)),
      max_window_(std::max<size_t>(rebase_threshold_,
                                   std::max<size_t>(FORCED_KEEP_TAIL + 1, max_window))) {
    window_.reserve(max_window_);
}

std::string IncrementalDetokenizer::push(int64_t token_id) {
    window_.push_back(token_id);

    const std::string decoded = detokenize_fn_(window_);
    const bool has_incomplete = ends_with_utf8_replacement(decoded);
    const size_t safe_len = has_incomplete ? (decoded.size() - 3) : decoded.size();

    std::string delta;
    if (safe_len > committed_bytes_) {
        delta = decoded.substr(committed_bytes_, safe_len - committed_bytes_);
        committed_bytes_ = safe_len;
    }

    if (!has_incomplete) {
        if (!delta.empty()) {
            last_nonempty_span_start_ = cur_span_start_;
        }
        cur_span_start_ = window_.size();

        if (window_.size() >= rebase_threshold_ && last_nonempty_span_start_ > 0) {
            window_.erase(window_.begin(),
                          window_.begin() + static_cast<std::ptrdiff_t>(last_nonempty_span_start_));
            const std::string rebased = detokenize_fn_(window_);
            const bool rebased_incomplete = ends_with_utf8_replacement(rebased);
            committed_bytes_ = rebased_incomplete ? (rebased.size() - 3) : rebased.size();
            last_nonempty_span_start_ = 0;
            cur_span_start_ = rebased_incomplete ? 0 : window_.size();
            return delta;
        }
    }

    if (window_.size() >= max_window_) {
        const size_t keep = std::min(window_.size(), FORCED_KEEP_TAIL);
        const size_t drop = window_.size() - keep;
        if (drop > 0) {
            window_.erase(window_.begin(), window_.begin() + static_cast<std::ptrdiff_t>(drop));
            const std::string rebased = detokenize_fn_(window_);
            const bool rebased_incomplete = ends_with_utf8_replacement(rebased);
            committed_bytes_ = rebased_incomplete ? (rebased.size() - 3) : rebased.size();
            last_nonempty_span_start_ = 0;
            cur_span_start_ = rebased_incomplete ? 0 : window_.size();
        }
    }

    return delta;
}

void IncrementalDetokenizer::reset() {
    window_.clear();
    committed_bytes_ = 0;
    last_nonempty_span_start_ = 0;
    cur_span_start_ = 0;
}

TailStopMatcher::TailStopMatcher(const std::vector<std::string>& stop_strings) {
    stops_.reserve(stop_strings.size());
    for (const auto& s : stop_strings) {
        if (!s.empty()) {
            max_stop_len_ = std::max(max_stop_len_, s.size());
            stops_.push_back(s);
        }
    }
    if (max_stop_len_ > 1) {
        tail_.reserve(max_stop_len_ + 64);
    }
}

bool TailStopMatcher::check_and_trim(std::string& delta) {
    if (stops_.empty() || delta.empty()) {
        return false;
    }

    const size_t prev_tail_len = tail_.size();
    tail_.append(delta);

    size_t earliest_match = std::string::npos;
    for (const auto& s : stops_) {
        const size_t lookback = s.size() - 1;
        const size_t search_from = (prev_tail_len > lookback) ? (prev_tail_len - lookback) : 0;
        const size_t pos = tail_.find(s, search_from);
        if (pos != std::string::npos && pos < earliest_match) {
            earliest_match = pos;
        }
    }

    if (earliest_match != std::string::npos) {
        if (earliest_match >= prev_tail_len) {
            delta.resize(earliest_match - prev_tail_len);
        } else {
            delta.clear();
        }
        return true;
    }

    if (max_stop_len_ > 1) {
        const size_t keep = max_stop_len_ - 1;
        if (tail_.size() > keep) {
            tail_.erase(0, tail_.size() - keep);
        }
    } else {
        tail_.clear();
    }
    return false;
}

void TailStopMatcher::reset() {
    tail_.clear();
}

namespace {

/// Standard maximal-subpart UTF-8 decoder that replaces incomplete/invalid byte
/// sequences with U+FFFD (\xEF\xBF\xBD), matching HuggingFace/OpenVINO Tokenizers.
std::string decode_utf8_with_replacement(const std::string& raw) {
    static constexpr char kReplacement[] = "\xEF\xBF\xBD";
    std::string out;
    out.reserve(raw.size());

    size_t i = 0;
    const size_t n = raw.size();
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(raw[i]);
        if (b0 <= 0x7F) {
            out.push_back(static_cast<char>(b0));
            ++i;
        } else if (b0 >= 0xC2 && b0 <= 0xDF) {
            if (i + 1 < n) {
                const unsigned char b1 = static_cast<unsigned char>(raw[i + 1]);
                if ((b1 & 0xC0) == 0x80) {
                    out.append(raw, i, 2);
                    i += 2;
                    continue;
                }
            }
            out.append(kReplacement, 3);
            ++i;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            if (i + 2 < n) {
                const unsigned char b1 = static_cast<unsigned char>(raw[i + 1]);
                const unsigned char b2 = static_cast<unsigned char>(raw[i + 2]);
                const bool valid_b1 =
                    (b0 == 0xE0) ? (b1 >= 0xA0 && b1 <= 0xBF)
                                 : ((b0 == 0xED) ? (b1 >= 0x80 && b1 <= 0x9F)
                                                 : ((b1 & 0xC0) == 0x80));
                if (valid_b1 && (b2 & 0xC0) == 0x80) {
                    out.append(raw, i, 3);
                    i += 3;
                    continue;
                }
            } else if (i + 1 < n) {
                const unsigned char b1 = static_cast<unsigned char>(raw[i + 1]);
                const bool valid_b1 =
                    (b0 == 0xE0) ? (b1 >= 0xA0 && b1 <= 0xBF)
                                 : ((b0 == 0xED) ? (b1 >= 0x80 && b1 <= 0x9F)
                                                 : ((b1 & 0xC0) == 0x80));
                if (valid_b1) {
                    // Valid 2-byte prefix of a truncated 3-byte char -> single replacement
                    out.append(kReplacement, 3);
                    i += 2;
                    continue;
                }
            }
            out.append(kReplacement, 3);
            ++i;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            auto valid_b1_fn = [b0](unsigned char b1) -> bool {
                if (b0 == 0xF0) {
                    return b1 >= 0x90 && b1 <= 0xBF;
                }
                if (b0 == 0xF4) {
                    return b1 >= 0x80 && b1 <= 0x8F;
                }
                return (b1 & 0xC0) == 0x80;
            };
            if (i + 3 < n) {
                const unsigned char b1 = static_cast<unsigned char>(raw[i + 1]);
                const unsigned char b2 = static_cast<unsigned char>(raw[i + 2]);
                const unsigned char b3 = static_cast<unsigned char>(raw[i + 3]);
                if (valid_b1_fn(b1) && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
                    out.append(raw, i, 4);
                    i += 4;
                    continue;
                }
            }
            // Consume maximal valid prefix before emitting replacement
            size_t adv = 1;
            if (i + 1 < n && valid_b1_fn(static_cast<unsigned char>(raw[i + 1]))) {
                adv = 2;
                if (i + 2 < n && (static_cast<unsigned char>(raw[i + 2]) & 0xC0) == 0x80) {
                    adv = 3;
                }
            }
            out.append(kReplacement, 3);
            i += adv;
        } else {
            out.append(kReplacement, 3);
            ++i;
        }
    }
    return out;
}

bool verify_step_parity(const std::vector<std::string>& vocab,
                        const std::vector<int64_t>& seq,
                        bool strip_leading_space,
                        size_t rebase_threshold,
                        size_t max_window,
                        const char* case_name) {
    auto mock_detok = [&](const std::vector<int64_t>& ids) -> std::string {
        std::string raw;
        for (size_t idx = 0; idx < ids.size(); ++idx) {
            std::string piece = vocab.at(static_cast<size_t>(ids[idx]));
            if (strip_leading_space && idx == 0 && !piece.empty() && piece[0] == ' ') {
                piece.erase(0, 1);
            }
            raw += piece;
        }
        return decode_utf8_with_replacement(raw);
    };

    IncrementalDetokenizer inc(mock_detok, rebase_threshold, max_window);
    std::vector<int64_t> full_ids;
    std::string prev_safe;
    std::string inc_accum;

    for (size_t step = 0; step < seq.size(); ++step) {
        const int64_t tok = seq[step];
        full_ids.push_back(tok);
        std::string full_safe = mock_detok(full_ids);
        if (ends_with_utf8_replacement(full_safe)) {
            full_safe.resize(full_safe.size() - 3);
        }
        const std::string expected_delta =
            (full_safe.size() > prev_safe.size()) ? full_safe.substr(prev_safe.size()) : "";
        prev_safe = full_safe;

        const std::string got_delta = inc.push(tok);
        inc_accum += got_delta;

        if (got_delta != expected_delta) {
            std::cerr << "[SelfTest] " << case_name << " step " << step
                      << " delta mismatch: got=\"" << got_delta
                      << "\" expected=\"" << expected_delta << "\"\n";
            return false;
        }
        if (inc.window_size() > max_window) {
            std::cerr << "[SelfTest] " << case_name << " window exceeded max_window ("
                      << inc.window_size() << " > " << max_window << ")\n";
            return false;
        }
    }

    if (inc_accum != prev_safe) {
        std::cerr << "[SelfTest] " << case_name << " accumulated text mismatch\n";
        return false;
    }
    return true;
}

}  // namespace

bool run_stream_detok_self_test() {
    // 1. Long ASCII stream + O(1) per-token work verification
    {
        constexpr size_t kNumTokens = 2000;
        std::vector<std::string> vocab = {" tok", "42", ", ", "abc"};
        size_t total_ids_passed = 0;
        size_t max_window_seen = 0;

        auto counting_detok = [&](const std::vector<int64_t>& ids) -> std::string {
            total_ids_passed += ids.size();
            max_window_seen = std::max(max_window_seen, ids.size());
            std::string out;
            for (int64_t id : ids) {
                out += vocab[static_cast<size_t>(id)];
            }
            return out;
        };

        IncrementalDetokenizer inc(counting_detok);
        std::vector<int64_t> full_ids;
        full_ids.reserve(kNumTokens);
        std::string inc_text;
        for (size_t i = 0; i < kNumTokens; ++i) {
            const int64_t tok = static_cast<int64_t>(i % vocab.size());
            full_ids.push_back(tok);
            inc_text += inc.push(tok);
        }

        std::string expected;
        for (int64_t id : full_ids) {
            expected += vocab[static_cast<size_t>(id)];
        }
        if (inc_text != expected) {
            std::cerr << "[SelfTest] Test 1 (2000-token ASCII) output mismatch\n";
            return false;
        }
        if (max_window_seen > IncrementalDetokenizer::DEFAULT_REBASE_THRESHOLD) {
            std::cerr << "[SelfTest] Test 1 max_window_seen=" << max_window_seen
                      << " > DEFAULT_REBASE_THRESHOLD="
                      << IncrementalDetokenizer::DEFAULT_REBASE_THRESHOLD << "\n";
            return false;
        }
        if (total_ids_passed >= 20 * kNumTokens) {
            std::cerr << "[SelfTest] Test 1 total_ids_passed=" << total_ids_passed
                      << " exceeds O(N) bound (" << (20 * kNumTokens) << ")\n";
            return false;
        }
    }

    // 2. Split 2-, 3-, and 4-byte UTF-8 sequences across rebase boundaries
    {
        // "é" = \xC3 \xA9
        // "中" = \xE4 \xB8 \xAD, "文" = \xE6 \x96 \x87
        // "🚀" = \xF0 \x9F \x9A \x80, "🎉" = \xF0 \x9F \x8E \x89
        // mixed = "abc\xE4" + "\xB8\xAD"
        std::vector<std::string> vocab = {
            "A",       // 0
            "\xC3",    // 1
            "\xA9",    // 2
            "\xE4",    // 3
            "\xB8",    // 4
            "\xAD",    // 5
            "\xE6",    // 6
            "\x96",    // 7
            "\x87",    // 8
            "\xF0",    // 9
            "\x9F",    // 10
            "\x9A",    // 11
            "\x80",    // 12
            "\x8E",    // 13
            "\x89",    // 14
            "abc\xE4", // 15
            "\xB8\xAD",// 16
            "!",       // 17
        };
        std::vector<int64_t> seq = {
            0, 1, 2, 0,             // A é A (rebase around here)
            3, 4, 5,                // 中
            6, 7, 8,                // 文
            9, 10, 11, 12,          // 🚀
            9, 10, 13, 14,          // 🎉
            15, 16, 17,             // abc中!
            0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 15, 16, 17,
        };
        if (!verify_step_parity(vocab, seq, false, 4, 16, "Test 2 (split UTF-8)")) {
            return false;
        }
    }

    // 3. SentencePiece leading-space suppression + stripped empty special tokens
    {
        std::vector<std::string> vocab = {
            "",       // 0: e.g. stripped <think>
            " hello", // 1
            " world", // 2
            "!",      // 3
            " ",      // 4: standalone space token
            "foo",    // 5
            " bar",   // 6
        };
        std::vector<int64_t> seq;
        for (int i = 0; i < 100; ++i) {
            if (i % 7 == 0) {
                seq.push_back(0);
            } else if (i % 7 == 1) {
                seq.push_back(1);
            } else if (i % 7 == 2) {
                seq.push_back(2);
            } else if (i % 7 == 3) {
                seq.push_back(0);
            } else if (i % 7 == 4) {
                seq.push_back(4);
            } else if (i % 7 == 5) {
                seq.push_back(5);
            } else {
                seq.push_back(6);
            }
        }
        if (!verify_step_parity(vocab, seq, true, 4, 16, "Test 3 (SentencePiece+empty)")) {
            return false;
        }
    }

    // 4. Pathological endless U+FFFD & endless empty tokens
    {
        std::vector<std::string> vocab = {
            "\xEF\xBF\xBD", // 0: literal replacement char
            "end",          // 1
            "",             // 2: empty
            "ok",           // 3
        };
        std::vector<int64_t> seq_fffd(150, 0);
        seq_fffd.push_back(1);
        if (!verify_step_parity(vocab, seq_fffd, false, 4, 16, "Test 4a (endless U+FFFD)")) {
            return false;
        }

        std::vector<int64_t> seq_empty(150, 2);
        seq_empty.push_back(3);
        if (!verify_step_parity(vocab, seq_empty, false, 4, 16, "Test 4b (endless empty)")) {
            return false;
        }
    }

    // 5. TailStopMatcher tests
    {
        // 5a. Empty / empty-string stop lists never trigger
        {
            TailStopMatcher m1({});
            TailStopMatcher m2({"", ""});
            std::string d1 = "hello";
            std::string d2 = "world";
            if (m1.enabled() || m2.enabled() || m1.check_and_trim(d1) || m2.check_and_trim(d2) ||
                d1 != "hello" || d2 != "world") {
                std::cerr << "[SelfTest] Test 5a (empty stops) failed\n";
                return false;
            }
        }

        // 5b. Single-char stop ("\n") cuts cleanly and keeps tail_size() == 0
        {
            TailStopMatcher m({"\n"});
            std::string d1 = "first";
            if (m.check_and_trim(d1) || d1 != "first" || m.tail_size() != 0) {
                std::cerr << "[SelfTest] Test 5b step 1 failed\n";
                return false;
            }
            std::string d2 = " line\nignored";
            if (!m.check_and_trim(d2) || d2 != " line") {
                std::cerr << "[SelfTest] Test 5b step 2 failed: d2='" << d2 << "'\n";
                return false;
            }
        }

        // 5c. Same-token stop string trims at exact offset
        {
            TailStopMatcher m({"STOP"});
            std::string d = "prefixSTOPsuffix";
            if (!m.check_and_trim(d) || d != "prefix") {
                std::cerr << "[SelfTest] Test 5c failed: d='" << d << "'\n";
                return false;
            }
        }

        // 5d. Cross-token stop string spanning 2 tokens
        {
            TailStopMatcher m({"STOP"});
            std::string d1 = "hello ST";
            std::string d2 = "OP world";
            if (m.check_and_trim(d1) || d1 != "hello ST") {
                std::cerr << "[SelfTest] Test 5d step 1 failed\n";
                return false;
            }
            if (!m.check_and_trim(d2) || !d2.empty()) {
                std::cerr << "[SelfTest] Test 5d step 2 failed: d2='" << d2 << "'\n";
                return false;
            }
        }

        // 5e. Cross-token stop string spanning 3 tokens
        {
            TailStopMatcher m({"</end>"});
            std::string d1 = "abc</";
            std::string d2 = "en";
            std::string d3 = "d>xyz";
            if (m.check_and_trim(d1) || d1 != "abc</") {
                std::cerr << "[SelfTest] Test 5e step 1 failed\n";
                return false;
            }
            if (m.check_and_trim(d2) || d2 != "en") {
                std::cerr << "[SelfTest] Test 5e step 2 failed\n";
                return false;
            }
            if (!m.check_and_trim(d3) || !d3.empty()) {
                std::cerr << "[SelfTest] Test 5e step 3 failed: d3='" << d3 << "'\n";
                return false;
            }
        }

        // 5f. Multiple stops matching in the same delta -> earliest match wins
        {
            TailStopMatcher m({"END", "STOP"});
            std::string d = "hi STOP then END";
            if (!m.check_and_trim(d) || d != "hi ") {
                std::cerr << "[SelfTest] Test 5f failed: d='" << d << "'\n";
                return false;
            }
        }

        // 5g. 2000-chunk non-matching stream keeps tail_size() <= max_stop_len - 1
        {
            TailStopMatcher m({"<|im_end|>"});
            const size_t max_tail = m.max_stop_len() - 1;
            for (size_t i = 0; i < 2000; ++i) {
                std::string d = "chunk_";
                if (m.check_and_trim(d) || m.tail_size() > max_tail) {
                    std::cerr << "[SelfTest] Test 5g failed at i=" << i
                              << " tail_size=" << m.tail_size() << "\n";
                    return false;
                }
            }
        }
    }

    std::cout << "[SelfTest] stream_detok (incremental detokenizer + tail stop matcher): PASS\n";
    return true;
}

}  // namespace qwen4
