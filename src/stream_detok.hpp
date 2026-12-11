#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace qwen4 {

/// Returns true if s ends with the 3-byte UTF-8 replacement character U+FFFD (\xEF\xBF\xBD).
bool ends_with_utf8_replacement(const std::string& s);

/// Incremental O(1)-amortized sliding-window detokenizer.
///
/// OpenVINO Tokenizers' detokenizer runs over a token ID sequence. Calling it on the
/// entire generated_ids vector on every step costs O(N^2) CPU time over long responses.
/// IncrementalDetokenizer maintains a bounded sliding window of trailing token IDs,
/// preserving the previous complete UTF-8 / non-empty token span as context across
/// periodic rebases so multi-byte UTF-8 sequences and SentencePiece/BPE spacing are
/// decoded identically to full-sequence detokenization.
class IncrementalDetokenizer {
public:
    using DetokenizeFn = std::function<std::string(const std::vector<int64_t>&)>;

    static constexpr size_t DEFAULT_REBASE_THRESHOLD = 16;
    static constexpr size_t DEFAULT_MAX_WINDOW = 64;
    static constexpr size_t FORCED_KEEP_TAIL = 8;

    explicit IncrementalDetokenizer(DetokenizeFn detokenize_fn,
                                    size_t rebase_threshold = DEFAULT_REBASE_THRESHOLD,
                                    size_t max_window = DEFAULT_MAX_WINDOW);

    /// Appends one generated token ID and returns the newly completed, valid UTF-8 delta.
    std::string push(int64_t token_id);

    /// Clears internal sliding-window state for reuse.
    void reset();

    size_t window_size() const {
        return window_.size();
    }

private:
    DetokenizeFn detokenize_fn_;
    size_t rebase_threshold_ = DEFAULT_REBASE_THRESHOLD;
    size_t max_window_ = DEFAULT_MAX_WINDOW;

    std::vector<int64_t> window_;
    size_t committed_bytes_ = 0;
    size_t last_nonempty_span_start_ = 0;
    size_t cur_span_start_ = 0;
};

/// Bounded tail stop-string matcher.
///
/// Checks stop strings only against a trailing buffer of length at most
/// (max_stop_len - 1) + delta.size(), avoiding O(N) scans over the full output.
class TailStopMatcher {
public:
    explicit TailStopMatcher(const std::vector<std::string>& stop_strings);

    bool enabled() const {
        return !stops_.empty();
    }

    size_t max_stop_len() const {
        return max_stop_len_;
    }

    size_t tail_size() const {
        return tail_.size();
    }

    /// Appends delta to the trailing window and checks for any stop string.
    /// If matched, trims delta right before the earliest stop string (clearing delta
    /// if the match began in an earlier chunk) and returns true.
    bool check_and_trim(std::string& delta);

    void reset();

private:
    std::vector<std::string> stops_;
    size_t max_stop_len_ = 0;
    std::string tail_;
};

/// Runs built-in unit checks for IncrementalDetokenizer and TailStopMatcher (no model needed).
bool run_stream_detok_self_test();

}  // namespace qwen4
