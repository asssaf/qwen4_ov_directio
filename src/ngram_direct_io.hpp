#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

#include "xml_meta.hpp"

namespace qwen4 {

/// Cache-bypassing O_DIRECT NVMe n-gram embedding reader with a bounded
/// ~274 MB direct-mapped hot-row cache and F16C/AVX2 dequantization.
class NgramDirectReader {
public:
    static constexpr size_t CACHE_BITS = 21;
    static constexpr size_t CACHE_SLOTS = 1ULL << CACHE_BITS;  // 2,097,152 slots
    static constexpr size_t CACHE_MASK = CACHE_SLOTS - 1ULL;
    static constexpr size_t SECTOR_SIZE = 4096;
    static constexpr size_t BOUNCE_SIZE = 8192;

    NgramDirectReader(const std::filesystem::path& bin_path, const NgramTableMeta& meta);
    ~NgramDirectReader();

    NgramDirectReader(const NgramDirectReader&) = delete;
    NgramDirectReader& operator=(const NgramDirectReader&) = delete;
    NgramDirectReader(NgramDirectReader&&) = delete;
    NgramDirectReader& operator=(NgramDirectReader&&) = delete;

    void fetch_rows_f32(const int64_t* row_ids, size_t n_rows, float* out_f32);
    void fetch_rows_f32(const int32_t* row_ids, size_t n_rows, float* out_f32);

    void fetch_rows_f16(const int64_t* row_ids, size_t n_rows, uint16_t* out_f16_bits);
    void fetch_rows_f16(const int32_t* row_ids, size_t n_rows, uint16_t* out_f16_bits);

    /// Self-test comparing O_DIRECT + AVX2 dequantization against a reference ifstream read.
    bool verify_row(int64_t row_id, const std::filesystem::path& bin_path);

    const NgramTableMeta& meta() const {
        return meta_;
    }

    uint64_t hits() const {
        return cache_hits_.load(std::memory_order_relaxed);
    }

    uint64_t misses() const {
        return cache_misses_.load(std::memory_order_relaxed);
    }

    size_t cache_memory_bytes() const {
        return CACHE_SLOTS * (sizeof(uint64_t) + sizeof(uint8_t) + meta_.row_bytes);
    }

    static float f16_to_f32(uint16_t h);
    static uint16_t f32_to_f16(float f);

private:
    template <typename IndexT, typename OutT, bool ToF16>
    void fetch_rows_impl(const IndexT* row_ids, size_t n_rows, OutT* out);

    static inline uint64_t hash_slot(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x & CACHE_MASK;
    }

    NgramTableMeta meta_;
    int fd_ = -1;
    std::vector<uint16_t> scales_f16_;
    std::vector<uint8_t*> bounce_bufs_;

    std::vector<uint64_t> cache_tags_;
    std::vector<uint8_t> cache_locks_;
    int8_t* cache_vals_ = nullptr;

    std::atomic<uint64_t> cache_hits_{0};
    std::atomic<uint64_t> cache_misses_{0};
};

}  // namespace qwen4
